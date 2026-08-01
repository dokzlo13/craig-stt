"""faster-whisper / CTranslate2 backend.

Notes that shaped this implementation:

* ``compute_type`` defaults to ``float16``. CTranslate2's int8 kernels are broken on
  Blackwell (``sm_120``), and fp16 is a sound default on any modern GPU.
* Transcription runs through ``BatchedInferencePipeline`` with the engine's own VAD.
  Caller-supplied ``clip_timestamps`` are interpreted as *seconds* and skip chunk
  packing, so each clip would become its own 30 s encoder window — far more expensive.
* ``condition_on_previous_text`` is off by default: over a 3 h session it lets one
  hallucinated loop poison everything after it.
* Concurrency uses CTranslate2's own ``num_workers`` with one pipeline object per
  thread. Weights are shared, so extra workers cost no VRAM — but batching already
  saturates one GPU, so this stays at 1 until a real session says otherwise.
"""

from __future__ import annotations

import hashlib
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ..cuda import preload_cuda_libraries
from ..errors import EngineError
from ..logging import get_logger
from ..paths import model_dir
from .base import EngineInfo, EngineSegment, EngineWord

if TYPE_CHECKING:
    from ..config import SttSettings

log = get_logger(__name__)

#: Whisper's prompt window is 224 tokens. Non-Latin scripts tokenise at roughly two
#: characters per token, so warn well before the limit rather than silently truncating.
PROMPT_CHAR_WARN = 400


class FasterWhisperEngine:
    """Batched Whisper inference on the local GPU."""

    name = "faster-whisper"

    def __init__(self, settings: SttSettings, cache_dir: Path) -> None:
        self.settings = settings
        self.cache_dir = cache_dir
        self._model: Any = None
        self._lock = threading.Lock()
        self._local = threading.local()
        self._initial_prompt = settings.resolved_initial_prompt()
        self._hotwords = settings.resolved_hotwords()
        if self._initial_prompt and len(self._initial_prompt) > PROMPT_CHAR_WARN:
            log.warning(
                "initial_prompt may exceed Whisper's 224-token prompt window and will be truncated",
                chars=len(self._initial_prompt),
            )

    # ---------------------------------------------------------------- lifecycle

    @property
    def model(self) -> Any:
        if self._model is None:
            with self._lock:
                if self._model is None:
                    self._model = self._build_model()
        return self._model

    def _build_model(self) -> Any:
        preload_cuda_libraries()
        from faster_whisper import WhisperModel

        s = self.settings
        target = model_dir(self.cache_dir)
        target.mkdir(parents=True, exist_ok=True)
        log.info(
            "loading model",
            model=s.model,
            device=s.device,
            compute_type=s.compute_type,
            workers=s.workers,
            download_root=str(target),
        )
        try:
            return WhisperModel(
                s.model,
                device=s.device,
                device_index=s.device_index,
                compute_type=s.compute_type,
                cpu_threads=s.cpu_threads,
                num_workers=max(1, s.workers),
                download_root=str(target),
                local_files_only=s.local_files_only,
            )
        except Exception as exc:
            raise EngineError(_explain_model_failure(exc, s)) from exc

    def _pipeline(self) -> Any:
        """One BatchedInferencePipeline per thread, wrapping the shared model."""
        pipeline = getattr(self._local, "pipeline", None)
        if pipeline is None:
            from faster_whisper import BatchedInferencePipeline

            pipeline = BatchedInferencePipeline(model=self.model)
            self._local.pipeline = pipeline
        return pipeline

    def close(self) -> None:
        self._model = None
        self._local = threading.local()

    # --------------------------------------------------------------- inference

    def transcribe(
        self,
        samples: np.ndarray,
        *,
        vad_options: dict[str, Any] | None = None,
        clip_timestamps: list[dict[str, float]] | None = None,
    ) -> tuple[list[EngineSegment], EngineInfo]:
        s = self.settings
        pipeline = self._pipeline()
        try:
            segments_iter, info = pipeline.transcribe(
                samples,
                language=s.language,
                task=s.task,
                beam_size=s.beam_size,
                temperature=s.temperature,
                compression_ratio_threshold=s.compression_ratio_threshold,
                log_prob_threshold=s.log_prob_threshold,
                no_speech_threshold=s.no_speech_threshold,
                condition_on_previous_text=s.condition_on_previous_text,
                initial_prompt=self._initial_prompt,
                hotwords=self._hotwords,
                word_timestamps=s.word_timestamps,
                vad_filter=vad_options is not None,
                # faster-whisper pops keys out of the dict it is given, so a shared one
                # would be mutated under a second worker.
                vad_parameters=dict(vad_options) if vad_options else None,
                clip_timestamps=clip_timestamps,
                batch_size=s.batch_size,
            )
            segments = [_convert(segment) for segment in segments_iter]
        except EngineError:
            raise
        except Exception as exc:
            raise EngineError(f"transcription failed: {exc}") from exc

        return segments, EngineInfo(
            language=getattr(info, "language", None),
            language_probability=getattr(info, "language_probability", None),
            duration_s=getattr(info, "duration", None),
            duration_after_vad_s=getattr(info, "duration_after_vad", None),
        )

    # -------------------------------------------------------------- provenance

    def describe(self) -> dict[str, Any]:
        import ctranslate2
        import faster_whisper

        s = self.settings
        prompt = self._initial_prompt
        return {
            "engine": self.name,
            "model": s.model,
            "device": s.device,
            "device_index": s.device_index,
            "compute_type": s.compute_type,
            "language": s.language,
            "task": s.task,
            "beam_size": s.beam_size,
            "batch_size": s.batch_size,
            "temperature": list(s.temperature),
            "condition_on_previous_text": s.condition_on_previous_text,
            "word_timestamps": s.word_timestamps,
            "stt_workers": max(1, s.workers),
            "initial_prompt_chars": len(prompt) if prompt else None,
            "initial_prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest() if prompt else None,
            "hotwords": self._hotwords,
            "faster_whisper_version": faster_whisper.__version__,
            "ctranslate2_version": ctranslate2.__version__,
        }


def _convert(segment: Any) -> EngineSegment:
    words: list[EngineWord] | None = None
    if getattr(segment, "words", None):
        words = [
            EngineWord(t0=w.start, t1=w.end, word=w.word, probability=getattr(w, "probability", None))
            for w in segment.words
        ]
    return EngineSegment(
        t0=segment.start,
        t1=segment.end,
        text=segment.text.strip(),
        avg_logprob=getattr(segment, "avg_logprob", None),
        no_speech_prob=getattr(segment, "no_speech_prob", None),
        compression_ratio=getattr(segment, "compression_ratio", None),
        temperature=getattr(segment, "temperature", None),
        words=words,
    )


def _explain_model_failure(exc: Exception, settings: SttSettings) -> str:
    """Turn common load failures into something the operator can act on."""
    text = str(exc)
    lowered = text.lower()
    if "cudnn" in lowered or "cublas" in lowered or "libcu" in lowered:
        return (
            f"could not load CUDA libraries for CTranslate2 ({text}). "
            "Install the runtime wheels with `uv sync --extra cuda`, or provide cuDNN 9 / cuBLAS 12 on the host."
        )
    if "int8" in settings.compute_type and "not supported" in lowered:
        return (
            f"compute_type={settings.compute_type!r} is unsupported on this GPU ({text}). "
            "Use float16 — CTranslate2's int8 kernels do not work on Blackwell (sm_120)."
        )
    if "no such file" in lowered or "not a local folder" in lowered or "offline" in lowered:
        return (
            f"model {settings.model!r} is not in the cache and could not be fetched ({text}). "
            "Run `craig-stt setup` first, or drop stt.local_files_only."
        )
    return f"could not load model {settings.model!r}: {text}"


def prepare_whisper(settings: SttSettings, cache_dir: Path) -> dict[str, Any]:
    """Download the checkpoint into the pinned cache without running inference."""
    from faster_whisper.utils import download_model

    target = model_dir(cache_dir)
    target.mkdir(parents=True, exist_ok=True)
    log.info("fetching model", model=settings.model, cache=str(target))
    try:
        path = download_model(settings.model, cache_dir=str(target))
    except Exception as exc:
        raise EngineError(f"could not download model {settings.model!r}: {exc}") from exc
    return {"model": settings.model, "path": str(path)}
