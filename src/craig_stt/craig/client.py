"""HTTP client for ferret's machine-to-machine API.

Endpoints used (ferret ``next`` branch, ``apps/ferret/src/routes``)::

    GET    /api/v1/recordings/{id}?key=          recording + users + cached duration + live
    GET    /api/v1/recordings/{id}/duration?key= compute duration if not cached
    GET    /api/v1/recordings/{id}/info.txt?key= notes and track roster
    GET    /api/v1/recordings/{id}/job?key=      latest job
    POST   /api/v1/recordings/{id}/job?key=      create a cook job
    DELETE /api/v1/recordings/{id}/job?key=      cancel the latest job
    GET    /dl/{outputFileName}                  download a finished artifact

Cooking is sequential per track on a self-hosted instance (ferret only enables
``parallel`` in dev mode and strips the option from API bodies), so a 3 h six-speaker
export takes a while. Everything here is therefore built around long waits: no
request timeout on the download, resumable-by-skip semantics, and a cancel path.
"""

from __future__ import annotations

import ssl
from collections.abc import Callable, Iterator
from pathlib import Path
from types import TracebackType
from typing import Any

import httpx
from pydantic import BaseModel, ValidationError

from .. import __version__
from ..errors import CraigApiError, JobFailedError
from ..logging import get_logger
from .types import Job, JobEnvelope, RecordingDuration, RecordingResponse

log = get_logger(__name__)

USER_AGENT = f"craig-stt/{__version__}"


def _build_ssl_verify(verify_tls: bool, ca_bundle: Path | None) -> bool | ssl.SSLContext:
    """Resolve TLS verification for a self-hosted instance.

    A self-hosted Craig normally has an internal CA or a self-signed certificate. Trusting
    that CA keeps verification on and is the right answer; disabling verification is
    the escape hatch and is logged loudly because it defeats the point of TLS.
    """
    if not verify_tls:
        log.warning("TLS certificate verification is disabled for Craig requests")
        return False
    if ca_bundle is not None:
        log.debug("using custom CA bundle", path=str(ca_bundle))
        return ssl.create_default_context(cafile=str(ca_bundle))
    return True


class CraigClient:
    """Synchronous ferret client. Use as a context manager."""

    def __init__(
        self,
        base_url: str,
        key: str | None = None,
        *,
        verify_tls: bool = True,
        ca_bundle: Path | None = None,
        timeout_s: float = 30.0,
        download_timeout_s: float | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.key = key
        self.download_timeout_s = download_timeout_s
        self._client = httpx.Client(
            base_url=self.base_url,
            verify=_build_ssl_verify(verify_tls, ca_bundle),
            timeout=timeout_s,
            follow_redirects=True,
            headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
            # Injectable so the API contract can be tested without a live Craig.
            transport=transport,
        )

    def __enter__(self) -> CraigClient:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        self._client.close()

    # ---------------------------------------------------------------- internals

    def _params(self, **extra: Any) -> dict[str, Any]:
        params: dict[str, Any] = {}
        if self.key:
            params["key"] = self.key
        params.update({k: v for k, v in extra.items() if v is not None})
        return params

    def _request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        try:
            response = self._client.request(method, path, **kwargs)
        except httpx.RequestError as exc:
            raise CraigApiError(f"cannot reach Craig at {self.base_url}: {_explain_request_error(exc)}") from exc
        if response.is_success:
            return response
        raise _api_error(response)

    # ------------------------------------------------------------------ reading

    def get_recording(self, recording_id: str) -> RecordingResponse:
        response = self._request("GET", f"/api/v1/recordings/{recording_id}", params=self._params())
        recording = _validate(RecordingResponse, response.json(), "recording")
        if recording.duration is None:
            # Recent ferret only includes duration when its scan is already cached.
            # Keep metadata usable if an older instance lacks the endpoint or the
            # kitchen cannot scan: duration is optional, unlike the recording itself.
            try:
                response = self._request("GET", f"/api/v1/recordings/{recording_id}/duration", params=self._params())
                recording.duration = _validate(RecordingDuration, response.json(), "duration").duration
            except (CraigApiError, ValueError) as exc:
                log.warning("recording duration unavailable", error=str(exc))
        return recording

    def get_info_text(self, recording_id: str) -> str:
        response = self._request(
            "GET",
            f"/api/v1/recordings/{recording_id}/info.txt",
            params=self._params(),
            headers={"Accept": "text/plain"},
        )
        return response.text

    def get_job(self, recording_id: str) -> Job | None:
        """Return the latest job for this recording, if any."""
        try:
            response = self._request("GET", f"/api/v1/recordings/{recording_id}/job", params=self._params())
        except CraigApiError as exc:
            if exc.code == "no_job":
                return None
            raise
        return _validate(JobEnvelope, response.json(), "job").job

    # ------------------------------------------------------------------ cooking

    def create_job(
        self,
        recording_id: str,
        *,
        fmt: str = "flac",
        container: str = "zip",
        dynaudnorm: bool = False,
        ignore_tracks: list[int] | None = None,
    ) -> Job:
        options: dict[str, Any] = {"container": container, "format": fmt}
        if dynaudnorm:
            options["dynaudnorm"] = True
        if ignore_tracks:
            options["ignoreTracks"] = ignore_tracks
        body = {"type": "recording", "options": options}
        log.info("creating cook job", recording=recording_id, format=fmt, container=container)
        response = self._request(
            "POST",
            f"/api/v1/recordings/{recording_id}/job",
            params=self._params(),
            json=body,
        )
        payload = response.json()
        job = _validate(Job, payload.get("job", {}), "job")
        log.info("cook job created", job_id=job.id, status=job.status)
        return job

    def cancel_job(self, recording_id: str) -> bool:
        try:
            self._request("DELETE", f"/api/v1/recordings/{recording_id}/job", params=self._params())
        except CraigApiError as exc:
            if exc.code in ("no_job", "kitchen_down"):
                return False
            raise
        return True

    def poll_job(
        self,
        recording_id: str,
        *,
        interval_s: float,
        timeout_s: float,
        max_transient_errors: int = 5,
    ) -> Iterator[Job]:
        """Yield the job state until it reaches a terminal status or times out.

        A generator rather than a callback so the caller owns the progress display and
        can break out (which cancels nothing — use :meth:`cancel_job` for that).

        A cook can run for hours, so a handful of consecutive transport or shape errors
        is tolerated rather than discarding the wait; a persistent one still raises.
        """
        import time

        deadline = time.monotonic() + timeout_s
        transient = 0
        while True:
            try:
                job = self.get_job(recording_id)
                transient = 0
            except CraigApiError as exc:
                transient += 1
                if transient > max_transient_errors:
                    raise
                log.warning(
                    "transient error while waiting on the cook job, retrying",
                    error=str(exc),
                    attempt=transient,
                )
                time.sleep(interval_s)
                continue
            if job is None:
                raise JobFailedError("cook job disappeared before completing")
            yield job
            if job.terminal:
                return
            if time.monotonic() >= deadline:
                raise JobFailedError(f"cook job did not finish within {timeout_s:.0f}s (last status: {job.status})")
            time.sleep(interval_s)

    # --------------------------------------------------------------- downloading

    def download(
        self,
        filename: str,
        dest: Path,
        *,
        expected_size: int | None = None,
        on_progress: Callable[[int, int | None], None] | None = None,
        force: bool = False,
    ) -> Path:
        """Stream ``/dl/{filename}`` to ``dest``.

        Skips the transfer when ``dest`` already holds a complete file. Writes through
        a ``.part`` file so an interrupted download never looks complete.
        """
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and not force:
            actual = dest.stat().st_size
            if expected_size is None or actual == expected_size:
                log.info("archive already downloaded", path=str(dest), size=actual)
                return dest
            log.warning("archive size mismatch, re-downloading", path=str(dest), have=actual, want=expected_size)

        part = dest.with_suffix(dest.suffix + ".part")
        timeout = httpx.Timeout(self.download_timeout_s) if self.download_timeout_s else httpx.Timeout(None)
        url = f"/dl/{filename}"
        log.info("downloading archive", url=f"{self.base_url}{url}", dest=str(dest))

        written = 0
        with self._client.stream("GET", url, timeout=timeout) as response:
            if not response.is_success:
                response.read()
                raise _api_error(response)
            total_header = response.headers.get("Content-Length")
            total = int(total_header) if total_header else expected_size
            with part.open("wb") as fh:
                for chunk in response.iter_bytes(chunk_size=1 << 20):
                    fh.write(chunk)
                    written += len(chunk)
                    if on_progress is not None:
                        on_progress(written, total)

        part.replace(dest)
        log.info("download complete", path=str(dest), size=written)
        return dest


def _validate[ModelT: BaseModel](model: type[ModelT], payload: Any, what: str) -> ModelT:
    """Parse a response body, reporting a shape change as an actionable error.

    Craig tracks a branch rather than a release, so a field it removes or retypes shows
    up here. A raw ValidationError would surface as a traceback; this keeps it inside the
    error hierarchy the CLI already reports cleanly.
    """
    try:
        return model.model_validate(payload)
    except ValidationError as exc:
        raise CraigApiError(
            f"could not parse the {what} response — the Craig API may have changed: {exc.error_count()} "
            f"field error(s), first at {'.'.join(str(p) for p in exc.errors()[0]['loc'])}"
        ) from exc


def _explain_request_error(exc: httpx.RequestError) -> str:
    """Add the fix to transport errors that have an obvious one."""
    text = str(exc)
    if "CERTIFICATE_VERIFY_FAILED" in text or "certificate" in text.lower():
        return (
            f"{text}. A self-hosted Craig usually has a private certificate: point "
            "craig.ca_bundle at your CA (preferred), or pass --insecure / set "
            "CRAIG_STT_CRAIG__VERIFY_TLS=false to skip verification"
        )
    return text


def _api_error(response: httpx.Response) -> CraigApiError:
    """Translate a ferret error body into a typed exception."""
    message = f"HTTP {response.status_code}"
    code: str | None = None
    try:
        payload = response.json()
    except ValueError:
        text = response.text.strip()
        # A SvelteKit SPA fallback means the path does not exist on this instance.
        if text.startswith("<!DOCTYPE html") or text.startswith("<html"):
            message = "endpoint not found (is this a Craig 'next'/ferret instance?)"
        elif text:
            message = text[:200]
        return CraigApiError(message, status=response.status_code)

    if isinstance(payload, dict):
        code = payload.get("code")
        message = str(payload.get("error") or message)
        if deleted_at := payload.get("deletedAt"):
            message = f"{message} (deleted at {deleted_at})"
    return CraigApiError(message, code=code, status=response.status_code)
