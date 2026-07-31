"""CUDA runtime discovery.

CTranslate2 ``dlopen``s cuBLAS and cuDNN at first GPU use. When those come from pip
wheels (``craig-stt[cuda]``) rather than the host, the dynamic loader will not find
them unless ``LD_LIBRARY_PATH`` was set before the process started — which a console
script cannot do for itself. Preloading the shared objects with ``RTLD_GLOBAL`` puts
them in the global symbol scope instead, which achieves the same result from inside
the process.

Host-provided libraries win: if the loader can already resolve cuDNN, nothing is
preloaded.
"""

from __future__ import annotations

import ctypes
import sysconfig
from dataclasses import dataclass, field
from pathlib import Path

from .logging import get_logger

log = get_logger(__name__)

# Probed in dependency order; cuDNN's frontend dlopens its own sub-libraries, so the
# whole directory is loaded rather than a single entry point.
_PROBE = ("libcudnn.so.9", "libcublas.so.12")
_NVIDIA_LIB_GLOBS = ("nvidia/*/lib/*.so", "nvidia/*/lib/*.so.*")


def _site_packages() -> list[Path]:
    paths = {sysconfig.get_paths().get("purelib"), sysconfig.get_paths().get("platlib")}
    return [Path(p) for p in paths if p and Path(p).is_dir()]


def nvidia_lib_dirs() -> list[Path]:
    """Directories of pip-installed NVIDIA runtime libraries."""
    dirs: set[Path] = set()
    for site in _site_packages():
        for pattern in _NVIDIA_LIB_GLOBS:
            for so in site.glob(pattern):
                dirs.add(so.parent)
    return sorted(dirs)


def _loader_can_resolve() -> bool:
    for name in _PROBE:
        try:
            ctypes.CDLL(name, mode=ctypes.RTLD_GLOBAL)
        except OSError:
            return False
    return True


def preload_cuda_libraries() -> list[str]:
    """Make cuBLAS/cuDNN resolvable in-process. Returns the libraries loaded."""
    if _loader_can_resolve():
        log.debug("cuda libraries already resolvable by the dynamic loader")
        return []

    candidates: list[Path] = []
    for directory in nvidia_lib_dirs():
        candidates.extend(sorted(directory.glob("*.so*")))
    if not candidates:
        log.debug("no pip-installed nvidia libraries found")
        return []

    loaded: list[str] = []
    pending = list(candidates)
    # Several passes: some libraries only load once their dependencies are in scope,
    # and the correct order is not knowable from the filenames.
    for _ in range(3):
        if not pending:
            break
        retry: list[Path] = []
        for so in pending:
            try:
                ctypes.CDLL(str(so), mode=ctypes.RTLD_GLOBAL)
                loaded.append(so.name)
            except OSError:
                retry.append(so)
        if len(retry) == len(pending):
            break
        pending = retry

    log.debug("preloaded cuda libraries", count=len(loaded), unresolved=len(pending))
    return loaded


@dataclass(slots=True)
class CudaReport:
    """Diagnostics for the ``doctor`` and ``setup`` commands."""

    nvidia_lib_dirs: list[Path]
    loader_resolves_cudnn: bool
    ctranslate2_version: str | None = None
    cuda_device_count: int = 0
    supported_compute_types: list[str] = field(default_factory=list)
    error: str | None = None


def cuda_report() -> CudaReport:
    report = CudaReport(
        nvidia_lib_dirs=nvidia_lib_dirs(),
        loader_resolves_cudnn=_loader_can_resolve(),
    )
    try:
        import ctranslate2

        report.ctranslate2_version = ctranslate2.__version__
        report.cuda_device_count = ctranslate2.get_cuda_device_count()
        if report.cuda_device_count:
            report.supported_compute_types = sorted(ctranslate2.get_supported_compute_types("cuda"))
    except (ImportError, RuntimeError) as exc:
        report.error = str(exc)
    return report
