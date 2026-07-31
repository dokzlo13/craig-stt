"""structlog configuration.

Three sinks, chosen by whether ``log_file`` is set and which format is configured:

* **file** — everything goes to the file, and the terminal shows only the progress
  display. This is the mode you want for a multi-hour run.
* **stderr, console format** — routed through the shared Rich Console
  (:mod:`craig_stt.console`) so log lines and the live progress bar cannot interleave.
* **stderr, json format** — written straight to ``sys.stderr`` for machine consumption.

The recording key is scrubbed from every event before rendering: it is a bearer
credential and long runs are usually logged to a file.
"""

from __future__ import annotations

import logging
import re
import sys
from pathlib import Path
from typing import Any, Literal, TextIO

import structlog
from rich.text import Text

from .console import STDERR

LogFormat = Literal["console", "json"]

_KEY_QUERY = re.compile(r"([?&](?:key|delete)=)([^&\s]+)")
_SENSITIVE_FIELDS = frozenset({"key", "delete_key", "recording_key"})

_open_file: TextIO | None = None


def _redact(_logger: Any, _name: str, event_dict: dict[str, Any]) -> dict[str, Any]:
    for field in _SENSITIVE_FIELDS:
        if field in event_dict:
            event_dict[field] = "***"
    for field, value in event_dict.items():
        if isinstance(value, str) and "key=" in value:
            event_dict[field] = _KEY_QUERY.sub(r"\1***", value)
    return event_dict


class _RichLogger:
    """Emits through the shared Console so a live progress display stays intact.

    ``Text.from_ansi`` keeps the ConsoleRenderer's colours instead of leaking escape
    codes into Rich's own markup handling.
    """

    def msg(self, message: str) -> None:
        STDERR.print(Text.from_ansi(message), soft_wrap=True)

    log = debug = info = warning = warn = error = critical = exception = fatal = msg

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return "<RichLogger>"


def configure(level: str = "info", fmt: LogFormat = "console", log_file: Path | None = None) -> None:
    global _open_file
    log_level = getattr(logging, level.upper(), logging.INFO)

    shared: list[Any] = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(
            fmt="%H:%M:%S" if fmt == "console" and not log_file else "iso", utc=bool(log_file) or fmt == "json"
        ),
        _redact,
        structlog.processors.StackInfoRenderer(),
    ]

    renderer: Any
    factory: Any
    if log_file is not None:
        path = log_file.expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        _open_file = path.open("a", encoding="utf-8", buffering=1)  # line buffered, so `tail -f` works
        factory = structlog.PrintLoggerFactory(file=_open_file)
        # No colours in a file: escape codes make it unreadable in an editor.
        renderer = structlog.processors.JSONRenderer() if fmt == "json" else structlog.dev.ConsoleRenderer(colors=False)
        if fmt == "json":
            shared.append(structlog.processors.format_exc_info)
    elif fmt == "json":
        factory = structlog.PrintLoggerFactory(file=sys.stderr)
        shared.append(structlog.processors.format_exc_info)
        renderer = structlog.processors.JSONRenderer()
    else:
        factory = lambda *_args: _RichLogger()  # noqa: E731 - structlog wants a callable
        renderer = structlog.dev.ConsoleRenderer(colors=STDERR.is_terminal)

    structlog.configure(
        processors=[*shared, renderer],
        wrapper_class=structlog.make_filtering_bound_logger(log_level),
        logger_factory=factory,
        cache_logger_on_first_use=False,
    )

    # Keep noisy third-party loggers out of the way; they write to stdlib logging.
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr, format="%(name)s: %(message)s")
    for noisy in ("httpx", "httpcore", "faster_whisper", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def close() -> None:
    """Close the log file, if one is open."""
    global _open_file
    if _open_file is not None:
        _open_file.close()
        _open_file = None


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    return structlog.get_logger(name)
