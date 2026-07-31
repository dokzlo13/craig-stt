"""Minimal progress reporting.

Stage-level facts go to structlog. Rich is used only for the operations that genuinely
run for minutes and need a live bar: the archive download and transcription.
"""

from __future__ import annotations

from types import TracebackType
from typing import Protocol

from rich.progress import (
    BarColumn,
    DownloadColumn,
    Progress,
    SpinnerColumn,
    TaskID,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
)

from .console import STDERR


class Reporter(Protocol):
    """What the pipeline needs from a progress display."""

    def start_stage(self, name: str, total: float | None = None, *, bytes_mode: bool = False) -> None: ...
    def advance(self, amount: float = 1.0, description: str | None = None) -> None: ...
    def set_progress(self, completed: float, total: float | None = None) -> None: ...
    def note(self, text: str) -> None: ...
    def end_stage(self) -> None: ...
    def close(self) -> None: ...


class NullReporter:
    """No-op reporter, used for JSON logging and tests."""

    def start_stage(self, name: str, total: float | None = None, *, bytes_mode: bool = False) -> None:
        del name, total, bytes_mode

    def advance(self, amount: float = 1.0, description: str | None = None) -> None:
        del amount, description

    def set_progress(self, completed: float, total: float | None = None) -> None:
        del completed, total

    def note(self, text: str) -> None:
        del text

    def end_stage(self) -> None: ...

    def close(self) -> None: ...

    def __enter__(self) -> NullReporter:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


class RichReporter:
    """One live bar at a time, on stderr so stdout stays pipeable."""

    def __init__(self) -> None:
        # Shared with the log sink so log lines cannot tear the live display.
        self.console = STDERR
        self._progress = Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            TimeElapsedColumn(),
            console=self.console,
        )
        self._bytes_progress = Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            DownloadColumn(),
            TimeElapsedColumn(),
            console=self.console,
        )
        self._active: Progress | None = None
        self._task: TaskID | None = None

    def start_stage(self, name: str, total: float | None = None, *, bytes_mode: bool = False) -> None:
        self.end_stage()
        self._active = self._bytes_progress if bytes_mode else self._progress
        self._active.start()
        self._task = self._active.add_task(name, total=total)

    def advance(self, amount: float = 1.0, description: str | None = None) -> None:
        if self._active is None or self._task is None:
            return
        if description is not None:
            self._active.update(self._task, description=description)
        if amount:
            self._active.advance(self._task, amount)

    def set_progress(self, completed: float, total: float | None = None) -> None:
        if self._active is None or self._task is None:
            return
        if total is not None:
            self._active.update(self._task, total=total)
        self._active.update(self._task, completed=completed)

    def note(self, text: str) -> None:
        if self._active is not None and self._task is not None:
            self._active.update(self._task, description=text)

    def end_stage(self) -> None:
        if self._active is not None:
            if self._task is not None:
                self._active.remove_task(self._task)
            self._active.stop()
        self._active = None
        self._task = None

    def close(self) -> None:
        self.end_stage()

    def __enter__(self) -> RichReporter:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
