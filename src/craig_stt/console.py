"""The single stderr Console that logging and progress both write through.

Two independent writers on one stream is what produced output like::

    ⠹ cooking: encoding tracks 0/1 ━━━━━━  0:00:2000:35:59 [info] cook progress ...

Rich can only keep a live display coherent if everything else on that stream goes
through the same Console: it suspends the display, emits the line, and redraws. So the
log sink is this Console rather than ``sys.stderr`` directly.

Command output (tables, summaries) goes to stdout instead, so a transcript summary can
be piped while progress and logs stay on stderr.
"""

from __future__ import annotations

from rich.console import Console

#: Progress bars and log lines. Shared, deliberately.
STDERR = Console(stderr=True)

#: Human-facing command output.
STDOUT = Console()
