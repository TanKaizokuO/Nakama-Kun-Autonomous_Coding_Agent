"""Keep a redrawing display from painting over an approval question.

The UI that owns a live display registers how to pause and resume it with
:func:`pausable_display`. Every terminal approval prompt shows its details and asks
inside :func:`display_paused`. The registration is a context variable, so it reaches
the tasks LangGraph creates inside the scope and never leaks into another request.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from rich.live import Live


class _Display:
    def __init__(self, pause: Callable[[], None], resume: Callable[[], None]) -> None:
        self.pause = pause
        self.resume = resume
        self.depth = 0  # open questions; the display resumes when the last one closes


_display: ContextVar[_Display | None] = ContextVar("nakama_display", default=None)


@contextmanager
def pausable_display(
    pause: Callable[[], None], resume: Callable[[], None]
) -> Iterator[None]:
    """Register how to pause and resume the display that is up for this scope."""
    token = _display.set(_Display(pause, resume))
    try:
        yield
    finally:
        _display.reset(token)


@contextmanager
def pausable_live(live: Live) -> Iterator[None]:
    """Let approval questions stop this Rich ``Live`` and restart it afterwards."""
    overflow = live.vertical_overflow

    def resume() -> None:
        live.vertical_overflow = overflow  # Live.stop() leaves it "visible"
        live.start(refresh=True)

    # Stopping, not only halting refreshes, also leaves the alternate screen and
    # gives sys.stdout back to the prompt.
    with pausable_display(live.stop, resume):
        yield


@contextmanager
def display_paused() -> Iterator[None]:
    """Pause the registered display, if any, until the block is left in any way."""
    display = _display.get()
    if display is None:
        yield
        return
    if display.depth == 0:
        display.pause()
    display.depth += 1
    try:
        yield
    finally:
        display.depth -= 1
        if display.depth == 0:
            display.resume()
