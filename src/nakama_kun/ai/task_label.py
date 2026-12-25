"""Which task, started by whom, the current model calls belong to.

A context variable, not provider state: the web app shares one provider between
concurrent tasks.
"""

import contextlib
import contextvars
import uuid
from collections.abc import Iterator
from dataclasses import dataclass

# Whoever operates this instance: the CLI and the single-user web app.
LOCAL_USER = "local"


@dataclass(frozen=True)
class TaskLabel:
    """``task_id`` leaves the process as it is; ``user`` only as a keyed hash."""

    task_id: str
    user: str


_label: contextvars.ContextVar[TaskLabel | None] = contextvars.ContextVar(
    "task_label", default=None
)


def current_task_label() -> TaskLabel | None:
    return _label.get()


@contextlib.contextmanager
def task_label(task_id: str | None = None, user: str | None = None) -> Iterator[TaskLabel]:
    """Label the model calls made inside.

    What is omitted comes from the enclosing scope, else a fresh id and the
    local user. ``task_id`` must be opaque: no chat ids, names or paths.
    """
    outer = _label.get()
    label = TaskLabel(
        task_id=task_id or (outer.task_id if outer else str(uuid.uuid4())),
        user=user or (outer.user if outer else LOCAL_USER),
    )
    token = _label.set(label)
    try:
        yield label
    finally:
        _label.reset(token)
