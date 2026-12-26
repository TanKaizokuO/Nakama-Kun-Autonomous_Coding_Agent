"""What an agent does when the gateway refuses a tool call of the model.

The gateway takes a refused call out of the reply, so the agent never sees or
runs it. The model must hear that, or the refusal looks like its final answer.
"""

from __future__ import annotations

import json
from typing import Any

from nakama_kun.ai.models.message import Message

# Per agent and task, also when the agent is scheduled again.
MAX_REFUSED_CALLS = 3
_MAX_REASON_CHARS = 300


def _quoted(reason: str) -> str:
    """The reason on one line: it can hold a tool name that the model made up."""
    return json.dumps(reason[:_MAX_REASON_CHARS], ensure_ascii=False)


class RefusedCalls:
    """Counts the refused calls of one agent in one task."""

    def __init__(self, agent: str, state: dict[str, Any]) -> None:
        self._agent = agent
        self._earlier: list[str] = []
        self.reasons: list[str] = []
        for entry in state.get("agent_history") or []:
            if entry.get("agent") == agent and isinstance(entry.get("handoff"), dict):
                self._earlier.extend(entry["handoff"].get("refused_calls") or [])

    @property
    def limit_reached(self) -> bool:
        return len(self._earlier) + len(self.reasons) >= MAX_REFUSED_CALLS

    def note(self, reason: str) -> Message:
        """Count one refusal; returns what to tell the model."""
        self.reasons.append(reason)
        left = MAX_REFUSED_CALLS - len(self._earlier) - len(self.reasons)
        return Message(
            role="user",
            content=(
                "The gateway refused a tool call in your last reply, so no tool call of that "
                f"reply ran. Reason given by the gateway: {_quoted(reason)}. "
                "This is a decision, not a temporary error. Do not request the same call again "
                "and do not try to get the same effect in a disguised way. Continue the task "
                "with other calls that are allowed. If none can finish it, say what is missing. "
                f"Your work ends after {left} more refused call(s)."
            ),
        )

    def stop_reason(self) -> str | None:
        """Why the agent stopped, or None while the limit is not reached."""
        if not self.limit_reached:
            return None
        last = (self._earlier + self.reasons)[-1]
        return (
            f"{self._agent} stopped: the gateway refused {MAX_REFUSED_CALLS} tool calls, "
            f"which did not run. Last reason: {_quoted(last)}"
        )

    def handoff(self) -> dict[str, Any]:
        """Entries for the agent's history; empty when nothing was refused."""
        entries: dict[str, Any] = {}
        if self.reasons:
            entries["refused_calls"] = self.reasons
        if stopped := self.stop_reason():
            entries["stopped"] = stopped
        return entries
