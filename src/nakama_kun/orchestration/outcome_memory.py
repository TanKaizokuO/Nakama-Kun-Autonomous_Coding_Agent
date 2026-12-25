"""Persist one evidence-verified task outcome per run into long-term memory.

The outcome is read from the :class:`EvidenceSnapshot` the final response node
already built (the same object that decided ``done``/``failed``/``incomplete``),
never re-derived. Only a ``done`` modifying run that observably changed files is
stored; failed and incomplete runs write nothing, and neither does disabled
memory. The record holds the minimum useful facts: the goal (needed to match
later goals), the plan summary, observed changed paths, tools used and a
one-line evidence summary. It never holds file contents, tool output or model
prose.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any

from loguru import logger

from nakama_kun.ai.task_label import current_task_label
from nakama_kun.memory.models import Provenance
from nakama_kun.memory.policy import DISK_AND_VALIDATION, DISK_FINGERPRINT
from nakama_kun.orchestration.evidence import EvidenceSnapshot
from nakama_kun.orchestration.state import AgentState

_MAX_GOAL_CHARS = 500
_MAX_PLAN_CHARS = 300


def verified_outcome_summary(snapshot: EvidenceSnapshot) -> str:
    """One line of observed facts: counts and the latest validation result, no free text."""
    parts = [f"completed; {len(snapshot.changed_paths)} file(s) changed"]
    latest = snapshot.latest_validation
    if latest is not None:
        parts.append(f"latest validation {latest.outcome} (exit {latest.exit_code})")
    return "; ".join(parts)


def is_persistable(snapshot: EvidenceSnapshot) -> bool:
    return snapshot.status == "done" and snapshot.modifying and bool(snapshot.changed_paths)


def _plan_summary(plan: Any) -> str:
    text = getattr(plan, "goal_summary", None)
    if text is None and isinstance(plan, dict):
        text = plan.get("goal_summary")
    return str(text or "")[:_MAX_PLAN_CHARS]


def untrusted_influence(state: AgentState | dict[str, Any]) -> bool:
    """Whether content from files, commands or retrieval reached the run.

    False only when the planner recorded that it used none and no tool other than
    ``write_file`` ran. Anything untracked counts as influenced.
    """
    planner_sources = state.get("untrusted_sources")
    if planner_sources is None or planner_sources or state.get("retrieval_package"):
        return True
    return any(r.get("tool") != "write_file" for r in state.get("tool_results") or [])


def outcome_provenance(state: AgentState | dict[str, Any], snapshot: EvidenceSnapshot) -> Provenance:
    """Provenance of a persistable outcome: the observed disk change, plus validation if it passed."""
    label = current_task_label()
    latest = snapshot.latest_validation
    passed = latest is not None and latest.exit_code == 0
    return Provenance(
        source="agent_run:outcome",
        verification=DISK_AND_VALIDATION if passed else DISK_FINGERPRINT,
        task_id=label.task_id if label else "",
        untrusted_influence=untrusted_influence(state),
    )


def persist_verified_outcome(
    state: AgentState | dict[str, Any], snapshot: EvidenceSnapshot, workspace_root: str | Path | None = None
) -> bool:
    """Write the run's verified outcome. Returns True only if a record was offered to memory."""
    from nakama_kun.config.memory import MemorySettings

    settings = MemorySettings()
    if not settings.memory_enabled or not is_persistable(snapshot):
        return False

    from nakama_kun.memory.manager import MemoryManager
    from nakama_kun.memory.sqlite_store import SQLiteMemoryStore

    state_root = state.get("workspace_root")
    root = workspace_root or (state_root if isinstance(state_root, str | Path) else None) or os.getcwd()
    tools: list[str] = []
    for r in state.get("tool_results") or []:
        name = r.get("tool")
        if name and r.get("success") and name not in tools:
            tools.append(name)

    manager = MemoryManager(SQLiteMemoryStore(settings.memory_db_path), workspace_root=root)
    manager.save_successful_task(
        goal=str(state.get("goal") or "")[:_MAX_GOAL_CHARS],
        plan_summary=_plan_summary(state.get("plan")),
        files_changed=list(snapshot.changed_paths),
        tools_used=tools,
        outcome=verified_outcome_summary(snapshot),
        provenance=outcome_provenance(state, snapshot),
    )
    return True


async def persist_verified_outcome_async(
    state: AgentState | dict[str, Any], snapshot: EvidenceSnapshot, workspace_root: str | Path | None = None
) -> bool:
    """Run :func:`persist_verified_outcome` off the event loop; a memory failure never fails the run."""
    try:
        return await asyncio.to_thread(persist_verified_outcome, state, snapshot, workspace_root)
    except Exception as exc:
        logger.warning(f"[LangGraph] Could not persist verified outcome: {exc}")
        return False
