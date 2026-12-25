"""Trace stored outcomes back to their task or source, and purge one on request."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from loguru import logger

from nakama_kun.memory.indexer import MemoryIndexer
from nakama_kun.memory.models import FailureRecord, SuccessfulTask
from nakama_kun.memory.sqlite_store import SQLiteMemoryStore


@dataclass(frozen=True)
class TraceEntry:
    """Metadata of one record. Deliberately holds none of its content."""

    kind: str
    record_id: str
    task_id: str
    source: str
    verification: str
    verified: bool
    untrusted_influence: bool
    content_hash: str
    timestamp: datetime


def _entry(record: SuccessfulTask | FailureRecord) -> TraceEntry:
    return TraceEntry(
        kind="success" if isinstance(record, SuccessfulTask) else "failure",
        record_id=record.record_id,
        task_id=record.task_id,
        source=record.source,
        verification=record.verification,
        verified=record.is_verified,
        untrusted_influence=record.untrusted_influence,
        content_hash=record.content_hash,
        timestamp=record.timestamp,
    )


def list_records(
    store: SQLiteMemoryStore, workspace_id: str, task_id: str | None = None, source: str | None = None
) -> list[TraceEntry]:
    """This workspace's records, newest first, optionally filtered by task id and source."""
    records: list[SuccessfulTask | FailureRecord] = [
        *store.get_successes(workspace_id),
        *store.get_failures(workspace_id),
    ]
    entries = [
        _entry(r)
        for r in records
        if (task_id is None or r.task_id == task_id) and (source is None or r.source == source)
    ]
    return sorted(entries, key=lambda e: e.timestamp.isoformat(), reverse=True)


def purge_record(
    store: SQLiteMemoryStore, indexer: MemoryIndexer, workspace_id: str, record_id: str
) -> TraceEntry | None:
    """Delete one record and its vector documents. Returns None when the workspace has no such record.

    Vectors go first: if that fails, the SQLite row stays and the purge can be retried.
    """
    successes = store.get_successes(workspace_id)
    failures = store.get_failures(workspace_id)
    task = next((t for t in successes if t.record_id == record_id), None)
    failure = next((f for f in failures if f.record_id == record_id), None)

    entry: TraceEntry
    if task is not None:
        entry = _entry(task)
        indexer.delete_ids({record_id}, set(), set())
        store.delete_successes(workspace_id, {record_id})
    elif failure is not None:
        entry = _entry(failure)
        resolutions = {failure.resolution_record_id} if failure.resolution else set()
        resolutions -= {f.resolution_record_id for f in failures if f.record_id != record_id and f.resolution}
        indexer.delete_ids(set(), {record_id}, resolutions)
        store.delete_failures(workspace_id, {record_id})
    else:
        return None

    store.add_audit(
        action="purge",
        workspace_id=workspace_id,
        kind=entry.kind,
        record_id=entry.record_id,
        task_id=entry.task_id,
        source=entry.source,
        content_hash=entry.content_hash,
    )
    from nakama_kun.memory.retriever import ExperienceRetriever

    ExperienceRetriever.clear_cache()
    logger.info(f"MemoryAudit: purge record={entry.record_id} kind={entry.kind} task={entry.task_id or '-'}")
    return entry
