"""Append-only record of which task, started by whom, had which credential.

The gateway has no field for the user of a credential, so this file ties a credential
id in its audit log to a task and a user label. It never holds a credential.
"""

import json
import os
from pathlib import Path
from typing import Any

from loguru import logger

ISSUED = "issued"
# Events after which a lease is over.
CLOSING = frozenset({"revoked", "expired"})


class LeaseLedger:
    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)

    def append(self, event: str, lease_id: str, at_ms: int, **fields: Any) -> None:
        """Write one durable line. Raises OSError."""
        line = json.dumps({"at_ms": at_ms, "event": event, "lease_id": lease_id, **fields})
        descriptor = os.open(self._path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        with os.fdopen(descriptor, "a", encoding="utf-8") as file:
            file.write(line + "\n")
            file.flush()
            os.fsync(file.fileno())

    def open_leases(self) -> list[dict[str, Any]]:
        """The ``issued`` records without an end. Raises OSError if the file is unreadable."""
        if not self._path.exists():
            return []
        content = self._path.read_text(encoding="utf-8", errors="replace")
        if content and not content.endswith("\n"):
            # A crash cut the last line; the next record must not be glued to it.
            with self._path.open("a", encoding="utf-8") as file:
                file.write("\n")
        issued: dict[str, dict[str, Any]] = {}
        for number, line in enumerate(content.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                event, lease_id = record["event"], record["lease_id"]
            except (ValueError, KeyError, TypeError):
                logger.warning(f"Lease ledger: line {number} is damaged and was skipped")
                continue
            if event == ISSUED:
                issued[lease_id] = record
            elif event in CLOSING:
                issued.pop(lease_id, None)
        return list(issued.values())
