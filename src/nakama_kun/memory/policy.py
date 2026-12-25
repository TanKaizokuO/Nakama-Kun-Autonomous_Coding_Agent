"""Memory write policy: only an outcome that evidence verified may be stored."""

from __future__ import annotations

from nakama_kun.memory.models import Provenance

# Methods that rest on something observed (disk or process exit), never on model text.
DISK_FINGERPRINT = "disk_fingerprint"
DISK_AND_VALIDATION = "disk_fingerprint+validation"
FAILED_COMMAND = "failed_command"
MISSING_ARTIFACTS = "missing_artifacts"
VERIFICATION_METHODS = frozenset({DISK_FINGERPRINT, DISK_AND_VALIDATION, FAILED_COMMAND, MISSING_ARTIFACTS})


def refusal_reason(provenance: Provenance | None) -> str | None:
    """Why a write must be refused, or None when it is allowed."""
    if provenance is None:
        return "no provenance"
    if provenance.verification not in VERIFICATION_METHODS:
        return "no verified evidence"
    if not provenance.source.strip():
        return "no source"
    return None
