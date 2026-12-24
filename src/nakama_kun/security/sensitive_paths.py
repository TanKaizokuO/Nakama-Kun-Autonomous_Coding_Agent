"""The one definition of which files hold credentials.

Used by the file-reading tools (hard deny), the RAG indexer (never indexed) and
the untrusted-repo command profile (needs approval).
"""

from __future__ import annotations

from pathlib import Path

_DIRS = frozenset(
    {"secrets", "keys", "credentials", ".ssh", ".aws", ".gnupg", ".kube", ".docker", ".azure", ".gcloud"}
)
_SUFFIXES = frozenset({".pem", ".key", ".p12", ".pfx", ".jks", ".keystore"})
_NAMES = frozenset({".netrc", ".pypirc", ".npmrc", ".pgpass", ".git-credentials"})
_NAME_PARTS = ("secret", "credential", "private", "id_rsa", "id_dsa", "id_ecdsa", "id_ed25519")

SECRET_PATH_ERROR = (
    "SECRET_PATH_DENIED. This path matches the credential deny-list and cannot be read by the agent."
)


def _matches(path: Path) -> bool:
    parts = [p.lower() for p in path.parts]
    if not parts:
        return False
    name = parts[-1]
    return (
        any(p in _DIRS for p in parts)
        or name.startswith(".env")
        or name in _NAMES
        or Path(name).suffix in _SUFFIXES
        or any(k in name for k in _NAME_PARTS)
    )


def is_secret_path(path: str | Path, workspace_root: str | Path) -> bool:
    """True when *path*, or the file it resolves to, looks like a credential file.

    Only the part below the workspace root is judged, so a workspace that itself
    lives under a directory called ``keys`` still works. A path that cannot be
    resolved counts as secret.
    """
    given_root = Path(workspace_root)
    try:
        root = given_root.resolve()
        target = Path(path)
        if not target.is_absolute():
            target = root / target
        candidates = [target, target.resolve()]
    except (OSError, RuntimeError, ValueError):
        return True
    for candidate in candidates:
        for base in (root, given_root):
            if candidate.is_relative_to(base):
                candidate = candidate.relative_to(base)
                break
        if _matches(candidate):
            return True
    return False
