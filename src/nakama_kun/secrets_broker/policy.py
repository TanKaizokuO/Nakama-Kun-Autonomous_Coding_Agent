"""Which tool may read which secret. Anything unclear allows nothing."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from loguru import logger

from nakama_kun.secrets_broker.config import TOOL_NAME, is_secret_name, read_bounded

MAX_POLICY_BYTES = 1024 * 1024


class PolicyError(ValueError):
    """The policy document is not exactly {"tools": {name: [secret names]}}."""


@dataclass(frozen=True)
class Policy:
    tools: Mapping[str, frozenset[str]] = field(default_factory=dict)

    def allows(self, tool: str, names: Sequence[str]) -> bool:
        """True only when there is at least one name and every name is allowed."""
        allowed = self.tools.get(tool, frozenset())
        return bool(names) and all(name in allowed for name in names)


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise PolicyError("duplicate key")
    return result


def parse_policy(data: bytes) -> Policy:
    try:
        document = json.loads(data.decode("utf-8"), object_pairs_hook=_unique_object)
    except (ValueError, RecursionError):
        raise PolicyError("not valid JSON with unique keys") from None
    if not isinstance(document, dict) or set(document) != {"tools"}:
        raise PolicyError('the document must be an object with the single key "tools"')
    tools = document["tools"]
    if not isinstance(tools, dict):
        raise PolicyError('"tools" must be an object')
    parsed: dict[str, frozenset[str]] = {}
    for tool, names in tools.items():
        if TOOL_NAME.fullmatch(tool) is None:
            raise PolicyError("invalid tool name")
        if not isinstance(names, list) or not all(is_secret_name(n) for n in names):
            raise PolicyError("each tool needs a list of secret names")
        parsed[tool] = frozenset(names)
    return Policy(parsed)


def load_policy(path: Path | None) -> Policy:
    """Policy from *path*; an absent, unreadable or invalid file allows nothing."""
    if path is None:
        logger.warning("no policy file configured: nothing is allowed")
        return Policy()
    try:
        return parse_policy(read_bounded(path, MAX_POLICY_BYTES))
    except (OSError, PolicyError) as exc:
        reason = str(exc) if isinstance(exc, PolicyError) else type(exc).__name__
        logger.warning("unusable policy file, nothing is allowed: {}", reason)
        return Policy()
