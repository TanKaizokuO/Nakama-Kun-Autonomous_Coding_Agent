"""Where the core workspace tools run: in this process, or behind a gateway."""

from __future__ import annotations

import os
from urllib.parse import urlsplit

ENV_TOOLS_URL = "NAKAMA_TOOLS_URL"
ENV_TOOLS_CALL_TIMEOUT = "NAKAMA_TOOLS_CALL_TIMEOUT_S"

# Longer than the 600 s a command may run, plus time for a human to approve it.
DEFAULT_TOOLS_CALL_TIMEOUT_S = 900.0


def remote_tools_enabled() -> bool:
    """True when the core tools are remote, also if the configured URL is invalid."""
    return bool(os.environ.get(ENV_TOOLS_URL, "").strip())


def check_http_url(url: str, name: str) -> str:
    """Return *url* if a credential may be sent to it; raise ValueError otherwise."""
    try:
        parts = urlsplit(url)
        valid = (
            parts.scheme in ("http", "https")
            and bool(parts.hostname)
            and parts.username is None
            and parts.password is None
            and not parts.query
            and not parts.fragment
        )
        _ = parts.port  # raises ValueError when it is not a port number
    except ValueError:
        valid = False
    if not valid:
        raise ValueError(
            f"{name} must be an http(s) URL without credentials, query or fragment."
        )
    return url


def url_origin(url: str) -> tuple[str, str, int]:
    """Scheme, host and port of a URL, with the default port filled in."""
    parts = urlsplit(url)
    port = parts.port or (443 if parts.scheme == "https" else 80)
    return parts.scheme, (parts.hostname or "").lower(), port


def remote_tools_url() -> str | None:
    """The gateway URL of the tool server, or None for in-process tools.

    Read from the process environment only, never from a ``.env`` file: that file
    may belong to the repository being worked on, and this URL receives the
    gateway credential.
    """
    url = os.environ.get(ENV_TOOLS_URL, "").strip()
    return check_http_url(url, ENV_TOOLS_URL) if url else None


def remote_tools_call_timeout_s() -> float:
    raw = os.environ.get(ENV_TOOLS_CALL_TIMEOUT, "").strip()
    if not raw:
        return DEFAULT_TOOLS_CALL_TIMEOUT_S
    try:
        value = float(raw)
    except ValueError:
        value = 0.0
    if not 0 < value < float("inf"):
        raise ValueError(f"{ENV_TOOLS_CALL_TIMEOUT} must be a positive number of seconds.")
    return value
