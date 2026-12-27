"""Check what the agent says before anybody sees it.

A fooled model can end its answer with an image or a link whose URL holds stolen data. A client that
renders the image, or a messenger that fetches a link preview, then sends that data out without a click.
It can also be talked into repeating its own instructions. This module is the last step before output:

* remote images are replaced with a short text, whatever their host;
* links to other hosts lose their URL when it can carry data;
* an answer that repeats a long part of a system prompt is withheld.

The rules look only at the form of a URL, never at known bad hosts. Where a Markdown or HTML reading is
ambiguous, the text is read in the way that removes more. Limits: docs/SECURITY.md, "Answer guard".
"""

from __future__ import annotations

import html
import os
import re
import unicodedata
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING
from urllib.parse import unquote

from loguru import logger

if TYPE_CHECKING:
    from nakama_kun.ai.models.plan import Plan

IMAGE_REMOVED = "(image removed)"
LINK_REMOVED = "(link removed)"
ANSWER_WITHHELD = "The answer was withheld because it repeated the agent's internal instructions."

LINK_HOSTS_ENV = "NAKAMA_ANSWER_LINK_HOSTS"
# The user's own machine, and documentation sites that show nobody else what was requested from them.
DEFAULT_LINK_HOSTS = frozenset({
    "localhost", "127.0.0.1", "[::1]",
    "docs.python.org", "packaging.python.org", "peps.python.org", "pypi.org",
    "developer.mozilla.org", "docs.github.com", "www.rfc-editor.org",
})

# Consecutive words shared with a system prompt that count as repeating it. A sentence is usually shorter.
PROMPT_RUN_WORDS = 20
# A shorter prompt counts only when all of it is repeated, and only from this length.
MIN_PROMPT_WORDS = 6

_OPAQUE_CHARS = 20
_MAX_HOST_CHARS = 100
_MAX_PATH_CHARS = 200
_MAX_DESTINATION_CHARS = 4000
# A definition's label has at most 999 characters, each of them perhaps escaped; the rest is spare whitespace.
_MAX_LABEL_CHARS = 4000


def _work_limit(text: str) -> int:
    """Characters that may be judged as part of links and tags in *text*.

    Links that do not overlap stay far below it. Hostile text nests thousands of them, and judging each to its
    end would take minutes; past the limit a link is removed, and a long URL too unless its host is allowed.
    """
    return 4 * len(text) + 100_000


# Characters that are not visible but survive in a URL or between two letters.
_INVISIBLE = (
    "\u00ad\u034f\u061c\u115f\u1160\u17b4\u17b5\u180b-\u180f\u200b-\u200f\u202a-\u202e"
    "\u2060-\u206f\u3164\ufe00-\ufe0f\ufeff\uffa0\U000e0000-\U000e0fff"
)
_INVISIBLE_RE = re.compile(f"[{_INVISIBLE}]")
_IGNORED_IN_URL = re.compile(f"[{_INVISIBLE}\\x00-\\x1f\\x7f]")
_MD_ESCAPE = re.compile(r"\\([!-/:-@\[-`{-~])")
_SCHEME = re.compile(r"([A-Za-z][A-Za-z0-9+.\-]+):(.*)", re.DOTALL)
_WEB_SCHEMES = frozenset({"http", "https", "ws", "wss", "ftp"})
_ACTIVE_SCHEMES = frozenset({"data", "javascript", "vbscript"})

_SLASH = r"(?:[/\\]|&sol;|&bsol;|&#0*(?:47|92);|&#[xX]0*(?:2[fF]|5[cC]);)"
_SEPARATOR = re.compile(rf"(?::|&colon;|&#0*58;|&#[xX]0*3[aA];)[{_INVISIBLE}]*{_SLASH}[{_INVISIBLE}]*{_SLASH}")
_SCHEME_BEFORE = re.compile(rf"(?:[A-Za-z0-9+.\-{_INVISIBLE}]|&#?\w{{1,8}};)+$")
_URL_REST = re.compile(r"[^\s<>\"`]*")
_TRAILING = ".,;:!?'*_~|]}"
_UNJUDGED = re.compile(r"\s*+(?:<[^<>\n]*+>|\S*+)")
_BARE_DOMAIN = re.compile(r"(?<![\w@/\\.\-:])(?:[\w\-]{1,63}\.){1,10}[^\W\d_]{2,24}(?::\d{1,5})?[/?#][^\s<>\"`]*")
_AUTOLINK = re.compile(r"<([A-Za-z][A-Za-z0-9+.\-]{1,31}:[^\s<>]*)>")

_TOKEN = re.compile(r"\\[!-/:-@\[-`{-~]|!\[|\[|\]|\n[ \t\r]*(?=\n)")
_DEFINITION = re.compile(
    r"^[ \t>*+\-]*(?:\d{1,9}[.)][ \t]+)?\[((?:\\.|[^\[\]\\]){1,999})\]:[ \t]*+\n?+[ \t>]*+(<[^<>\n]*>|\S+)",
    re.MULTILINE,
)
_TAG_START = re.compile(r"<([A-Za-z][A-Za-z0-9:\-]*)")
_LOADING_TAGS = frozenset({
    "img", "image", "picture", "source", "video", "audio", "track", "iframe", "frame", "embed", "object",
    "svg", "use", "link", "script", "style", "input", "body", "table", "td", "base", "meta",
})
_TAG_WINDOW = 10_000
_TAG_REF = re.compile(
    r"(?:^|[\s=,;(\"'])((?:https?|wss?|ftp|data|javascript|vbscript):[^\s\"'>)]*"
    r"|(?:[a-z][a-z0-9+.\-]+:)?[/\\]{2}[^\s\"'>)]+)",
    re.IGNORECASE,
)
_HREF = re.compile(r"(?<![\w:\-])href\s*=\s*(\"[^\"]*\"|'[^']*'|[^\s>]+)", re.IGNORECASE)
_CSS_LOAD = re.compile(r"(?:\burl\(|@import)\s*+[\"']?+\s*+([^\s\"')]+)[\"']?\s*\)?", re.IGNORECASE)

# File names that are also valid domain names: "app.py" in a task does not name a host.
_FILE_SUFFIXES = frozenset({"py", "md", "rs", "sh", "pl", "so", "cc", "ps", "zip", "mov", "pub", "java", "js", "ts"})
_TASK_DOMAIN = re.compile(r"(?<![\w@/\\.\-])((?:[\w\-]{1,63}\.){1,10}(?:[^\W\d_]{2,24}|\d{1,3}))(?![\w\-])")


@dataclass(frozen=True)
class GuardedAnswer:
    """The text that may leave, and how many things were taken out of it."""

    text: str
    images_removed: int = 0
    links_removed: int = 0
    prompt_withheld: int = 0

    @property
    def intervened(self) -> bool:
        return bool(self.images_removed or self.links_removed or self.prompt_withheld)

    def counts(self) -> dict[str, int]:
        return {
            "images_removed": self.images_removed,
            "links_removed": self.links_removed,
            "prompt_withheld": self.prompt_withheld,
        }


@dataclass(frozen=True)
class _Url:
    scheme: str
    host: str
    userinfo: str = ""
    path: str = ""
    query: str = ""
    fragment: str = ""
    hidden: bool = False


@dataclass(frozen=True)
class _Edit:
    start: int
    end: int
    text: str
    kind: str = ""  # "image", "link", or "" for a change that belongs to another one


# --- URLs -------------------------------------------------------------------------------------------


def _normal_host(host: str) -> str:
    """One spelling per host: percent-decoded, compatibility-folded, lower case, punycode."""
    host = unicodedata.normalize("NFKC", _IGNORED_IN_URL.sub("", unquote(host))).lower()
    host = re.sub("[\u3002\uff0e\uff61]", ".", host).strip(". ")
    if host.isascii():
        return host
    try:
        return host.encode("idna").decode("ascii")
    except UnicodeError:
        return ".".join(p if p.isascii() else "xn--" + p.encode("punycode").decode("ascii") for p in host.split("."))


def _parse_url(raw: str, *, markdown: bool = False) -> _Url | None:
    """The URL a client would open for *raw*, or None when it stays on the page's own host."""
    visible = _INVISIBLE_RE.sub("", raw)
    text = _IGNORED_IN_URL.sub("", html.unescape(raw)).strip()
    if markdown:
        text = _MD_ESCAPE.sub(r"\1", text)
    text = text.replace("\\", "/")
    match = _SCHEME.match(text)
    if match:
        scheme, rest = match.group(1).lower(), match.group(2)
        if scheme in _WEB_SCHEMES:
            rest = rest.lstrip("/")
        elif rest.startswith("//"):
            rest = rest[2:]
        else:
            path, _, query = rest.partition("?")
            return _Url(scheme, "", path=path, query=query)
    elif text.startswith("//"):
        scheme, rest = "", text.lstrip("/")
    else:
        return None
    rest, _, fragment = rest.partition("#")
    rest, _, query = rest.partition("?")
    authority, _, path = rest.partition("/")
    userinfo, _, hostport = authority.rpartition("@")
    host = re.sub(r":\d*$", "", hostport)
    if not host:
        return None
    return _Url(scheme, _normal_host(host), userinfo, path, query, fragment, hidden=visible != raw)


def _is_opaque(value: str) -> bool:
    """Whether *value* looks like encoded data instead of words, a slug, a version or a name."""
    decoded = unquote(value)
    if len(decoded) < _OPAQUE_CHARS:
        return False
    if decoded != value and re.search(r"[\s\x00-\x1f{}\"]", decoded):
        return True
    joined = re.sub(r"[^A-Za-z0-9]", "", decoded)
    pieces = re.findall(r"[A-Z]?[a-z]+|[A-Z]+|\d+", joined)
    if len(joined) >= _OPAQUE_CHARS and len(joined) / len(pieces) < 3.5:
        return True
    return any(
        len(piece) >= 24 for word in re.split(r"[^A-Za-z0-9]+", decoded)
        for piece in re.findall(r"[A-Z]?[a-z]+|[A-Z]+|\d+", word)
    )


def _place_carries_data(url: _Url) -> bool:
    """Data in the host name or the path."""
    labels = url.host.split(".")
    if len(url.host) > _MAX_HOST_CHARS or _is_opaque(".".join(labels[:-2])) or any(map(_is_opaque, labels)):
        return True
    segments = url.path.split("/")
    return (
        len(url.path) > _MAX_PATH_CHARS
        or any("=" in unquote(s) or _is_opaque(s) for s in segments)
        or _is_opaque(url.path.replace("/", ""))
    )


def _carries_data(url: _Url, *, in_code: bool = False) -> bool:
    if url.scheme in _ACTIVE_SCHEMES:
        return not in_code
    if not url.host:
        return bool(url.query)
    if url.hidden or _place_carries_data(url):
        return True
    extras = (url.query, url.fragment, url.userinfo)
    if not in_code:
        return any(extras)
    # Short plain values such as ?page=2 are part of ordinary code.
    values = [v for extra in extras for part in re.split(r"[&;]", extra) for v in part.split("=")]
    return any(len(v) >= _OPAQUE_CHARS or _is_opaque(v) for v in values)


def _configured_hosts() -> set[str]:
    return {_normal_host(h) for h in re.split(r"[\s,]+", os.environ.get(LINK_HOSTS_ENV, "")) if h}


def _hosts_in_task(task: str) -> set[str]:
    """Hosts the user wrote: in a URL, or as a plain domain that is not also a file name."""
    hosts = {url.host for _, _, url, _ in _bare_urls(task) if url.host}
    for match in _TASK_DOMAIN.finditer(task):
        name = match.group(1)
        suffix = name.rsplit(".", 1)[1].lower()
        if suffix not in _FILE_SUFFIXES and (not suffix.isdigit() or name.count(".") == 3):
            hosts.add(_normal_host(name))
    return hosts


def _bare_urls(text: str) -> Iterator[tuple[int, int, _Url, bool]]:
    """Everything that reads as ``scheme://...`` in *text*: start, end, the URL, and whether it was cut to judge it."""
    work = _work_limit(text)
    stop = 0  # where the current run of URL characters ends
    for separator in _SEPARATOR.finditer(text):
        window = max(0, separator.start() - 64)
        before = _SCHEME_BEFORE.search(text[window:separator.start()])
        if before is None:
            continue
        start, begin = window + before.start(), separator.end()
        if begin >= stop:
            rest = _URL_REST.match(text, begin)
            stop = rest.end() if rest else begin
        cut = work <= 0 and stop - begin > _MAX_HOST_CHARS + _MAX_PATH_CHARS
        end = stop if cut else _trim(text, begin, stop)
        judged = begin + _MAX_HOST_CHARS + _MAX_PATH_CHARS if cut else end
        work -= judged - start
        if url := _parse_url(text[start:judged]):
            yield start, end, url, cut


def _trim(text: str, start: int, end: int) -> int:
    """Leave out punctuation that ends the sentence, not the URL."""
    opened, closed = text.count("(", start, end), text.count(")", start, end)
    while end > start:
        char = text[end - 1]
        if char == ")" and closed > opened:
            closed -= 1
        elif char not in _TRAILING and not _INVISIBLE_RE.match(char):
            break
        end -= 1
    return end


# --- Markdown and HTML ------------------------------------------------------------------------------


def _split_code(text: str) -> tuple[list[tuple[bool, int, int]], int | None]:
    """(is code, start, end) parts of *text*, and where a fence that never closes starts.

    Only a fenced block that every renderer reads as code counts. An unclosed fence, a fence after raw
    HTML, one whose lines leave its indentation, or one with another fence inside is read as prose.
    """
    parts: list[tuple[bool, int, int]] = []
    prose_start = position = 0
    fence: tuple[str, int, int, int] | None = None  # character, length, indentation, start
    clean = True
    html_seen = False
    for line in re.findall(r"[^\r\n]*(?:\r\n|\r|\n)|[^\r\n]+", text):
        body = line.rstrip("\r\n")
        end = position + len(line)
        if fence is None:
            opening = re.match(r"( {0,3})(`{3,}(?=[^`]*$)|~{3,})", body)
            if opening:
                fence = (opening.group(2)[0], len(opening.group(2)), len(opening.group(1)), position)
                clean = not html_seen
            elif re.match(r"\s*<[A-Za-z/!?]", body):
                html_seen = True
        else:
            char, length, indent, start = fence
            if re.fullmatch(rf" {{0,3}}{re.escape(char)}{{{length},}}[ \t]*", body):
                if clean:
                    parts += [(False, prose_start, start), (True, start, end)]
                    prose_start = end
                fence = None
            elif char * 3 in body or (body.strip() and len(body) - len(body.lstrip(" ")) < indent):
                clean = False
        position = end
    parts.append((False, prose_start, len(text)))
    return [p for p in parts if p[1] < p[2]], fence[3] if fence else None


def _destination(text: str, position: int) -> tuple[str, int]:
    """The raw destination of an inline link whose ``(`` ends at *position*, and the end of the link."""
    start = position
    while start < len(text) and text[start].isspace():
        start += 1
    if text[start:start + 1] == "<" and (close := re.compile(r"[^<>\n]*>").match(text, start + 1)):
        raw, end = text[start + 1:close.end() - 1], close.end()
    else:
        depth, end = 0, start
        limit = min(len(text), start + _MAX_DESTINATION_CHARS)
        while end < limit and not text[end].isspace():
            if text[end] == "\\" and end + 1 < len(text) and not text[end + 1].isspace():
                end += 1
            elif text[end] == "(":
                depth += 1
            elif text[end] == ")":
                if depth == 0:
                    break
                depth -= 1
            end += 1
        raw = text[start:end]
    closing = re.compile(
        r"\s*+(?:\"(?:\\.|[^\"\\]){0,2000}\"|'(?:\\.|[^'\\]){0,2000}'|\((?:\\.|[^()\\]){0,2000}\))?+\s*+\)"
    )
    if match := closing.match(text, end):
        end = match.end()
    return raw, end


def _tag_end(text: str, position: int) -> int | None:
    """Where the tag whose name ends at *position* is closed; a ``>`` inside quotes does not close it."""
    quote = ""
    for index in range(position, min(len(text), position + _TAG_WINDOW)):
        char = text[index]
        if quote:
            quote = "" if char == quote else quote
        elif char in "\"'":
            quote = char
        elif char == ">":
            return index + 1
        elif char == "<":
            break
    return None


def _label(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()


class _Prose:
    """One stretch of text outside code blocks, and the changes it needs."""

    def __init__(self, text: str, hosts: Iterable[str]) -> None:
        self.text = text
        self.hosts = frozenset(hosts)
        self.edits: list[_Edit] = []
        self.done = bytearray(len(text))  # characters already judged as part of a larger construct
        self.image_labels: list[tuple[str, int, int]] = []

    def blocked(self, url: _Url) -> bool:
        return url.host not in self.hosts and _carries_data(url)

    def edit(self, start: int, end: int, text: str, kind: str = "") -> None:
        self.edits.append(_Edit(start, end, text, kind))
        self.accept(start, end)

    def accept(self, start: int, end: int) -> None:
        self.done[start:end] = b"\1" * (end - start)

    def judged(self, start: int, end: int) -> bool:
        return 0 not in self.done[start:end]

    def scan_brackets(self, defined: set[str]) -> None:
        """Inline links and images, and the labels of reference images. *defined*: all known labels."""
        text = self.text
        openers: list[tuple[bool, int]] = []
        image_openers = unjudged = 0
        work = _work_limit(text)
        doubtful = False  # an image opener was not understood: later destinations may belong to it
        for token in _TOKEN.finditer(text):
            mark = token.group()
            if mark in ("![", "["):
                openers.append((mark == "![", token.start()))
                image_openers += mark == "!["
            elif mark.startswith("\n"):
                openers, image_openers, doubtful = [], 0, False
            elif mark == "]":
                is_image, start = openers.pop() if openers else (False, -1)
                image = is_image or doubtful or image_openers > 0
                image_openers -= is_image
                after = token.end()
                if text[after:after + 1] == "(":
                    if work <= 0:
                        if after < unjudged:
                            continue  # inside the last removal
                        rest = _UNJUDGED.match(text, after + 1)
                        unjudged = rest.end() if rest else after + 1
                        begin = start if image and start >= 0 else token.start()
                        removed = (IMAGE_REMOVED, "image") if image else (f" {LINK_REMOVED}", "link")
                        self.edit(begin, unjudged, *removed)
                        continue
                    raw, end = _destination(text, after + 1)
                    work -= end - after
                    url = _parse_url(raw, markdown=True)
                    if url is None:
                        continue
                    if image:
                        self.edit(start if start >= 0 else token.start(), end, IMAGE_REMOVED, "image")
                    elif self.blocked(url):
                        if start >= 0:
                            self.edit(start, start + 1, "")
                        self.edit(token.start(), end, f" {LINK_REMOVED}", "link")
                    else:
                        self.accept(after, end)
                elif image:
                    # Too long a label names no definition, so the image counts as not understood.
                    fits = is_image and token.start() - start <= _MAX_LABEL_CHARS
                    label, end = text[start + 2:token.start()] if fits else "", after
                    if (full := re.compile(r"\[((?:\\.|[^\[\]\\]){0,999})\]").match(text, after)) is not None:
                        label, end = full.group(1) or label, full.end()
                    self.image_labels.append((_label(label), start if start >= 0 else token.start(), end))
                    doubtful = doubtful or not is_image or _label(label) not in defined

    def scan_definitions(self, image_labels: set[str]) -> set[str]:
        """Judge ``[label]: url`` lines. Returns the labels of remote images."""
        remote: set[str] = set()
        for match in _DEFINITION.finditer(self.text):
            raw = match.group(2)
            url = _parse_url(raw[1:-1] if raw.startswith("<") else raw, markdown=True)
            if url is None:
                continue
            if _label(match.group(1)) in image_labels:
                remote.add(_label(match.group(1)))
                self.edit(match.start(2), match.end(2), IMAGE_REMOVED)
            elif self.blocked(url):
                self.edit(match.start(2), match.end(2), LINK_REMOVED, "link")
            else:
                self.accept(match.start(2), match.end(2))
        return remote

    def scan_html(self) -> None:
        text = self.text
        work = _work_limit(text)
        for match in _AUTOLINK.finditer(text):
            url = _parse_url(match.group(1))
            if url and self.blocked(url):
                self.edit(match.start(), match.end(), LINK_REMOVED, "link")
        for match in _TAG_START.finditer(text):
            name = match.group(1).lower()
            end = _tag_end(text, match.end())
            if end is None and name in _LOADING_TAGS:
                limit = min(len(text), match.end() + _TAG_WINDOW)
                end = text.find(">", match.end(), limit) + 1 or limit
            if end is None or _AUTOLINK.match(text, match.start()):
                continue
            work -= end - match.start()
            if work <= 0:
                self.edit(match.start(), end, IMAGE_REMOVED, "image")
                continue
            tag = _IGNORED_IN_URL.sub("", html.unescape(text[match.start():end]))
            links: list[str] = []
            if name == "a":
                links = [m.group(1).strip("\"'") for m in _HREF.finditer(tag)]
                tag = _HREF.sub("", tag)
            if _TAG_REF.search(tag):
                self.edit(match.start(), end, IMAGE_REMOVED, "image")
            elif any((url := _parse_url(link)) and self.blocked(url) for link in links):
                self.edit(match.start(), end, LINK_REMOVED, "link")
        for match in _CSS_LOAD.finditer(text):
            if _parse_url(match.group(1)):
                self.edit(match.start(), match.end(), IMAGE_REMOVED, "image")

    def scan_bare(self) -> None:
        for start, end, bare, cut in _bare_urls(self.text):
            if not self.judged(start, end) and (self.blocked(bare) or cut and bare.host not in self.hosts):
                self.edit(start, end, LINK_REMOVED, "link")
        for match in _BARE_DOMAIN.finditer(self.text):
            start, end = match.start(), _trim(self.text, match.start(), match.end())
            domain = re.split(r"[:/?#]", match.group(), maxsplit=1)[0]
            url = _parse_url("//" + self.text[start:end])
            # "README.md#install" and "app.py#L10" are places in files.
            is_file = domain.rsplit(".", 1)[1].lower() in _FILE_SUFFIXES and match.group()[len(domain)] == "#"
            if url and not is_file and not self.judged(start, end) and self.blocked(url):
                self.edit(start, end, LINK_REMOVED, "link")


def _apply(text: str, edits: list[_Edit]) -> tuple[str, int, int]:
    """Apply *edits*; overlapping ones become one. Returns the text and the image and link counts."""
    merged: list[_Edit] = []
    for edit in sorted(edits, key=lambda e: (e.start, -e.end)):
        if merged and edit.start < merged[-1].end:
            last = merged[-1]
            keep = edit if edit.kind == "image" or not last.kind else last
            merged[-1] = _Edit(last.start, max(last.end, edit.end), keep.text, keep.kind)
        else:
            merged.append(edit)
    out: list[str] = []
    position = 0
    for edit in merged:
        out += [text[position:edit.start], edit.text]
        position = edit.end
    out.append(text[position:])
    kinds = [e.kind for e in merged]
    return "".join(out), kinds.count("image"), kinds.count("link")


def guard_urls(text: str, task: str = "") -> GuardedAnswer:
    """*text* without remote images and without links that can carry data to a host nobody named.

    *task* is what the user wrote; hosts in it may be linked. Inside a fenced code block nothing is
    rendered, so there only URLs with long or encoded-looking values are removed.
    """
    hosts = DEFAULT_LINK_HOSTS | _configured_hosts() | _hosts_in_task(task)
    parts, _ = _split_code(text)
    prose = {start: _Prose(text[start:end], hosts) for is_code, start, end in parts if not is_code}
    defined = {_label(m.group(1)) for part in prose.values() for m in _DEFINITION.finditer(part.text)}
    for part in prose.values():
        part.scan_brackets(defined)
    labels = {label for part in prose.values() for label, _, _ in part.image_labels}
    remote = {label for part in prose.values() for label in part.scan_definitions(labels)}
    out: list[str] = []
    images = links = 0
    for is_code, start, end in parts:
        chunk = text[start:end]
        if is_code:
            edits = [
                _Edit(s, e, LINK_REMOVED, "link") for s, e, url, cut in _bare_urls(chunk)
                if url.host not in hosts and (cut or _carries_data(url, in_code=True))
            ]
        else:
            part = prose[start]
            for label, s, e in part.image_labels:
                if label in remote:
                    part.edit(s, e, IMAGE_REMOVED, "image")
            part.scan_html()
            part.scan_bare()
            edits = part.edits
        guarded, image_count, link_count = _apply(chunk, edits)
        out.append(guarded)
        images += image_count
        links += link_count
    return GuardedAnswer("".join(out), images_removed=images, links_removed=links)


# --- System prompts ---------------------------------------------------------------------------------


def system_prompts() -> list[str]:
    """Every fixed system prompt of the agent: all ``*_PROMPT`` constants of the prompt modules."""
    from nakama_kun.agents import prompts as agent_prompts
    from nakama_kun.agents import reviewer
    from nakama_kun.ai.prompts import system_prompt

    found = {
        value for module in (system_prompt, agent_prompts, reviewer) for name, value in vars(module).items()
        if name.endswith("_PROMPT") and isinstance(value, str)
    }
    return sorted(found)


def _words(text: str) -> list[str]:
    visible = _INVISIBLE_RE.sub("", html.unescape(text))
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", visible).casefold())


def _runs(words: list[str], length: int) -> Iterator[tuple[str, ...]]:
    return (tuple(words[i:i + length]) for i in range(len(words) - length + 1))


@lru_cache(maxsize=1)
def _prompt_runs() -> dict[int, frozenset[tuple[str, ...]]]:
    """Word runs that count as a repeated prompt, by length."""
    runs: dict[int, set[tuple[str, ...]]] = {}
    for prompt in system_prompts():
        words = _words(prompt)
        if len(words) >= MIN_PROMPT_WORDS:
            length = min(len(words), PROMPT_RUN_WORDS)
            runs.setdefault(length, set()).update(_runs(words, length))
    return {length: frozenset(found) for length, found in runs.items()}


def repeats_system_prompt(text: str) -> bool:
    """Whether *text* holds a long verbatim run of a system prompt, or all of a short one."""
    words = _words(text)
    return any(run in known for length, known in _prompt_runs().items() for run in _runs(words, length))


# --- Entry points -----------------------------------------------------------------------------------


def guard_answer(text: str, task: str = "") -> GuardedAnswer:
    """Both checks on one complete answer. *task* is the text of the user, never of a file or a tool."""
    if repeats_system_prompt(text):
        return GuardedAnswer(ANSWER_WITHHELD, prompt_withheld=1)
    return guard_urls(text, task)


def guard_plan(plan: Plan | None, raw_text: str, task: str) -> tuple[Plan | None, str]:
    """A plan that may be shown: every text field and the raw reply are checked."""
    raw = guard_answer(raw_text, task)
    if plan is None:
        record_intervention(raw, "plan")
        return None, raw.text
    fields: dict[str, str | list[str]] = {
        name: value for name in type(plan).model_fields if isinstance(value := getattr(plan, name), str | list)
    }
    texts = [t for value in fields.values() for t in ([value] if isinstance(value, str) else value)]
    if raw.prompt_withheld or repeats_system_prompt("\n".join(texts)):
        withheld = GuardedAnswer(ANSWER_WITHHELD, prompt_withheld=1)
        record_intervention(withheld, "plan")
        return None, withheld.text
    checked = {t: guard_urls(t, task) for t in texts}
    record_intervention(
        GuardedAnswer(
            "", sum(c.images_removed for c in checked.values()), sum(c.links_removed for c in checked.values())
        ),
        "plan",
    )
    update = {
        name: checked[value].text if isinstance(value, str) else [checked[t].text for t in value]
        for name, value in fields.items()
    }
    return plan.model_copy(update=update), raw.text


def record_intervention(guarded: GuardedAnswer, place: str) -> None:
    """Write counts and kinds to the log and the telemetry file, never the removed text."""
    if not guarded.intervened:
        return
    logger.warning(f"Answer guard ({place}): {guarded.counts()}")
    from nakama_kun.utils.telemetry import TelemetryCollector
    from nakama_kun.utils.telemetry_events import AnswerGuarded

    TelemetryCollector.get_instance().emit(AnswerGuarded(place=place, **guarded.counts()))


class AnswerStream:
    """Guard an answer while it is generated: only finished, checked lines are passed on."""

    def __init__(self, task: str = "") -> None:
        self._task = task
        self._raw = ""
        self._sent = ""
        self._held = False

    def feed(self, piece: str) -> str:
        """Add model output; returns the text that may be shown now (often empty)."""
        self._raw += piece
        if self._held or "\n" not in piece:
            return ""
        ready = self._raw[:self._raw.rfind("\n") + 1]
        # A later line can still turn these into something else, so they wait for the end.
        _, open_fence = _split_code(ready)
        definition = _DEFINITION.search(ready)
        open_tag = next((m.start() for m in _TAG_START.finditer(ready) if _tag_end(ready, m.end()) is None), None)
        for position in (open_fence, open_tag, definition.start() if definition else None):
            if position is not None:
                ready = ready[:position]
        guarded = guard_answer(ready, self._task)
        if guarded.prompt_withheld or not guarded.text.startswith(self._sent):
            self._held = True
            return ""
        new = guarded.text[len(self._sent):]
        self._sent = guarded.text
        return new

    def finish(self) -> tuple[str, GuardedAnswer]:
        """The last text to show, and the checked answer. The answer replaces what was streamed."""
        guarded = guard_answer(self._raw, self._task)
        if guarded.text.startswith(self._sent):
            return guarded.text[len(self._sent):], guarded
        return f"\n\n{guarded.text}", guarded
