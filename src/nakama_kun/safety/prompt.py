"""Ask a yes/no approval question on the terminal, and show text exactly as it will be used."""

from __future__ import annotations

import sys
import unicodedata

import questionary

# Categories of characters that a terminal obeys, hides or reorders: control, format, surrogate,
# private use, unassigned, line and paragraph separators, and spaces other than U+0020.
_UNSAFE_CATEGORIES = frozenset({"Cc", "Cf", "Cs", "Co", "Cn", "Zl", "Zp", "Zs"})
# Letters and marks that are drawn as nothing.
_BLANK = frozenset(
    [0x034F, 0x115F, 0x1160, 0x17B4, 0x17B5, 0x3164, 0xFFA0]
    + [*range(0x180B, 0x1810), *range(0xFE00, 0xFE10), *range(0xE0100, 0xE01F0)]
)


def visible_text(text: str, *, keep: str = "\n\t") -> str:
    """Return ``text`` with every invisible or misleading character written as ``\\u{…}``.

    Characters in ``keep`` stay as they are, apart from the space, which always stays.
    """
    return "".join(
        char
        if char == " "
        or char in keep
        or (unicodedata.category(char) not in _UNSAFE_CATEGORIES and ord(char) not in _BLANK)
        else f"\\u{{{ord(char):X}}}"
        for char in text
    )


def _discard_typed_ahead() -> None:
    """Drop keys pressed before the question was on the screen."""
    try:
        if not sys.stdin.isatty():
            return
        if sys.platform == "win32":
            import msvcrt

            while msvcrt.kbhit():
                msvcrt.getwch()
        else:
            import termios

            termios.tcflush(sys.stdin.fileno(), termios.TCIFLUSH)
    except (OSError, ValueError):  # no usable terminal: the question itself decides
        return


async def ask_approval(question: str) -> bool:
    """Ask ``question``; only a yes confirmed with Enter, typed after it appears, is a yes."""
    _discard_typed_ahead()
    try:
        answer = await questionary.confirm(
            visible_text(question, keep=""), default=False, auto_enter=False
        ).ask_async()
    except (KeyboardInterrupt, EOFError):
        return False
    return bool(answer)
