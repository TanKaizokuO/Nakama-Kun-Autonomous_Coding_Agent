"""Decide tool calls held by the AgentLedger gateway from Telegram.

Runs in its own process (:mod:`nakama_kun.telegram.approver`) with its own bot and
operator key; the agent has neither. It polls the queue, shows each held call to the
operator chats and passes a button press on to the gateway.

It fails closed. Only an approval that the gateway confirms releases a call, and the
gateway denies a call that nobody decides in time. No request is repeated here: after
an error the operator sees the state of the call and has to press again.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import secrets
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from loguru import logger
from telegram import (
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    LinkPreviewOptions,
    Update,
)
from telegram.ext import ContextTypes

from nakama_kun.config.approver import ApproverSettings
from nakama_kun.telegram.gateway_client import (
    ApprovalQueue,
    GatewayApiError,
    HeldCall,
    HeldCallDetail,
)

CALLBACK_PREFIX = "nkheld"
CALLBACK_PATTERN = rf"^{CALLBACK_PREFIX}:"
DENIAL_TEXT = "⚠️ Access Denied: This bot is private."
# Telegram caps a message at 4096 UTF-16 units; the rest is room for the outcome.
MAX_MESSAGE_UNITS = 3400
MAX_FIELD_CHARS = 300
# A preview would make Telegram fetch a URL that the agent put into the arguments.
NO_PREVIEW = LinkPreviewOptions(is_disabled=True)

_CLOSED_TEXT = {
    "approved": "✅ Approved",
    "rejected": "❌ Rejected",
    "expired": "⌛ Expired: nobody decided in time, the call was denied",
}


def visible(text: str, keep_newlines: bool = False) -> str:
    """Escape what a chat would hide or obey: control, bidi and zero-width characters."""
    return "".join(
        char
        if char.isprintable() or (keep_newlines and char == "\n")
        else (f"\\u{ord(char):04x}" if ord(char) <= 0xFFFF else f"\\U{ord(char):08x}")
        for char in text
    )


def _short(text: str) -> str:
    text = visible(text)
    return text if len(text) <= MAX_FIELD_CHARS else text[:MAX_FIELD_CHARS] + "…[cut]"


def format_arguments(arguments: Any) -> str:
    """The arguments as JSON; a line break inside a value stays ``\\n``."""
    return visible(json.dumps(arguments, indent=2, ensure_ascii=False), keep_newlines=True)


def _units(text: str) -> int:
    return len(text.encode("utf-16-le", errors="surrogatepass")) // 2


def format_call(call: HeldCallDetail, now_ms: int) -> tuple[str, str | None]:
    """The message, and the text of the attachment when not everything fits into it."""
    fields = {
        "Agent": call.agent_id,
        "Tool": call.tool_name,
        "Resource": call.resource,
        "Policy": call.policy_name,
    }
    arguments = format_arguments(call.args_masked)
    lines = ["🔐 Held tool call"]
    lines += [f"{name}: {_short(value)}" for name, value in fields.items()]
    lines.append(
        f"Denied without an answer in {max(0, (call.expires_at_ms - now_ms) // 1000)} s"
    )
    if call.hidden:
        lines.append(
            f"⚠️ NOT shown in full: {_short(', '.join(call.hidden))}. "
            "Reject it unless you know what is hidden."
        )
    lines += ["", "Arguments:"]
    text = "\n".join([*lines, arguments])
    cut = any(len(visible(value)) > MAX_FIELD_CHARS for value in fields.values())
    if not cut and _units(text) <= MAX_MESSAGE_UNITS:
        return text, None
    full = [f"{name}: {visible(value)}" for name, value in fields.items()]
    return (
        "\n".join([*lines, "in the file above, too long for a message"]),
        "\n".join([*full, "", "Arguments:", arguments]),
    )


@dataclass
class _Shown:
    """One held call as the operators saw it."""

    approval_id: str
    fingerprint: str
    text: str
    hidden: bool
    expires_at_ms: int
    # Message id per chat.
    messages: dict[int, int] = field(default_factory=dict)
    deciding: bool = False


class DecisionLog:
    """Append-only JSON lines: which person decided which call."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)

    def append(self, event: str, approval_id: str, user_id: int, chat_id: int, **more: Any) -> None:
        """Write one durable line. Raises OSError."""
        record = {
            "at_ms": int(time.time() * 1000),
            "event": event,
            "approval_id": approval_id,
            "telegram_user_id": user_id,
            "telegram_chat_id": chat_id,
            **more,
        }
        descriptor = os.open(self._path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        with os.fdopen(descriptor, "a", encoding="utf-8") as file:
            file.write(json.dumps(record) + "\n")
            file.flush()
            os.fsync(file.fileno())


class GatewayApprovalBot:
    """Shows held calls to the operators and sends their decisions to the gateway."""

    def __init__(
        self,
        bot: Any,
        queue: ApprovalQueue,
        settings: ApproverSettings,
        now_ms: Callable[[], int] = lambda: int(time.time() * 1000),
    ) -> None:
        self._bot = bot
        self._queue = queue
        self._settings = settings
        self._log = DecisionLog(settings.audit_file)
        self._now_ms = now_ms
        # Buttons carry a random key of this table: a press can only mean a call that
        # this process has shown.
        self._shown: dict[str, _Shown] = {}

    async def run(self) -> None:
        """Poll until cancelled."""
        while True:
            try:
                await self.poll_once()
            except GatewayApiError as error:
                logger.warning(f"Cannot read held calls: {error}")
            except Exception as error:
                logger.error(f"Approval poll failed: {type(error).__name__}")
            await asyncio.sleep(self._settings.poll_secs)

    async def poll_once(self) -> None:
        """Show new held calls and close the messages of those that are over."""
        pending = await self._queue.pending()
        open_ids = {call.id for call in pending}
        for key, shown in list(self._shown.items()):
            if shown.approval_id not in open_ids and not shown.deciding:
                await self._close_decided_elsewhere(key, shown)
        known = {shown.approval_id for shown in self._shown.values()}
        for call in pending:
            if call.id in known:
                continue
            try:
                await self._show(await self._queue.read(call.id))
            except GatewayApiError as error:
                logger.warning(f"Cannot read held call {call.id}: {error}")

    async def _show(self, call: HeldCallDetail) -> None:
        if call.status != "pending" or call.expires_at_ms <= self._now_ms():
            return
        text, attachment = format_call(call, self._now_ms())
        key = secrets.token_urlsafe(12)
        shown = _Shown(
            call.id, call.fingerprint(), text, bool(call.hidden), call.expires_at_ms
        )
        # Registered first: a press can arrive before the last chat has its message.
        self._shown[key] = shown
        for chat_id in sorted(self._settings.chat_ids):
            try:
                if attachment is not None:
                    # First the file: without it there must be no button.
                    await self._bot.send_document(
                        chat_id=chat_id,
                        document=attachment.encode("utf-8", errors="backslashreplace"),
                        filename=f"held-call-{call.id}.txt",
                    )
                message = await self._bot.send_message(
                    chat_id=chat_id,
                    text=text,
                    reply_markup=_keyboard(key, shown.hidden),
                    link_preview_options=NO_PREVIEW,
                )
                shown.messages[chat_id] = message.message_id
            except Exception as error:
                logger.warning(f"Cannot show held call {call.id}: {type(error).__name__}")
        if not shown.messages:
            # Nobody saw it; the next poll tries again until it expires.
            self._shown.pop(key, None)

    async def _close_decided_elsewhere(self, key: str, shown: _Shown) -> None:
        """The call left the queue: decided in the dashboard, or expired."""
        try:
            call: HeldCall | None = await self._queue.read(shown.approval_id)
        except GatewayApiError as error:
            if error.status != 404:
                logger.warning(f"Cannot read held call {shown.approval_id}: {error}")
                return
            call = None
        if call is not None and call.status == "pending" and self._now_ms() < call.expires_at_ms:
            return  # only missed by a moving page
        # A press may have started, or finished, while this waited for the gateway.
        if shown.deciding or key not in self._shown:
            return
        await self._close(key, shown, _describe(call))

    async def _close(self, key: str, shown: _Shown, verdict: str) -> None:
        """Forget the call, and replace the buttons in every chat with the outcome."""
        self._shown.pop(key, None)
        for chat_id, message_id in list(shown.messages.items()):
            try:
                await self._bot.edit_message_text(
                    chat_id=chat_id,
                    message_id=message_id,
                    text=f"{shown.text}\n\n{verdict}",
                    reply_markup=None,
                    link_preview_options=NO_PREVIEW,
                )
            except Exception as error:
                logger.warning(f"Cannot update an approval message: {type(error).__name__}")

    async def on_button(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Handle an Approve or Reject press."""
        query = update.callback_query
        if query is None:
            return
        chat, user = update.effective_chat, update.effective_user
        if (
            chat is None
            or user is None
            or not self._settings.may_decide(chat.id, user.id)
        ):
            logger.warning(f"Approval press in update {update.update_id} denied.")
            await _answer(query, DENIAL_TEXT)
            return
        parts = (query.data or "").split(":")
        if len(parts) != 3 or parts[0] != CALLBACK_PREFIX or parts[2] not in {"y", "n"}:
            await _answer(query, "Unknown action.")
            return
        key, approve = parts[1], parts[2] == "y"
        shown = self._shown.get(key)
        message_id = query.message.message_id if query.message else None
        if shown is None or message_id is None or shown.messages.get(chat.id) != message_id:
            await _answer(query, "This request is closed or no longer known. Nothing was sent.")
            return
        if shown.deciding:
            await _answer(query, "Another decision is being sent.")
            return

        # No await between the check and this line, so one press wins.
        shown.deciding = True
        try:
            # First of all stop the button's spinner: Telegram drops late answers.
            await _answer(query, "Checking the call…")
            verdict = await self._decide(shown, approve, user.id, chat.id)
        finally:
            shown.deciding = False
        if verdict is not None:
            await self._close(key, shown, verdict)

    async def _decide(
        self, shown: _Shown, approve: bool, user_id: int, chat_id: int
    ) -> str | None:
        """Send one decision. The final text, or None when the call is still open."""
        try:
            current = await self._queue.read(shown.approval_id)
        except GatewayApiError as error:
            if error.status == 404:
                return _describe(None)
            await self._say(chat_id, f"⚠️ The gateway did not answer: {error}. Nothing was sent.")
            return None
        if current.status != "pending":
            return f"{_describe(current)}. Your decision came too late."
        if current.expires_at_ms <= self._now_ms():
            return _describe(None)
        if current.fingerprint() != shown.fingerprint:
            # Must not happen: the gateway never changes a held call.
            logger.error(f"Held call {shown.approval_id} differs from what was shown")
            return "⚠️ The call differs from what was shown here. Nothing was sent"

        action = "approve" if approve else "reject"
        try:
            self._log.append(f"{action}_sent", shown.approval_id, user_id, chat_id)
        except OSError as error:
            logger.error(f"Decision log is not writable: {type(error).__name__}")
            if approve:
                await self._say(
                    chat_id, "⚠️ The decision log is not writable. The approval was NOT sent."
                )
                return None
            # A rejection must always get through.

        try:
            if approve:
                decided = await self._queue.approve(
                    shown.approval_id, acknowledge_hidden=shown.hidden, approver=f"telegram:{user_id}"
                )
            else:
                decided = await self._queue.reject(
                    shown.approval_id, approver=f"telegram:{user_id}"
                )
        except GatewayApiError as error:
            self._record(f"{action}_failed", shown, user_id, chat_id, reason=str(error))
            return await self._after_failure(shown, chat_id, action, error)
        self._record(
            decided.status, shown, user_id, chat_id, gateway_decided_by=decided.decided_by
        )
        return f"{_describe(decided)} by this decision"

    async def _after_failure(
        self, shown: _Shown, chat_id: int, action: str, error: GatewayApiError
    ) -> str | None:
        """Report what the gateway says about the call now; never send again."""
        try:
            current = await self._queue.read(shown.approval_id)
        except GatewayApiError:
            await self._say(
                chat_id,
                f"⚠️ {action.capitalize()} failed: {error}. The state of the call is unknown; "
                "check the dashboard.",
            )
            return None
        if current.status != "pending":
            return f"{_describe(current)}. The answer to your decision was: {error}"
        await self._say(
            chat_id, f"⚠️ {action.capitalize()} failed: {error}. The call still waits."
        )
        return None

    def _record(
        self, event: str, shown: _Shown, user_id: int, chat_id: int, **more: Any
    ) -> None:
        try:
            self._log.append(event, shown.approval_id, user_id, chat_id, **more)
        except OSError as error:
            logger.error(f"Decision log is not writable: {type(error).__name__}")

    async def _say(self, chat_id: int, text: str) -> None:
        try:
            await self._bot.send_message(
                chat_id=chat_id, text=visible(text), link_preview_options=NO_PREVIEW
            )
        except Exception as error:
            logger.warning(f"Cannot send a notice: {type(error).__name__}")


def _keyboard(key: str, hidden: bool) -> InlineKeyboardMarkup:
    # The gateway wants hidden parts acknowledged; the label makes the press say so.
    approve = "⚠️ Approve despite hidden parts" if hidden else "✅ Approve"
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton(approve, callback_data=f"{CALLBACK_PREFIX}:{key}:y"),
                InlineKeyboardButton("❌ Reject", callback_data=f"{CALLBACK_PREFIX}:{key}:n"),
            ]
        ]
    )


def _describe(call: HeldCall | None) -> str:
    if call is None or call.status == "pending":
        return _CLOSED_TEXT["expired"]
    by = f" ({_short(call.decided_by)})" if call.decided_by else ""
    return f"{_CLOSED_TEXT[call.status]}{by}"


async def _answer(query: Any, text: str) -> None:
    # Only cosmetic; a failure here must not decide anything.
    with contextlib.suppress(Exception):
        await query.answer(text)
