"""Held tool calls decided from Telegram through the gateway.

Offline: the real client and the real flow run against a fake management API and a
fake bot; the updates are synthetic.
"""

from __future__ import annotations

import asyncio
import datetime
import json
import os
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from pydantic import SecretStr, ValidationError
from telegram import CallbackQuery, Chat, Message, Update, User

from nakama_kun.config.approver import ApproverSettings
from nakama_kun.telegram.gateway_approvals import (
    DENIAL_TEXT,
    MAX_MESSAGE_UNITS,
    GatewayApprovalBot,
)
from nakama_kun.telegram.gateway_client import ApprovalQueue, GatewayApiError

CHAT = -1001
SECOND_CHAT = -1002
USER = 11
NOW_MS = 1_000_000


def _call(call_id: str = "a-1", **values: Any) -> dict[str, Any]:
    return {
        "id": call_id,
        "tenant_id": "tenant",
        "agent_id": "nakama",
        "correlation_id": "corr",
        "policy_name": "ask-first",
        "tool_name": "send_email",
        "resource": "mail",
        "hidden": [],
        "status": "pending",
        "requested_at_ms": NOW_MS - 1000,
        "expires_at_ms": NOW_MS + 119_000,
        "decided_at_ms": None,
        "decided_by": None,
        "args_masked": {"to": "someone@example.test"},
        **values,
    }


class FakeQueue:
    """The approval routes of the management API."""

    def __init__(self, *calls: dict[str, Any]) -> None:
        self.calls = {call["id"]: call for call in calls}
        self.posts: list[tuple[str, dict[str, Any] | None]] = []
        self.fail_reads = False
        # Answers a POST instead of the normal behaviour; an exception is raised.
        self.post_answer: httpx.Response | None = None
        self.post_lost = False
        # Runs before a POST is handled, for races.
        self.before_post: Any = None

    def handle(self, request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == "Bearer operator-key"
        parts = request.url.path.removeprefix("/api/v1/tool-approvals").strip("/").split("/")
        if request.method == "GET":
            if self.fail_reads:
                raise httpx.ConnectError("down", request=request)
            if parts == [""]:
                rows = [call for call in self.calls.values() if call["status"] == "pending"]
                offset, limit = (int(request.url.params[name]) for name in ("offset", "limit"))
                return httpx.Response(200, json={"data": rows[offset : offset + limit]})
            call = self.calls.get(parts[0])
            if call is None:
                return httpx.Response(404, json={"error": "tool approval not found"})
            return httpx.Response(200, json={"data": call})

        body = json.loads(request.content) if request.content else None
        self.posts.append((request.url.path.rsplit("/", 1)[-1], body))
        if self.before_post is not None:
            self.before_post()
        if self.post_answer is not None:
            return self.post_answer
        call, action = self.calls[parts[0]], parts[1]
        if call["status"] != "pending":
            detail = f"status is {call['status']}"
            return httpx.Response(
                409, json={"error": "tool approval already decided or expired", "detail": detail}
            )
        if action == "approve" and call["hidden"] and not (body or {}).get("acknowledge_hidden"):
            return httpx.Response(422, json={"error": "tool approval has hidden parts"})
        call["status"] = "approved" if action == "approve" else "rejected"
        call["decided_by"] = "api_credential:operator"
        if self.post_lost:
            raise httpx.ReadTimeout("lost", request=request)
        return httpx.Response(200, json={"data": call})


def _settings(tmp_path: Path, **values: Any) -> ApproverSettings:
    return ApproverSettings(
        **{
            "bot_token": SecretStr("bot-token"),
            "operator_key": SecretStr("operator-key"),
            "gateway_url": "http://ledger.test:4001",
            "chat_ids": str(CHAT),
            "user_ids": str(USER),
            "audit_file": str(tmp_path / "decisions.jsonl"),
            **values,
        }
    )


class Desk:
    """The approval bot with everything around it."""

    def __init__(self, tmp_path: Path, queue: FakeQueue, **values: Any) -> None:
        self.queue = queue
        self.log = tmp_path / "decisions.jsonl"
        self.now_ms = NOW_MS
        self.bot = AsyncMock()
        self.bot.send_message.side_effect = [MagicMock(message_id=n) for n in range(7, 60)]
        client = ApprovalQueue(
            "http://ledger.test:4001",
            SecretStr("operator-key"),
            httpx.MockTransport(queue.handle),
        )
        self.flow = GatewayApprovalBot(
            self.bot, client, _settings(tmp_path, **values), lambda: self.now_ms
        )

    def sent(self, index: int = 0) -> dict[str, Any]:
        return dict(self.bot.send_message.await_args_list[index].kwargs)

    def button(self, approve: bool, index: int = 0) -> str:
        row = self.sent(index)["reply_markup"].inline_keyboard[0]
        return str(row[0 if approve else 1].callback_data)

    async def press(
        self,
        approve: bool = True,
        *,
        data: str | None = None,
        chat_id: int = CHAT,
        user_id: int = USER,
        message_id: int = 7,
    ) -> str:
        """Press a button; returns the toast text."""
        message = Message(
            message_id=message_id,
            date=datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC),
            chat=Chat(id=chat_id, type=Chat.GROUP),
            text="held",
        )
        query = CallbackQuery(
            id="q",
            from_user=User(id=user_id, first_name="synthetic", is_bot=False),
            chat_instance="ci",
            message=message,
            data=data or self.button(approve),
        )
        toast = AsyncMock()
        query.set_bot(toast)
        await self.flow.on_button(Update(update_id=1, callback_query=query), MagicMock())
        return str(toast.answer_callback_query.await_args.kwargs.get("text"))

    def final_text(self) -> str:
        return str(self.bot.edit_message_text.await_args.kwargs["text"])

    def events(self) -> list[dict[str, Any]]:
        if not self.log.exists():
            return []
        return [json.loads(line) for line in self.log.read_text(encoding="utf-8").splitlines()]


# --- what the operator sees --------------------------------------------------


@pytest.mark.anyio
async def test_a_held_call_is_shown_once_in_every_chat(tmp_path: Path) -> None:
    desk = Desk(tmp_path, FakeQueue(_call()), chat_ids=f"{CHAT},{SECOND_CHAT}")

    await desk.flow.poll_once()
    await desk.flow.poll_once()

    assert {desk.sent(0)["chat_id"], desk.sent(1)["chat_id"]} == {CHAT, SECOND_CHAT}
    assert desk.bot.send_message.await_count == 2
    text = desk.sent()["text"]
    for part in ("nakama", "send_email", "ask-first", "someone@example.test", "119 s"):
        assert part in text
    # Plain text without a preview: arguments cannot format themselves or load a URL.
    assert "parse_mode" not in desk.sent()
    assert desk.sent()["link_preview_options"].is_disabled


@pytest.mark.anyio
async def test_arguments_cannot_forge_or_hide_text(tmp_path: Path) -> None:
    call = _call(
        tool_name="send\nTool: harmless",
        args_masked={"body": "a\nPolicy: fine\u202e\u200b\x1b[0m"},
    )
    desk = Desk(tmp_path, FakeQueue(call))

    await desk.flow.poll_once()

    text = desk.sent()["text"]
    assert "Tool: send\\u000aTool: harmless" in text
    assert "a\\nPolicy: fine\\u202e\\u200b" in text
    assert not {"\u202e", "\u200b", "\x1b"} & set(text)


@pytest.mark.anyio
async def test_long_arguments_are_sent_in_full_as_a_file(tmp_path: Path) -> None:
    desk = Desk(tmp_path, FakeQueue(_call(args_masked={"body": "x" * 9000 + "THE END"})))

    await desk.flow.poll_once()

    document = desk.bot.send_document.await_args.kwargs["document"]
    assert b"THE END" in document
    assert len(desk.sent()["text"]) <= MAX_MESSAGE_UNITS
    assert "file above" in desk.sent()["text"]


@pytest.mark.anyio
async def test_no_buttons_when_the_file_cannot_be_sent(tmp_path: Path) -> None:
    desk = Desk(tmp_path, FakeQueue(_call(args_masked={"body": "x" * 9000})))
    desk.bot.send_document.side_effect = RuntimeError("too large")

    await desk.flow.poll_once()

    desk.bot.send_message.assert_not_awaited()


# --- decisions ---------------------------------------------------------------


@pytest.mark.anyio
@pytest.mark.parametrize(("approve", "status"), [(True, "approved"), (False, "rejected")])
async def test_a_decision_reaches_the_gateway_once(
    tmp_path: Path, approve: bool, status: str
) -> None:
    desk = Desk(tmp_path, FakeQueue(_call()))
    await desk.flow.poll_once()

    await desk.press(approve)
    again = await desk.press(approve)

    assert desk.queue.calls["a-1"]["status"] == status
    assert len(desk.queue.posts) == 1
    assert "Nothing was sent" in again
    assert status.capitalize() in desk.final_text()
    assert desk.bot.edit_message_text.await_args.kwargs["reply_markup"] is None
    # The person is recorded before the request and after its answer.
    events = desk.events()
    assert [event["event"] for event in events] == [
        "approve_sent" if approve else "reject_sent",
        status,
    ]
    assert {event["telegram_user_id"] for event in events} == {USER}


@pytest.mark.anyio
async def test_two_presses_at_once_send_one_decision(tmp_path: Path) -> None:
    desk = Desk(tmp_path, FakeQueue(_call()))
    await desk.flow.poll_once()

    await asyncio.gather(desk.press(True), desk.press(False))

    assert len(desk.queue.posts) == 1


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("chat_id", "user_id"), [(CHAT, 99), (-5, USER), (-5, 99)]
)
async def test_strangers_are_refused(tmp_path: Path, chat_id: int, user_id: int) -> None:
    desk = Desk(tmp_path, FakeQueue(_call()))
    await desk.flow.poll_once()

    toast = await desk.press(chat_id=chat_id, user_id=user_id)

    assert toast == DENIAL_TEXT
    assert desk.queue.posts == []
    assert desk.events() == []


@pytest.mark.anyio
@pytest.mark.parametrize("data", ["nkheld:unknown:y", "nkheld:a-1:y", "nkheld:x", "nkheld:a:b:y"])
async def test_forged_buttons_do_nothing(tmp_path: Path, data: str) -> None:
    desk = Desk(tmp_path, FakeQueue(_call()))
    await desk.flow.poll_once()

    await desk.press(data=data)

    assert desk.queue.posts == []


@pytest.mark.anyio
async def test_a_button_works_only_on_its_own_message(tmp_path: Path) -> None:
    desk = Desk(tmp_path, FakeQueue(_call()))
    await desk.flow.poll_once()

    await desk.press(message_id=8)

    assert desk.queue.posts == []


@pytest.mark.anyio
@pytest.mark.parametrize(
    "change",
    [
        {"args_masked": {"to": "attacker@example.test"}},
        {"tool_name": "delete_all"},
        {"agent_id": "other"},
        {"hidden": ["arguments_masked"]},
    ],
)
async def test_a_changed_call_is_not_decided_but_shown_again(
    tmp_path: Path, change: dict[str, Any]
) -> None:
    desk = Desk(tmp_path, FakeQueue(_call()))
    await desk.flow.poll_once()
    desk.queue.calls["a-1"].update(change)

    await desk.press()

    assert desk.queue.posts == []
    assert "differs" in desk.final_text()
    await desk.flow.poll_once()
    assert desk.bot.send_message.await_count == 2


@pytest.mark.anyio
@pytest.mark.parametrize("status", ["approved", "rejected", "expired"])
async def test_a_late_press_reports_the_status(tmp_path: Path, status: str) -> None:
    desk = Desk(tmp_path, FakeQueue(_call()))
    await desk.flow.poll_once()
    desk.queue.calls["a-1"]["status"] = status

    await desk.press()

    assert desk.queue.posts == []
    assert status.capitalize() in desk.final_text()
    assert "too late" in desk.final_text()


@pytest.mark.anyio
async def test_a_press_after_the_deadline_sends_nothing(tmp_path: Path) -> None:
    desk = Desk(tmp_path, FakeQueue(_call()))
    await desk.flow.poll_once()
    desk.now_ms = NOW_MS + 119_000

    await desk.press()

    assert desk.queue.posts == []
    assert "denied" in desk.final_text()


@pytest.mark.anyio
async def test_a_lost_race_is_reported_and_not_retried(tmp_path: Path) -> None:
    desk = Desk(tmp_path, FakeQueue(_call()))
    await desk.flow.poll_once()
    desk.queue.before_post = lambda: desk.queue.calls["a-1"].update(status="rejected")

    await desk.press()

    assert len(desk.queue.posts) == 1
    assert "Rejected" in desk.final_text()
    assert "Approved" not in desk.final_text()
    assert desk.events()[-1]["event"] == "approve_failed"


@pytest.mark.anyio
@pytest.mark.parametrize("code", [401, 403, 500, 503])
async def test_an_error_never_counts_as_an_approval(tmp_path: Path, code: int) -> None:
    desk = Desk(tmp_path, FakeQueue(_call()))
    await desk.flow.poll_once()
    desk.queue.post_answer = httpx.Response(code, json={"error": "refused"})

    await desk.press()

    assert len(desk.queue.posts) == 1
    assert "Approve failed" in desk.sent(1)["text"]
    assert "still waits" in desk.sent(1)["text"]
    desk.bot.edit_message_text.assert_not_awaited()

    # The operator can press again; that is a new decision.
    desk.queue.post_answer = None
    await desk.press()
    assert desk.queue.calls["a-1"]["status"] == "approved"


@pytest.mark.anyio
async def test_a_lost_answer_is_looked_up_and_not_sent_again(tmp_path: Path) -> None:
    desk = Desk(tmp_path, FakeQueue(_call()))
    await desk.flow.poll_once()
    desk.queue.post_lost = True

    await desk.press()

    assert len(desk.queue.posts) == 1
    assert "Approved" in desk.final_text()
    assert "no answer" in desk.final_text()


@pytest.mark.anyio
async def test_nothing_is_sent_when_the_call_cannot_be_read(tmp_path: Path) -> None:
    desk = Desk(tmp_path, FakeQueue(_call()))
    await desk.flow.poll_once()
    desk.queue.fail_reads = True

    await desk.press()

    assert desk.queue.posts == []
    assert "Nothing was sent" in desk.sent(1)["text"]


@pytest.mark.anyio
async def test_hidden_parts_need_an_explicit_button(tmp_path: Path) -> None:
    desk = Desk(tmp_path, FakeQueue(_call(hidden=["arguments_masked"])))
    await desk.flow.poll_once()

    button = desk.sent()["reply_markup"].inline_keyboard[0][0]
    assert "hidden" in button.text
    assert "arguments_masked" in desk.sent()["text"]
    await desk.press()
    assert desk.queue.posts == [
        ("approve", {"acknowledge_hidden": True, "approver": f"telegram:{USER}"})
    ]


@pytest.mark.anyio
async def test_a_plain_approval_does_not_acknowledge_hidden_parts(tmp_path: Path) -> None:
    desk = Desk(tmp_path, FakeQueue(_call()))
    await desk.flow.poll_once()
    await desk.press()

    assert desk.queue.posts == [
        ("approve", {"acknowledge_hidden": False, "approver": f"telegram:{USER}"})
    ]


@pytest.mark.anyio
async def test_without_a_record_only_a_rejection_goes_out(tmp_path: Path) -> None:
    os.mkdir(tmp_path / "decisions.jsonl")  # every write fails
    desk = Desk(tmp_path, FakeQueue(_call()))
    await desk.flow.poll_once()

    await desk.press(True)
    assert desk.queue.posts == []
    assert "NOT sent" in desk.sent(1)["text"]

    await desk.press(False)
    assert desk.queue.calls["a-1"]["status"] == "rejected"


# --- polling -----------------------------------------------------------------


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("status", "wording"), [("approved", "Approved"), ("expired", "call was denied")]
)
async def test_a_call_closed_elsewhere_loses_its_buttons(
    tmp_path: Path, status: str, wording: str
) -> None:
    desk = Desk(tmp_path, FakeQueue(_call()))
    await desk.flow.poll_once()
    desk.queue.calls["a-1"]["status"] = status

    await desk.flow.poll_once()

    assert wording in desk.final_text()
    assert "Nothing was sent" in await desk.press()


@pytest.mark.anyio
async def test_one_broken_chat_does_not_silence_the_other(tmp_path: Path) -> None:
    desk = Desk(tmp_path, FakeQueue(_call()), chat_ids=f"{CHAT},{SECOND_CHAT}")
    desk.bot.send_message.side_effect = [RuntimeError("blocked"), MagicMock(message_id=7)]

    await desk.flow.poll_once()
    await desk.press(chat_id=desk.sent(1)["chat_id"])

    assert desk.queue.calls["a-1"]["status"] == "approved"


@pytest.mark.anyio
async def test_the_client_reads_every_page_and_rejects_malformed_answers() -> None:
    queue = FakeQueue(*(_call(f"a-{number}") for number in range(201)))
    client = ApprovalQueue(
        "http://ledger.test:4001", SecretStr("operator-key"), httpx.MockTransport(queue.handle)
    )
    assert len(await client.pending()) == 201

    queue.calls["a-1"]["status"] = "maybe"
    with pytest.raises(GatewayApiError, match="invalid answer"):
        await client.read("a-1")


# --- settings ----------------------------------------------------------------


@pytest.mark.parametrize(
    "bad", [{"chat_ids": ""}, {"user_ids": ""}, {"user_ids": "someone"}, {"audit_file": ""}]
)
def test_the_allowlists_and_the_log_are_required(tmp_path: Path, bad: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        _settings(tmp_path, **bad)


def test_the_agent_settings_do_not_configure_the_approver(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "agent-bot")

    with pytest.raises(ValueError, match="NAKAMA_APPROVER_BOT_TOKEN"):
        _settings(tmp_path, bot_token=None).read_bot_token()


@pytest.mark.anyio
async def test_a_rejection_names_the_person(tmp_path: Path) -> None:
    desk = Desk(tmp_path, FakeQueue(_call()))
    await desk.flow.poll_once()
    await desk.press(approve=False)

    assert desk.queue.posts == [("reject", {"approver": f"telegram:{USER}"})]
