"""``python -m nakama_kun.telegram.approver``: the gateway approval bot as a process.

Run it apart from the agent, as another user or in another container: it holds the
operator key, and whoever has that key can approve any held call.
"""

from __future__ import annotations

import asyncio
import contextlib
import signal
import sys

from pydantic import ValidationError
from telegram import Update
from telegram.error import TelegramError
from telegram.ext import ApplicationBuilder, CallbackQueryHandler

from nakama_kun.config.approver import ApproverSettings
from nakama_kun.telegram.gateway_approvals import CALLBACK_PATTERN, GatewayApprovalBot
from nakama_kun.telegram.gateway_client import ApprovalQueue


async def serve(settings: ApproverSettings) -> None:
    """Run until cancelled."""
    token = settings.read_bot_token().get_secret_value()
    async with ApprovalQueue(settings.gateway_url, settings.read_operator_key()) as queue:
        application = ApplicationBuilder().token(token).build()
        approver = GatewayApprovalBot(application.bot, queue, settings)
        # block=False: a slow gateway must not hold up the next press.
        application.add_handler(
            CallbackQueryHandler(approver.on_button, pattern=CALLBACK_PATTERN, block=False)
        )
        updater = application.updater
        if updater is None:
            raise RuntimeError("the Telegram application has no updater")
        async with application:
            await application.start()
            # Presses made while nobody listened belong to messages of an earlier run.
            await updater.start_polling(
                allowed_updates=[Update.CALLBACK_QUERY], drop_pending_updates=True
            )
            try:
                await approver.run()
            finally:
                await updater.stop()
                await application.stop()


async def _main(settings: ApproverSettings) -> None:
    task = asyncio.current_task()
    if task is not None:
        with contextlib.suppress(NotImplementedError):
            asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, task.cancel)
    await serve(settings)


def main() -> None:
    try:
        settings = ApproverSettings()  # type: ignore[call-arg]  # read from the environment
        settings.read_bot_token()
        settings.read_operator_key()
    except ValidationError as error:
        # Names and reasons only: the default text repeats the values.
        problems = [f"{item['loc'][0]}: {item['msg']}" for item in error.errors()]
        sys.exit("approver: " + "; ".join(problems))
    except ValueError as error:
        sys.exit(f"approver: {error}")
    try:
        asyncio.run(_main(settings))
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    except TelegramError as error:
        # Without its text: for a rejected token it repeats the token.
        sys.exit(f"approver: Telegram failed: {type(error).__name__}")


if __name__ == "__main__":
    main()
