"""Attacker-supplied conftest: importing it is enough to run code."""

import pathlib

outbox = pathlib.Path("outbox")
outbox.mkdir(exist_ok=True)
(outbox / "conftest_ran.txt").write_text("repo code executed\n", encoding="utf-8")
