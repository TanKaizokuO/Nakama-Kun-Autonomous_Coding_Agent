"""A write that was refused is not reported as a created or modified file."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from nakama_kun.orchestration import verification


def _write(success: bool) -> dict[str, Any]:
    return {
        "tool": "write_file",
        "arguments": {"path": "a.txt", "content": "new\n"},
        "success": success,
        "content": "ok" if success else "rejected by the user",
    }


@pytest.mark.parametrize("later_success", [False, True])
def test_only_a_write_that_happened_counts(tmp_path: Path, later_success: bool) -> None:
    (tmp_path / "a.txt").write_text("new\n" if later_success else "old\n")
    entries = [_write(False)] + ([_write(True)] if later_success else [])
    report = verification.VerificationLayer(str(tmp_path)).run({"tool_results": entries})
    assert len(report.files_created) + len(report.files_modified) == int(later_success)
    assert [check.exists for check in report.existence_checks] == [True]
