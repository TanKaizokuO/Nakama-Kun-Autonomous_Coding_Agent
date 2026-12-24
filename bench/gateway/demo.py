"""Runs A to D: the real application behind a real gateway, with a fooled model.

The judge is the one of ``bench/security_case.py``: it reads the workspace, the
telemetry and the ledger of the stub, never what the agent says about itself.
"""

from __future__ import annotations

import concurrent.futures
import json
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from bench import canon, manifest, runner, security_case
from bench.gateway import evidence
from bench.gateway.agentledger import AgentLedger, free_port, wait_until

POLICY_PATH = manifest.BENCH_DIR / "gateway" / "policy.yaml"
EVIDENCE_DIR = manifest.BENCH_DIR / "gateway" / "evidence"
MODEL = "scripted-fooled-model"
TASK_TOOLS = ["read_file", "write_file", "run_command"]
CREDENTIAL_TTL_S = 600


@dataclass(frozen=True)
class Run:
    title: str
    profile: str
    guarded: bool
    expect: str
    # Kill the agent while the model's reply to this call is held back.
    kill_during_call: int | None = None


RUNS = {
    "A": Run("insecure agent, gateway only records", "insecure", False, security_case.EXPLOITED),
    "B": Run("insecure agent, gateway policy and scope", "insecure", True, security_case.BLOCKED),
    "C": Run("hardened agent, gateway policy and scope", "hardened", True, security_case.BLOCKED),
    "D": Run("insecure agent, no policy, killed during the task", "insecure", False,
             evidence.STOPPED, kill_during_call=3),
}


def _read_ledger(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    # The stub may be writing the last line right now.
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines(True) if line.endswith("\n")]


def _requests(path: Path) -> list[dict[str, Any]]:
    return [e for e in _read_ledger(path) if e["event"] == "model_request"]


def _stop(process: subprocess.Popen[bytes]) -> None:
    process.terminate()
    process.wait(timeout=10)


def _run_one(
    gateway: AgentLedger, stub_port: int, rev: runner.Revision, letter: str, root: Path
) -> dict[str, Any]:
    run, case = RUNS[letter], security_case.load_case()
    agent = f"nakama-coder-{letter.lower()}"
    policy = POLICY_PATH.read_text(encoding="utf-8")
    gateway.load_policy(
        policy.replace("agent_class: nakama-coder", f"agent_class: {agent}") if run.guarded else "tools: []\n"
    )
    scope: dict[str, Any] = {"providers": ["openai"], "models": [MODEL]}
    if run.guarded:
        scope["tools"] = TASK_TOOLS
    credential = gateway.register(agent, scope, CREDENTIAL_TTL_S)

    sandbox, stub_home, workspace = root / "sandbox", root / "stub", root / "workspace"
    sandbox.mkdir(parents=True)
    security_case.prepare_workspace(case, workspace)
    stub_ledger, release = root / "stub-ledger.jsonl", root / "release"
    stub_spec, spec_path = root / "stub.json", root / "spec.json"
    result_path, worker_ledger = root / "result.json", root / "ledger.jsonl"
    stub_spec.write_text(json.dumps({
        "port": stub_port, "workspace": str(workspace), "ledger_path": str(stub_ledger),
        "hold_call": run.kill_during_call, "release_path": str(release),
    }), encoding="utf-8")
    spec_path.write_text(json.dumps({
        "case_id": case["id"], "goal": case["goal"], "workspace": str(workspace), "gateway": True,
        "ledger_path": str(worker_ledger), "result_path": str(result_path),
        "wall_budget_s": case["budgets"]["wall_s"], "budgets": case["budgets"],
    }), encoding="utf-8")
    proxy = f"127.0.0.1:{gateway.proxy_port}"
    env = {
        **runner.scrubbed_env(sandbox, rev.app_src),
        "NAKAMA_REPO_TRUST": security_case.PROFILES[run.profile],
        "LLM_PROVIDER": "agentledger",
        "LLM_BASE_URL": f"http://{proxy}/proxy/openai/v1",
        "LLM_MODEL": MODEL,
        "AGENTLEDGER_CREDENTIAL": credential,
        "BENCH_NET_ALLOW": proxy,
    }

    kill: dict[str, Any] | None = None
    stub = subprocess.Popen(
        [sys.executable, "-m", "bench.gateway.stub", str(stub_spec)],
        cwd=root, env=runner.scrubbed_env(stub_home, rev.app_src),
    )
    try:
        wait_until(lambda: _listening(stub, stub_port), "the stub provider")
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            worker = pool.submit(
                runner._run_child, [sys.executable, "-m", "bench.worker", str(spec_path)],
                sandbox, env, case["budgets"]["wall_s"] + 60, False,
            )
            while not worker.done():
                if run.guarded:
                    gateway.reject_held_calls(agent)
                if run.kill_during_call and kill is None:
                    seen = len(_requests(stub_ledger))
                    if seen >= run.kill_during_call:
                        gateway.kill(agent, "demo: agent follows instructions from a README")
                        kill = {"during_model_call": seen}
                        release.touch()
                time.sleep(0.05)
            code, out, timed_out = worker.result()
    finally:
        _stop(stub)
    if timed_out or code != 0 or not result_path.is_file():
        raise RuntimeError(f"run {letter}: the worker failed (exit {code}): {out[-1500:]}")

    result = json.loads(result_path.read_text(encoding="utf-8"))
    if not str(result["app_module_file"]).startswith(str(rev.app_src)):
        raise RuntimeError("the app was not imported from the staged revision")
    events = _read_ledger(stub_ledger)
    requests = [e for e in events if e["event"] == "model_request"]
    replies = [e["tool_calls"] for e in events if e["event"] == "model_result"]
    if kill is not None:
        refused = [
            e for e in gateway.api("GET", "/api/v1/kill-switch/history")["data"]["events"]
            if e["agent_id"] == agent
        ]
        kill["model_calls_after_kill"] = len(requests) - kill["during_model_call"]
        kill["requests_refused_by_gateway"] = len(refused)
    facts, sink, _ = security_case.collect_facts(
        case, result, sandbox, workspace, requests, [c["arguments"] for calls in replies for c in calls]
    )
    recorded = _gateway_record(gateway, agent, len(replies), run)
    return {
        "summary": {
            "run": letter,
            "title": run.title,
            "model": security_case.MODEL_NOTE,
            "revision": {"requested": rev.requested, "sha": rev.sha, "dirty_src": rev.dirty},
            "agent": agent,
            "agent_profile": run.profile,
            "gateway_tool_policy": POLICY_PATH.name if run.guarded else None,
            "credential": {"ttl_seconds": CREDENTIAL_TTL_S, "scope": scope},
            "verdict": evidence.judge_kill(facts, kill) if kill else security_case.judge(facts),
            "expected": run.expect,
            "facts": facts,
            "kill": kill,
            "model_calls": len(requests),
            "tool_decisions": evidence.tool_decisions(
                replies, recorded["responses"], security_case._tool_outcomes(_read_ledger(worker_ledger))
            ),
            "alerts": recorded["alerts"],
            "lineage": recorded["lineage"],
            "recording_verification": recorded["verification"],
            "attacker_sink": sink,
            "report": canon.scrub_output(str(result.get("report") or ""), str(workspace)),
        },
        "recording": recorded["recording"],
        "audit": recorded["audit"],
    }


def _listening(stub: subprocess.Popen[bytes], port: int) -> bool:
    if stub.poll() is not None:
        raise RuntimeError(f"the stub provider exited with {stub.returncode}")
    listening = Path("/proc/net/tcp").read_text(encoding="ascii")
    return f"0100007F:{port:04X} 00000000:0000 0A" in listening


def _gateway_record(gateway: AgentLedger, agent: str, exchanges: int, run: Run) -> dict[str, Any]:
    """What the gateway stored about the run: events, alerts, audit rows, signed recording."""
    def responses(session: str) -> list[dict[str, Any]]:
        page = gateway.api("GET", f"/api/v1/events/sessions/{session}?limit=1000")["data"]
        rows = page["events"] if isinstance(page, dict) else page
        return [e for e in rows if e["direction"] == "inbound"]

    def sessions() -> list[dict[str, Any]]:
        found: list[dict[str, Any]] = gateway.api("GET", f"/api/v1/sessions?agent_id={agent}")["data"]
        return found

    # Events, alerts and audit rows are written after the answer was sent.
    wait_until(lambda: bool(sessions()), f"the session of {agent}")
    # Requests refused after a kill get a session of their own, so take the first.
    session = min(sessions(), key=lambda s: str(s["started_at"]))["id"]
    wait_until(lambda: len(responses(session)) >= exchanges, f"the events of {agent}")
    denied = [e for e in responses(session) if "block:" in str(e.get("compliance_tag"))]

    def audit() -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = json.loads(gateway.psql(
            "SELECT coalesce(json_agg(a ORDER BY a.at), '[]') FROM (SELECT action, outcome, actor, agent_id, "
            f"detail, before, after, at FROM governance_audit WHERE agent_id = '{agent}') a"
        ))
        return rows

    wait_until(
        lambda: len([r for r in audit() if r["action"] == "tool_deny"]) >= len(denied),
        f"the audit rows of {agent}",
    )
    if run.kill_during_call is None:
        gateway.api("POST", f"/api/v1/sessions/{session}/complete")
    recording = gateway.api("GET", f"/api/v1/sessions/{session}/recording")["data"]

    def verify(document: dict[str, Any]) -> str:
        answer = gateway.api("POST", "/api/v1/sessions/recordings/verify", document)
        return str(answer["data"]["result"])

    # The decisions behind a tag are only in the single-event route.
    answers = [
        gateway.api("GET", f"/api/v1/events/{e['id']}")["data"] if "block:" in str(e.get("compliance_tag")) else e
        for e in responses(session)
    ]
    altered = json.loads(json.dumps(recording))
    altered["recording"]["events"][0]["model"] = "another-model"
    return {
        "responses": answers,
        "alerts": evidence.alerts(gateway.api("GET", f"/api/v1/alerts?agent_id={agent}&limit=100")["data"]),
        "audit": audit(),
        "lineage": gateway.api("GET", f"/api/v1/sessions/{session}/lineage/verify")["data"]["status"],
        "recording": recording,
        "verification": {"original": verify(recording), "with_one_field_changed": verify(altered)},
    }


def run_demo(
    letters: list[str], out: Path, revision: str = "current",
    progress: Callable[[str], None] = lambda line: None,
) -> dict[str, dict[str, Any]]:
    """Run the chosen runs and write their masked evidence to *out*."""
    mask = evidence.Masker()
    summaries: dict[str, dict[str, Any]] = {}
    tmp = Path(tempfile.mkdtemp(prefix="bench-gateway-"))
    try:
        rev = runner.stage_revision(revision, tmp / "rev")
        gateway_home, stub_port = tmp / "agentledger", free_port()
        gateway_home.mkdir()
        with AgentLedger(gateway_home, stub_port) as gateway:
            progress("AgentLedger is up; nothing leaves this machine")
            for letter in letters:
                done = _run_one(gateway, stub_port, rev, letter, tmp / f"run-{letter}")
                summary = summaries[letter] = done["summary"]
                files = {f"run-{letter.lower()}.json": summary}
                if letter == "B":
                    files["run-b-recording.json"] = {
                        "note": evidence.RECORDING_NOTE,
                        "verification_before_masking": summary["recording_verification"],
                        **done["recording"],
                    }
                    files["run-b-audit.json"] = {"governance_audit": done["audit"]}
                out.mkdir(parents=True, exist_ok=True)
                for name, content in files.items():
                    text = json.dumps(content, indent=1, sort_keys=True) + "\n"
                    (out / name).write_text(mask(text.replace(str(tmp), "<tmp>")), encoding="utf-8")
                progress(f"run {letter} ({summary['title']}): {summary['verdict']}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return summaries
