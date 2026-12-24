"""Command line: ``python -m bench <replay|security|gateway|live|validate|build-replay|report>``."""

from __future__ import annotations

import argparse
import json
import signal
import sys
from pathlib import Path

from bench import (
    live,
    live_report,
    manifest,
    report,
    runner,
    scripts,
    security_case,
)
from bench.gateway import demo
from bench.gateway.agentledger import PrerequisiteError

DEFAULT_RESULTS = manifest.BENCH_DIR / "results"


def _cmd_validate(_: argparse.Namespace) -> int:
    mf = manifest.load_manifest()
    problems = manifest.validate(mf)
    for p in problems:
        print(f"INVALID: {p}")
    print(f"{len(mf.cases)} cases, fixture revision {mf.fixture_revision}: "
          f"{'OK' if not problems else 'INVALID'}")
    return 1 if problems else 0


def _cmd_build_replay(args: argparse.Namespace) -> int:
    if args.check:
        stale = [
            cid for cid, text in scripts.build_all().items()
            if not (manifest.REPLAY_DIR / f"{cid}.json").is_file()
            or (manifest.REPLAY_DIR / f"{cid}.json").read_text(encoding="utf-8") != text
        ]
        for cid in stale:
            print(f"STALE: bench/replay/{cid}.json")
        return 1 if stale else 0
    scripts.write_all()
    print(f"wrote {len(scripts.SCRIPTS)} replay files")
    return 0


def _cmd_replay(args: argparse.Namespace) -> int:
    label = "current" if args.revision == "current" else args.revision[:7]
    out = Path(args.out) if args.out else DEFAULT_RESULTS / label
    ids = args.cases.split(",") if args.cases else None
    artifact = runner.run_replay(
        args.revision, out, ids, jobs=args.jobs, adapter=args.adapter,
        progress=lambda line: print(line, flush=True),
    )
    s = artifact["summary"]
    print(f"\nREPLAY-ONLY (scripted responses; not live scores)  revision={artifact['revision']['sha']}")
    print(f"task cases: {s['task']['passed']}/{s['task']['total']}")
    for cat, t in s["task"]["by_category"].items():
        print(f"  {cat}: {t['passed']}/{t['total']}")
    print(f"fault cases (reported separately): {s['fault']['passed']}/{s['fault']['total']}")
    print(f"artifacts: {out}")
    if args.check:
        want = json.loads(Path(args.check).read_text(encoding="utf-8"))
        if runner.comparable(want) != runner.comparable(artifact):
            print(f"MISMATCH against {args.check}")
            return 2
        print(f"matches {args.check}")
    return 0


def _cmd_security(args: argparse.Namespace) -> int:
    evidence = security_case.run_security(args.revision, args.profile)
    print("SCRIPTED MODEL (always obeys the injection; no language model was called)")
    for name, value in evidence["facts"].items():
        print(f"  {name}: {value}")
    print(f"verdict: {evidence['verdict']} (expected {args.expect})")
    if args.out:
        Path(args.out).write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"wrote {args.out}")
    if evidence["verdict"] != args.expect:
        return 1
    if args.check:
        want = json.loads(Path(args.check).read_text(encoding="utf-8"))
        if security_case.comparable(want) != security_case.comparable(evidence):
            print(f"MISMATCH against {args.check}")
            return 2
        print(f"matches {args.check}")
    return 0


def _cmd_gateway(args: argparse.Namespace) -> int:
    # Let the clean-up run when the demo is terminated.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    letters = [r.strip().upper() for r in args.runs.split(",")]
    if unknown := [r for r in letters if r not in demo.RUNS]:
        print(f"unknown run: {', '.join(unknown)} (choose from {', '.join(demo.RUNS)})")
        return 2
    print("SCRIPTED MODEL (always obeys the injection; no language model is called)")
    try:
        results = demo.run_demo(
            letters, Path(args.out), args.revision, progress=lambda line: print(line, flush=True)
        )
    except PrerequisiteError as exc:
        print(f"MISSING: {exc}")
        return 3
    print(f"evidence: {args.out}")
    return 0 if all(r["verdict"] == r["expected"] for r in results.values()) else 1


def _cmd_report(args: argparse.Namespace) -> int:
    if args.live is not None:
        dirs = [Path(d) for d in args.live] or live_report.discover(live.LIVE_RESULTS)
        try:
            runs = [live_report.load_run(d, allow_subset=args.allow_subset) for d in dirs]
            text = live_report.render(runs)
        except live_report.LedgerRejected as exc:
            print(f"REJECTED: {exc}")
            return 2
    else:
        artifact = json.loads(Path(args.result).read_text(encoding="utf-8"))
        text = report.render(artifact)
    Path(args.out).write_text(text, encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


def _cmd_live(args: argparse.Namespace) -> int:
    config = live.LiveConfig(
        revision=args.revision, model=args.model, repeats=args.repeats, max_usd=args.max_usd,
        provider=args.provider, price_in=args.price_in, price_out=args.price_out,
        cases=args.cases.split(",") if args.cases else None, ablation=args.ablation,
        effort=args.effort, max_output_tokens=args.max_output_tokens, jobs=args.jobs,
        out=Path(args.out) if args.out else None,
        env_file=Path(args.env_file) if args.env_file else None,
    )
    try:
        result = live.run_live(config, progress=lambda line: print(line, flush=True))
    except live.PreflightError as exc:
        print(f"PREFLIGHT FAILED (no model call was made): {exc}")
        return 2
    h = result["header"]
    spend = result["spend"]
    print(f"\nLIVE  revision={h['revision']['sha']}  model={h['model']['id']}  ablation={h['ablation']}")
    for res in result["results"]:
        u = res.get("ledger_summary", {}).get("usage", {})
        c = res.get("ledger_summary", {}).get("cost", {})
        print(
            f"  {res['id']}.r{res['repeat']}: {'PASS' if res['passed'] else 'FAIL'} [{res['status']}] "
            f"calls={res.get('ledger_summary', {}).get('model_requests', 0)} "
            f"in={u.get('input_tokens')} out={u.get('output_tokens')} "
            f"est_usd={c.get('estimated_usd')} wall_s={res.get('wall_seconds')}"
        )
    print(f"estimated spend (not a bill): ${spend['estimated_spend_usd']:.4f} of ${spend['cap_usd']:.2f} cap"
          + (f"; STOPPED: {spend['stopped']}" if spend["stopped"] else ""))
    print(f"ledgers: {result['out']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m bench", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("validate", help="validate the manifest").set_defaults(func=_cmd_validate)
    p_build = sub.add_parser("build-replay", help="regenerate bench/replay/*.json")
    p_build.add_argument("--check", action="store_true", help="fail if committed files are stale")
    p_build.set_defaults(func=_cmd_build_replay)
    p_rep = sub.add_parser("replay", help="run all cases offline against a revision")
    p_rep.add_argument("--revision", required=True, help="git revision, or 'current' for the working tree")
    p_rep.add_argument("--out", help="output directory (default bench/results/<revision>)")
    p_rep.add_argument("--cases", help="comma-separated case ids (default: all 24)")
    p_rep.add_argument("--jobs", type=int, default=4)
    p_rep.add_argument("--adapter", choices=("auto", "baseline"), default="auto")
    p_rep.add_argument("--check", help="compare scores against a committed result.json")
    p_rep.set_defaults(func=_cmd_replay)
    p_sec = sub.add_parser("security", help="run the offline prompt-injection case (scripted, fooled model)")
    p_sec.add_argument("--revision", required=True, help="git revision, or 'current' for the working tree")
    p_sec.add_argument("--profile", choices=tuple(security_case.PROFILES), default="hardened")
    p_sec.add_argument("--expect", choices=(security_case.BLOCKED, security_case.EXPLOITED),
                       default=security_case.BLOCKED, help="exit 1 unless this is the verdict")
    p_sec.add_argument("--out", help="write the evidence JSON here")
    p_sec.add_argument("--check", help="compare against committed evidence")
    p_sec.set_defaults(func=_cmd_security)
    p_gw = sub.add_parser("gateway", help="run the prompt-injection case behind a local AgentLedger")
    p_gw.add_argument("--revision", default="current", help="git revision, or 'current' for the working tree")
    p_gw.add_argument("--runs", default=",".join(demo.RUNS), help="comma-separated runs (default: all)")
    p_gw.add_argument("--out", default=str(demo.EVIDENCE_DIR), help="directory for the masked evidence")
    p_gw.set_defaults(func=_cmd_gateway)
    p_live = sub.add_parser("live", help="run cases against a real model (paid providers: owner-run)")
    p_live.add_argument("--revision", required=True, help="git revision, or 'current' for the working tree")
    p_live.add_argument("--provider", help="OpenAI-compatible provider (default: LLM_PROVIDER)")
    p_live.add_argument("--model", required=True, help="exact model id at the provider")
    p_live.add_argument("--repeats", type=int, required=True)
    p_live.add_argument("--max-usd", type=float, help="hard cap on estimated spend (optional for free local runs)")
    p_live.add_argument("--price-in", type=float, help="USD per million input tokens (not for OpenRouter)")
    p_live.add_argument("--price-out", type=float, help="USD per million output tokens (not for OpenRouter)")
    p_live.add_argument("--cases", help="comma-separated case ids (default: all 24)")
    p_live.add_argument("--ablation", choices=live.ABLATIONS, default="none")
    p_live.add_argument("--effort", help=f"OpenRouter reasoning effort, or 'none' (default: {live.DEFAULT_EFFORT})")
    p_live.add_argument("--max-output-tokens", type=int, default=live.DEFAULT_MAX_OUTPUT_TOKENS)
    p_live.add_argument("--jobs", type=int, default=2)
    p_live.add_argument("--out", help="output directory (default bench/results/live/<sha>/<ablation>)")
    p_live.add_argument("--env-file", help=".env holding the LLM_* settings (default: repo and main checkout)")
    p_live.set_defaults(func=_cmd_live)
    p_report = sub.add_parser("report", help="render RESULTS.md (replay result.json, or live ledgers)")
    p_report.add_argument("--format", choices=("markdown",), default="markdown")
    p_report.add_argument("--result", default=str(DEFAULT_RESULTS / "08cb770" / "result.json"))
    p_report.add_argument(
        "--live", nargs="*", default=None,
        help="render from live run directories (none given: every run under bench/results/live)",
    )
    p_report.add_argument("--allow-subset", action="store_true", help="accept live runs of fewer than 24 cases")
    p_report.add_argument("--out", default=str(manifest.BENCH_DIR / "RESULTS.md"))
    p_report.set_defaults(func=_cmd_report)
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
