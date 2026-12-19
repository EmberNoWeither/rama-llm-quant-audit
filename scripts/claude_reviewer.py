#!/usr/bin/env python3
"""ARIS Cross-Family Reviewer Harness (Claude Code CLI).

Invokes `claude -p` in non-interactive read-only plan mode with isolated MCP config,
parses actual reported model identity + session_id, and saves full prompt/response
traces under `.aris/traces/<skill>/<date>_run<NN>/` per ARIS review-tracing.md.
"""
import argparse
import datetime
import json
import os
import subprocess
import sys
from pathlib import Path


def next_trace_dir(project_root: Path, skill: str) -> Path:
    today = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
    base = project_root / ".aris" / "traces" / skill
    base.mkdir(parents=True, exist_ok=True)
    run_idx = 1
    while True:
        candidate = base / f"{today}_run{run_idx:02d}"
        if not candidate.exists():
            candidate.mkdir(parents=True, exist_ok=False)
            return candidate
        run_idx += 1


def extract_model_identity(payload: dict) -> tuple[str | None, list[str]]:
    model_usage = payload.get("modelUsage") or {}
    reported = list(model_usage.keys())
    if len(reported) == 1:
        key = reported[0]
        canonical = model_usage[key].get("canonicalModel")
        return (key.split("[")[0] if key else canonical), reported
    if payload.get("model"):
        return str(payload["model"]), reported
    if reported:
        # Prefer non-haiku primary model if multiple models used (e.g. sub-calls)
        for k in reported:
            if "opus" in k.lower() or "sonnet" in k.lower():
                return k.split("[")[0], reported
        return reported[0].split("[")[0], reported
    return None, reported


def main() -> int:
    parser = argparse.ArgumentParser(description="Run ARIS cross-family review via Claude CLI")
    parser.add_argument("--skill", required=True, help="ARIS skill name (e.g., research-review, experiment-audit)")
    parser.add_argument("--prompt-file", required=True, help="Path to prompt markdown/text file")
    parser.add_argument("--out-file", required=True, help="Path to write reviewer markdown/text response")
    parser.add_argument("--meta-file", required=False, help="Optional path to write JSON metadata")
    parser.add_argument("--cwd", default=".", help="Working directory for reviewer read-only tools")
    parser.add_argument("--resume", default=None, help="Optional session_id to resume thread (ONLY for iterative review loops, NEVER for audit skills)")
    parser.add_argument("--tools", default="Read,Grep,Glob", help="Read-only tools to expose to reviewer")
    parser.add_argument("--max-turns", type=int, default=20, help="Max agentic turns for file reading")
    parser.add_argument("--effort", default=None, help="Optional Claude effort level (low, medium, high, xhigh, max)")
    parser.add_argument("--timeout", type=int, default=420, help="Subprocess timeout seconds")
    args = parser.parse_args()

    project_root = Path(args.cwd).resolve()
    prompt_text = Path(args.prompt_file).read_text(encoding="utf-8")
    trace_dir = next_trace_dir(project_root, args.skill)

    (trace_dir / "prompt.md").write_text(prompt_text, encoding="utf-8")

    cmd = [
        "claude",
        "-p",
        prompt_text,
        "--output-format",
        "json",
        "--permission-mode",
        "plan",
        "--strict-mcp-config",
        "--mcp-config",
        '{"mcpServers":{}}',
        "--max-turns",
        str(args.max_turns),
    ]
    if args.tools:
        cmd.extend(["--tools", args.tools])
    if args.effort:
        cmd.extend(["--effort", args.effort])
    if args.resume:
        cmd.extend(["--resume", args.resume])

    t0 = datetime.datetime.now(datetime.timezone.utc)
    proc = subprocess.run(
        cmd,
        cwd=str(project_root),
        capture_output=True,
        text=True,
        timeout=args.timeout,
    )
    t1 = datetime.datetime.now(datetime.timezone.utc)

    (trace_dir / "raw_stdout.json").write_text(proc.stdout, encoding="utf-8")
    if proc.stderr:
        (trace_dir / "raw_stderr.txt").write_text(proc.stderr, encoding="utf-8")

    if proc.returncode != 0:
        sys.stderr.write(f"Claude reviewer failed (rc={proc.returncode}): {proc.stderr[:500]}\n")
        return proc.returncode

    payload = json.loads(proc.stdout)
    if payload.get("is_error"):
        sys.stderr.write(f"Claude reviewer returned error payload: {payload.get('result')}\n")
        return 1

    response_text = payload.get("result", "")
    session_id = payload.get("session_id")
    actual_model, reported_models = extract_model_identity(payload)

    (trace_dir / "response.md").write_text(response_text, encoding="utf-8")

    rel_trace = str(trace_dir.relative_to(project_root)) + "/"
    meta = {
        "skill": args.skill,
        "thread_id": session_id,
        "reviewer_model": actual_model,
        "reported_models": reported_models,
        "reviewer_family": "anthropic" if actual_model and "claude" in actual_model.lower() else "unknown",
        "reviewer_reasoning": None,
        "trace_path": rel_trace,
        "abs_trace_path": str(trace_dir),
        "stop_reason": payload.get("stop_reason"),
        "num_turns": payload.get("num_turns"),
        "cost_usd": payload.get("total_cost_usd"),
        "duration_sec": round((t1 - t0).total_seconds(), 2),
        "generated_at": t1.strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    (trace_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    out_path = Path(args.out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(response_text, encoding="utf-8")

    if args.meta_file:
        meta_path = Path(args.meta_file)
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
