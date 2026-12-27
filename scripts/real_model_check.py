"""End-to-end workflow check against a real model provider (v0.5.0, issues #16 and #76).

Runs the full v0.4.0+ workflow through the CLI and asserts on *structure*, not scores:

1. a seeded repeat group (2 repetitions) and a second single run;
2. ``openbench analyze`` and ``openbench rank`` on the two arms;
3. ``openbench judge`` with the second model judging the two repetitions;
4. ``openbench preferences create`` (tasks and key written);
5. ``openbench runs verify <group> --quality-checks`` (no integrity errors);
6. ``openbench serve`` with HTTP checks for the dashboard and a run page.

Used by ``.github/workflows/real-model.yml`` with Ollama; it also runs with ``--provider mock``
so the script itself is tested in the normal suite. Exit code 0 means every check passed.

    python scripts/real_model_check.py --provider ollama --model qwen2.5:0.5b \
        --model-b qwen2.5:1.5b --output real_model_out
"""

from __future__ import annotations

import argparse
import json
import queue
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path


def _cli(args: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    cmd = [sys.executable, "-m", "openbench.cli", *args]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    print(f"$ openbench {' '.join(args)}\n{proc.stdout}{proc.stderr}", flush=True)
    if check and proc.returncode != 0:
        raise SystemExit(f"FAILED (exit {proc.returncode}): openbench {' '.join(args)}")
    return proc


def _serve_dashboard(experiments_dir: Path, reports_dir: Path, run_id: str, problems: list[str]) -> None:
    """Start the read-only dashboard, fetch two pages, and always stop the child process."""
    command = [
        sys.executable,
        "-u",
        "-m",
        "openbench.cli",
        "serve",
        "--experiments-dir",
        str(experiments_dir),
        "--reports-dir",
        str(reports_dir),
        "--host",
        "127.0.0.1",
        "--port",
        "0",
    ]
    proc = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    lines: queue.Queue[str] = queue.Queue()

    def read_output() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            lines.put(line)

    reader = threading.Thread(target=read_output, daemon=True)
    reader.start()
    base_url: str | None = None
    # A busy machine (the macOS runner with tests side by side) can take well over 15 s to start it.
    deadline = time.monotonic() + 90
    try:
        while time.monotonic() < deadline:
            try:
                line = lines.get(timeout=0.2)
            except queue.Empty:
                if proc.poll() is not None:
                    break
                continue
            print(line, end="", flush=True)
            match = re.search(r"at (http://127\.0\.0\.1:\d+/)", line)
            if match:
                base_url = match.group(1)
                break
        if base_url is None:
            problems.append("serve did not announce a local dashboard URL")
            return

        for label, path in (("Dashboard root", ""), ("Dashboard run page", f"runs/{run_id}")):
            url = base_url + path
            try:
                with urllib.request.urlopen(url, timeout=10) as response:
                    status = response.status
                    response.read(64)
            except (OSError, urllib.error.URLError) as exc:
                problems.append(f"{label} request failed: {exc}")
                continue
            print(f"{label}: {status} {url}", flush=True)
            if status != 200:
                problems.append(f"{label} returned HTTP {status}")
    finally:
        if proc.poll() is None:
            proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        if proc.stdout is not None:
            proc.stdout.close()


def run_checks(provider: str, model: str, model_b: str | None, endpoint: str | None, dataset: str, out: Path) -> list[str]:
    out.mkdir(parents=True, exist_ok=True)
    exp = out / "experiments"
    common = ["--dataset", dataset, "--provider", provider, "--experiments-dir", str(exp), "--cache-dir", str(out / "cache")]
    if endpoint:
        common += ["--endpoint", endpoint]
    problems: list[str] = []

    _cli(["run", *common, "--model", model, "--repetitions", "2", "--seed", "1"])
    _cli(["run", *common, "--model", model_b or model, "--seed", "2"])

    listing = json.loads(_cli(["runs", "list", "--experiments-dir", str(exp), "--format", "json"]).stdout)
    if len(listing) != 3:
        problems.append(f"expected 3 runs, found {len(listing)}")
    for run in listing:
        if run.get("status") != "completed":
            problems.append(f"{run.get('run_id')} status is {run.get('status')}")
        lineage = run.get("lineage") or {}
        supported = lineage.get("seed_supported_by_adapter")
        if supported and lineage.get("seed_status") != "passed_to_provider":
            problems.append(f"{run.get('run_id')} seed_status is {lineage.get('seed_status')}")
    group_ids = sorted({r["lineage"]["repeat_group_id"] for r in listing if (r.get("lineage") or {}).get("repeat_group_id")})
    singles = [r["run_id"] for r in listing if not (r.get("lineage") or {}).get("repeat_group_id")]
    if len(group_ids) != 1 or len(singles) != 1:
        problems.append(f"expected one repeat group and one single run, got {group_ids} and {singles}")
        return problems
    group_id, single_id = group_ids[0], singles[0]

    group_reps = sorted(
        r["run_id"] for r in listing if (r.get("lineage") or {}).get("repeat_group_id") == group_id
    )
    if len(group_reps) != 2:
        problems.append(f"expected two repetitions in {group_id}, found {group_reps}")
        return problems
    first_rep, second_rep = group_reps

    for fmt, report in (("json", out / "ranking.json"), ("html", out / "ranking.html")):
        proc = _cli(
            [
                "rank",
                "--runs",
                group_id,
                single_id,
                "--metric",
                "exact_match",
                "--experiments-dir",
                str(exp),
                "--resamples",
                "1000",
                "--permutations",
                "999",
                "--format",
                fmt,
                "--output",
                str(report),
            ],
            check=False,
        )
        if proc.returncode != 0 or not report.exists():
            problems.append(f"rank {fmt} report was not written")
        elif fmt == "json":
            try:
                ranking = json.loads(report.read_text(encoding="utf-8"))
                if len(ranking.get("arms", [])) != 2 or not ranking.get("models"):
                    problems.append("ranking report does not contain two arms")
            except (OSError, json.JSONDecodeError) as exc:
                problems.append(f"ranking report is not valid JSON: {exc}")
        elif fmt == "html":
            try:
                html_text = report.read_text(encoding="utf-8")
                if "<html" not in html_text.lower():
                    problems.append("ranking HTML report does not contain an <html> document")
            except OSError as exc:
                problems.append(f"ranking HTML report could not be read: {exc}")

    judge = out / "judge.json"
    judge_args = [
        "judge",
        "--runs",
        first_rep,
        second_rep,
        "--judge-provider",
        provider,
        "--judge-model",
        model_b or model,
        "--experiments-dir",
        str(exp),
        "--cache-dir",
        str(out / "cache"),
        "--limit",
        "3",
        "--format",
        "json",
        "--output",
        str(judge),
    ]
    if endpoint:
        judge_args += ["--judge-endpoint", endpoint]
    proc = _cli(judge_args, check=False)
    if proc.returncode != 0 or not judge.exists():
        problems.append("judge report was not written")
    else:
        try:
            judge_report = json.loads(judge.read_text(encoding="utf-8"))
            if judge_report.get("analysis") != "llm_judge_pairwise":
                problems.append("judge report has an unexpected analysis type")
        except (OSError, json.JSONDecodeError) as exc:
            problems.append(f"judge report is not valid JSON: {exc}")

    report = out / "comparison.json"
    proc = _cli(
        ["analyze", "--runs", single_id, group_id, "--experiments-dir", str(exp), "--format", "json", "--output", str(report)],
        check=False,
    )
    if proc.returncode != 0:
        problems.append(f"analyze exited with {proc.returncode}")
    else:
        try:
            json.loads(report.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            problems.append(f"comparison report is not valid JSON: {exc}")

    prefs = out / "preferences"
    # Preference tasks pair two runs: the single run and the group's first repetition.
    proc = _cli(
        ["preferences", "create", "--runs", single_id, first_rep, "--experiments-dir", str(exp), "--output", str(prefs), "--overwrite"],
        check=False,
    )
    if proc.returncode != 0 or not (prefs / "tasks.jsonl").exists():
        problems.append("preferences create did not write tasks.jsonl")

    audit = out / "verify_audit.json"
    proc = _cli(
        ["runs", "verify", group_id, "--experiments-dir", str(exp), "--quality-checks", "--audit-output", str(audit)],
        check=False,
    )
    if proc.returncode != 0:
        problems.append(f"runs verify exited with {proc.returncode}")

    _serve_dashboard(exp, out, first_rep, problems)
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--provider", default="ollama")
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-b", default=None, help="Second model (default: the same model with another seed).")
    parser.add_argument("--endpoint", default=None)
    parser.add_argument("--dataset", default="datasets/reasoning/sample.jsonl")
    parser.add_argument("--output", default="real_model_out")
    args = parser.parse_args(argv)
    problems = run_checks(args.provider, args.model, args.model_b, args.endpoint, args.dataset, Path(args.output))
    if problems:
        print("\nREAL-MODEL CHECK FAILED:")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("\nREAL-MODEL CHECK PASSED: runs completed, reports valid, integrity verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
