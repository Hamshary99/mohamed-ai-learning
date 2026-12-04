"""scripts/check.py - Step 23 single command running lint (ruff), tests (pytest), and eval.

Usage:
  python scripts/check.py                 # Full gate: ruff + pytest + 30-question live eval
  python scripts/check.py --eval-limit 3  # Fast live check: ruff + pytest + 3-question eval
  python scripts/check.py --skip-eval     # Offline CI gate: ruff + pytest only
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _run_step(title: str, cmd: list[str]) -> None:
    print(f"\n{'=' * 78}\n{title}\n$ {' '.join(cmd)}\n{'=' * 78}", flush=True)
    env = dict(os.environ)
    src_path = str(PROJECT_ROOT / "src")
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_path}{os.pathsep}{existing}" if existing else src_path
    result = subprocess.run(cmd, cwd=PROJECT_ROOT, env=env, check=False)
    if result.returncode != 0:
        print(f"\nFAILED: {title} (exit code {result.returncode})", flush=True)
        raise SystemExit(result.returncode)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run NEOMA RAG quality gate: ruff lint, pytest suite, and eval runner."
    )
    parser.add_argument(
        "--skip-eval",
        action="store_true",
        help="Skip live evaluation (for offline CI without API keys).",
    )
    parser.add_argument(
        "--retriever",
        choices=("dense", "hybrid", "advanced"),
        default="advanced",
        help="Retriever strategy for eval.runner.",
    )
    parser.add_argument(
        "--eval-name",
        type=str,
        default="check_advanced",
        help="Output report name under eval/results/.",
    )
    parser.add_argument(
        "--eval-limit",
        type=int,
        default=0,
        help="Limit number of eval questions (0 = full 30-question gold set).",
    )
    parser.add_argument(
        "--eval-delay",
        type=float,
        default=0.5,
        help="Delay in seconds between eval questions.",
    )
    args = parser.parse_args()

    py = sys.executable
    ruff_bin = Path(py).with_name("ruff.exe" if sys.platform == "win32" else "ruff")
    ruff_cmd = [str(ruff_bin)] if ruff_bin.exists() else [py, "-m", "ruff"]

    _run_step("[1/3] Lint (ruff check .)", [*ruff_cmd, "check", "."])
    _run_step("[2/3] Unit Tests (pytest -q)", [py, "-m", "pytest", "-q"])

    if args.skip_eval:
        print("\n[3/3] Evaluation skipped (--skip-eval). Lint + unit tests PASSED.", flush=True)
        return

    eval_cmd = [
        py,
        "-m",
        "eval.runner",
        "--retriever",
        args.retriever,
        "--name",
        args.eval_name,
        "--delay",
        str(args.eval_delay),
    ]
    if args.eval_limit > 0:
        eval_cmd.extend(["--limit", str(args.eval_limit)])
    _run_step("[3/3] Evaluation (eval.runner)", eval_cmd)
    print("\nALL CHECKS PASSED: lint + tests + evaluation.", flush=True)


if __name__ == "__main__":
    main()
