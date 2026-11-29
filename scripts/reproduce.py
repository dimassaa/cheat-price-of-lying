#!/usr/bin/env python3
"""Reproduce the smoke or full campaign."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cheat.experiment import run_experiment  # noqa: E402
from cheat.gate import GateFailure  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.smoke == args.full:
        ap.error("choose exactly one of --smoke or --full")
    mode = "smoke" if args.smoke else "full"
    out = args.out or ("artifacts/smoke" if mode == "smoke" else "artifacts")
    try:
        result = run_experiment(mode, workers=args.workers, outdir=Path(out))
    except GateFailure as exc:
        print(f"degeneracy gate failed; {mode} run aborted: {exc}", file=sys.stderr)
        return 1
    print(f"{mode} artifacts written to {result['outdir']}")
    print(f"wall_seconds={result['manifest']['wall_seconds']:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
