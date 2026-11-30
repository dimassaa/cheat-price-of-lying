#!/usr/bin/env python3
"""Run the authoritative 10,000-game gate pilot and apply G1-G3."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cheat.experiment import run_gate_pilot  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--games", type=int, default=10_000)
    ap.add_argument("--blocks", type=int, default=10)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--out", default="artifacts")
    args = ap.parse_args()
    gate = run_gate_pilot(Path(args.out), workers=args.workers,
                          games=args.games, blocks=args.blocks,
                          bootstrap=args.bootstrap)
    print(json.dumps(gate, indent=2, sort_keys=True))
    return 0 if gate["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
