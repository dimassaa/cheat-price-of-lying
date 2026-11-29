#!/usr/bin/env python3
"""Regenerate figures and the HTML report from committed summaries."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cheat.figures import make_figures  # noqa: E402
from cheat.report import build_report  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", default=None)
    args = ap.parse_args()
    art = Path(args.artifacts) if args.artifacts else (
        Path("artifacts") if (Path("artifacts") / "manifest.json").exists()
        else Path("artifacts/smoke")
    )
    manifest = json.loads((art / "manifest.json").read_text())
    make_figures(art)
    build_report(art, mode=manifest.get("mode", "smoke"),
                 config={"n_blocks": manifest.get("n_blocks"),
                         "deals_per_block": manifest.get("deals_per_block"),
                         "max_plays": manifest.get("max_plays")},
                 digest=manifest.get("config_digest", ""))
    print(f"report regenerated in {art}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
