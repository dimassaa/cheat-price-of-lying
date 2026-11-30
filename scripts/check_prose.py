#!/usr/bin/env python3
"""Lint the prose for forbidden solution-concept claims.

A banned phrase is allowed only in a sentence that also carries an explicit
negation ("not", "no", "never", "without").  "exploitable by at least" and
"feasible-deviation gain" sentences must carry a number.
"""
from __future__ import annotations

import argparse
import re
import sys
from html.parser import HTMLParser
from pathlib import Path

BANNED = (
    "ε-Nash certificate",
    "epsilon-Nash certificate",
    "perfect recall",
    "convergence guarantee",
    "equilibrium",
    "rational challenger",
    "optimal call",
    "equilibrium call",
)
NEGATIONS = ("not ", "no ", "never", "without", "cannot", "isn't", "doesn't",
             "nothing", "neither", "nor ")


class _Text(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []

    def handle_data(self, data):
        self.parts.append(data)


def _text(path: Path) -> str:
    raw = path.read_text(errors="ignore")
    if path.suffix.lower() in (".html", ".htm"):
        p = _Text()
        p.feed(raw)
        return " ".join(p.parts)
    return raw


def check_text(text: str, label: str) -> list[str]:
    errors = []
    # Strip reference-list sections, which quote titles verbatim.
    text = re.split(r"(?i)references", text)[0]
    text = re.sub(r"\s+", " ", text)
    sentences = re.split(r"(?<=[.!?;])\s+", text)
    for s in sentences:
        low = s.lower()
        for phrase in BANNED:
            idx = low.find(phrase.lower())
            if idx >= 0:
                # Require the negation before the phrase.  A trailing clause
                # like "... an equilibrium, not a draw" must not excuse the
                # positive claim.
                if not any(n in low[:idx] for n in NEGATIONS):
                    errors.append(f"{label}: banned phrase {phrase!r} without a preceding negation: {s[:160]}")
        for phrase in ("exploitable by at least", "feasible-deviation gain"):
            if phrase in low and not re.search(r"\d", s):
                errors.append(f"{label}: {phrase!r} without a number: {s[:160]}")
    return errors


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="*")
    ap.add_argument("--artifacts", default="artifacts/smoke")
    args = ap.parse_args(argv)
    paths = [Path(p) for p in args.paths]
    if not paths:
        paths = [Path("README.md"), Path("ARTICLE.md")]
        paths += sorted(Path("docs").glob("*.md")) if Path("docs").exists() else []
        art = Path(args.artifacts)
        if (art / "reports" / "index.html").exists():
            paths.append(art / "reports" / "index.html")
    errors = []
    for p in paths:
        if p.exists():
            errors += check_text(_text(p), str(p))
    for e in errors:
        print(e)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
