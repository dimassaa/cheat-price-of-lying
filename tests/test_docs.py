"""Documentation gates for the published claims.

The prose files must contain no placeholder markers, every relative link must
resolve to a committed file, the article must stay inside its word budget, and
all eight committed figures must be referenced.  A failure here means the docs
claim something the repository does not ship.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PROSE = [ROOT / "README.md", ROOT / "ARTICLE.md",
         ROOT / "docs" / "results.md", ROOT / "docs" / "references.md"]
FIGURES = [f"f{i}_{name}.png" for i, name in enumerate(
    ["convergence", "reduced_strategy", "surface", "interaction",
     "exploitability", "asymmetry", "engine_validation", "play_length"], start=1)]
PLACEHOLDER = re.compile(
    r"\b(TODO|TBD|FIXME|XXX|PLACEHOLDER)\b|Phase A skeleton|to be filled|"
    r"lorem ipsum|not yet written",
    re.IGNORECASE,
)
LINK = re.compile(r"\]\(([^)\s]+)\)")


def _text(path: Path) -> str:
    return path.read_text()


def test_no_placeholders():
    for path in PROSE:
        text = _text(path)
        match = PLACEHOLDER.search(text)
        assert match is None, f"{path.name}: placeholder marker {match.group(0)!r}"


def test_relative_links_resolve():
    failures = []
    for path in PROSE:
        for target in LINK.findall(_text(path)):
            if target.startswith(("http://", "https://", "mailto:", "#", "data:")):
                continue
            relative = target.split("#", 1)[0]
            if not relative:
                continue
            if not (ROOT / relative).exists():
                failures.append(f"{path.name}: missing link target {relative}")
    assert not failures, "\n".join(failures)


def test_all_figures_exist_and_are_referenced():
    corpus = "\n".join(_text(path) for path in PROSE)
    for name in FIGURES:
        assert (ROOT / "artifacts" / "figures" / name).exists(), f"missing figure {name}"
        assert name in corpus, f"figure {name} is not referenced in the prose"


def test_article_word_budget():
    words = len(_text(ROOT / "ARTICLE.md").split())
    assert 2500 <= words <= 3500, f"ARTICLE.md has {words} words; spec allows 2500-3500"


def test_references_are_verified():
    text = _text(ROOT / "docs" / "references.md")
    assert text.lower().count("[verified") >= 7
    assert "unverified" not in text.lower()
    assert text.count("https://") >= 7
    assert "fetched" in text.lower()


def test_headline_disclaimers_are_present():
    readme = _text(ROOT / "README.md")
    article = _text(ROOT / "ARTICLE.md")
    for text, name in ((readme, "README.md"), (article, "ARTICLE.md")):
        assert "lower bound" in text, name
        assert "not a certificate" in text, name
        assert "equilibrium" in text, name
    assert "What this is / what it is not" in readme
    assert "exploitable by at least" in readme
    assert re.search(r"exploitable by at least \d", readme), "lower bound must carry a number"
    assert re.search(r"exploitable by at least \d", article), "lower bound must carry a number"
