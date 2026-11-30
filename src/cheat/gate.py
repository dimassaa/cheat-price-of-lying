"""The preregistered three-predicate degeneracy gate (SPEC 4.5, R11.3).

The gate asks whether the surface carries signal, not whether it looks like an
expected answer.  It is evaluated authoritatively on the 10,000-game gate pilot
and echoed on the smoke surface.  Cap mass and play length are reported per
cell as diagnostics of the rule variant and are never gate inputs.

Predicates:

* G1 -- no all-draw cell.
* G2 -- at least three distinct EV ordering signatures across the nine
  interior call probabilities, under a deadband on adjacent differences.
* G3 -- the endpoint lie premium ``EV(1.0,c) - EV(0.0,c)`` changes sign or
  magnitude across c.

A failure blocks ``make full`` and is not a result.  The function returns the
failed predicate messages; an empty list authorises the run.
"""
from __future__ import annotations

from .design import (
    C_GRID,
    GATE_DEADBAND_MB,
    GATE_PREMIUM_MIN_SIGNIFICANT,
    GATE_PREMIUM_RANGE_MB,
    INTERIOR_C,
    LAMBDAS,
)

GATE_IDS = ("G1", "G2", "G3")


class GateFailure(RuntimeError):
    """Raised when the preregistered degeneracy gate rejects the design."""


def _grid(rows):
    return {
        (round(float(r["lambda_param"]), 6), round(float(r["c"]), 6)): r
        for r in rows
        if r.get("lambda_source", "grid") == "grid"
    }


def _c_label(c: float) -> str:
    return f"c={c:.1f}"


def ordering_signatures(rows, deadband_mb: float) -> dict[float, tuple[int, ...]]:
    """Sign tuple of the ten adjacent EV differences at each interior c."""
    grid = _grid(rows)
    out = {}
    for c in INTERIOR_C:
        ev = [float(grid[(lam, c)]["ev_mb"]) for lam in LAMBDAS]
        diffs = [ev[i + 1] - ev[i] for i in range(len(ev) - 1)]
        out[c] = tuple(
            1 if d > deadband_mb else -1 if d < -deadband_mb else 0
            for d in diffs
        )
    return out


def endpoint_premium(rows) -> dict[float, float]:
    """Point estimate of ``EV(1.0,c) - EV(0.0,c)`` at every c level, in mb."""
    grid = _grid(rows)
    return {
        c: float(grid[(1.0, c)]["ev_mb"]) - float(grid[(0.0, c)]["ev_mb"])
        for c in C_GRID
    }


def gate_evaluate(surface: list[dict], pilot: dict) -> dict:
    """Return the per-predicate evidence behind :func:`degeneracy_gate`."""
    mode = pilot.get("mode", "smoke")
    authoritative = mode == "full"
    deadband = GATE_DEADBAND_MB["full" if authoritative else "smoke"]
    rows = [r for r in surface if r.get("lambda_source", "grid") == "grid"]
    failures: list[str] = []
    evidence: dict[str, dict] = {}

    if len(rows) != 121:
        failures.append(f"G0 cell count: expected 121 grid rows, found {len(rows)}")

    # G1: no all-draw cell; an interior c needs live lambda cells.
    all_draw = [
        _c_label(float(r["c"])) + f"/lambda={float(r['lambda_param']):.1f}"
        for r in rows if float(r["cap_mass"]) >= 1.0 - 1e-12
    ]
    dead_c = []
    for c in INTERIOR_C:
        cells = [r for r in rows if abs(float(r["c"]) - c) < 1e-9]
        if not any(abs(float(r["ev_mb"])) > 0.0 for r in cells):
            dead_c.append(_c_label(c))
    if authoritative:
        interior = [r for r in rows if any(abs(float(r["c"]) - c) < 1e-9 for c in INTERIOR_C)]
        decisive = [r for r in interior if (1.0 - float(r["cap_mass"])) >= 0.01]
        frac = len(decisive) / len(interior) if interior else 0.0
        weak_c = []
        for c in INTERIOR_C:
            cells = [r for r in rows if abs(float(r["c"]) - c) < 1e-9]
            significant = sum(
                1 for r in cells
                if float(r.get("ev_lo", 0.0)) > 0.0 or float(r.get("ev_hi", 0.0)) < 0.0
            )
            if significant < 3:
                weak_c.append(f"{_c_label(c)} ({significant})")
        evidence["G1"] = {"all_draw": all_draw, "decisive_fraction": frac,
                          "weak_c": weak_c}
        g1_ok = (not all_draw) and frac >= 0.95 and not weak_c
        detail = (f"{len(all_draw)} all-draw cell(s); decisive {frac:.1%} of interior "
                  f"cells; {len(weak_c)} interior c with <3 significant lambda cells")
    else:
        evidence["G1"] = {"all_draw": all_draw, "dead_c": dead_c}
        g1_ok = not all_draw and not dead_c
        detail = (f"{len(all_draw)} all-draw cell(s); "
                  f"{len(dead_c)} interior c with no non-zero EV cell")
    if all_draw:
        detail += " (" + ", ".join(all_draw[:3]) + ")"
    if dead_c and not authoritative:
        detail += " (" + ", ".join(dead_c) + ")"
    if authoritative and weak_c:
        detail += " (" + ", ".join(weak_c) + ")"
    if not g1_ok:
        failures.append("G1 no all-draw cell: " + detail)

    # G2: at least three distinct ordering signatures among the interior c.
    sigs = ordering_signatures(rows, deadband)
    by_sig: dict[tuple[int, ...], list[float]] = {}
    for c, sig in sigs.items():
        by_sig.setdefault(sig, []).append(c)
    evidence["G2"] = {"deadband_mb": deadband,
                      "signatures": {f"{c:.1f}": list(sig) for c, sig in sigs.items()},
                      "n_distinct": len(by_sig)}
    if len(by_sig) < 3:
        dupes = [sorted(v) for v in by_sig.values() if len(v) > 1]
        named = "; ".join(
            ", ".join(_c_label(c) for c in group) for group in dupes[:3]
        )
        failures.append(
            f"G2 distinct orderings: {len(by_sig)} signature(s) among 9 interior c "
            f"(deadband {deadband:.0f} mb, duplicates: {named or 'n/a'})"
        )

    # G3: the lie-rate premium changes sign or magnitude across c.
    prem = endpoint_premium(rows)
    lo = min(prem.values())
    hi = max(prem.values())
    sign_flip = (lo < 0.0 < hi)
    evidence["G3"] = {"premium_mb": {f"{c:.1f}": v for c, v in prem.items()},
                      "range_mb": hi - lo, "sign_flip": sign_flip}
    if authoritative:
        cis = pilot.get("endpoint_premium_ci") or {}
        significant = 0
        for c in C_GRID:
            ci = cis.get(f"{c:.1f}")
            if ci and (float(ci[0]) > 0.0 or float(ci[1]) < 0.0):
                significant += 1
        evidence["G3"]["n_ci_excludes_zero"] = significant
        g3_ok = (significant >= GATE_PREMIUM_MIN_SIGNIFICANT
                 and (sign_flip or (hi - lo) >= GATE_PREMIUM_RANGE_MB))
        detail = (f"{significant}/11 premium CIs exclude 0; "
                  f"range {hi - lo:.1f} mb; sign flip {sign_flip}")
        if not cis:
            detail += "; endpoint_premium_ci missing from the pilot"
    else:
        g3_ok = sign_flip or (hi - lo) >= GATE_PREMIUM_RANGE_MB
        detail = (f"range {hi - lo:.1f} mb; sign flip {sign_flip}")
    if not g3_ok:
        failures.append("G3 lie-rate premium: " + detail)

    return {
        "mode": mode,
        "thresholds": "gate pilot n=10,000/cell" if authoritative
                      else "smoke n=100-200/cell (advisory)",
        "deadband_mb": deadband,
        "passed": not failures,
        "failures": failures,
        "gates": evidence,
    }


def degeneracy_gate(surface: list[dict], pilot: dict) -> list[str]:
    """List the failed predicates G1-G3; an empty list authorises the run."""
    return gate_evaluate(surface, pilot)["failures"]
