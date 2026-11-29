"""The preregistered degeneracy gate (SPEC 4.5, predicates G1-G6).

The gate runs on the smoke surface and, before the expensive full grid, on the
full run's 2,000-game pilot surface.  A failure rejects the design: the run
stops and the offending cells are reported.  It is not a result and cannot be
tuned after seeing the campaign.
"""
from __future__ import annotations

from .design import TAUS, is_corner
from .policies import posterior_diagnostics
from .stats import wilson

TAU_DEPENDENT = ("O3", "O4", "O5", "O6")


class GateFailure(RuntimeError):
    """Raised when the preregistered degeneracy gate rejects the design."""


def _fmt(row) -> str:
    return f"{row['opponent']}@{row['lambda_param']:.3f}/{row['tau']:.2f}"


def _grid_rows(surface):
    return [r for r in surface if r.get("lambda_source", "grid") == "grid"]


def _challenge_by_tau(rows):
    """Pooled focal challenge rate at each suspicion level."""
    out = {}
    for tau in TAUS:
        vals = [r for r in rows if r["tau"] == tau and r["opponent"] in TAU_DEPENDENT]
        total = sum(r["n_games"] for r in vals)
        if total:
            out[tau] = sum(r["challenge_rate"] * r["n_games"] for r in vals) / total
    return out


def gate_evaluate(surface: list[dict], pilot: dict) -> dict:
    """Return the per-predicate evidence behind :func:`degeneracy_gate`."""
    mode = pilot.get("mode", "smoke")
    smoke = mode != "full"
    rows = _grid_rows(surface)
    failures: list[str] = []
    evidence: dict[str, dict] = {}

    # G1: cap mass.  Smoke: pooled point <= 3.0% and Wilson upper <= 5.0%,
    # no cell > 5%.  Full: pooled <= 5% and no cell > 5%.
    n_games = sum(r["n_games"] for r in rows)
    cap_draws = sum(round(r["cap_mass"] * r["n_games"]) for r in rows)
    pooled = cap_draws / n_games if n_games else 1.0
    upper = wilson(cap_draws, n_games)[1]
    offenders = [r for r in rows if r["cap_mass"] > 0.05]
    evidence["G1"] = {"pooled": pooled, "wilson_upper": upper,
                      "n_games": n_games,
                      "max_cell": max((r["cap_mass"] for r in rows), default=1.0)}
    g1_ok = pooled <= (0.03 if smoke else 0.05) and (upper <= 0.05 if smoke else True) \
        and not offenders
    if not g1_ok:
        failures.append(
            "G1 cap mass: pooled %.3f, Wilson upper %.3f, %d cell(s) > 5%%%s"
            % (pooled, upper, len(offenders),
               "" if not offenders else
               " (" + ", ".join(_fmt(r) for r in offenders[:3]) + ")")
        )

    # G2: no zero-EV opponent.
    g2_bad = []
    for opp in ("O1", "O2", "O3", "O4", "O5", "O6"):
        cells = [r for r in rows if r["opponent"] == opp]
        if not cells:
            g2_bad.append(f"{opp} (no cells)")
            continue
        if smoke:
            if max(abs(r["ev_mb"]) for r in cells) < 3.0:
                g2_bad.append(f"{opp} (max |EV| {max(abs(r['ev_mb']) for r in cells):.2f} mb)")
        else:
            if not any(r["ev_lo"] > 0.0 or r["ev_hi"] < 0.0 for r in cells):
                g2_bad.append(f"{opp} (no cell CI excludes 0)")
    evidence["G2"] = {"bad": g2_bad}
    if g2_bad:
        failures.append("G2 zero-EV opponent: " + "; ".join(g2_bad))

    # G3: interior field argmax at >= 4 of 6 suspicion levels.
    field_star = pilot.get("field_star") or {}
    stars = [field_star.get(tau) for tau in TAUS]
    evidence["G3"] = {"field_star": field_star,
                      "interior": sum(1 for s in stars if s is not None and not is_corner(s))}
    if evidence["G3"]["interior"] < 4:
        failures.append(
            "G3 corner lambda*: interior at %d/6 suspicion levels (%s)"
            % (evidence["G3"]["interior"],
               ", ".join(f"{t:.2f}->{s}" for t, s in zip(TAUS, stars)))
        )

    # G4: challenge rate responds to the suspicion level.
    rates = _challenge_by_tau(rows)
    ordered = [rates.get(tau) for tau in TAUS]
    evidence["G4"] = {"challenge_rate_by_tau": rates}
    if any(v is None for v in ordered):
        failures.append("G4 challenge response: missing tau levels")
    else:
        span = max(ordered) - min(ordered)
        monotone = all(ordered[i] <= ordered[i + 1] + 1e-12
                       for i in range(len(ordered) - 1))
        in_band = sum(1 for v in ordered if 0.20 < v < 0.80)
        evidence["G4"].update({"span": span, "monotone": monotone,
                               "in_band": in_band})
        bad = []
        if not monotone:
            bad.append("not non-decreasing")
        if in_band < 3:
            bad.append(f"only {in_band} level(s) in (20%, 80%)")
        if smoke:
            if span < 0.30:
                bad.append(f"span {span:.3f} < 0.30")
            if ordered[0] > 0.20:
                bad.append(f"tau=0.20 rate {ordered[0]:.3f} > 0.20")
            if ordered[-1] < 0.60:
                bad.append(f"tau=0.95 rate {ordered[-1]:.3f} < 0.60")
        elif span < 0.10:
            bad.append(f"span {span:.3f} < 0.10")
        if bad:
            failures.append("G4 challenge response: " + "; ".join(bad))

    # G5: the posterior itself is non-degenerate.
    post = pilot.get("posterior") or posterior_diagnostics()
    evidence["G5"] = post
    g5_ok = (post.get("distinct", 0) >= 5 and post.get("max", 0.0) <= 1.0
             and post.get("monotone", False))
    if not g5_ok:
        failures.append(
            "G5 posterior non-degeneracy: distinct=%s min=%s max=%s monotone=%s"
            % (post.get("distinct"), post.get("min"), post.get("max"),
               post.get("monotone"))
        )

    # G6: H2 interiority, at least 4 of 6 levels in {0.1..0.9}.
    interior = sum(1 for s in stars
                   if s is not None and 0.1 - 1e-9 <= s <= 0.9 + 1e-9)
    evidence["G6"] = {"interior": interior}
    if interior < 4:
        failures.append(f"G6 H2 interiority: {interior}/6 levels in {{0.1..0.9}}")

    return {
        "mode": mode,
        "thresholds": "smoke n=100/cell" if smoke else "full n=20,000/cell",
        "passed": not failures,
        "failures": failures,
        "gates": evidence,
    }


def degeneracy_gate(surface: list[dict], pilot: dict) -> list[str]:
    """List the failed predicates G1-G6; an empty list authorises the run."""
    return gate_evaluate(surface, pilot)["failures"]
