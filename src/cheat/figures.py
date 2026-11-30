"""Publication figures generated only from committed summaries."""
from __future__ import annotations

import base64
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .design import C_GRID, LAMBDAS

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
VERM = "#D55E00"
PURPLE = "#CC79A7"


def _style():
    plt.rcParams.update({
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "legend.frameon": False,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "font.family": "DejaVu Sans",
    })


def _read_csv(path: Path) -> list[dict]:
    with path.open() as fh:
        return list(csv.DictReader(fh))


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def _surface_matrix(rows: list[dict]):
    grid = {(round(float(r["lambda_param"]), 3), round(float(r["c"]), 3)): r
            for r in rows if r["lambda_source"] == "grid"}
    z = np.full((len(LAMBDAS), len(C_GRID)), np.nan)
    for i, lam in enumerate(LAMBDAS):
        for j, c in enumerate(C_GRID):
            r = grid.get((round(lam, 3), round(c, 3)))
            if r:
                z[i, j] = float(r["ev_mb"])
    return z, grid


def make_figures(outdir: Path) -> None:
    _style()
    outdir = Path(outdir)
    sumdir = outdir / "summaries"
    figdir = outdir / "figures"
    # SPEC section 6 puts the full run's HTML at reports/ in the repo root;
    # the smoke run keeps its report inside artifacts/smoke/.
    repdir = Path("reports") if outdir.name == "artifacts" else outdir / "reports"
    figdir.mkdir(parents=True, exist_ok=True)
    repdir.mkdir(parents=True, exist_ok=True)

    conv = _read_csv(sumdir / "convergence.csv")
    hyp = _read_json(sumdir / "hypotheses.json")
    profile = _read_json(sumdir / "reduced_profile.json")
    surface = _read_csv(sumdir / "surface.csv")
    cost = _read_csv(sumdir / "cost_curve.csv")
    br = _read_csv(sumdir / "br.csv")
    validation = _read_csv(sumdir / "validation.csv")
    reduced_strategy = _read_csv(sumdir / "reduced_strategy.csv")

    # f1 convergence -----------------------------------------------------
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for strat, color, marker in (("avg", BLUE, "o"), ("current", ORANGE, "s")):
        rows = [r for r in conv if r["strategy"] == strat]
        if not rows:
            continue
        xs = np.array([float(r["achieved_iteration"]) for r in rows])
        ys = np.array([float(r["nashconv_mb"]) for r in rows])
        ax.plot(xs, ys, color=color, marker=marker, lw=1.2, label=f"{strat} strategy")
        if len(xs) >= 1:
            ref = ys[0] * np.sqrt(xs[0] / xs)
            ax.plot(xs, ref, color=color, ls=":", lw=0.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("CFR+ iteration (achieved)")
    ax.set_ylabel("feasible-deviation gain G (mb/game)")
    ax.set_title("G over iterations; dotted T^-1/2 line is a visual reference only")
    ax.legend(loc="upper right")
    _save(fig, figdir / "f1_convergence.png")

    # f2 reduced strategy ------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.3))
    by = {}
    for r in reduced_strategy:
        cls = r["infoset_class"]
        rank = int(r["rank_index"])
        p = float(r["probability"]) * float(r["reach"])
        by[(cls, rank)] = by.get((cls, rank), 0.0) + p
    ranks = [0, 1, 2]
    bluff = []
    for k in ranks:
        b = by.get(("hold_bluff", k), 0.0)
        t = by.get(("hold_truth", k), 0.0)
        bluff.append(b / (b + t) if b + t > 0 else 0.0)
    axes[0].bar(ranks, bluff, color=ORANGE, width=0.6)
    axes[0].set_xticks(ranks, ["A", "2", "3"])
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("P(bluff | holds rank)")
    axes[0].set_title("Lie choice by rank")
    call = []
    for cls in ("respond_impossible", "respond_possible"):
        num = den = 0.0
        for r in reduced_strategy:
            if r["infoset_class"] == cls and r["action"] == "call":
                num += float(r["probability"]) * float(r["reach"])
                den += float(r["reach"])
        call.append(num / den if den > 0 else 0.0)
    axes[1].bar(range(2), call, color=BLUE, width=0.6)
    axes[1].set_xticks(range(2), ["impossible", "possible"])
    axes[1].set_ylim(0, 1)
    axes[1].set_ylabel("P(call)")
    axes[1].set_title("Challenge rule by class")
    fig.tight_layout()
    _save(fig, figdir / "f2_reduced_strategy.png")

    # f3 the response surface -------------------------------------------
    z, grid = _surface_matrix(surface)
    fig, ax = plt.subplots(figsize=(4.4, 3.2))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("okabe_blue", ["#FFFFFF", BLUE])
    im = ax.pcolormesh(LAMBDAS, C_GRID, z.T, cmap=cmap, shading="auto")
    # Hatch cells whose 95% CI covers zero.
    cover = np.zeros_like(z.T, dtype=float)
    for i, lam in enumerate(LAMBDAS):
        for j, c in enumerate(C_GRID):
            r = grid.get((round(lam, 3), round(c, 3)))
            if r and float(r["ev_lo"]) <= 0.0 <= float(r["ev_hi"]):
                cover[j, i] = 1.0
    if cover.any():
        ax.contourf(LAMBDAS, C_GRID, cover, levels=[0.5, 1.5],
                    colors="none", hatches=["///"])
    h4 = hyp.get("H4", {})
    if h4.get("lambda_abs") is not None:
        ax.scatter([h4["lambda_abs"]], [h4["c_g"]], marker="x", color=VERM, s=40,
                   label="CFR projection (reference)")
        ax.legend(loc="upper right")
    ax.set_xlabel("conditional lie rate lambda_param")
    ax.set_ylabel("challenger call probability c")
    ax.set_title("Liar EV over the 11 x 11 surface (mb/game); hatched = CI covers 0")
    fig.colorbar(im, ax=ax, label="EV (mb/game)")
    _save(fig, figdir / "f3_surface.png")

    # f4 interaction profile P_lambda(c) --------------------------------
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    p_lambda = hyp.get("H1", {}).get("p_lambda", {})
    for lam in LAMBDAS:
        xs, ys, lo, hi = [], [], [], []
        for c in C_GRID:
            row = next((r for r in p_lambda.get(f"{c:.1f}", [])
                        if abs(float(r["lambda_param"]) - lam) < 1e-9), None)
            if row:
                xs.append(c)
                ys.append(float(row["premium_mb"]))
                lo.append(float(row["lo"]))
                hi.append(float(row["hi"]))
        if not xs:
            continue
        ax.plot(xs, ys, lw=1.0, label=f"lambda={lam:.1f}" if lam in (0.2, 0.5, 1.0) else None)
        if lam in (1.0,):
            ax.fill_between(xs, lo, hi, color=BLUE, alpha=0.15, lw=0)
    for lam, c in ((1.0, 0.1), (1.0, 0.9), (0.0, 0.1), (0.0, 0.9)):
        ax.scatter([c], [0.0], color=VERM, s=18, zorder=3)
    ax.axhline(0, color="#999999", lw=0.8)
    ax.set_xlabel("challenger call probability c")
    ax.set_ylabel("EV(lambda,c) - EV(0,c) (mb/game)")
    ax.set_title("Value of lying relative to honesty; ribbon = 95% CI at lambda=1")
    ax.legend(loc="upper right")
    _save(fig, figdir / "f4_interaction.png")

    # f5 in-class best responses ----------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.4))
    liar = [r for r in br if r["role"] == "liar"]
    chall = [r for r in br if r["role"] == "challenger"]
    axes[0].bar([float(r["target_param"]) for r in liar],
                [float(r["ev_mb"]) for r in liar], color=BLUE, width=0.08)
    axes[0].set_xlabel("c")
    axes[0].set_ylabel("best liar EV (mb/game)")
    axes[0].set_title("Liar best response within class P")
    axes[1].bar([float(r["target_param"]) for r in chall],
                [float(r["ev_mb"]) for r in chall], color=ORANGE, width=0.08)
    axes[1].set_xlabel("lambda_param")
    axes[1].set_ylabel("worst-case EV (mb/game)")
    axes[1].set_title("Challenger best response within class P")
    fig.suptitle("In-class best responses; lower bounds, not full exploitability", fontsize=9)
    fig.tight_layout()
    _save(fig, figdir / "f5_exploitability.png")

    # f6 one-sided cost at the honest corner -----------------------------
    # Every c in the committed run has lambda* = 0, so the two-sided
    # over/under contrast is undefined.  The plotted D is therefore the
    # corner convention D = 2000 * [EV(0,c) - EV(0.1,c)], a one-sided cost
    # rescaled to the 0.2 reference change; the caption must not call it an
    # asymmetry measurement.
    per_c = hyp.get("H3", {}).get("per_c", [])
    fig, ax = plt.subplots(figsize=(4.6, 2.4))
    xs = [float(r["c"]) for r in per_c]
    ys = [float(r["D_mb"]) for r in per_c]
    lo = [float(r["ci_lo"]) for r in per_c]
    hi = [float(r["ci_hi"]) for r in per_c]
    ax.fill_between(xs, lo, hi, color=BLUE, alpha=0.18, lw=0)
    ax.plot(xs, ys, color=BLUE, marker="o", lw=1.1)
    one_sided = [r for r in per_c if r.get("one_sided")]
    ax.scatter([float(r["c"]) for r in one_sided],
               [float(r["D_mb"]) for r in one_sided],
               color=VERM, zorder=3, s=18)
    if per_c and len(one_sided) == len(per_c):
        title = "One-sided over-lying cost from the honest corner; band = 95% CI"
        ylabel = "D(c) = 2000 [EV(0,c) - EV(0.1,c)] (mb/game)"
    else:
        title = "D(c); vermilion = one-sided corner"
        ylabel = "D(c) (mb/game)"
    ax.set_xlabel("challenger call probability c")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    _save(fig, figdir / "f6_asymmetry.png")

    # f7 validation ------------------------------------------------------
    fig, ax = plt.subplots(figsize=(3.0, 2.6))
    exact = np.array([float(r["exact_ev_mb"]) for r in validation])
    sim = np.array([float(r["simulated_ev_mb"]) for r in validation])
    se = np.array([float(r["se_mb"]) for r in validation])
    ax.errorbar(exact, sim, yerr=se, fmt="o", color=BLUE, ecolor="#777777", capsize=2)
    lo = min(exact.min(), sim.min()) - 5
    hi = max(exact.max(), sim.max()) + 5
    ax.plot([lo, hi], [lo, hi], color="#999999", lw=0.8, ls="--")
    ax.set_xlabel("exact tree value (mb/game)")
    ax.set_ylabel("sampled value (mb/game)")
    ax.set_title("Engine vs solver fixture")
    _save(fig, figdir / "f7_engine_validation.png")

    # f8 play length and cap mass ---------------------------------------
    # The committed play_length.csv grid histogram is binned with the
    # reduced-game 16-play cap and holds only 3 of 2.42M games, so it cannot
    # be plotted as a full-game distribution.  surface.csv carries the
    # authoritative per-cell full-game statistics; plot those means instead.
    grid_rows = [r for r in surface if r["lambda_source"] == "grid"]
    play_mean_by_c = []
    cap_by_c = []
    for c in C_GRID:
        rows = [r for r in grid_rows if abs(float(r["c"]) - c) < 1e-9]
        play_mean_by_c.append(
            np.mean([float(r["play_length_mean"]) for r in rows]) if rows else 0.0)
        cap_by_c.append(np.mean([float(r["cap_mass"]) for r in rows]) if rows else 0.0)
    fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.4))
    axes[0].scatter([float(r["c"]) for r in grid_rows],
                    [float(r["play_length_mean"]) for r in grid_rows],
                    color=BLUE, s=8, alpha=0.45, linewidths=0)
    axes[0].plot(C_GRID, play_mean_by_c, color=BLUE, marker="o", lw=1.1)
    axes[0].set_xlabel("challenger call probability c")
    axes[0].set_ylabel("mean plays per game in a cell")
    axes[0].set_title("Play length per cell")
    axes[1].plot(C_GRID, cap_by_c, color=ORANGE, marker="o", lw=1.1)
    axes[1].set_xlabel("challenger call probability c")
    axes[1].set_ylabel("mean cap mass")
    axes[1].set_title("Cap mass per c")
    fig.tight_layout()
    _save(fig, figdir / "f8_play_length.png")

    # explorer fallback contour -----------------------------------------
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("okabe_blue", ["#FFFFFF", BLUE])
    im = ax.pcolormesh(LAMBDAS, C_GRID, z.T, cmap=cmap, shading="auto")
    if h4.get("lambda_abs") is not None:
        ax.scatter([h4["lambda_abs"]], [h4["c_g"]], marker="x", color=VERM, s=40)
    ax.set_xlabel("conditional lie rate lambda_param")
    ax.set_ylabel("challenger call probability c")
    ax.set_title("Liar EV surface (mb/game); x = projected CFR profile")
    fig.colorbar(im, ax=ax, label="EV (mb/game)")
    _save(fig, repdir / "explorer_fallback.png")
