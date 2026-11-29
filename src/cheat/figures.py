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

OKABE = ["#000000", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7"]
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


def _surface_matrix(rows: list[dict]) -> tuple[list[float], list[float], dict]:
    lams = sorted({round(float(r["lambda_param"]), 3) for r in rows})
    taus = sorted({round(float(r["tau"]), 3) for r in rows})
    data = {}
    for r in rows:
        data[(round(float(r["lambda_param"]), 3), round(float(r["tau"]), 3), r["opponent"])] = r
    return lams, taus, data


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
    play = _read_csv(sumdir / "play_length.csv")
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
    truth = []
    for k in ranks:
        b = by.get(("hold_bluff", k), 0.0)
        t = by.get(("hold_truth", k), 0.0)
        bluff.append(b / (b + t) if b + t > 0 else 0.0)
        truth.append(t)
    axes[0].bar(ranks, bluff, color=ORANGE, width=0.6)
    axes[0].set_xticks(ranks, ["A", "2", "3"])
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("P(bluff | holds rank)")
    axes[0].set_title("Lie choice by rank")
    call = []
    labels = ["certain", "uncertain", "impossible"]
    for cls in ("respond_certain_true", "respond_uncertain", "respond_impossible"):
        num = den = 0.0
        for r in reduced_strategy:
            if r["infoset_class"] == cls and r["action"] in ("call", "pass"):
                den += float(r["probability"]) * float(r["reach"])
        # Normalise within the class by the number of actions.
        call.append(num / den if den > 0 else 0.0)
    # Simpler, honest call rate: reach-weighted mean call probability.
    call = []
    for cls in ("respond_impossible", "respond_uncertain", "respond_certain_true"):
        num = den = 0.0
        for r in reduced_strategy:
            if r["infoset_class"] == cls and r["action"] == "call":
                num += float(r["probability"]) * float(r["reach"])
                den += float(r["reach"])
        call.append(num / den if den > 0 else 0.0)
    axes[1].bar(range(3), call, color=BLUE, width=0.6)
    axes[1].set_xticks(range(3), ["miss", "uncertain", "certain"])
    axes[1].set_ylim(0, 1)
    axes[1].set_ylabel("P(call)")
    axes[1].set_title("Challenge rule by class")
    fig.tight_layout()
    _save(fig, figdir / "f2_reduced_strategy.png")

    # f3 cost curve ------------------------------------------------------
    lams, taus, _ = _surface_matrix(surface)
    fig, axes = plt.subplots(2, 3, figsize=(6.4, 3.8), sharey=True)
    for ax, tau in zip(axes.ravel(), taus):
        rows = [r for r in cost if r["opponent"] == "field" and abs(float(r["tau"]) - tau) < 1e-9]
        rows = sorted(rows, key=lambda r: float(r["lambda_param"]))
        if not rows:
            ax.set_visible(False)
            continue
        x = np.array([float(r["lambda_param"]) for r in rows])
        y = np.array([float(r["cost_mb"]) for r in rows])
        lo = np.array([float(r["cost_lo"]) for r in rows])
        hi = np.array([float(r["cost_hi"]) for r in rows])
        ax.fill_between(x, lo, hi, color=BLUE, alpha=0.18, lw=0)
        ax.plot(x, y, color=BLUE, lw=1.2)
        star = float(rows[0]["lambda_star_param"])
        ax.axvline(star, color=GREEN, lw=1.0, ls="--")
        ax.axvline(float(profile["lambda_abs_pooled"]), color=VERM, lw=0.9, ls=":")
        ax.set_title(f"tau={tau:.2f}", fontsize=8)
        ax.set_xlabel("conditional lie rate lambda_param")
    axes[0, 0].set_ylabel("cost (mb/game)")
    fig.suptitle("Field cost curve; green = training lambda*, dotted = lambda_abs", fontsize=9)
    fig.tight_layout()
    _save(fig, figdir / "f3_cost_curve.png")

    # f4 asymmetry -------------------------------------------------------
    per = hyp["H1"].get("per_tau", [])
    fig, ax = plt.subplots(figsize=(4.6, 2.4))
    ys = np.arange(len(per))
    for i, row in enumerate(per):
        if "c_over_mb" in row:
            over, under = row["c_over_mb"], row["c_under_mb"]
            ax.plot([under, over], [i, i], color="#999999", lw=1.5, zorder=1)
            ax.scatter([over], [i], color=VERM, zorder=2, s=22, label="over-lying" if i == 0 else None)
            ax.scatter([under], [i], color=BLUE, zorder=2, s=22, label="under-lying" if i == 0 else None)
        else:
            ax.scatter([row["D_mb"]], [i], color=ORANGE, zorder=2, s=22,
                       label="one-sided" if i == 0 else None)
    ax.set_yticks(ys, [f"{row['tau']:.2f}" for row in per])
    ax.set_xlabel("normalised 0.2 rate-change cost (mb/game)")
    ax.set_ylabel("suspicion tau")
    ax.set_title("Over-lying vs under-lying")
    ax.legend(loc="best")
    _save(fig, figdir / "f4_asymmetry.png")

    # f5 exploitability lower bounds ------------------------------------
    fig, ax = plt.subplots(figsize=(4.0, 2.4))
    targets = [r["target"] for r in br]
    vals = np.array([float(r["ev_mb"]) for r in br])
    lo = np.array([float(r["ev_lo"]) for r in br])
    hi = np.array([float(r["ev_hi"]) for r in br])
    ax.bar(targets, vals, color=BLUE, width=0.6)
    ax.errorbar(targets, vals, yerr=[vals - lo, hi - vals], fmt="none", ecolor="#333333", lw=1)
    ax.set_ylabel("EV within 69-policy class P (mb/game)")
    ax.set_title("In-class best-response value (a lower bound)")
    _save(fig, figdir / "f5_exploitability.png")

    # f6 counting --------------------------------------------------------
    fig, ax = plt.subplots(figsize=(3.8, 2.3))
    tau0 = 0.5
    x, diff, err = [], [], []
    for lam in lams:
        r3 = next((r for r in surface if abs(float(r["lambda_param"]) - lam) < 1e-9
                   and abs(float(r["tau"]) - tau0) < 1e-9 and r["opponent"] == "O3"), None)
        r4 = next((r for r in surface if abs(float(r["lambda_param"]) - lam) < 1e-9
                   and abs(float(r["tau"]) - tau0) < 1e-9 and r["opponent"] == "O4"), None)
        if r3 and r4:
            x.append(lam)
            diff.append(float(r4["ev_mb"]) - float(r3["ev_mb"]))
            e3 = (float(r3["ev_hi"]) - float(r3["ev_lo"])) / 2
            e4 = (float(r4["ev_hi"]) - float(r4["ev_lo"])) / 2
            err.append(float(np.hypot(e3, e4)))
    ax.errorbar(x, diff, yerr=err, color=VERM, marker="o", lw=1.2, capsize=2)
    ax.axhline(0, color="#999999", lw=0.8)
    ax.set_xlabel("conditional lie rate lambda_param")
    ax.set_ylabel("EV(O4) - EV(O3) (mb/game)")
    ax.set_title("Counting changes the value of lying")
    _save(fig, figdir / "f6_counting.png")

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

    # f8 play length -----------------------------------------------------
    fig, ax = plt.subplots(figsize=(4.2, 2.4))
    for source, color, alpha in (("full_grid", BLUE, 0.45), ("cfr_avg", VERM, 1.0)):
        rows = [r for r in play if r["source"] == source]
        x = [(float(r["bin_lo"]) + float(r["bin_hi"])) / 2 for r in rows]
        y = [int(r["count"]) for r in rows]
        if source == "full_grid":
            ax.bar(x, y, width=0.9, color=color, alpha=alpha, label="full-game grid")
        else:
            ax.plot(x, y, color=color, lw=1.4, label="CFR average profile")
    pl = profile["play_length"]
    ax.axvline(pl["mean"], color=GREEN, ls=":", lw=1.0)
    ax.set_xlabel("plays per game")
    ax.set_ylabel("games")
    ax.set_title(f"Play length; CFR mean {pl['mean']:.1f}, cap mass {100*profile['cap_mass']:.1f}%")
    ax.legend(loc="upper right")
    _save(fig, figdir / "f8_play_length.png")

    # explorer fallback contour -----------------------------------------
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    z = np.full((len(taus), len(lams)), np.nan)
    for i, tau in enumerate(taus):
        for j, lam in enumerate(lams):
            vals = []
            for opp in ("O1", "O2", "O3", "O4", "O5", "O6"):
                r = next((r for r in surface if abs(float(r["lambda_param"]) - lam) < 1e-9
                          and abs(float(r["tau"]) - tau) < 1e-9 and r["opponent"] == opp), None)
                if r:
                    vals.append(float(r["ev_mb"]))
            if vals:
                z[i, j] = np.mean(vals)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("okabe_blue", ["#FFFFFF", BLUE])
    im = ax.pcolormesh(lams, taus, z, cmap=cmap, shading="auto")
    ax.axvline(float(profile["lambda_abs_pooled"]), color=VERM, ls=":", lw=1.0)
    ax.axhline(float(profile["tau_abs"]), color=VERM, ls=":", lw=1.0)
    ax.set_xlabel("conditional lie rate lambda_param")
    ax.set_ylabel("suspicion tau")
    ax.set_title("Field EV surface (mb/game); dotted = projected profile")
    fig.colorbar(im, ax=ax, label="EV (mb/game)")
    _save(fig, repdir / "explorer_fallback.png")
