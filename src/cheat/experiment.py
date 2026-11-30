"""Experiment driver: reduced solver, 11x11 grid, statistics and artifacts."""
from __future__ import annotations

import csv
import hashlib
import json
import multiprocessing as mp
import platform
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from . import __version__
from .br import nashconv
from .cfr import cfr_plus, prepare_tree, profile_value
from .design import (
    C_GRID,
    CAP_DOMINATED_MASS,
    H1_CELLS,
    H2_DEADBAND_MB,
    H3_POOL_C,
    H4_DROP_MB,
    INTERIOR_C,
    LAMBDAS,
    N_UNIQUE_CELLS,
    grid_cells,
    h3_delta,
    h4_cell,
    is_corner,
    nearest_c,
    train_eval_split,
)
from .gate import GateFailure, gate_evaluate
from .mapping import _profile_reach, project_profile
from .pilot import Z_POWER, run_pilot
from .policies import UNIFORM_K_PROBS
from .profile_sim import sample_profile
from .reduced import build_reduced
from .rules import FULL as FULL_DECK
from .stats import (
    bootstrap_mean,
    interaction_contrast,
    wilson,
)
from .tournament import CellSpec, make_deals, run_cell, simulate_block

SMOKE = dict(
    # SPEC 4.5 fixes a 100-game smoke; Phase A uses 200 so the advisory
    # three-predicate gate is not pure noise.  The same code path, seeds and
    # estimators are used; only n, the cap and the iteration count differ.
    n_blocks=10,
    deals_per_block=10,
    max_plays=12,
    cfr_iterations=250,
    cfr_checkpoints=(125, 250),
    cfr_timeout_s=70.0,
    cfr_avg_start=50,
    pilot_games=10_000,
    pilot_blocks=10,
    bootstrap=500,
    profile_games=1000,
    gate_pilot_games=10_000,
    gate_pilot_blocks=10,
    rb2_games=200,
    rb4_games=200,
)

FULL = dict(
    n_blocks=100,
    deals_per_block=100,
    max_plays=16,
    cfr_iterations=2500,
    cfr_checkpoints=(625, 1250, 2500),
    cfr_timeout_s=330.0,
    cfr_avg_start=100,
    pilot_games=10_000,
    pilot_blocks=10,
    bootstrap=10_000,
    profile_games=20_000,
    gate_pilot_games=10_000,
    gate_pilot_blocks=10,
    rb2_games=5_000,
    rb4_games=2_000,
)


@dataclass
class Config:
    mode: str
    outdir: Path
    workers: int
    master_seed: int
    n_blocks: int
    deals_per_block: int
    max_plays: int
    cfr_iterations: int
    cfr_checkpoints: tuple[int, ...]
    cfr_timeout_s: float
    cfr_avg_start: int
    pilot_games: int
    pilot_blocks: int
    bootstrap: int
    profile_games: int
    gate_pilot_games: int
    gate_pilot_blocks: int
    rb2_games: int
    rb4_games: int

    @property
    def n_games_per_cell(self) -> int:
        return 2 * self.n_blocks * self.deals_per_block

    @property
    def train_blocks(self) -> tuple[int, ...]:
        return train_eval_split(self.n_blocks)[0]

    @property
    def eval_blocks(self) -> tuple[int, ...]:
        return train_eval_split(self.n_blocks)[1]


def config_digest(cfg: Config) -> str:
    payload = {
        "rules_version": "R1-R14/rev6",
        "reduced": {"ranks": 3, "suits": 3, "max_k": 3,
                    "max_plays": cfg.max_plays, "penalty": True},
        "full": {"cards": 52, "max_k": 4, "max_plays": 200},
        "grid": {"lambda": list(LAMBDAS), "c": list(C_GRID)},
        "challenge_rule": "fixed_call_probability",
        "lie_composition": "one_nonmatching_min",
        "master_seed": cfg.master_seed,
        "iterations": cfg.cfr_iterations,
        "avg_start": cfg.cfr_avg_start,
        "stopping_rule": {"nashconv_mb": 10, "ratio": 0.75},
        "bound_scope": "177060_infoset_abstraction",
        "n_games": cfg.n_games_per_cell,
        "n_blocks": cfg.n_blocks,
        "train_blocks": list(cfg.train_blocks),
        "eval_blocks": list(cfg.eval_blocks),
        "h3_delta_rule": "floor_to_grid(min(0.2, lambda*, 1-lambda*))",
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()


def _write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=columns)
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k) for k in columns})


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(type(o))


H1_BLOCK_COLUMNS = [
    "block", "ev_mb_1.0_0.1", "ev_mb_0.0_0.1",
    "ev_mb_1.0_0.9", "ev_mb_0.0_0.9", "interaction_mb",
]


def _h1_block_rows(grid: dict, cfg: Config) -> list[dict]:
    """Per-block eval vectors for the four H1 cells.

    Committing these rows lets a reader recompute the interaction and its
    bootstrap interval without rerunning the campaign.  ``grid`` stores the
    block vector in block-id order, so a row is addressed by the eval id.
    """
    rows = []
    for block in cfg.eval_blocks:
        vals = {
            (1.0, 0.1): 1000.0 * float(grid[(1.0, 0.1)]["block_ev"][block]),
            (0.0, 0.1): 1000.0 * float(grid[(0.0, 0.1)]["block_ev"][block]),
            (1.0, 0.9): 1000.0 * float(grid[(1.0, 0.9)]["block_ev"][block]),
            (0.0, 0.9): 1000.0 * float(grid[(0.0, 0.9)]["block_ev"][block]),
        }
        interaction = ((vals[(1.0, 0.1)] - vals[(0.0, 0.1)])
                       - (vals[(1.0, 0.9)] - vals[(0.0, 0.9)]))
        rows.append({
            "block": block,
            "ev_mb_1.0_0.1": vals[(1.0, 0.1)],
            "ev_mb_0.0_0.1": vals[(0.0, 0.1)],
            "ev_mb_1.0_0.9": vals[(1.0, 0.9)],
            "ev_mb_0.0_0.9": vals[(0.0, 0.9)],
            "interaction_mb": interaction,
        })
    return rows


def _cell_result_summary(result: dict) -> dict:
    blocks = result["blocks"]
    if not blocks:
        return {"n_games": 0, "ev": 0.0, "ev_seat0": 0.0, "ev_seat1": 0.0,
                "lambda_realised": 0.0, "c_realised": 0.0, "challenge_rate": 0.0,
                "challenge_accuracy": 0.0, "pile_size_at_call": 0.0,
                "win_rate": 0.0, "cap_mass": 1.0,
                "lengths": np.array([0], dtype=np.int16), "block_ev": np.array([])}
    lengths = np.concatenate([b["play_lengths"] for b in blocks])
    n_games = sum(b["n_games"] for b in blocks)
    play_total = sum(b["play_total"] for b in blocks)
    resp_total = sum(b["resp_total_challenger"] for b in blocks)
    challenges = sum(b["challenges_challenger"] for b in blocks)
    false_chal = sum(b["false_challenges"] for b in blocks)
    return {
        "n_games": n_games,
        "ev": float(result["block_ev"].mean()),
        "ev_seat0": float(np.mean([b["ev_seat0"] for b in blocks])),
        "ev_seat1": float(np.mean([b["ev_seat1"] for b in blocks])),
        "lambda_realised": sum(b["lambda_realised"] * b["play_total"] for b in blocks)
                            / max(1, play_total),
        "c_realised": challenges / max(1, resp_total),
        "challenge_rate": challenges / max(1, resp_total),
        "challenge_accuracy": false_chal / max(1, challenges),
        "pile_size_at_call": sum(b["pile_size_at_call"] * b["challenges_challenger"]
                                 for b in blocks) / max(1, challenges),
        "win_rate": sum(b["wins"] for b in blocks) / max(1, n_games),
        "cap_mass": sum(b["cap_mass"] * b["n_games"] for b in blocks) / max(1, n_games),
        "lengths": lengths,
        "block_ev": result["block_ev"],
        "resp_total": resp_total,
        "challenges": challenges,
    }


def _surface_row(cell: CellSpec, summary: dict, block_ev: np.ndarray,
                 resamples: int, seed: int) -> dict:
    mean, lo, hi = bootstrap_mean(block_ev, resamples=resamples, seed=seed)
    lengths = summary["lengths"] if summary["lengths"].size else np.array([0])
    cr_lo, cr_hi = wilson(summary.get("challenges", 0),
                          summary.get("resp_total", 0))
    cap_mass = float(summary["cap_mass"])
    return {
        "lambda_param": cell.lambda_param,
        "c": cell.c,
        "n_games": summary["n_games"],
        "ev_mb": 1000.0 * summary["ev"],
        "ev_lo": 1000.0 * lo,
        "ev_hi": 1000.0 * hi,
        "ev_mb_seat0": 1000.0 * summary["ev_seat0"],
        "ev_mb_seat1": 1000.0 * summary["ev_seat1"],
        "lambda_realised": summary["lambda_realised"],
        "challenge_rate": summary["challenge_rate"],
        "challenge_rate_lo": cr_lo,
        "challenge_rate_hi": cr_hi,
        "c_realised": summary["c_realised"],
        "pile_size_at_call": summary["pile_size_at_call"],
        "play_length_mean": float(lengths.mean()),
        "play_length_median": float(np.median(lengths)),
        "play_length_p90": float(np.percentile(lengths, 90)),
        "play_length_p99": float(np.percentile(lengths, 99)),
        "play_length_max": int(lengths.max()),
        "cap_mass": cap_mass,
        "cap_dominated": bool(cap_mass > CAP_DOMINATED_MASS),
        "lambda_source": cell.lambda_source,
    }


def _run_cells(cells: list[CellSpec], deck, deals, master_seed: int,
               workers: int) -> list[dict]:
    if workers <= 1:
        return [run_cell(deck, c, deals, master_seed=master_seed) for c in cells]
    ctx = mp.get_context("fork")
    args = [(deck, c, deals, master_seed) for c in cells]
    with ctx.Pool(processes=min(workers, len(cells))) as pool:
        return pool.starmap(_run_one, args)


def _run_one(deck, cell, deals, master_seed):
    return run_cell(deck, cell, deals, master_seed=master_seed)


def _premium_ci(grid: dict, ids, resamples: int, seed: int = 0) -> dict:
    out = {}
    for c in C_GRID:
        diff = grid[(1.0, c)]["block_ev"] - grid[(0.0, c)]["block_ev"]
        _, lo, hi = bootstrap_mean(diff[list(ids)], resamples=resamples,
                                   seed=seed + int(round(c * 100)))
        out[f"{c:.1f}"] = [1000.0 * lo, 1000.0 * hi]
    return out


def _apply_gate(rows, pilot, outdir: Path, mode: str) -> dict:
    gate_pilot = dict(pilot)
    gate_pilot["mode"] = mode
    gate = gate_evaluate(rows, gate_pilot)
    (outdir / "gate.json").write_text(
        json.dumps(gate, indent=2, sort_keys=True, default=_json_default) + "\n")
    return gate


def run_gate_pilot(outdir: Path = Path("artifacts"), *, workers: int = 1,
                   master_seed: int = 20261129, games: int = 10_000,
                   blocks: int = 10, bootstrap: int = 1000) -> dict:
    """Run the authoritative 121-cell gate pilot and apply G1-G3."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    per_block = max(2, games // (2 * blocks))
    deals = make_deals(FULL_DECK, master_seed, blocks, per_block)
    cells = [CellSpec(c["cell_id"], c["lambda_param"], c["c"])
             for c in grid_cells()]
    results = _run_cells(cells, FULL_DECK, deals, master_seed, workers)
    summaries = [_cell_result_summary(r) for r in results]
    rows = []
    grid = {}
    for cell, summ, res in zip(cells, summaries, results):
        rows.append(_surface_row(cell, summ, res["block_ev"], bootstrap,
                                 900 + cell.cell_id))
        grid[(round(cell.lambda_param, 6), round(cell.c, 6))] = {
            **summ, "block_ev": res["block_ev"],
        }
    train, ev = train_eval_split(blocks)
    pilot = {"mode": "full",
             "games_per_cell": 2 * blocks * per_block,
             "endpoint_premium_ci": _premium_ci(grid, ev, bootstrap, seed=1200)}
    gate = _apply_gate(rows, pilot, outdir, "full")
    return gate


def _mean_at(grid, lam: float, c: float, ids) -> float:
    vec = grid[(round(lam, 6), round(c, 6))]["block_ev"]
    return float(vec[list(ids)].mean())


def _lambda_star(grid, c: float, ids) -> float:
    best, best_v = LAMBDAS[0], -1e9
    for lam in LAMBDAS:
        v = _mean_at(grid, lam, c, ids)
        if v > best_v + 1e-12:
            best_v, best = v, lam
    return float(best)


def _sign(x: float, deadband: float = 0.0) -> int:
    if x > deadband:
        return 1
    if x < -deadband:
        return -1
    return 0


def _d_vector(grid, star: float, c: float) -> np.ndarray:
    """Per-block H3 asymmetry ``D(c)`` in mb/game.

    ``D = 1000 * (0.2/(2*delta)) * [C(lambda*+delta) - C(lambda*-delta)]``
    with ``C`` in game units, so the returned vector is already in mb.
    """
    ev_star = grid[(round(star, 6), round(c, 6))]["block_ev"]
    if is_corner(star):
        if star == 0.0:
            other = grid[(0.1, round(c, 6))]["block_ev"]
            return 2000.0 * (ev_star - other)
        other = grid[(0.9, round(c, 6))]["block_ev"]
        return -2000.0 * (ev_star - other)
    delta = h3_delta(star)
    over = ev_star - grid[(round(star + delta, 6), round(c, 6))]["block_ev"]
    under = ev_star - grid[(round(star - delta, 6), round(c, 6))]["block_ev"]
    return 1000.0 * (0.2 / (2.0 * delta)) * (over - under)


def _hypotheses(grid: dict, cfg: Config, profile: dict) -> dict:
    eval_ids = cfg.eval_blocks
    resamples = cfg.bootstrap
    out = {}

    # H1: the confirmatory lie-rate x call-probability interaction.
    blocks = {k: grid[(k[0], k[1])]["block_ev"][list(eval_ids)] for k in H1_CELLS}
    stat, lo, hi = interaction_contrast(blocks, resamples=resamples, seed=101)
    i_mb, i_lo, i_hi = 1000.0 * stat, 1000.0 * lo, 1000.0 * hi
    # The campaign SE uses the 50 evaluation blocks; the pilot projection is
    # optimistic because it scales by sqrt(games) across a changed block size.
    block_diff = ((blocks[(1.0, 0.1)] - blocks[(0.0, 0.1)])
                  - (blocks[(1.0, 0.9)] - blocks[(0.0, 0.9)]))
    achieved_se = float(block_diff.std(ddof=1) / np.sqrt(block_diff.size))
    p_lambda = {}
    for c in C_GRID:
        base = grid[(0.0, c)]["block_ev"]
        out_c = []
        for lam in LAMBDAS:
            diff = grid[(lam, c)]["block_ev"] - base
            m, l, h = bootstrap_mean(diff[list(eval_ids)], resamples=resamples,
                                     seed=110 + int(round(c * 10)) * 11 + int(round(lam * 10)))
            out_c.append({"lambda_param": lam, "premium_mb": 1000.0 * m,
                          "lo": 1000.0 * l, "hi": 1000.0 * h})
        p_lambda[f"{c:.1f}"] = out_c
    out["H1"] = {
        "statistic": i_mb, "ci_lo": i_lo, "ci_hi": i_hi, "p": None,
        "method": f"paired block bootstrap over the {len(eval_ids)} evaluation blocks, "
                  f"{resamples:,} resamples; all four cells resampled together",
        "n": int(len(eval_ids)),
        "decision": "supported" if (i_lo > 0.0 or i_hi < 0.0) else "not supported",
        "estimand": "I = [EV(1.0,0.1)-EV(0.0,0.1)] - [EV(1.0,0.9)-EV(0.0,0.9)]",
        "achieved_se_mb": 1000.0 * achieved_se,
        "achieved_mde_mb": Z_POWER * 1000.0 * achieved_se,
        "cells": {
            "EV(1.0,0.1)": 1000.0 * _mean_at(grid, 1.0, 0.1, eval_ids),
            "EV(0.0,0.1)": 1000.0 * _mean_at(grid, 0.0, 0.1, eval_ids),
            "EV(1.0,0.9)": 1000.0 * _mean_at(grid, 1.0, 0.9, eval_ids),
            "EV(0.0,0.9)": 1000.0 * _mean_at(grid, 0.0, 0.9, eval_ids),
        },
        "p_lambda": p_lambda,
    }

    # H2: non-monotone lie-rate response (counts, no p-value).
    per_c = []
    for c in INTERIOR_C:
        star = _lambda_star(grid, c, cfg.train_blocks)
        evs = {lam: _mean_at(grid, lam, c, eval_ids) for lam in LAMBDAS}
        deltas = [evs[LAMBDAS[j + 1]] - evs[LAMBDAS[j]] for j in range(len(LAMBDAS) - 1)]
        signs = [_sign(1000.0 * d, H2_DEADBAND_MB) for d in deltas]
        changes = sum(1 for j in range(len(signs) - 1)
                      if signs[j] != 0 and signs[j + 1] != 0 and signs[j] != signs[j + 1])
        plus_minus = sum(1 for j in range(len(signs) - 1)
                         if signs[j] == 1 and signs[j + 1] == -1)
        d0 = grid[(round(star, 6), c)]["block_ev"] - grid[(0.0, c)]["block_ev"]
        d1 = grid[(round(star, 6), c)]["block_ev"] - grid[(1.0, c)]["block_ev"]
        m0, l0, h0 = bootstrap_mean(d0[list(eval_ids)], resamples=resamples,
                                    seed=201 + int(round(c * 10)))
        m1, l1, h1 = bootstrap_mean(d1[list(eval_ids)], resamples=resamples,
                                    seed=301 + int(round(c * 10)))
        per_c.append({
            "c": c, "lambda_star": star,
            "interior": bool(0.1 - 1e-9 <= star <= 0.9 + 1e-9),
            "signs": signs, "sign_changes": changes, "plus_to_minus": plus_minus,
            "vs_zero_mb": [1000.0 * m0, 1000.0 * l0, 1000.0 * h0],
            "vs_one_mb": [1000.0 * m1, 1000.0 * l1, 1000.0 * h1],
            "both_lower_positive": bool(l0 > 0.0 and l1 > 0.0),
        })
    interior_count = sum(1 for r in per_c if r["interior"])
    reversal_count = sum(1 for r in per_c if r["plus_to_minus"] >= 1)
    supported = interior_count >= 4 and reversal_count >= 3
    out["H2"] = {
        "statistic": int(interior_count), "ci_lo": None, "ci_hi": None, "p": None,
        "method": "counts over the 9 interior c levels; adjacent differences "
                  "with a +/-5 mb deadband; 97.5% paired intervals within a c",
        "n": int(len(eval_ids)),
        "decision": "supported" if supported else "not supported",
        "interior_count": int(interior_count),
        "reversal_count": int(reversal_count),
        "per_c": per_c,
    }

    # H3: exploratory over/under-lying asymmetry.
    per_c = []
    d_blocks = {}
    dropped = 0
    for c in C_GRID:
        star = _lambda_star(grid, c, cfg.train_blocks)
        vec = _d_vector(grid, star, c)
        m, l, h = bootstrap_mean(vec[list(eval_ids)], resamples=resamples,
                                 seed=401 + int(round(c * 10)))
        one_sided = is_corner(star)
        if one_sided and any(abs(c - x) < 1e-9 for x in H3_POOL_C):
            dropped += 1
        elif not one_sided and any(abs(c - x) < 1e-9 for x in H3_POOL_C):
            d_blocks[c] = vec
        per_c.append({"c": c, "lambda_star": star, "one_sided": bool(one_sided),
                      "delta": 0.0 if one_sided else h3_delta(star),
                      "D_mb": m, "ci_lo": l, "ci_hi": h})
    if d_blocks:
        pooled_vec = np.mean(np.vstack([d_blocks[c] for c in sorted(d_blocks)]), axis=0)
        m, l, h = bootstrap_mean(pooled_vec[list(eval_ids)], resamples=resamples, seed=402)
    else:
        m = l = h = 0.0
    out["H3"] = {
        "statistic": m, "ci_lo": l, "ci_hi": h,
        "p": None,
        "method": "paired block bootstrap over evaluation blocks; equal-weight "
                  "pool over non-corner interior c; corners are one-sided and dropped",
        "n": int(len(eval_ids)),
        "decision": ("exploratory; direction consistent"
                     if (m > 0.0 and l > 0.0)
                     else "exploratory; no direction"),
        "pooled_D_mb": m, "dropped_corners": int(dropped),
        "per_c": per_c,
    }

    # H4: descriptive CFR projection at its own call frequency.
    lam_abs = float(profile["lambda_abs_pooled"])
    c_abs = float(profile["c_abs"])
    c_g = nearest_c(c_abs)
    star_g = _lambda_star(grid, c_g, cfg.train_blocks)
    opt = grid[(round(star_g, 6), round(c_g, 6))]["block_ev"]
    abs_vec = profile["h4_block_ev"]
    gap = opt - abs_vec
    m, l, h = bootstrap_mean(gap[list(eval_ids)], resamples=resamples, seed=501)
    gap_mb = 1000.0 * m
    out["H4"] = {
        "statistic": gap_mb, "ci_lo": 1000.0 * l, "ci_hi": 1000.0 * h, "p": None,
        "method": "one measured off-grid cell; descriptive paired block bootstrap",
        "n": int(len(eval_ids)),
        "decision": "dropped (point gap > 20 mb)" if gap_mb > H4_DROP_MB else "descriptive",
        "lambda_object": "lambda_abs",
        "lambda_abs": lam_abs, "c_abs": c_abs, "c_g": c_g,
        "abs_c_gap": abs(c_g - c_abs),
        "lambda_star_at_cg": star_g,
        "cell_ev_mb": 1000.0 * float(abs_vec[list(eval_ids)].mean()),
        "opt_ev_mb": 1000.0 * float(opt[list(eval_ids)].mean()),
    }
    return out


def _cost_rows(grid: dict, cfg: Config) -> list[dict]:
    rows = []
    for c in C_GRID:
        star = _lambda_star(grid, c, cfg.train_blocks)
        one_sided = is_corner(star)
        for lam in LAMBDAS:
            diff = grid[(round(star, 6), c)]["block_ev"] - grid[(lam, c)]["block_ev"]
            m, l, h = bootstrap_mean(diff[list(cfg.eval_blocks)],
                                     resamples=cfg.bootstrap,
                                     seed=700 + int(round(c * 10)) * 11 + int(round(lam * 10)))
            rows.append({"c": c, "lambda_star_param": star, "lambda_param": lam,
                         "cost_mb": 1000.0 * m, "cost_lo": 1000.0 * l,
                         "cost_hi": 1000.0 * h, "one_sided": bool(one_sided)})
    return rows


def _br_rows(grid: dict, cfg: Config) -> list[dict]:
    rows = []
    for c in C_GRID:
        best = max(LAMBDAS, key=lambda lam: grid[(lam, c)]["ev"])
        vec = grid[(best, c)]["block_ev"]
        m, l, h = bootstrap_mean(vec, resamples=cfg.bootstrap,
                                 seed=800 + int(round(c * 10)))
        rows.append({"role": "liar", "target_param": c, "br_param": best,
                     "ev_mb": 1000.0 * m, "ev_lo": 1000.0 * l,
                     "ev_hi": 1000.0 * h, "n_games": int(cfg.n_games_per_cell)})
    for lam in LAMBDAS:
        best = min(C_GRID, key=lambda c: grid[(lam, c)]["ev"])
        vec = grid[(lam, best)]["block_ev"]
        m, l, h = bootstrap_mean(vec, resamples=cfg.bootstrap,
                                 seed=900 + int(round(lam * 10)))
        rows.append({"role": "challenger", "target_param": lam, "br_param": best,
                     "ev_mb": 1000.0 * m, "ev_lo": 1000.0 * l,
                     "ev_hi": 1000.0 * h, "n_games": int(cfg.n_games_per_cell)})
    return rows


def _point_I(grid: dict, ids) -> float:
    vals = {k: _mean_at(grid, k[0], k[1], ids) for k in H1_CELLS}
    return (vals[(1.0, 0.1)] - vals[(0.0, 0.1)]) - (vals[(1.0, 0.9)] - vals[(0.0, 0.9)])


def _point_D(grid: dict, ids) -> float:
    vals = []
    for c in H3_POOL_C:
        star = _lambda_star(grid, c, ids)
        vals.append(float(_d_vector(grid, star, c)[list(ids)].mean()))
    return float(np.mean(vals))


def _robustness(cfg: Config, deck, deals, grid: dict, hyps: dict) -> dict:
    out = {}
    base_i = float(hyps["H1"]["statistic"]) / 1000.0
    base_half = 0.5 * (float(hyps["H1"]["ci_hi"]) - float(hyps["H1"]["ci_lo"])) / 1000.0
    base_d = float(hyps["H3"]["statistic"])
    eval_ids = cfg.eval_blocks

    # RB1: independent seed split on the four H1 cells.
    alt_deals = make_deals(deck, 771113, cfg.n_blocks, cfg.deals_per_block)
    specs = [CellSpec(8100 + i, lam, c) for i, (lam, c) in enumerate(H1_CELLS)]
    alt = _run_cells(specs, deck, alt_deals, 771113, cfg.workers)
    alt_blocks = {(s.lambda_param, s.c): r["block_ev"] for s, r in zip(specs, alt)}
    i_alt, _, _ = interaction_contrast(alt_blocks, resamples=cfg.bootstrap, seed=811)
    agree1 = (_sign(i_alt) == _sign(base_i)) and (abs(i_alt - base_i) <= 2.0 * base_half)
    out["RB1"] = {"check": "independent seed split",
                  "comparison": "H1 cells, master_seed 771113",
                  "agree": bool(agree1),
                  "detail": {"base_I_mb": 1000.0 * base_i,
                             "alt_I_mb": 1000.0 * i_alt,
                             "two_half_widths_mb": 2000.0 * base_half}}

    # RB2: penalty off, cap 30.
    rb_blocks = 2
    rb_per_block = max(2, cfg.rb2_games // (2 * rb_blocks))
    rb_deals = make_deals(deck, cfg.master_seed, rb_blocks, rb_per_block)
    specs = [CellSpec(c["cell_id"], c["lambda_param"], c["c"],
                      penalty=False, max_plays=30) for c in grid_cells()]
    rb = _run_cells(specs, deck, rb_deals, cfg.master_seed, cfg.workers)
    rb_grid = {(round(s.lambda_param, 6), round(s.c, 6)):
               {"block_ev": r["block_ev"]} for s, r in zip(specs, rb)}
    rb_ids = tuple(range(rb_blocks))
    i_rb = _point_I(rb_grid, rb_ids)
    d_rb = _point_D(rb_grid, rb_ids)
    agree2 = (_sign(i_rb) == _sign(base_i)) and (_sign(d_rb) == _sign(base_d))
    out["RB2"] = {"check": "penalty off, cap 30",
                  "comparison": "sign of I and sign of pooled D",
                  "agree": bool(agree2),
                  "detail": {"I_mb": 1000.0 * i_rb, "D_mb": d_rb,
                             "n_games_per_cell": 2 * rb_blocks * rb_per_block}}

    # RB3: median-of-blocks EV and win rate.
    med = {lam: float(np.median(grid[(lam, 0.5)]["block_ev"])) for lam in LAMBDAS}
    lam_med = max(LAMBDAS, key=lambda lam: med[lam])
    win = {lam: float(grid[(lam, 0.5)]["win_rate"]) for lam in LAMBDAS}
    lam_win = max(LAMBDAS, key=lambda lam: win[lam])
    med_lo = float(np.median(grid[(1.0, 0.1)]["block_ev"])) - float(np.median(grid[(0.0, 0.1)]["block_ev"]))
    med_hi = float(np.median(grid[(1.0, 0.9)]["block_ev"])) - float(np.median(grid[(0.0, 0.9)]["block_ev"]))
    i_med = med_lo - med_hi
    star_base = _lambda_star(grid, 0.5, cfg.train_blocks)
    agree3 = (abs(lam_med - star_base) <= 0.1 + 1e-9
              and abs(lam_win - star_base) <= 0.1 + 1e-9
              and _sign(i_med) == _sign(base_i))
    out["RB3"] = {"check": "alternative metric",
                  "comparison": "median-of-blocks EV and win rate at c=0.5",
                  "agree": bool(agree3),
                  "detail": {"median_lambda": lam_med, "win_lambda": lam_win,
                             "mean_lambda": star_base, "I_median_mb": 1000.0 * i_med}}

    # RB4: uniform claim size over {1,2,3,4}.
    rb4_per_block = max(2, cfg.rb4_games // (2 * rb_blocks))
    rb4_deals = make_deals(deck, cfg.master_seed, rb_blocks, rb4_per_block)
    specs = [CellSpec(c["cell_id"], c["lambda_param"], c["c"],
                      k_probs=UNIFORM_K_PROBS) for c in grid_cells()]
    rb4 = _run_cells(specs, deck, rb4_deals, cfg.master_seed, cfg.workers)
    rb4_grid = {(round(s.lambda_param, 6), round(s.c, 6)):
                {"block_ev": r["block_ev"]} for s, r in zip(specs, rb4)}
    i_rb4 = _point_I(rb4_grid, rb_ids)
    star_rb4 = _lambda_star(rb4_grid, 0.5, rb_ids)
    agree4 = (_sign(i_rb4) == _sign(base_i)
              and abs(star_rb4 - star_base) <= 0.1 + 1e-9)
    out["RB4"] = {"check": "alternative behavioural assumption",
                  "comparison": "uniform claim size over {1,2,3,4}",
                  "agree": bool(agree4),
                  "detail": {"I_mb": 1000.0 * i_rb4,
                             "lambda_star_c05": star_rb4,
                             "base_lambda_star_c05": star_base}}
    return out


def run_experiment(mode: str = "smoke", workers: int = 1,
                   outdir: Path | None = None,
                   overrides: dict | None = None) -> dict:
    base = SMOKE if mode == "smoke" else FULL
    params = dict(base)
    if overrides:
        params.update(overrides)
    outdir = Path(outdir or (Path("artifacts/smoke") if mode == "smoke" else Path("artifacts")))
    outdir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    timings = {}

    # 0. Pilot first: the preregistered escalation changes the cell size, so it
    # must be known before the config digest and the grid are fixed.
    t0 = time.time()
    pilot = run_pilot(FULL_DECK, master_seed=20261129,
                      games=params["pilot_games"], blocks=params["pilot_blocks"])
    timings["pilot_s"] = time.time() - t0
    escalated = bool(mode == "full" and pilot["n_recommended"] == 40_000)
    if escalated:
        params["deals_per_block"] = 2 * params["deals_per_block"]

    cfg = Config(mode=mode, outdir=outdir, workers=workers,
                 master_seed=20261129, **params)
    digest = config_digest(cfg)

    # 1. Reduced game and CFR+.
    t0 = time.time()
    game = build_reduced(max_plays=cfg.max_plays)
    timings["reduced_build_s"] = time.time() - t0
    t0 = time.time()
    avg, current, history = cfr_plus(
        game.tree, cfg.cfr_iterations, avg_start=cfg.cfr_avg_start,
        timeout_s=cfg.cfr_timeout_s, checkpoints=cfg.cfr_checkpoints,
    )
    timings["cfr_s"] = time.time() - t0
    achieved = max(h["iteration"] for h in history)
    checkpoint_strats = {(h["iteration"], "avg"): h["avg"] for h in history}
    checkpoint_strats.update({(h["iteration"], "current"): h["current"] for h in history})
    conv_rows = []
    conv_vals = {}
    hist_seconds = {h["iteration"]: h["seconds"] for h in history}
    t0 = time.time()
    for it in sorted(set(h["iteration"] for h in history)):
        target = max([c for c in cfg.cfr_checkpoints if c <= it], default=it)
        for strat_label in ("avg", "current"):
            strat = checkpoint_strats[(it, strat_label)]
            g = nashconv(game.tree, strat)
            u0 = profile_value(game.tree, strat, 0)
            conv_rows.append({
                "target_iteration": target,
                "achieved_iteration": it, "seconds": hist_seconds.get(it, 0.0),
                "strategy": strat_label,
                "value_seat0": u0, "value_seat1": -u0,
                "exploitability_lower_bound_mb": 1000.0 * g / 2.0,
                "nashconv_mb": 1000.0 * g,
                "avg_weight": max(0, it - cfg.cfr_avg_start + 1),
            })
            conv_vals[(it, strat_label)] = 1000.0 * g
    timings["best_response_s"] = time.time() - t0

    proj = project_profile(game, avg)
    lam_abs = proj["lambda_abs_pooled"]
    c_abs = proj["c_abs"]
    profile_sim = sample_profile(game, avg, cfg.profile_games, seed=12345)
    decisive_rows = _decisive_rows(game, avg)
    strategy_rows = _strategy_rows(game, avg)
    validation_rows = _validation_rows(game, avg, current, min(cfg.profile_games, 5000))

    nash_map = {}
    for it in sorted(set(h["iteration"] for h in history)):
        nash_map[str(it)] = {
            "achieved_iteration": it,
            "avg_mb": conv_vals.get((it, "avg")),
            "current_mb": conv_vals.get((it, "current")),
        }
    for target in cfg.cfr_checkpoints:
        nash_map.setdefault(str(target), None)
    stopping = None
    if 2500 in {h["iteration"] for h in history}:
        g2500 = conv_vals.get((2500, "avg"))
        g1250 = conv_vals.get((1250, "avg"))
        if g2500 is not None and g1250 is not None:
            stopping = bool(g2500 <= 10.0 and g2500 <= 0.75 * g1250)
    prof_lengths = profile_sim["play_length"]
    prof_stats = {
        "mean": float(prof_lengths.mean()),
        "median": float(np.median(prof_lengths)),
        "p90": float(np.percentile(prof_lengths, 90)),
        "p99": float(np.percentile(prof_lengths, 99)),
        "max": int(prof_lengths.max()),
        "histogram": np.bincount(prof_lengths, minlength=cfg.max_plays + 1)[: cfg.max_plays + 1].tolist(),
    }
    reduced_profile = {
        "value_seat0": profile_value(game.tree, avg, 0),
        "value_seat1": profile_value(game.tree, avg, 1),
        "lambda_abs_seat0": proj["lambda_abs_seat0"],
        "lambda_abs_seat1": proj["lambda_abs_seat1"],
        "lambda_abs_pooled": lam_abs,
        "lambda_realised_abs": proj["lambda_realised_abs"],
        "c_abs": c_abs,
        "nashconv_mb": conv_vals.get((achieved, "avg")),
        "exploitability_lower_bound_mb": 0.5 * conv_vals.get((achieved, "avg"), 0.0),
        "bound_scope": "177060_infoset_abstraction",
        "nashconv_checkpoints": nash_map,
        "iterations_requested": cfg.cfr_iterations,
        "iterations_achieved": achieved,
        "avg_start": cfg.cfr_avg_start,
        "strategy": "avg",
        "stopping_rule_met": stopping,
        "play_length": prof_stats,
        "cap_mass": float(profile_sim["cap_mass"]),
        "decisive": {str(r["threshold"]): {"n_reached": r["n_reached"],
                                          "n_decisive": r["n_decisive"],
                                          "fraction": r["fraction"]}
                     for r in decisive_rows},
        "node_count": game.nodes,
        "infoset_count": game.information_sets,
    }

    # 2. The authoritative gate pilot before the expensive grid (full only).
    gate = None
    gate_failure = None
    if mode == "full":
        t0 = time.time()
        gate = run_gate_pilot(outdir, workers=cfg.workers,
                              master_seed=cfg.master_seed,
                              games=cfg.gate_pilot_games,
                              blocks=cfg.gate_pilot_blocks,
                              bootstrap=min(cfg.bootstrap, 2000))
        timings["gate_pilot_s"] = time.time() - t0
        if not gate["passed"]:
            raise GateFailure("degeneracy gate failed on the gate pilot: "
                              + "; ".join(gate["failures"]))

    # 4. Main grid plus the single H4 cell.
    t0 = time.time()
    deals = make_deals(FULL_DECK, cfg.master_seed, cfg.n_blocks, cfg.deals_per_block)
    h4 = h4_cell(lam_abs, c_abs)
    cells = [CellSpec(c["cell_id"], c["lambda_param"], c["c"],
                      lambda_source=c["lambda_source"]) for c in grid_cells()]
    h4_spec = CellSpec(h4["cell_id"], h4["lambda_param"], h4["c"],
                       lambda_source="abs", lambda_abs=h4["lambda_abs"],
                       c_abs=h4["c_abs"], c_g=h4["c_g"])
    all_cells = cells + [h4_spec]
    results = _run_cells(all_cells, FULL_DECK, deals, cfg.master_seed, cfg.workers)
    summaries = [_cell_result_summary(r) for r in results]
    grid = {}
    for cell, summ, res in zip(cells, summaries, results):
        grid[(round(cell.lambda_param, 6), round(cell.c, 6))] = {
            **summ, "block_ev": res["block_ev"], "cell": cell,
        }
    h4_result = results[-1]
    h4_summary = summaries[-1]
    timings["grid_s"] = time.time() - t0

    surface_rows = []
    for cell, summ, res in zip(all_cells, summaries, results):
        surface_rows.append(_surface_row(cell, summ, res["block_ev"],
                                         cfg.bootstrap, 600 + cell.cell_id))
    if mode == "smoke":
        gate = _apply_gate(surface_rows, pilot, outdir, "smoke")
        gate_failure = None if gate["passed"] else GateFailure(
            "degeneracy gate failed on the smoke surface: "
            + "; ".join(gate["failures"]))

    # 5. Hypotheses, cost curve, in-class best responses.
    prof_for_h4 = dict(reduced_profile)
    prof_for_h4["h4_block_ev"] = h4_result["block_ev"]
    hyps = _hypotheses(grid, cfg, prof_for_h4)
    hyps["H1"]["interaction_mde_mb"] = pilot["interaction_mde_mb"]
    cost_rows = _cost_rows(grid, cfg)
    br_rows = _br_rows(grid, cfg)

    # 6. Robustness battery.
    t0 = time.time()
    robustness = _robustness(cfg, FULL_DECK, deals, grid, hyps)
    timings["robustness_s"] = time.time() - t0

    # 7. Write summaries.
    out_sum = outdir / "summaries"
    out_sum.mkdir(parents=True, exist_ok=True)
    columns_surface = ["lambda_param", "c", "n_games", "ev_mb", "ev_lo", "ev_hi",
                       "ev_mb_seat0", "ev_mb_seat1", "lambda_realised",
                       "challenge_rate", "challenge_rate_lo", "challenge_rate_hi",
                       "c_realised", "pile_size_at_call", "play_length_mean",
                       "play_length_median", "play_length_p90", "play_length_p99",
                       "play_length_max", "cap_mass", "cap_dominated", "lambda_source"]
    _write_csv(out_sum / "surface.csv", surface_rows, columns_surface)
    _write_csv(out_sum / "h1_blocks.csv", _h1_block_rows(grid, cfg), H1_BLOCK_COLUMNS)
    _write_csv(out_sum / "cost_curve.csv", cost_rows,
               ["c", "lambda_star_param", "lambda_param", "cost_mb", "cost_lo",
                "cost_hi", "one_sided"])
    _write_csv(out_sum / "br.csv", br_rows,
               ["role", "target_param", "br_param", "ev_mb", "ev_lo", "ev_hi", "n_games"])
    _write_csv(out_sum / "decisive.csv", decisive_rows,
               ["threshold", "n_reached", "n_decisive", "fraction", "actions_ge2", "actions_ge3"])
    _write_csv(out_sum / "play_length.csv", _play_length_rows(summaries, prof_lengths, cfg.max_plays),
               ["source", "bin_lo", "bin_hi", "count"])
    _write_csv(out_sum / "convergence.csv", conv_rows,
               ["target_iteration", "achieved_iteration", "seconds", "strategy", "value_seat0",
                "value_seat1", "exploitability_lower_bound_mb", "nashconv_mb", "avg_weight"])
    _write_csv(out_sum / "validation.csv", validation_rows,
               ["source", "exact_ev_mb", "simulated_ev_mb", "se_mb", "n_games"])
    _write_csv(out_sum / "reduced_strategy.csv", strategy_rows,
               ["infoset_class", "rank_index", "pile_bucket", "hand_bucket", "action",
                "probability", "reach", "n_nodes"])
    (out_sum / "reduced_profile.json").write_text(
        json.dumps(reduced_profile, indent=2, sort_keys=True, default=_json_default) + "\n")
    (out_sum / "hypotheses.json").write_text(
        json.dumps({**hyps, "robustness": robustness},
                   indent=2, sort_keys=True, default=_json_default) + "\n")
    (out_sum / "pilot.json").write_text(
        json.dumps(pilot, indent=2, sort_keys=True, default=_json_default) + "\n")
    (out_sum / "timings.json").write_text(
        json.dumps(timings, indent=2, sort_keys=True, default=_json_default) + "\n")
    (out_sum / "gate_pilot.json").write_text(
        json.dumps(gate or {}, indent=2, sort_keys=True, default=_json_default) + "\n")

    game_counts = {
        "main_grid": N_UNIQUE_CELLS * cfg.n_games_per_cell,
        "h4_cell": cfg.n_games_per_cell,
        "pilot": pilot["games"] * len(pilot["cells"]),
        "rb1": 4 * cfg.n_games_per_cell,
        "rb2": N_UNIQUE_CELLS * cfg.rb2_games,
        "rb4": N_UNIQUE_CELLS * cfg.rb4_games,
        "gate_pilot": N_UNIQUE_CELLS * cfg.gate_pilot_games,
    }
    manifest = {
        "master_seed": cfg.master_seed, "config_digest": digest,
        "python": sys.version.split()[0], "numpy": np.__version__,
        "platform": platform.platform(), "git_commit": _git_commit(),
        "commands": ["make setup", "make test", "make smoke", "make gate",
                     "make full", "make verify"],
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
        "wall_seconds": time.time() - started,
        "cfr_iterations_requested": cfg.cfr_iterations,
        "cfr_iterations_achieved": achieved, "cfr_avg_start": cfg.cfr_avg_start,
        "cfr_strategy": "avg", "cfr_stopping_rule_met": stopping,
        "bound_scope": "177060_infoset_abstraction", "max_plays": cfg.max_plays,
        "full_max_plays": FULL_DECK.max_plays,
        "node_count": game.nodes, "infoset_count": game.information_sets,
        "n_cells": len(all_cells), "n_games": len(all_cells) * cfg.n_games_per_cell,
        "n_blocks": cfg.n_blocks, "deals_per_block": cfg.deals_per_block,
        "bootstrap_resamples": cfg.bootstrap,
        "surface_sha256": hashlib.sha256((out_sum / "surface.csv").read_bytes()).hexdigest(),
        "prereg_commit": _prereg_commit(), "sigma_d": pilot["sigma_d"],
        "mde_mb": pilot["mde_mb"], "interaction_mde_mb": pilot["interaction_mde_mb"],
        "n_recommended": pilot["n_recommended"], "escalated_to_40000": escalated,
        "lie_composition": "one_nonmatching_min",
        "c_grid": list(C_GRID), "n_call_levels": len(C_GRID),
        "gate_thresholds": {"deadband_mb": 5.0, "pilot_deadband_mb": 10.0,
                            "distinct_orderings": 3, "premium_range_mb": 40.0,
                            "premium_significant_c": 5},
        "degeneracy_gate": {"passed": (gate or {}).get("passed", False),
                            "failures": (gate or {}).get("failures", ["gate not run"])},
        "train_blocks": list(cfg.train_blocks), "eval_blocks": list(cfg.eval_blocks),
        "h3_delta_rule": "floor_to_grid(min(0.2, lambda*, 1-lambda*))",
        "game_counts": game_counts,
        "mode": mode, "timings": timings,
    }
    (outdir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, default=_json_default) + "\n")

    # 8. Figures and report.
    t0 = time.time()
    from .figures import make_figures
    from .report import build_report

    make_figures(outdir)
    timings["figures_s"] = time.time() - t0
    t0 = time.time()
    build_report(outdir, mode=mode, config=asdict(cfg), digest=digest)
    timings["report_s"] = time.time() - t0
    timings["main_grid_games"] = N_UNIQUE_CELLS * cfg.n_games_per_cell
    timings["game_counts"] = game_counts
    (out_sum / "timings.json").write_text(
        json.dumps(timings, indent=2, sort_keys=True, default=_json_default) + "\n")
    manifest["wall_seconds"] = time.time() - started
    manifest["timings"] = timings
    (outdir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, default=_json_default) + "\n")
    if gate_failure is not None:
        raise gate_failure
    return {"outdir": str(outdir), "manifest": manifest, "timings": timings}


def _strategy_rows(game, sigma: np.ndarray) -> list[dict]:
    tree = game.tree
    prepare_tree(tree)
    reach = _profile_reach(tree, sigma)
    ranks = game.ranks
    acc: dict[tuple, dict] = {}

    def bucket(n):
        if n == 0:
            return "0"
        if n <= 2:
            return "1-2"
        if n <= 4:
            return "3-4"
        if n <= 6:
            return "5-6"
        return "7-9"

    for node in range(tree.n_nodes):
        iid = int(tree.node_infoset[node])
        if iid < 0:
            continue
        r_node = float(reach[node])
        if r_node <= 0:
            continue
        p = int(tree.node_player[node])
        Hp = game._H0[node] if p == 0 else game._H1[node]
        Cp = game._C0[node] if p == 0 else game._C1[node]
        from .reduced import dec
        hand = dec(Hp, ranks)
        pile = dec(Cp, ranks)
        rank = int(game._r[node])
        lo, hi = int(tree.edge_ptr[node]), int(tree.edge_ptr[node + 1])
        if tree.infoset_kind[iid] == 0:
            from .rules import _actions
            acts = _actions(hand, game.spec.max_k)
            a_r = hand[rank]
            for e in range(lo, hi):
                ai = int(tree.edge_action[e])
                c = acts[ai]
                if a_r == 0:
                    cls = "miss_forced"
                elif sum(c) - c[rank] > 0:
                    cls = "hold_bluff"
                else:
                    cls = "hold_truth"
                key = (cls, rank, bucket(sum(pile)), bucket(sum(hand)), str(c))
                rec = acc.setdefault(key, {"w": 0.0, "p": 0.0, "n": 0})
                prob = float(sigma[tree.edge_isaction[e]])
                rec["w"] += r_node
                rec["p"] += r_node * prob
                rec["n"] += 1
        else:
            extra = game._extra[node]
            k = extra[1]
            played = extra[0]
            from .reduced import dec as dec_
            cards = dec_(played, ranks)
            m_r = game.spec.suits - hand[rank] - pile[rank]
            u = int(game._sz0[node] if 1 - extra[2] == 0 else game._sz1[node]) + k
            if m_r < k or u < k:
                cls = "respond_impossible"
            else:
                cls = "respond_possible"
            for e in range(lo, hi):
                action = "call" if int(tree.edge_action[e]) == 1 else "pass"
                key = (cls, rank, bucket(sum(pile)), bucket(sum(hand)), action)
                rec = acc.setdefault(key, {"w": 0.0, "p": 0.0, "n": 0})
                prob = float(sigma[tree.edge_isaction[e]])
                rec["w"] += r_node
                rec["p"] += r_node * prob
                rec["n"] += 1

    rows = []
    for (cls, rank, pb, hb, action), rec in sorted(acc.items()):
        rows.append({
            "infoset_class": cls, "rank_index": rank,
            "pile_bucket": pb, "hand_bucket": hb, "action": action,
            "probability": rec["p"] / rec["w"] if rec["w"] > 0 else 0.0,
            "reach": rec["w"], "n_nodes": rec["n"],
        })
    return rows


def _decisive_rows(game, sigma: np.ndarray) -> list[dict]:
    tree = game.tree
    prepare_tree(tree)
    reach = _profile_reach(tree, sigma)
    members: dict[int, list[int]] = {}
    for node in range(tree.n_nodes):
        iid = int(tree.node_infoset[node])
        if iid >= 0:
            members.setdefault(iid, []).append(node)
    rows = []
    for threshold in (1e-3, 1e-5):
        reached = 0
        decisive = 0
        a2 = 0
        a3 = 0
        for iid, nodes in members.items():
            r = sum(float(reach[n]) for n in nodes)
            if r <= 1e-4:
                continue
            reached += 1
            base = int(tree.is_offset[iid])
            ac = int(tree.is_action_count[iid])
            probs = np.asarray([sigma[base + a] for a in range(ac)])
            cnt = int((probs > threshold).sum())
            if cnt >= 2:
                decisive += 1
                a2 += 1
            if cnt >= 3:
                a3 += 1
        rows.append({
            "threshold": threshold, "n_reached": reached, "n_decisive": decisive,
            "fraction": decisive / reached if reached else 0.0,
            "actions_ge2": a2, "actions_ge3": a3,
        })
    return rows


def _play_length_rows(grid_summaries: list[dict], profile_lengths: np.ndarray,
                      reduced_max_plays: int) -> list[dict]:
    rows = []
    # The grid plays the full game (cap 200); the profile plays the reduced
    # game (cap cfg.max_plays).  Binning both with the reduced cap dropped every
    # long grid game, so each source now uses its own cap.
    for source, lengths, cap in (
        ("full_grid", np.concatenate([s["lengths"] for s in grid_summaries]),
         FULL_DECK.max_plays),
        ("cfr_avg", profile_lengths, reduced_max_plays),
    ):
        counts, edges = np.histogram(lengths, bins=np.arange(0, cap + 2) - 0.5)
        for i, c in enumerate(counts):
            rows.append({"source": source, "bin_lo": int(edges[i]),
                         "bin_hi": int(edges[i + 1]), "count": int(c)})
    return rows


def _validation_rows(game, avg, current, n_games: int) -> list[dict]:
    from .cfr import uniform_strategy
    rows = []
    for label, strat in (("uniform", uniform_strategy(game.tree)),
                         ("cfr_avg", avg), ("cfr_current", current)):
        exact = profile_value(game.tree, strat, 0)
        sim = sample_profile(game, strat, n_games, seed=777)
        u0 = sim["u0"].astype(np.float64)
        se = u0.std(ddof=1) / np.sqrt(n_games) if n_games > 1 else 0.0
        rows.append({"source": label, "exact_ev_mb": 1000.0 * exact,
                     "simulated_ev_mb": 1000.0 * float(u0.mean()),
                     "se_mb": 1000.0 * float(se), "n_games": n_games})
    return rows


def _git_commit() -> str:
    try:
        import subprocess
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _prereg_commit() -> str:
    try:
        import subprocess
        return subprocess.check_output(
            ["git", "log", "-1", "--format=%H", "--", "docs/preregistration.md"],
            text=True,
        ).strip()
    except Exception:
        return "unknown"
