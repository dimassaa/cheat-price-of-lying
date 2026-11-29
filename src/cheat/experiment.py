"""Experiment driver: reduced solver, full-game grid, statistics, artifacts."""
from __future__ import annotations

import csv
import hashlib
import json
import multiprocessing as mp
import platform
import sys
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from . import __version__
from .br import BOUND_SCOPE, exploitability, nashconv
from .cfr import cfr_plus, prepare_tree, profile_value
from .design import (
    H4_OPPONENTS,
    LAMBDAS,
    N_UNIQUE_CELLS,
    OPPONENTS,
    TAUS,
    grid_cells,
    h1_delta,
    h4_cells,
    is_corner,
    nearest_tau,
)
from .gate import GateFailure, gate_evaluate
from .mapping import _profile_reach, project_profile
from .pilot import run_pilot
from .policies import TAU_0, _P_GE, posterior_diagnostics
from .profile_sim import sample_profile
from .reduced import build_reduced
from .rules import FULL as FULL_DECK
from .stats import (
    bootstrap_mean,
    paired_bootstrap,
    spearman_permutation,
    wilson,
)
from .tournament import CellSpec, make_deals, run_cell, simulate_block

SMOKE = dict(
    # A scaled smoke: 100 games per cell and two CFR checkpoints.  The
    # full-game cells stall near the 200-play cap, so the spec's 300-game
    # smoke does not fit three minutes on one core; this is recorded as a
    # deviation in docs/method.md and the Phase A report.
    n_blocks=5,
    deals_per_block=10,
    max_plays=12,
    cfr_iterations=250,
    cfr_checkpoints=(125, 250),
    cfr_timeout_s=70.0,
    cfr_avg_start=50,
    br_games=50,
    rb2_games=50,
    pilot_games=300,
    bootstrap=500,
    profile_games=1000,
    o7_blocks=1,
)

FULL = dict(
    n_blocks=100,
    deals_per_block=100,
    max_plays=16,
    cfr_iterations=2500,
    cfr_checkpoints=(625, 1250, 2500),
    cfr_timeout_s=330.0,
    cfr_avg_start=100,
    br_games=5000,
    rb2_games=5000,
    pilot_games=20_000,
    bootstrap=10_000,
    profile_games=20_000,
    o7_blocks=5,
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
    br_games: int
    rb2_games: int
    pilot_games: int
    bootstrap: int
    profile_games: int
    o7_blocks: int

    @property
    def n_games_per_cell(self) -> int:
        return 2 * self.n_blocks * self.deals_per_block

    @property
    def train_blocks(self) -> tuple[int, ...]:
        return tuple(range(self.n_blocks // 2))

    @property
    def eval_blocks(self) -> tuple[int, ...]:
        return tuple(range(self.n_blocks // 2, self.n_blocks))


def config_digest(cfg: Config) -> str:
    payload = {
        "rules_version": "R1-R14/rev4",
        "reduced": {"ranks": 3, "suits": 3, "max_k": 3,
                    "max_plays": cfg.max_plays, "penalty": True},
        "full": {"cards": 52, "max_k": 4, "max_plays": 200},
        "grid": {"lambda": list(LAMBDAS), "tau": list(TAUS), "tau_0": TAU_0,
                 "opponents": list(OPPONENTS)},
        "challenge_rule": "belief_hypergeometric",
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
        "br_n_games": cfg.br_games,
        "h1_delta_rule": "floor_to_grid(min(0.2, lambda*, 1-lambda*))",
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
    raise TypeError(type(o))


def _cell_result_summary(result: dict) -> dict:
    blocks = result["blocks"]
    lengths = np.concatenate([b["play_lengths"] for b in blocks]) if blocks else np.array([], dtype=np.int16)
    n_games = sum(b["n_games"] for b in blocks)
    sum_focal = sum(b["sum_focal"] for b in blocks)
    sum_seat0 = sum(b["ev_seat0"] * b["n_games"] / 2 for b in blocks)
    sum_seat1 = sum(b["ev_seat1"] * b["n_games"] / 2 for b in blocks)
    lie_sum = sum(b["lambda_realised"] * b["play_total_focal"] for b in blocks)
    play_total = sum(b["play_total_focal"] for b in blocks)
    resp_total = sum(b["resp_total_focal"] for b in blocks)
    challenges = sum(b["challenges_focal"] for b in blocks)
    false_chal = sum(b["false_challenges_focal"] for b in blocks)
    pile_sum = sum(b["pile_size_at_call"] * b["challenges_focal"] for b in blocks)
    wins = sum(b["wins"] for b in blocks)
    cap = sum(b["cap_mass"] * b["n_games"] for b in blocks)
    return {
        "n_games": n_games,
        "ev": sum_focal / max(1, n_games),
        "ev_seat0": sum_seat0 / max(1, n_games / 2),
        "ev_seat1": sum_seat1 / max(1, n_games / 2),
        "lambda_realised": lie_sum / max(1, play_total),
        "challenge_rate": challenges / max(1, resp_total),
        "challenge_accuracy": false_chal / max(1, challenges),
        "pile_size_at_call": pile_sum / max(1, challenges),
        "play_total": play_total, "resp_total": resp_total,
        "challenges": challenges,
        "win_rate": wins / max(1, n_games),
        "cap_mass": cap / max(1, n_games),
        "lengths": lengths,
        "block_ev": result["block_ev"],
    }


def _wilson_from_rate(rate: float, n: int) -> tuple[float, float]:
    k = int(round(rate * n))
    return wilson(k, n)


def _surface_row(cell: CellSpec, summary: dict, block_ev: np.ndarray,
                 n_blocks: int, resamples: int, seed: int) -> dict:
    mean, lo, hi = bootstrap_mean(block_ev, resamples=resamples, seed=seed)
    lengths = summary["lengths"] if summary["lengths"].size else np.array([0])
    n_games = summary["n_games"]
    cr_lo, cr_hi = _wilson_from_rate(summary["challenge_rate"], summary["resp_total"])
    return {
        "lambda_param": cell.lambda_param,
        "tau": cell.tau,
        "opponent": cell.opponent,
        "n_games": n_games,
        "ev_mb": 1000.0 * summary["ev"],
        "ev_lo": 1000.0 * lo,
        "ev_hi": 1000.0 * hi,
        "ev_mb_seat0": 1000.0 * summary["ev_seat0"],
        "ev_mb_seat1": 1000.0 * summary["ev_seat1"],
        "lambda_realised": summary["lambda_realised"],
        "challenge_rate": summary["challenge_rate"],
        "challenge_rate_lo": cr_lo,
        "challenge_rate_hi": cr_hi,
        "pile_size_at_call": summary["pile_size_at_call"],
        "play_length_mean": float(lengths.mean()),
        "play_length_median": float(np.median(lengths)),
        "play_length_p90": float(np.percentile(lengths, 90)),
        "play_length_max": int(lengths.max()),
        "cap_mass": summary["cap_mass"],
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


def _field_block_ev(grid: dict, lam: float, tau: float,
                    opps: tuple[str, ...]) -> np.ndarray:
    vals = []
    for opp in opps:
        r = grid[(lam, tau, opp)]
        vals.append(r["block_ev"])
    return np.mean(np.vstack(vals), axis=0)


def _field_ev_at(grid: dict, lam: float, tau: float,
                 opps: tuple[str, ...], ids: tuple[int, ...]) -> float:
    return float(np.mean(_field_block_ev(grid, lam, tau, opps)[list(ids)]))


def _argmax_lambda(grid: dict, tau: float, opps: tuple[str, ...],
                   ids: tuple[int, ...]) -> float:
    best = None
    best_v = -1e9
    for lam in LAMBDAS:
        v = _field_ev_at(grid, lam, tau, opps, ids)
        if v > best_v + 1e-12:
            best_v = v
            best = lam
    return float(best)


def _gate_rows(cells, summaries, results, resamples: int) -> tuple[list[dict], dict]:
    """Minimal surface rows and block grid for the degeneracy gate."""
    rows = []
    grid = {}
    for cell, summ, res in zip(cells, summaries, results):
        mean, lo, hi = bootstrap_mean(res["block_ev"], resamples=resamples,
                                      seed=900 + cell.cell_id)
        rows.append({
            "lambda_param": cell.lambda_param, "tau": cell.tau,
            "opponent": cell.opponent, "n_games": summ["n_games"],
            "ev_mb": 1000.0 * mean, "ev_lo": 1000.0 * lo,
            "ev_hi": 1000.0 * hi, "cap_mass": summ["cap_mass"],
            "challenge_rate": summ["challenge_rate"],
            "lambda_source": cell.lambda_source,
        })
        grid[(cell.lambda_param, cell.tau, cell.opponent)] = {
            **summ, "block_ev": res["block_ev"],
        }
    return rows, grid


def _gate_field_star(grid: dict, train_ids: tuple[int, ...]) -> dict[float, float]:
    return {tau: _argmax_lambda(grid, tau, OPPONENTS, train_ids) for tau in TAUS}


def _apply_gate(rows, field_star, pilot, outdir: Path, mode: str) -> dict:
    gate_pilot = dict(pilot)
    gate_pilot["mode"] = mode
    gate_pilot["field_star"] = field_star
    gate_pilot["posterior"] = pilot.get("posterior") or posterior_diagnostics()
    gate = gate_evaluate(rows, gate_pilot)
    (outdir / "gate.json").write_text(
        json.dumps(gate, indent=2, sort_keys=True, default=_json_default) + "\n")
    return gate


def _cost_rows(grid: dict, field_star: dict[float, float], resamples: int,
               train_ids: tuple[int, ...], eval_ids: tuple[int, ...], seed: int) -> tuple[list[dict], dict]:
    rows = []
    field_costs = {}
    for tau in TAUS:
        star = field_star[tau]
        ev_star = _field_block_ev(grid, star, tau, OPPONENTS)
        for opp in OPPONENTS + ("field",):
            opps = OPPONENTS if opp == "field" else (opp,)
            if opp == "field":
                star_o = star
            else:
                star_o = _argmax_lambda(grid, tau, opps, train_ids)
            base = _field_block_ev(grid, star_o, tau, opps)
            for lam in LAMBDAS:
                cell = _field_block_ev(grid, lam, tau, opps)
                diff = base - cell
                mean, lo, hi = bootstrap_mean(diff[list(eval_ids)], resamples=resamples,
                                              seed=seed + len(rows))
                rows.append({
                    "tau": tau, "opponent": opp,
                    "lambda_star_param": star_o, "lambda_param": lam,
                    "cost_mb": 1000.0 * mean, "cost_lo": 1000.0 * lo,
                    "cost_hi": 1000.0 * hi,
                })
                if opp == "field":
                    field_costs.setdefault(tau, {})[lam] = diff
    return rows, field_costs


def _hypotheses(grid: dict, field_star: dict[float, float],
                field_costs: dict, cfg: Config, profile: dict) -> dict:
    eval_ids = cfg.eval_blocks
    resamples = cfg.bootstrap
    out = {}

    # H1: pooled over-lie vs under-lie asymmetry at the grid optimum.
    corner_taus = [t for t in TAUS if is_corner(field_star[t])]
    per_tau = []
    d_blocks = {}
    for tau in TAUS:
        star = field_star[tau]
        ev_star = _field_block_ev(grid, star, tau, OPPONENTS)
        if is_corner(star):
            if star == 0.0:
                c = ev_star - _field_block_ev(grid, 0.1, tau, OPPONENTS)
                d = 2000.0 * c
            else:
                c = ev_star - _field_block_ev(grid, 0.9, tau, OPPONENTS)
                d = -2000.0 * c
            d_blocks[tau] = d
            per_tau.append({"tau": tau, "lambda_star": star, "one_sided": True,
                            "D_mb": float(d[list(eval_ids)].mean()),
                            "delta": 0.0})
        else:
            delta = h1_delta(star)
            over = ev_star - _field_block_ev(grid, round(star + delta, 10), tau, OPPONENTS)
            under = ev_star - _field_block_ev(grid, round(star - delta, 10), tau, OPPONENTS)
            d = 1000.0 * (0.2 / (2.0 * delta)) * (over - under)
            d_blocks[tau] = d
            per_tau.append({"tau": tau, "lambda_star": star, "one_sided": False,
                            "delta": delta,
                            "c_over_mb": 1000.0 * (0.2 / (2.0 * delta)) * float(over[list(eval_ids)].mean()),
                            "c_under_mb": 1000.0 * (0.2 / (2.0 * delta)) * float(under[list(eval_ids)].mean()),
                            "D_mb": float(d[list(eval_ids)].mean())})
    if corner_taus:
        # No pooled confirmatory statistic; report the descriptive values.
        first = corner_taus[0]
        vec = d_blocks[first][list(eval_ids)]
        stat, lo, hi = bootstrap_mean(vec, resamples=resamples, seed=101)
        out["H1"] = {
            "statistic": stat, "ci_lo": lo, "ci_hi": hi,
            "p": None, "method": "corner: one-sided descriptive, no pooled test",
            "n": int(len(eval_ids)), "decision": "not supported (corner lambda*)",
            "estimand": "D(tau) = 1000*(0.2/(2*delta))*(C(lambda*+delta)-C(lambda*-delta))",
            "delta": 0.0, "one_sided": True, "per_tau": per_tau,
        }
    else:
        pooled = np.mean(np.vstack([d_blocks[t] for t in TAUS]), axis=0)
        stat, lo, hi = bootstrap_mean(pooled[list(eval_ids)], resamples=resamples, seed=101)
        out["H1"] = {
            "statistic": stat, "ci_lo": lo, "ci_hi": hi,
            "p": None, "method": "paired block bootstrap, 10,000 resamples",
            "n": int(len(eval_ids)), "decision": "supported" if lo > 0 else "not supported",
            "estimand": "mean over tau of D(tau)",
            "delta": {str(t): h1_delta(field_star[t]) for t in TAUS},
            "one_sided": False, "per_tau": per_tau,
        }

    # H2: interior optimum.
    h2 = []
    interior = 0
    for tau in TAUS:
        star = field_star[tau]
        ev_star = _field_block_ev(grid, star, tau, OPPONENTS)
        d0 = ev_star - _field_block_ev(grid, 0.0, tau, OPPONENTS)
        d1 = ev_star - _field_block_ev(grid, 1.0, tau, OPPONENTS)
        m0, l0, h0 = bootstrap_mean(d0[list(eval_ids)], resamples=resamples, seed=201 + int(tau * 100), level=0.975)
        m1, l1, h1v = bootstrap_mean(d1[list(eval_ids)], resamples=resamples, seed=301 + int(tau * 100), level=0.975)
        ok = (0.1 - 1e-9 <= star <= 0.9 + 1e-9) and l0 > 0 and l1 > 0
        interior += int(0.1 - 1e-9 <= star <= 0.9 + 1e-9)
        h2.append({"tau": tau, "lambda_star": star,
                   "vs_zero_mb": [1000.0 * m0, 1000.0 * l0, 1000.0 * h0],
                   "vs_one_mb": [1000.0 * m1, 1000.0 * l1, 1000.0 * h1v],
                   "both_lower_positive": bool(l0 > 0 and l1 > 0)})
    supported = sum(1 for x in h2 if x["both_lower_positive"]) >= 4 and interior >= 4
    out["H2"] = {
        "statistic": int(interior), "ci_lo": None, "ci_hi": None, "p": None,
        "method": "paired 97.5% bootstrap intervals within each tau",
        "n": int(len(eval_ids)), "decision": "supported" if supported else "not supported",
        "interior_count": int(interior), "per_tau": h2,
    }

    # H3: Spearman direction, exploratory.
    rho, p = spearman_permutation(np.asarray(TAUS), np.asarray([field_star[t] for t in TAUS]))
    out["H3"] = {
        "statistic": rho, "ci_lo": None, "ci_hi": None, "p": p,
        "method": "exact permutation over 720 orderings",
        "n": 6, "decision": "exploratory; direction consistent" if rho <= -0.6 else "exploratory; no direction",
    }

    # H4: projection vs field optimum at tau_g.
    lam_abs = float(profile["lambda_abs_pooled"])
    tau_g = float(nearest_tau(profile["tau_abs"]))
    try:
        star_field = _argmax_lambda(grid, tau_g, H4_OPPONENTS, cfg.train_blocks)
        # H4 cells are addressed by their synthetic ids in the grid.
        abs_vals = []
        for opp in H4_OPPONENTS:
            r = grid[(lam_abs, tau_g, opp)]
            abs_vals.append(r["block_ev"])
        abs_field = np.mean(np.vstack(abs_vals), axis=0)
        opt_field = _field_block_ev(grid, star_field, tau_g, H4_OPPONENTS)
        gap = opt_field - abs_field
        m, lo, hi = bootstrap_mean(gap[list(eval_ids)], resamples=resamples, seed=401)
        gap_mb = 1000.0 * m
        dropped = gap_mb > 20.0
        out["H4"] = {
            "statistic": gap_mb, "ci_lo": 1000.0 * lo, "ci_hi": 1000.0 * hi,
            "p": None, "method": "descriptive paired block bootstrap",
            "n": int(len(eval_ids)),
            "decision": "dropped (point gap > 20 mb)" if dropped else "descriptive",
            "lambda_object": "lambda_abs",
            "lambda_abs": lam_abs, "tau_abs": float(profile["tau_abs"]),
            "tau_g": tau_g, "abs_tau_gap": abs(tau_g - float(profile["tau_abs"])),
            "lambda_star_field": star_field,
            "cells": [{"opponent": o, "ev_mb": 1000.0 * float(np.mean(grid[(lam_abs, tau_g, o)]["block_ev"][list(eval_ids)]))}
                      for o in H4_OPPONENTS],
        }
    except KeyError:
        out["H4"] = {"statistic": None, "ci_lo": None, "ci_hi": None, "p": None,
                     "method": "not run: projection cells missing", "n": 0,
                     "decision": "dropped", "lambda_object": "lambda_abs"}

    # H5: counting value of lying.
    per_tau = []
    d5 = []
    for tau in TAUS:
        star = field_star[tau]
        e4 = _field_block_ev(grid, star, tau, ("O4",))
        e3 = _field_block_ev(grid, star, tau, ("O3",))
        per_tau.append({"tau": tau, "lambda_star": star,
                        "delta_mb": 1000.0 * float((e4 - e3)[list(eval_ids)].mean())})
        d5.append(e4 - e3)
    pooled = np.mean(np.vstack(d5), axis=0)
    m, lo, hi = bootstrap_mean(pooled[list(eval_ids)], resamples=resamples, seed=501)
    out["H5"] = {
        "statistic": 1000.0 * m, "ci_lo": 1000.0 * lo, "ci_hi": 1000.0 * hi,
        "p": None, "method": "paired block bootstrap", "n": int(len(eval_ids)),
        "decision": "supported" if (hi < 0) else "not supported",
        "per_tau": per_tau,
    }
    return out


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
                cls = "respond_uncertain"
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
            if cnt >= 2:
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
                      max_plays: int) -> list[dict]:
    rows = []
    for source, lengths in (("full_grid", np.concatenate([s["lengths"] for s in grid_summaries])),
                            ("cfr_avg", profile_lengths)):
        counts, edges = np.histogram(lengths, bins=np.arange(0, max_plays + 2) - 0.5)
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


def _robustness(cfg: Config, deck, deals, grid: dict, field_star: dict,
                h1_stat: float) -> dict:
    out = {}
    eval_ids = cfg.eval_blocks
    resamples = cfg.bootstrap
    # RB1: fresh seed on the headline cell.
    tau = 0.5
    star = field_star[tau]
    base_cell = CellSpec(9101, "O4", star, tau)
    alt_deals = make_deals(deck, 771113, cfg.n_blocks, cfg.deals_per_block)
    r = run_cell(deck, base_cell, alt_deals, master_seed=771113)
    base = grid[(star, tau, "O4")]["block_ev"].mean()
    alt = r["block_ev"].mean()
    half = 0.5 * (_surface_row(base_cell, _cell_result_summary(r), r["block_ev"],
                               cfg.n_blocks, resamples, 1)["ev_hi"] -
                  _surface_row(base_cell, _cell_result_summary(r), r["block_ev"],
                               cfg.n_blocks, resamples, 1)["ev_lo"]) / 1000.0
    agree = abs(alt - base) <= 2.0 * half
    out["RB1"] = {"check": "independent seed split", "comparison": "headline cell seed 771113",
                  "agree": bool(agree), "base_ev": float(base), "alt_ev": float(alt),
                  "detail": "sign and two-CI-half-width rule"}

    # RB2: penalty off, cap 30.
    cells = [CellSpec(c["cell_id"], c["opponent"], c["lambda_param"], c["tau"],
                      penalty=False, max_plays=30) for c in grid_cells()]
    rb2 = _run_cells(cells, deck, deals, cfg.master_seed, cfg.workers)
    rb2_grid = {(c.lambda_param, c.tau, c.opponent): _cell_result_summary(r)
                for c, r in zip(cells, rb2)}
    rb2_block = {(c.lambda_param, c.tau, c.opponent): r["block_ev"]
                 for c, r in zip(cells, rb2)}
    # Recompute a lightweight D sign using the field at tau=0.5.
    def field_ev(g, b, lam, tau):
        return float(np.mean([b[(lam, tau, o)][list(eval_ids)].mean() for o in OPPONENTS]))
    star_rb = max(LAMBDAS, key=lambda l: field_ev(rb2_grid, rb2_block, l, 0.5))
    if is_corner(star_rb):
        sign_rb = 0
    else:
        d = h1_delta(star_rb)
        over = field_ev(rb2_grid, rb2_block, star_rb, 0.5) - field_ev(rb2_grid, rb2_block, round(star_rb + d, 10), 0.5)
        under = field_ev(rb2_grid, rb2_block, star_rb, 0.5) - field_ev(rb2_grid, rb2_block, round(star_rb - d, 10), 0.5)
        sign_rb = int(np.sign(over - under))
    base_sign = int(np.sign(h1_stat)) if abs(h1_stat) > 1e-12 else 0
    out["RB2"] = {"check": "penalty off, cap 30", "comparison": "cost asymmetry sign",
                  "agree": bool(sign_rb == base_sign), "detail": {"rb_sign": sign_rb,
                                                                  "base_sign": base_sign,
                                                                  "lambda_star_rb2": star_rb}}

    # RB3: median-of-blocks and win-rate metric.
    lam_median = {}
    lam_win = {}
    for tau in TAUS:
        best_m, best_mv = LAMBDAS[0], -1e9
        best_w, best_wv = LAMBDAS[0], -1e9
        for lam in LAMBDAS:
            evs = [grid[(lam, tau, o)]["block_ev"][list(eval_ids)] for o in OPPONENTS]
            med = float(np.median(np.vstack(evs)))
            win = float(np.mean([grid[(lam, tau, o)]["win_rate"] for o in OPPONENTS]))
            if med > best_mv:
                best_mv, best_m = med, lam
            if win > best_wv:
                best_wv, best_w = win, lam
        lam_median[tau] = best_m
        lam_win[tau] = best_w
    agree3 = all(abs(lam_median[t] - field_star[t]) <= 0.1 + 1e-9 for t in TAUS) and \
             all(abs(lam_win[t] - field_star[t]) <= 0.1 + 1e-9 for t in TAUS)
    out["RB3"] = {"check": "alternative metric", "comparison": "median-of-blocks EV and win rate",
                  "agree": bool(agree3), "detail": {"median_lambda": lam_median,
                                                     "win_lambda": lam_win,
                                                     "mean_lambda": field_star}}

    # RB4: Beta(2,2) prior and the no-counting O6 variant.
    base36 = 0.5
    specs = [
        ("prior22", CellSpec(9201, "O6", 0.5, 0.5, o6_prior=2.0)),
        ("nocount", CellSpec(9202, "O6", 0.5, 0.5, o6_counting=False)),
    ]
    rb4_games = 300 if cfg.mode == "smoke" else 2000
    rb4_deals = make_deals(deck, cfg.master_seed, 5, max(2, rb4_games // 10))
    diffs = []
    base_rate = 0.0
    for b in range(5):
        base_rate += simulate_block(deck, CellSpec(9200, "O6", 0.5, 0.5), *rb4_deals[b],
                                    block_id=b, master_seed=cfg.master_seed)["challenge_rate"] / 5
    for label, spec in specs:
        rate = 0.0
        for b in range(5):
            rate += simulate_block(deck, spec, *rb4_deals[b], block_id=b,
                                   master_seed=cfg.master_seed)["challenge_rate"] / 5
        diffs.append(abs(rate - base_rate))
    out["RB4"] = {"check": "alternative model assumption",
                  "comparison": "Beta(2,2) and no-counting O6",
                  "agree": bool(max(diffs) <= 0.03), "detail": {"challenge_rate_deltas": diffs}}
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
    cfg = Config(mode=mode, outdir=outdir, workers=workers,
                 master_seed=20261129, **params)
    started = time.time()
    timings = {}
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
                "achieved_iteration": it, "seconds": hist_seconds.get(it, 0.0), "strategy": strat_label,
                "value_seat0": u0, "value_seat1": -u0,
                "exploitability_lower_bound_mb": 1000.0 * g / 2.0,
                "nashconv_mb": 1000.0 * g, "avg_weight": max(0, it - cfg.cfr_avg_start + 1),
            })
            conv_vals[(it, strat_label)] = 1000.0 * g
    timings["best_response_s"] = time.time() - t0

    proj = project_profile(game, avg)
    tau_abs = proj["tau_abs"]
    tau_g = nearest_tau(tau_abs)
    lam_abs = proj["lambda_abs_pooled"]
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
        "tau_abs": tau_abs,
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

    # 2. Pilot (sigma_d and the posterior diagnostics) before the gate.
    t0 = time.time()
    pilot = run_pilot(FULL_DECK, master_seed=cfg.master_seed,
                      games=cfg.pilot_games, blocks=5)
    timings["pilot_s"] = time.time() - t0

    cells = [CellSpec(c["cell_id"], c["opponent"], c["lambda_param"], c["tau"],
                      lambda_source=c["lambda_source"]) for c in grid_cells()]

    # The full run gates a 2,000-game pilot surface before spending the
    # 20,000-game grid; a failure stops the campaign here.
    full_gate = None
    gate_failure = None
    if mode == "full":
        pilot_deals = make_deals(FULL_DECK, cfg.master_seed, 10, 100)
        pilot_results = _run_cells(cells, FULL_DECK, pilot_deals,
                                   cfg.master_seed, cfg.workers)
        pilot_summaries = [_cell_result_summary(r) for r in pilot_results]
        pilot_rows, pilot_grid = _gate_rows(cells, pilot_summaries, pilot_results,
                                            min(cfg.bootstrap, 1000))
        pilot_star = _gate_field_star(pilot_grid, tuple(range(5)))
        full_gate = _apply_gate(pilot_rows, pilot_star, pilot, outdir, "full")
        if not full_gate["passed"]:
            raise GateFailure("degeneracy gate failed on the full pilot: "
                              + "; ".join(full_gate["failures"]))

    # 3. Main grid plus H4 cells.
    t0 = time.time()
    deals = make_deals(FULL_DECK, cfg.master_seed, cfg.n_blocks, cfg.deals_per_block)
    h4 = [CellSpec(c["cell_id"], c["opponent"], c["lambda_param"], c["tau"],
                   lambda_source="abs", lambda_abs=c["lambda_abs"],
                   tau_abs=c["tau_abs"], opponent_lambda=c["opponent_lambda"])
          for c in h4_cells(lam_abs, tau_abs)]
    all_cells = cells + h4
    results = _run_cells(all_cells, FULL_DECK, deals, cfg.master_seed, cfg.workers)
    summaries = [_cell_result_summary(r) for r in results]
    grid = {}
    for cell, summ, res in zip(all_cells, summaries, results):
        grid[(cell.lambda_param, cell.tau, cell.opponent)] = {
            **summ, "block_ev": res["block_ev"], "cell": cell,
        }
    for lam in LAMBDAS:
        for opp in ("O1", "O2"):
            base = grid[(lam, 0.5, opp)]
            for tau in TAUS:
                grid[(lam, tau, opp)] = base
    timings["grid_s"] = time.time() - t0

    surface_rows = []
    for cell, summ, res in zip(all_cells, summaries, results):
        surface_rows.append(_surface_row(cell, summ, res["block_ev"], cfg.n_blocks,
                                         cfg.bootstrap, 600 + cell.cell_id))

    # 4. Field optima, gate, cost curves.
    field_star = _gate_field_star(grid, tuple(range(cfg.n_blocks // 2)))
    if mode == "full":
        # The gate that authorises the campaign is the pilot gate above.
        gate = full_gate
    else:
        gate = _apply_gate(surface_rows, field_star, pilot, outdir, "smoke")
        # The smoke still writes its full artifact chain so the gate evidence
        # can be inspected; it exits nonzero after the report is built.
        gate_failure = None if gate["passed"] else GateFailure(
            "degeneracy gate failed on the smoke surface: "
            + "; ".join(gate["failures"]))
    cost_rows, field_costs = _cost_rows(grid, field_star, cfg.bootstrap, cfg.train_blocks, cfg.eval_blocks, 700)
    hyps = _hypotheses(grid, field_star, field_costs, cfg, reduced_profile)

    # 4. O7 best response table (all candidates in parallel, then select).
    t0 = time.time()
    o7_deals = make_deals(FULL_DECK, cfg.master_seed + 1, cfg.o7_blocks,
                          max(2, cfg.br_games // (2 * cfg.o7_blocks)))
    candidates = [(lam, tau) for lam in LAMBDAS for tau in TAUS]
    candidates += [(0.5, 2.0), (0.5, 0.0), (0.5, 0.5)]  # O1, O2, O6 approximations
    o7_specs = []
    o7_meta = []
    for target in OPPONENTS:
        for i, (lam, tau) in enumerate(candidates):
            spec = CellSpec(
                9300 + i, target, lam, tau,
                opponent_lambda=(None if target == "O5" else 0.5),
                lambda_abs=(lam_abs if target == "O5" else None),
                tau_abs=(tau_abs if target == "O5" else None),
            )
            o7_specs.append(spec)
            label = ("O1" if (lam, tau) == (0.5, 2.0)
                     else "O2" if (lam, tau) == (0.5, 0.0)
                     else "O6-approx" if (lam, tau) == (0.5, 0.5)
                     else f"grid({lam:.1f},{tau:.2f})")
            o7_meta.append((target, lam, tau, label, i))
    o7_results = _run_cells(o7_specs, FULL_DECK, o7_deals, cfg.master_seed, cfg.workers)
    br_rows = []
    for ti, target in enumerate(OPPONENTS):
        best = None
        for j in range(ti * len(candidates), (ti + 1) * len(candidates)):
            r = o7_results[j]
            ev = float(r["block_ev"].mean())
            if best is None or ev > best[0]:
                best = (ev, r, j)
        ev, r, j = best
        _, lam, tau, label, i = o7_meta[j]
        m, lo, hi = bootstrap_mean(r["block_ev"], resamples=cfg.bootstrap, seed=800 + i)
        br_rows.append({"target": target, "br_policy": label, "br_lambda_param": lam,
                        "br_tau": tau, "ev_mb": 1000.0 * m, "ev_lo": 1000.0 * lo,
                        "ev_hi": 1000.0 * hi,
                        "n_games": int(r["block_ev"].size * 2 * o7_deals[0][0].shape[0])})
    timings["br_s"] = time.time() - t0

    # 5. Robustness.
    t0 = time.time()
    robustness = _robustness(cfg, FULL_DECK, deals, grid, field_star,
                             float(hyps.get('H1', {}).get('statistic') or 0.0))
    timings["robustness_s"] = time.time() - t0

    # 6. Write summaries.
    out_sum = outdir / "summaries"
    out_sum.mkdir(parents=True, exist_ok=True)
    columns_surface = ["lambda_param", "tau", "opponent", "n_games", "ev_mb", "ev_lo", "ev_hi",
                       "ev_mb_seat0", "ev_mb_seat1", "lambda_realised", "challenge_rate",
                       "challenge_rate_lo", "challenge_rate_hi", "pile_size_at_call",
                       "play_length_mean", "play_length_median", "play_length_p90",
                       "play_length_max", "cap_mass", "lambda_source"]
    _write_csv(out_sum / "surface.csv", surface_rows, columns_surface)
    _write_csv(out_sum / "cost_curve.csv", cost_rows,
               ["tau", "opponent", "lambda_star_param", "lambda_param", "cost_mb", "cost_lo", "cost_hi"])
    _write_csv(out_sum / "br.csv", br_rows,
               ["target", "br_policy", "br_lambda_param", "br_tau", "ev_mb", "ev_lo", "ev_hi", "n_games"])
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

    # A first manifest so the report can name the run; rewritten below with
    # the final figure/report timings.
    manifest = {
        "master_seed": cfg.master_seed, "config_digest": digest,
        "python": sys.version.split()[0], "numpy": np.__version__,
        "platform": platform.platform(), "git_commit": _git_commit(),
        "commands": ["make setup", "make test", "make smoke", "make full", "make verify"],
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
        "wall_seconds": time.time() - started,
        "cfr_iterations_requested": cfg.cfr_iterations,
        "cfr_iterations_achieved": achieved, "cfr_avg_start": cfg.cfr_avg_start,
        "cfr_strategy": "avg", "cfr_stopping_rule_met": stopping,
        "bound_scope": "177060_infoset_abstraction", "max_plays": cfg.max_plays,
        "node_count": game.nodes, "infoset_count": game.information_sets,
        "n_cells": len(all_cells), "n_games": len(all_cells) * cfg.n_games_per_cell,
        "n_blocks": cfg.n_blocks, "deals_per_block": cfg.deals_per_block,
        "surface_sha256": hashlib.sha256((out_sum / "surface.csv").read_bytes()).hexdigest(),
        "prereg_commit": _prereg_commit(), "sigma_d": pilot["sigma_d"],
        "mde_mb": pilot["mde_mb"], "lie_composition": "one_nonmatching_min",
        "tau_0": TAU_0, "posterior_table_entries": int(_P_GE.size),
        "degeneracy_gate": {"passed": gate["passed"], "failures": gate["failures"]},
        "train_blocks": list(cfg.train_blocks), "eval_blocks": list(cfg.eval_blocks),
        "br_n_games": cfg.br_games,
        "h1_delta_rule": "floor_to_grid(min(0.2, lambda*, 1-lambda*))",
        "mode": mode, "timings": timings,
    }
    (outdir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, default=_json_default) + "\n")

    # 7. Figures and report.
    t0 = time.time()
    from .figures import make_figures
    from .report import build_report

    make_figures(outdir)
    timings["figures_s"] = time.time() - t0
    t0 = time.time()
    build_report(outdir, mode=mode, config=asdict(cfg), digest=digest)
    timings["report_s"] = time.time() - t0
    (out_sum / "timings.json").write_text(
        json.dumps(timings, indent=2, sort_keys=True, default=_json_default) + "\n")

    # 8. Manifest.
    manifest = {
        "master_seed": cfg.master_seed,
        "config_digest": digest,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "platform": platform.platform(),
        "git_commit": _git_commit(),
        "commands": ["make setup", "make test", "make smoke", "make full", "make verify"],
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
        "wall_seconds": time.time() - started,
        "cfr_iterations_requested": cfg.cfr_iterations,
        "cfr_iterations_achieved": achieved,
        "cfr_avg_start": cfg.cfr_avg_start,
        "cfr_strategy": "avg",
        "cfr_stopping_rule_met": stopping,
        "bound_scope": "177060_infoset_abstraction",
        "max_plays": cfg.max_plays,
        "node_count": game.nodes,
        "infoset_count": game.information_sets,
        "n_cells": len(all_cells),
        "n_games": len(all_cells) * cfg.n_games_per_cell,
        "n_blocks": cfg.n_blocks,
        "deals_per_block": cfg.deals_per_block,
        "surface_sha256": hashlib.sha256((out_sum / "surface.csv").read_bytes()).hexdigest(),
        "prereg_commit": _prereg_commit(),
        "sigma_d": pilot["sigma_d"],
        "mde_mb": pilot["mde_mb"],
        "lie_composition": "one_nonmatching_min",
        "tau_0": TAU_0,
        "posterior_table_entries": int(_P_GE.size),
        "degeneracy_gate": {"passed": gate["passed"], "failures": gate["failures"]},
        "train_blocks": list(cfg.train_blocks),
        "eval_blocks": list(cfg.eval_blocks),
        "br_n_games": cfg.br_games,
        "h1_delta_rule": "floor_to_grid(min(0.2, lambda*, 1-lambda*))",
        "mode": mode,
        "timings": timings,
    }
    (outdir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, default=_json_default) + "\n")
    if gate_failure is not None:
        raise gate_failure
    return {"outdir": str(outdir), "manifest": manifest, "timings": timings}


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
