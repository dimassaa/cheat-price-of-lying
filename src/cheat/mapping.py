"""Moment projection of the reduced average profile onto full-game scalars.

The projection keeps only the numbers the full-game policy family can hold
fixed: the conditional lie rate of each seat, the realised lie rate and the
challenge frequency.  It is a reference point, not a strategy isomorphism.
"""
from __future__ import annotations

import numpy as np

from .cfr import prepare_tree
from .reduced import dec
from .rules import _actions


def _profile_reach(tree, sigma: np.ndarray) -> np.ndarray:
    n = tree.n_nodes
    reach = np.zeros(n, dtype=np.float64)
    reach[tree.root_nodes] += tree.root_weights
    for level_idx in range(len(tree.height_levels)):
        eidx = tree.edges_by_height[level_idx]
        src = tree.edge_node[eidx]
        dst = tree.edge_child[eidx]
        keep = dst >= 0
        if not keep.all():
            src = src[keep]
            dst = dst[keep]
            eidx = eidx[keep]
        if eidx.size == 0:
            continue
        reach += np.bincount(
            dst, weights=reach[src] * sigma[tree.edge_isaction[eidx]], minlength=n
        )
    return reach


def project_profile(game, sigma: np.ndarray) -> dict:
    tree = game.tree
    prepare_tree(tree)
    reach = _profile_reach(tree, sigma)
    ranks = game.ranks
    max_k = game.spec.max_k

    seat_num = [0.0, 0.0]
    seat_den = [0.0, 0.0]
    all_num = 0.0
    all_den = 0.0
    realised_num = 0.0
    realised_den = 0.0
    forced_num = 0.0
    forced_den = 0.0
    chal_num = 0.0
    chal_den = 0.0

    for node in range(tree.n_nodes):
        iid = int(tree.node_infoset[node])
        if iid < 0:
            continue
        r = reach[node]
        if r <= 0.0:
            continue
        lo, hi = int(tree.edge_ptr[node]), int(tree.edge_ptr[node + 1])
        if tree.infoset_kind[iid] == 0:  # play node
            p = int(tree.node_player[node])
            Hp = game._H0[node] if p == 0 else game._H1[node]
            hand = dec(Hp, ranks)
            acts = _actions(hand, max_k)
            rank = int(game._r[node])
            a_r = hand[rank]
            lie_mass = 0.0
            for e in range(lo, hi):
                ai = int(tree.edge_action[e])
                c = acts[ai]
                if sum(c) - c[rank] > 0:
                    lie_mass += float(sigma[tree.edge_isaction[e]])
            realised_num += r * lie_mass
            realised_den += r
            if a_r >= 1:
                seat_num[p] += r * lie_mass
                seat_den[p] += r
                all_num += r * lie_mass
                all_den += r
            else:
                forced_num += r * lie_mass
                forced_den += r
        else:  # respond node
            for e in range(lo, hi):
                if int(tree.edge_action[e]) == 1:
                    chal_num += r * float(sigma[tree.edge_isaction[e]])
                    break
            chal_den += r

    def safe(a, b):
        return float(a / b) if b > 0 else 0.0

    lam0 = safe(seat_num[0], seat_den[0])
    lam1 = safe(seat_num[1], seat_den[1])
    pooled = safe(all_num, all_den)
    return {
        "lambda_abs_seat0": lam0,
        "lambda_abs_seat1": lam1,
        "lambda_abs_pooled": pooled,
        "lambda_realised_abs": safe(realised_num, realised_den),
        "tau_abs": safe(chal_num, chal_den),
        "forced_bluff_rate": safe(forced_num, forced_den),
        "play_reach": realised_den,
        "respond_reach": chal_den,
    }


def projection_tuple(game, sigma: np.ndarray) -> tuple[float, float, float, float, float]:
    p = project_profile(game, sigma)
    return (
        p["lambda_abs_seat0"],
        p["lambda_abs_seat1"],
        p["lambda_abs_pooled"],
        p["lambda_realised_abs"],
        p["tau_abs"],
    )
