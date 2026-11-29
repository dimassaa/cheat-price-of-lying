"""Exact-tree sampling of a reduced-game behavioural profile.

Used for the secondary arm's play-length and cap-mass diagnostics.  The walk
follows the average strategy at each information set; terminal payoffs and
play lengths come from the same DAG the solver used.
"""
from __future__ import annotations

import numpy as np

from .cfr import prepare_tree


def sample_profile(game, sigma: np.ndarray, n_games: int, seed: int = 0) -> dict:
    tree = game.tree
    prepare_tree(tree)
    rng = np.random.default_rng(seed)
    roots = tree.root_nodes
    weights = tree.root_weights
    cum = np.cumsum(weights)
    u0 = np.zeros(n_games, dtype=np.int8)
    lengths = np.zeros(n_games, dtype=np.int16)
    cap = np.zeros(n_games, dtype=bool)
    for g in range(n_games):
        x = rng.random()
        root = int(roots[min(np.searchsorted(cum, x, side="right"), len(roots) - 1)])
        node = root
        while True:
            n_at = int(game._n[node])
            lengths[g] = max(lengths[g], n_at)
            lo, hi = int(tree.edge_ptr[node]), int(tree.edge_ptr[node + 1])
            if lo == hi:
                if game._kind[node] == 0 and n_at >= game.spec.max_plays:
                    cap[g] = True
                else:
                    u0[g] = int(round(tree.node_terminal_u0[node]))
                break
            iid = int(tree.node_infoset[node])
            base = int(tree.is_offset[iid])
            ac = int(tree.is_action_count[iid])
            probs = np.maximum(sigma[base:base + ac], 0.0)
            s = probs.sum()
            probs = probs / s if s > 0 else np.full(ac, 1.0 / ac)
            a = int(rng.choice(ac, p=probs))
            child = -1
            for e in range(lo, hi):
                if int(tree.edge_action[e]) == a:
                    child = int(tree.edge_child[e])
                    if child < 0:
                        u0[g] = int(round(tree.edge_terminal_u0[e]))
                    break
            if child < 0:
                break
            node = child
    return {
        "u0": u0,
        "play_length": lengths,
        "cap_mass": float(cap.mean()),
        "cap_draws": int(cap.sum()),
        "n_games": n_games,
    }
