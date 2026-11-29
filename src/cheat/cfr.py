"""CFR+ on a node/edge extensive-form game.

The solver is deliberately a plain simultaneous-update CFR+ pass over the
public node DAG: regrets and average strategies live on information sets and
are aggregated over every node in the set.  Chance is a set of weighted roots,
so no sampling variance enters the solver.

No convergence guarantee is claimed.  The computed best-response number in
:mod:`cheat.br` is the replayed gain of one feasible behavioural deviation and
is reported only as a lower bound on exploitability.
"""
from __future__ import annotations

import time
from typing import Sequence

import numpy as np

from .reduced import GameTree


def prepare_tree(tree: GameTree) -> GameTree:
    """Build the level/edge indices the vectorised passes need."""
    if tree.edge_node is not None:
        return tree
    n = tree.n_nodes
    counts = np.diff(tree.edge_ptr).astype(np.int64)
    edge_node = np.repeat(np.arange(n, dtype=np.int32), counts)
    tree.edge_node = edge_node

    # Height above the deepest terminal.  Children have strictly smaller
    # height, so a pass over heights computes every value exactly once.
    height = np.zeros(n, dtype=np.int32)
    child = tree.edge_child
    for i in range(n - 1, -1, -1):
        lo, hi = int(tree.edge_ptr[i]), int(tree.edge_ptr[i + 1])
        if lo == hi:
            height[i] = 0
        else:
            h = 0
            for e in range(lo, hi):
                c = int(child[e])
                if c >= 0 and height[c] + 1 > h:
                    h = height[c] + 1
                elif c < 0 and 1 > h:
                    h = 1
            height[i] = h
    tree.node_height = height
    levels = sorted(set(int(h) for h in height), reverse=True)
    tree.height_levels = levels
    edges_by_height = []
    nodes_by_height = []
    edge_h = height[edge_node]
    for h in levels:
        edges_by_height.append(np.nonzero(edge_h == h)[0].astype(np.int32))
        nodes_by_height.append(np.nonzero(height == h)[0].astype(np.int32))
    tree.edges_by_height = edges_by_height
    tree.nodes_by_height = nodes_by_height

    # Forward-reach parts: both players in one bincount over a 2n reach vector.
    forward_parts = []
    for eidx in edges_by_height:
        src = edge_node[eidx]
        dst = tree.edge_child[eidx]
        act = tree.edge_isaction[eidx]
        keep = dst >= 0
        if not keep.all():
            src = src[keep]
            dst = dst[keep]
            act = act[keep]
        src2 = np.concatenate([src, src + n])
        dst2 = np.concatenate([dst, dst + n])
        act2 = np.concatenate([act, act])
        is_p0 = tree.node_player[src] == 0
        forward_parts.append((src2, dst2, act2, np.concatenate([is_p0, ~is_p0])))
    tree.forward_parts = forward_parts
    return tree


def uniform_strategy(tree: GameTree) -> np.ndarray:
    counts = tree.is_action_count.astype(np.float64)
    return np.repeat(1.0 / counts, counts.astype(np.int64))


def regret_matching(tree: GameTree, regrets: np.ndarray) -> np.ndarray:
    counts = tree.is_action_count
    pos = np.maximum(regrets, 0.0)
    sums = np.add.reduceat(pos, tree.is_offset[:-1])
    per_action_sum = np.repeat(sums, counts)
    uniform = np.repeat(1.0 / counts, counts.astype(np.int64))
    return np.where(per_action_sum > 0.0, pos / np.where(per_action_sum > 0.0, per_action_sum, 1.0), uniform)


def _forward_reach(tree: GameTree, sigma: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = tree.n_nodes
    reach = np.zeros(2 * n, dtype=np.float64)
    roots = tree.root_nodes
    reach[roots] += tree.root_weights
    reach[n + roots] += tree.root_weights
    for src2, dst2, act2, is_p in tree.forward_parts:
        coef = np.where(is_p, sigma[act2], 1.0)
        contrib = reach[src2] * coef
        reach += np.bincount(dst2, weights=contrib, minlength=2 * n)
    return reach[:n], reach[n:]


def _backward_values(tree: GameTree, sigma: np.ndarray) -> np.ndarray:
    n = tree.n_nodes
    v = np.zeros(n, dtype=np.float64)
    for level_idx in range(len(tree.height_levels) - 1, -1, -1):
        h = tree.height_levels[level_idx]
        nodes = tree.nodes_by_height[level_idx]
        if h == 0:
            v[nodes] = tree.node_terminal_u0[nodes]
            continue
        eidx = tree.edges_by_height[level_idx]
        src = tree.edge_node[eidx]
        child = tree.edge_child[eidx]
        cv = np.where(child >= 0, v[np.where(child >= 0, child, 0)], tree.edge_terminal_u0[eidx])
        q = sigma[tree.edge_isaction[eidx]] * cv
        sums = np.bincount(src, weights=q, minlength=n)
        v[nodes] = sums[nodes]
    return v


def _incoming_value(tree: GameTree, v: np.ndarray) -> np.ndarray:
    child = tree.edge_child
    idx = np.where(child >= 0, child, 0)
    return np.where(child >= 0, v[idx], tree.edge_terminal_u0)


def profile_value(tree: GameTree, sigma: np.ndarray, player: int = 0) -> float:
    """Expected payoff to ``player`` under a behavioural profile."""
    prepare_tree(tree)
    v = _backward_values(tree, sigma)
    u0 = float(np.dot(tree.root_weights, v[tree.root_nodes]))
    return u0 if player == 0 else -u0


def cfr_plus(
    tree: GameTree,
    iterations: int,
    avg_start: int = 100,
    timeout_s: float | None = None,
    checkpoints: Sequence[int] = (),
    *,
    log: list[dict] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Run CFR+ and return ``(average, current, history)``.

    ``history`` has one entry per requested checkpoint that was reached, with
    the iteration count, wall time and the average/current strategies.  If the
    timeout fires, the achieved iteration is smaller than requested.
    """
    prepare_tree(tree)
    R = np.zeros(tree.total_is_actions, dtype=np.float64)
    S = np.zeros(tree.total_is_actions, dtype=np.float64)
    checkpoint_set = set(int(c) for c in checkpoints)
    history: list[dict] = []
    started = time.monotonic()
    achieved = 0
    sigma = uniform_strategy(tree)
    for t in range(1, iterations + 1):
        if timeout_s is not None and time.monotonic() - started > timeout_s:
            break
        sigma = regret_matching(tree, R)
        reach0, reach1 = _forward_reach(tree, sigma)
        v = _backward_values(tree, sigma)

        edge_node = tree.edge_node
        child = tree.edge_child
        child_v = _incoming_value(tree, v)
        act = tree.edge_isaction
        player = tree.node_player[edge_node]
        node_v = v[edge_node]

        # Regret updates, both players from the same profile.
        for p in (0, 1):
            mask = player == p
            eidx = np.nonzero(mask)[0]
            if eidx.size == 0:
                continue
            cf = (reach1 if p == 0 else reach0)[edge_node[eidx]]
            cv = child_v[eidx]
            nv = node_v[eidx]
            delta = cv - nv if p == 0 else nv - cv
            contrib = np.bincount(
                act[eidx], weights=cf * delta, minlength=tree.total_is_actions
            )
            R += contrib
        np.maximum(R, 0.0, out=R)

        # Linearly weighted average strategy on the player's own reach.
        w = max(0, t - avg_start + 1)
        if w > 0:
            for p in (0, 1):
                mask = player == p
                eidx = np.nonzero(mask)[0]
                if eidx.size == 0:
                    continue
                own = (reach0 if p == 0 else reach1)[edge_node[eidx]]
                contrib = np.bincount(
                    act[eidx],
                    weights=w * own * sigma[act[eidx]],
                    minlength=tree.total_is_actions,
                )
                S += contrib
        achieved = t
        if t in checkpoint_set:
            avg = _normalise(tree, S)
            history.append(
                {
                    "iteration": t,
                    "seconds": time.monotonic() - started,
                    "avg": avg,
                    "current": sigma,
                }
            )

    if not history or history[-1]["iteration"] != achieved:
        # Always expose the achieved strategies, even when the requested
        # checkpoint was missed.
        history.append(
            {
                "iteration": achieved,
                "seconds": time.monotonic() - started,
                "avg": _normalise(tree, S),
                "current": sigma,
            }
        )
    avg = _normalise(tree, S)
    return avg, sigma, history


def _normalise(tree: GameTree, S: np.ndarray) -> np.ndarray:
    counts = tree.is_action_count
    sums = np.add.reduceat(S, tree.is_offset[:-1])
    per_action_sum = np.repeat(sums, counts)
    uniform = np.repeat(1.0 / counts, counts.astype(np.int64))
    return np.where(per_action_sum > 0.0, S / np.where(per_action_sum > 0.0, per_action_sum, 1.0), uniform)
