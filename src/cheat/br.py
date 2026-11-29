"""Feasible-deviation gains and the reported lower bound.

``best_response_value`` constructs one behavioural deviation by an
information-set-consistent argmax recursion and **replays** it, so the number
is the payoff of a strategy that is actually feasible in the abstraction.  It
is therefore at most the true best-response gain: ``G`` is a lower bound on
true exploitability, never a certificate and never an upper bound.

The recursion is deliberately not a claim of perfect recall.  A
history-dependent deviation can do better in a forgetful game; the direction
test in ``tests/test_br.py`` builds exactly that fixture.
"""
from __future__ import annotations

import numpy as np

from .cfr import _incoming_value, prepare_tree
from .reduced import GameTree

BOUND_SCOPE = (
    "177060_infoset_abstraction; feasible-deviation gain; lower bound on true "
    "exploitability; not a certificate, not an equilibrium claim and not an "
    "upper bound on the ruled game's exploitability"
)


def _prepare_infosets(tree: GameTree) -> None:
    if tree.infoset_members is not None:
        return
    members: list[list[int]] = [[] for _ in range(tree.infoset_count)]
    for node in range(tree.n_nodes):
        iid = int(tree.node_infoset[node])
        if iid >= 0:
            members[iid].append(node)
    tree.infoset_members = [np.asarray(m, dtype=np.int32) for m in members]
    order = sorted(
        range(tree.infoset_count),
        key=lambda i: (-int(tree.infoset_n[i]), int(tree.infoset_kind[i])),
    )
    tree.infoset_order = np.asarray(order, dtype=np.int32)


def _opponent_reach(tree: GameTree, sigma: np.ndarray, player: int) -> np.ndarray:
    n = tree.n_nodes
    reach = np.zeros(n, dtype=np.float64)
    reach[tree.root_nodes] += tree.root_weights
    for level_idx in range(len(tree.height_levels)):
        eidx = tree.edges_by_height[level_idx]
        if eidx.size == 0:
            continue
        src = tree.edge_node[eidx]
        dst = tree.edge_child[eidx]
        keep = dst >= 0
        if not keep.all():
            eidx = eidx[keep]
            src = src[keep]
            dst = dst[keep]
        if eidx.size == 0:
            continue
        coef = np.where(
            tree.node_player[src] == player, 1.0, sigma[tree.edge_isaction[eidx]]
        )
        reach += np.bincount(dst, weights=reach[src] * coef, minlength=n)
    return reach


def _br_arrays(tree: GameTree, sigma: np.ndarray, player: int):
    """Return (v, chosen_action) after the infoset-consistent recursion."""
    prepare_tree(tree)
    _prepare_infosets(tree)
    n = tree.n_nodes
    v = np.zeros(n, dtype=np.float64)
    chosen = np.full(tree.infoset_count, -1, dtype=np.int32)
    opp_reach = _opponent_reach(tree, sigma, player)
    sign = 1.0 if player == 0 else -1.0
    ptr = tree.edge_ptr
    child = tree.edge_child
    isact = tree.edge_isaction
    action = tree.edge_action
    node_player = tree.node_player

    # Terminals.
    for node in range(n):
        if ptr[node] == ptr[node + 1]:
            v[node] = tree.node_terminal_u0[node]

    for iid in tree.infoset_order:
        iid = int(iid)
        members = tree.infoset_members[iid]
        if members.size == 0:
            continue
        p = int(node_player[members[0]])
        if p == player:
            ac = int(tree.is_action_count[iid])
            q = np.zeros(ac, dtype=np.float64)
            for node in members:
                node = int(node)
                lo, hi = int(ptr[node]), int(ptr[node + 1])
                w = opp_reach[node]
                for e in range(lo, hi):
                    c = int(child[e])
                    cv = v[c] if c >= 0 else float(tree.edge_terminal_u0[e])
                    q[int(action[e])] += w * sign * cv
            best = int(np.argmax(q)) if ac else 0
            chosen[iid] = best
            for node in members:
                node = int(node)
                lo, hi = int(ptr[node]), int(ptr[node + 1])
                for e in range(lo, hi):
                    if int(action[e]) == best:
                        c = int(child[e])
                        v[node] = v[c] if c >= 0 else float(tree.edge_terminal_u0[e])
                        break
        else:
            for node in members:
                node = int(node)
                lo, hi = int(ptr[node]), int(ptr[node + 1])
                total = 0.0
                for e in range(lo, hi):
                    c = int(child[e])
                    cv = v[c] if c >= 0 else float(tree.edge_terminal_u0[e])
                    total += sigma[isact[e]] * cv
                v[node] = total
    return v, chosen


def best_response_value(tree: GameTree, sigma: np.ndarray, player: int) -> float:
    """Replayed payoff of the constructed behavioural deviation for ``player``."""
    v, _ = _br_arrays(tree, sigma, player)
    u0 = float(np.dot(tree.root_weights, v[tree.root_nodes]))
    return u0 if player == 0 else -u0


def best_response_strategy(tree: GameTree, sigma: np.ndarray, player: int) -> np.ndarray:
    """Deterministic feasible deviation chosen by the recursion."""
    prepare_tree(tree)
    _prepare_infosets(tree)
    _, chosen = _br_arrays(tree, sigma, player)
    out = np.array(sigma, copy=True)
    for iid in range(tree.infoset_count):
        if int(tree.node_player[tree.infoset_members[iid][0]]) != player:
            continue
        base = int(tree.is_offset[iid])
        ac = int(tree.is_action_count[iid])
        out[base:base + ac] = 0.0
        a = int(chosen[iid])
        if a >= 0:
            out[base + a] = 1.0
    return out


def nashconv(tree: GameTree, sigma: np.ndarray) -> float:
    """Feasible-deviation gain G = g0 + g1, in payoff units."""
    prepare_tree(tree)
    u0 = float(
        np.dot(tree.root_weights, _profile_v(tree, sigma)[tree.root_nodes])
    )
    br0 = best_response_value(tree, sigma, 0)
    br1 = best_response_value(tree, sigma, 1)
    return (br0 - u0) + (br1 + u0)


def exploitability(tree: GameTree, sigma: np.ndarray) -> float:
    """The reported scalar G/2, a lower bound on true exploitability."""
    return nashconv(tree, sigma) / 2.0


def _profile_v(tree: GameTree, sigma: np.ndarray) -> np.ndarray:
    from .cfr import _backward_values

    return _backward_values(tree, sigma)
