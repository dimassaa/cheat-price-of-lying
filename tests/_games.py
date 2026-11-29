"""Small extensive-form fixtures built in the same node format as the solver."""
from __future__ import annotations

from math import comb

import numpy as np

from cheat.reduced import GameTree


class Builder:
    def __init__(self):
        self.player: list[int] = []
        self.terminal: list[float] = []
        self.edges: list[list[tuple[int, int, float]]] = []
        self.iset_key: dict[tuple, int] = {}
        self.iset_kind: list[int] = []
        self.iset_n: list[int] = []
        self.iset_ac: list[int] = []

    def node(self, player: int) -> int:
        i = len(self.player)
        self.player.append(player)
        self.terminal.append(0.0)
        self.edges.append([])
        return i

    def terminal_node(self, u0: float) -> int:
        i = len(self.player)
        self.player.append(-1)
        self.terminal.append(float(u0))
        self.edges.append([])
        return i

    def infoset(self, key: tuple, kind: int, n: int, actions: int) -> int:
        if key not in self.iset_key:
            self.iset_key[key] = len(self.iset_kind)
            self.iset_kind.append(kind)
            self.iset_n.append(n)
            self.iset_ac.append(actions)
        return self.iset_key[key]

    def build(self, roots: list[int], weights: list[float], iset_of_node: dict[int, tuple]) -> GameTree:
        n = len(self.player)
        node_infoset = np.full(n, -1, dtype=np.int32)
        # Assign infoset ids by the keys recorded on nodes.
        for node, key in iset_of_node.items():
            node_infoset[node] = self.iset_key[key]
        edge_ptr = np.zeros(n + 1, dtype=np.int32)
        for i in range(n):
            edge_ptr[i + 1] = edge_ptr[i] + len(self.edges[i])
        m = int(edge_ptr[-1])
        edge_child = np.full(m, -1, dtype=np.int32)
        edge_action = np.zeros(m, dtype=np.int32)
        edge_isaction = np.zeros(m, dtype=np.int32)
        edge_term = np.zeros(m, dtype=np.float64)
        is_offset = np.zeros(len(self.iset_kind) + 1, dtype=np.int32)
        for i, ac in enumerate(self.iset_ac):
            is_offset[i + 1] = is_offset[i] + ac
        cursor = 0
        for i in range(n):
            iid = int(node_infoset[i])
            base = int(is_offset[iid]) if iid >= 0 else 0
            for ai, child, term in self.edges[i]:
                edge_action[cursor] = ai
                edge_child[cursor] = child
                edge_isaction[cursor] = base + ai
                edge_term[cursor] = term
                cursor += 1
        return GameTree(
            n_nodes=n,
            node_player=np.asarray(self.player, dtype=np.int8),
            node_infoset=node_infoset,
            node_action_count=np.asarray(
                [len(self.edges[i]) for i in range(n)], dtype=np.int32
            ),
            node_is_offset=np.zeros(n, dtype=np.int32),
            node_terminal_u0=np.asarray(self.terminal, dtype=np.float64),
            edge_ptr=edge_ptr,
            edge_child=edge_child,
            edge_action=edge_action,
            edge_isaction=edge_isaction,
            edge_terminal_u0=edge_term,
            root_nodes=np.asarray(roots, dtype=np.int32),
            root_weights=np.asarray(weights, dtype=np.float64),
            infoset_count=len(self.iset_kind),
            is_action_count=np.asarray(self.iset_ac, dtype=np.int32),
            is_offset=is_offset,
            total_is_actions=int(is_offset[-1]),
            infoset_n=np.asarray(self.iset_n, dtype=np.int32),
            infoset_kind=np.asarray(self.iset_kind, dtype=np.int8),
        )


def kuhn_tree() -> GameTree:
    b = Builder()
    iset_of_node: dict[int, tuple] = {}
    roots, weights = [], []

    def add_terminal(u0: float) -> int:
        return b.terminal_node(u0)

    def showdown(c0: int, c1: int, stake: float) -> float:
        return stake if c0 > c1 else -stake

    def subtree(c0: int, c1: int, history: str) -> int:
        player = 0 if history in ("", "cb") else 1
        node = b.node(player)
        if history == "":
            key = (0, c0, "")
            iid = b.infoset(key, 0, 0, 2)
            iset_of_node[node] = key
            check = subtree(c0, c1, "c")
            bet = subtree(c0, c1, "b")
            b.edges[node] = [(0, check, 0.0), (1, bet, 0.0)]
            return node
        if history == "c":
            key = (1, c1, "c")
            iid = b.infoset(key, 1, 1, 2)
            iset_of_node[node] = key
            showdown_node = add_terminal(showdown(c0, c1, 1.0))
            bet = subtree(c0, c1, "cb")
            b.edges[node] = [(0, showdown_node, 0.0), (1, bet, 0.0)]
            return node
        if history == "b":
            key = (1, c1, "b")
            iid = b.infoset(key, 1, 1, 2)
            iset_of_node[node] = key
            fold = add_terminal(1.0)  # player 0 bettor wins one unit
            call = add_terminal(showdown(c0, c1, 2.0))
            b.edges[node] = [(0, fold, 0.0), (1, call, 0.0)]
            return node
        if history == "cb":
            key = (0, c0, "cb")
            iid = b.infoset(key, 0, 2, 2)
            iset_of_node[node] = key
            fold = add_terminal(-1.0)  # player 1 bettor wins one unit
            call = add_terminal(showdown(c0, c1, 2.0))
            b.edges[node] = [(0, fold, 0.0), (1, call, 0.0)]
            return node
        raise AssertionError(history)

    for c0 in range(3):
        for c1 in range(3):
            if c0 == c1:
                continue
            roots.append(subtree(c0, c1, ""))
            weights.append(1.0 / 6.0)
    return b.build(roots, weights, iset_of_node)


def matching_pennies() -> GameTree:
    b = Builder()
    iset_of_node: dict[int, tuple] = {}
    root = b.node(0)
    b.infoset((0, "root"), 0, 0, 2)
    iset_of_node[root] = (0, "root")
    n1 = b.node(1)
    n2 = b.node(1)
    key = (1, "m")
    b.infoset(key, 1, 0, 2)
    iset_of_node[n1] = key
    iset_of_node[n2] = key
    # P0 payoff: (H,H)=1, (H,T)=-1, (T,H)=-1, (T,T)=1.
    t_hh = b.terminal_node(1.0)
    t_ht = b.terminal_node(-1.0)
    t_th = b.terminal_node(-1.0)
    t_tt = b.terminal_node(1.0)
    b.edges[root] = [(0, n1, 0.0), (1, n2, 0.0)]
    b.edges[n1] = [(0, t_hh, 0.0), (1, t_ht, 0.0)]
    b.edges[n2] = [(0, t_th, 0.0), (1, t_tt, 0.0)]
    return b.build([root], [1.0], iset_of_node)


def single_infoset_forgetful() -> GameTree:
    """P1 sees one infoset at two nodes; per-node play beats any behaviour.

    P0 mixes 50/50 over the two entries.  At entry A, X pays +0.25 and Y
    -0.25 to P1; at entry B the signs flip.  A consistent behavioural
    strategy gets 0; a history-dependent (clairvoyant) deviation gets 0.25.
    """
    b = Builder()
    iset_of_node: dict[int, tuple] = {}
    root = b.node(0)
    b.infoset((0, "root"), 0, 0, 2)
    iset_of_node[root] = (0, "root")
    a = b.node(1)
    c = b.node(1)
    key = (1, "same")
    b.infoset(key, 1, 0, 2)
    iset_of_node[a] = key
    iset_of_node[c] = key
    ax = b.terminal_node(0.25)
    ay = b.terminal_node(-0.25)
    bx = b.terminal_node(-0.25)
    by = b.terminal_node(0.25)
    b.edges[root] = [(0, a, 0.0), (1, c, 0.0)]
    b.edges[a] = [(0, ax, 0.0), (1, ay, 0.0)]
    b.edges[c] = [(0, bx, 0.0), (1, by, 0.0)]
    return b.build([root], [1.0], iset_of_node)


def clairvoyant_gain_forgetful(tree: GameTree, sigma: np.ndarray, player: int = 1) -> float:
    """Per-node argmax (infeasible in a behavioural strategy) for the test."""
    # Enumerate the root action and then the best action at each node.
    from cheat.cfr import profile_value

    base = profile_value(tree, sigma, player)
    total = 0.0
    # Two root branches; at each, the deviator picks the better terminal.
    for root_action in (0, 1):
        root = int(tree.root_nodes[0])
        e = int(tree.edge_ptr[root]) + root_action
        node = int(tree.edge_child[e])
        lo, hi = int(tree.edge_ptr[node]), int(tree.edge_ptr[node + 1])
        vals = []
        for ee in range(lo, hi):
            c = int(tree.edge_child[ee])
            u0 = tree.node_terminal_u0[c] if c >= 0 else tree.edge_terminal_u0[ee]
            vals.append(u0 if player == 0 else -u0)
        total += 0.5 * max(vals)
    return total - base
