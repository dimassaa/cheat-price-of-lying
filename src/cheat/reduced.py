"""Exact rank-count DAG of the frozen 9-card Cheat abstraction.

The enumeration follows SPEC 3.2/3.3: 3 ranks x 3 suits, seat 0 receives four
cards, k in {1,2,3}, a 16-play cap, the R7 penalty card, and a final play that
remains challengeable.  Nodes are PLAY/RESP decision states; win-terminal
leaves are not nodes, cap-terminal PLAY nodes are.  The information-set key is
``(kind, player, Hp, Cp, s, r, |H0|, |H1|, n)`` and deliberately omits the
public-reveal ledger (the acknowledged coarsening of section 3.3).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import comb
from typing import Iterator

import numpy as np

from .rules import PLAY, RESP, DeckSpec, _actions, _highest_rank

BASE = 5


def enc(v: tuple[int, ...]) -> int:
    x = 0
    for d in reversed(v):
        x = x * BASE + d
    return x


def dec(x: int, ranks: int) -> tuple[int, ...]:
    v = []
    for _ in range(ranks):
        v.append(x % BASE)
        x //= BASE
    return tuple(reversed(v))


def add(a, b):
    return tuple(p + q for p, q in zip(a, b))


def sub(a, b):
    return tuple(p - q for p, q in zip(a, b))


def pay_penalty(hand):
    for r in range(len(hand) - 1, -1, -1):
        if hand[r] > 0:
            h = list(hand)
            h[r] -= 1
            return tuple(h), r
    raise AssertionError("penalty from an empty hand")


def unit(rank: int, ranks: int) -> tuple[int, ...]:
    v = [0] * ranks
    v[rank] = 1
    return tuple(v)


def hand_vectors(ranks: int, suits: int, k: int) -> list[tuple[int, ...]]:
    out: list[tuple[int, ...]] = []
    cur = [0] * ranks

    def rec(i: int, left: int) -> None:
        if i == ranks - 1:
            if 0 <= left <= suits:
                cur[i] = left
                out.append(tuple(cur))
            return
        for c in range(min(suits, left) + 1):
            cur[i] = c
            rec(i + 1, left - c)

    rec(0, k)
    return out


@dataclass
class GameTree:
    """Array form of a two-player zero-sum extensive-form game."""

    n_nodes: int
    node_player: np.ndarray
    node_infoset: np.ndarray
    node_action_count: np.ndarray
    node_is_offset: np.ndarray
    node_terminal_u0: np.ndarray
    edge_ptr: np.ndarray
    edge_child: np.ndarray
    edge_action: np.ndarray
    edge_isaction: np.ndarray
    edge_terminal_u0: np.ndarray
    root_nodes: np.ndarray
    root_weights: np.ndarray
    infoset_count: int
    is_action_count: np.ndarray
    is_offset: np.ndarray
    total_is_actions: int
    infoset_n: np.ndarray
    infoset_kind: np.ndarray
    # Lazily built solver indices; not part of the persisted game.
    edge_node: np.ndarray | None = None
    node_height: np.ndarray | None = None
    height_levels: list[int] | None = None
    edges_by_height: list[np.ndarray] | None = None
    nodes_by_height: list[np.ndarray] | None = None
    infoset_members: list[np.ndarray] | None = None
    infoset_order: np.ndarray | None = None
    forward_parts: list[tuple[np.ndarray, ...]] | None = None

    @property
    def n_edges(self) -> int:
        return int(self.edge_child.size)


class ReducedGame:
    """The frozen 177,060-information-set abstraction."""

    def __init__(self, spec: DeckSpec | None = None, *, verbose: bool = False):
        self.spec = spec or DeckSpec(ranks=3, suits=3, seat0_cards=4, max_k=3, max_plays=16)
        self.ranks = self.spec.ranks
        self._build(verbose=verbose)

    # -- public interface -------------------------------------------------
    def infoset_key(self, node) -> tuple:
        if isinstance(node, (int, np.integer)):
            i = int(node)
            kind = self._kind[i]
            p = self._player[i]
            Hp = self._H0[i] if p == 0 else self._H1[i]
            Cp = self._C0[i] if p == 0 else self._C1[i]
            return (
                kind,
                p,
                dec(Hp, self.ranks),
                dec(Cp, self.ranks),
                self._s[i],
                self._r[i],
                self._sz0[i],
                self._sz1[i],
                self._n[i],
            )
        return node

    def iter_nodes(self) -> Iterator[int]:
        return iter(range(self.nodes))

    # -- construction -----------------------------------------------------
    def _build(self, *, verbose: bool = False) -> None:
        spec = self.spec
        R = self.ranks
        max_plays = spec.max_plays
        seen: dict[tuple, int] = {}
        q: deque[int] = deque()

        kind: list[int] = []
        H0: list[int] = []
        H1: list[int] = []
        C0: list[int] = []
        C1: list[int] = []
        rr: list[int] = []
        nn: list[int] = []
        ss: list[tuple[int, ...]] = []
        ex: list[tuple | None] = []
        player: list[int] = []
        sz0: list[int] = []
        sz1: list[int] = []
        edges: list[list[tuple[int, int, float]]] = []
        cap_terms = 0
        empty_wins = 0
        win_terms = 0

        def push(k: int, h0: int, h1: int, c0: int, c1: int, r: int, n: int,
                 s: tuple[int, ...], extra: tuple | None) -> int:
            key = (k, h0, h1, c0, c1, r, n, s, extra)
            idx = seen.get(key)
            if idx is not None:
                return idx
            idx = len(kind)
            seen[key] = idx
            kind.append(k)
            H0.append(h0)
            H1.append(h1)
            C0.append(c0)
            C1.append(c1)
            rr.append(r)
            nn.append(n)
            ss.append(s)
            ex.append(extra)
            hh0 = dec(h0, R)
            hh1 = dec(h1, R)
            sz0.append(sum(hh0))
            sz1.append(sum(hh1))
            if k == PLAY:
                t = n % 2
                player.append(t)
            else:
                player.append(1 - extra[2])
            edges.append([])
            q.append(idx)
            return idx

        roots: list[int] = []
        deals: list[tuple[tuple[int, ...], float]] = []
        total = comb(spec.ranks * spec.suits, spec.seat0_cards)
        for h0 in hand_vectors(R, spec.suits, spec.seat0_cards):
            h1 = tuple(spec.suits - c for c in h0)
            w = 1.0
            for c in h0:
                w *= comb(spec.suits, c)
            w /= total
            deals.append((h0, w))
            roots.append(
                push(PLAY, enc(h0), enc(h1), 0, 0, 0, 0, (), None)
            )

        zero_tuple = (0,) * R
        while q:
            idx = q.popleft()
            k = kind[idx]
            hh = (dec(H0[idx], R), dec(H1[idx], R))
            cc = (dec(C0[idx], R), dec(C1[idx], R))
            r = rr[idx]
            n = nn[idx]
            s = ss[idx]
            extra = ex[idx]
            if k == PLAY:
                t = n % 2
                if n >= max_plays:
                    cap_terms += 1
                    continue
                if sum(hh[t]) == 0:
                    # R9a; the frozen tree is asserted not to reach this.
                    empty_wins += 1
                    continue
                acts = _actions(hh[t], spec.max_k)
                for ai, c in enumerate(acts):
                    kk = sum(c)
                    h2 = list(hh)
                    h2[t] = sub(hh[t], c)
                    c2 = list(cc)
                    c2[t] = add(cc[t], c)
                    child = push(
                        RESP, enc(h2[0]), enc(h2[1]), enc(c2[0]), enc(c2[1]),
                        r, n + 1, s + (kk,), (enc(c), kk, t),
                    )
                    edges[idx].append((ai, child, 0.0))
            else:
                actor = extra[2]
                challenger = 1 - actor
                kk = extra[1]
                played = dec(extra[0], R)
                pile = add(cc[0], cc[1])
                actor_empty = sum(hh[actor]) == 0
                truth = played[r] == kk

                # action 0: accept / challenge window closes
                if actor_empty:
                    win_terms += 1
                    edges[idx].append((0, -1, 1.0 if actor == 0 else -1.0))
                else:
                    child = push(
                        PLAY, H0[idx], H1[idx], C0[idx], C1[idx],
                        (r + 1) % R, n, s, None,
                    )
                    edges[idx].append((0, child, 0.0))

                # action 1: challenge
                if truth:
                    h2 = list(hh)
                    h2[challenger] = add(hh[challenger], pile)
                    if actor_empty:
                        win_terms += 1
                        edges[idx].append((1, -1, 1.0 if actor == 0 else -1.0))
                    else:
                        child = push(
                            PLAY, enc(h2[0]), enc(h2[1]), 0, 0,
                            (r + 1) % R, n, (), None,
                        )
                        edges[idx].append((1, child, 0.0))
                else:
                    h2 = list(hh)
                    taken, given = pay_penalty(add(hh[actor], pile))
                    h2[actor] = taken
                    h2[challenger] = add(h2[challenger], unit(given, R))
                    child = push(
                        PLAY, enc(h2[0]), enc(h2[1]), 0, 0,
                        (r + 1) % R, n, (), None,
                    )
                    edges[idx].append((1, child, 0.0))

        self._kind = kind
        self._H0, self._H1 = H0, H1
        self._C0, self._C1 = C0, C1
        self._r = rr
        self._n = nn
        self._s = ss
        self._extra = ex
        self._player = player
        self._sz0, self._sz1 = sz0, sz1
        self._edges = edges
        self.nodes = len(kind)
        self.cap_terms = cap_terms
        self.empty_wins = empty_wins
        self.win_terms = win_terms
        self.deals = deals
        self.root_nodes = np.asarray(roots, dtype=np.int32)
        self.root_weights = np.asarray([w for _, w in deals], dtype=np.float64)
        self.ledger_coarsening = (
            "This 177,060-information-set key is an acknowledged abstraction: it "
            "does not condition on the public-reveal ledger L. The ruled game "
            "reveals challenged cards and the penalty card, so the abstraction "
            "deliberately forgets public reveals; its value and lie rate are not "
            "the ruled 52-card game's. The full-game policies keep L because they "
            "are simulated, not solved."
        )
        self._build_tree()

    def _build_tree(self) -> None:
        R = self.ranks
        n = self.nodes
        # Infoset keys, in first-seen order.
        iset_id: dict[tuple, int] = {}
        iset_of_node = np.full(n, -1, dtype=np.int32)
        iset_kind: list[int] = []
        iset_n: list[int] = []
        iset_ac: list[int] = []
        action_counts = np.zeros(n, dtype=np.int32)
        node_is_offset = np.full(n, -1, dtype=np.int32)

        for i in range(n):
            k = self._kind[i]
            if k == PLAY and self._n[i] >= self.spec.max_plays:
                action_counts[i] = 0
                continue
            if k == PLAY and sum(dec(self._H0[i] if self._player[i] == 0 else self._H1[i], R)) == 0:
                action_counts[i] = 0
                continue
            p = self._player[i]
            Hp = self._H0[i] if p == 0 else self._H1[i]
            Cp = self._C0[i] if p == 0 else self._C1[i]
            key = (
                k, p, Hp, Cp, self._s[i], self._r[i],
                self._sz0[i], self._sz1[i], self._n[i],
            )
            iid = iset_id.get(key)
            if iid is None:
                iid = len(iset_kind)
                iset_id[key] = iid
                iset_kind.append(k)
                iset_n.append(self._n[i])
                iset_ac.append(
                    len(_actions(dec(Hp, R), self.spec.max_k)) if k == PLAY else 2
                )
            iset_of_node[i] = iid
            action_counts[i] = iset_ac[iid]

        # Contiguous infoset-action blocks.
        is_offset = np.zeros(len(iset_kind) + 1, dtype=np.int32)
        for i, ac in enumerate(iset_ac):
            is_offset[i + 1] = is_offset[i] + ac
        total_is_actions = int(is_offset[-1])
        for i in range(n):
            iid = int(iset_of_node[i])
            if iid >= 0:
                node_is_offset[i] = is_offset[iid]

        # Edges.
        edge_ptr = np.zeros(n + 1, dtype=np.int32)
        for i in range(n):
            edge_ptr[i + 1] = edge_ptr[i] + len(self._edges[i])
        m = int(edge_ptr[-1])
        edge_child = np.full(m, -1, dtype=np.int32)
        edge_action = np.zeros(m, dtype=np.int32)
        edge_isaction = np.zeros(m, dtype=np.int32)
        edge_term = np.zeros(m, dtype=np.float64)
        cursor = 0
        for i in range(n):
            iid = int(iset_of_node[i])
            base = int(node_is_offset[i]) if iid >= 0 else 0
            for ai, child, term in self._edges[i]:
                edge_action[cursor] = ai
                edge_child[cursor] = child
                edge_term[cursor] = term
                if iid >= 0:
                    edge_isaction[cursor] = base + ai
                else:
                    edge_isaction[cursor] = 0
                cursor += 1

        node_terminal = np.zeros(n, dtype=np.float64)
        for i in range(n):
            if edge_ptr[i] == edge_ptr[i + 1]:
                if self._kind[i] == PLAY and self._n[i] >= self.spec.max_plays:
                    node_terminal[i] = 0.0
                elif self._kind[i] == PLAY:
                    t = self._player[i]
                    node_terminal[i] = 1.0 if t == 0 else -1.0

        self.infoset_count = len(iset_kind)
        self.information_sets = len(iset_kind)
        self._iset_of_node = iset_of_node
        self._iset_kind = np.asarray(iset_kind, dtype=np.int8)
        self._iset_n = np.asarray(iset_n, dtype=np.int32)
        self._iset_ac = np.asarray(iset_ac, dtype=np.int32)
        self._is_offset = is_offset
        self.tree = GameTree(
            n_nodes=n,
            node_player=np.asarray(self._player, dtype=np.int8),
            node_infoset=iset_of_node,
            node_action_count=action_counts,
            node_is_offset=node_is_offset,
            node_terminal_u0=node_terminal,
            edge_ptr=edge_ptr,
            edge_child=edge_child,
            edge_action=edge_action,
            edge_isaction=edge_isaction,
            edge_terminal_u0=edge_term,
            root_nodes=self.root_nodes,
            root_weights=self.root_weights,
            infoset_count=len(iset_kind),
            is_action_count=self._iset_ac,
            is_offset=is_offset,
            total_is_actions=total_is_actions,
            infoset_n=self._iset_n,
            infoset_kind=self._iset_kind,
        )

    # -- analysis helpers -------------------------------------------------
    def infoset_classes(self) -> list[dict]:
        """Information-set metadata used by ``reduced_strategy.csv``."""
        R = self.ranks
        out = []
        for iid in range(self.infoset_count):
            out.append(
                {
                    "infoset": iid,
                    "kind": int(self._iset_kind[iid]),
                    "n": int(self._iset_n[iid]),
                    "actions": int(self._iset_ac[iid]),
                }
            )
        return out


def build_reduced(ranks: int = 3, suits: int = 3, seat0_cards: int = 4,
                  max_k: int = 3, max_plays: int = 16,
                  penalty: bool = True) -> ReducedGame:
    """Build the reduced game; the frozen configuration is the default."""
    spec = DeckSpec(ranks, suits, seat0_cards, max_k, max_plays, penalty)
    return ReducedGame(spec)
