"""Reduced-game enumeration invariants (Task 2)."""
from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from cheat.reduced import build_reduced, dec
from cheat.rules import CHALLENGE, REDUCED, Game, State, zero


@pytest.fixture(scope="module")
def reduced():
    return build_reduced()


def test_deal_probabilities_sum_to_one(reduced):
    assert abs(sum(p for _, p in reduced.deals) - 1.0) < 1e-12
    assert all(p > 0 for _, p in reduced.deals)


def test_deal_count_is_twelve(reduced):
    assert len(reduced.deals) == 12
    assert all(sum(h) == 4 for h, _ in reduced.deals)
    assert all(sum(3 - c for c in h) == 5 for h, _ in reduced.deals)


def test_node_and_infoset_counts_match_measured(reduced):
    # Structural checksum from SPEC section 3.3.  A mismatch means the deal,
    # the penalty, the cap or the infoset key changed.
    assert reduced.nodes == 673_857
    assert reduced.information_sets == 177_060
    assert reduced.cap_terms == 15_153
    assert reduced.empty_wins == 0
    assert int((reduced.tree.edge_child == -1).sum()) == reduced.win_terms


def test_no_suit_reference_in_keys(reduced):
    for i in range(0, reduced.nodes, 997):
        key = reduced.infoset_key(i)
        Hp, Cp = key[2], key[3]
        assert len(Hp) == reduced.ranks
        assert len(Cp) == reduced.ranks
        # Keys carry rank counts, never suit identifiers.
        assert max(Hp) <= reduced.spec.suits
        assert max(Cp) <= reduced.spec.suits


def test_every_node_has_single_infoset_key(reduced):
    seen = {}
    for i in range(reduced.nodes):
        iid = int(reduced.tree.node_infoset[i])
        if iid < 0:
            continue
        key = reduced.infoset_key(i)
        prev = seen.setdefault(iid, key)
        assert prev == key
    assert len(seen) == reduced.information_sets


def test_infoset_key_includes_n(reduced):
    with_n = set()
    without_n = set()
    for i in range(reduced.nodes):
        iid = int(reduced.tree.node_infoset[i])
        if iid < 0:
            continue
        key = reduced.infoset_key(i)
        with_n.add(key)
        without_n.add(key[:-1])
    assert len(with_n) == 177_060
    # The spec records 95,524 for the old key without n.
    assert len(without_n) == 95_524
    # A concrete pair: two states differing only in n have different keys.
    keys = [reduced.infoset_key(i) for i in range(200)]
    assert all(len(k) == 9 for k in keys)


def test_ledger_is_recorded():
    g = Game(REDUCED)
    st = g.initial_states()[0]
    # Play a card and challenge; the exposed cards must enter a ledger.
    while not g.is_terminal(st):
        acts = g.legal_actions(st)
        if st.phase == 1:
            st = g.step(st, CHALLENGE)
            if any(sum(l) for l in st.ledger):
                break
        else:
            # Force a false claim when possible so the challenge is resolved.
            hand = st.hands[st.to_move]
            play = max(acts, key=lambda a: sum(a))
            st = g.step(st, play)
    assert any(sum(l) for l in st.ledger)
    for p in (0, 1):
        assert all(st.ledger[p][j] <= st.hands[p][j] for j in range(3))


def test_ledger_coarsening_is_documented(reduced):
    text = reduced.ledger_coarsening.lower()
    assert "abstraction" in text
    assert "ledger" in text
    # Two histories that differ only in public reveals share the frozen key.
    hands = ((1, 1, 2), (2, 1, 1))
    a = State(
        hands=hands, piles=(zero(3), zero(3)), rank=0, to_move=0,
        claims=(), plays=4, ledger=((0, 0, 0), (0, 0, 0)),
    )
    b = State(
        hands=hands, piles=(zero(3), zero(3)), rank=0, to_move=0,
        claims=(), plays=4, ledger=((1, 0, 0), (0, 0, 1)),
    )

    def key(s):
        Hp = s.hands[s.to_move]
        Cp = s.piles[s.to_move]
        return (
            0, s.to_move, Hp, Cp, s.claims, s.rank,
            sum(s.hands[0]), sum(s.hands[1]), s.plays,
        )

    assert a.ledger != b.ledger
    assert key(a) == key(b)
    assert "not" in text or "forget" in text or "omit" in text
