"""Rule-engine fixtures and invariants (Task 1)."""
from __future__ import annotations

import random

import pytest

from cheat.rules import (
    CHALLENGE,
    FULL,
    PASS,
    REDUCED,
    RESP,
    DeckSpec,
    Game,
    State,
    zero,
)

R = 13


def h(*counts: int) -> tuple[int, ...]:
    assert len(counts) <= R
    return tuple(counts) + (0,) * (R - len(counts))


def state(
    hands,
    *,
    piles=None,
    rank=0,
    to_move=0,
    claims=(),
    plays=0,
    phase=0,
    pending=None,
    ledger=None,
):
    if piles is None:
        piles = (zero(R), zero(R))
    if ledger is None:
        ledger = (zero(R), zero(R))
    return State(
        hands=hands,
        piles=piles,
        rank=rank,
        to_move=to_move,
        claims=claims,
        plays=plays,
        ledger=ledger,
        phase=phase,
        pending=pending,
    )


def respond(hands, cards, *, piles=None, rank=0, actor=0, plays=1, claims=(1,)):
    t = 1 - actor
    if piles is None:
        piles = (zero(R), zero(R))
    piles = list(piles)
    piles[actor] = tuple(p + c for p, c in zip(piles[actor], cards))
    return state(
        hands,
        piles=(piles[0], piles[1]),
        rank=rank,
        to_move=t,
        claims=claims,
        plays=plays,
        phase=RESP,
        pending=(actor, cards),
    )


def test_claim_cycle_wraps():
    g = Game(FULL)
    # A truthful final play at rank K (12) advances the required rank to A.
    st = state((h(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1), h(1)))
    st = g.step(st, h(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1))
    assert st.phase == RESP
    st = g.step(st, PASS)
    assert st.rank == 0
    assert st.winner == 0


def test_played_cards_need_not_match_claim():
    g = Game(FULL)
    st = state((h(1, 1), h(1)))
    legal = g.legal_actions(st)
    # rank 0 is claimed; a play containing a card of rank 1 is legal.
    assert any(a[1] > 0 for a in legal)
    nxt = g.step(st, h(0, 1))
    assert nxt.pending == (0, h(0, 1))


def test_truthful_claim_moves_pile_to_challenger():
    g = Game(FULL)
    hands = (h(0, 1, 1, 1), h(1, 1, 0, 0))
    st = respond(hands, h(2, 0, 0, 0), rank=0, actor=0)
    nxt = g.step(st, CHALLENGE)
    assert nxt.hands[1] == h(3, 1, 0, 0)
    assert nxt.hands[0] == h(0, 1, 1, 1)
    assert sum(nxt.piles[0]) + sum(nxt.piles[1]) == 0
    assert nxt.to_move == 1
    assert nxt.rank == 1


def test_false_claim_moves_pile_to_liar_plus_penalty():
    g = Game(FULL)
    # F1: seat 0 holds {A,A,2,3,4}, plays one A and one 3 claiming A.
    hands = (h(1, 1, 0, 1), h(0, 0, 1, 1))
    st = respond(hands, h(1, 0, 1, 0), rank=0, actor=0)
    nxt = g.step(st, CHALLENGE)
    # Liar takes the two cards back, then gives its highest card (a 4) away.
    assert nxt.hands[0] == h(2, 1, 1, 0)
    assert nxt.hands[1] == h(0, 0, 1, 2)
    assert nxt.rank == 1
    assert nxt.to_move == 1
    assert nxt.winner == -1


def test_penalty_card_is_highest_rank():
    g = Game(FULL)
    # Hand after taking the pile: K, Q, 2.  The penalty card must be K.
    hands = (h(0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1), h(1))
    st = respond(hands, h(0, 1), rank=0, actor=0)  # a 2 claimed as an A
    nxt = g.step(st, CHALLENGE)
    # K (index 12) is given away.  The player had no known K before the play.
    assert nxt.hands[0][12] == 0
    assert nxt.hands[1][12] == 1


def test_truthful_final_play_wins():
    g = Game(FULL)
    st = state((h(1), h(1)))
    st = g.step(st, h(1))
    assert st.phase == RESP
    assert g.step(st, PASS).winner == 0


def test_false_final_play_does_not_win():
    g = Game(FULL)
    # F4: one card, claimed as rank A, but it is a 2.
    st = state((h(0, 1), h(1)))
    st = g.step(st, h(0, 1))
    st = g.step(st, CHALLENGE)
    assert st.winner == -1
    assert sum(st.hands[0]) == 0
    assert st.to_move == 1
    assert st.rank == 1


def test_final_play_is_challengeable():
    g = Game(FULL)
    st = state((h(1), h(1)))
    st = g.step(st, h(1))
    assert st.phase == RESP
    assert CHALLENGE in g.legal_actions(st)
    # A truthful final play challenged is still a win for the player who
    # went out: the challenger takes the pile but cannot prevent the win.
    assert g.step(st, CHALLENGE).winner == 0


def test_cap_is_draw():
    g = Game(DeckSpec(ranks=3, suits=3, seat0_cards=4, max_k=3, max_plays=16))
    st = state((h(1), h(1)), plays=16)
    assert g.is_terminal(st)
    assert g.payoff(st) == 0
    assert g.legal_actions(st) == []


def test_no_pass_action_exists():
    g = Game(FULL)
    st = state((h(1, 1), h(1, 1)))
    for a in g.legal_actions(st):
        assert isinstance(a, tuple)
        assert 1 <= sum(a) <= FULL.max_k
    assert () not in g.legal_actions(st)


def _loop_states(penalty: bool, plays: int = 12):
    spec = DeckSpec(ranks=3, suits=3, seat0_cards=4, max_k=3, max_plays=16, penalty=penalty)
    g = Game(spec)
    # Both players hold one card of every rank, so a false one-card claim is
    # always possible; the holder of the lowest non-claimed rank plays it.
    st = State(
        hands=(h(1, 1, 1), h(1, 1, 1)),
        piles=(zero(3), zero(3)),
        rank=0,
        to_move=0,
        claims=(),
        plays=0,
        ledger=(zero(3), zero(3)),
    )
    seen = []
    for _ in range(plays):
        assert st.phase == 0, st
        hand = list(st.hands[st.to_move])
        rank = st.rank
        choices = [j for j in range(3) if j != rank and hand[j] > 0]
        assert choices, (st, rank)
        j = min(choices)
        play = tuple(1 if i == j else 0 for i in range(3))
        st = g.step(st, play)
        assert st.phase == RESP
        st = g.step(st, CHALLENGE)
        seen.append(st)
        if st.winner >= 0:
            break
    return g, seen


def test_no_penalty_loop():
    # Without the penalty, the one-card false-claim cycle repeats after
    # lcm(ranks, 2) = 6 plays.  With the penalty, the liar loses a card per
    # cycle, so the board cannot repeat.
    g, no_pen = _loop_states(penalty=False)
    assert len(no_pen) >= 6
    start = state((h(1, 1, 1), h(1, 1, 1)))
    b = no_pen[5]
    assert (start.hands[0][:3], start.hands[1][:3], start.rank, start.to_move) == (
        b.hands[0],
        b.hands[1],
        b.rank,
        b.to_move,
    )

    _, pen = _loop_states(penalty=True)
    assert len(pen) >= 6
    # Card counts change: the liar pays one card per cycle.
    assert sum(pen[0].hands[0]) + sum(pen[0].hands[1]) != 6 or (
        sum(pen[0].hands[0]) != sum(pen[5].hands[0])
    )


def test_cap_terminates_all_paths():
    spec = DeckSpec(ranks=3, suits=3, seat0_cards=4, max_k=3, max_plays=16)
    g = Game(spec)
    rng = random.Random(7)
    for st0 in g.initial_states():
        st = st0
        for _ in range(200):
            if g.is_terminal(st):
                break
            acts = g.legal_actions(st)
            assert acts
            st = g.step(st, rng.choice(acts))
        assert g.is_terminal(st), st
    assert spec.max_plays == 16


def test_deal_is_4_5():
    g = Game(REDUCED)
    deals = g.deal_states()
    assert len(deals) == 12
    assert abs(sum(p for _, p in deals) - 1.0) < 1e-12
    for st, p in deals:
        assert sum(st.hands[0]) == 4
        assert sum(st.hands[1]) == 5
        assert p > 0


def test_legal_actions_never_exceed_hand_or_four():
    spec = DeckSpec(ranks=3, suits=3, seat0_cards=4, max_k=3, max_plays=16)
    g = Game(spec)
    rng = random.Random(11)
    for st0 in g.initial_states():
        st = st0
        for _ in range(100):
            if g.is_terminal(st):
                break
            acts = g.legal_actions(st)
            if st.phase == RESP:
                assert set(acts) <= {PASS, CHALLENGE}
            else:
                hand = st.hands[st.to_move]
                for a in acts:
                    assert sum(a) <= spec.max_k
                    assert all(c <= hh for c, hh in zip(a, hand))
            st = g.step(st, rng.choice(acts))


def test_card_conservation():
    spec = DeckSpec(ranks=3, suits=3, seat0_cards=4, max_k=3, max_plays=16)
    g = Game(spec)
    rng = random.Random(13)
    for st0 in g.initial_states():
        st = st0
        for _ in range(100):
            total = tuple(
                st.hands[0][j] + st.hands[1][j] + st.piles[0][j] + st.piles[1][j]
                for j in range(3)
            )
            assert total == (3, 3, 3)
            if g.is_terminal(st):
                break
            st = g.step(st, rng.choice(g.legal_actions(st)))


@pytest.mark.parametrize("penalty", [True, False])
def test_ledger_entries_were_held(penalty):
    spec = DeckSpec(ranks=3, suits=3, seat0_cards=4, max_k=3, max_plays=16, penalty=penalty)
    g = Game(spec)
    rng = random.Random(17)
    for st0 in g.initial_states():
        st = st0
        for _ in range(100):
            prev = st
            if g.is_terminal(st):
                break
            st = g.step(st, rng.choice(g.legal_actions(st)))
            for p in (0, 1):
                for j in range(3):
                    if st.ledger[p][j] > prev.ledger[p][j]:
                        # The new public cards must be in p's hand at the
                        # moment they are revealed (after any pile transfer).
                        assert st.hands[p][j] >= st.ledger[p][j]
