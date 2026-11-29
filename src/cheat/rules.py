"""Exact rule engine for two-player Cheat (R1-R14).

The engine is rule-faithful and deliberately small: it is the reference
implementation that the fast simulators are checked against.  A ``State``
carries two implementation-only fields, ``phase`` and ``pending``, because a
respond node has to know which cards are being challenged and a play node does
not.  Neither field is part of the section 3.3 information-set key.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import comb
from typing import Iterable

PLAY = 0
RESP = 1
PASS = 0
CHALLENGE = 1


@dataclass(frozen=True)
class DeckSpec:
    """Deck and deal description for one rule variant.

    ``ranks`` ranks with ``suits`` interchangeable copies each.  Seat 0 gets
    ``seat0_cards`` cards and seat 1 gets the rest.  ``max_k`` is the largest
    claim size; ``max_plays`` is the hard play cap (R11).
    """

    ranks: int
    suits: int
    seat0_cards: int
    max_k: int
    max_plays: int
    penalty: bool = True

    @property
    def cards(self) -> int:
        return self.ranks * self.suits


# Frozen variants from SPEC section 3.1/3.2.
REDUCED = DeckSpec(ranks=3, suits=3, seat0_cards=4, max_k=3, max_plays=16)
FULL = DeckSpec(ranks=13, suits=4, seat0_cards=26, max_k=4, max_plays=200)


def zero(ranks: int) -> tuple[int, ...]:
    return (0,) * ranks


@dataclass(frozen=True)
class State:
    """A decision node of the ruled game.

    ``hands`` and ``piles`` are per-seat rank-count vectors.  ``piles[p]`` is
    p's own contribution to the current (not yet cleared) pile.  ``claims`` is
    the ordered list of claim sizes made since the pile was last cleared.
    ``ledger[p]`` counts cards publicly revealed as held by p and not yet
    publicly accounted for (R10).  ``phase`` is PLAY or RESP.  ``pending`` is
    ``(player, cards)`` at a respond node.  ``winner`` is 0/1 on a terminal
    win and -1 otherwise; ``cap_draw`` marks a cap terminal.
    """

    hands: tuple[tuple[int, ...], tuple[int, ...]]
    piles: tuple[tuple[int, ...], tuple[int, ...]]
    rank: int
    to_move: int
    claims: tuple[int, ...]
    plays: int
    ledger: tuple[tuple[int, ...], tuple[int, ...]]
    phase: int = PLAY
    pending: tuple[int, tuple[int, ...]] | None = None
    winner: int = -1
    cap_draw: bool = False


class Game:
    """Rule engine for one :class:`DeckSpec` variant."""

    def __init__(self, deck_spec: DeckSpec):
        self.spec = deck_spec
        self.ranks = deck_spec.ranks

    # -- dealing ---------------------------------------------------------
    def deal_states(self) -> list[tuple[State, float]]:
        """All rank-count deals for the reduced deck, with probabilities.

        Only used for the reduced game.  A deal is a rank-count vector for
        seat 0; seat 1 receives every remaining copy.  The hypergeometric
        weight is ``prod_r C(suits, c_r) / C(cards, seat0_cards)``.
        """
        s = self.spec
        if s.ranks * s.suits > 64:
            raise ValueError("rank-count deal enumeration is for the reduced deck")
        total = comb(s.cards, s.seat0_cards)
        out: list[tuple[State, float]] = []
        for h0 in _hand_vectors(s.ranks, s.suits, s.seat0_cards):
            h1 = tuple(s.suits - c for c in h0)
            weight = 1.0
            for c in h0:
                weight *= comb(s.suits, c)
            weight /= total
            state = State(
                hands=(h0, h1),
                piles=(zero(s.ranks), zero(s.ranks)),
                rank=0,
                to_move=0,
                claims=(),
                plays=0,
                ledger=(zero(s.ranks), zero(s.ranks)),
            )
            out.append((state, weight))
        return out

    def initial_states(self) -> list[State]:
        """Initial decision states (one per rank-count deal, reduced deck)."""
        return [st for st, _ in self.deal_states()]

    def initial_deal_probabilities(self) -> list[float]:
        return [p for _, p in self.deal_states()]

    # -- queries ---------------------------------------------------------
    def is_terminal(self, state: State) -> bool:
        if state.winner >= 0 or state.cap_draw:
            return True
        # R11: the cap is checked when a play node is reached.  A respond node
        # created by the last allowed play is still resolved.
        return state.phase == PLAY and state.plays >= self.spec.max_plays

    def payoff(self, state: State) -> int:
        """Payoff to seat 0: +1 win, -1 loss, 0 draw/non-terminal."""
        if state.winner < 0:
            return 0
        return 1 if state.winner == 0 else -1

    def legal_actions(self, state: State) -> list:
        if self.is_terminal(state):
            return []
        if state.phase == RESP:
            return [PASS, CHALLENGE]
        hand = state.hands[state.to_move]
        return _actions(hand, self.spec.max_k)

    # -- transition ------------------------------------------------------
    def step(self, state: State, action) -> State:
        if self.is_terminal(state):
            raise ValueError("cannot step a terminal state")
        if state.phase == RESP:
            if action not in (PASS, CHALLENGE):
                raise ValueError(f"illegal response {action!r}")
            return self._respond(state, action)
        if not isinstance(action, tuple) or len(action) != self.ranks:
            raise ValueError(f"illegal play {action!r}")
        return self._play(state, action)

    def _play(self, state: State, cards: tuple[int, ...]) -> State:
        t = state.to_move
        hand = state.hands[t]
        k = sum(cards)
        if k < 1 or k > self.spec.max_k:
            raise ValueError("claim size outside 1..max_k")
        if any(c < 0 or c > h for c, h in zip(cards, hand)):
            raise ValueError("played cards not in hand")
        new_hand = tuple(h - c for h, c in zip(hand, cards))
        hands = list(state.hands)
        hands[t] = new_hand
        piles = list(state.piles)
        piles[t] = tuple(p + c for p, c in zip(piles[t], cards))
        ledger = list(state.ledger)
        # Cards that were publicly known to be held are spent first, so they
        # leave the public ledger when played.
        ledger[t] = tuple(max(0, a - b) for a, b in zip(ledger[t], cards))
        return replace(
            state,
            hands=(hands[0], hands[1]),
            piles=(piles[0], piles[1]),
            claims=state.claims + (k,),
            plays=state.plays + 1,
            ledger=(ledger[0], ledger[1]),
            phase=RESP,
            to_move=1 - t,
            pending=(t, cards),
        )

    def _respond(self, state: State, action: int) -> State:
        actor, cards = state.pending
        challenger = state.to_move
        k = sum(cards)
        r = state.rank
        pile = tuple(a + b for a, b in zip(state.piles[0], state.piles[1]))
        truth = cards[r] == k
        actor_empty = sum(state.hands[actor]) == 0

        if action == PASS:
            if actor_empty:
                return replace(state, winner=actor, phase=PLAY, pending=None)
            return self._advance(state, challenger, clear_pile=False, claims=state.claims)

        # challenge
        if truth:
            hands = list(state.hands)
            hands[challenger] = tuple(h + c for h, c in zip(hands[challenger], pile))
            ledger = list(state.ledger)
            ledger[challenger] = tuple(a + b for a, b in zip(ledger[challenger], cards))
            # The exposed cards are now held by the challenger; remove them
            # from the actor's public ledger if they were recorded there.
            ledger[actor] = tuple(max(0, a - b) for a, b in zip(ledger[actor], cards))
            if actor_empty:
                return replace(
                    state,
                    hands=(hands[0], hands[1]),
                    piles=(zero(self.ranks), zero(self.ranks)),
                    ledger=(ledger[0], ledger[1]),
                    winner=actor,
                    phase=PLAY,
                    pending=None,
                )
            return self._advance(
                state,
                challenger,
                clear_pile=True,
                claims=(),
                hands=(hands[0], hands[1]),
                ledger=(ledger[0], ledger[1]),
            )

        # false claim: liar takes the pile, then pays one penalty card.
        hands = list(state.hands)
        hands[actor] = tuple(h + c for h, c in zip(hands[actor], pile))
        ledger = list(state.ledger)
        ledger[actor] = tuple(a + b for a, b in zip(ledger[actor], cards))
        penalty = _highest_rank(hands[actor])
        if self.spec.penalty:
            if penalty is None:
                raise AssertionError("penalty from an empty hand")
            h = list(hands[actor])
            h[penalty] -= 1
            hands[actor] = tuple(h)
            hands[challenger] = tuple(
                c + (1 if j == penalty else 0)
                for j, c in enumerate(hands[challenger])
            )
            gl = list(ledger[actor])
            if gl[penalty] > 0:
                gl[penalty] -= 1
            ledger[actor] = tuple(gl)
            ledger[challenger] = tuple(
                c + (1 if j == penalty else 0)
                for j, c in enumerate(ledger[challenger])
            )
        return self._advance(
            state,
            challenger,
            clear_pile=True,
            claims=(),
            hands=(hands[0], hands[1]),
            ledger=(ledger[0], ledger[1]),
            allow_empty_win=False,
        )

    def _advance(
        self,
        state: State,
        to_move: int,
        *,
        clear_pile: bool,
        claims: tuple[int, ...],
        hands: tuple[tuple[int, ...], tuple[int, ...]] | None = None,
        ledger: tuple[tuple[int, ...], tuple[int, ...]] | None = None,
        allow_empty_win: bool = True,
    ) -> State:
        hands = state.hands if hands is None else hands
        ledger = state.ledger if ledger is None else ledger
        piles = (zero(self.ranks), zero(self.ranks)) if clear_pile else state.piles
        nxt = replace(
            state,
            hands=hands,
            piles=piles,
            rank=(state.rank + 1) % self.ranks,
            to_move=to_move,
            claims=claims,
            ledger=ledger,
            phase=PLAY,
            pending=None,
        )
        if allow_empty_win and sum(hands[to_move]) == 0:
            # R9a: empty hand at the start of a turn wins.  The frozen tree
            # does not reach this branch; it is a safety rule.
            return replace(nxt, winner=to_move)
        return nxt


def _hand_vectors(ranks: int, suits: int, total: int) -> Iterable[tuple[int, ...]]:
    cur = [0] * ranks

    def rec(i: int, left: int):
        if i == ranks - 1:
            if 0 <= left <= suits:
                cur[i] = left
                yield tuple(cur)
            return
        for c in range(min(suits, left) + 1):
            cur[i] = c
            yield from rec(i + 1, left - c)

    yield from rec(0, total)


def _actions(hand: tuple[int, ...], max_k: int) -> list[tuple[int, ...]]:
    ranks = len(hand)
    out: list[tuple[int, ...]] = []
    cur = [0] * ranks

    def rec(i: int, cnt: int):
        if i == ranks:
            if 1 <= cnt <= max_k:
                out.append(tuple(cur))
            return
        for c in range(hand[i] + 1):
            if cnt + c > max_k:
                break
            cur[i] = c
            rec(i + 1, cnt + c)
            cur[i] = 0

    rec(0, 0)
    return out


def _highest_rank(hand: tuple[int, ...]) -> int | None:
    for r in range(len(hand) - 1, -1, -1):
        if hand[r] > 0:
            return r
    return None
