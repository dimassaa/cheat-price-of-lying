"""Vectorised policy tournament for the ruled 52-card game.

A block is a fixed set of dealt hands.  Every cell plays the same blocks twice,
once with the focal policy in seat 0 and once with the roles swapped, so cell
comparisons are paired at the deal level.  All randomness comes from
``SeedSequence`` keys per (cell, block); worker count never changes a result.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .rules import FULL, DeckSpec
from .policies import OPPONENTS, TAU_0, challenge_posterior_array


@dataclass(frozen=True)
class CellSpec:
    cell_id: int
    opponent: str
    lambda_param: float
    tau: float
    lambda_source: str = "grid"
    tau_0: float = TAU_0
    lambda_abs: float | None = None
    tau_abs: float | None = None
    opponent_lambda: float | None = None
    penalty: bool = True
    max_plays: int | None = None
    o6_prior: float = 1.0
    o6_counting: bool = True

    @property
    def label(self) -> str:
        return f"{self.opponent}@{self.lambda_param:.3f}/{self.tau:.2f}"


@dataclass(frozen=True)
class SimConfig:
    deck: DeckSpec = FULL
    master_seed: int = 20261129
    n_blocks: int = 100
    deals_per_block: int = 100
    train_blocks: tuple[int, ...] = tuple(range(50))
    eval_blocks: tuple[int, ...] = tuple(range(50, 100))
    workers: int = 1


def make_deals(deck: DeckSpec, master_seed: int, n_blocks: int,
               deals_per_block: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Rank-count hands for every block, from the deal seed tree."""
    out = []
    n_cards = deck.cards
    cards = np.arange(n_cards)
    for block in range(n_blocks):
        ss = np.random.SeedSequence([master_seed, 7101, block])
        rng = np.random.default_rng(ss)
        h0 = np.zeros((deals_per_block, deck.ranks), dtype=np.int16)
        h1 = np.zeros((deals_per_block, deck.ranks), dtype=np.int16)
        for i in range(deals_per_block):
            perm = rng.permutation(cards)
            ranks = perm // deck.suits
            h0[i] = np.bincount(ranks[: deck.seat0_cards], minlength=deck.ranks)
            h1[i] = np.bincount(ranks[deck.seat0_cards :], minlength=deck.ranks)
        out.append((h0, h1))
    return out


def _k_table(max_k: int) -> np.ndarray:
    probs = np.asarray([0.5, 0.3, 0.15, 0.05][:max_k], dtype=np.float64)
    probs /= probs.sum()
    cdf = np.cumsum(probs)
    table = np.zeros((max_k + 1, max_k), dtype=np.float64)
    for kmax in range(1, max_k + 1):
        p = probs[:kmax] / probs[:kmax].sum()
        table[kmax, :kmax] = np.cumsum(p)
    return table


def simulate_block(deck: DeckSpec, cell: CellSpec, h0: np.ndarray, h1: np.ndarray,
                   *, block_id: int, master_seed: int,
                   return_payoffs: bool = False) -> dict:
    ranks = deck.ranks
    suits = deck.suits
    max_k = deck.max_k
    max_plays = cell.max_plays if cell.max_plays is not None else deck.max_plays
    D = h0.shape[0]
    G = 2 * D
    rows = np.arange(G)
    focal_seat = (rows % 2).astype(np.int8)

    H = np.zeros((2, G, ranks), dtype=np.int16)
    H[0, 0::2] = h0
    H[0, 1::2] = h1
    H[1, 0::2] = h1
    H[1, 1::2] = h0
    P = np.zeros((2, G, ranks), dtype=np.int16)
    L = np.zeros((2, G, ranks), dtype=np.int16)
    rank = np.zeros(G, dtype=np.int16)
    turn = np.zeros(G, dtype=np.int8)
    nplays = np.zeros(G, dtype=np.int16)
    done = np.zeros(G, dtype=bool)
    draw = np.zeros(G, dtype=bool)
    u0 = np.zeros(G, dtype=np.int8)
    lie_plays = np.zeros(G, dtype=bool)
    play_total = 0
    play_total_focal = 0
    lie_plays_focal = 0
    cond_plays_focal = 0
    cond_lies_focal = 0
    resp_total = 0
    resp_total_focal = 0
    challenges = 0
    challenges_focal = 0
    false_challenges = 0
    false_challenges_focal = 0
    pile_at_call = 0.0
    pile_at_call_focal = 0.0

    lam_focal = float(cell.lambda_param)
    if cell.opponent_lambda is not None:
        lam_opp = float(cell.opponent_lambda)
    elif cell.opponent == "O5" and cell.lambda_abs is not None:
        lam_opp = float(cell.lambda_abs)
    else:
        lam_opp = float(cell.lambda_param)
    # tau is the suspicion level (the belief lambda_hat); tau_0 is the fixed
    # decision threshold (SPEC 3.4).
    belief_focal = float(cell.tau)
    if cell.opponent in ("O3", "O4"):
        belief_opp = lam_opp
    elif cell.opponent == "O5":
        belief_opp = float(cell.tau_abs) if cell.tau_abs is not None else 0.5
    else:
        belief_opp = 0.5  # O1/O2 are fixed; O6 overwrites this each step.
    tau_0 = float(cell.tau_0)
    adaptive_opp = cell.opponent == "O6"
    counting_opp = cell.o6_counting if adaptive_opp else (cell.opponent in ("O4", "O5"))
    beta_a = np.full(G, float(cell.o6_prior))
    beta_b = np.full(G, float(cell.o6_prior))

    rng = np.random.default_rng(
        np.random.SeedSequence([master_seed, 5501, cell.cell_id, block_id])
    )
    ktable = _k_table(max_k)

    for _step in range(max_plays + 1):
        active = ~done
        if not active.any():
            break
        at_cap = active & (nplays >= max_plays)
        if at_cap.any():
            draw[at_cap] = True
            done[at_cap] = True
            active &= ~at_cap
        empty = H[turn, rows].sum(axis=1) == 0
        win_empty = active & empty
        if win_empty.any():
            u0[win_empty] = np.where(turn[win_empty] == 0, 1, -1)
            done[win_empty] = True
            active &= ~win_empty
        if not active.any():
            break

        is_focal = turn == focal_seat
        lam_actor = np.where(is_focal, lam_focal, lam_opp)

        Hc = H[turn, rows]
        a_r = Hc[rows, rank]
        hsize = Hc.sum(axis=1)
        can_lie = (a_r > 0) & (hsize > a_r)
        lie = (rng.random(G) < lam_actor) & can_lie
        false_claim = lie | (a_r == 0)

        kmax = np.where(
            false_claim,
            np.minimum(hsize, max_k),
            np.minimum(np.minimum(hsize, a_r), max_k),
        )
        kmax = np.maximum(kmax, 1)
        u = rng.random(G)
        k = (u[:, None] > ktable[kmax]).sum(axis=1) + 1
        k = np.minimum(k, kmax)

        need_m = np.where(false_claim, np.maximum(1, k - a_r), 0)
        need_match = k - need_m
        played = np.zeros((G, ranks), dtype=np.int16)
        take_match = np.minimum(need_match, a_r)
        played[rows, rank] = take_match
        remaining = need_m.copy()
        for j in range(ranks):
            take = np.where(rank == j, 0, np.minimum(remaining, Hc[:, j]))
            played[:, j] = take
            remaining -= take
        played[rows, rank] = take_match

        H[turn, rows] = np.where(active[:, None], Hc - played, H[turn, rows])
        P[turn, rows] = np.where(active[:, None], P[turn, rows] + played, P[turn, rows])
        nplays = np.where(active, nplays + 1, nplays)
        nonmatch = played.sum(axis=1) - played[rows, rank]
        lied = active & (nonmatch > 0)
        lie_plays |= lied
        play_total += int(active.sum())
        play_total_focal += int((active & is_focal).sum())
        lie_plays_focal += int((lied & is_focal).sum())
        cond_plays_focal += int((active & is_focal & (a_r > 0) & (hsize > a_r)).sum())
        cond_lies_focal += int((lied & is_focal & (a_r > 0) & (hsize > a_r)).sum())

        responder = 1 - turn
        responder_is_focal = responder == focal_seat
        Hr = H[responder, rows]
        # u is the opponent's pre-play hand size (public hand sizes only).
        u_size = hsize
        # N = deck - |challenger hand| - |challenger own pile| (SPEC 3.4).
        n_pool = deck.cards - Hr.sum(axis=1) - P[responder, rows].sum(axis=1)
        m_r = suits - Hr[rows, rank] - P[responder, rows, rank]
        counting_resp = np.where(responder_is_focal, True, counting_opp)
        adaptive_resp = np.where(responder_is_focal, False, adaptive_opp)
        belief_resp = np.where(responder_is_focal, belief_focal, belief_opp)
        m_r = np.where(counting_resp, m_r, suits)
        m_r = np.minimum(m_r, n_pool)
        lam_hat = np.where(adaptive_resp, beta_a / (beta_a + beta_b), belief_resp)
        p_false = challenge_posterior_array(k, m_r, u_size, n_pool, lam_hat)
        if cell.opponent == "O1":
            p_false = np.where(responder_is_focal, p_false, 0.0)
        elif cell.opponent == "O2":
            p_false = np.where(responder_is_focal, p_false, 1.0)
        challenge = active & (p_false >= tau_0)

        pile_total = (P[0] + P[1]).sum(axis=1)
        resp_total += int(active.sum())
        resp_total_focal += int((active & responder_is_focal).sum())
        challenges += int(challenge.sum())
        challenges_focal += int((challenge & responder_is_focal).sum())
        pile_at_call += float(pile_total[challenge].sum())
        pile_at_call_focal += float(pile_total[challenge & responder_is_focal].sum())

        truth = played[rows, rank] == k
        actor_empty = (hsize - k) == 0

        accept = active & ~challenge
        win_accept = accept & actor_empty
        if win_accept.any():
            u0[win_accept] = np.where(turn[win_accept] == 0, 1, -1)
            done[win_accept] = True
        cont_accept = accept & ~actor_empty
        if cont_accept.any():
            rank[cont_accept] = (rank[cont_accept] + 1) % ranks
            turn[cont_accept] = responder[cont_accept]

        chal = active & challenge
        true = chal & truth
        false = chal & ~truth
        if true.any():
            pile = P[0] + P[1]
            for p in (0, 1):
                mask = true & (responder == p)
                if mask.any():
                    H[p, mask] = H[p, mask] + pile[mask]
            P[:, true] = 0
            for p in (0, 1):
                mask = true & (responder == p)
                if mask.any():
                    L[p, mask] = L[p, mask] + played[mask]
            actor = turn
            for p in (0, 1):
                mask = true & (actor == p)
                if mask.any():
                    L[p, mask] = np.maximum(0, L[p, mask] - played[mask])
            win_true = true & actor_empty
            if win_true.any():
                u0[win_true] = np.where(turn[win_true] == 0, 1, -1)
                done[win_true] = True
            cont_true = true & ~actor_empty
            if cont_true.any():
                rank[cont_true] = (rank[cont_true] + 1) % ranks
                turn[cont_true] = responder[cont_true]

        if false.any():
            pile = P[0] + P[1]
            actor = turn
            for p in (0, 1):
                mask = false & (actor == p)
                if mask.any():
                    H[p, mask] = H[p, mask] + pile[mask]
            P[:, false] = 0
            # Penalty: highest-rank card in the liar's hand after the pile.
            pen = np.full(G, -1, dtype=np.int16)
            for j in range(ranks - 1, -1, -1):
                take = false & (pen < 0) & (H[actor, rows, j] > 0)
                pen[take] = j
            good = false & (pen >= 0)
            if good.any():
                actor_rows = actor[good]
                resp_rows = responder[good]
                H[actor_rows, rows[good], pen[good]] -= 1
                H[resp_rows, rows[good], pen[good]] += 1
                for p in (0, 1):
                    mask = good & (actor == p)
                    if mask.any():
                        L[p, mask] = L[p, mask] + played[mask]
                        idx = pen[mask]
                        # A publicly known card spent as the penalty leaves
                        # the liar's ledger.
                        rr = rows[mask]
                        known = L[p, rr, idx] > 0
                        if known.any():
                            L[p, rr[known], idx[known]] -= 1
                for p in (0, 1):
                    mask = good & (responder == p)
                    if mask.any():
                        rr = rows[mask]
                        L[p, rr, pen[mask]] += 1
            rank[false] = (rank[false] + 1) % ranks
            turn[false] = responder[false]

        false_challenges += int((chal & ~truth).sum())
        false_challenges_focal += int((chal & ~truth & responder_is_focal).sum())
        # O6 learns only when it is the challenger that sees the cards.
        if adaptive_opp:
            o6_resp = chal & is_focal
            if o6_resp.any():
                beta_a[o6_resp & ~truth] += 1.0
                beta_b[o6_resp & truth] += 1.0

    if not done.all():
        # The cap is a hard termination guarantee; mark any survivor as a draw.
        draw[~done] = True
        done[~done] = True

    focal_payoff = np.where(focal_seat == 0, u0, -u0)
    lengths = nplays.astype(np.int16)
    return {
        "cell_id": cell.cell_id,
        "block_id": block_id,
        "n_games": int(G),
        "sum_focal": float(focal_payoff.sum()),
        "sum_focal_sq": float((focal_payoff.astype(np.float64) ** 2).sum()),
        "wins": int((focal_payoff > 0).sum()),
        "ev": float(focal_payoff.mean()),
        "ev_seat0": float(u0[focal_seat == 0].mean()),
        "ev_seat1": float((-u0[focal_seat == 1]).mean()),
        "lambda_realised": float(lie_plays_focal / max(1, play_total_focal)),
        "lambda_conditional": float(cond_lies_focal / max(1, cond_plays_focal)),
        "challenge_rate": float(challenges_focal / max(1, resp_total_focal)),
        "challenge_accuracy": float(false_challenges_focal / max(1, challenges_focal)),
        "pile_size_at_call": float(pile_at_call_focal / max(1, challenges_focal)),
        "play_lengths": lengths,
        "cap_mass": float(draw.mean()),
        "n_challenges": int(challenges),
        "play_total_focal": int(play_total_focal),
        "resp_total_focal": int(resp_total_focal),
        "challenges_focal": int(challenges_focal),
        "false_challenges_focal": int(false_challenges_focal),
        "focal_payoffs": focal_payoff if return_payoffs else None,
    }


def run_cell(deck: DeckSpec, cell: CellSpec, deals, *, block_ids=None,
             master_seed: int = 20261129, return_payoffs: bool = False) -> dict:
    """Run one cell over the listed blocks (all blocks by default)."""
    ids = list(range(len(deals))) if block_ids is None else list(block_ids)
    blocks = []
    for b in ids:
        h0, h1 = deals[b]
        blocks.append(
            simulate_block(
                deck, cell, h0, h1, block_id=b, master_seed=master_seed,
                return_payoffs=return_payoffs,
            )
        )
    ev = np.asarray([r["sum_focal"] / r["n_games"] for r in blocks], dtype=np.float64)
    return {
        "cell": cell,
        "blocks": blocks,
        "block_ids": ids,
        "block_ev": ev,
        "ev": float(ev.mean()) if ev.size else 0.0,
        "n_games": int(sum(r["n_games"] for r in blocks)),
    }
