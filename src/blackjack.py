"""Blackjack Part 1 (reperformed) plus dealer / hit-vs-stand EV.

Model
-----
Cards are represented by blackjack value: ace = 1 (with a usable-ace flag),
2-9 face value, and 10 for 10/J/Q/K.  Exact results use the infinite-deck
(with-replacement) probabilities P(ace..9) = 1/13 each, P(10-value) = 4/13.
Monte Carlo draws from exactly the same distribution, with a fixed seed, so
simulation-vs-exact deltas are meaningful.  A finite 6-deck exact initial-hand
distribution is provided as a sensitivity check on the infinite-deck model.

Dealer EV assumptions: dealer stands on all 17s (S17), player blackjack pays
3:2, hit/stand only (no double, split, surrender or insurance), and decision
EVs are conditional on the dealer not holding blackjack (dealer peek).
"""

from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
from itertools import product

import numpy as np

CARD_VALUES = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10)
CARD_PROBS = tuple(1 / 13 if v < 10 else 4 / 13 for v in CARD_VALUES)
UPCARDS = CARD_VALUES  # 1 = ace


# --------------------------------------------------------------------------
# Hand state: (low_total counting aces as 1, has_ace).  low_total strictly
# increases with every draw, so recursions over states are acyclic.
# --------------------------------------------------------------------------

def hand_state(cards) -> tuple[int, bool]:
    cards = tuple(cards)
    if not cards or any(c not in CARD_VALUES for c in cards):
        raise ValueError(f"invalid cards: {cards!r}")
    return sum(cards), 1 in cards


def best_total(state: tuple[int, bool]) -> int:
    low, has_ace = state
    return low + 10 if has_ace and low + 10 <= 21 else low


def is_soft(state: tuple[int, bool]) -> bool:
    low, has_ace = state
    return bool(has_ace and low + 10 <= 21)


def is_bust(state: tuple[int, bool]) -> bool:
    return state[0] > 21


def is_blackjack(cards) -> bool:
    cards = tuple(cards)
    return len(cards) == 2 and best_total(hand_state(cards)) == 21


def add_card(state: tuple[int, bool], card: int) -> tuple[int, bool]:
    if card not in CARD_VALUES:
        raise ValueError(f"invalid card: {card!r}")
    low, has_ace = state
    return low + card, has_ace or card == 1


# --------------------------------------------------------------------------
# Exact distributions
# --------------------------------------------------------------------------

def exact_initial_pmf_infinite() -> dict[int, float]:
    """P(best total of first two cards), infinite deck."""
    pmf: dict[int, float] = defaultdict(float)
    for (a, pa), (b, pb) in product(zip(CARD_VALUES, CARD_PROBS), repeat=2):
        pmf[best_total(hand_state((a, b)))] += pa * pb
    return dict(sorted(pmf.items()))


def exact_initial_pmf_finite(num_decks: int = 6) -> dict[int, float]:
    """P(best total of first two cards) drawn without replacement."""
    if num_decks < 1:
        raise ValueError("num_decks must be >= 1")
    counts = {v: (16 if v == 10 else 4) * num_decks for v in CARD_VALUES}
    total_cards = 52 * num_decks
    pmf: dict[int, float] = defaultdict(float)
    for a in CARD_VALUES:
        for b in CARD_VALUES:
            ways = counts[a] * (counts[b] - (1 if b == a else 0))
            pmf[best_total(hand_state((a, b)))] += ways / (
                total_cards * (total_cards - 1)
            )
    return dict(sorted(pmf.items()))


@lru_cache(maxsize=None)
def _final_distribution_from(state: tuple[int, bool], target: int):
    """Exact final-total distribution hitting while best total < target."""
    if is_bust(state) or best_total(state) >= target:
        return ((best_total(state), 1.0),)
    dist: dict[int, float] = defaultdict(float)
    for card, p in zip(CARD_VALUES, CARD_PROBS):
        for total, q in _final_distribution_from(add_card(state, card), target):
            dist[total] += p * q
    return tuple(sorted(dist.items()))


def exact_hit_until_target(target: int) -> dict[int, float]:
    """Exact final-total distribution: deal two cards, hit while < target."""
    if not 2 <= target <= 21:
        raise ValueError("target must be in 2..21")
    dist: dict[int, float] = defaultdict(float)
    for (a, pa), (b, pb) in product(zip(CARD_VALUES, CARD_PROBS), repeat=2):
        for total, q in _final_distribution_from(hand_state((a, b)), target):
            dist[total] += pa * pb * q
    return dict(sorted(dist.items()))


# --------------------------------------------------------------------------
# Dealer
# --------------------------------------------------------------------------

@lru_cache(maxsize=None)
def _dealer_play(state: tuple[int, bool], hit_soft_17: bool):
    total = best_total(state)
    must_hit = total < 17 or (hit_soft_17 and total == 17 and is_soft(state))
    if is_bust(state):
        return (("bust", 1.0),)
    if not must_hit:
        return ((total, 1.0),)
    dist: dict = defaultdict(float)
    for card, p in zip(CARD_VALUES, CARD_PROBS):
        for outcome, q in _dealer_play(add_card(state, card), hit_soft_17):
            dist[outcome] += p * q
    return tuple(dist.items())


def dealer_final_distribution(
    upcard: int, hit_soft_17: bool = False
) -> dict:
    """Dealer final outcome given upcard, conditional on no dealer blackjack.

    Keys are 17..21 and "bust"; probabilities sum to 1.
    """
    if upcard not in CARD_VALUES:
        raise ValueError(f"invalid upcard: {upcard!r}")
    dist: dict = defaultdict(float)
    kept = 0.0
    for hole, p in zip(CARD_VALUES, CARD_PROBS):
        if is_blackjack((upcard, hole)):
            continue  # peek: hand would already be over
        kept += p
        for outcome, q in _dealer_play(
            hand_state((upcard, hole)), hit_soft_17
        ):
            dist[outcome] += p * q
    return {k: dist[k] / kept for k in (17, 18, 19, 20, 21, "bust")}


def dealer_blackjack_prob(upcard: int) -> float:
    if upcard == 1:
        return 4 / 13
    if upcard == 10:
        return 1 / 13
    return 0.0


# --------------------------------------------------------------------------
# Player hit / stand EV (units of the original bet, dealer peeked)
# --------------------------------------------------------------------------

def stand_ev(player_total: int, upcard: int) -> float:
    if player_total > 21:
        return -1.0
    ev = 0.0
    for outcome, p in dealer_final_distribution(upcard).items():
        if outcome == "bust" or player_total > outcome:
            ev += p
        elif player_total < outcome:
            ev -= p
    return ev


@lru_cache(maxsize=None)
def _optimal_ev_state(state: tuple[int, bool], upcard: int) -> float:
    if is_bust(state):
        return -1.0
    return max(stand_ev(best_total(state), upcard), _hit_ev_state(state, upcard))


@lru_cache(maxsize=None)
def _hit_ev_state(state: tuple[int, bool], upcard: int) -> float:
    return sum(
        p * _optimal_ev_state(add_card(state, card), upcard)
        for card, p in zip(CARD_VALUES, CARD_PROBS)
    )


def state_for_total(total: int, soft: bool) -> tuple[int, bool]:
    """Canonical state for a hard/soft total (soft 13 = A+2, hard 16 = 10+6)."""
    if soft:
        if not 13 <= total <= 21:
            raise ValueError("soft total must be in 13..21")
        return total - 10, True
    if not 4 <= total <= 21:
        raise ValueError("hard total must be in 4..21")
    return total, False


def hit_stand_ev(total: int, soft: bool, upcard: int) -> dict:
    state = state_for_total(total, soft)
    s_ev = stand_ev(total, upcard)
    h_ev = _hit_ev_state(state, upcard)
    return {
        "stand_ev": s_ev,
        "hit_ev": h_ev,
        "optimal_ev": max(s_ev, h_ev),
        "action": "S" if s_ev >= h_ev else "H",
    }


def overall_ev_hit_stand_only() -> float:
    """EV per hand, optimal hit/stand only, BJ pays 3:2, dealer peeks.

    Includes player/dealer blackjack outcomes.  No double/split/surrender,
    so this is a lower bound on full basic-strategy EV, not the house edge
    of a real game.
    """
    ev = 0.0
    for (a, pa), (b, pb), (u, pu) in product(
        zip(CARD_VALUES, CARD_PROBS), repeat=3
    ):
        p = pa * pb * pu
        p_dealer_bj = dealer_blackjack_prob(u)
        if is_blackjack((a, b)):
            ev += p * (1 - p_dealer_bj) * 1.5  # push if dealer also has BJ
        else:
            ev += p * (
                p_dealer_bj * -1.0
                + (1 - p_dealer_bj)
                * _optimal_ev_state(hand_state((a, b)), u)
            )
    return ev


# --------------------------------------------------------------------------
# Monte Carlo (seeded, same infinite-deck distribution as the exact model)
# --------------------------------------------------------------------------

def _draw(rng: np.random.Generator, size) -> np.ndarray:
    return rng.choice(
        np.array(CARD_VALUES), size=size, p=np.array(CARD_PROBS)
    )


def _best_totals(low: np.ndarray, has_ace: np.ndarray) -> np.ndarray:
    return np.where(has_ace & (low + 10 <= 21), low + 10, low)


def simulate_initial(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    cards = _draw(rng, (n, 2))
    return _best_totals(cards.sum(axis=1), (cards == 1).any(axis=1))


def simulate_hit_until_target(n: int, target: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    cards = _draw(rng, (n, 2))
    low = cards.sum(axis=1).astype(int)
    has_ace = (cards == 1).any(axis=1)
    active = _best_totals(low, has_ace) < target
    while active.any():
        drawn = _draw(rng, int(active.sum()))
        low[active] += drawn
        has_ace[active] |= drawn == 1
        active = (_best_totals(low, has_ace) < target) & (low <= 21)
    return _best_totals(low, has_ace)


def simulate_dealer(n: int, upcard: int, seed: int) -> np.ndarray:
    """Dealer final totals conditional on no blackjack; bust coded as 22."""
    rng = np.random.default_rng(seed)
    hole = _draw(rng, n)
    # Resample hole cards that would give dealer blackjack (peek condition).
    bj_hole = 10 if upcard == 1 else 1 if upcard == 10 else None
    if bj_hole is not None:
        mask = hole == bj_hole
        while mask.any():
            hole[mask] = _draw(rng, int(mask.sum()))
            mask = hole == bj_hole
    low = (upcard + hole).astype(int)
    has_ace = (upcard == 1) | (hole == 1)
    active = _best_totals(low, has_ace) < 17
    while active.any():
        drawn = _draw(rng, int(active.sum()))
        low[active] += drawn
        has_ace[active] |= drawn == 1
        active = (_best_totals(low, has_ace) < 17) & (low <= 21)
    totals = _best_totals(low, has_ace)
    return np.where(low > 21, 22, totals)
