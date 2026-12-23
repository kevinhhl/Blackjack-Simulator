# Blackjack Experiment Log

Autonomous daily experiments (10pm HKT), newest first. Every experiment states
a hypothesis before testing it, uses exact dynamic programming where possible
with seeded Monte Carlo as validation (asserted within a stated delta), and
lands on branch `fix/part1-reperformance` only. Nothing merges to `main`
without Kevin's instruction.

Baseline model unless an experiment says otherwise: infinite-deck
probabilities, dealer stands on all 17s (S17), blackjack pays 3:2, dealer
peek, hit/stand only.

---

## 2026-12-23 — Experiment 02: Doubling down

- **Notebook:** `notebooks/02_doubling_down.ipynb`
- **Commit:** `pending`
- **Hypothesis:** adding doubling (first two cards, one card then stand,
  2× bet) closes more than half the baseline −2.42% EV gap.
- **Design:** exact DP for hit/stand/double at every total × upcard and
  overall EV (S17, BJ 3:2, peek, infinite deck, pairs played as totals —
  no split/surrender yet); seeded Monte Carlo validation, 1,000,000 hands
  per configuration, seed 20261223. Monte Carlo vs exact: −0.080pp
  (hit/stand, SE 0.098pp) and +0.038pp (with doubling, SE 0.111pp),
  asserted within 0.30pp. All notebooks executed end-to-end, zero errors.
- **Findings:** exact EV −2.42% → **−1.09%** per hand; gain **+1.33pp**,
  i.e. **55.1%** of the baseline gap. Doubling optimal on 9.36% of hands
  dealt, worth +0.143 units per double taken. Chart: hard 9 vs 3–6,
  hard 10 vs 2–9, hard 11 vs 2–10 (hit vs ace, infinite-deck), soft
  doubles vs dealer 3–6 concentrated at soft 15–18 (soft 13 only vs 6,
  soft 18 stands vs 2).
- **Conclusion:** hypothesis confirmed. Remaining −1.09% is for splitting,
  surrender and finite-shoe effects to explain; pair splitting is next.

## 2026-12-23 — Baseline: Part 1 reperformed + dealer EV

- **Notebook:** `notebooks/01_blackjack_part1_reperformed.ipynb`
- **Commits:** `0089c19`, `8380c1d` (PR #1 open, unmerged)
- **Design:** exact DP + seeded Monte Carlo (seed 20261223; 500,000 initial
  hands, 200,000 per hit-until-target, 200,000 dealer hands per upcard).
  Max Monte Carlo-vs-exact deltas: 0.076pp / 0.150pp / 0.183pp.
- **Findings:** mean first-two-cards value 14.56; P(blackjack) 4.73%
  infinite-deck, 4.75% 6-deck; hit-until-17 busts 28.16%; dealer bust
  42.3% vs 6 and 16.7% vs A; optimal hit/stand chart recovered (hard 17+
  stand, hard 12–16 stand vs 2–6 with 12 hitting vs 2–3, soft 18 stand
  vs 2–8 / hit vs 9–A); overall EV **−2.42%** per hand, hit/stand only.
- **Conclusion:** the original "no optimal target" claim was an artefact of
  having no dealer or payoff. With EV as the criterion there is an optimal
  action at every state. The −2.42% is a lower bound; doubling, splitting
  and surrender should close most of the gap to a real game's house edge.

## Hypothesis queue (in order, unless results redirect)

1. ~~**Doubling down**~~ — done 2026-12-23 (Experiment 02): closes 55.1%
   of the −2.42% gap; optimal double chart derived.
2. **Pair splitting** — split EV by pair/upcard (no resplit, split aces one
   card, double-after-split on/off); how much of the remaining gap it closes.
3. **Surrender** — late vs early surrender EV and chart.
4. **Rules sensitivity** — H17 vs S17, blackjack 6:5 vs 3:2, no-peek
   (ENHC) vs peek, double restrictions: price each rule in pp of EV.
5. **Finite shoe** — 1/2/6/8 decks and penetration: basic-strategy EV by
   deck count; where the infinite-deck model starts to mislead.
6. **Card counting** — Hi-Lo true-count EV slope, bet spreads, index-play
   deviations, risk of ruin and Kelly sizing.
7. **Composition dependence** — same total, different cards (e.g. hard 16
   vs 10 as 10+6 vs 8+8 vs multi-card): when does the right play flip?
8. **Insurance / even money** — EV by upcard and count; the count at which
   insurance turns +EV.
9. **Bankroll dynamics** — session outcome distribution, risk of ruin,
   Kelly fraction, EV/hour by table occupancy.
10. **Other players** — does the player before you hitting/standing change
    your EV in a finite shoe ("third base" myth test)?
11. **Betting systems** — martingale and friends: EV unchanged, variance
    and ruin quantified.
12. **Learning the strategy** — can Q-learning rediscover basic strategy,
    and how many hands does it need?
