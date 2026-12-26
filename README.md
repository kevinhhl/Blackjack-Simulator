# 🃏 Blackjack Simulator

### Exact odds · Monte Carlo validation · hit-vs-stand EV

**Part 1 reperformed, plus the dealer analysis the original conclusion needed.**

> **Status:** Branch `fix/part1-reperformance` — Part 1 shortcomings fixed,
> analysis reperformed, dealer EV added. Supersedes
> `blackjack sim part1.ipynb` (2023), whose simulation arithmetic was broadly
> sound but whose conclusion ("no optimal target to stand on") did not follow
> from an analysis with no dealer and no payoff.

## 📓 Notebook

| # | Notebook | What it shows |
|---|---|---|
| 01 | `notebooks/01_blackjack_part1_reperformed.ipynb` | First-two-cards PMF, hit-until-target reperformed exactly and by seeded Monte Carlo, dealer final totals by upcard, hit-vs-stand EV grids |

The notebook is executed end-to-end with outputs embedded; Monte Carlo results
are asserted against exact dynamic-programming benchmarks within a stated
delta, not just plotted.

## 🎯 Headline results

- **First two cards:** mean value **14.56**; 20 is the modal total (**10.65%**);
  blackjack **4.73%** (infinite deck) / **4.75%** (6-deck shoe).
- **Hit until 17:** busts **28.16%**, ends on exactly 21 **12.01%** of the time
  (exact). The original saved simulation agreed within ~0.3pp — its numbers
  were fine; its single-deck validation formula for a 6-deck simulation was not.
- **Dealer bust by upcard** (stands on all 17s, conditional on no dealer
  blackjack): **42.3%** against a 6, **16.7%** against an ace.
- **Optimal hit/stand:** stand on hard 17+; hard 12–16 stand against 2–6
  (hard 12 hits against 2–3), hit against 7–A; soft 17 always hits; soft 18
  stands against 2–8, hits against 9–A; soft 19+ stands.
- **Overall EV** under optimal hit/stand only: **−2.42%** per hand. This
  excludes doubling, splitting and surrender, so it is a lower bound on full
  basic-strategy EV, not a casino house edge.

## 📐 Model and rules

- Cards by blackjack value: ace, 2–9, 10-value (10/J/Q/K).
- Exact results use **infinite-deck** probabilities — P(ace..9) = 1/13 each,
  P(10-value) = 4/13 — and Monte Carlo draws from the same distribution with
  a fixed seed (`20261223`), so simulation-vs-exact deltas are meaningful.
  The gap to a finite 6-deck shoe is at most ~0.06pp for any initial-hand
  probability.
- Dealer **stands on all 17s (S17)**; blackjack pays **3:2**; **hit/stand
  only** — no double, split, surrender or insurance.
- Decision EVs are conditional on the dealer **not** holding blackjack
  (dealer peek).

## 🗂️ Layout

```
notebooks/   executed analysis notebook
src/         blackjack.py — exact DP, dealer EV, seeded simulation
tests/       unit tests (python3 -m unittest discover -s tests)
results/     CSVs written by the notebook
```

## ▶️ Run it

```bash
pip install -r requirements.txt
python3 -m unittest discover -s tests
jupyter notebook notebooks/01_blackjack_part1_reperformed.ipynb
```

## 🔭 Next (Part 2)

Doubling, pair splitting and surrender (which close most of the gap between
−2.42% and a real game's house edge), then composition-dependent finite-shoe
refinements.
