import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import blackjack as bj


class TestHand(unittest.TestCase):
    def test_soft_aces(self):
        self.assertEqual(bj.best_total(bj.hand_state((1, 1))), 12)
        self.assertTrue(bj.is_soft(bj.hand_state((1, 6))))
        self.assertEqual(bj.best_total(bj.hand_state((1, 6, 10))), 17)
        self.assertFalse(bj.is_soft(bj.hand_state((1, 6, 10))))
        self.assertTrue(bj.is_bust(bj.hand_state((10, 10, 5))))

    def test_blackjack(self):
        self.assertTrue(bj.is_blackjack((1, 10)))
        self.assertFalse(bj.is_blackjack((1, 5, 5)))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            bj.hand_state((11, 5))
        with self.assertRaises(ValueError):
            bj.exact_hit_until_target(22)


class TestExact(unittest.TestCase):
    def test_initial_pmf_sums_to_one(self):
        for pmf in (bj.exact_initial_pmf_infinite(),
                    bj.exact_initial_pmf_finite(6)):
            self.assertAlmostEqual(sum(pmf.values()), 1.0, places=12)
            self.assertEqual(min(pmf), 4)
            self.assertEqual(max(pmf), 21)

    def test_blackjack_probability(self):
        # Infinite deck: 2 * (1/13) * (4/13) = 8/169.
        self.assertAlmostEqual(
            bj.exact_initial_pmf_infinite()[21], 8 / 169, places=12)
        # Finite 6-deck: 2 * (24/312) * (96/311).
        self.assertAlmostEqual(
            bj.exact_initial_pmf_finite(6)[21],
            2 * (24 / 312) * (96 / 311), places=12)

    def test_hit_until_target(self):
        for target in range(12, 22):
            dist = bj.exact_hit_until_target(target)
            self.assertAlmostEqual(sum(dist.values()), 1.0, places=10)
        # Hitting below 12 can never bust; hitting below 21 ends at 21/bust.
        d12 = bj.exact_hit_until_target(12)
        self.assertEqual(sum(p for t, p in d12.items() if t > 21), 0.0)
        d21 = bj.exact_hit_until_target(21)
        self.assertAlmostEqual(
            d21[21] + sum(p for t, p in d21.items() if t > 21), 1.0,
            places=10)


class TestDealerAndEV(unittest.TestCase):
    def test_dealer_distribution(self):
        for up in bj.UPCARDS:
            dist = bj.dealer_final_distribution(up)
            self.assertAlmostEqual(sum(dist.values()), 1.0, places=10)
        # Dealer busts most against a 6, least against an ace.
        bust = {u: bj.dealer_final_distribution(u)["bust"]
                for u in bj.UPCARDS}
        self.assertEqual(max(bust, key=bust.get), 6)
        self.assertEqual(min(bust, key=bust.get), 1)

    def test_known_strategy_points(self):
        # Hard 17+ always stands; hard 16 stands vs 2-6, hits vs 7+.
        for up in bj.UPCARDS:
            self.assertEqual(bj.hit_stand_ev(17, False, up)["action"], "S")
        self.assertEqual(bj.hit_stand_ev(16, False, 6)["action"], "S")
        self.assertEqual(bj.hit_stand_ev(16, False, 7)["action"], "H")
        # Soft 17 always hits; soft 18 stands vs 2-8, hits vs 9/10/A.
        for up in bj.UPCARDS:
            self.assertEqual(bj.hit_stand_ev(17, True, up)["action"], "H")
        self.assertEqual(bj.hit_stand_ev(18, True, 8)["action"], "S")
        self.assertEqual(bj.hit_stand_ev(18, True, 9)["action"], "H")
        self.assertEqual(bj.hit_stand_ev(18, True, 1)["action"], "H")

    def test_overall_ev_negative_but_small(self):
        ev = bj.overall_ev_hit_stand_only()
        self.assertLess(ev, 0)
        self.assertGreater(ev, -0.03)


class TestDoubling(unittest.TestCase):
    def test_known_double_points(self):
        # Hard 9 doubles vs 3-6 only; hard 10 vs 2-9; hard 11 vs 2-10
        # (hitting 11 vs ace is the infinite-deck optimum).
        self.assertEqual(
            [bj.hit_stand_double_ev(9, False, u)["action"]
             for u in (2, 3, 6, 7)], ["H", "D", "D", "H"])
        self.assertEqual(
            [bj.hit_stand_double_ev(10, False, u)["action"]
             for u in (9, 10, 1)], ["D", "H", "H"])
        self.assertEqual(
            [bj.hit_stand_double_ev(11, False, u)["action"]
             for u in (10, 1)], ["D", "H"])
        # Soft 18 doubles vs 3-6, stands vs 2/7/8, hits vs 9/10/A.
        self.assertEqual(
            [bj.hit_stand_double_ev(18, True, u)["action"]
             for u in (2, 6, 8, 9)], ["S", "D", "S", "H"])
        # Never double hard 8 or hard 12+.
        for total in (8, 12, 16, 20):
            for up in bj.UPCARDS:
                self.assertNotEqual(
                    bj.hit_stand_double_ev(total, False, up)["action"], "D")

    def test_doubling_closes_over_half_the_gap(self):
        base = bj.overall_ev_hit_stand_only()
        with_double = bj.overall_ev_with_doubling()
        self.assertGreater(with_double, base)
        self.assertLess(with_double, 0)
        self.assertGreater((with_double - base) / -base, 0.5)
        stats = bj.doubling_opportunity_stats()
        self.assertAlmostEqual(
            stats["gain_per_hand"], with_double - base, places=12)
        self.assertGreater(stats["p_double_optimal"], 0.05)
        self.assertLess(stats["p_double_optimal"], 0.15)


class TestSimulation(unittest.TestCase):
    def test_seeded_reproducible(self):
        a = bj.simulate_initial(1000, seed=42)
        b = bj.simulate_initial(1000, seed=42)
        self.assertTrue((a == b).all())

    def test_simulation_approximates_exact(self):
        exact = bj.exact_hit_until_target(17)
        sim = bj.simulate_hit_until_target(200_000, 17, seed=7)
        p_bust_exact = sum(p for t, p in exact.items() if t > 21)
        self.assertLess(abs((sim > 21).mean() - p_bust_exact), 0.005)

    def test_overall_payoff_simulation_approximates_exact(self):
        for allow_double, exact in (
            (False, bj.overall_ev_hit_stand_only()),
            (True, bj.overall_ev_with_doubling()),
        ):
            payoffs = bj.simulate_overall_payoffs(
                200_000, seed=11, allow_double=allow_double)
            self.assertLess(abs(payoffs.mean() - exact), 0.01)


if __name__ == "__main__":
    unittest.main()
