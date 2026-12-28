import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from game import Game, Solver
from population import NAMED_PROFILES, locks_for, sample_profiles, strength, threshold


class TestPopulation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        eq = np.load(ROOT / "data/equity.npz")
        cls.E = eq["equity"]
        cls.P = eq["pairs"]
        cls.score = strength(cls.E, cls.P)

    def test_threshold_exact_frequencies(self):
        combos = self.P.sum(axis=0).astype(float)
        fracs = [0.22, 0.53, 0.25]
        s = threshold(self.score, combos, fracs)
        self.assertEqual(s.shape, (169, 3))
        self.assertTrue(np.allclose(s.sum(axis=1), 1.0))
        self.assertTrue(np.all((s >= -1e-12) & (s <= 1.0 + 1e-12)))
        realized = (s * combos[:, None]).sum(axis=0) / combos.sum()
        self.assertTrue(np.allclose(realized, fracs, atol=1e-12))
        order = np.argsort(-self.score)
        self.assertGreater(s[order[0], 0], 0.99)
        self.assertGreater(s[order[-1], 2], 0.99)

    def test_sample_profiles_bounds_and_determinism(self):
        p1 = sample_profiles(20, seed=11)
        p2 = sample_profiles(20, seed=11)
        self.assertEqual(p1, p2)
        for p in p1:
            self.assertTrue(0.55 <= p["k_call"] <= 1.60)
            self.assertTrue(0.05 <= p["fold_2bb"] <= 0.50)
            self.assertTrue(0.05 <= p["jam_2bb"] <= 0.30)
            self.assertLessEqual(p["fold_2bb"] + p["jam_2bb"], 0.75 + 1e-9)

    def test_locks_match_reported_stats(self):
        g = Game(10, self.E, self.P)
        gto = Solver(g).solve(200)
        combos = g.W.sum(axis=0)
        for prof in NAMED_PROFILES.values():
            locks, stats = locks_for(g, gto, prof, self.score)
            call_real = float((locks["bb_vs_jam"][:, 1] * combos).sum() / combos.sum())
            v2 = (locks["bb_vs_2bb"] * combos[:, None]).sum(axis=0) / combos.sum()
            self.assertAlmostEqual(call_real, stats["call_vs_jam"], places=12)
            self.assertAlmostEqual(float(v2[0]), stats["fold_2bb"], places=12)
            self.assertAlmostEqual(float(v2[1]), stats["call_2bb"], places=12)
            self.assertAlmostEqual(float(v2[2]), stats["jam_2bb"], places=12)

    def test_profile_splits_disjoint(self):
        profs = json.loads((ROOT / "data/profiles.json").read_text(encoding="utf-8"))
        train_keys = {(p["k_call"], p["fold_2bb"], p["jam_2bb"]) for p in profs["train"]}
        test_keys = {(p["k_call"], p["fold_2bb"], p["jam_2bb"]) for p in profs["test"]}
        self.assertEqual(len(profs["train"]), 36)
        self.assertEqual(len(profs["test"]), 8)
        self.assertTrue(train_keys.isdisjoint(test_keys))


if __name__ == "__main__":
    unittest.main()
