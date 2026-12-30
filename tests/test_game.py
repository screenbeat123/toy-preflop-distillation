import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import build_equity as be
from game import (
    Game,
    Solver,
    evaluate,
    fill_zero_reach,
    flop_share,
    node_action_values,
    one_pass_engine,
    value_and_exploitability,
)
from population import NAMED_PROFILES, locks_for, strength


class TestEquityAndGame(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        eq = np.load(ROOT / "data/equity.npz")
        cls.E = eq["equity"]
        cls.P = eq["pairs"]
        cls.names = list(eq["names"])
        cls.idx = {n: i for i, n in enumerate(cls.names)}
        cls.score = strength(cls.E, cls.P)

    def test_equity_table_invariants(self):
        self.assertEqual(self.E.shape, (169, 169))
        self.assertEqual(int(self.P.sum()), 1326 * 1225)
        self.assertTrue(np.array_equal(self.P, self.P.T))
        self.assertTrue(np.all(np.diag(self.E) == 0.5))
        self.assertTrue(np.allclose(self.E + self.E.T, 1.0))
        self.assertEqual(self.names, be.class_names())
        self.assertEqual(int(self.P[self.idx["AA"], self.idx["KK"]]), 36)
        self.assertEqual(int(self.P[self.idx["AA"], self.idx["72o"]]), 72)
        self.assertEqual(int(self.P[self.idx["AKs"], self.idx["QQ"]]), 24)

    def test_build_equity_commands(self):
        cmds = be.compile_commands("gcc", "equity.c", "libequity.so")
        self.assertEqual(len(cmds), 2)
        self.assertIn("-fopenmp", cmds[0])
        self.assertNotIn("-fopenmp", cmds[1])

    def test_flop_share_properties(self):
        self.assertAlmostEqual(flop_share(0.0), 0.0)
        self.assertAlmostEqual(flop_share(1.0), 1.0)
        self.assertAlmostEqual(flop_share(0.5), 1.0 / 1.85)
        grid = np.linspace(0.0, 1.0, 50)
        self.assertTrue(np.all(np.diff(flop_share(grid)) > 0))

    def test_push_fold_equilibrium(self):
        g = Game(10, self.E, self.P, push_fold=True)
        strat = Solver(g).solve(1000)
        v, expl = value_and_exploitability(g, strat)
        self.assertLess(expl, 2e-5)
        self.assertAlmostEqual(v, -0.04535, places=3)
        w = self.P.sum(axis=1).astype(float)
        push_pct = float((strat[0][:, 1] * w).sum() / w.sum())
        self.assertAlmostEqual(push_pct, 0.5829, places=2)

    def test_locked_solve_and_node_values(self):
        g = Game(10, self.E, self.P)
        gto = Solver(g).solve(500)
        v_gto, expl_gto = value_and_exploitability(g, gto)
        self.assertLess(expl_gto, 2e-4)
        self.assertAlmostEqual(v_gto, evaluate(g, gto), places=12)

        locks, _ = locks_for(g, gto, NAMED_PROFILES["jam_happy"], self.score)
        locked_ids = [g.index[k] for k in locks]
        sol = Solver(g, locks).solve(500)
        for name, target in locks.items():
            self.assertTrue(np.array_equal(sol[g.index[name]], target))
        _, expl_locked = value_and_exploitability(g, sol, locked_nodes=locked_ids)
        self.assertLess(expl_locked, 2e-4)

        nav = node_action_values(g, sol)
        self.assertTrue(np.allclose(nav[0]["ev"][:, 0], -0.5))
        self.assertTrue(np.allclose(nav[0]["r_sb"], 1.0))
        self.assertTrue(np.allclose(nav[g.index["vs_iso"]]["r_sb"], sol[0][:, 1]))

    def test_build_tree_stack_validation(self):
        with self.assertRaises(ValueError):
            Game(4, self.E, self.P)
        with self.assertRaises(ValueError):
            Game(1, self.E, self.P, push_fold=True)

    def test_fill_zero_reach_and_one_pass_engine(self):
        g = Game(10, self.E, self.P)
        raw_gto = Solver(g).solve(500)
        v_raw, x_raw = value_and_exploitability(g, raw_gto)
        clean_gto = fill_zero_reach(g, raw_gto)
        v_clean, x_clean = value_and_exploitability(g, clean_gto)
        self.assertAlmostEqual(v_raw, v_clean, places=4)
        self.assertLessEqual(x_clean, x_raw + 1e-5)

        nav = node_action_values(g, clean_gto)
        for name in ("vs_3bet_jam", "vs_iso", "vs_jam_after_limp"):
            i = g.index[name]
            r_sb = nav[i]["r_sb"]
            ev = nav[i]["ev"]
            zero_mask = (r_sb < 1e-4) & ~np.isnan(ev).any(axis=1)
            self.assertTrue(zero_mask.any())
            actual = (clean_gto[i][zero_mask] * ev[zero_mask]).sum(axis=1)
            best = ev[zero_mask].max(axis=1)
            self.assertLess(float((best - actual).max()), 1e-9)

        locks, _ = locks_for(g, clean_gto, NAMED_PROFILES["jam_happy"], self.score)
        eng = one_pass_engine(g, clean_gto, locks)
        i_3b = g.index["vs_3bet_jam"]
        ev_3b = node_action_values(g, eng)[i_3b]["ev"]
        self.assertLess(float((ev_3b.max(axis=1) - (eng[i_3b] * ev_3b).sum(axis=1)).max()), 1e-9)


if __name__ == "__main__":
    unittest.main()
