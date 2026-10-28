"""Solver validation.

1. Push/fold game: CFR+ vs an exact linear program (scipy HiGHS). Game value and
   SB push frequencies must agree.
2. Full tree: exploitability (NashConv/2) of the CFR+ average strategy vs iterations.
Writes data/solver_validation.json.
"""
import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from game import Game, Solver, value_and_exploitability

ROOT = Path(__file__).resolve().parents[1]


def push_fold_lp(game):
    """max_x  sum_i -0.5*w_i*(1-x_i) + sum_j t_j
       t_j <= sum_i W_ij x_i U_ij (BB calls),  t_j <= sum_i W_ij x_i * 1 (BB folds)."""
    W, S = game.W, game.stack
    allin = game.WU[[i for i, n in enumerate(game.nodes) if n.kind == "allin"][0]]  # W * U
    fold_bb = W * 1.0
    w = W.sum(axis=1)
    c = np.concatenate([-(0.5 * w), -np.ones(169)])  # minimise the negative; constant -0.5*sum(w) added back
    A = np.zeros((338, 338))
    A[:169, 169:] = np.eye(169)
    A[:169, :169] = -allin.T
    A[169:, 169:] = np.eye(169)
    A[169:, :169] = -fold_bb.T
    res = linprog(c, A_ub=A, b_ub=np.zeros(338), bounds=[(0, 1)] * 169 + [(None, None)] * 169, method="highs")
    assert res.success, res.message
    value = (-res.fun - 0.5 * w.sum()) / game.total
    return value, res.x[:169]


def main():
    eq = np.load(ROOT / "data/equity.npz")
    E, P = eq["equity"], eq["pairs"]
    w = P.sum(axis=1).astype(float)
    report = {"push_fold": [], "full_tree": []}

    for stack in (5, 10, 15, 20):
        g = Game(stack, E, P, push_fold=True)
        strat = Solver(g).solve(2000)
        v_cfr, expl = value_and_exploitability(g, strat)
        v_lp, x = push_fold_lp(g)
        push_cfr = float((strat[0][:, 1] * w).sum() / w.sum())
        push_lp = float((x * w).sum() / w.sum())
        row = {"stack": stack, "value_cfr": round(v_cfr, 5), "value_lp": round(v_lp, 5),
               "push_pct_cfr": round(100 * push_cfr, 2), "push_pct_lp": round(100 * push_lp, 2),
               "exploitability_bb": round(expl, 6)}
        report["push_fold"].append(row)
        print(row, flush=True)
        assert abs(v_cfr - v_lp) < 1e-3 and abs(push_cfr - push_lp) < 0.01

    g = Game(10, E, P)
    for iters in (250, 500, 1000, 2000, 4000):
        t = time.time()
        strat = Solver(g).solve(iters)
        v, expl = value_and_exploitability(g, strat)
        row = {"stack": 10, "iterations": iters, "sb_value": round(v, 5), "exploitability_bb": round(expl, 6), "seconds": round(time.time() - t, 2)}
        report["full_tree"].append(row)
        print(row, flush=True)

    (ROOT / "data/solver_validation.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
