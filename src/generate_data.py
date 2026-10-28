"""Solve GTO and locked games for every stack and population profile.

For each stack 8..20 bb:
  * GTO solve (no locks) -> reference GTO strategy and action EVs
  * for each profile: BB locks -> locked CFR+ solve (the training labels)
    and a one-pass engine estimate: GTO everywhere except the locked nodes.
Writes data/solves.pkl and data/profiles.json.
"""
import json
import pickle
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from game import SB_NODES, BB_NODES, Game, Solver, node_action_values, value_and_exploitability
from population import NAMED_PROFILES, locks_for, sample_profiles, strength

ROOT = Path(__file__).resolve().parents[1]
STACKS = list(range(8, 21))
ITERATIONS = 2000

eq = np.load(ROOT / "data/equity.npz")
E, P = eq["equity"], eq["pairs"]
SCORE = strength(E, P)


def profiles():
    train = [{"id": f"train_{k:02d}", **p} for k, p in enumerate(sample_profiles(36, seed=11))]
    test = [{"id": name, **p} for name, p in NAMED_PROFILES.items()]
    test += [{"id": f"test_{k}", **p} for k, p in enumerate(sample_profiles(4, seed=29))]
    return train, test


def pack(game, strat, vals):
    out = {}
    for name in SB_NODES + BB_NODES:
        i = game.index[name]
        out[name] = {"strategy": strat[i].astype(np.float32), "ev": vals[i]["ev"].astype(np.float32),
                     "r_sb": vals[i]["r_sb"].astype(np.float32), "r_bb": vals[i]["r_bb"].astype(np.float32),
                     "actions": game.nodes[i].actions, "sb_in": game.nodes[i].sb_in, "bb_in": game.nodes[i].bb_in}
    return out


def solve_stack(stack):
    t = time.time()
    g = Game(stack, E, P)
    gto = Solver(g).solve(ITERATIONS)
    v_gto, x_gto = value_and_exploitability(g, gto)
    result = {"stack": stack, "gto": pack(g, gto, node_action_values(g, gto)), "gto_value": v_gto, "gto_exploitability": x_gto, "profiles": {}}
    train, test = profiles()
    for prof in train + test:
        locks, stats = locks_for(g, gto, prof, SCORE)
        engine = dict(gto)
        for name, s in locks.items():
            engine[g.index[name]] = s
        sol = Solver(g, locks).solve(ITERATIONS)
        v, x = value_and_exploitability(g, sol, locked_nodes=[g.index[k] for k in locks])
        v_engine_gto_sb, _ = value_and_exploitability(g, {**sol, **{i: gto[i] for i in g.decisions(0)}})
        result["profiles"][prof["id"]] = {
            "stats": stats, "solve": pack(g, sol, node_action_values(g, sol)),
            "engine": pack(g, engine, node_action_values(g, engine)),
            "value": v, "exploitability": x, "value_gto_hero_vs_solved_bb": v_engine_gto_sb,
        }
    print(f"stack {stack}: {len(train) + len(test)} locked solves, {time.time() - t:.0f}s, max expl "
          f"{max(p['exploitability'] for p in result['profiles'].values()):.6f}", flush=True)
    return result


def main():
    train, test = profiles()
    (ROOT / "data/profiles.json").write_text(json.dumps({"train": train, "test": test}, indent=1))
    with Pool(2) as pool:
        results = pool.map(solve_stack, STACKS)
    with open(ROOT / "data/solves.pkl", "wb") as f:
        pickle.dump({r["stack"]: r for r in results}, f, protocol=5)


if __name__ == "__main__":
    main()
