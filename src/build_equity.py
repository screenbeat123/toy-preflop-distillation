"""Build and validate the 169x169 preflop all-in equity table.

Outputs data/equity.npz with:
  equity[a, b]  equity of hand class a vs class b (ties split), Monte Carlo
  pairs[a, b]   number of card-compatible combo pairs (blocker weights)
  names[a]      class names in 13x13 grid order (AA, AKs, ..., 32o, 22)
Validation: evaluator vs the independent `treys` library on random hands,
7-card category frequencies vs exact combinatorics, and selected matchups
vs exact enumeration of every board.
"""
import ctypes
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
DATA = ROOT / "data"
RANKS = "AKQJT98765432"
SAMPLES = 200_000


def class_names():
    names = []
    for row in range(13):
        for col in range(13):
            if row == col:
                names.append(RANKS[row] * 2)
            elif row < col:
                names.append(RANKS[row] + RANKS[col] + "s")
            else:
                names.append(RANKS[col] + RANKS[row] + "o")
    return names


def build_library():
    lib = DATA / "libequity.so"
    subprocess.run(["gcc", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC",
                    "-o", str(lib), str(SRC / "equity.c")], check=True)
    so = ctypes.CDLL(str(lib))
    so.eval7_batch.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.POINTER(ctypes.c_uint32)]
    so.class_equity.argtypes = [ctypes.c_int, ctypes.c_uint64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int)]
    so.class_equity_exact.argtypes = [ctypes.c_int, ctypes.c_int]
    so.class_equity_exact.restype = ctypes.c_double
    return so


def eval_batch(so, hands):
    hands = np.ascontiguousarray(hands, dtype=np.int32)
    out = np.zeros(len(hands), dtype=np.uint32)
    so.eval7_batch(hands.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), len(hands),
                   out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)))
    return out


def treys_card(c):
    from treys import Card
    return Card.new("23456789TJQKA"[c >> 2] + "shdc"[c & 3])


def check_evaluator(so, rng, n=100_000):
    from treys import Evaluator
    ev = Evaluator()
    deals = np.array([rng.permutation(52)[:9] for _ in range(n)])
    mine1 = eval_batch(so, np.concatenate([deals[:, :2], deals[:, 4:]], axis=1)).astype(np.int64)
    mine2 = eval_batch(so, deals[:, 2:]).astype(np.int64)
    mismatches = 0
    for k in range(n):
        board = [treys_card(c) for c in deals[k, 4:]]
        t1 = ev.evaluate([treys_card(c) for c in deals[k, :2]], board)
        t2 = ev.evaluate([treys_card(c) for c in deals[k, 2:4]], board)
        mismatches += int(np.sign(mine1[k] - mine2[k]) != np.sign(t2 - t1))
    return mismatches


def check_categories(so, rng, n=2_000_000):
    # Exact 7-card category probabilities (out of C(52,7) = 133,784,560).
    exact = np.array([23294460, 58627800, 31433400, 6461620, 6180020, 4047644, 3473184, 224848, 41584]) / 133784560
    counts = np.zeros(9)
    for _ in range(n // 200_000):
        hands = np.argsort(rng.random((200_000, 52)), axis=1)[:, :7]
        counts += np.bincount(eval_batch(so, hands) >> 20, minlength=9)[:9]
    freq = counts / counts.sum()
    z = (freq - exact) / np.sqrt(exact * (1 - exact) / n)
    return freq, exact, z


def main():
    DATA.mkdir(exist_ok=True)
    rng = np.random.default_rng(20261028)
    so = build_library()
    report = {}

    t = time.time()
    report["evaluator_mismatches_vs_treys"] = check_evaluator(so, rng)
    print("evaluator vs treys mismatches:", report["evaluator_mismatches_vs_treys"], f"({time.time()-t:.0f}s)", flush=True)

    freq, exact, z = check_categories(so, rng)
    report["category_frequency"] = {"observed": freq.round(6).tolist(), "exact": exact.round(6).tolist(), "max_abs_z": float(np.abs(z).max())}
    print("category max |z|:", round(float(np.abs(z).max()), 2), flush=True)

    t = time.time()
    equity = np.zeros(169 * 169)
    pairs = np.zeros(169 * 169, dtype=np.int32)
    so.class_equity(SAMPLES, 20261028, equity.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    pairs.ctypes.data_as(ctypes.POINTER(ctypes.c_int)))
    equity, pairs = equity.reshape(169, 169), pairs.reshape(169, 169)
    print(f"equity table: {time.time()-t:.0f}s", flush=True)

    names = class_names()
    idx = {n: i for i, n in enumerate(names)}
    assert pairs.sum() == 1326 * 1225, pairs.sum()  # every ordered pair of disjoint combos
    assert np.allclose(equity + equity.T, 1.0)

    checks = []
    for a, b in [("AA", "KK"), ("AKs", "QQ"), ("AKo", "22"), ("AA", "72o"), ("T9s", "AKo"), ("55", "AKs")]:
        exact = so.class_equity_exact(idx[a], idx[b])  # every compatible combo pair, all boards
        table = float(equity[idx[a], idx[b]])
        se = np.sqrt(exact * (1 - exact) / SAMPLES)
        checks.append({"hand": a, "vs": b, "table": round(table, 5), "exact": round(exact, 5), "diff_pp": round(100 * (table - exact), 3), "z": round((table - exact) / se, 2)})
        print(checks[-1], flush=True)
    report["matchup_checks_vs_exact_enumeration"] = checks
    assert all(abs(c["z"]) < 4 for c in checks)

    np.savez_compressed(DATA / "equity.npz", equity=equity, pairs=pairs, names=np.array(names))
    (DATA / "equity_validation.json").write_text(json.dumps(report, indent=1))
    print("saved data/equity.npz")


if __name__ == "__main__":
    sys.exit(main())
