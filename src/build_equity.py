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
import os
import shutil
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


def find_compiler():
    candidates = [os.environ.get("CC")] + (["gcc", "clang", "cl"] if os.name == "nt" else ["gcc", "clang", "cc"])
    for name in candidates:
        if name:
            path = shutil.which(name)
            if path:
                return path
    raise RuntimeError("No C compiler found (tried CC, gcc, clang, cc/cl)")


def compile_commands(compiler, src, lib):
    base = Path(compiler).stem.lower()
    if base == "cl":
        return [
            [compiler, "/nologo", "/O2", "/LD", "/openmp", str(src), f"/Fe:{lib}"],
            [compiler, "/nologo", "/O2", "/LD", str(src), f"/Fe:{lib}"],
        ]
    shared = ["-shared"] if os.name == "nt" else ["-shared", "-fPIC"]
    return [
        [compiler, "-O3", "-march=native", "-fopenmp", *shared, "-o", str(lib), str(src)],
        [compiler, "-O3", "-march=native", *shared, "-o", str(lib), str(src)],
    ]


def build_library():
    ext = ".dll" if os.name == "nt" else (".dylib" if sys.platform == "darwin" else ".so")
    lib = DATA / f"libequity{ext}"
    compiler = find_compiler()
    last_err = None
    for cmd in compile_commands(compiler, SRC / "equity.c", lib):
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0:
            break
        last_err = res.stderr or res.stdout
    else:
        raise RuntimeError(f"Failed to build {lib.name} with {compiler}:\n{last_err}")
    if os.name == "nt" and hasattr(os, "add_dll_directory"):
        os.add_dll_directory(str(Path(compiler).resolve().parent))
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


def check_evaluator(so, rng, n=100_000):
    from treys import Card, Evaluator
    ev = Evaluator()
    card_table = [Card.new("23456789TJQKA"[c >> 2] + "shdc"[c & 3]) for c in range(52)]
    deals = np.array([rng.permutation(52)[:9] for _ in range(n)])
    mine1 = eval_batch(so, np.concatenate([deals[:, :2], deals[:, 4:]], axis=1)).astype(np.int64)
    mine2 = eval_batch(so, deals[:, 2:]).astype(np.int64)
    mismatches = 0
    for k in range(n):
        d = deals[k]
        board = [card_table[c] for c in d[4:]]
        t1 = ev.evaluate([card_table[d[0]], card_table[d[1]]], board)
        t2 = ev.evaluate([card_table[d[2]], card_table[d[3]]], board)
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
    mismatches = check_evaluator(so, rng)
    report["evaluator_mismatches_vs_treys"] = mismatches
    print("evaluator vs treys mismatches:", mismatches, f"({time.time()-t:.0f}s)", flush=True)
    assert mismatches == 0, f"evaluator disagreed with treys on {mismatches} hands"

    freq, exact, z = check_categories(so, rng)
    max_z = float(np.abs(z).max())
    report["category_frequency"] = {"observed": freq.round(6).tolist(), "exact": exact.round(6).tolist(), "max_abs_z": max_z}
    print("category max |z|:", round(max_z, 2), flush=True)
    assert max_z < 4.5, f"category frequencies deviate from exact combinatorics (max |z|={max_z:.2f})"

    t = time.time()
    equity = np.zeros(169 * 169)
    pairs = np.zeros(169 * 169, dtype=np.int32)
    so.class_equity(SAMPLES, 20261028, equity.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    pairs.ctypes.data_as(ctypes.POINTER(ctypes.c_int)))
    equity, pairs = equity.reshape(169, 169), pairs.reshape(169, 169)
    print(f"equity table: {time.time()-t:.0f}s", flush=True)

    names = class_names()
    idx = {n: i for i, n in enumerate(names)}
    assert pairs.sum() == 1326 * 1225, pairs.sum()
    assert np.allclose(equity + equity.T, 1.0)

    checks = []
    for a, b in [("AA", "KK"), ("AKs", "QQ"), ("AKo", "22"), ("AA", "72o"), ("T9s", "AKo"), ("55", "AKs")]:
        exact_eq = so.class_equity_exact(idx[a], idx[b])
        table = float(equity[idx[a], idx[b]])
        se = np.sqrt(exact_eq * (1 - exact_eq) / SAMPLES)
        checks.append({"hand": a, "vs": b, "table": round(table, 5), "exact": round(exact_eq, 5), "diff_pp": round(100 * (table - exact_eq), 3), "z": round((table - exact_eq) / se, 2)})
        print(checks[-1], flush=True)
    report["matchup_checks_vs_exact_enumeration"] = checks
    assert all(abs(c["z"]) < 4 for c in checks)

    np.savez_compressed(DATA / "equity.npz", equity=equity, pairs=pairs, names=np.array(names))
    (DATA / "equity_validation.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("saved data/equity.npz")


if __name__ == "__main__":
    sys.exit(main())
