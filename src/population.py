"""Synthetic opponent populations, expressed as node locks on the BB.

A profile has three knobs, read the way an MDA tool would show them:
  k_call    BB call-vs-jam frequency as a multiple of the GTO frequency at that stack
  fold_2bb  BB fold frequency facing a 2bb open (absolute)
  jam_2bb   BB jam frequency facing a 2bb open (absolute)
Locked BB nodes: bb_vs_jam (call/fold) and bb_vs_2bb (fold/call/jam).
The population plays threshold ranges ordered by all-in equity vs a random hand
(a deliberately imperfect ranking, like a real pool). The BB stays free after
a limp and facing a re-jam, so the hero's exploit is a re-solve, not a lookup.
"""
import numpy as np

NAMED_PROFILES = {
    "calling_station": {"k_call": 1.60, "fold_2bb": 0.05, "jam_2bb": 0.08},
    "nit": {"k_call": 0.55, "fold_2bb": 0.50, "jam_2bb": 0.06},
    "jam_happy": {"k_call": 1.20, "fold_2bb": 0.10, "jam_2bb": 0.30},
    "near_gto": {"k_call": 1.00, "fold_2bb": 0.15, "jam_2bb": 0.25},
}


def sample_profiles(n, seed):
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        p = {"k_call": float(rng.uniform(0.55, 1.6)), "fold_2bb": float(rng.uniform(0.05, 0.5)), "jam_2bb": float(rng.uniform(0.05, 0.3))}
        if p["fold_2bb"] + p["jam_2bb"] <= 0.75:
            out.append({k: round(v, 3) for k, v in p.items()})
    return out


def strength(equity, pairs):
    w = pairs.astype(float)
    return (w * equity).sum(axis=1) / w.sum(axis=1)


def threshold(order_score, combos, fractions):
    """Assign actions top-down by score. fractions[k] = share of combos for action k,
    in order from strongest hands to weakest. Returns (169, len(fractions))."""
    order = np.argsort(-order_score)
    total = combos.sum()
    out = np.zeros((169, len(fractions)))
    bounds = np.cumsum(fractions) * total
    start = 0.0
    for idx in order:
        end = start + combos[idx]
        for k in range(len(fractions)):
            lo = 0.0 if k == 0 else bounds[k - 1]
            hi = bounds[k]
            out[idx, k] = max(0.0, min(end, hi) - max(start, lo)) / combos[idx]
        start = end
    out /= out.sum(axis=1, keepdims=True)
    return out


def gto_call_vs_jam(game, gto):
    w = game.W.sum(axis=0)
    s = gto[game.index["bb_vs_jam"]]
    return float((s[:, 1] * w).sum() / w.sum())


def locks_for(game, gto, profile, score):
    combos = game.W.sum(axis=0)
    call = float(np.clip(gto_call_vs_jam(game, gto) * profile["k_call"], 0.03, 0.97))
    vs_jam = threshold(score, combos, [call, 1 - call])[:, [1, 0]]          # actions: fold, call
    f, j = profile["fold_2bb"], profile["jam_2bb"]
    vs_2bb = threshold(score, combos, [j, 1 - f - j, f])[:, [2, 1, 0]]     # actions: fold, call, jam
    return {"bb_vs_jam": vs_jam, "bb_vs_2bb": vs_2bb}, {"call_vs_jam": call, "fold_2bb": f, "call_2bb": 1 - f - j, "jam_2bb": j}
