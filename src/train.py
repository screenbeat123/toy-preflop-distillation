"""Distil locked-solver strategies into a small network.

Network:
    x -> x / scale -> h = tanh(x W + b) -> score = h.v + x.skip -> softmax over legal actions
one shared set of weights for every hand, action, node, stack and population profile.

Splits
  profiles: 30 train, 6 validation (checkpoint choice), 8 test (never used to fit or choose)
  stacks:   9 bb is withheld from the base model (stack-generalisation test)
Experiments
  1. base model on stacks 8,10..20 x train profiles
  2. repair: new 9 bb labels (train profiles only) + distillation of the base model's own
     predictions everywhere else + ridge to the base weights
Writes out/model_base.json, out/model_repair.json, out/results.json.
"""
import json
import pickle
import time
from pathlib import Path

import numpy as np

from game import SB_NODES, Game, value_and_exploitability
from population import strength

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out"
HIDDEN = 96
N_FEATURES = 34
N_SKIP = 15
CATS = ("fold", "limp", "raise2", "jam", "call")
HOLDOUT_STACK = 9

eq = np.load(ROOT / "data/equity.npz")
E, P, NAMES = eq["equity"], eq["pairs"].astype(np.float64), list(eq["names"])
STRENGTH = strength(E, P)
RANKS = "23456789TJQKA"


def hand_features():
    out = np.zeros((169, 5))
    for i, n in enumerate(NAMES):
        hi, lo = (RANKS.index(n[0]) + 2) / 14, (RANKS.index(n[1]) + 2) / 14
        out[i] = [hi, lo, float(len(n) == 2), float(n.endswith("s")), abs(hi - lo)]
    return out


HAND = hand_features()


def equity_vs(weights_bb):
    num = (P * E) @ weights_bb
    den = P @ weights_bb
    return np.where(den > 0, num / np.where(den > 0, den, 1), 0.5)


def node_features(stack, node, gto, eng, stats, call_prob_bb, jam_prob_bb):
    """Returns X (169, 4, N_FEATURES), mask (169, 4).
    Columns 0..N_SKIP-1 vary by action; columns N_SKIP..N_FEATURES-1 are state-only."""
    acts = gto[node]["actions"]
    pot = gto[node]["sb_in"] + gto[node]["bb_in"]
    spr = np.log1p(max(stack - max(gto[node]["sb_in"], gto[node]["bb_in"]), 0) / pot)
    g_ev = np.nan_to_num(gto[node]["ev"], nan=0.0)
    e_ev = np.nan_to_num(eng[node]["ev"], nan=0.0)
    g_p = gto[node]["strategy"]
    eq_call = equity_vs(call_prob_bb)
    eq_jam = equity_vs(jam_prob_bb)
    X = np.zeros((169, 4, N_FEATURES), np.float32)
    mask = np.zeros((169, 4), bool)
    node_onehot = np.eye(4)[SB_NODES.index(node)]
    for a, act in enumerate(acts):
        cat = np.zeros(5)
        cat[CATS.index(act)] = 1
        mask[:, a] = True
        cols = [
            np.arcsinh((g_ev[:, a] - g_ev.max(axis=1)) / pot),
            np.arcsinh((e_ev[:, a] - g_ev[:, a]) / pot),
            np.arcsinh((e_ev[:, a] - e_ev.max(axis=1)) / pot),
            np.log(g_p[:, a] + 1e-3),
            g_p[:, a],
        ]
        X[:, a, :5] = np.stack(cols, axis=1)
        X[:, a, 5:10] = cat
        X[:, a, 10:15] = cat * spr
        X[:, a, 15:19] = node_onehot
        X[:, a, 19:24] = HAND
        X[:, a, 24:27] = [np.log1p(stack) / 3, np.log1p(pot) / 3, np.log1p(stack / pot) / 3]
        X[:, a, 27:31] = [stats["call_vs_jam"], stats["fold_2bb"], stats["jam_2bb"], stats["call_2bb"]]
        X[:, a, 31] = STRENGTH
        X[:, a, 32] = eq_call
        X[:, a, 33] = eq_jam
    return X, mask


def build_groups(solves, profile_ids, stacks):
    groups = []
    for stack in stacks:
        s = solves[stack]
        for pid in profile_ids:
            p = s["profiles"][pid]
            sol, eng = p["solve"], p["engine"]
            call_bb = eng["bb_vs_jam"]["strategy"][:, 1].astype(np.float64)
            jam_bb = eng["bb_vs_2bb"]["strategy"][:, 2].astype(np.float64)
            for node in SB_NODES:
                X, mask = node_features(stack, node, s["gto"], eng, p["stats"], call_bb, jam_bb)
                r_sb = sol[node]["r_sb"].astype(np.float64)
                r_bb = sol[node]["r_bb"].astype(np.float64)
                q = r_sb * (P @ r_bb)
                mass = q.sum() / P.sum()
                keep = q > 1e-6 * max(q.max(), 1e-30)
                if mass < 1e-5 or keep.sum() == 0:
                    continue
                y = np.zeros((169, 4), np.float32)
                y[:, :len(sol[node]["actions"])] = sol[node]["strategy"]
                groups.append({"stack": stack, "profile": pid, "node": node, "X": X[keep], "mask": mask[keep],
                               "y": y[keep], "w": (q[keep] / q[keep].sum()).astype(np.float64), "mass": mass,
                               "actions": sol[node]["actions"]})
    return groups


class Net:
    def __init__(self, n_in, hidden, rng, n_skip=N_SKIP):
        self.W = (rng.standard_normal((n_in, hidden)) * (1 / np.sqrt(n_in))).astype(np.float32)
        self.b = np.zeros(hidden, np.float32)
        self.v = (rng.standard_normal(hidden) * 0.1).astype(np.float32)
        self.skip = np.zeros(n_skip, np.float32)
        self.scale = np.ones(n_in, np.float32)

    @classmethod
    def from_json(cls, data):
        n = cls.__new__(cls)
        n.W = np.asarray(data["W"], np.float32)
        n.b = np.asarray(data["bias"], np.float32)
        n.v = np.asarray(data["v"], np.float32)
        n.skip = np.asarray(data["skip"], np.float32)
        n.scale = np.asarray(data["scale"], np.float32)
        return n

    @classmethod
    def from_file(cls, path):
        return cls.from_json(json.loads(Path(path).read_text(encoding="utf-8")))

    def params(self):
        return [self.W, self.b, self.v, self.skip]

    def copy(self):
        n = Net.__new__(Net)
        n.W, n.b, n.v, n.skip, n.scale = (a.copy() for a in (self.W, self.b, self.v, self.skip, self.scale))
        return n

    def forward(self, X, mask):
        flat = (X / self.scale).reshape(-1, X.shape[-1])
        h = np.tanh(flat @ self.W + self.b)
        n_skip = self.skip.shape[0]
        logits = (h @ self.v + flat[:, :n_skip] @ self.skip).reshape(mask.shape)
        logits = np.where(mask, logits, -1e9)
        logits -= logits.max(axis=1, keepdims=True)
        p = np.exp(logits) * mask
        p /= p.sum(axis=1, keepdims=True)
        return p, h, flat

    def to_json(self):
        return {
            "hidden": int(self.b.shape[0]),
            "features": int(self.W.shape[0]),
            "skip_features": int(self.skip.shape[0]),
            "W": self.W.round(6).tolist(),
            "bias": self.b.round(6).tolist(),
            "v": self.v.round(6).tolist(),
            "skip": self.skip.round(6).tolist(),
            "scale": self.scale.round(6).tolist(),
        }


def stack_rows(groups, mass_of):
    X = np.concatenate([g["X"] for g in groups])
    M = np.concatenate([g["mask"] for g in groups])
    Y = np.concatenate([g["y"] for g in groups])
    w = np.concatenate([g["w"] * mass_of(g) for g in groups])
    return X, M, Y, w / w.sum()


def train(net, X, M, Y, w, steps, lr, seed, baseline=None, ridge=0.0, checkpoint=None, every=1000):
    rng = np.random.default_rng(seed)
    params = net.params()
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    n_skip = net.skip.shape[0]
    events = []
    for step in range(1, steps + 1):
        ix = rng.choice(len(X), size=1024, replace=True, p=w)
        p, h, flat = net.forward(X[ix], M[ix])
        dz = ((p - Y[ix]) / len(ix)).reshape(-1).astype(np.float32)
        dh = dz[:, None] * net.v[None, :] * (1 - h * h)
        grads = [flat.T @ dh, dh.sum(axis=0), h.T @ dz, flat[:, :n_skip].T @ dz]
        rate = lr * (0.2 + 0.8 * (1 - step / steps))
        for k, (param, grad) in enumerate(zip(params, grads)):
            m[k] = 0.9 * m[k] + 0.1 * grad
            v[k] = 0.999 * v[k] + 0.001 * grad * grad
            update = (m[k] / (1 - 0.9 ** step)) / (np.sqrt(v[k] / (1 - 0.999 ** step)) + 1e-8)
            if baseline is not None and ridge > 0.0:
                param -= rate * (update + ridge * (param - baseline[k]))
            else:
                param -= rate * update
        if checkpoint and step % every == 0:
            events.append(checkpoint(step, net))
    return events


def group_metrics(net, g):
    p, _, _ = net.forward(g["X"], g["mask"])
    agg = lambda q: (g["w"][:, None] * q).sum(axis=0)[:len(g["actions"])]
    target, pred = agg(g["y"]), agg(p)
    return {"maxPP": float(100 * np.abs(pred - target).max()), "handTV": float(50 * (g["w"][:, None] * np.abs(p - g["y"])).sum()),
            "target": target.round(5).tolist(), "pred": pred.round(5).tolist(), "p": p}


def ev_loss(net, solves, stack, pid, policy="net"):
    """bb/hand lost vs the solver hero, against the solved (locked + adapted) BB."""
    s = solves[stack]
    prof = s["profiles"][pid]
    g = Game(stack, E, P)
    strat = {}
    for name, i in g.index.items():
        strat[i] = prof["solve"][name]["strategy"].astype(np.float64)
    for node in SB_NODES:
        i = g.index[node]
        if policy == "gto":
            strat[i] = s["gto"][node]["strategy"].astype(np.float64)
        elif policy == "engine":
            ev = np.nan_to_num(prof["engine"][node]["ev"].astype(np.float64), nan=-1e9)
            strat[i] = np.eye(ev.shape[1])[ev.argmax(axis=1)]
        else:
            call_bb = prof["engine"]["bb_vs_jam"]["strategy"][:, 1].astype(np.float64)
            jam_bb = prof["engine"]["bb_vs_2bb"]["strategy"][:, 2].astype(np.float64)
            X, mask = node_features(stack, node, s["gto"], prof["engine"], prof["stats"], call_bb, jam_bb)
            p, _, _ = net.forward(X, mask)
            strat[i] = p[:, :len(g.nodes[i].actions)].astype(np.float64)
    v, _ = value_and_exploitability(g, strat)
    return prof["value"] - v


def summarize(net, groups, solves, label):
    rows = []
    for g in groups:
        m = group_metrics(net, g)
        rows.append({"stack": g["stack"], "profile": g["profile"], "node": g["node"], "mass": g["mass"], "actions": list(g["actions"]),
                     "maxPP": m["maxPP"], "handTV": m["handTV"], "target": m["target"], "pred": m["pred"]})
    keys = sorted({(r["stack"], r["profile"]) for r in rows})
    losses = []
    for stack, pid in keys:
        losses.append({"stack": stack, "profile": pid, "net": ev_loss(net, solves, stack, pid),
                       "gto": ev_loss(net, solves, stack, pid, "gto"), "engine": ev_loss(net, solves, stack, pid, "engine")})
    root = [r for r in rows if r["node"] == "root"]
    out = {"label": label,
           "root_maxPP_mean": float(np.mean([r["maxPP"] for r in root])), "root_maxPP_max": float(np.max([r["maxPP"] for r in root])),
           "root_handTV_mean": float(np.mean([r["handTV"] for r in root])),
           "ev_loss_bb_per_hand": {k: float(np.mean([l[k] for l in losses])) for k in ("net", "engine", "gto")},
           "exploit_captured": float(1 - np.mean([l["net"] for l in losses]) / np.mean([l["gto"] for l in losses])),
           "groups": rows, "losses": losses}
    return out


def main():
    t0 = time.time()
    OUT.mkdir(exist_ok=True)
    solves = pickle.load(open(ROOT / "data/solves.pkl", "rb"))
    prof = json.loads((ROOT / "data/profiles.json").read_text())
    train_ids = [p["id"] for p in prof["train"]][:30]
    val_ids = [p["id"] for p in prof["train"]][30:]
    test_ids = [p["id"] for p in prof["test"]]
    stacks = sorted(solves)
    base_stacks = [s for s in stacks if s != HOLDOUT_STACK]

    train_groups = build_groups(solves, train_ids, base_stacks)
    val_groups = build_groups(solves, val_ids, base_stacks)
    X, M, Y, w = stack_rows(train_groups, lambda g: g["mass"])
    print(f"train decisions {len(X)}, groups {len(train_groups)}", flush=True)

    rng = np.random.default_rng(20261028)
    net = Net(X.shape[-1], HIDDEN, rng)
    std = X[M].std(axis=0)
    net.scale = np.where(std > 1e-6, std, 1.0).astype(np.float32)

    best = {"score": np.inf}

    val_mass = sum(g["mass"] for g in val_groups)

    def val_check(step, n):
        score = float(sum(g["mass"] * group_metrics(n, g)["handTV"] for g in val_groups) / val_mass)
        root_tv = float(np.mean([group_metrics(n, g)["handTV"] for g in val_groups if g["node"] == "root"]))
        if score < best["score"]:
            best.update(score=score, step=step, net=n.copy())
        return {"step": step, "val_handTV": round(score, 4), "val_root_handTV": round(root_tv, 4)}

    events = train(net, X, M, Y, w, steps=40000, lr=3e-3, seed=1, checkpoint=val_check, every=2000)
    base_path = OUT / "model_base.json"
    base_path.write_text(
        json.dumps({**best["net"].to_json(), "selected_step": best["step"], "training_curve": events}),
        encoding="utf-8",
    )
    base = Net.from_file(base_path)
    print(f"base model: best val step {best['step']} ({time.time() - t0:.0f}s)", flush=True)

    results = {"splits": {"train_profiles": train_ids, "val_profiles": val_ids, "test_profiles": test_ids,
                          "base_stacks": base_stacks, "holdout_stack": HOLDOUT_STACK}}
    test_seen = build_groups(solves, test_ids, base_stacks)
    test_9 = build_groups(solves, test_ids, [HOLDOUT_STACK])
    results["base_test_seen_stacks"] = summarize(base, test_seen, solves, "base model, test profiles, trained stacks")
    results["base_test_9bb"] = summarize(base, test_9, solves, "base model, test profiles, 9 bb (never trained)")
    for k in ("base_test_seen_stacks", "base_test_9bb"):
        r = results[k]
        print(k, {x: (round(v, 4) if isinstance(v, float) else v) for x, v in r.items() if x not in ("groups", "losses")}, flush=True)
    (OUT / "results.json").write_text(json.dumps(results))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
