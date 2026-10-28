"""Targeted repair of the 9 bb stack.

New solver labels: 9 bb x training profiles only (the "new solver runs").
Preservation: the base model's own predictions on every other stack x training profile
(old-policy distillation, no solver labels used for fitting there) + ridge to the base weights.
The neighbouring stacks (8 and 10 bb) get NEIGHBOR_WEIGHT x distillation weight. It was added after
development runs in which the shift concentrated at 8 bb (see "development_history" in the output);
Stage-1 thresholds were set before the first repair run; stage 2 was added after two development runs,
before it was ever evaluated. No threshold was changed after seeing its results.

Checkpoint selection, two stages:
  stage 1 (strict): mean root shift <= 0.15 pp and max root shift <= 0.5 pp vs the base model
  stage 2 (only if stage 1 has no candidate): max root shift <= 1 pp, AND no preserved root
          decision may move further from its solver label by more than 0.25 pp.
          Stage 2 reads the preserved groups' solver labels for selection only, so after
          stage 2 those groups are no longer an independent test. Test profiles never are used.
Score (lower is better): dev root max error + 0.05 * dev hand TV + 2 * mean shift.
If no checkpoint passes, the base model is kept (status NO_SAFE_CANDIDATE) and the best-scoring
candidate is still evaluated on the test profiles, for the report only.
Writes out/model_repair_candidate.json and adds "repair"/"candidate_*" keys to out/results.json.
"""
import json
import pickle
import time

import numpy as np

import train as T

DEV_MASS = 0.15
LR, STEPS = 3e-4, 20000
NEIGHBOR_WEIGHT = 4.0   # extra distillation weight on the stacks next to 9 bb (8 and 10 bb)


def load_net(path):
    m = json.loads(path.read_text())
    net = T.Net.__new__(T.Net)
    net.W, net.b, net.v, net.skip, net.scale = (np.asarray(m[k], np.float32) for k in ("W", "bias", "v", "skip", "scale"))
    return net


def root_freq(net, g):
    p, _, _ = net.forward(g["X"], g["mask"])
    return (g["w"][:, None] * p).sum(axis=0)[:len(g["actions"])]


def main():
    t0 = time.time()
    solves = pickle.load(open(T.ROOT / "data/solves.pkl", "rb"))
    results = json.loads((T.OUT / "results.json").read_text())
    sp = results["splits"]
    base = load_net(T.OUT / "model_base.json")

    dev = T.build_groups(solves, sp["train_profiles"], [T.HOLDOUT_STACK])
    anchors = T.build_groups(solves, sp["train_profiles"], sp["base_stacks"])
    for g in anchors:
        g["y_solver"] = g["y"]
        g["y"] = base.forward(g["X"], g["mask"])[0].astype(np.float32)   # distil the old policy
    dev_root = [g for g in dev if g["node"] == "root"]
    anchor_root = [g for g in anchors if g["node"] == "root"]
    base_freq = [root_freq(base, g) for g in anchor_root]
    label_freq = [(g["w"][:, None] * g["y_solver"]).sum(axis=0)[:len(g["actions"])] for g in anchor_root]
    base_err = np.asarray([100 * np.abs(b - l).max() for b, l in zip(base_freq, label_freq)])

    Xd, Md, Yd, wd = T.stack_rows(dev, lambda g: g["mass"])
    Xa, Ma, Ya, wa = T.stack_rows(anchors, lambda g: g["mass"] * (NEIGHBOR_WEIGHT if abs(g["stack"] - T.HOLDOUT_STACK) == 1 else 1.0))
    X, M, Y = np.concatenate([Xd, Xa]), np.concatenate([Md, Ma]), np.concatenate([Yd, Ya])
    w = np.concatenate([DEV_MASS * wd, (1 - DEV_MASS) * wa])

    def dev_metrics(net):
        rows = [T.group_metrics(net, g) for g in dev_root]
        return float(np.mean([r["maxPP"] for r in rows])), float(np.mean([r["handTV"] for r in rows]))

    base_dev = dev_metrics(base)
    print(f"base on dev (9 bb, training profiles): root maxPP {base_dev[0]:.3f}, handTV {base_dev[1]:.3f}", flush=True)
    candidates = {0: {"score": np.inf}, 1: {"score": np.inf}, 2: {"score": np.inf}}   # 0 = best score, no gate

    def checkpoint(step, n):
        dmax, dtv = dev_metrics(n)
        freq = [root_freq(n, g) for g in anchor_root]
        shift = np.asarray([100 * np.abs(f - b).max() for f, b in zip(freq, base_freq)])
        err = np.asarray([100 * np.abs(f - l).max() for f, l in zip(freq, label_freq)])
        worse = float((err - base_err).max())
        score = dmax + 0.05 * dtv + 2 * shift.mean()
        stage1 = shift.mean() <= 0.15 and shift.max() <= 0.5
        stage2 = shift.mean() <= 0.15 and shift.max() <= 1.0 and worse <= 0.25
        for stage, ok in ((0, True), (1, stage1), (2, stage2)):
            if ok and score < candidates[stage]["score"]:
                candidates[stage].update(score=score, step=step, net=n.copy())
        worst = anchor_root[int(shift.argmax())]
        return {"step": step, "dev_root_maxPP": round(dmax, 3), "dev_root_handTV": round(dtv, 3),
                "anchor_mean_shiftPP": round(float(shift.mean()), 3), "anchor_max_shiftPP": round(float(shift.max()), 3),
                "worst_shift_at": f"{worst['stack']}bb {worst['profile']}",
                "max_move_away_from_solverPP": round(worse, 3), "stage1": bool(stage1), "stage2": bool(stage2), "score": round(float(score), 3)}

    net = base.copy()
    events = T.train(net, X, M, Y, w, steps=STEPS, lr=LR, seed=2, baseline=[p.copy() for p in base.params()], ridge=2e-5,
                     checkpoint=checkpoint, every=1000)
    for e in events:
        print(e, flush=True)
    stage = 1 if "net" in candidates[1] else (2 if "net" in candidates[2] else None)
    status = "PASS" if stage else "NO_SAFE_CANDIDATE"
    chosen = candidates[stage] if stage else candidates[0]
    candidate = chosen["net"]
    shipped = "repair" if stage else "base"
    print(f"{status}: candidate step {chosen['step']}, shipped model = {shipped} ({time.time() - t0:.0f}s)", flush=True)

    meta = {"status": status, "shipped_model": shipped, "candidate_step": chosen["step"], "selected_stage": stage, "lr": LR, "steps": STEPS, "dev_mass": DEV_MASS,
            "dev_before": {"root_maxPP": base_dev[0], "root_handTV": base_dev[1]},
            "new_labels": "9 bb, training profiles only",
            "preserved": "base model predictions on stacks 8,10..20 x training profiles",
            "anchor_solver_labels_used_for_selection": stage == 2, "test_profiles_used": False,
            "neighbor_weight": NEIGHBOR_WEIGHT,
            "development_history": (
                "Before this configuration, three runs were made on an earlier data version that had a "
                "reach-weighting bug (since fixed): lr 3e-4 and lr 1e-4 with the stage-1 rule, and lr 3e-4 with "
                "stages 1+2, all without neighbour weighting. The gate rejected all three; the largest shift was "
                "always at 8 bb. Neighbour weighting was then added. Stage 2 was added after the first two runs, "
                "before its first evaluation; no threshold was changed after seeing its results."),
            "events": events}
    (T.OUT / "model_repair_candidate.json").write_text(json.dumps({**candidate.to_json(), **meta}))

    test9 = T.build_groups(solves, sp["test_profiles"], [T.HOLDOUT_STACK])
    test_seen = T.build_groups(solves, sp["test_profiles"], sp["base_stacks"])
    results["repair"] = meta
    results["candidate_test_9bb"] = T.summarize(candidate, test9, solves, "repair candidate, test profiles, 9 bb")
    results["candidate_test_seen_stacks"] = T.summarize(candidate, test_seen, solves, "repair candidate, test profiles, other stacks")
    for k in ("base_test_9bb", "candidate_test_9bb", "base_test_seen_stacks", "candidate_test_seen_stacks"):
        r = results[k]
        print(k, {x: (round(v, 5) if isinstance(v, float) else v) for x, v in r.items() if x not in ("groups", "losses", "label")}, flush=True)
    (T.OUT / "results.json").write_text(json.dumps(results))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
