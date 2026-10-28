"""Build viewer.html: a single self-contained page with every test profile x stack x hero node.

Only test profiles are exported (never used for fitting or checkpoint selection).
Mixes are quantised to 1/250 and base64-encoded.
"""
import base64
import json
import pickle
from pathlib import Path

import numpy as np

import train as T
from game import SB_NODES
from repair import load_net

ROOT = Path(__file__).resolve().parents[1]
Q = 250


def enc(arr):
    return base64.b64encode(np.clip(np.rint(np.asarray(arr) * Q), 0, Q).astype(np.uint8).tobytes()).decode()


def main():
    solves = pickle.load(open(ROOT / "data/solves.pkl", "rb"))
    results = json.loads((ROOT / "out/results.json").read_text())
    profiles = json.loads((ROOT / "data/profiles.json").read_text())["test"]
    base = load_net(ROOT / "out/model_base.json")
    cand = load_net(ROOT / "out/model_repair_candidate.json")
    losses = {(l["stack"], l["profile"]): l for k in ("base_test_seen_stacks", "base_test_9bb") for l in results[k]["losses"]}
    cand_losses = {(l["stack"], l["profile"]): l for l in results["candidate_test_9bb"]["losses"]}

    data = {"names": T.NAMES, "stacks": sorted(solves), "holdout": T.HOLDOUT_STACK, "nodes": list(SB_NODES), "q": Q,
            "profiles": profiles, "mix": {}, "meta": {}}
    for stack in data["stacks"]:
        s = solves[stack]
        for prof in profiles:
            pid = prof["id"]
            p = s["profiles"][pid]
            call_bb = p["solve"]["bb_vs_jam"]["strategy"][:, 1].astype(np.float64)
            jam_bb = p["solve"]["bb_vs_2bb"]["strategy"][:, 2].astype(np.float64)
            node_meta = {}
            for node in SB_NODES:
                nA = len(p["solve"][node]["actions"])
                X, mask = T.node_features(stack, node, s["gto"], p["engine"], p["stats"], call_bb, jam_bb)
                net = base.forward(X, mask)[0][:, :nA]
                sol = p["solve"][node]["strategy"]
                gto = s["gto"][node]["strategy"]
                r_sb = p["solve"][node]["r_sb"].astype(np.float64)
                r_bb = p["solve"][node]["r_bb"].astype(np.float64)
                q = r_sb * (T.P @ r_bb)
                key = f"{stack}|{pid}|{node}"
                data["mix"][key + "|solver"] = enc(sol)
                data["mix"][key + "|net"] = enc(net)
                data["mix"][key + "|gto"] = enc(gto)
                data["mix"][key + "|reach"] = enc(r_sb)
                agg = lambda m: (((q[:, None] * m).sum(axis=0) / q.sum()) if q.sum() > 0 else np.zeros(nA)).round(4).tolist()
                entry = {"actions": list(p["solve"][node]["actions"]), "mass": float(q.sum() / T.P.sum()),
                         "solver": agg(sol), "net": agg(net), "gto": agg(gto)}
                if stack == T.HOLDOUT_STACK:
                    c = cand.forward(X, mask)[0][:, :nA]
                    data["mix"][key + "|cand"] = enc(c)
                    entry["cand"] = agg(c)
                node_meta[node] = entry
            loss = losses[(stack, pid)]
            meta = {"stats": p["stats"], "value_solver": p["value"], "loss_net": loss["net"], "loss_engine": loss["engine"],
                    "loss_gto": loss["gto"], "nodes": node_meta}
            if stack == T.HOLDOUT_STACK:
                meta["loss_cand"] = cand_losses[(stack, pid)]["net"]
            data["meta"][f"{stack}|{pid}"] = meta

    data["summary"] = {k: {x: results[k][x] for x in ("root_maxPP_mean", "root_maxPP_max", "root_handTV_mean", "ev_loss_bb_per_hand", "exploit_captured")}
                       for k in ("base_test_seen_stacks", "base_test_9bb", "candidate_test_9bb")}
    data["repair"] = {k: results["repair"][k] for k in ("status", "shipped_model", "candidate_step")}
    template = (ROOT / "src/viewer_template.html").read_text()
    html = template.replace("/*__DATA__*/null", json.dumps(data, separators=(",", ":")))
    (ROOT / "viewer.html").write_text(html)
    print(f"viewer.html: {len(html) / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
