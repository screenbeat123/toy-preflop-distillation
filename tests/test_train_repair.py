import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from game import BB_NODES, SB_NODES, Game, Solver, node_action_values, one_pass_engine
from population import NAMED_PROFILES, locks_for
import repair as R
import train as T


class TestTrainAndRepair(unittest.TestCase):
    def test_net_forward_masking(self):
        rng = np.random.default_rng(0)
        net = T.Net(T.N_FEATURES, 16, rng, n_skip=T.N_SKIP)
        X = rng.standard_normal((6, 4, T.N_FEATURES)).astype(np.float32)
        M = np.array([
            [True, True, True, True],
            [True, True, True, False],
            [True, True, False, False],
            [True, True, True, True],
            [True, True, True, False],
            [True, True, False, False],
        ])
        p, h, flat = net.forward(X, M)
        self.assertEqual(p.shape, (6, 4))
        self.assertEqual(h.shape, (24, 16))
        self.assertEqual(flat.shape, (24, T.N_FEATURES))
        self.assertTrue(np.allclose(p.sum(axis=1), 1.0, atol=1e-6))
        self.assertTrue(np.all(p[~M] == 0.0))

    def test_net_gradients_finite_difference(self):
        rng = np.random.default_rng(7)
        n_in, hidden, n_skip = 12, 6, 5
        net = T.Net(n_in, hidden, rng, n_skip=n_skip)
        net.W = net.W.astype(np.float64)
        net.b = net.b.astype(np.float64)
        net.v = net.v.astype(np.float64)
        net.skip = net.skip.astype(np.float64)
        net.scale = rng.uniform(0.5, 2.0, size=n_in)

        X = rng.standard_normal((6, 4, n_in))
        M = np.array([
            [True, True, True, True],
            [True, True, True, False],
            [True, True, False, False],
            [True, True, True, True],
            [True, True, True, False],
            [True, True, False, False],
        ])
        Y = rng.uniform(0.1, 1.0, size=(6, 4)) * M
        Y /= Y.sum(axis=1, keepdims=True)

        def loss_fn():
            p, _, _ = net.forward(X, M)
            return -np.sum(Y * np.log(np.where(M, p, 1.0))) / len(X)

        p, h, fl = net.forward(X, M)
        dz = ((p - Y) / len(X)).reshape(-1)
        dh = dz[:, None] * net.v[None, :] * (1.0 - h * h)
        grads = [fl.T @ dh, dh.sum(axis=0), h.T @ dz, fl[:, :n_skip].T @ dz]

        eps = 1e-6
        for param, g_ana in zip(net.params(), grads):
            g_num = np.zeros_like(param)
            it = np.nditer(param, flags=["multi_index"])
            while not it.finished:
                ix = it.multi_index
                old = param[ix]
                param[ix] = old + eps
                l1 = loss_fn()
                param[ix] = old - eps
                l2 = loss_fn()
                param[ix] = old
                g_num[ix] = (l1 - l2) / (2 * eps)
                it.iternext()
            self.assertLess(float(np.abs(g_ana - g_num).max()), 1e-7)

    def test_feature_partition_and_skip_stability(self):
        g = Game(10, T.E, T.P)
        gto = Solver(g).solve(200)
        locks, stats = locks_for(g, gto, NAMED_PROFILES["jam_happy"], T.STRENGTH)
        eng = one_pass_engine(g, gto, locks)
        gto_nav = node_action_values(g, gto)
        eng_nav = node_action_values(g, eng)
        pack = lambda strat, nav: {
            n: {
                "strategy": strat[g.index[n]],
                "ev": nav[g.index[n]]["ev"],
                "actions": g.nodes[g.index[n]].actions,
                "sb_in": g.nodes[g.index[n]].sb_in,
                "bb_in": g.nodes[g.index[n]].bb_in,
            }
            for n in SB_NODES + BB_NODES
        }
        gto_p, eng_p = pack(gto, gto_nav), pack(eng, eng_nav)
        X, M = T.node_features(10, "root", gto_p, eng_p, stats, locks["bb_vs_jam"][:, 1], locks["bb_vs_2bb"][:, 2])
        self.assertEqual(X.shape, (169, 4, T.N_FEATURES))
        # State columns [N_SKIP:] are identical across all legal actions for each hand.
        self.assertEqual(float(np.ptp(X[:, :, T.N_SKIP:], axis=1).max()), 0.0)

        Y = gto[0].astype(np.float32)
        rng = np.random.default_rng(42)
        net = T.Net(T.N_FEATURES, 16, rng, n_skip=T.N_SKIP)
        std = X[M].std(axis=0)
        net.scale = np.where(std > 1e-6, std, 1.0).astype(np.float32)
        w = np.full(len(X), 1.0 / len(X))
        T.train(net, X, M, Y, w, steps=300, lr=3e-3, seed=1)
        self.assertEqual(net.skip.shape, (T.N_SKIP,))
        flat = (X / net.scale).reshape(-1, T.N_FEATURES)
        raw_logits = (np.tanh(flat @ net.W + net.b) @ net.v + flat[:, :T.N_SKIP] @ net.skip).reshape(M.shape)
        self.assertLess(float(np.abs(raw_logits).max()), 50.0)

    def test_net_json_roundtrip(self):
        rng = np.random.default_rng(1)
        net = T.Net(T.N_FEATURES, T.HIDDEN, rng, n_skip=T.N_SKIP)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "m.json"
            path.write_text(json.dumps(net.to_json()), encoding="utf-8")
            loaded = R.load_net(path)
        self.assertEqual(loaded.skip.shape, (T.N_SKIP,))
        self.assertTrue(np.allclose(loaded.W, net.W, atol=1e-6))
        self.assertTrue(np.allclose(loaded.b, net.b, atol=1e-6))
        self.assertTrue(np.allclose(loaded.v, net.v, atol=1e-6))
        self.assertTrue(np.allclose(loaded.skip, net.skip, atol=1e-6))
        self.assertTrue(np.allclose(loaded.scale, net.scale, atol=1e-6))

    def test_results_split_isolation(self):
        res = json.loads((ROOT / "out/results.json").read_text(encoding="utf-8"))
        sp = res["splits"]
        tr, va, te = set(sp["train_profiles"]), set(sp["val_profiles"]), set(sp["test_profiles"])
        self.assertTrue(tr.isdisjoint(va))
        self.assertTrue(tr.isdisjoint(te))
        self.assertTrue(va.isdisjoint(te))
        self.assertNotIn(sp["holdout_stack"], sp["base_stacks"])


if __name__ == "__main__":
    unittest.main()
