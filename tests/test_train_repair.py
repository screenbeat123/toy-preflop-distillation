import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import repair as R
import train as T


class TestTrainAndRepair(unittest.TestCase):
    def test_net_forward_masking(self):
        rng = np.random.default_rng(0)
        net = T.Net(35, 16, rng)
        X = rng.standard_normal((6, 4, 35)).astype(np.float32)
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
        self.assertEqual(flat.shape, (24, 35))
        self.assertTrue(np.allclose(p.sum(axis=1), 1.0, atol=1e-6))
        self.assertTrue(np.all(p[~M] == 0.0))

    def test_net_gradients_finite_difference(self):
        rng = np.random.default_rng(7)
        n_in, hidden = 12, 6
        net = T.Net(n_in, hidden, rng)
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
        grads = [fl.T @ dh, dh.sum(axis=0), h.T @ dz, fl.T @ dz]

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

    def test_net_json_roundtrip(self):
        rng = np.random.default_rng(1)
        net = T.Net(35, T.HIDDEN, rng)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "m.json"
            path.write_text(json.dumps(net.to_json()), encoding="utf-8")
            loaded = R.load_net(path)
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
