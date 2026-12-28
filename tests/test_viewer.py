import base64
import json
import re
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import export_viewer as EV


class TestViewer(unittest.TestCase):
    def test_quantize_roundtrip(self):
        arr = np.array([[0.0, 0.25, 0.75], [1.0, 0.0, 0.0]], dtype=np.float32)
        b64 = EV.enc(arr)
        raw = np.frombuffer(base64.b64decode(b64), dtype=np.uint8).reshape(arr.shape) / EV.Q
        self.assertTrue(np.allclose(raw, arr, atol=1.0 / EV.Q))

    def test_template_utf8_and_placeholder(self):
        tpl = (ROOT / "src/viewer_template.html").read_text(encoding="utf-8")
        self.assertIn("/*__DATA__*/null", tpl)

    def test_exported_viewer_has_only_test_profiles(self):
        vh = (ROOT / "viewer.html").read_text(encoding="utf-8")
        m = re.search(r"const D = (\{.*?\});\s*\nconst LABEL", vh, re.S)
        self.assertIsNotNone(m)
        D = json.loads(m.group(1))
        profs = json.loads((ROOT / "data/profiles.json").read_text(encoding="utf-8"))
        test_ids = {p["id"] for p in profs["test"]}
        train_ids = {p["id"] for p in profs["train"]}
        exported_ids = {p["id"] for p in D["profiles"]}
        self.assertEqual(exported_ids, test_ids)
        self.assertTrue(exported_ids.isdisjoint(train_ids))
        self.assertEqual(D["stacks"], list(range(8, 21)))


if __name__ == "__main__":
    unittest.main()
