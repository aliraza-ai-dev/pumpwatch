import unittest
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from api import app
from pipeline import prepare, split, FEATURES, metrics
from collect import ROOT

df = prepare(pd.read_csv(ROOT / "data/cycles.csv"))
client = TestClient(app)
case = df.set_index("cycle").loc[1716, FEATURES].to_dict()


class Checks(unittest.TestCase):
    def test_split(self):
        groups = split(df)
        self.assertEqual([len(g) for g in groups], [732, 732, 741])
        self.assertEqual(len(set.union(*(set(g.cycle) for g in groups))), 2205)

    def test_labels(self):
        self.assertFalse(set(FEATURES) & {"cycle", "leak", "grade", "cooler"})
        self.assertEqual(df.groupby("grade").leak.first().tolist(), [0, 1, 1])

    def test_dirty(self):
        with self.assertRaises(ValueError):
            prepare(pd.concat([df, df.head(1)]))

    def test_review(self):
        self.assertAlmostEqual(metrics([0, 1, 1], [0, 1, 0])["recall"], .5)
        self.assertEqual(client.get("/").status_code, 200)

    def test_example(self):
        result = client.post("/score", json=case).json()
        self.assertAlmostEqual(result["score"], .09349, places=4)
        self.assertFalse(result["flag"])

    def test_reject(self):
        for change in [dict(grade=1), dict(flow_sd=-1)]:
            self.assertEqual(client.post("/score", json=case | change).status_code, 422)

    def test_replay(self):
        from api import load
        model, t = load()
        data = pd.read_csv(ROOT / "results/holdout.csv")
        scores = model.predict_proba(data[FEATURES])[:, 1]
        np.testing.assert_allclose(scores, data.score)
        np.testing.assert_array_equal(scores >= t, data.flag)
