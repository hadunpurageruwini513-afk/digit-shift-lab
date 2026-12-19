"""Synthetic checks. Run python -m unittest -v test_metrics."""
import json
import unittest

import numpy as np

import metrics as m


class Classification(unittest.TestCase):
    def test_reference(self):
        from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, log_loss
        rng = np.random.default_rng(43)
        y = rng.integers(9, size=75)
        p = rng.dirichlet(np.ones(10), size=len(y))
        scores = m.classification(y, p)
        self.assertEqual(scores, json.loads(json.dumps(scores, allow_nan=False)))
        pred = p.argmax(1)
        np.testing.assert_array_equal(scores["confusion_matrix"],
                                      confusion_matrix(y, pred, labels=range(10)))
        for average in ["macro", "weighted", None]:
            prec, rec, f, _ = precision_recall_fscore_support(
                y, pred, labels=range(10), average=average, zero_division=0)
            if average == "macro":
                np.testing.assert_allclose([scores[k] for k in ["precision", "recall", "macro_f1"]],
                                           [prec, rec, f])
            elif average:
                self.assertAlmostEqual(scores["weighted_f1"], f)
            else:
                np.testing.assert_allclose([r["f1"] for r in scores["per_class"]], f)
        self.assertAlmostEqual(scores["nll"], log_loss(y, p, labels=range(10)))
        self.assertAlmostEqual(scores["accuracy"], (pred == y).mean())

    def test_binned_cancellation_and_input_contract(self):
        p = np.zeros((2, 10))
        p[:, :2] = .5
        self.assertEqual(m.classification([0, 1], p)["ece"], 0.)
        labels = np.arange(10)
        one_hot = np.eye(10, dtype=bool)
        self.assertEqual(m.classification(labels, one_hot)["accuracy"], 1.)
        with self.assertRaises(ValueError):
            m.classification(labels.astype(bool), one_hot)
        for value in [np.inf, -np.inf, 1 - 1.01e-6]:
            with self.assertRaises(ValueError):
                m.classification([0], [[value] + [0]*9])
        q = 1 - .99e-6
        self.assertEqual(m.classification([0], [[q] + [0]*9])["confidence"], q)

        above = .5 + .99e-6
        self.assertEqual(m.classification([1], [[.5, above] + [0]*8])["confidence"], above)
        with self.assertRaises(ValueError):
            m.classification([1], [[.5, .5 + 1.01e-6] + [0]*8])

    def test_hand(self):
        y = np.array([0, 1, 2])
        p = np.zeros((3, 10))
        p[0, :2] = [.5, .5]
        p[1, 0] = 1
        p[2, :3] = [.2, .2, .6]
        res = m.classification(y, p)
        self.assertAlmostEqual(res["error_rate"], 1/3)
        self.assertAlmostEqual(res["brier"], (.5 + 2 + .24) / 3)
        self.assertAlmostEqual(res["nll"], -np.log(.5 * 1e-15 * .6) / 3)
        self.assertEqual(res["nll_clipped"], 1)
        self.assertAlmostEqual(res["ece"], (.5 + 1 + .4) / 3)
        self.assertEqual([i for i, b in enumerate(res["calibration"]) if b["count"]], [7, 9, 14])
        self.assertIsNone(res["calibration"][0]["confidence"])
        self.assertEqual(res["per_class"][1]["errors"], 1)
        self.assertEqual(res["per_class"][3]["recall"], 0.0)

    def test_invalid(self):
        for y, p in [([], []), ([0.2], np.eye(10)[:1]), ([10], np.eye(10)[:1]),
                     ([-1], np.eye(10)[:1]), ([1], [[1, 0]]), ([1], np.eye(10)),
                     ([1], np.full((1, 10), .11)), ([1], [[1, -.1, .1]+[0]*7]),
                     ([1], np.full((1, 10), np.nan)), ([[1]], np.eye(10)[:1])]:
            with self.assertRaises(ValueError):
                m.classification(y, p)


class Paired(unittest.TestCase):
    def test_sample_units(self):
        # Each sample contributes one column, shared by all five seeds.
        x = np.array([[1, 0], [0, .5], [0, .5], [0, .5], [0, .5]])
        y = np.zeros_like(x)
        r = m.paired(x, y, ids=(["A", "B"], ["A", "B"]), seeds=(range(5), range(5)))
        self.assertAlmostEqual(r["difference"], .3)
        np.testing.assert_allclose(r["seed_differences"], [.5, .25, .25, .25, .25])
        self.assertAlmostEqual(r["seed_sd"], np.sqrt(.05 / 4))
        # Resampling two whole IDs gives only 0.2, 0.3, or 0.4.
        np.testing.assert_allclose(r["ci95"], [.2, .4])
        np.testing.assert_allclose(m.paired(y, x)["ci95"], [-.4, -.2])
        self.assertEqual(r, json.loads(json.dumps(r, allow_nan=False)))
        self.assertTrue(r["ids_checked"] and r["seeds_checked"])
        self.assertEqual((r["n_samples"], r["n_seeds"]), (2, 5))
        self.assertEqual((r["bootstrap_unit"], r["bootstrap_draws"]), ("sample_id", 10_000))
        self.assertEqual(r["bootstrap_seed"], 20261215)

    def test_seed_variation_only(self):
        x = np.tile(np.arange(5)[:, None] / 4, (1, 11))
        r = m.paired(x, 1 - x)
        self.assertEqual(r["ci95"], [0., 0.])
        self.assertGreater(r["seed_sd"], 0.)
        self.assertFalse(r["ids_checked"])
        self.assertFalse(r["seeds_checked"])

    def test_full_column_reference(self):
        x, y = np.random.default_rng(9).random((2, 5, 7))
        r = m.paired(x, y)
        self.assertEqual(r, m.paired(x, y))
        from unittest.mock import patch
        with patch.object(m, "_MAX_INDEX_BLOCK", 7 * 19):
            self.assertEqual(m.paired(x, y), r)
        rng = np.random.Generator(np.random.PCG64(r["bootstrap_seed"]))
        ids = np.vstack([rng.integers(7, size=(min(256, 10_000 - j), 7))
                         for j in range(0, 10_000, 256)])
        reference = (x[:, ids] - y[:, ids]).mean(axis=(0, 2))
        np.testing.assert_allclose(r["ci95"], np.percentile(reference, [2.5, 97.5]))

    def test_invalid(self):
        x = np.zeros((5, 2))
        for bad in (np.zeros(10), x[:4], x[:, :1], x.T, x + np.nan, x + np.inf, x - 1, x + 1.1):
            with self.assertRaises(ValueError):
                m.paired(bad, bad)
        with self.assertRaises(ValueError):
            m.paired(x, x[:, :1])
        with self.assertRaises(ValueError):
            m.paired(x, np.zeros((5, 3)))
        for pair in [4, "12", ([1, 2],), ([1, 2], [True, 2]),
                     (["a", " "], ["a", " "]), ([1, "2"], [1, "2"]), ([1, 2], [2, 1]), ([1, 1], [1, 1]), ([0, 1], [0, "1"]),
                     ([1, 2], [1, None]), ([0], [0]), ([1, 2], [1, ""])]:
            with self.assertRaises(ValueError):
                m.paired(x, x, ids=pair)
        with self.assertRaises(ValueError):
            m.paired(x, x, seeds=(range(5), range(1, 6)))
        with self.assertRaises(ValueError):
            m.paired(x, x, seeds=([2]*5, [2]*5))


if __name__ == "__main__":
    unittest.main()
