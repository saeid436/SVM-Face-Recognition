import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from face_svm.dataset import load_orl
from face_svm.experiment import make_classifier, run_experiment, stratified_indices


DATA_DIR = Path(__file__).resolve().parents[1] / "ORL"


class ExperimentTests(unittest.TestCase):
    def test_missing_data_fails_explicitly(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(FileNotFoundError, "400 expected images"):
                load_orl(tmp)

    def test_stratified_split_is_disjoint_balanced_and_reproducible(self):
        labels = np.repeat(np.arange(1, 41), 10)
        train, test = stratified_indices(labels, 0.3, 42)
        train2, test2 = stratified_indices(labels, 0.3, 42)
        np.testing.assert_array_equal(train, train2)
        np.testing.assert_array_equal(test, test2)
        self.assertEqual(set(train) & set(test), set())
        self.assertEqual(len(set(train) | set(test)), 400)
        np.testing.assert_array_equal(np.unique(labels[train], return_counts=True)[1], np.full(40, 7))
        np.testing.assert_array_equal(np.unique(labels[test], return_counts=True)[1], np.full(40, 3))

    def test_invalid_classifier_parameter(self):
        with self.assertRaises(ValueError):
            make_classifier(c=0)

    def test_end_to_end_orl_experiment(self):
        x, y, paths = load_orl(DATA_DIR)
        self.assertEqual(x.shape, (400, 256))
        self.assertEqual(y.shape, (400,))
        self.assertEqual(len(set(paths)), 400)
        self.assertTrue(np.isfinite(x).all())

        with tempfile.TemporaryDirectory() as tmp:
            result = run_experiment(DATA_DIR, tmp, seed=42, cv_folds=5)
            self.assertEqual(result["dataset_summary"]["test_images"], 120)
            self.assertEqual(result["dataset_summary"]["train_images"], 280)
            self.assertEqual(len(result["training_cross_validation"]["accuracy_per_fold"]), 5)
            self.assertEqual(result["training_cross_validation"]["split"], "training subset only")
            accuracy = result["test_metrics"]["accuracy"]
            self.assertGreater(accuracy, 1 / 40)  # Above uniform random guessing.
            self.assertLessEqual(accuracy, 1)
            out = Path(tmp)
            self.assertEqual(json.loads((out / "metrics.json").read_text()), result)
            matrix = np.loadtxt(out / "confusion_matrix.csv", delimiter=",")
            self.assertEqual(matrix.shape, (40, 40))
            self.assertEqual(int(matrix.sum()), 120)
            self.assertEqual(int(np.trace(matrix)), result["test_metrics"]["correct_predictions"])
            self.assertTrue((out / "confusion_matrix.png").is_file())
            self.assertTrue((out / "predictions.csv").is_file())


if __name__ == "__main__":
    unittest.main()
