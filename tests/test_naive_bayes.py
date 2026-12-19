from __future__ import annotations

import unittest

from naive_bayes import GaussianNaiveBayes

class TestGaussianNaiveBayes(unittest.TestCase):
    def test_separates_two_clusters(self) -> None:
        features = [[1.0, 1.0], [1.2, 1.1], [0.9, 1.3], [8.0, 8.0], [8.4, 7.8], [7.9, 8.3]]
        labels = ["a", "a", "a", "b", "b", "b"]
        model = GaussianNaiveBayes().fit(features, labels)
        self.assertEqual(model.predict([[1.1, 1.0], [8.2, 8.1]]), ["a", "b"])

    def test_probabilities_are_normalised(self) -> None:
        model = GaussianNaiveBayes().fit([[0.0], [1.0], [10.0], [11.0]], ["x", "x", "y", "y"])
        probabilities = model.predict_proba([[0.3], [10.5]])
        for row in probabilities:
            self.assertEqual(set(row), {"x", "y"})
            self.assertAlmostEqual(sum(row.values()), 1.0)
        self.assertGreater(probabilities[0]["x"], 0.5)
        self.assertGreater(probabilities[1]["y"], 0.5)

    def test_single_class(self) -> None:
        model = GaussianNaiveBayes().fit([[1.0], [2.0]], ["only", "only"])
        self.assertEqual(model.predict([[99.0]]), ["only"])
        self.assertEqual(model.predict_proba([[99.0]])[0]["only"], 1.0)

    def test_validation(self) -> None:
        with self.assertRaises(RuntimeError):
            GaussianNaiveBayes().predict([[0.0]])
        with self.assertRaises(ValueError):
            GaussianNaiveBayes().fit([], [])
        with self.assertRaises(ValueError):
            GaussianNaiveBayes().fit([[0.0]], [])
        model = GaussianNaiveBayes().fit([[0.0]], ["a"])
        with self.assertRaises(ValueError):
            model.predict([[0.0, 1.0]])

if __name__ == '__main__':
    unittest.main()
