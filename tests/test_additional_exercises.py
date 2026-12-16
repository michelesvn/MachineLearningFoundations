import unittest

import numpy as np

from clustering.distances import silhouette_score
from clustering.kmeans import KMeans
from clustering.kmedoids import KMedoids
from neural_network.neural_network import NeuralNetwork


class ClusteringTests(unittest.TestCase):
    def setUp(self):
        self.X = np.array([[-5, -4], [-4, -5], [-4, -4], [4, 5], [5, 4], [4, 4]])

    def test_clusters(self):
        for model in (KMeans(2), KMedoids(2)):
            with self.subTest(model=type(model).__name__):
                model.fit(self.X)
                labels = model.predict(self.X)
                self.assertEqual(len(set(labels[:3])), 1)
                self.assertEqual(len(set(labels[3:])), 1)
                self.assertNotEqual(labels[0], labels[-1])
                self.assertGreater(silhouette_score(self.X, labels), 0.8)
                history = model.inertia_history if isinstance(model, KMeans) else model.cost_history
                self.assertTrue(np.all(np.diff(history) <= 1e-8))
                if isinstance(model, KMedoids):
                    self.assertTrue(all(any(np.array_equal(c, x) for x in self.X)
                                        for c in model.cluster_centers))

    def test_invalid_and_repeated_values(self):
        X = np.array([[0, 0], [0, 0], [1, 1], [1, 1]])
        for model_type in (KMeans, KMedoids):
            with self.assertRaises(ValueError):
                model_type(3).fit(X)
            self.assertEqual(len(set(model_type(2).fit(X).predict(X))), 2)

    def test_silhouette(self):
        X = np.array([[0.], [1.], [5.]])
        self.assertAlmostEqual(silhouette_score(X, [0, 0, 1]), (0.8 + 0.75) / 3)
        with self.assertRaises(ValueError):
            silhouette_score(X, [0, 0, 0])


class ClassificationNetworkTests(unittest.TestCase):
    def test_gradient(self):
        X = np.array([[0.2, 0.1], [1., 2.], [-1., 0.3]])
        y = np.array([0., 1., 0.])
        model = NeuralNetwork([2, 3, 1], task="classification", lmd=0.01)
        model.init_parameters()
        dw, db = model.backward_propagation(model.forward_propagation(X), y)
        for params, grads in ((model.w, dw), (model.b, db)):
            for layer in params:
                for index in np.ndindex(params[layer].shape):
                    params[layer][index] += 1e-6
                    plus = model.compute_cost(model.forward_propagation(X), y)
                    params[layer][index] -= 2e-6
                    minus = model.compute_cost(model.forward_propagation(X), y)
                    params[layer][index] += 1e-6
                    self.assertAlmostEqual(grads[layer][index], (plus - minus) / 2e-6, places=6)

    def test_prediction_shape(self):
        model = NeuralNetwork([2, 3, 1], task="classification")
        model.init_parameters()
        self.assertEqual(model.predict([[1, 2]]).shape, (1,))
        with self.assertRaises(ValueError):
            model.predict([1, 2])
        with self.assertRaises(ValueError):
            model.predict([[1, np.nan]])

    def test_training(self):
        X = np.linspace(-2, 2, 100).reshape(-1, 1)
        y = (X[:, 0] > 0).astype(int)
        model = NeuralNetwork([1, 5, 1], task="classification", n_steps=1000, learning_rate=0.1)
        train, val = model.fit(X[::2], y[::2], X[1::2], y[1::2])
        self.assertLess(train[-1], train[0])
        self.assertLess(val[-1], val[0])
        self.assertGreaterEqual((model.predict(X) == y).mean(), 0.95)
        self.assertTrue(np.isfinite(model.predict_proba(X)).all())
        with self.assertRaises(ValueError):
            model.fit(X, y + 1, X, y)


class AdditionalMetricsTests(unittest.TestCase):
    def test_roc_and_percentage_errors(self):
        from common.metrics import roc_curve, percentage_errors

        _, _, auc = roc_curve([0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8])
        self.assertAlmostEqual(auc, 1.0)
        _, _, ties = roc_curve([0, 1], [0.5, 0.5])
        self.assertAlmostEqual(ties, 0.5)
        errors = percentage_errors([0, 10, 20], [99, 12, 16])
        self.assertAlmostEqual(errors["mape"], 20.0)
        self.assertAlmostEqual(errors["mpe"], 0.0)


    def test_metric_inputs(self):
        from common.metrics import regression_metrics, confusion_matrix, percentage_errors
        self.assertEqual(regression_metrics([1, 2], [[1], [2]])["r2"], 1)
        self.assertTrue(np.isnan(regression_metrics([1, 1], [1, 1])["r2"]))
        for metric in (regression_metrics, confusion_matrix, percentage_errors):
            for y, pred in (([0, 1], [0]), ([], []), ([0, 1], [0, np.nan]),
                            ([[0, 1]], [[0, 1]])):
                with self.subTest(metric=metric.__name__, y=y, pred=pred):
                    with self.assertRaises(ValueError):
                        metric(y, pred)
        with self.assertRaises(ValueError):
            confusion_matrix([0, 1], [0, 2])
