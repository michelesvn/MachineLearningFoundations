import unittest

import numpy as np
import pandas as pd

from common.data import batches, create_folds, split_data
from common.gradient_descent import design_matrix
from common.metrics import classification_metrics, regression_metrics
from linear_regression.linear_regression import LinearRegression
from logistic_regression.logistic_regression import LogisticRegression
from neural_network.neural_network import NeuralNetwork
from preprocessing.preprocessing import Preprocessor, outlier_mask


class DataTests(unittest.TestCase):
    def test_batch_and_fold_coverage(self):
        chunks = list(batches(23, 8, np.random.default_rng(42)))
        self.assertEqual([len(c) for c in chunks], [8, 8, 7])
        np.testing.assert_array_equal(np.sort(np.concatenate(chunks)), np.arange(23))
        X = pd.DataFrame({"x": np.arange(23)})
        y = np.arange(23)
        validation = []
        for Xt, yt, Xv, yv in create_folds(X, y, 5):
            self.assertFalse(set(yt) & set(yv))
            self.assertEqual(len(Xt) + len(Xv), 23)
            validation.extend(yv)
        self.assertEqual(sorted(validation), list(y))
        partitions = split_data(X, y)
        self.assertEqual(sorted(np.concatenate([t for _, t in partitions])), list(y))

    def test_preprocessing(self):
        train = pd.DataFrame({"x": [1., 3., np.nan, 5.], "constant": [1.] * 4,
                              "cat": ["a", "b", "a", None]})
        validation = pd.DataFrame({"x": [100., np.nan], "constant": [1., 1.],
                                   "cat": ["unknown", None]})
        p = Preprocessor().fit(train)
        self.assertAlmostEqual(p.means["x"], 3.0)
        Xt, Xv = p.transform(train), p.transform(validation)
        self.assertEqual(Xt.shape[1], Xv.shape[1])
        np.testing.assert_allclose(Xt[:, 0].mean(), 0, atol=1e-10)
        np.testing.assert_allclose(Xt[:, 0].std(), 1, atol=1e-10)
        self.assertTrue(np.isfinite(Xv).all())
        self.assertGreater(Xv[0, 0], 10)
        self.assertEqual(Xv[0, -1], 0)
        self.assertAlmostEqual(p.means["x"], 3.0)

    def test_preprocessing_nullable_dtypes(self):
        train = pd.DataFrame({"x": pd.Series([1, 2, None], dtype="Int64"),
                              "cat": pd.Categorical([None, None, None])})
        X = Preprocessor().fit_transform(train)
        self.assertEqual(X.shape, (3, 2))
        self.assertTrue(np.isfinite(X).all())
        self.assertAlmostEqual(X[2, 0], 0)

    def test_iqr(self):
        X = pd.DataFrame({c: [0, 1, 2, 3, 4, 5, 6, 1000] for c in "abc"})
        np.testing.assert_array_equal(outlier_mask(X), [False] * 7 + [True])


class RegressionTests(unittest.TestCase):
    def test_linear_optimizers(self):
        X = np.linspace(-1, 1, 43).reshape(-1, 1)
        y = 2 * X[:, 0] + 3
        for method in ("fit_fullbatch", "fit_stoch", "fit_minibatch"):
            with self.subTest(method=method):
                model = LinearRegression(learning_rate=0.1, n_steps=300)
                train, val, theta = getattr(model, method)(X, y, X[:9], y[:9])
                self.assertEqual(theta.shape, (300, 2))
                self.assertLess(train[-1], train[0])
                self.assertLess(np.max(np.abs(model.predict(X) - y)), 0.001)
                np.testing.assert_allclose(theta[-1], model.theta)

    def test_logistic_optimizers(self):
        X = np.linspace(-2, 2, 43).reshape(-1, 1)
        y = (X[:, 0] > 0).astype(int)
        for method in ("fit_fullbatch", "fit_stoch", "fit_minibatch"):
            with self.subTest(method=method):
                model = LogisticRegression(learning_rate=0.1, n_steps=300)
                train, val, theta = getattr(model, method)(X, y, X[::3], y[::3])
                self.assertEqual(theta.shape, (300, 2))
                self.assertLess(train[-1], train[0])
                self.assertGreaterEqual(model.compute_performance(X, y)["accuracy"], 0.95)
                self.assertTrue(np.isfinite(val).all())
        np.testing.assert_allclose(model.sigmoid(np.array([-1000., 0, 1000.])),
                                   [0, 0.5, 1])

    def test_gradients(self):
        X = design_matrix(np.array([[0.5], [-0.2], [1.1]]))
        y = np.array([0., 1., 1.])
        for kind in (LinearRegression, LogisticRegression):
            model = kind(lmd=0.1)
            model.theta = np.array([0.3, -0.5])
            analytical = model.gradient(X, y)
            numerical = []
            for i in range(2):
                model.theta[i] += 1e-6
                plus = model.loss(X, y)
                model.theta[i] -= 2e-6
                minus = model.loss(X, y)
                model.theta[i] += 1e-6
                numerical.append((plus - minus) / 2e-6)
            np.testing.assert_allclose(analytical, numerical, atol=1e-7)

    def test_metrics_and_zero_denominators(self):
        self.assertEqual(regression_metrics(np.array([1., 2.]), [1., 2.])["r2"], 1)
        self.assertEqual(classification_metrics([0, 0], [0, 0]),
                         {"accuracy": 1.0, "precision": 0.0, "recall": 0.0, "fpr": 0.0})


class NeuralNetworkTests(unittest.TestCase):
    def test_backpropagation(self):
        X = np.array([[0.2, 0.1], [1., 2.], [-1., 0.3]])
        y = np.array([0.2, 0.8, -0.1])
        model = NeuralNetwork([2, 3, 2, 1], lmd=0.01)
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

    def test_training(self):
        X = np.linspace(-1, 1, 70).reshape(-1, 1)
        y = X[:, 0] * 2
        model = NeuralNetwork([1, 8, 1], n_steps=1000, learning_rate=0.1)
        train, val = model.fit(X[::2], y[::2], X[1::2], y[1::2])
        self.assertLess(train[-1], train[0] * 0.05)
        self.assertLess(val[-1], val[0] * 0.05)
        self.assertEqual(model.predict(X).shape, (70,))


if __name__ == "__main__":
    unittest.main()
