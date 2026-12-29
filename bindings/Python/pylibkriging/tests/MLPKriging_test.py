"""Tests for MLPKriging Python binding.

Mirrors bindings/R/rlibkriging/tests/testthat/test-MLPKriging.R.
"""

import numpy as np
import pytest

import pylibkriging as lk


def f1d(x):
    x = np.asarray(x).ravel()
    return 1 - 0.5 * (np.sin(12 * x) / (1 + x) + 2 * np.cos(7 * x) * x ** 5 + 0.7)


def branin(x1, x2):
    a, b, cc = 1.0, 5.1 / (4 * np.pi ** 2), 5.0 / np.pi
    r, s, t = 6.0, 10.0, 1.0 / (8 * np.pi)
    return a * (x2 - b * x1 ** 2 + cc * x1 - r) ** 2 + s * (1 - t) * np.cos(x1) + s


def test_mlpkriging_1d_gauss():
    X = np.linspace(0.01, 0.99, 10).reshape(-1, 1)
    y = f1d(X)

    k = lk.MLPKriging(y, X,
                      hidden_dims=[16, 8], d_out=2,
                      activation="selu", kernel="gauss",
                      normalize=True,
                      parameters={"max_iter_adam": "300"})

    assert isinstance(k.summary(), str) and len(k.summary()) > 0

    mean, stdev, _, _, _ = k.predict(X, True, False, False)
    assert mean.shape[0] == 10
    assert np.all(np.isfinite(mean))

    x_pred = np.linspace(0.01, 0.99, 50).reshape(-1, 1)
    mean2, _, _, _, _ = k.predict(x_pred, True, False, False)
    rmse = float(np.sqrt(np.mean((mean2.ravel() - f1d(x_pred)) ** 2)))
    assert np.isfinite(rmse)

    assert k.kernel() == "gauss"
    assert k.activation() == "selu"
    assert list(k.hidden_dims()) == [16, 8]
    assert k.feature_dim() == 2
    assert k.sigma2() > 0
    assert np.isfinite(k.logLikelihood())


def test_mlpkriging_branin_matern():
    rng = np.random.default_rng(77)
    n = 20
    X = rng.uniform(0, 1, (n, 2))
    y = np.array([branin(X[i, 0] * 15 - 5, X[i, 1] * 15) for i in range(n)])

    k = lk.MLPKriging(y, X,
                      hidden_dims=[16, 8], d_out=2,
                      activation="selu", kernel="gauss",
                      normalize=True,
                      parameters={"max_iter_adam": "300"})

    X_test = rng.uniform(0, 1, (10, 2))
    mean, stdev, _, _, _ = k.predict(X_test, True, False, False)
    assert mean.shape[0] == 10
    assert np.all(np.isfinite(mean))
    assert np.all(np.isfinite(stdev))

    sims = k.simulate(20, 42, X_test)
    assert sims.shape == (10, 20)
    assert np.all(np.isfinite(sims))

    rng2 = np.random.default_rng(1234)
    X_new = rng2.uniform(0, 1, (3, 2))
    y_new = np.array([branin(X_new[i, 0] * 15 - 5, X_new[i, 1] * 15) for i in range(3)])
    k.update(y_new, X_new, refit=False)

    mean2, _, _, _, _ = k.predict(X_test, True, False, False)
    assert mean2.shape[0] == 10


def test_mlpkriging_predict_deriv():
    rng = np.random.default_rng(88)
    n = 20
    X = rng.uniform(0, 1, (n, 2))
    def f2(x1, x2):
        return np.sin(3 * x1) + np.cos(4 * x2) + 0.5 * x1 * x2
    y = np.array([f2(X[i, 0], X[i, 1]) for i in range(n)])

    k = lk.MLPKriging(y, X,
                      hidden_dims=[16, 8], d_out=2,
                      activation="selu", kernel="gauss",
                      parameters={"max_iter_adam": "100"})

    X_new = rng.uniform(0, 1, (5, 2))
    mean, stdev, cov, mean_deriv, stdev_deriv = k.predict(X_new, True, False, True)
    assert mean_deriv.shape == (5, 2)
    assert stdev_deriv.shape == (5, 2)
    assert np.all(np.isfinite(mean_deriv))
    assert np.all(np.isfinite(stdev_deriv))


def test_mlpkriging_loglikelihood_fun():
    X = np.linspace(0.01, 0.99, 10).reshape(-1, 1)
    y = f1d(X)

    k = lk.MLPKriging(y, X,
                      hidden_dims=[16, 8], d_out=2,
                      activation="selu", kernel="gauss",
                      parameters={"max_iter_adam": "200"})

    th = k.theta()
    ll_val = k.logLikelihood()
    assert np.isfinite(ll_val)

    ll, grad = k.logLikelihoodFun(th, return_grad=True)
    assert np.isfinite(ll)
    assert np.all(np.isfinite(grad))

    ll2, _ = k.logLikelihoodFun(th, return_grad=False)
    assert np.isfinite(ll2)


def test_mlpkriging_is_fitted():
    X = np.linspace(0.01, 0.99, 8).reshape(-1, 1)
    y = f1d(X)

    k = lk.MLPKriging(y, X,
                      hidden_dims=[16, 8], d_out=2,
                      activation="selu", kernel="gauss",
                      parameters={"max_iter_adam": "100"})

    assert k.is_fitted()


def test_mlpkriging_getters():
    X = np.linspace(0.01, 0.99, 8).reshape(-1, 1)
    y = f1d(X)

    k = lk.MLPKriging(y, X,
                      hidden_dims=[16, 8], d_out=2,
                      activation="selu", kernel="gauss",
                      parameters={"max_iter_adam": "100"})

    assert k.X().shape == (8, 1)
    assert k.y().shape[0] == 8
    th = k.theta()
    assert th.size > 0 and np.all(th > 0)
    assert k.sigma2() > 0


def test_mlpkriging_simulate_with_noise_variances():
    """with_noise holds observation-noise VARIANCES (as Kriging.simulate):
    at equal seed the latent draws are identical, the difference is the noise"""
    X = np.linspace(0.01, 0.99, 10).reshape(-1, 1)
    y = f1d(X)
    k = lk.MLPKriging(y, X, hidden_dims=[8], d_out=2, activation="tanh",
                      kernel="gauss", parameters={"max_iter_adam": "100"})
    Xn = np.array([[0.15], [0.45], [0.85]])
    var_n = np.array([0.02, 0.1, 0.3])

    # default call unchanged: no noise added (None == empty)
    s0 = k.simulate(5000, 7, Xn)
    assert s0.shape == (3, 5000)
    np.testing.assert_array_equal(k.simulate(5000, 7, Xn, False, None), s0)

    d = k.simulate(5000, 7, Xn, with_noise=var_n) - s0
    np.testing.assert_allclose(np.var(d, axis=1, ddof=1), var_n, rtol=0.15)
    d1 = k.simulate(5000, 8, Xn, with_noise=0.2) - k.simulate(5000, 8, Xn)
    np.testing.assert_allclose(np.var(d1, axis=1, ddof=1), 0.2, rtol=0.15)

    with pytest.raises(ValueError):
        k.simulate(10, 7, Xn, with_noise=-var_n)


def test_loglikelihood_is_the_objective_after_update():
    # #465: logLikelihood() == logLikelihoodFun(theta()) after update(refit=False)
    rng = np.random.default_rng(5)
    X = rng.random((30, 2))
    y = np.sin(6 * X[:, 0]) + X[:, 1]
    Xu = rng.random((4, 2))
    yu = np.sin(6 * Xu[:, 0]) + Xu[:, 1]
    k = lk.MLPKriging(y, X, hidden_dims=[6], d_out=2, activation="tanh", kernel="gauss")
    k.update(yu, Xu, refit=False)
    ll_fun, _ = k.logLikelihoodFun(k.theta(), return_grad=False)
    assert np.isclose(k.logLikelihood(), ll_fun, rtol=1e-6, atol=1e-8)


def test_fit_does_not_depend_on_an_earlier_simulate_seed():
    """The multistart starting points come from the seed of the fits (123 by
    default), not from the seed of the last simulate(): up to 1.2.2 a
    simulate(seed) run before changed the next fits (#471)."""
    rng = np.random.RandomState(0)
    X = 3 * rng.uniform(size=(20, 3))
    y = X[:, 0].astype(int).astype(float)

    def fit():
        k = lk.MLPKriging(y, X, hidden_dims=[8], d_out=2, activation="selu",
                          kernel="gauss", optim="BFGS4")
        return np.ravel(k.theta()), np.ravel(k.predict(X, False, False, False)[0])

    theta0, pred0 = fit()
    other = lk.Kriging(y, X, "gauss")
    for seed in (42, 0, 7):
        other.simulate(5, seed, X[:3])
        theta, pred = fit()
        np.testing.assert_array_equal(theta, theta0)
        np.testing.assert_array_equal(pred, pred0)


def test_explicit_theta_and_mlp_params():
    """theta and the network weights given in `parameters` are used as is with
    optim="none", in the constructor and in fit()."""
    X = np.column_stack([np.linspace(0.01, 0.99, 8), np.linspace(0.9, 0.1, 8)])
    y = np.sin(3 * X[:, 0]) + X[:, 1] ** 2
    k0 = lk.MLPKriging(y, X, [3], 2, "tanh", "gauss", "constant", False, "none", "LL")
    n_w = np.ravel(k0.mlp_params()).size
    w = np.array([((k * 7) % 11 - 5) / 10 for k in range(1, n_w + 1)])
    k = lk.MLPKriging(y, X, [3], 2, "tanh", "gauss", "constant", False, "none", "LL",
                      {"theta": np.array([0.3, 0.4]), "mlp_params": w})
    np.testing.assert_array_equal(np.ravel(k.theta()), [0.3, 0.4])
    np.testing.assert_array_equal(np.ravel(k.mlp_params()), w)
    k.fit(y, X, "constant", False, "none", "LL", {"theta": np.array([0.5, 0.6]), "mlp_params": -w})
    np.testing.assert_array_equal(np.ravel(k.theta()), [0.5, 0.6])
    np.testing.assert_array_equal(np.ravel(k.mlp_params()), -w)


def test_copy_is_the_same_model():
    """copy() keeps the fitted model as it is (no refit with default options)
    and is independent of the original."""
    X = np.column_stack([np.linspace(0.01, 0.99, 10), np.linspace(0.9, 0.1, 10)])
    X[3, 1] = 0.2
    y = np.sin(3 * X[:, 0]) + X[:, 1] ** 2
    Xn = np.array([[0.05, 0.95], [0.5, 0.5], [0.77, 0.21]])
    k = lk.MLPKriging([3], 2, "tanh", "gauss")
    k.fit(y, X, "linear", True, "Adam", "LL", {"max_iter_adam": "20"})
    c = k.copy()
    np.testing.assert_array_equal(np.ravel(c.theta()), np.ravel(k.theta()))
    np.testing.assert_array_equal(np.ravel(c.mlp_params()), np.ravel(k.mlp_params()))
    assert c.sigma2() == k.sigma2()
    assert (c.objective(), c.normalize(), c.regmodel()) == (k.objective(), k.normalize(), k.regmodel())
    for a, b in zip(k.predict(Xn, True, False, False)[:2], c.predict(Xn, True, False, False)[:2]):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(k.simulate(3, 7, Xn), c.simulate(3, 7, Xn))
    c.update(np.array([0.4]), np.array([[0.3, 0.3]]), False)
    assert np.ravel(c.y()).size == 11 and np.ravel(k.y()).size == 10
    assert not lk.MLPKriging([3], 2, "tanh", "gauss").copy().is_fitted()


def test_warp_params_key_refused():
    X = np.column_stack([np.linspace(0.01, 0.99, 8), np.linspace(0.9, 0.1, 8)])
    y = np.sin(3 * X[:, 0]) + X[:, 1] ** 2
    with pytest.raises(Exception, match="mlp_params"):
        lk.MLPKriging(y, X, [3], 2, "tanh", "gauss", "constant", False, "none", "LL",
                      {"warp_params": np.zeros(17)})
