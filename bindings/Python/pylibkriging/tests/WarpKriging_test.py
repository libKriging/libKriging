"""Tests for WarpKriging Python binding.

Mirrors bindings/R/rlibkriging/tests/testthat/test-WarpKriging.R.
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


def _as_col(x):
    return np.asarray(x, dtype=np.float64).reshape(-1, 1)


def test_kumaraswamy_1d():
    X = _as_col(np.linspace(0.01, 0.99, 8))
    y = f1d(X)

    k = lk.WarpKriging(y, X, ["kumaraswamy"], "gauss",
                       parameters={"max_iter_adam": "200"})
    assert isinstance(k.summary(), str) and len(k.summary()) > 0

    mean, stdev, _, _, _ = k.predict(X, True, False, False)
    assert mean.shape[0] == 8
    assert np.all(np.isfinite(mean))

    x_pred = _as_col(np.linspace(0.01, 0.99, 50))
    mean2, _, _, _, _ = k.predict(x_pred, True, False, False)
    rmse = float(np.sqrt(np.mean((mean2.ravel() - f1d(x_pred)) ** 2)))
    assert np.isfinite(rmse)


def test_categorical_embedding():
    mu = np.array([1.0, 5.0, 3.0])
    rng = np.random.default_rng(42)
    n = 15
    levels = np.tile([0, 1, 2], int(np.ceil(n / 3)))[:n]
    X = _as_col(levels.astype(float))
    y = mu[levels] + rng.normal(scale=0.1, size=n)

    k = lk.WarpKriging(y, X, ["categorical(3,2)"], "gauss",
                       parameters={"max_iter_adam": "200"})

    X_test = _as_col([0.0, 1.0, 2.0])
    mean, _, _, _, _ = k.predict(X_test, True, False, False)
    assert mean.shape[0] == 3
    assert np.all(np.isfinite(mean))


def test_mixed_continuous_categorical():
    offset = np.array([1.0, 2.0, 0.5])
    rng = np.random.default_rng(99)
    n = 30
    x1 = rng.uniform(0, 1, n)
    x2 = np.tile([0, 1, 2], int(np.ceil(n / 3)))[:n]
    X = np.column_stack([x1, x2.astype(float)])
    y = np.sin(2 * np.pi * x1) * offset[x2]

    k = lk.WarpKriging(y, X, ["kumaraswamy", "categorical(3,2)"], "matern5_2",
                       parameters={"max_iter_adam": "300"})

    xc = np.linspace(0.01, 0.99, 20)
    for cat_idx in range(3):
        X_test = np.column_stack([xc, np.full(20, float(cat_idx))])
        mean, _, _, _, _ = k.predict(X_test, True, False, False)
        assert mean.shape[0] == 20
        assert np.all(np.isfinite(mean))


def test_ordinal():
    L = 5
    rng = np.random.default_rng(7)
    n = 20
    levels = np.tile(np.arange(L), int(np.ceil(n / L)))[:n]
    X = _as_col(levels.astype(float))
    y = levels ** 2 + rng.normal(scale=0.1, size=n)

    k = lk.WarpKriging(y, X, ["ordinal(5)"], "gauss",
                       parameters={"max_iter_adam": "200"})

    X_test = _as_col(np.arange(L, dtype=float))
    mean, _, _, _, _ = k.predict(X_test, True, False, False)
    assert mean.shape[0] == L
    assert np.all(np.isfinite(mean))


def test_neural_mono():
    X = _as_col(np.linspace(0.01, 0.99, 10))
    y = f1d(X)

    k = lk.WarpKriging(y, X, ["neural_mono(8)"], "gauss",
                       parameters={"max_iter_adam": "200"})

    mean, _, _, _, _ = k.predict(X, True, False, False)
    assert np.all(np.isfinite(mean))


def test_mlp_warping_1d():
    X = _as_col(np.linspace(0.01, 0.99, 10))
    y = f1d(X)

    k = lk.WarpKriging(y, X, ["mlp(16:8,3,selu)"], "gauss",
                       parameters={"max_iter_adam": "300"})

    x_pred = _as_col(np.linspace(0.01, 0.99, 50))
    mean, _, _, _, _ = k.predict(x_pred, True, False, False)
    rmse = float(np.sqrt(np.mean((mean.ravel() - f1d(x_pred)) ** 2)))
    assert np.isfinite(rmse)


def test_mlp_plus_categorical_mixed():
    offset = np.array([1.0, 2.0, 0.5])
    rng = np.random.default_rng(99)
    n = 30
    x1 = rng.uniform(0, 1, n)
    x2 = np.tile([0, 1, 2], int(np.ceil(n / 3)))[:n]
    X = np.column_stack([x1, x2.astype(float)])
    y = np.sin(2 * np.pi * x1) * offset[x2]

    k = lk.WarpKriging(y, X,
                       ["mlp(16:8,2,tanh)", "categorical(3,2)"],
                       "matern5_2",
                       parameters={"max_iter_adam": "300"})

    xc = np.linspace(0.01, 0.99, 20)
    for cat_idx in range(3):
        X_test = np.column_stack([xc, np.full(20, float(cat_idx))])
        mean, _, _, _, _ = k.predict(X_test, True, False, False)
        assert mean.shape[0] == 20
        assert np.all(np.isfinite(mean))


def test_simulate_mixed():
    rng = np.random.default_rng(42)
    n = 20
    x1 = rng.uniform(0, 1, n)
    x2 = np.tile([0, 1], int(np.ceil(n / 2)))[:n]
    X = np.column_stack([x1, x2.astype(float)])
    y = np.sin(2 * np.pi * x1) * np.array([1.0, 3.0])[x2]

    k = lk.WarpKriging(y, X, ["affine", "categorical(2,2)"], "gauss",
                       parameters={"max_iter_adam": "200"})

    X_sim = np.column_stack([np.linspace(0.1, 0.9, 10), np.zeros(10)])
    sims = k.simulate(30, 123, X_sim)
    assert sims.shape == (10, 30)
    assert np.all(np.isfinite(sims))


def test_update():
    X0 = np.array([[0.1, 0.0], [0.5, 1.0], [0.9, 0.0]])
    y0 = np.array([1.0, 3.0, 0.5])

    k = lk.WarpKriging(y0, X0, ["none", "categorical(2,1)"], "gauss",
                       parameters={"max_iter_adam": "100"})

    X_new = np.array([[0.3, 1.0], [0.7, 0.0]])
    k.update(np.array([2.0, 1.5]), X_new)

    mean, _, _, _, _ = k.predict(X0, True, False, False)
    assert np.all(np.isfinite(mean))


def test_branin_2d_mlp():
    rng = np.random.default_rng(77)
    n = 25
    X = rng.uniform(0, 1, (n, 2))
    y = np.array([branin(X[i, 0] * 15 - 5, X[i, 1] * 15) for i in range(n)])

    k = lk.WarpKriging(y, X,
                       ["mlp(16:8,2,selu)", "mlp(16:8,2,selu)"],
                       "matern5_2",
                       normalize=True,
                       parameters={"max_iter_adam": "300"})

    rng2 = np.random.default_rng(88)
    X_test = rng2.uniform(0, 1, (15, 2))
    mean, stdev, _, _, _ = k.predict(X_test, True, False, False)
    assert mean.shape[0] == 15
    assert np.all(np.isfinite(stdev))

    sims = k.simulate(20, 42, X_test)
    assert sims.shape == (15, 20)


def test_none_vs_kumaraswamy_vs_mlp():
    X = _as_col(np.linspace(0.01, 0.99, 12))
    y = f1d(X)
    xp = _as_col(np.linspace(0.01, 0.99, 50))
    ytrue = f1d(xp)

    k_none = lk.WarpKriging(y, X, ["none"], "gauss",
                            parameters={"max_iter_adam": "200"})
    k_kuma = lk.WarpKriging(y, X, ["kumaraswamy"], "gauss",
                            parameters={"max_iter_adam": "200"})
    k_mlp = lk.WarpKriging(y, X, ["mlp(16:8,2,selu)"], "gauss",
                           parameters={"max_iter_adam": "300"})

    def rmse(model):
        mean, _, _, _, _ = model.predict(xp, True, False, False)
        return float(np.sqrt(np.mean((mean.ravel() - ytrue) ** 2)))

    for m in (k_none, k_kuma, k_mlp):
        assert np.isfinite(rmse(m))
        assert np.isfinite(m.logLikelihood())


def test_loglikelihood_fun_gradient():
    X = _as_col(np.linspace(0.01, 0.99, 8))
    y = f1d(X)

    k = lk.WarpKriging(y, X, ["affine"], "gauss", optim="none")

    # Evaluate at a fixed benign theta (not the optimum) so FD is well-conditioned.
    th = np.full_like(k.theta(), 0.3)
    ll, grad = k.logLikelihoodFun(th, return_grad=True)
    assert np.isfinite(ll)
    assert np.all(np.isfinite(grad))

    h = 1e-5
    grad_num = np.zeros_like(th)
    for i in range(th.shape[0]):
        tp = th.copy()
        tm = th.copy()
        tp[i] += h
        tm[i] -= h
        ll_p, _ = k.logLikelihoodFun(tp, return_grad=False)
        ll_m, _ = k.logLikelihoodFun(tm, return_grad=False)
        grad_num[i] = (ll_p - ll_m) / (2 * h)

    rel = float(np.linalg.norm(grad.ravel() - grad_num.ravel())
                / (np.linalg.norm(grad_num) + 1e-12))
    assert rel < 1e-4


def test_accessors_summary():
    X = _as_col(np.linspace(0.01, 0.99, 6))
    y = f1d(X)

    k = lk.WarpKriging(y, X, ["boxcox"], "matern3_2",
                       parameters={"max_iter_adam": "100"})

    s = k.summary()
    assert isinstance(s, str) and len(s) > 0

    th = k.theta()
    assert th.size > 0
    assert np.all(th > 0)

    assert k.sigma2() > 0
    assert k.kernel() == "matern3_2"
    assert np.isfinite(k.logLikelihood())
    assert k.warping() == ["boxcox"]
    assert k.is_fitted()


def test_predict_with_deriv():
    X = _as_col(np.linspace(0.01, 0.99, 8))
    y = f1d(X)

    k = lk.WarpKriging(y, X, ["affine"], "gauss",
                       parameters={"max_iter_adam": "100"})

    X_new = _as_col(np.linspace(0.1, 0.9, 5))
    mean, stdev, _, mean_deriv, stdev_deriv = k.predict(X_new, True, False, True)
    assert mean_deriv.shape == (5, 1)
    assert stdev_deriv.shape == (5, 1)
    assert np.all(np.isfinite(mean_deriv))
    assert np.all(np.isfinite(stdev_deriv))


def test_getters():
    X = _as_col(np.linspace(0.01, 0.99, 8))
    y = f1d(X)

    k = lk.WarpKriging(y, X, ["affine"], "gauss",
                       parameters={"max_iter_adam": "100"})

    assert k.X().shape == (8, 1)
    assert k.y().shape[0] == 8
    th = k.theta()
    assert th.size > 0 and np.all(th > 0)
    assert k.sigma2() > 0
    assert k.feature_dim() > 0


def test_copy():
    X = _as_col(np.linspace(0.01, 0.99, 8))
    y = f1d(X)

    k = lk.WarpKriging(y, X, ["affine"], "gauss",
                       parameters={"max_iter_adam": "100"})

    k2 = k.copy()
    assert k2.is_fitted()
    assert k2.kernel() == k.kernel()
    assert k2.warping() == k.warping()

    X_test = _as_col(np.linspace(0.1, 0.9, 5))
    mean2, _, _, _, _ = k2.predict(X_test, True, False, False)
    assert np.all(np.isfinite(mean2))


# ---------------------------------------------------------------------------
#  New binding surface: accessors, covMat, warping recycling, numeric
#  parameter seeds, optim="none", per-obs noise and noise_u on update.
# ---------------------------------------------------------------------------
def test_config_accessors():
    X = _as_col(np.linspace(0.01, 0.99, 8))
    y = f1d(X)
    k = lk.WarpKriging(y, X, ["kumaraswamy"], "gauss",
                       parameters={"max_iter_adam": "80"})
    assert k.optim() == "BFGS"
    assert k.objective() == "LL"
    assert np.asarray(k.noise()).size == 0
    wp = np.asarray(k.warp_params())
    assert wp.size > 0 and np.all(np.isfinite(wp))


def test_covmat_symmetric_psd():
    X = _as_col(np.linspace(0.01, 0.99, 8))
    y = f1d(X)
    k = lk.WarpKriging(y, X, ["affine"], "matern3_2",
                       parameters={"max_iter_adam": "80"})
    A = _as_col(np.linspace(0.1, 0.9, 5))
    C = np.asarray(k.covMat(A, A))
    assert C.shape == (5, 5)
    assert np.allclose(C, C.T)
    assert np.allclose(np.diag(C), k.sigma2(), rtol=1e-5)


def test_single_warping_spec_is_recycled():
    rng = np.random.default_rng(1)
    X = rng.random((10, 3))
    y = (X ** 2).sum(axis=1)
    k = lk.WarpKriging(y, X, ["affine"], "gauss",
                       parameters={"max_iter_adam": "60"})
    assert list(k.warping()) == ["affine", "affine", "affine"]


def test_numeric_seeds_with_optim_none_freeze_hyperparameters():
    X = _as_col(np.linspace(0.01, 0.99, 10))
    y = f1d(X)
    k = lk.WarpKriging(y, X, ["kumaraswamy"], "gauss",
                       parameters={"max_iter_adam": "120"})
    th = np.array(k.theta(), copy=True).ravel()
    wp = np.array(k.warp_params(), copy=True).ravel()

    k2 = lk.WarpKriging(y, X, ["kumaraswamy"], "gauss", optim="none",
                        parameters={"theta": th, "warp_params": wp})
    assert np.allclose(np.asarray(k2.theta()).ravel(), th)
    assert np.allclose(np.asarray(k2.warp_params()).ravel(), wp)
    A = _as_col(np.linspace(0.05, 0.95, 7))
    m1, _, _, _, _ = k.predict(A, True, False, False)
    m2, _, _, _, _ = k2.predict(A, True, False, False)
    assert np.allclose(m1, m2, atol=1e-6)


def test_per_observation_noise_and_noise_u_on_update():
    X = _as_col(np.linspace(0.01, 0.79, 8))
    y = f1d(X)
    nv = np.full(8, 1e-4)
    k = lk.WarpKriging(y, X, ["affine"], "gauss", noise=nv,
                       parameters={"max_iter_adam": "60"})
    assert np.allclose(np.array(k.noise(), copy=True).ravel(), nv)

    Xu = _as_col([0.85, 0.92])
    yu = f1d(Xu)
    with pytest.raises(Exception):
        k.copy().update(yu, Xu, refit=False)          # noise_u required
    k.copy().update(yu, Xu, refit=False, noise_u=np.full(2, 1e-4))


def test_noise_string_is_rejected_with_clear_message():
    X = _as_col(np.linspace(0.01, 0.99, 8))
    y = f1d(X)
    with pytest.raises(Exception, match="nugget"):
        lk.WarpKriging(y, X, ["affine"], "gauss", noise="nugget")


def test_simulate_with_noise_variances():
    """with_noise holds observation-noise VARIANCES (as Kriging.simulate):
    at equal seed the latent draws are identical, the difference is the noise"""
    X = _as_col(np.linspace(0.01, 0.99, 10))
    y = f1d(X)
    k = lk.WarpKriging(y, X, ["kumaraswamy"], "gauss", optim="Adam",
                       parameters={"max_iter_adam": "100"})
    Xn = _as_col([0.15, 0.45, 0.85])
    var_n = np.array([0.02, 0.1, 0.3])

    # default call unchanged: no noise added (None == empty)
    s0 = k.simulate(2000, 7, Xn)
    assert s0.shape == (3, 2000)
    np.testing.assert_array_equal(k.simulate(2000, 7, Xn, with_noise=None), s0)

    # per-point and scalar variances
    d = k.simulate(5000, 7, Xn, with_noise=var_n) - k.simulate(5000, 7, Xn)
    np.testing.assert_allclose(np.var(d, axis=1, ddof=1), var_n, rtol=0.15)
    d1 = k.simulate(5000, 8, Xn, with_noise=0.2) - k.simulate(5000, 8, Xn)
    np.testing.assert_allclose(np.var(d1, axis=1, ddof=1), 0.2, rtol=0.15)

    # invalid variances raise ValueError
    with pytest.raises(ValueError):
        k.simulate(10, 7, Xn, with_noise=-var_n)
    with pytest.raises(ValueError):
        k.simulate(10, 7, Xn, with_noise=np.array([0.1, np.nan, 0.1]))
    with pytest.raises(ValueError):
        k.simulate(10, 7, Xn, with_noise=True)  # no fitted-nugget shortcut


def test_loglikelihood_is_the_objective_after_update():
    # #465: logLikelihood() is the objective at the committed parameters,
    # logLikelihoodFun(theta()), also after update(refit=False) (it was the
    # committed exact model's log-likelihood there, another quantity).
    rng = np.random.default_rng(3)
    X = rng.random((30, 2))
    y = np.sin(6 * X[:, 0]) + np.cos(4 * X[:, 1])
    Xu = rng.random((4, 2))
    yu = np.sin(6 * Xu[:, 0]) + np.cos(4 * Xu[:, 1])
    for warp, kernel in [("none", "gauss"), ("kumaraswamy", "matern3_2")]:
        k = lk.WarpKriging(y, X, [warp, warp], kernel)
        for refit in (False, True):
            m = k.copy()
            m.update(yu, Xu, refit=refit)
            ll_fun, _ = m.logLikelihoodFun(m.theta(), return_grad=False)
            assert np.isclose(m.logLikelihood(), ll_fun, rtol=1e-6, atol=1e-8), (warp, kernel, refit)


# -- #503: a single joint spec (mlp_joint) is passed unchanged, any d -------

_JOINT = "mlp_joint(8:4,2,selu)"
_JOINT_PARAMS = {"max_iter_bfgs": "40", "calibration_folds": "0"}


def _joint_data(d, n=12, seed=7):
    rng = np.random.default_rng(seed)
    X = rng.random((n, d))
    y = np.sin(3 * X[:, 0]) + (X ** 2).sum(axis=1)
    return y, X


@pytest.mark.parametrize("d", [1, 2, 5])
@pytest.mark.parametrize("as_str", [False, True])
def test_single_mlp_joint_spec_is_not_recycled(d, as_str):
    y, X = _joint_data(d)
    warping = _JOINT if as_str else [_JOINT]
    k = lk.WarpKriging(y, X, warping, "gauss", optim="BFGS4",
                       parameters=_JOINT_PARAMS)
    assert list(k.warping()) == [_JOINT]
    assert k.optim() == "BFGS4"
    assert k.feature_dim() == 2
    assert np.asarray(k.theta()).size == 2
    mean, stdev, _, _, _ = k.predict(X[:4], True, False, False)
    assert np.asarray(mean).size == 4
    assert np.all(np.isfinite(mean)) and np.all(np.isfinite(stdev))
    assert np.isfinite(k.logLikelihood())


@pytest.mark.parametrize("d", [1, 2, 5])
def test_single_mlp_joint_matches_raw_module_and_mlpkriging(d):
    # Same fit as the raw _pylibkriging module (which passes the list as is):
    # same log-likelihood and theta for the same data and settings.
    y, X = _joint_data(d)
    k = lk.WarpKriging(y, X, [_JOINT], "gauss", optim="BFGS4",
                       parameters=_JOINT_PARAMS)
    raw = lk.WrappedPyWarpKriging(y, X, [_JOINT], "gauss", "constant", False,
                                  "BFGS4", "LL", _JOINT_PARAMS)
    assert k.logLikelihood() == pytest.approx(raw.logLikelihood(), rel=1e-10, abs=1e-12)
    np.testing.assert_allclose(k.theta(), raw.theta(), rtol=1e-10)
    np.testing.assert_allclose(k.warp_params(), raw.warp_params(), rtol=1e-10, atol=1e-12)
    # and as MLPKriging, the same model through another class (same C++ path)
    m = lk.MLPKriging(y, X, hidden_dims=[8, 4], d_out=2, activation="selu",
                      kernel="gauss", optim="BFGS4", parameters=_JOINT_PARAMS)
    assert k.logLikelihood() == pytest.approx(m.logLikelihood(), rel=1e-10, abs=1e-12)
    np.testing.assert_allclose(k.theta(), m.theta(), rtol=1e-10)


def test_single_mlp_joint_unfitted_then_fit():
    y, X = _joint_data(3)
    k = lk.WarpKriging(warping=_JOINT, kernel="gauss")
    k.fit(y, X, optim="BFGS4", parameters=_JOINT_PARAMS)
    assert list(k.warping()) == [_JOINT]
    assert np.isfinite(k.logLikelihood())


def test_joint_spec_detection():
    assert lk.WarpKriging._is_joint_spec("mlp_joint")
    assert lk.WarpKriging._is_joint_spec(" MLP_Joint (16:8,2,selu) ")
    assert not lk.WarpKriging._is_joint_spec("mlp(16:8,2,selu)")
    assert not lk.WarpKriging._is_joint_spec("mlp_jointx(4)")


def test_single_per_variable_spec_still_recycled_with_mlp():
    rng = np.random.default_rng(2)
    X = rng.random((10, 2))
    y = (X ** 2).sum(axis=1)
    k = lk.WarpKriging(y, X, "mlp(4,1,tanh)", "gauss",
                       parameters={"max_iter_bfgs": "20"})
    assert list(k.warping()) == ["mlp(4,1,tanh)", "mlp(4,1,tanh)"]


def test_mlp_joint_with_string_column_raises_clear_error():
    X = np.array([[0.1, "a"], [0.5, "b"], [0.9, "a"], [0.3, "b"]], dtype=object)
    y = np.array([1.0, 2.0, 3.0, 4.0])
    with pytest.raises(ValueError, match="mlp_joint"):
        lk.WarpKriging(y, X, [_JOINT], "gauss")
