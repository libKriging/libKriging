% Values of mLibKriging on a fixed problem, for compare_values.py: the
% scenario of values_python.py (keep them together), same output format.
% Octave has no keyword arguments: the nugget model takes with_nugget
% explicitly (true: the noisy response, the default of the other bindings).
% Usage: octave --path <mLibKriging dirs> --eval "values_octave('<output file>')"
function values_octave(out_file)
    i = (0:11)';
    X = [mod(0.13 + 0.37 * i, 1), mod(0.29 + 0.61 * i, 1)];
    y = sin(3 * X(:, 1)) + X(:, 2) .^ 2;
    Xn = [0.05, 0.95; 0.5, 0.5; 0.77, 0.21];
    theta = [0.3, 0.4];
    fixed = Params("theta", theta, "is_theta_estim", false);
    fixed_nugget = Params("theta", theta, "is_theta_estim", false, "sigma2", 1, "is_sigma2_estim", false, ...
                          "nugget", 0.01, "is_nugget_estim", false);
    fixed_sigma2 = Params("theta", theta, "is_theta_estim", false, "sigma2", 1, "is_sigma2_estim", false);
    noise = 0.01 * ones(12, 1);
    with_noise = 0.02 * ones(3, 1);
    kr = @(p, model, nz, method) Kriging(y, X, "gauss", "constant", false, "none", "LL", p, model, nz, method);

    out = {};
    function put(key, value)
        out{end + 1} = sprintf("%s\t%s", key, strjoin(arrayfun(@(v) sprintf("%.17g", v), value(:)', ...
                                                               "UniformOutput", false), ","));
    end

    k0 = kr(fixed, "none", [], "exact");
    put("k0.sigma2", k0.sigma2());
    put("k0.beta", k0.beta());
    [m, s] = k0.predict(Xn, true, false, false);
    put("k0.predict.mean", m);
    put("k0.predict.stdev", s);
    ll = k0.logLikelihoodFun(theta(:), false, false);
    put("k0.logLikelihoodFun", ll);
    put("k0.simulate", k0.simulate(2, 123, Xn, false));
    put("k0.simulate.vecchia", k0.simulate(2, 123, Xn, false, "vecchia(4)"));

    kn = kr(fixed_nugget, "nugget", [], "exact");
    [m, s] = kn.predict(Xn, true, false, false);
    put("kn.predict.mean", m);
    put("kn.predict.stdev", s);
    ll = kn.logLikelihoodFun(theta(:), false, false);
    put("kn.logLikelihoodFun.theta", ll);
    put("kn.simulate", kn.simulate(2, 123, Xn, true, false));
    put("kn.simulate.latent", kn.simulate(2, 123, Xn, false, false));
    put("kn.simulate.vecchia", kn.simulate(2, 123, Xn, true, false, "vecchia(4)"));

    kh = kr(fixed_sigma2, "heterogeneous", noise, "exact");
    [m, s] = kh.predict(Xn, true, false, false);
    put("kh.predict.mean", m);
    put("kh.predict.stdev", s);
    put("kh.simulate", kh.simulate(2, 123, Xn, [], false));
    put("kh.simulate.noise", kh.simulate(2, 123, Xn, with_noise, false));

    kv = kr(fixed, "none", [], "vecchia(4)");
    [m, s] = kv.predict(Xn, true, false, false, "vecchia");
    put("kv.predict.mean", m);
    put("kv.predict.stdev", s);
    put("kv.simulate", kv.simulate(2, 123, Xn, false, "vecchia"));
    kny = kr(fixed_nugget, "nugget", [], "nystrom(6)");
    [m, s] = kny.predict(Xn, true, false, false, "nystrom");
    put("kny.predict.mean", m);
    put("kny.predict.stdev", s);
    put("kny.simulate", kny.simulate(2, 123, Xn, true, false, "nystrom"));
    put("kny.simulate.latent", kny.simulate(2, 123, Xn, false, false, "nystrom"));

    warping = {"kumaraswamy", "boxcox"};
    wp = struct("theta", theta(:));
    wk = WarpKriging(y, X, warping, "gauss", "constant", false, "none", "LL", wp);
    [m, s] = wk.predict(Xn, true, false, false);
    put("wk.predict.mean", m);
    put("wk.predict.stdev", s);
    put("wk.simulate", wk.simulate(2, 123, Xn, false));
    put("wk.simulate.noise", wk.simulate(2, 123, Xn, false, with_noise));
    wkh = WarpKriging(y, X, warping, "gauss", "constant", false, "none", "LL", wp, noise);
    [m, s] = wkh.predict(Xn, true, false, false);
    put("wkh.predict.mean", m);
    put("wkh.predict.stdev", s);
    wke = WarpKriging(y, X, warping, "gauss", "constant", false, "none", "LL", wp, [], []);
    m = wke.predict(Xn, false, false, false);
    put("wk.empty_noise.predict.mean", m);

    mk = MLPKriging(y, X, [3], 2, "tanh", "gauss", "constant", false, "none", "LL");
    [m, s] = mk.predict(Xn, true, false, false);
    put("mk.predict.mean", m);
    put("mk.predict.stdev", s);
    put("mk.simulate", mk.simulate(2, 123, Xn, false));
    put("mk.simulate.noise", mk.simulate(2, 123, Xn, false, with_noise));

    % MLPKriging with explicit theta and network weights (17 weights for d=2, hidden [3], d_out 2)
    w = (mod((1:17)' * 7, 11) - 5) / 10;
    mke = MLPKriging(y, X, [3], 2, "tanh", "gauss", "constant", false, "none", "LL", ...
                     struct("theta", [0.3; 0.4], "warp_params", w));
    put("mke.theta", mke.theta());
    put("mke.warp_params", mke.warp_params());
    [m, s] = mke.predict(Xn, true, false, false);
    put("mke.predict.mean", m);
    put("mke.predict.stdev", s);
    put("mke.simulate", mke.simulate(2, 123, Xn, false));
    mke.fit(y, X, "constant", false, "none", "LL", struct("theta", [0.5; 0.6], "warp_params", -w));
    put("mke.fit.theta", mke.theta());
    put("mke.fit.predict.mean", mke.predict(Xn, false, false, false));

    % [] is the "nothing" value of Octave / MATLAB
    ke = Kriging(y, X, "gauss", "constant", false, "none", "LL", fixed, [], [], []);
    m = ke.predict(Xn, false, false, false);
    put("k0.empty_noise.predict.mean", m);

    fid = fopen(out_file, "w");
    fprintf(fid, "%s\n", out{:});
    fclose(fid);
end
