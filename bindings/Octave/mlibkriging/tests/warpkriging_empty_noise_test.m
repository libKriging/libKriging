1;  % mark this file as a script

% WarpKriging: an empty `noise` ([]) means "no noise", as an omitted one
% (constructor 10th argument, fit 8th argument, `noise` field of the
% parameters struct); update / update_simulate noise_u = [] likewise.

f1d = @(x) 1 - 0.5 * (sin(12 * x) ./ (1 + x) + 2 * cos(7 * x) .* x.^5 + 0.7);
X = linspace(0.01, 0.99, 10)';
y = f1d(X);
Xn = [0.15; 0.45; 0.85];

args = {{"kumaraswamy"}, "matern5_2", "constant", false, "BFGS", "LL"};

% constructor
k_ref = WarpKriging(y, X, args{:});
k_ref_empty_params = WarpKriging(y, X, args{:}, []);
k_empty = WarpKriging(y, X, args{:}, [], []);
k_empty_method = WarpKriging(y, X, args{:}, [], [], "exact");
k_struct = WarpKriging(y, X, args{:}, struct("noise", []));

[m_ref, s_ref] = k_ref.predict(Xn, true, false, false);
models = {k_ref_empty_params, k_empty, k_empty_method, k_struct};
for i = 1:numel(models)
  k = models{i};
  assert(isempty(k.noise()));
  assert(k.theta(), k_ref.theta(), 1e-10);
  assert(k.logLikelihood(), k_ref.logLikelihood(), -1e-10);
  [m, s] = k.predict(Xn, true, false, false);
  assert(m, m_ref, 1e-10);
  assert(s, s_ref, 1e-10);
end

% fit (y, X, regmodel, normalize, optim, objective, parameters, noise, method)
% on a fitted model (a refit starts from the current state: compare refits
% made from the same state, with and without the empty noise)
k_fit_ref = WarpKriging(y, X, args{:});
k_fit_ref.fit(y, X, args{3:end});
k_fit = WarpKriging(y, X, args{:});
k_fit.fit(y, X, args{3:end}, [], []);
assert(isempty(k_fit.noise()));
assert(k_fit.theta(), k_fit_ref.theta(), 1e-10);
assert(k_fit.logLikelihood(), k_fit_ref.logLikelihood(), -1e-10);
k_fit_m = WarpKriging(y, X, args{:});
k_fit_m.fit(y, X, args{3:end}, struct("noise", []), [], "exact");
assert(isempty(k_fit_m.noise()));
assert(k_fit_m.theta(), k_fit_ref.theta(), 1e-10);
% a noisy model refitted with [] becomes noise-free
k_fit_n = WarpKriging(y, X, args{:}, [], 1e-3 * ones(10, 1));
k_fit_n.fit(y, X, args{3:end}, [], []);
assert(isempty(k_fit_n.noise()));

% a non-empty noise is still used, and still checked
noise = 1e-3 * ones(10, 1);
k_noisy = WarpKriging(y, X, args{:}, [], noise);
assert(k_noisy.noise(), noise, 1e-12);
failed = false;
try
  k_bad = WarpKriging(y, X, args{:}, [], noise(1:9));
catch err
  failed = true;
  assert(~isempty(strfind(err.message, "parameters.noise has 9 elements")), err.message);
end
assert(failed, "a noise of the wrong length should raise");

% update / update_simulate: noise_u = [] on a noise-free model
X_u = [0.3; 0.6];
y_u = f1d(X_u);
k_u = k_ref.copy();
k_u.update(y_u, X_u, false, []);
assert(numel(k_u.y()), 12);
k_s = k_ref.copy();
s_ = k_s.simulate(int32(10), int32(1), Xn, true);
assert(size(k_s.update_simulate(y_u, X_u, [])), [3, 10]);

disp("warpkriging_empty_noise_test: OK");
