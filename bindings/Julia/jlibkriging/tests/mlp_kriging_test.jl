using Test
using jlibkriging

f_test(x) = 1.0 - 0.5 * (sin(12.0 * x) / (1.0 + x) + 2.0 * cos(7.0 * x) * x^5 + 0.7)

function branin(x1, x2)
    a, b, cc = 1.0, 5.1 / (4 * pi^2), 5.0 / pi
    r, s, t = 6.0, 10.0, 1.0 / (8 * pi)
    return a * (x2 - b * x1^2 + cc * x1 - r)^2 + s * (1 - t) * cos(x1) + s
end

@testset "MLPKriging" begin

    @testset "1D gauss" begin
        X = reshape(collect(range(0.01, 0.99; length=10)), :, 1)
        y = [f_test(x) for x in X[:, 1]]

        k = MLPKriging(y, X, [16, 8], 2;
                       activation="selu", kernel="gauss",
                       normalize=true,
                       parameters=Dict("max_iter_adam" => "300"))

        s = jlibkriging.summary(k)
        @test isa(s, String) && length(s) > 0

        result = predict(k, X)
        @test length(result.mean) == 10
        @test all(isfinite.(result.mean))

        x_pred = reshape(collect(range(0.01, 0.99; length=50)), :, 1)
        result2 = predict(k, x_pred)
        y_true = [f_test(x) for x in x_pred[:, 1]]
        rmse = sqrt(sum((result2.mean .- y_true).^2) / length(y_true))
        @test isfinite(rmse)

        @test kernel(k) == "gauss"
        @test activation(k) == "selu"
        @test objective(k) == "LL"
        @test hidden_dims(k) == [16, 8]
        @test feature_dim(k) == 2
        @test sigma2(k) > 0
        @test isfinite(log_likelihood(k))
        @test is_fitted(k)
    end

    @testset "Branin 2D matern" begin
        n = 20
        rng_vals = [0.37454, 0.95071, 0.73199, 0.59866, 0.15601,
                    0.15599, 0.05808, 0.86617, 0.70807, 0.02058,
                    0.96991, 0.83244, 0.21233, 0.18183, 0.18340,
                    0.30424, 0.52475, 0.43194, 0.29122, 0.61185,
                    0.13949, 0.29214, 0.36636, 0.45607, 0.78518,
                    0.19968, 0.51423, 0.59242, 0.04646, 0.60754,
                    0.17052, 0.06505, 0.94889, 0.96563, 0.80840,
                    0.30462, 0.09767, 0.68423, 0.44015, 0.12203]
        X = reshape(rng_vals, n, 2)
        y = [branin(X[i, 1] * 15 - 5, X[i, 2] * 15) for i in 1:n]

        k = MLPKriging(y, X, [32, 16], 3;
                       activation="selu", kernel="matern5_2",
                       normalize=true,
                       parameters=Dict("max_iter_adam" => "300"))

        X_test = reshape([0.5, 0.3, 0.8, 0.1, 0.6,
                          0.4, 0.7, 0.2, 0.9, 0.5,
                          0.2, 0.8, 0.4, 0.9, 0.1,
                          0.6, 0.3, 0.7, 0.5, 0.8], 10, 2)

        result = predict(k, X_test)
        @test length(result.mean) == 10
        @test all(isfinite.(result.mean))
        @test all(isfinite.(result.stdev))

        sims = simulate(k, 20, 42, X_test)
        @test size(sims) == (10, 20)
        @test all(isfinite.(sims))
    end

    @testset "Update" begin
        X = reshape(collect(range(0.01, 0.99; length=10)), :, 1)
        y = [f_test(x) for x in X[:, 1]]

        k = MLPKriging(y, X, [16, 8], 2;
                       activation="selu", kernel="gauss",
                       parameters=Dict("max_iter_adam" => "100"))

        X_test = reshape(collect(range(0.05, 0.95; length=5)), :, 1)
        p_before = predict(k, X_test)

        X_new = reshape([0.15, 0.35, 0.55], :, 1)
        y_new = [f_test(x) for x in X_new[:, 1]]
        update!(k, y_new, X_new)

        p_after = predict(k, X_test)
        @test p_before.mean != p_after.mean
    end

    @testset "Predict with derivatives" begin
        n = 20
        X = reshape(collect(range(0.01, 0.99; length=n)), :, 1)
        y = [sin(3.0 * x) + 0.5 * x for x in X[:, 1]]

        k = MLPKriging(y, X, [16, 8], 2;
                       activation="selu", kernel="gauss",
                       parameters=Dict("max_iter_adam" => "100"))

        X_new = reshape([0.1, 0.3, 0.5, 0.7, 0.9], :, 1)
        result = predict(k, X_new; return_deriv=true)
        @test size(result.mean_deriv) == (5, 1)
        @test size(result.stdev_deriv) == (5, 1)
        @test all(isfinite.(result.mean_deriv))
        @test all(isfinite.(result.stdev_deriv))
    end

    @testset "Predict with covariance" begin
        n = 20
        X = reshape(collect(range(0.01, 0.99; length=n)), :, 1)
        y = [sin(3.0 * x) + 0.5 * x for x in X[:, 1]]

        k = MLPKriging(y, X, [16, 8], 2;
                       activation="selu", kernel="gauss",
                       parameters=Dict("max_iter_adam" => "100"))

        X_new = reshape([0.1, 0.3, 0.5, 0.7, 0.9], :, 1)
        result = predict(k, X_new; return_stdev=true, return_cov=true)
        @test result.cov !== nothing
        @test size(result.cov) == (5, 5)
        @test all(isfinite.(result.cov))
        @test maximum(abs.(result.cov - result.cov')) < 1e-10
    end

    @testset "Getters" begin
        X_data = reshape(collect(range(0.01, 0.99; length=8)), :, 1)
        y_data = [f_test(x) for x in X_data[:, 1]]

        k = MLPKriging(y_data, X_data, [16, 8], 2;
                       activation="selu", kernel="gauss",
                       parameters=Dict("max_iter_adam" => "100"))

        @test size(X(k)) == (8, 1)
        @test length(y(k)) == 8
        @test length(theta(k)) > 0
        @test sigma2(k) > 0.0
        @test kernel(k) == "gauss"
        @test activation(k) == "selu"
        @test hidden_dims(k) == [16, 8]
        @test feature_dim(k) == 2
        @test is_fitted(k)
    end

    @testset "Log-likelihood" begin
        X = reshape(collect(range(0.01, 0.99; length=8)), :, 1)
        y = [f_test(x) for x in X[:, 1]]

        k = MLPKriging(y, X, [16, 8], 2;
                       activation="selu", kernel="gauss",
                       parameters=Dict("max_iter_adam" => "100"))

        ll = log_likelihood(k)
        @test isfinite(ll)

        theta_val = theta(k)
        ll_res = log_likelihood_fun(k, theta_val)
        @test isfinite(ll_res.ll)
        @test ll_res.grad === nothing

        ll_res_grad = log_likelihood_fun(k, theta_val; return_grad=true)
        @test isfinite(ll_res_grad.ll)
        @test length(ll_res_grad.grad) == length(theta_val)
    end

    @testset "Empty constructor then fit" begin
        k = MLPKriging([16, 8], 2; activation="selu", kernel="gauss")
        @test !is_fitted(k)

        X = reshape(collect(range(0.01, 0.99; length=10)), :, 1)
        y = [f_test(x) for x in X[:, 1]]
        fit!(k, y, X; parameters=Dict("max_iter_adam" => "100"))
        @test is_fitted(k)

        result = predict(k, X)
        @test length(result.mean) == 10
        @test all(isfinite.(result.mean))
    end

    @testset "Simulate with_noise holds variances" begin
        X = reshape(collect(range(0.01, 0.99; length=10)), :, 1)
        y = [f_test(x) for x in X[:, 1]]
        k = MLPKriging(y, X, [8], 2; activation="tanh", kernel="gauss",
                       parameters=Dict("max_iter_adam" => "100"))
        Xn = reshape([0.15, 0.45, 0.85], :, 1)
        var_n = [0.02, 0.1, 0.3]
        # default call unchanged (no noise); same seed: identical latent draws
        s0 = simulate(k, 5000, 7, Xn)
        @test size(s0) == (3, 5000)
        @test simulate(k, 5000, 7, Xn; with_noise=nothing) == s0
        d = simulate(k, 5000, 7, Xn; with_noise=var_n) .- s0
        m = sum(d; dims=2) ./ size(d, 2)
        emp_var = vec(sum((d .- m) .^ 2; dims=2) ./ (size(d, 2) - 1))
        @test all(abs.(emp_var ./ var_n .- 1) .< 0.15)
        d1 = simulate(k, 5000, 8, Xn; with_noise=0.2) .- simulate(k, 5000, 8, Xn)
        m1 = sum(d1; dims=2) ./ size(d1, 2)
        emp_var1 = vec(sum((d1 .- m1) .^ 2; dims=2) ./ (size(d1, 2) - 1))
        @test all(abs.(emp_var1 ./ 0.2 .- 1) .< 0.15)
        # invalid variances raise
        @test_throws ErrorException simulate(k, 10, 7, Xn; with_noise=-var_n)
        @test_throws ErrorException simulate(k, 10, 7, Xn; with_noise=[0.1, NaN, 0.1])
        @test_throws ErrorException simulate(k, 10, 7, Xn; with_noise=true)
    end
    @testset "explicit theta and mlp_params" begin
        X = hcat(collect(range(0.01, 0.99; length=8)), collect(range(0.9, 0.1; length=8)))
        y = sin.(3 .* X[:, 1]) .+ X[:, 2] .^ 2
        k0 = MLPKriging(y, X, [3], 2; activation="tanh", optim="none")
        w = [((k * 7) % 11 - 5) / 10 for k in 1:length(mlp_params(k0))]
        k = MLPKriging(y, X, [3], 2; activation="tanh", optim="none", theta=[0.3, 0.4], mlp_params=w)
        @test vec(theta(k)) == [0.3, 0.4]
        @test vec(mlp_params(k)) == w
        fit!(k, y, X; optim="none", theta=[0.5, 0.6], mlp_params=-w)
        @test vec(theta(k)) == [0.5, 0.6]
        @test vec(mlp_params(k)) == -w
    end
    @testset "copy is the same model, not a refit" begin
        X = hcat(collect(range(0.01, 0.99; length=10)), collect(range(0.9, 0.1; length=10)))
        X[4, 2] = 0.2
        y = sin.(3 .* X[:, 1]) .+ X[:, 2] .^ 2
        Xn = [0.05 0.95; 0.5 0.5; 0.77 0.21]
        k = MLPKriging([3], 2; activation="tanh")
        fit!(k, y, X; regmodel="linear", normalize=true, optim="Adam",
             parameters=Dict("max_iter_adam" => "20"))
        c = copy(k)
        @test theta(c) == theta(k)
        @test mlp_params(c) == mlp_params(k)
        @test sigma2(c) == sigma2(k)
        @test predict(c, Xn).mean == predict(k, Xn).mean
        @test predict(c, Xn).stdev == predict(k, Xn).stdev
        @test simulate(c, 3, 7, Xn) == simulate(k, 3, 7, Xn)
        update!(c, [0.4], [0.3 0.3]; refit=false)
        @test length(jlibkriging.y(c)) == 11
        @test length(jlibkriging.y(k)) == 10
        @test !is_fitted(copy(MLPKriging([3], 2)))
    end
end
