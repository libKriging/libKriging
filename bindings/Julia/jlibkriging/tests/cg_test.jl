using Test

std_y(v) = sqrt(sum((v .- sum(v) / length(v)) .^ 2) / (length(v) - 1))
using jlibkriging

# Method "cg(rank)": matrix-free fit / predict (CG, SLQ log-determinant),
# objective "LL" and noise model None only; Gpu and LinearAlgebra settings.

f2d(x1, x2) = sin(3 * x1) + cos(5 * x2) + x1 * x2
const n = 40
X = hcat(mod.(0.3819660 .* (1:n), 1.0), mod.(0.7548777 .* (1:n), 1.0))
y = f2d.(X[:, 1], X[:, 2])
Xn = [0.15 0.3; 0.45 0.6; 0.75 0.2]

@testset "predict method cg on an exact fit" begin
    # fixed moderate theta: a free fit on this noise-free function drifts to a
    # near-singular R (theta ~ 3-6) where CG does not reach its tolerance
    k = Kriging(y, X, "matern5_2"; optim="none", theta=[0.1, 0.1], is_theta_estim=false)
    pe = predict(k, Xn; return_stdev=true)
    pc = predict(k, Xn; return_stdev=true, method="cg")
    @test maximum(abs.(pe.mean .- pc.mean)) < 1e-5 * std_y(y)
    @test maximum(abs.(pe.stdev .- pc.stdev)) < 1e-4 * std_y(y)
end

@testset "CG fit" begin
    k = Kriging(y, X, "matern5_2"; optim="BFGS", method="cg(8)")
    @test method(k) == "cg(8)"
    p = predict(k, Xn; method="cg")
    @test all(isfinite, p.mean)
    @test isfinite(log_likelihood(k; method="cg"))
    @test_throws Exception predict(k, Xn)  # no exact factorization
    @test_throws Exception Kriging(y, X, "matern5_2"; objective="LOO", method="cg")
end

@testset "WarpKriging predict method cg" begin
    w = WarpKriging(y, X, ["kumaraswamy", "kumaraswamy"], "matern5_2"; optim="none", theta=[0.3, 0.3])
    pe = predict(w, Xn; return_stdev=true)
    pc = predict(w, Xn; return_stdev=true, method="cg")
    @test maximum(abs.(pe.mean .- pc.mean)) < 1e-4 * std_y(y)
end

@testset "Gpu and LinearAlgebra settings" begin
    G = jlibkriging.Gpu
    @test G.compiled_backends() isa String
    @test G.active_backend() in ("none", "cuda", "hip", "sycl", "metal")
    e = G.get_enabled()
    G.set_enabled(false)
    @test !G.get_enabled()
    @test G.active_backend() == "none"
    G.set_enabled(e)
    mb = G.get_dense_max_mb()
    G.set_dense_max_mb(0)
    @test G.get_dense_max_mb() == 0
    @test_throws Exception G.set_dense_max_mb(-1)
    G.set_dense_max_mb(mb)
    hmb = get_cg_dense_max_mb()
    set_cg_dense_max_mb(0)
    @test get_cg_dense_max_mb() == 0
    set_cg_dense_max_mb(hmb)
    w = get_cg_warning()
    set_cg_warning(!w)
    @test get_cg_warning() == !w
    set_cg_warning(w)
    set_cg_auto_precond(false)
    @test !get_cg_auto_precond()
    set_cg_auto_precond(true)
    c = get_cg_auto_precond_min_captured()
    set_cg_auto_precond_min_captured(0.25)
    @test get_cg_auto_precond_min_captured() == 0.25
    @test_throws Exception set_cg_auto_precond_min_captured(1.5)
    set_cg_auto_precond_min_captured(c)
    if !occursin("cuda", G.compiled_backends())  # else cuBLAS may already be loaded
        G.set_cublas_library("libcublas_test.so")
        @test G.get_cublas_library() == "libcublas_test.so"
        G.set_cublas_library("")
    end
end
