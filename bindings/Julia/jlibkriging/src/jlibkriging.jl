module jlibkriging

using Libdl

# Library loading
const _lib = Ref{Ptr{Nothing}}(C_NULL)

function _get_lib()
    if _lib[] == C_NULL
        path = get(ENV, "JLIBKRIGING_LIB_PATH", "")
        if isempty(path)
            # @__DIR__ is bindings/Julia/jlibkriging/src/
            # repo root is four levels up
            repo_root = joinpath(@__DIR__, "..", "..", "..", "..")
            build_subdir = joinpath("bindings", "Julia", "jlibkriging")
            candidates = String[]
            for build_dir in ["build", "build-Release", "build-Debug"]
                for config_subdir in ["", "Release", "Debug"]
                    for libname in ["libkriging_c.so", "libkriging_c.dylib", "libkriging_c.dll"]
                        push!(candidates, joinpath(repo_root, build_dir, build_subdir, config_subdir, libname))
                    end
                end
            end
            push!(candidates, "libkriging_c")
            for candidate in candidates
                h = dlopen(candidate; throw_error=false)
                if h !== nothing
                    _lib[] = h
                    return _lib[]
                end
            end
            error("Cannot find libkriging_c shared library. " *
                  "Set JLIBKRIGING_LIB_PATH environment variable or build with " *
                  "cmake -DENABLE_JULIA_BINDING=ON.")
        else
            _lib[] = dlopen(path)
        end
    end
    return _lib[]
end

function _lk()
    lib = _get_lib()
    return lib
end

function _check_error(ret::Cint)
    if ret != 0
        msg = unsafe_string(ccall(dlsym(_lk(), :lk_get_last_error), Cstring, ()))
        error("libKriging error: $msg")
    end
end

function _check_ptr(ptr::Ptr{Nothing})
    if ptr == C_NULL
        msg = unsafe_string(ccall(dlsym(_lk(), :lk_get_last_error), Cstring, ()))
        error("libKriging error: $msg")
    end
    return ptr
end

# ─── Kriging ──────────────────────────────────────────────────────

mutable struct Kriging
    ptr::Ptr{Nothing}

    function Kriging(ptr::Ptr{Nothing})
        obj = new(ptr)
        finalizer(obj) do o
            if o.ptr != C_NULL
                ccall(dlsym(_lk(), :lk_kriging_delete), Nothing, (Ptr{Nothing},), o.ptr)
                o.ptr = C_NULL
            end
        end
        return obj
    end
end

function Kriging(kernel::String; noise::Union{Nothing,String}=nothing)
    nm = noise === nothing ? "none" : noise
    ptr = ccall(dlsym(_lk(), :lk_kriging_new), Ptr{Nothing}, (Cstring, Cstring), kernel, nm)
    return Kriging(_check_ptr(ptr))
end

"""
    Kriging(y, X, kernel; regmodel="constant", optim="BFGS4", objective="LL", method="exact", ...)

Fit a Kriging model. `objective` selects the fit criterion: `"LL"`
(log-likelihood, default), `"LOO"` (leave-one-out) or `"LMP"` (log-marginal
posterior). `method` selects how the covariance is evaluated, for the fit
and for what the model keeps afterwards: `"exact"` (default), `"vecchia"` /
`"vecchia(m)"` (Vecchia approximation with `m` conditioning neighbors,
default 30: O(n m^3) per evaluation instead of O(n^3), for large designs in
low dimension) or `"nystrom"` / `"nystrom(k)"` (Nystrom global low-rank
approximation of rank `k`, default 50: O(n k^2)). An approximate fit keeps
no exact factorization: `predict`, `simulate` and `log_likelihood` then take
the same `method`. Approximate methods exist only for `objective="LL"`;
both work with `noise` (nugget or heterogeneous). `objective="LLVecchia(m)"` / `"LLNystrom(k)"` (aliases
removed in 2.0) raise an error: use `objective="LL"` with `method="vecchia(m)"` / `"nystrom(k)"`.

Initial or fixed hyper-parameters can be passed either via the `sigma2`,
`theta`, `beta`, `nugget` keywords, or as a `parameters` dict with the same
keys (for API consistency with `WarpKriging`/`MLPKriging`).
"""
function Kriging(y::Vector{Float64}, X::Matrix{Float64}, kernel::String;
                 noise::Union{Nothing,String,Float64,Vector{Float64}}=nothing,
                 regmodel::String="constant",
                 normalize::Bool=false,
                 optim::String="BFGS4",
                 objective::String="LL",
                 method::String="exact",
                 parameters::Union{Nothing,AbstractDict}=nothing,
                 sigma2::Union{Nothing,Float64}=nothing,
                 is_sigma2_estim::Bool=true,
                 theta::Union{Nothing,Vector{Float64}}=nothing,
                 is_theta_estim::Bool=true,
                 beta::Union{Nothing,Vector{Float64}}=nothing,
                 is_beta_estim::Bool=true,
                 nugget::Union{Nothing,Float64}=nothing,
                 is_nugget_estim::Bool=true)
    n, d = size(X)
    @assert length(y) == n

    # `parameters` is an alternative to the individual sigma2/theta/beta/nugget
    # kwargs, for API consistency with WarpKriging/MLPKriging. Keys present in
    # the dict override the matching kwargs.
    if parameters !== nothing
        haskey(parameters, "sigma2")          && (sigma2          = Float64(parameters["sigma2"]))
        haskey(parameters, "theta")           && (theta           = Vector{Float64}(parameters["theta"]))
        haskey(parameters, "beta")            && (beta            = Vector{Float64}(parameters["beta"]))
        haskey(parameters, "nugget")          && (nugget          = Float64(parameters["nugget"]))
        haskey(parameters, "is_sigma2_estim") && (is_sigma2_estim = Bool(parameters["is_sigma2_estim"]))
        haskey(parameters, "is_theta_estim")  && (is_theta_estim  = Bool(parameters["is_theta_estim"]))
        haskey(parameters, "is_beta_estim")   && (is_beta_estim   = Bool(parameters["is_beta_estim"]))
        haskey(parameters, "is_nugget_estim") && (is_nugget_estim = Bool(parameters["is_nugget_estim"]))
    end

    # Determine noise_model string and noise vector
    if noise === nothing
        noise_model_str = "none"
        noise_ptr = C_NULL
        noise_n = 0
    elseif noise isa String
        noise_model_str = noise  # "nugget" or "none"
        noise_ptr = C_NULL
        noise_n = 0
    elseif noise isa Float64
        noise_model_str = "heterogeneous"
        noise_vec = fill(noise, n)
        noise_ptr = pointer(noise_vec)
        noise_n = n
    elseif noise isa Vector{Float64}
        noise_model_str = "heterogeneous"
        noise_ptr = pointer(noise)
        noise_n = length(noise)
    else
        error("noise must be nothing, a String, Float64, or Vector{Float64}")
    end

    sigma2_ptr = sigma2 === nothing ? C_NULL : Ref(sigma2)
    theta_ptr = theta === nothing ? C_NULL : pointer(theta)
    theta_n = theta === nothing ? 0 : length(theta)
    beta_ptr = beta === nothing ? C_NULL : pointer(beta)
    beta_n = beta === nothing ? 0 : length(beta)
    nugget_ptr = nugget === nothing ? C_NULL : Ref(nugget)

    if noise isa Float64
        # Keep noise_vec alive during ccall
        GC.@preserve noise_vec begin
            ptr = ccall(dlsym(_lk(), :lk_kriging_new_fit), Ptr{Nothing},
                        (Ptr{Float64}, Cint,
                         Ptr{Float64}, Cint,
                         Ptr{Float64}, Cint, Cint,
                         Cstring, Cstring, Cstring, Cint, Cstring, Cstring,
                         Ptr{Float64}, Cint,
                         Ptr{Float64}, Cint, Cint,
                         Ptr{Float64}, Cint, Cint,
                         Ptr{Float64}, Cint,
                         Cstring),
                        y, n,
                        noise_ptr, noise_n,
                        X, n, d,
                        kernel, noise_model_str, regmodel, normalize ? 1 : 0, optim, objective,
                        sigma2_ptr, is_sigma2_estim ? 1 : 0,
                        theta_ptr, theta_n, is_theta_estim ? 1 : 0,
                        beta_ptr, beta_n, is_beta_estim ? 1 : 0,
                        nugget_ptr, is_nugget_estim ? 1 : 0,
                        method)
        end
    else
        ptr = ccall(dlsym(_lk(), :lk_kriging_new_fit), Ptr{Nothing},
                    (Ptr{Float64}, Cint,
                     Ptr{Float64}, Cint,
                     Ptr{Float64}, Cint, Cint,
                     Cstring, Cstring, Cstring, Cint, Cstring, Cstring,
                     Ptr{Float64}, Cint,
                     Ptr{Float64}, Cint, Cint,
                     Ptr{Float64}, Cint, Cint,
                     Ptr{Float64}, Cint,
                     Cstring),
                    y, n,
                    noise_ptr, noise_n,
                    X, n, d,
                    kernel, noise_model_str, regmodel, normalize ? 1 : 0, optim, objective,
                    sigma2_ptr, is_sigma2_estim ? 1 : 0,
                    theta_ptr, theta_n, is_theta_estim ? 1 : 0,
                    beta_ptr, beta_n, is_beta_estim ? 1 : 0,
                    nugget_ptr, is_nugget_estim ? 1 : 0,
                    method)
    end
    return Kriging(_check_ptr(ptr))
end

function Base.copy(k::Kriging)
    ptr = ccall(dlsym(_lk(), :lk_kriging_copy), Ptr{Nothing}, (Ptr{Nothing},), k.ptr)
    return Kriging(_check_ptr(ptr))
end

# initial or fixed hyper-parameters of a `parameters` dict (keys sigma2,
# theta, beta, nugget and is_<name>_estim, as in Python / R): a NamedTuple of
# them, nothing for the absent values (estimated), true for the absent flags
const _KRIGING_PARAMETERS = ("sigma2", "is_sigma2_estim", "theta", "is_theta_estim",
                             "beta", "is_beta_estim", "nugget", "is_nugget_estim")
function _kriging_params(parameters)
    p = Dict{String,Any}()
    if parameters !== nothing
        for (key, v) in parameters
            String(key) in _KRIGING_PARAMETERS ||
                throw(ArgumentError("parameters: unknown key \"$key\" (expected $(join(_KRIGING_PARAMETERS, ", ")))"))
            p[String(key)] = v
        end
    end
    num(key) = haskey(p, key) ? Float64(p[key]) : nothing
    vector(key) = haskey(p, key) ? Float64.(collect(Iterators.flatten(p[key]))) : nothing
    flag(key) = haskey(p, key) ? Bool(p[key]) : true
    return (sigma2=num("sigma2"), is_sigma2_estim=flag("is_sigma2_estim"),
            theta=vector("theta"), is_theta_estim=flag("is_theta_estim"),
            beta=vector("beta"), is_beta_estim=flag("is_beta_estim"),
            nugget=num("nugget"), is_nugget_estim=flag("is_nugget_estim"))
end

"""
    fit!(k::Kriging, y, X; noise=nothing, regmodel="constant", normalize=false, optim="BFGS4", objective="LL", parameters=nothing, method="exact")

Fit `k` on `(X, y)`. `parameters`: initial or fixed hyper-parameters, a dict
with the keys `sigma2`, `theta`, `beta`, `nugget` and `is_<name>_estim`
(`false`: fixed at the given value), as in Python / R.
"""
function fit!(k::Kriging, y::Vector{Float64}, X::Matrix{Float64};
              noise::Union{Nothing,Vector{Float64}}=nothing,
              regmodel::String="constant",
              normalize::Bool=false,
              optim::String="BFGS4",
              objective::String="LL",
              parameters::Union{Nothing,AbstractDict}=nothing,
              method::String="exact")
    n, d = size(X)
    @assert length(y) == n
    noise_ptr = noise === nothing ? C_NULL : pointer(noise)
    noise_n = noise === nothing ? 0 : length(noise)
    p = _kriging_params(parameters)
    ret = ccall(dlsym(_lk(), :lk_kriging_fit), Cint,
                (Ptr{Nothing}, Ptr{Float64}, Cint,
                 Ptr{Float64}, Cint,
                 Ptr{Float64}, Cint, Cint,
                 Cstring, Cint, Cstring, Cstring,
                 Ptr{Float64}, Cint,
                 Ptr{Float64}, Cint, Cint,
                 Ptr{Float64}, Cint, Cint,
                 Ptr{Float64}, Cint,
                 Cstring),
                k.ptr, y, n,
                noise_ptr, noise_n,
                X, n, d, regmodel, normalize ? 1 : 0, optim, objective,
                p.sigma2 === nothing ? C_NULL : Ref(p.sigma2), p.is_sigma2_estim ? 1 : 0,
                p.theta === nothing ? C_NULL : p.theta, p.theta === nothing ? 0 : length(p.theta),
                p.is_theta_estim ? 1 : 0,
                p.beta === nothing ? C_NULL : p.beta, p.beta === nothing ? 0 : length(p.beta),
                p.is_beta_estim ? 1 : 0,
                p.nugget === nothing ? C_NULL : Ref(p.nugget), p.is_nugget_estim ? 1 : 0,
                method)
    _check_error(ret)
    return k
end

"""
    predict(k::Kriging, X_n; return_stdev=true, return_cov=false, return_deriv=false, method="exact")

`method`: `"exact"` (default, needs a `method="exact"` fit), `"vecchia"` /
`"vecchia(m)"` (local Vecchia predictor, usable after any fit) or `"nystrom"`
(needs a `method="nystrom"` fit). The approximate methods return mean / stdev
only. Nothing is chosen implicitly: on a Vecchia or Nystrom fit, `"exact"`
raises.
"""
function predict(k::Kriging, X_n::Matrix{Float64};
                 return_stdev::Bool=true,
                 return_cov::Bool=false,
                 return_deriv::Bool=false,
                 method::String="exact")
    m, d = size(X_n)
    mean_out = Vector{Float64}(undef, m)
    stdev_out = return_stdev ? Vector{Float64}(undef, m) : Float64[]
    cov_out = return_cov ? Matrix{Float64}(undef, m, m) : Matrix{Float64}(undef, 0, 0)
    mean_deriv_out = return_deriv ? Matrix{Float64}(undef, m, d) : Matrix{Float64}(undef, 0, 0)
    stdev_deriv_out = return_deriv ? Matrix{Float64}(undef, m, d) : Matrix{Float64}(undef, 0, 0)

    ret = ccall(dlsym(_lk(), :lk_kriging_predict), Cint,
                (Ptr{Nothing}, Ptr{Float64}, Cint, Cint,
                 Cint, Cint, Cint,
                 Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Cstring),
                k.ptr, X_n, m, d,
                return_stdev ? 1 : 0, return_cov ? 1 : 0, return_deriv ? 1 : 0,
                mean_out,
                return_stdev ? stdev_out : C_NULL,
                return_cov ? cov_out : C_NULL,
                return_deriv ? mean_deriv_out : C_NULL,
                return_deriv ? stdev_deriv_out : C_NULL,
                method)
    _check_error(ret)
    return (mean=mean_out,
            stdev=return_stdev ? stdev_out : nothing,
            cov=return_cov ? cov_out : nothing,
            mean_deriv=return_deriv ? mean_deriv_out : nothing,
            stdev_deriv=return_deriv ? stdev_deriv_out : nothing)
end

"""
    subsetOfData(X::Matrix{Float64}, n_max::Int; method="kmeans", seed=123)

Subset-of-data pre-fit reduction: select `n_max` rows of `X` (k-means
centroids snapped to the nearest real point, or a uniform random
subsample), returned as 0-based row-indices into `X` (`Vector{Int}`).
Meant as a cheap pre-fit reduction for large designs: fit on
`X[idx.+1, :], y[idx.+1]` instead of the full data. Unlike
the vecchia / nystrom methods (which still use every point), this
discards `n - n_max` points outright. If `n_max >= size(X, 1)`, returns all
indices (no-op).
"""
function subsetOfData(X::Matrix{Float64}, n_max::Int; method::String="kmeans", seed::Int=123)
    n_max >= 1 || throw(ArgumentError("subsetOfData: n_max must be >= 1"))
    m, d = size(X)
    idx_out = Vector{Cint}(undef, min(n_max, m))
    ret = ccall(dlsym(_lk(), :lk_kriging_subsetOfData), Cint,
                (Ptr{Float64}, Cint, Cint, Cint, Cstring, Cint, Ptr{Cint}),
                X, m, d, n_max, method, seed, idx_out)
    if ret < 0
        msg = unsafe_string(ccall(dlsym(_lk(), :lk_get_last_error), Cstring, ()))
        error("libKriging error: $msg")
    end
    return Int.(idx_out[1:ret])
end

"""
    simulate(k::Kriging, nsim, seed, X_n; with_nugget=nothing, with_noise=nothing, will_update=false, method="exact")
    simulate(k::Kriging, X_n; nsim=1, seed=123, ...)

`method`: `"exact"` (default), `"vecchia"` / `"vecchia(m)"` or `"nystrom"`
(see `predict`); `will_update` needs `"exact"`. `with_noise` (heterogeneous
model: observation-noise VARIANCES, length 1 or one per row of `X_n`, like the
fit's `noise`). `with_nugget` (nugget model) defaults to `true` with every
method (as in Python / R / C++); a `Bool` `with_noise` is `with_nugget`.
"""
function simulate(k::Kriging, nsim::Int, seed::Int, X_n::Matrix{Float64};
                  with_nugget::Union{Nothing,Bool}=nothing,
                  with_noise::Union{Nothing,Bool,Vector{Float64}}=nothing,
                  will_update::Bool=false,
                  method::String="exact")
    if with_noise isa Bool
        with_nugget === nothing ||
            throw(ArgumentError("simulate: with_nugget and a Bool with_noise are the same setting, pass one"))
        with_nugget, with_noise = with_noise, nothing
    end
    if with_nugget === nothing
        with_nugget = true
    end
    m, d = size(X_n)
    sim_out = Matrix{Float64}(undef, m, nsim)
    noise_ptr = with_noise === nothing ? C_NULL : pointer(with_noise)
    noise_n = with_noise === nothing ? 0 : length(with_noise)
    ret = ccall(dlsym(_lk(), :lk_kriging_simulate), Cint,
                (Ptr{Nothing}, Cint, Cint, Ptr{Float64}, Cint, Cint,
                 Cint, Ptr{Float64}, Cint, Cint, Ptr{Float64}, Cstring),
                k.ptr, nsim, seed, X_n, m, d,
                with_nugget ? 1 : 0, noise_ptr, noise_n,
                will_update ? 1 : 0, sim_out, method)
    _check_error(ret)
    return sim_out
end

# nsim / seed as keywords with their defaults (as in Python / R)
simulate(k::Kriging, X_n::Matrix{Float64}; nsim::Int=1, seed::Int=123, kwargs...) =
    simulate(k, nsim, seed, X_n; kwargs...)

function update!(k::Kriging, y_u::Vector{Float64}, X_u::Matrix{Float64};
                 noise_u::Union{Nothing,Vector{Float64}}=nothing,
                 refit::Bool=true)
    n, d = size(X_u)
    @assert length(y_u) == n
    nu_ptr = noise_u === nothing ? C_NULL : pointer(noise_u)
    nu_n = noise_u === nothing ? 0 : length(noise_u)
    ret = ccall(dlsym(_lk(), :lk_kriging_update), Cint,
                (Ptr{Nothing}, Ptr{Float64}, Cint,
                 Ptr{Float64}, Cint,
                 Ptr{Float64}, Cint, Cint, Cint),
                k.ptr, y_u, n,
                nu_ptr, nu_n,
                X_u, n, d, refit ? 1 : 0)
    _check_error(ret)
    return k
end

function update_simulate(k::Kriging, y_u::Vector{Float64}, X_u::Matrix{Float64};
                         noise_u::Union{Nothing,Vector{Float64}}=nothing)
    n, d = size(X_u)
    @assert length(y_u) == n
    nu_ptr = noise_u === nothing ? C_NULL : pointer(noise_u)
    nu_n = noise_u === nothing ? 0 : length(noise_u)
    # First call to get dimensions
    nsim_out = Ref{Cint}(0)
    m_out = Ref{Cint}(0)
    ret = ccall(dlsym(_lk(), :lk_kriging_update_simulate), Cint,
                (Ptr{Nothing}, Ptr{Float64}, Cint,
                 Ptr{Float64}, Cint,
                 Ptr{Float64}, Cint, Cint,
                 Ptr{Float64}, Ptr{Cint}, Ptr{Cint}),
                k.ptr, y_u, n,
                nu_ptr, nu_n,
                X_u, n, d, C_NULL, nsim_out, m_out)
    _check_error(ret)
    sim_out = Matrix{Float64}(undef, m_out[], nsim_out[])
    ret = ccall(dlsym(_lk(), :lk_kriging_update_simulate), Cint,
                (Ptr{Nothing}, Ptr{Float64}, Cint,
                 Ptr{Float64}, Cint,
                 Ptr{Float64}, Cint, Cint,
                 Ptr{Float64}, Ptr{Cint}, Ptr{Cint}),
                k.ptr, y_u, n,
                nu_ptr, nu_n,
                X_u, n, d, sim_out, nsim_out, m_out)
    _check_error(ret)
    return sim_out
end

function save(k::Kriging, filename::String)
    ret = ccall(dlsym(_lk(), :lk_kriging_save), Cint, (Ptr{Nothing}, Cstring), k.ptr, filename)
    _check_error(ret)
end

function _saved_content(filename::String)
    m = match(r"\"content\"\s*:\s*\"([^\"]+)\"", read(filename, String))
    return m === nothing ? "" : m.captures[1]
end

function load(filename::String)
    content = _saved_content(filename)
    if content == "Kriging" || content == "NoiseKriging" || content == "NuggetKriging"
        return load_kriging(filename)
    elseif content == "WarpKriging"
        return load_warp_kriging(filename)
    elseif content == "MLPKriging"
        return load_mlp_kriging(filename)
    elseif content == "NestedKriging"
        return load_nested_kriging(filename)
    elseif content == "MultiOutputKriging"
        return load_multi_output_kriging(filename)
    else
        error("Unknown Kriging type in file: $filename")
    end
end

function load_kriging(filename::String)
    ptr = ccall(dlsym(_lk(), :lk_kriging_load), Ptr{Nothing}, (Cstring,), filename)
    return Kriging(_check_ptr(ptr))
end

function summary(k::Kriging)
    s = ccall(dlsym(_lk(), :lk_kriging_summary), Cstring, (Ptr{Nothing},), k.ptr)
    return unsafe_string(s)
end

"""
    model(k::Kriging) -> Dict{String,Any}

All the fields of the model (settings, data, normalization, trend, fitted
parameters), as `model()` in Python / Octave and `as.list()` in R.
"""
function model(k::Kriging)
    d = Dict{String,Any}(
        "kernel" => kernel(k), "optim" => optim(k), "objective" => objective(k), "method" => method(k),
        "noise_model" => noise_model(k),
        "theta" => theta(k), "is_theta_estim" => is_theta_estim(k),
        "sigma2" => sigma2(k), "is_sigma2_estim" => is_sigma2_estim(k),
        "X" => X(k), "centerX" => centerX(k), "scaleX" => scaleX(k),
        "y" => y(k), "centerY" => centerY(k), "scaleY" => scaleY(k),
        "normalize" => normalize(k), "regmodel" => regmodel(k),
        "beta" => beta(k), "is_beta_estim" => is_beta_estim(k),
        "F" => F(k), "T" => T(k), "M" => M(k), "z" => z(k))
    if d["noise_model"] == "nugget"
        d["nugget"] = nugget(k)
        d["is_nugget_estim"] = is_nugget_estim(k)
    elseif d["noise_model"] == "heterogeneous"
        d["noise"] = noise(k)
    end
    return d
end

function log_likelihood_fun(k::Kriging, theta::Vector{Float64};
                             return_grad::Bool=false,
                             bench::Bool=false)
    n = length(theta)
    ll = Ref{Float64}(0.0)
    grad = return_grad ? Vector{Float64}(undef, n) : Float64[]
    ret = ccall(dlsym(_lk(), :lk_kriging_log_likelihood_fun), Cint,
                (Ptr{Nothing}, Ptr{Float64}, Cint, Cint, Cint,
                 Ptr{Float64}, Ptr{Float64}),
                k.ptr, theta, n, return_grad ? 1 : 0, bench ? 1 : 0,
                ll, return_grad ? grad : C_NULL)
    _check_error(ret)
    return (ll=ll[], grad=return_grad ? grad : nothing)
end

function leave_one_out_fun(k::Kriging, theta::Vector{Float64};
                            return_grad::Bool=false,
                            bench::Bool=false)
    n = length(theta)
    loo = Ref{Float64}(0.0)
    grad = return_grad ? Vector{Float64}(undef, n) : Float64[]
    ret = ccall(dlsym(_lk(), :lk_kriging_leave_one_out_fun), Cint,
                (Ptr{Nothing}, Ptr{Float64}, Cint, Cint, Cint, Ptr{Float64}, Ptr{Float64}),
                k.ptr, theta, n, return_grad ? 1 : 0, bench ? 1 : 0, loo, return_grad ? grad : C_NULL)
    _check_error(ret)
    return (loo=loo[], grad=return_grad ? grad : nothing)
end

function log_marg_post_fun(k::Kriging, theta::Vector{Float64};
                            return_grad::Bool=false,
                            bench::Bool=false)
    n = length(theta)
    lmp = Ref{Float64}(0.0)
    grad = return_grad ? Vector{Float64}(undef, n) : Float64[]
    ret = ccall(dlsym(_lk(), :lk_kriging_log_marg_post_fun), Cint,
                (Ptr{Nothing}, Ptr{Float64}, Cint, Cint, Cint, Ptr{Float64}, Ptr{Float64}),
                k.ptr, theta, n, return_grad ? 1 : 0, bench ? 1 : 0, lmp, return_grad ? grad : C_NULL)
    _check_error(ret)
    return (lmp=lmp[], grad=return_grad ? grad : nothing)
end

"""
    log_likelihood(k::Kriging; method="exact")

Log-likelihood at the fitted parameters; `method`: `"exact"` (default),
`"vecchia"` (requires a `method="vecchia"` fit) or `"nystrom"` (requires a
`method="nystrom"` fit).
"""
function log_likelihood(k::Kriging; method::String="exact")
    ll = Ref{Float64}(0.0)
    _check_error(ccall(dlsym(_lk(), :lk_kriging_log_likelihood_method), Cint,
                       (Ptr{Nothing}, Cstring, Ptr{Float64}), k.ptr, method, ll))
    return ll[]
end

"""
    leave_one_out(k::Kriging; method="exact")

Leave-one-out criterion at the fitted parameters; `method`: `"exact"`
(default), `"vecchia"` (requires a `method="vecchia"` fit) or `"nystrom"`
(requires a `method="nystrom"` fit): LOO under the approximate joint law.
"""
function leave_one_out(k::Kriging; method::String="exact")
    loo = Ref{Float64}(0.0)
    _check_error(ccall(dlsym(_lk(), :lk_kriging_leave_one_out_method), Cint,
                       (Ptr{Nothing}, Cstring, Ptr{Float64}), k.ptr, method, loo))
    return loo[]
end

"""
    log_marg_post(k::Kriging; method="exact")

Log-marginal posterior at the fitted parameters; `method`: `"exact"`
(default), `"vecchia"` or `"nystrom"` (same requirements as `leave_one_out`).
"""
function log_marg_post(k::Kriging; method::String="exact")
    lmp = Ref{Float64}(0.0)
    _check_error(ccall(dlsym(_lk(), :lk_kriging_log_marg_post_method), Cint,
                       (Ptr{Nothing}, Cstring, Ptr{Float64}), k.ptr, method, lmp))
    return lmp[]
end

function leave_one_out_vec(k::Kriging, theta::Vector{Float64}; method::String="exact")
    n_theta = length(theta)
    n_ref = Ref{Cint}(0)
    # query size
    ccall(dlsym(_lk(), :lk_kriging_get_y), Cint,
          (Ptr{Nothing}, Ptr{Float64}, Ptr{Cint}), k.ptr, C_NULL, n_ref)
    n_obs = n_ref[]
    yhat = Vector{Float64}(undef, n_obs)
    stderr_out = Vector{Float64}(undef, n_obs)
    ret = ccall(dlsym(_lk(), :lk_kriging_leave_one_out_vec_method), Cint,
                (Ptr{Nothing}, Ptr{Float64}, Cint, Cstring, Ptr{Float64}, Ptr{Float64}),
                k.ptr, theta, n_theta, method, yhat, stderr_out)
    _check_error(ret)
    return (yhat=yhat, stderr=stderr_out)
end

function cov_mat(k::Kriging, X1::Matrix{Float64}, X2::Matrix{Float64})
    n1, d1 = size(X1)
    n2, d2 = size(X2)
    @assert d1 == d2
    out = Matrix{Float64}(undef, n1, n2)
    ret = ccall(dlsym(_lk(), :lk_kriging_cov_mat), Cint,
                (Ptr{Nothing}, Ptr{Float64}, Cint, Cint, Ptr{Float64}, Cint, Cint, Ptr{Float64}),
                k.ptr, X1, n1, d1, X2, n2, d2, out)
    _check_error(ret)
    return out
end

# Kriging getters
function kernel(k::Kriging)
    return unsafe_string(ccall(dlsym(_lk(), :lk_kriging_kernel), Cstring, (Ptr{Nothing},), k.ptr))
end

function optim(k::Kriging)
    return unsafe_string(ccall(dlsym(_lk(), :lk_kriging_optim), Cstring, (Ptr{Nothing},), k.ptr))
end

function objective(k::Kriging)
    return unsafe_string(ccall(dlsym(_lk(), :lk_kriging_objective), Cstring, (Ptr{Nothing},), k.ptr))
end

"""
    chol_jitter(k) / model_chol_jitter(k)

Diagonal jitter of the fit (`log_likelihood`) and of the committed model
(`predict`, `simulate`, `update!`), saved with the model; the global setting
for the next fits is `get_chol_jitter()` (docs/dev/CholJitter.md).
"""
chol_jitter(k::Kriging) = ccall(dlsym(_lk(), :lk_kriging_chol_jitter), Cdouble, (Ptr{Nothing},), k.ptr)
model_chol_jitter(k::Kriging) = ccall(dlsym(_lk(), :lk_kriging_model_chol_jitter), Cdouble, (Ptr{Nothing},), k.ptr)

function nystrom_rank(k::Kriging)
    return Int(ccall(dlsym(_lk(), :lk_kriging_nystrom_rank), Cint, (Ptr{Nothing},), k.ptr))
end

function vecchia_neighbors(k::Kriging)
    return Int(ccall(dlsym(_lk(), :lk_kriging_vecchia_neighbors), Cint, (Ptr{Nothing},), k.ptr))
end

"""
    method(k::Kriging) -> String

Fit method of the model: `"exact"`, `"vecchia(m)"` or `"nystrom(k)"`.
"""
function method(k::Kriging)
    return unsafe_string(ccall(dlsym(_lk(), :lk_kriging_method), Cstring, (Ptr{Nothing},), k.ptr))
end

function normalize(k::Kriging)
    return ccall(dlsym(_lk(), :lk_kriging_is_normalize), Cint, (Ptr{Nothing},), k.ptr) != 0
end

function regmodel(k::Kriging)
    return unsafe_string(ccall(dlsym(_lk(), :lk_kriging_regmodel), Cstring, (Ptr{Nothing},), k.ptr))
end

function _get_vec(sym::Symbol, ptr::Ptr{Nothing})
    n = Ref{Cint}(0)
    ccall(dlsym(_lk(), sym), Cint, (Ptr{Nothing}, Ptr{Float64}, Ptr{Cint}), ptr, C_NULL, n)
    out = Vector{Float64}(undef, n[])
    ccall(dlsym(_lk(), sym), Cint, (Ptr{Nothing}, Ptr{Float64}, Ptr{Cint}), ptr, out, n)
    return out
end

function _get_mat(sym::Symbol, ptr::Ptr{Nothing})
    n = Ref{Cint}(0)
    d = Ref{Cint}(0)
    ccall(dlsym(_lk(), sym), Cint, (Ptr{Nothing}, Ptr{Float64}, Ptr{Cint}, Ptr{Cint}), ptr, C_NULL, n, d)
    out = Matrix{Float64}(undef, n[], d[])
    ccall(dlsym(_lk(), sym), Cint, (Ptr{Nothing}, Ptr{Float64}, Ptr{Cint}, Ptr{Cint}), ptr, out, n, d)
    return out
end

function _get_rowvec(sym::Symbol, ptr::Ptr{Nothing})
    d = Ref{Cint}(0)
    ccall(dlsym(_lk(), sym), Cint, (Ptr{Nothing}, Ptr{Float64}, Ptr{Cint}), ptr, C_NULL, d)
    out = Vector{Float64}(undef, d[])
    ccall(dlsym(_lk(), sym), Cint, (Ptr{Nothing}, Ptr{Float64}, Ptr{Cint}), ptr, out, d)
    return out
end

X(k::Kriging) = _get_mat(:lk_kriging_get_X, k.ptr)
centerX(k::Kriging) = _get_rowvec(:lk_kriging_get_centerX, k.ptr)
scaleX(k::Kriging) = _get_rowvec(:lk_kriging_get_scaleX, k.ptr)
y(k::Kriging) = _get_vec(:lk_kriging_get_y, k.ptr)
centerY(k::Kriging) = ccall(dlsym(_lk(), :lk_kriging_get_centerY), Float64, (Ptr{Nothing},), k.ptr)
scaleY(k::Kriging) = ccall(dlsym(_lk(), :lk_kriging_get_scaleY), Float64, (Ptr{Nothing},), k.ptr)
F(k::Kriging) = _get_mat(:lk_kriging_get_F, k.ptr)
T(k::Kriging) = _get_mat(:lk_kriging_get_T, k.ptr)
M(k::Kriging) = _get_mat(:lk_kriging_get_M, k.ptr)
z(k::Kriging) = _get_vec(:lk_kriging_get_z, k.ptr)
beta(k::Kriging) = _get_vec(:lk_kriging_get_beta, k.ptr)
theta(k::Kriging) = _get_vec(:lk_kriging_get_theta, k.ptr)
sigma2(k::Kriging) = ccall(dlsym(_lk(), :lk_kriging_get_sigma2), Float64, (Ptr{Nothing},), k.ptr)
is_beta_estim(k::Kriging) = ccall(dlsym(_lk(), :lk_kriging_is_beta_estim), Cint, (Ptr{Nothing},), k.ptr) != 0
is_theta_estim(k::Kriging) = ccall(dlsym(_lk(), :lk_kriging_is_theta_estim), Cint, (Ptr{Nothing},), k.ptr) != 0
is_sigma2_estim(k::Kriging) = ccall(dlsym(_lk(), :lk_kriging_is_sigma2_estim), Cint, (Ptr{Nothing},), k.ptr) != 0
noise_model(k::Kriging) = unsafe_string(ccall(dlsym(_lk(), :lk_kriging_noise_model), Cstring, (Ptr{Nothing},), k.ptr))
nugget(k::Kriging) = ccall(dlsym(_lk(), :lk_kriging_get_nugget), Float64, (Ptr{Nothing},), k.ptr)
is_nugget_estim(k::Kriging) = ccall(dlsym(_lk(), :lk_kriging_is_nugget_estim), Cint, (Ptr{Nothing},), k.ptr) != 0
noise(k::Kriging) = _get_vec(:lk_kriging_get_noise, k.ptr)

# ─── WarpKriging ──────────────────────────────────────────────────

mutable struct WarpKriging
    ptr::Ptr{Nothing}

    function WarpKriging(ptr::Ptr{Nothing})
        obj = new(ptr)
        finalizer(obj) do o
            if o.ptr != C_NULL
                ccall(dlsym(_lk(), :lk_warp_kriging_delete), Nothing, (Ptr{Nothing},), o.ptr)
                o.ptr = C_NULL
            end
        end
        return obj
    end
end

function WarpKriging(warping::Vector{String}, kernel::String="gauss")
    ptrs = [Base.unsafe_convert(Cstring, s) for s in warping]
    GC.@preserve warping begin
        ptr = ccall(dlsym(_lk(), :lk_warp_kriging_new), Ptr{Nothing},
                    (Ptr{Cstring}, Cint, Cstring),
                    ptrs, length(warping), kernel)
    end
    return WarpKriging(_check_ptr(ptr))
end

# Merge the `parameters` dict (optimiser knobs) with numeric `theta` /
# `warp_params` seeds into a single Dict{String,String}. Numeric seeds are
# passed to the C binding as whitespace-separated number lists, consistent
# with the Julia WarpKriging string-map parameter convention.
function _wk_param_dict(parameters, theta, warp_params; key::String="warp_params")
    d = Dict{String,String}()
    if parameters !== nothing
        for (k, v) in parameters
            d[String(k)] = v isa AbstractString ? String(v) :
                           join(Float64.(vec(collect(v))), " ")
        end
    end
    theta       === nothing || (d["theta"]       = join(Float64.(collect(theta)), " "))
    warp_params === nothing || (d[key] = join(Float64.(collect(warp_params)), " "))
    return d
end

# WarpKriging / MLPKriging take `method` for API consistency with Kriging,
# but only the exact covariance is implemented for them.
function _check_exact_method(method::String, cls::String)
    method == "exact" || throw(ArgumentError("$cls: method \"$method\" is not implemented (only \"exact\" is)"))
    return nothing
end

function WarpKriging(y::Vector{Float64}, X::Matrix{Float64},
                     warping::Vector{String}, kernel::String="gauss";
                     regmodel::String="constant",
                     normalize::Bool=false,
                     optim::String="BFGS",
                     objective::String="LL",
                     parameters::Union{Nothing,AbstractDict}=nothing,
                     theta::Union{Nothing,AbstractVector}=nothing,
                     warp_params::Union{Nothing,AbstractVector}=nothing,
                     noise::Union{Nothing,Vector{Float64}}=nothing,
                     method::String="exact")
    _check_exact_method(method, "WarpKriging")
    n, d = size(X)
    @assert length(y) == n
    @assert length(warping) == d || length(warping) == 1
    ptrs = [Base.unsafe_convert(Cstring, s) for s in warping]
    parameters = _wk_param_dict(parameters, theta, warp_params)
    n_params = length(parameters)
    if noise !== nothing
        if n_params > 0
            keys_arr = collect(keys(parameters))
            vals_arr = [parameters[k] for k in keys_arr]
            keys_c = [Base.unsafe_convert(Cstring, k) for k in keys_arr]
            vals_c = [Base.unsafe_convert(Cstring, v) for v in vals_arr]
            GC.@preserve warping keys_arr vals_arr begin
                ptr = ccall(dlsym(_lk(), :lk_warp_kriging_new_fit_noise), Ptr{Nothing},
                            (Ptr{Float64}, Cint,
                             Ptr{Float64}, Cint,
                             Ptr{Float64}, Cint, Cint,
                             Ptr{Cstring}, Cint,
                             Cstring, Cstring, Cint, Cstring, Cstring,
                             Ptr{Cstring}, Ptr{Cstring}, Cint),
                            y, n, noise, length(noise), X, n, d,
                            ptrs, length(warping),
                            kernel, regmodel, normalize ? 1 : 0, optim, objective,
                            keys_c, vals_c, n_params)
            end
        else
            GC.@preserve warping begin
                ptr = ccall(dlsym(_lk(), :lk_warp_kriging_new_fit_noise), Ptr{Nothing},
                            (Ptr{Float64}, Cint,
                             Ptr{Float64}, Cint,
                             Ptr{Float64}, Cint, Cint,
                             Ptr{Cstring}, Cint,
                             Cstring, Cstring, Cint, Cstring, Cstring,
                             Ptr{Cstring}, Ptr{Cstring}, Cint),
                            y, n, noise, length(noise), X, n, d,
                            ptrs, length(warping),
                            kernel, regmodel, normalize ? 1 : 0, optim, objective,
                            C_NULL, C_NULL, 0)
            end
        end
    elseif n_params > 0
        keys_arr = collect(keys(parameters))
        vals_arr = [parameters[k] for k in keys_arr]
        keys_c = [Base.unsafe_convert(Cstring, k) for k in keys_arr]
        vals_c = [Base.unsafe_convert(Cstring, v) for v in vals_arr]
        GC.@preserve warping keys_arr vals_arr begin
            ptr = ccall(dlsym(_lk(), :lk_warp_kriging_new_fit), Ptr{Nothing},
                        (Ptr{Float64}, Cint,
                         Ptr{Float64}, Cint, Cint,
                         Ptr{Cstring}, Cint,
                         Cstring, Cstring, Cint, Cstring, Cstring,
                         Ptr{Cstring}, Ptr{Cstring}, Cint),
                        y, n, X, n, d,
                        ptrs, length(warping),
                        kernel, regmodel, normalize ? 1 : 0, optim, objective,
                        keys_c, vals_c, n_params)
        end
    else
        GC.@preserve warping begin
            ptr = ccall(dlsym(_lk(), :lk_warp_kriging_new_fit), Ptr{Nothing},
                        (Ptr{Float64}, Cint,
                         Ptr{Float64}, Cint, Cint,
                         Ptr{Cstring}, Cint,
                         Cstring, Cstring, Cint, Cstring, Cstring,
                         Ptr{Cstring}, Ptr{Cstring}, Cint),
                        y, n, X, n, d,
                        ptrs, length(warping),
                        kernel, regmodel, normalize ? 1 : 0, optim, objective,
                        C_NULL, C_NULL, 0)
        end
    end
    return WarpKriging(_check_ptr(ptr))
end

function Base.copy(wk::WarpKriging)
    ptr = ccall(dlsym(_lk(), :lk_warp_kriging_copy), Ptr{Nothing}, (Ptr{Nothing},), wk.ptr)
    return WarpKriging(_check_ptr(ptr))
end

function save(wk::WarpKriging, filename::String)
    ret = ccall(dlsym(_lk(), :lk_warp_kriging_save), Cint, (Ptr{Nothing}, Cstring), wk.ptr, filename)
    _check_error(ret)
end

function load_warp_kriging(filename::String)
    ptr = ccall(dlsym(_lk(), :lk_warp_kriging_load), Ptr{Nothing}, (Cstring,), filename)
    return WarpKriging(_check_ptr(ptr))
end

function fit!(wk::WarpKriging, y::Vector{Float64}, X::Matrix{Float64};
              regmodel::String="constant",
              normalize::Bool=false,
              optim::String="BFGS",
              objective::String="LL",
              parameters::Union{Nothing,AbstractDict}=nothing,
              theta::Union{Nothing,AbstractVector}=nothing,
              warp_params::Union{Nothing,AbstractVector}=nothing,
              noise::Union{Nothing,Vector{Float64}}=nothing,
              method::String="exact")
    _check_exact_method(method, "WarpKriging")
    n, d = size(X)
    @assert length(y) == n
    parameters = _wk_param_dict(parameters, theta, warp_params)
    n_params = length(parameters)
    if noise !== nothing
        if n_params > 0
            keys_arr = collect(keys(parameters))
            vals_arr = [parameters[k] for k in keys_arr]
            keys_c = [Base.unsafe_convert(Cstring, k) for k in keys_arr]
            vals_c = [Base.unsafe_convert(Cstring, v) for v in vals_arr]
            GC.@preserve keys_arr vals_arr begin
                ret = ccall(dlsym(_lk(), :lk_warp_kriging_fit_noise), Cint,
                            (Ptr{Nothing}, Ptr{Float64}, Cint,
                             Ptr{Float64}, Cint,
                             Ptr{Float64}, Cint, Cint,
                             Cstring, Cint, Cstring, Cstring,
                             Ptr{Cstring}, Ptr{Cstring}, Cint),
                            wk.ptr, y, n, noise, length(noise), X, n, d,
                            regmodel, normalize ? 1 : 0, optim, objective,
                            keys_c, vals_c, n_params)
            end
        else
            ret = ccall(dlsym(_lk(), :lk_warp_kriging_fit_noise), Cint,
                        (Ptr{Nothing}, Ptr{Float64}, Cint,
                         Ptr{Float64}, Cint,
                         Ptr{Float64}, Cint, Cint,
                         Cstring, Cint, Cstring, Cstring,
                         Ptr{Cstring}, Ptr{Cstring}, Cint),
                        wk.ptr, y, n, noise, length(noise), X, n, d,
                        regmodel, normalize ? 1 : 0, optim, objective,
                        C_NULL, C_NULL, 0)
        end
    elseif n_params > 0
        keys_arr = collect(keys(parameters))
        vals_arr = [parameters[k] for k in keys_arr]
        keys_c = [Base.unsafe_convert(Cstring, k) for k in keys_arr]
        vals_c = [Base.unsafe_convert(Cstring, v) for v in vals_arr]
        GC.@preserve keys_arr vals_arr begin
            ret = ccall(dlsym(_lk(), :lk_warp_kriging_fit), Cint,
                        (Ptr{Nothing}, Ptr{Float64}, Cint, Ptr{Float64}, Cint, Cint,
                         Cstring, Cint, Cstring, Cstring,
                         Ptr{Cstring}, Ptr{Cstring}, Cint),
                        wk.ptr, y, n, X, n, d,
                        regmodel, normalize ? 1 : 0, optim, objective,
                        keys_c, vals_c, n_params)
        end
    else
        ret = ccall(dlsym(_lk(), :lk_warp_kriging_fit), Cint,
                    (Ptr{Nothing}, Ptr{Float64}, Cint, Ptr{Float64}, Cint, Cint,
                     Cstring, Cint, Cstring, Cstring,
                     Ptr{Cstring}, Ptr{Cstring}, Cint),
                    wk.ptr, y, n, X, n, d,
                    regmodel, normalize ? 1 : 0, optim, objective,
                    C_NULL, C_NULL, 0)
    end
    _check_error(ret)
    return wk
end

function predict(wk::WarpKriging, X_n::Matrix{Float64};
                 return_stdev::Bool=true,
                 return_cov::Bool=false,
                 return_deriv::Bool=false)
    m, d = size(X_n)
    mean_out = Vector{Float64}(undef, m)
    stdev_out = return_stdev ? Vector{Float64}(undef, m) : Float64[]
    cov_out = return_cov ? Matrix{Float64}(undef, m, m) : Matrix{Float64}(undef, 0, 0)
    mean_deriv_out = return_deriv ? Matrix{Float64}(undef, m, d) : Matrix{Float64}(undef, 0, 0)
    stdev_deriv_out = return_deriv ? Matrix{Float64}(undef, m, d) : Matrix{Float64}(undef, 0, 0)

    ret = ccall(dlsym(_lk(), :lk_warp_kriging_predict), Cint,
                (Ptr{Nothing}, Ptr{Float64}, Cint, Cint,
                 Cint, Cint, Cint,
                 Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}),
                wk.ptr, X_n, m, d,
                return_stdev ? 1 : 0, return_cov ? 1 : 0, return_deriv ? 1 : 0,
                mean_out,
                return_stdev ? stdev_out : C_NULL,
                return_cov ? cov_out : C_NULL,
                return_deriv ? mean_deriv_out : C_NULL,
                return_deriv ? stdev_deriv_out : C_NULL)
    _check_error(ret)
    return (mean=mean_out,
            stdev=return_stdev ? stdev_out : nothing,
            cov=return_cov ? cov_out : nothing,
            mean_deriv=return_deriv ? mean_deriv_out : nothing,
            stdev_deriv=return_deriv ? stdev_deriv_out : nothing)
end

# simulate's with_noise for WarpKriging / MLPKriging: nothing (no noise), a
# scalar or a vector of noise variances. A Bool is rejected (it is a Real in
# Julia, and there is no fitted-nugget shortcut for these models).
function _with_noise_variances(with_noise)
    with_noise === nothing && return nothing
    with_noise isa Bool && error("simulate: with_noise must hold noise variances, not a Bool")
    return with_noise isa Real ? [Float64(with_noise)] : with_noise
end

"""
    simulate(wk::WarpKriging, nsim, seed, X_n; will_update=false, with_noise=nothing)

`with_noise`: observation-noise VARIANCES (raw y scale, like the fit's
`noise`), a scalar or one per row of `X_n`; `nothing` (default) adds no noise.
Independent N(0, `with_noise`) draws are added to the simulated latent process
(and again by `update_simulate` when `will_update=true`); negative / NaN values
raise. There is no fitted-nugget shortcut (unlike `Kriging`'s `with_nugget`).
"""
function simulate(wk::WarpKriging, nsim::Int, seed::Int, X_n::Matrix{Float64};
                  will_update::Bool=false,
                  with_noise::Union{Nothing,Real,Vector{Float64}}=nothing)
    m, d = size(X_n)
    sim_out = Matrix{Float64}(undef, m, nsim)
    noise_v = _with_noise_variances(with_noise)
    noise_ptr = noise_v === nothing ? C_NULL : noise_v  # GC-rooted by ccall
    noise_n = noise_v === nothing ? 0 : length(noise_v)
    ret = ccall(dlsym(_lk(), :lk_warp_kriging_simulate), Cint,
                (Ptr{Nothing}, Cint, Cint, Ptr{Float64}, Cint, Cint,
                 Ptr{Float64}, Cint, Cint, Ptr{Float64}),
                wk.ptr, nsim, seed, X_n, m, d,
                noise_ptr, noise_n, will_update ? 1 : 0, sim_out)
    _check_error(ret)
    return sim_out
end

function update_simulate(wk::WarpKriging, y_u::Vector{Float64}, X_u::Matrix{Float64};
                         noise_u::Union{Nothing,Vector{Float64}}=nothing)
    n, d = size(X_u)
    @assert length(y_u) == n
    nu = noise_u === nothing ? C_NULL : noise_u
    nu_n = noise_u === nothing ? 0 : length(noise_u)
    nsim_out = Ref{Cint}(0)
    m_out = Ref{Cint}(0)
    ret = ccall(dlsym(_lk(), :lk_warp_kriging_update_simulate), Cint,
                (Ptr{Nothing}, Ptr{Float64}, Cint, Ptr{Float64}, Cint, Cint,
                 Ptr{Float64}, Cint, Ptr{Float64}, Ptr{Cint}, Ptr{Cint}),
                wk.ptr, y_u, n, X_u, n, d, nu, nu_n, C_NULL, nsim_out, m_out)
    _check_error(ret)
    sim = Matrix{Float64}(undef, m_out[], nsim_out[])
    ret = ccall(dlsym(_lk(), :lk_warp_kriging_update_simulate), Cint,
                (Ptr{Nothing}, Ptr{Float64}, Cint, Ptr{Float64}, Cint, Cint,
                 Ptr{Float64}, Cint, Ptr{Float64}, Ptr{Cint}, Ptr{Cint}),
                wk.ptr, y_u, n, X_u, n, d, nu, nu_n, sim, nsim_out, m_out)
    _check_error(ret)
    return sim
end

function update!(wk::WarpKriging, y_u::Vector{Float64}, X_u::Matrix{Float64};
                refit::Bool=true,
                noise_u::Union{Nothing,Vector{Float64}}=nothing)
    n, d = size(X_u)
    @assert length(y_u) == n
    nu = noise_u === nothing ? C_NULL : noise_u
    nu_n = noise_u === nothing ? 0 : length(noise_u)
    ret = ccall(dlsym(_lk(), :lk_warp_kriging_update), Cint,
                (Ptr{Nothing}, Ptr{Float64}, Cint, Ptr{Float64}, Cint, Cint, Cint, Ptr{Float64}, Cint),
                wk.ptr, y_u, n, X_u, n, d, refit ? 1 : 0, nu, nu_n)
    _check_error(ret)
    return wk
end

function summary(wk::WarpKriging)
    s = ccall(dlsym(_lk(), :lk_warp_kriging_summary), Cstring, (Ptr{Nothing},), wk.ptr)
    return unsafe_string(s)
end

function log_likelihood(wk::WarpKriging)
    return ccall(dlsym(_lk(), :lk_warp_kriging_log_likelihood), Float64, (Ptr{Nothing},), wk.ptr)
end

function log_likelihood_fun(wk::WarpKriging, theta::Vector{Float64};
                             return_grad::Bool=false)
    n = length(theta)
    ll = Ref{Float64}(0.0)
    grad = return_grad ? Vector{Float64}(undef, n) : Float64[]
    ret = ccall(dlsym(_lk(), :lk_warp_kriging_log_likelihood_fun), Cint,
                (Ptr{Nothing}, Ptr{Float64}, Cint, Cint,
                 Ptr{Float64}, Ptr{Float64}),
                wk.ptr, theta, n, return_grad ? 1 : 0,
                ll, return_grad ? grad : C_NULL)
    _check_error(ret)
    return (ll=ll[], grad=return_grad ? grad : nothing)
end

kernel(wk::WarpKriging) = unsafe_string(ccall(dlsym(_lk(), :lk_warp_kriging_kernel), Cstring, (Ptr{Nothing},), wk.ptr))
normalize(wk::WarpKriging) = ccall(dlsym(_lk(), :lk_warp_kriging_get_normalize), Cint, (Ptr{Nothing},), wk.ptr) != 0
regmodel(wk::WarpKriging) = unsafe_string(ccall(dlsym(_lk(), :lk_warp_kriging_get_regmodel), Cstring, (Ptr{Nothing},), wk.ptr))
is_fitted(wk::WarpKriging) = ccall(dlsym(_lk(), :lk_warp_kriging_is_fitted), Cint, (Ptr{Nothing},), wk.ptr) != 0
feature_dim(wk::WarpKriging) = Int(ccall(dlsym(_lk(), :lk_warp_kriging_feature_dim), Cint, (Ptr{Nothing},), wk.ptr))
X(wk::WarpKriging) = _get_mat(:lk_warp_kriging_get_X, wk.ptr)
centerX(wk::WarpKriging) = _get_rowvec(:lk_warp_kriging_get_centerX, wk.ptr)
scaleX(wk::WarpKriging) = _get_rowvec(:lk_warp_kriging_get_scaleX, wk.ptr)
y(wk::WarpKriging) = _get_vec(:lk_warp_kriging_get_y, wk.ptr)
centerY(wk::WarpKriging) = ccall(dlsym(_lk(), :lk_warp_kriging_get_centerY), Float64, (Ptr{Nothing},), wk.ptr)
scaleY(wk::WarpKriging) = ccall(dlsym(_lk(), :lk_warp_kriging_get_scaleY), Float64, (Ptr{Nothing},), wk.ptr)
F(wk::WarpKriging) = _get_mat(:lk_warp_kriging_get_F, wk.ptr)
T(wk::WarpKriging) = _get_mat(:lk_warp_kriging_get_T, wk.ptr)
M(wk::WarpKriging) = _get_mat(:lk_warp_kriging_get_M, wk.ptr)
z(wk::WarpKriging) = _get_vec(:lk_warp_kriging_get_z, wk.ptr)
beta(wk::WarpKriging) = _get_vec(:lk_warp_kriging_get_beta, wk.ptr)
theta(wk::WarpKriging) = _get_vec(:lk_warp_kriging_get_theta, wk.ptr)
sigma2(wk::WarpKriging) = ccall(dlsym(_lk(), :lk_warp_kriging_get_sigma2), Float64, (Ptr{Nothing},), wk.ptr)
noise(wk::WarpKriging) = _get_vec(:lk_warp_kriging_get_noise, wk.ptr)
warp_params(wk::WarpKriging) = _get_vec(:lk_warp_kriging_get_warp_params, wk.ptr)
optim(wk::WarpKriging) = unsafe_string(ccall(dlsym(_lk(), :lk_warp_kriging_get_optim), Cstring, (Ptr{Nothing},), wk.ptr))
objective(wk::WarpKriging) = unsafe_string(ccall(dlsym(_lk(), :lk_warp_kriging_get_objective), Cstring, (Ptr{Nothing},), wk.ptr))
chol_jitter(wk::WarpKriging) = ccall(dlsym(_lk(), :lk_warp_kriging_chol_jitter), Cdouble, (Ptr{Nothing},), wk.ptr)
model_chol_jitter(wk::WarpKriging) = ccall(dlsym(_lk(), :lk_warp_kriging_model_chol_jitter), Cdouble, (Ptr{Nothing},), wk.ptr)
method(::WarpKriging) = "exact"  # only the exact covariance is implemented

function cov_mat(wk::WarpKriging, X1::Matrix{Float64}, X2::Matrix{Float64})
    n1, d1 = size(X1)
    n2, d2 = size(X2)
    @assert d1 == d2
    out = Matrix{Float64}(undef, n1, n2)
    ret = ccall(dlsym(_lk(), :lk_warp_kriging_cov_mat), Cint,
                (Ptr{Nothing}, Ptr{Float64}, Cint, Cint, Ptr{Float64}, Cint, Cint, Ptr{Float64}),
                wk.ptr, X1, n1, d1, X2, n2, d2, out)
    _check_error(ret)
    return out
end

function warping(wk::WarpKriging)
    n_ref = Ref{Cint}(0)
    ret = ccall(dlsym(_lk(), :lk_warp_kriging_get_warping), Cint,
                (Ptr{Nothing}, Ptr{Ptr{Cchar}}, Ptr{Cint}),
                wk.ptr, C_NULL, n_ref)
    _check_error(ret)
    n = n_ref[]
    ptrs = Vector{Ptr{Cchar}}(undef, n)
    ret = ccall(dlsym(_lk(), :lk_warp_kriging_get_warping), Cint,
                (Ptr{Nothing}, Ptr{Ptr{Cchar}}, Ptr{Cint}),
                wk.ptr, ptrs, n_ref)
    _check_error(ret)
    return [unsafe_string(p) for p in ptrs]
end

# ─── WarpKriging: String column encoding helpers ─────────────────

"""
    encode_string_columns(X::Matrix, warping::Vector{String})

Detect string columns in a mixed-type matrix, encode them as integers
0..L-1, and rewrite warping specs to include level names.
Returns `(X_num::Matrix{Float64}, warping_out::Vector{String})`.
"""
function encode_string_columns(X::Matrix, warping::Vector{String})
    n, d = size(X)
    X_num = Matrix{Float64}(undef, n, d)
    warping_out = copy(warping)

    for j in 1:d
        col = X[:, j]
        if eltype(col) <: AbstractString || any(x -> x isa AbstractString, col)
            str_vals = String.(col)
            labels = sort(unique(str_vals))
            label_map = Dict(lab => i - 1 for (i, lab) in enumerate(labels))
            X_num[:, j] = Float64[label_map[v] for v in str_vals]

            spec = strip(warping_out[j])
            spec_lower = lowercase(spec)
            names_str = "[" * join(["\"$lab\"" for lab in labels], ",") * "]"

            if startswith(spec_lower, "categorical")
                embed_dim = 2
                m = match(r"\(([^)]*)\)", spec)
                if m !== nothing && !isempty(m.captures[1])
                    parts = strip.(split(m.captures[1], ","))
                    if length(parts) >= 2
                        embed_dim = parse(Int, parts[end])
                    end
                end
                warping_out[j] = "categorical($(names_str),$(embed_dim))"
            elseif startswith(spec_lower, "ordinal")
                warping_out[j] = "ordinal($(names_str))"
            else
                error("Column $j contains strings but warping spec '$spec' is not 'categorical' or 'ordinal'")
            end
        else
            X_num[:, j] = Float64.(col)
        end
    end

    return X_num, warping_out
end

function _has_string_columns(X::Matrix)
    for j in 1:size(X, 2)
        if any(x -> x isa AbstractString, X[:, j])
            return true
        end
    end
    return false
end

# Constructor accepting mixed-type Matrix{Any}
function WarpKriging(y::Vector{Float64}, X::Matrix{Any},
                     warping::Vector{String}, kernel::String="gauss";
                     kwargs...)
    X_num, warping_enc = encode_string_columns(X, warping)
    return WarpKriging(y, X_num, warping_enc, kernel; kwargs...)
end

# fit! accepting mixed-type Matrix{Any}
function fit!(wk::WarpKriging, y::Vector{Float64}, X::Matrix{Any}; kwargs...)
    X_num, _ = encode_string_columns(X, warping(wk))
    return fit!(wk, y, X_num; kwargs...)
end

# predict accepting mixed-type Matrix{Any}
function predict(wk::WarpKriging, X_n::Matrix{Any}; kwargs...)
    X_num, _ = encode_string_columns(X_n, warping(wk))
    return predict(wk, X_num; kwargs...)
end

# simulate accepting mixed-type Matrix{Any}
function simulate(wk::WarpKriging, nsim::Int, seed::Int, X_n::Matrix{Any}; kwargs...)
    X_num, _ = encode_string_columns(X_n, warping(wk))
    return simulate(wk, nsim, seed, X_num; kwargs...)
end

# nsim / seed as keywords with their defaults (as in Python / R)
simulate(wk::WarpKriging, X_n::AbstractMatrix; nsim::Int=1, seed::Int=123, kwargs...) =
    simulate(wk, nsim, seed, X_n; kwargs...)

# update! accepting mixed-type Matrix{Any}
function update!(wk::WarpKriging, y_u::Vector{Float64}, X_u::Matrix{Any})
    X_num, _ = encode_string_columns(X_u, warping(wk))
    return update!(wk, y_u, X_num)
end

# ─── MLPKriging ──────────────────────────────────────────────────

mutable struct MLPKriging
    ptr::Ptr{Nothing}

    function MLPKriging(ptr::Ptr{Nothing})
        obj = new(ptr)
        finalizer(obj) do o
            if o.ptr != C_NULL
                ccall(dlsym(_lk(), :lk_mlp_kriging_delete), Nothing, (Ptr{Nothing},), o.ptr)
                o.ptr = C_NULL
            end
        end
        return obj
    end
end

function MLPKriging(hidden_dims::Vector{Int}, d_out::Int=2;
                    activation::String="selu", kernel::String="gauss")
    c_dims = Cint.(hidden_dims)
    ptr = ccall(dlsym(_lk(), :lk_mlp_kriging_new), Ptr{Nothing},
                (Ptr{Cint}, Cint, Cint, Cstring, Cstring),
                c_dims, length(c_dims), d_out, activation, kernel)
    return MLPKriging(_check_ptr(ptr))
end

function MLPKriging(y::Vector{Float64}, X::Matrix{Float64},
                    hidden_dims::Vector{Int}, d_out::Int=2;
                    activation::String="selu", kernel::String="gauss",
                    regmodel::String="constant",
                    normalize::Bool=false,
                    optim::String="BFGS4",
                    objective::String="LL",
                    parameters::Union{Nothing,AbstractDict}=nothing,
                    theta::Union{Nothing,AbstractVector}=nothing,
                    mlp_params::Union{Nothing,AbstractVector}=nothing,
                    method::String="exact")
    _check_exact_method(method, "MLPKriging")
    n, d = size(X)
    @assert length(y) == n
    c_dims = Cint.(hidden_dims)
    parameters = _wk_param_dict(parameters, theta, mlp_params; key="mlp_params")
    n_params = length(parameters)
    if n_params > 0
        keys_arr = collect(keys(parameters))
        vals_arr = [parameters[k] for k in keys_arr]
        keys_c = [Base.unsafe_convert(Cstring, k) for k in keys_arr]
        vals_c = [Base.unsafe_convert(Cstring, v) for v in vals_arr]
        GC.@preserve keys_arr vals_arr begin
            ptr = ccall(dlsym(_lk(), :lk_mlp_kriging_new_fit), Ptr{Nothing},
                        (Ptr{Float64}, Cint,
                         Ptr{Float64}, Cint, Cint,
                         Ptr{Cint}, Cint, Cint,
                         Cstring, Cstring,
                         Cstring, Cint, Cstring, Cstring,
                         Ptr{Cstring}, Ptr{Cstring}, Cint),
                        y, n, X, n, d,
                        c_dims, length(c_dims), d_out,
                        activation, kernel,
                        regmodel, normalize ? 1 : 0, optim, objective,
                        keys_c, vals_c, n_params)
        end
    else
        ptr = ccall(dlsym(_lk(), :lk_mlp_kriging_new_fit), Ptr{Nothing},
                    (Ptr{Float64}, Cint,
                     Ptr{Float64}, Cint, Cint,
                     Ptr{Cint}, Cint, Cint,
                     Cstring, Cstring,
                     Cstring, Cint, Cstring, Cstring,
                     Ptr{Cstring}, Ptr{Cstring}, Cint),
                    y, n, X, n, d,
                    c_dims, length(c_dims), d_out,
                    activation, kernel,
                    regmodel, normalize ? 1 : 0, optim, objective,
                    C_NULL, C_NULL, 0)
    end
    return MLPKriging(_check_ptr(ptr))
end

function fit!(mk::MLPKriging, y::Vector{Float64}, X::Matrix{Float64};
              regmodel::String="constant",
              normalize::Bool=false,
              optim::String="BFGS4",
              objective::String="LL",
              parameters::Union{Nothing,AbstractDict}=nothing,
              theta::Union{Nothing,AbstractVector}=nothing,
              mlp_params::Union{Nothing,AbstractVector}=nothing,
              method::String="exact")
    _check_exact_method(method, "MLPKriging")
    n, d = size(X)
    @assert length(y) == n
    parameters = _wk_param_dict(parameters, theta, mlp_params; key="mlp_params")
    n_params = length(parameters)
    if n_params > 0
        keys_arr = collect(keys(parameters))
        vals_arr = [parameters[k] for k in keys_arr]
        keys_c = [Base.unsafe_convert(Cstring, k) for k in keys_arr]
        vals_c = [Base.unsafe_convert(Cstring, v) for v in vals_arr]
        GC.@preserve keys_arr vals_arr begin
            ret = ccall(dlsym(_lk(), :lk_mlp_kriging_fit), Cint,
                        (Ptr{Nothing}, Ptr{Float64}, Cint, Ptr{Float64}, Cint, Cint,
                         Cstring, Cint, Cstring, Cstring,
                         Ptr{Cstring}, Ptr{Cstring}, Cint),
                        mk.ptr, y, n, X, n, d,
                        regmodel, normalize ? 1 : 0, optim, objective,
                        keys_c, vals_c, n_params)
        end
    else
        ret = ccall(dlsym(_lk(), :lk_mlp_kriging_fit), Cint,
                    (Ptr{Nothing}, Ptr{Float64}, Cint, Ptr{Float64}, Cint, Cint,
                     Cstring, Cint, Cstring, Cstring,
                     Ptr{Cstring}, Ptr{Cstring}, Cint),
                    mk.ptr, y, n, X, n, d,
                    regmodel, normalize ? 1 : 0, optim, objective,
                    C_NULL, C_NULL, 0)
    end
    _check_error(ret)
    return mk
end

function predict(mk::MLPKriging, X_n::Matrix{Float64};
                 return_stdev::Bool=true,
                 return_cov::Bool=false,
                 return_deriv::Bool=false)
    m, d = size(X_n)
    mean_out = Vector{Float64}(undef, m)
    stdev_out = return_stdev ? Vector{Float64}(undef, m) : Float64[]
    cov_out = return_cov ? Matrix{Float64}(undef, m, m) : Matrix{Float64}(undef, 0, 0)
    mean_deriv_out = return_deriv ? Matrix{Float64}(undef, m, d) : Matrix{Float64}(undef, 0, 0)
    stdev_deriv_out = return_deriv ? Matrix{Float64}(undef, m, d) : Matrix{Float64}(undef, 0, 0)

    ret = ccall(dlsym(_lk(), :lk_mlp_kriging_predict), Cint,
                (Ptr{Nothing}, Ptr{Float64}, Cint, Cint,
                 Cint, Cint, Cint,
                 Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}),
                mk.ptr, X_n, m, d,
                return_stdev ? 1 : 0, return_cov ? 1 : 0, return_deriv ? 1 : 0,
                mean_out,
                return_stdev ? stdev_out : C_NULL,
                return_cov ? cov_out : C_NULL,
                return_deriv ? mean_deriv_out : C_NULL,
                return_deriv ? stdev_deriv_out : C_NULL)
    _check_error(ret)
    return (mean=mean_out,
            stdev=return_stdev ? stdev_out : nothing,
            cov=return_cov ? cov_out : nothing,
            mean_deriv=return_deriv ? mean_deriv_out : nothing,
            stdev_deriv=return_deriv ? stdev_deriv_out : nothing)
end

"""
    simulate(mk::MLPKriging, nsim, seed, X_n; will_update=false, with_noise=nothing)

`with_noise`: observation-noise VARIANCES (raw y scale, like the fit's
`noise`), a scalar or one per row of `X_n`; `nothing` (default) adds no noise.
Independent N(0, `with_noise`) draws are added to the simulated latent process
(and again by `update_simulate` when `will_update=true`); negative / NaN values
raise. There is no fitted-nugget shortcut (unlike `Kriging`'s `with_nugget`).
"""
function simulate(mk::MLPKriging, nsim::Int, seed::Int, X_n::Matrix{Float64};
                  will_update::Bool=false,
                  with_noise::Union{Nothing,Real,Vector{Float64}}=nothing)
    m, d = size(X_n)
    sim_out = Matrix{Float64}(undef, m, nsim)
    noise_v = _with_noise_variances(with_noise)
    noise_ptr = noise_v === nothing ? C_NULL : noise_v  # GC-rooted by ccall
    noise_n = noise_v === nothing ? 0 : length(noise_v)
    ret = ccall(dlsym(_lk(), :lk_mlp_kriging_simulate), Cint,
                (Ptr{Nothing}, Cint, Cint, Ptr{Float64}, Cint, Cint,
                 Ptr{Float64}, Cint, Cint, Ptr{Float64}),
                mk.ptr, nsim, seed, X_n, m, d,
                noise_ptr, noise_n, will_update ? 1 : 0, sim_out)
    _check_error(ret)
    return sim_out
end

# nsim / seed as keywords with their defaults (as in Python / R)
simulate(mk::MLPKriging, X_n::Matrix{Float64}; nsim::Int=1, seed::Int=123, kwargs...) =
    simulate(mk, nsim, seed, X_n; kwargs...)

function update_simulate(mk::MLPKriging, y_u::Vector{Float64}, X_u::Matrix{Float64})
    n, d = size(X_u)
    @assert length(y_u) == n
    nsim_out = Ref{Cint}(0)
    m_out = Ref{Cint}(0)
    ret = ccall(dlsym(_lk(), :lk_mlp_kriging_update_simulate), Cint,
                (Ptr{Nothing}, Ptr{Float64}, Cint, Ptr{Float64}, Cint, Cint, Ptr{Float64}, Ptr{Cint}, Ptr{Cint}),
                mk.ptr, y_u, n, X_u, n, d, C_NULL, nsim_out, m_out)
    _check_error(ret)
    sim = Matrix{Float64}(undef, m_out[], nsim_out[])
    ret = ccall(dlsym(_lk(), :lk_mlp_kriging_update_simulate), Cint,
                (Ptr{Nothing}, Ptr{Float64}, Cint, Ptr{Float64}, Cint, Cint, Ptr{Float64}, Ptr{Cint}, Ptr{Cint}),
                mk.ptr, y_u, n, X_u, n, d, sim, nsim_out, m_out)
    _check_error(ret)
    return sim
end

function update!(mk::MLPKriging, y_u::Vector{Float64}, X_u::Matrix{Float64}; refit::Bool=true)
    n, d = size(X_u)
    @assert length(y_u) == n
    ret = ccall(dlsym(_lk(), :lk_mlp_kriging_update), Cint,
                (Ptr{Nothing}, Ptr{Float64}, Cint, Ptr{Float64}, Cint, Cint, Cint),
                mk.ptr, y_u, n, X_u, n, d, refit ? 1 : 0)
    _check_error(ret)
    return mk
end

function summary(mk::MLPKriging)
    s = ccall(dlsym(_lk(), :lk_mlp_kriging_summary), Cstring, (Ptr{Nothing},), mk.ptr)
    return unsafe_string(s)
end

function log_likelihood(mk::MLPKriging)
    return ccall(dlsym(_lk(), :lk_mlp_kriging_log_likelihood), Float64, (Ptr{Nothing},), mk.ptr)
end

function log_likelihood_fun(mk::MLPKriging, theta::Vector{Float64};
                             return_grad::Bool=false)
    n = length(theta)
    ll = Ref{Float64}(0.0)
    grad = return_grad ? Vector{Float64}(undef, n) : Float64[]
    ret = ccall(dlsym(_lk(), :lk_mlp_kriging_log_likelihood_fun), Cint,
                (Ptr{Nothing}, Ptr{Float64}, Cint, Cint,
                 Ptr{Float64}, Ptr{Float64}),
                mk.ptr, theta, n, return_grad ? 1 : 0,
                ll, return_grad ? grad : C_NULL)
    _check_error(ret)
    return (ll=ll[], grad=return_grad ? grad : nothing)
end

kernel(mk::MLPKriging) = unsafe_string(ccall(dlsym(_lk(), :lk_mlp_kriging_kernel), Cstring, (Ptr{Nothing},), mk.ptr))
method(::MLPKriging) = "exact"  # only the exact covariance is implemented
activation(mk::MLPKriging) = unsafe_string(ccall(dlsym(_lk(), :lk_mlp_kriging_activation), Cstring, (Ptr{Nothing},), mk.ptr))
objective(mk::MLPKriging) = unsafe_string(ccall(dlsym(_lk(), :lk_mlp_kriging_get_objective), Cstring, (Ptr{Nothing},), mk.ptr))
chol_jitter(mk::MLPKriging) = ccall(dlsym(_lk(), :lk_mlp_kriging_chol_jitter), Cdouble, (Ptr{Nothing},), mk.ptr)
model_chol_jitter(mk::MLPKriging) = ccall(dlsym(_lk(), :lk_mlp_kriging_model_chol_jitter), Cdouble, (Ptr{Nothing},), mk.ptr)
normalize(mk::MLPKriging) = ccall(dlsym(_lk(), :lk_mlp_kriging_get_normalize), Cint, (Ptr{Nothing},), mk.ptr) != 0
regmodel(mk::MLPKriging) = unsafe_string(ccall(dlsym(_lk(), :lk_mlp_kriging_get_regmodel), Cstring, (Ptr{Nothing},), mk.ptr))
is_fitted(mk::MLPKriging) = ccall(dlsym(_lk(), :lk_mlp_kriging_is_fitted), Cint, (Ptr{Nothing},), mk.ptr) != 0
feature_dim(mk::MLPKriging) = Int(ccall(dlsym(_lk(), :lk_mlp_kriging_feature_dim), Cint, (Ptr{Nothing},), mk.ptr))
X(mk::MLPKriging) = _get_mat(:lk_mlp_kriging_get_X, mk.ptr)
centerX(mk::MLPKriging) = _get_rowvec(:lk_mlp_kriging_get_centerX, mk.ptr)
scaleX(mk::MLPKriging) = _get_rowvec(:lk_mlp_kriging_get_scaleX, mk.ptr)
y(mk::MLPKriging) = _get_vec(:lk_mlp_kriging_get_y, mk.ptr)
centerY(mk::MLPKriging) = ccall(dlsym(_lk(), :lk_mlp_kriging_get_centerY), Float64, (Ptr{Nothing},), mk.ptr)
scaleY(mk::MLPKriging) = ccall(dlsym(_lk(), :lk_mlp_kriging_get_scaleY), Float64, (Ptr{Nothing},), mk.ptr)
F(mk::MLPKriging) = _get_mat(:lk_mlp_kriging_get_F, mk.ptr)
T(mk::MLPKriging) = _get_mat(:lk_mlp_kriging_get_T, mk.ptr)
M(mk::MLPKriging) = _get_mat(:lk_mlp_kriging_get_M, mk.ptr)
z(mk::MLPKriging) = _get_vec(:lk_mlp_kriging_get_z, mk.ptr)
beta(mk::MLPKriging) = _get_vec(:lk_mlp_kriging_get_beta, mk.ptr)
theta(mk::MLPKriging) = _get_vec(:lk_mlp_kriging_get_theta, mk.ptr)
mlp_params(mk::MLPKriging) = _get_vec(:lk_mlp_kriging_get_mlp_params, mk.ptr)
sigma2(mk::MLPKriging) = ccall(dlsym(_lk(), :lk_mlp_kriging_get_sigma2), Float64, (Ptr{Nothing},), mk.ptr)

function hidden_dims(mk::MLPKriging)
    n_ref = Ref{Cint}(0)
    ret = ccall(dlsym(_lk(), :lk_mlp_kriging_get_hidden_dims), Cint,
                (Ptr{Nothing}, Ptr{Cint}, Ptr{Cint}),
                mk.ptr, C_NULL, n_ref)
    _check_error(ret)
    n = n_ref[]
    out = Vector{Cint}(undef, n)
    ret = ccall(dlsym(_lk(), :lk_mlp_kriging_get_hidden_dims), Cint,
                (Ptr{Nothing}, Ptr{Cint}, Ptr{Cint}),
                mk.ptr, out, n_ref)
    _check_error(ret)
    return Int.(out)
end

function Base.copy(mk::MLPKriging)
    ptr = ccall(dlsym(_lk(), :lk_mlp_kriging_copy), Ptr{Nothing}, (Ptr{Nothing},), mk.ptr)
    return MLPKriging(_check_ptr(ptr))
end

function save(mk::MLPKriging, filename::String)
    ret = ccall(dlsym(_lk(), :lk_mlp_kriging_save), Cint, (Ptr{Nothing}, Cstring), mk.ptr, filename)
    _check_error(ret)
end

function load_mlp_kriging(filename::String)
    ptr = ccall(dlsym(_lk(), :lk_mlp_kriging_load), Ptr{Nothing}, (Cstring,), filename)
    return MLPKriging(_check_ptr(ptr))
end

# ─── Exports ──────────────────────────────────────────────────────

# ─── NestedKriging ────────────────────────────────────────────────

mutable struct NestedKriging
    ptr::Ptr{Nothing}

    function NestedKriging(ptr::Ptr{Nothing})
        obj = new(ptr)
        finalizer(obj) do o
            if o.ptr != C_NULL
                ccall(dlsym(_lk(), :lk_nested_kriging_delete), Nothing, (Ptr{Nothing},), o.ptr)
                o.ptr = C_NULL
            end
        end
        return obj
    end
end

"""
    NestedKriging(y, X, kernel, nb_groups; aggregation="NK", partition="kmeans", ...)

Divide-and-conquer Kriging for large designs: the data are partitioned in
`nb_groups` groups, one `Kriging` submodel is fitted per group (all sharing a
common prior after hyperparameter unification), and predictions are aggregated
with `aggregation` in `"NK"` (optimal nested-kriging aggregation, default),
`"PoE"`, `"gPoE"`, `"BCM"` or `"rBCM"`. `method="vecchia(m)"` /
`"nystrom(k)"` (with `objective="LL"`, no warping) estimates the common
prior with one global Vecchia / Nystrom fit.
"""
function NestedKriging(y::Vector{Float64}, X::Matrix{Float64}, kernel::String, nb_groups::Int;
                       aggregation::String="NK",
                       partition::String="kmeans",
                       seed::Int=123,
                       warping::Vector{String}=String[],
                       regmodel::String="constant",
                       optim::String="BFGS",
                       objective::String="LL",
                       method::String="exact",
                       parameters::Union{Nothing,AbstractDict}=nothing,
                       sigma2::Union{Nothing,Float64}=nothing,
                       is_sigma2_estim::Bool=true,
                       theta::Union{Nothing,Vector{Float64}}=nothing,
                       is_theta_estim::Bool=true,
                       beta::Union{Nothing,Vector{Float64}}=nothing,
                       is_beta_estim::Bool=true)
    n, d = size(X)
    @assert length(y) == n

    # `parameters` mirrors WarpKriging/MLPKriging for API consistency; keys
    # present in the dict override the matching kwargs.
    if parameters !== nothing
        haskey(parameters, "sigma2")          && (sigma2          = Float64(parameters["sigma2"]))
        haskey(parameters, "theta")           && (theta           = Vector{Float64}(parameters["theta"]))
        haskey(parameters, "beta")            && (beta            = Vector{Float64}(parameters["beta"]))
        haskey(parameters, "is_sigma2_estim") && (is_sigma2_estim = Bool(parameters["is_sigma2_estim"]))
        haskey(parameters, "is_theta_estim")  && (is_theta_estim  = Bool(parameters["is_theta_estim"]))
        haskey(parameters, "is_beta_estim")   && (is_beta_estim   = Bool(parameters["is_beta_estim"]))
    end
    sigma2_ptr = sigma2 === nothing ? C_NULL : Ref(sigma2)
    theta_ptr = theta === nothing ? C_NULL : theta
    theta_n = theta === nothing ? 0 : length(theta)
    beta_ptr = beta === nothing ? C_NULL : beta
    beta_n = beta === nothing ? 0 : length(beta)
    ptr = ccall(dlsym(_lk(), :lk_nested_kriging_new_fit), Ptr{Nothing},
                (Ptr{Float64}, Cint,
                 Ptr{Float64}, Cint, Cint,
                 Cstring, Cint, Cstring, Cstring, Cint,
                 Ptr{Cstring}, Cint,
                 Cstring, Cstring, Cstring,
                 Ptr{Float64}, Cint,
                 Ptr{Float64}, Cint, Cint,
                 Ptr{Float64}, Cint, Cint,
                 Cstring),
                y, n,
                X, n, d,
                kernel, nb_groups, aggregation, partition, seed,
                isempty(warping) ? C_NULL : warping, length(warping),
                regmodel, optim, objective,
                sigma2_ptr, is_sigma2_estim ? 1 : 0,
                theta_ptr, theta_n, is_theta_estim ? 1 : 0,
                beta_ptr, beta_n, is_beta_estim ? 1 : 0,
                method)
    return NestedKriging(_check_ptr(ptr))
end

function fit!(k::NestedKriging, y::Vector{Float64}, X::Matrix{Float64}, nb_groups::Int;
              warping::Vector{String}=String[],
              regmodel::String="constant",
              optim::String="BFGS",
              objective::String="LL",
              method::String="exact",
              sigma2::Union{Nothing,Float64}=nothing,
              is_sigma2_estim::Bool=true,
              theta::Union{Nothing,Vector{Float64}}=nothing,
              is_theta_estim::Bool=true,
              beta::Union{Nothing,Vector{Float64}}=nothing,
              is_beta_estim::Bool=true,
              parameters::Union{Nothing,AbstractDict}=nothing)
    n, d = size(X)
    @assert length(y) == n
    # `parameters` (as in Python / R) overrides the sigma2 / theta / beta
    # keywords, as in the Kriging constructor
    if parameters !== nothing
        p = _kriging_params(parameters)
        given = Set(String(key) for key in keys(parameters))
        p.nugget === nothing || throw(ArgumentError("NestedKriging fit!: no nugget parameter"))
        "sigma2" in given && (sigma2 = p.sigma2)
        "theta" in given && (theta = p.theta)
        "beta" in given && (beta = p.beta)
        "is_sigma2_estim" in given && (is_sigma2_estim = p.is_sigma2_estim)
        "is_theta_estim" in given && (is_theta_estim = p.is_theta_estim)
        "is_beta_estim" in given && (is_beta_estim = p.is_beta_estim)
    end
    sigma2_ptr = sigma2 === nothing ? C_NULL : Ref(sigma2)
    theta_ptr = theta === nothing ? C_NULL : theta
    theta_n = theta === nothing ? 0 : length(theta)
    beta_ptr = beta === nothing ? C_NULL : beta
    beta_n = beta === nothing ? 0 : length(beta)
    ret = ccall(dlsym(_lk(), :lk_nested_kriging_fit), Cint,
                (Ptr{Nothing},
                 Ptr{Float64}, Cint,
                 Ptr{Float64}, Cint, Cint,
                 Cint, Ptr{Cstring}, Cint, Cstring, Cstring, Cstring,
                 Ptr{Float64}, Cint,
                 Ptr{Float64}, Cint, Cint,
                 Ptr{Float64}, Cint, Cint,
                 Cstring),
                k.ptr,
                y, n,
                X, n, d,
                nb_groups, isempty(warping) ? C_NULL : warping, length(warping),
                regmodel, optim, objective,
                sigma2_ptr, is_sigma2_estim ? 1 : 0,
                theta_ptr, theta_n, is_theta_estim ? 1 : 0,
                beta_ptr, beta_n, is_beta_estim ? 1 : 0,
                method)
    _check_error(ret)
    return k
end

function predict(k::NestedKriging, X_n::Matrix{Float64}; return_stdev::Bool=true)
    m, d = size(X_n)
    mean_out = Vector{Float64}(undef, m)
    stdev_out = return_stdev ? Vector{Float64}(undef, m) : Float64[]
    ret = ccall(dlsym(_lk(), :lk_nested_kriging_predict), Cint,
                (Ptr{Nothing}, Ptr{Float64}, Cint, Cint, Cint, Ptr{Float64}, Ptr{Float64}),
                k.ptr, X_n, m, d, return_stdev ? 1 : 0,
                mean_out, return_stdev ? stdev_out : C_NULL)
    _check_error(ret)
    return (mean=mean_out, stdev=return_stdev ? stdev_out : nothing)
end

function summary(k::NestedKriging)
    s = ccall(dlsym(_lk(), :lk_nested_kriging_summary), Cstring, (Ptr{Nothing},), k.ptr)
    s == C_NULL && _check_error(Cint(1))
    return unsafe_string(s)
end

kernel(k::NestedKriging) = unsafe_string(ccall(dlsym(_lk(), :lk_nested_kriging_kernel), Cstring, (Ptr{Nothing},), k.ptr))
aggregation(k::NestedKriging) = unsafe_string(ccall(dlsym(_lk(), :lk_nested_kriging_aggregation), Cstring, (Ptr{Nothing},), k.ptr))
objective(k::NestedKriging) = unsafe_string(ccall(dlsym(_lk(), :lk_nested_kriging_objective), Cstring, (Ptr{Nothing},), k.ptr))
method(k::NestedKriging) = unsafe_string(ccall(dlsym(_lk(), :lk_nested_kriging_method), Cstring, (Ptr{Nothing},), k.ptr))
nb_groups(k::NestedKriging) = Int(ccall(dlsym(_lk(), :lk_nested_kriging_nb_groups), Cint, (Ptr{Nothing},), k.ptr))
theta(k::NestedKriging) = _get_vec(:lk_nested_kriging_get_theta, k.ptr)
sigma2(k::NestedKriging) = ccall(dlsym(_lk(), :lk_nested_kriging_get_sigma2), Float64, (Ptr{Nothing},), k.ptr)
beta0(k::NestedKriging) = ccall(dlsym(_lk(), :lk_nested_kriging_get_beta0), Float64, (Ptr{Nothing},), k.ptr)

Base.show(io::IO, k::NestedKriging) = print(io, summary(k))

X(k::NestedKriging) = _get_mat(:lk_nested_kriging_get_X, k.ptr)
y(k::NestedKriging) = _get_vec(:lk_nested_kriging_get_y, k.ptr)

"""
    groups(k::NestedKriging) -> Vector{Vector{Int}}

Partition of the rows of `X(k)`: one vector of 1-based row indices per group.
"""
function groups(k::NestedKriging)
    out = Vector{Vector{Int}}(undef, nb_groups(k))
    for g in 1:length(out)
        n = Ref{Cint}(0)
        ret = ccall(dlsym(_lk(), :lk_nested_kriging_get_group), Cint,
                    (Ptr{Nothing}, Cint, Ptr{Cint}, Ptr{Cint}), k.ptr, g - 1, C_NULL, n)
        _check_error(ret)
        idx = Vector{Cint}(undef, n[])
        ret = ccall(dlsym(_lk(), :lk_nested_kriging_get_group), Cint,
                    (Ptr{Nothing}, Cint, Ptr{Cint}, Ptr{Cint}), k.ptr, g - 1, idx, n)
        _check_error(ret)
        out[g] = Int.(idx) .+ 1
    end
    return out
end

function warping(k::NestedKriging)
    n_ref = Ref{Cint}(0)
    ret = ccall(dlsym(_lk(), :lk_nested_kriging_get_warping), Cint,
                (Ptr{Nothing}, Ptr{Ptr{Cchar}}, Ptr{Cint}), k.ptr, C_NULL, n_ref)
    _check_error(ret)
    ptrs = Vector{Ptr{Cchar}}(undef, n_ref[])
    ret = ccall(dlsym(_lk(), :lk_nested_kriging_get_warping), Cint,
                (Ptr{Nothing}, Ptr{Ptr{Cchar}}, Ptr{Cint}), k.ptr, ptrs, n_ref)
    _check_error(ret)
    return [unsafe_string(p) for p in ptrs]
end

function set_predict_chunk!(k::NestedKriging, chunk::Integer)
    _check_error(ccall(dlsym(_lk(), :lk_nested_kriging_set_predict_chunk), Cint, (Ptr{Nothing}, Cint), k.ptr, chunk))
    return k
end

function set_warp_subsample!(k::NestedKriging, m::Integer)
    _check_error(ccall(dlsym(_lk(), :lk_nested_kriging_set_warp_subsample), Cint, (Ptr{Nothing}, Cint), k.ptr, m))
    return k
end

function save(k::NestedKriging, filename::String)
    ret = ccall(dlsym(_lk(), :lk_nested_kriging_save), Cint, (Ptr{Nothing}, Cstring), k.ptr, filename)
    _check_error(ret)
end

function load_nested_kriging(filename::String)
    ptr = ccall(dlsym(_lk(), :lk_nested_kriging_load), Ptr{Nothing}, (Cstring,), filename)
    return NestedKriging(_check_ptr(ptr))
end

# --- LinearAlgebra settings (global) ---

"""
    get_chol_jitter() / set_chol_jitter(x)

Fixed jitter on the correlation diagonal of noise-free fits: `x < 0` automatic
per kernel (default: gauss 1e-9, matern5_2 1e-10, 0 otherwise), `x = 0`
disabled (former behaviour), `x > 0` this value for every kernel.
"""
get_chol_jitter() = ccall(dlsym(_lk(), :lk_linalg_get_chol_jitter), Cdouble, ())
set_chol_jitter(x::Real) = _check_error(ccall(dlsym(_lk(), :lk_linalg_set_chol_jitter), Cint, (Cdouble,), x))

"""
    get_num_nugget() / set_num_nugget(x)

Numerical nugget of the Cholesky fallback (default 1e-10).
"""
get_num_nugget() = ccall(dlsym(_lk(), :lk_linalg_get_num_nugget), Cdouble, ())
set_num_nugget(x::Real) = _check_error(ccall(dlsym(_lk(), :lk_linalg_set_num_nugget), Cint, (Cdouble,), x))

"""
    linearalgebra_check(n_threads::Integer=0) -> (ok, backend, report)

Self-test of the linear algebra backend: calls the linear algebra routines
libKriging relies on (crossprod, Cholesky, triangular and general solves,
inverse, rcond, QR, Woodbury solve, symmetric eigen decomposition) and compares
each result with an oracle computed in long double without the BLAS, from one
thread then `n_threads` concurrent threads (0: hardware concurrency). The
BLAS / LAPACK backend is detected, not chosen; `report` holds one line per
check and the workaround of a backend known to be faulty (#429).
"""
function linearalgebra_check(n_threads::Integer=0)
    be = Ref{Cstring}()
    rep = Ref{Cstring}()
    ret = ccall(dlsym(_lk(), :lk_linearalgebra_check), Cint, (Cint, Ref{Cstring}, Ref{Cstring}),
                n_threads, be, rep)
    ret < 0 && _check_error(ret)
    return (ok=ret == 1, backend=unsafe_string(be[]), report=unsafe_string(rep[]))
end

"""
    set_chol_warning(warn::Bool)

Warn when the Cholesky fallback adds a numerical nugget.
"""
set_chol_warning(warn::Bool) = _check_error(ccall(dlsym(_lk(), :lk_linalg_set_chol_warning), Cint, (Cint,), warn))

"""
    check_chol_rcond(check::Bool) / chol_rcond_checked()

Check the reciprocal condition number of the Cholesky factorizations.
"""
check_chol_rcond(check::Bool) = _check_error(ccall(dlsym(_lk(), :lk_linalg_check_chol_rcond), Cint, (Cint,), check))
chol_rcond_checked() = ccall(dlsym(_lk(), :lk_linalg_chol_rcond_checked), Cint, ()) != 0

"""
    jlibkriging.Optim

Global optimizer settings, as `Optim` in C++ / Python / Octave (R:
`optim_<name>`): `jlibkriging.Optim.set_max_iteration(50)`.
Not exported, not to clash with the Optim.jl package.
"""
module Optim

import ..jlibkriging: _lk, _check_error
using Libdl: dlsym

use_reparametrize(x::Bool) = _check_error(ccall(dlsym(_lk(), :lk_optim_use_reparametrize), Cint, (Cint,), x))
is_reparametrized() = ccall(dlsym(_lk(), :lk_optim_is_reparametrized), Cint, ()) != 0
set_theta_lower_factor(x::Real) = _check_error(ccall(dlsym(_lk(), :lk_optim_set_theta_lower_factor), Cint, (Cdouble,), x))
get_theta_lower_factor() = ccall(dlsym(_lk(), :lk_optim_get_theta_lower_factor), Cdouble, ())
set_theta_upper_factor(x::Real) = _check_error(ccall(dlsym(_lk(), :lk_optim_set_theta_upper_factor), Cint, (Cdouble,), x))
get_theta_upper_factor() = ccall(dlsym(_lk(), :lk_optim_get_theta_upper_factor), Cdouble, ())
set_flat_start_correlation(x::Real) = _check_error(ccall(dlsym(_lk(), :lk_optim_set_flat_start_correlation), Cint, (Cdouble,), x))
get_flat_start_correlation() = ccall(dlsym(_lk(), :lk_optim_get_flat_start_correlation), Cdouble, ())
use_variogram_bounds_heuristic(x::Bool) = _check_error(ccall(dlsym(_lk(), :lk_optim_use_variogram_bounds_heuristic), Cint, (Cint,), x))
variogram_bounds_heuristic_used() = ccall(dlsym(_lk(), :lk_optim_variogram_bounds_heuristic_used), Cint, ()) != 0
set_theta_upper_limit_factor(x::Real) = _check_error(ccall(dlsym(_lk(), :lk_optim_set_theta_upper_limit_factor), Cint, (Cdouble,), x))
get_theta_upper_limit_factor() = ccall(dlsym(_lk(), :lk_optim_get_theta_upper_limit_factor), Cdouble, ())
set_log_level(x::Integer) = _check_error(ccall(dlsym(_lk(), :lk_optim_set_log_level), Cint, (Cint,), x))
get_log_level() = Int(ccall(dlsym(_lk(), :lk_optim_get_log_level), Cint, ()))
set_max_iteration(x::Integer) = _check_error(ccall(dlsym(_lk(), :lk_optim_set_max_iteration), Cint, (Cint,), x))
get_max_iteration() = Int(ccall(dlsym(_lk(), :lk_optim_get_max_iteration), Cint, ()))
set_max_restart(x::Integer) = _check_error(ccall(dlsym(_lk(), :lk_optim_set_max_restart), Cint, (Cint,), x))
get_max_restart() = Int(ccall(dlsym(_lk(), :lk_optim_get_max_restart), Cint, ()))
set_gradient_tolerance(x::Real) = _check_error(ccall(dlsym(_lk(), :lk_optim_set_gradient_tolerance), Cint, (Cdouble,), x))
get_gradient_tolerance() = ccall(dlsym(_lk(), :lk_optim_get_gradient_tolerance), Cdouble, ())
set_objective_rel_tolerance(x::Real) = _check_error(ccall(dlsym(_lk(), :lk_optim_set_objective_rel_tolerance), Cint, (Cdouble,), x))
get_objective_rel_tolerance() = ccall(dlsym(_lk(), :lk_optim_get_objective_rel_tolerance), Cdouble, ())
end # module Optim

"""
    jlibkriging.Parallel

Thread budget of libKriging and how it is distributed between its levels
(multistart workers, OpenMP loops, BLAS threads), as `Parallel` in C++ /
Python / Octave (R: `parallel_<name>`), docs/dev/parallel.md:
`jlibkriging.Parallel.set_num_threads_percent(50)`. The thread settings are
only there since 2.0 (#468). Julia's own threads and OpenBLAS are not driven by these.
"""
module Parallel

import ..jlibkriging: _lk, _check_error
using Libdl: dlsym

# thread budget: x <= 1 ratio, x > 1 percentage of the physical cores, 0 automatic (100 %)
set_num_threads_percent(x::Real) = _check_error(ccall(dlsym(_lk(), :lk_parallel_set_num_threads_percent), Cint, (Cdouble,), x))
get_num_threads_percent() = ccall(dlsym(_lk(), :lk_parallel_get_num_threads_percent), Cdouble, ())
get_num_threads() = Int(ccall(dlsym(_lk(), :lk_parallel_get_num_threads), Cint, ()))
# how the budget is distributed
set_thread_pool_size(x::Integer) = _check_error(ccall(dlsym(_lk(), :lk_parallel_set_thread_pool_size), Cint, (Cint,), x))
get_thread_pool_size() = Int(ccall(dlsym(_lk(), :lk_parallel_get_thread_pool_size), Cint, ()))
set_thread_start_delay_ms(x::Integer) = _check_error(ccall(dlsym(_lk(), :lk_parallel_set_thread_start_delay_ms), Cint, (Cint,), x))
get_thread_start_delay_ms() = Int(ccall(dlsym(_lk(), :lk_parallel_get_thread_start_delay_ms), Cint, ()))
set_blas_threads_min_n(x::Integer) = _check_error(ccall(dlsym(_lk(), :lk_parallel_set_blas_threads_min_n), Cint, (Cint,), x))
get_blas_threads_min_n() = Int(ccall(dlsym(_lk(), :lk_parallel_get_blas_threads_min_n), Cint, ()))
set_omp_min_rows(x::Integer) = _check_error(ccall(dlsym(_lk(), :lk_parallel_set_omp_min_rows), Cint, (Cint,), x))
get_omp_min_rows() = Int(ccall(dlsym(_lk(), :lk_parallel_get_omp_min_rows), Cint, ()))
# read only, per level
blas_backend() = unsafe_string(ccall(dlsym(_lk(), :lk_parallel_blas_backend), Cstring, ()))
blas_num_threads() = Int(ccall(dlsym(_lk(), :lk_parallel_blas_num_threads), Cint, ()))
omp_enabled() = ccall(dlsym(_lk(), :lk_parallel_omp_enabled), Cint, ()) != 0

end # module Parallel

# ─── MultiOutputKriging ───────────────────────────────────────────

mutable struct MultiOutputKriging
    ptr::Ptr{Nothing}
    # size (m, nsim) of the last simulate(...; will_update=true), for update_simulate
    lastsim::Tuple{Int,Int}

    function MultiOutputKriging(ptr::Ptr{Nothing})
        obj = new(ptr, (0, 0))
        finalizer(obj) do o
            if o.ptr != C_NULL
                ccall(dlsym(_lk(), :lk_mo_kriging_delete), Nothing, (Ptr{Nothing},), o.ptr)
                o.ptr = C_NULL
            end
        end
        return obj
    end
end

"""
    MultiOutputKriging(kernel; output_model="pca")
    MultiOutputKriging(Y, X, kernel; output_model="pca", regmodel="constant", normalize=false,
                       optim="BFGS4", objective="LL", theta=nothing, is_theta_estim=true,
                       output_coordinates=nothing)

Kriging of several outputs observed at the same design points (isotopic
design): `Y` is `n × q` (one column per output), `X` is `n × d`.
`output_model` is `"pca"`, `"pca(K)"` or `"pca(v)"` (Karhunen-Loève reduction,
one `Kriging` per principal score; `"pca"` is `"pca(0.99)"`), `"shared"` (one θ
for all outputs, outputs independent given θ), `"separable"` (intrinsic
coregionalization model with a free `q × q` output covariance) or
`"separable(<kernel>)"` (output covariance `σ² R_t(φ)` of `<kernel>` over the
`output_coordinates`, required). `theta` (`d`-vector, or `k × d` matrix of
starting points) seeds or, with `is_theta_estim=false` / `optim="none"`, fixes
θ; `output_theta` (`d_t`-vector or `k × d_t`) does the same for φ.
"""
function MultiOutputKriging(kernel::String; output_model::String="pca")
    ptr = ccall(dlsym(_lk(), :lk_mo_kriging_new), Ptr{Nothing}, (Cstring, Cstring), kernel, output_model)
    return MultiOutputKriging(_check_ptr(ptr))
end

function MultiOutputKriging(Y::Matrix{Float64}, X::Matrix{Float64}, kernel::String;
                            output_model::String="pca",
                            output_coordinates::Union{Nothing,AbstractVecOrMat{Float64}}=nothing,
                            kwargs...)
    k = MultiOutputKriging(kernel; output_model=output_model)
    output_coordinates === nothing || set_output_coordinates!(k, output_coordinates)
    fit!(k, Y, X; kwargs...)
    return k
end

MultiOutputKriging(y::Vector{Float64}, X::Matrix{Float64}, kernel::String; kwargs...) =
    MultiOutputKriging(reshape(y, :, 1), X, kernel; kwargs...)

function set_output_coordinates!(k::MultiOutputKriging, t::AbstractVecOrMat{Float64})
    tm = Matrix{Float64}(reshape(t, size(t, 1), :))
    ret = ccall(dlsym(_lk(), :lk_mo_kriging_set_output_coordinates), Cint,
                (Ptr{Nothing}, Ptr{Float64}, Cint, Cint), k.ptr, tm, size(tm, 1), size(tm, 2))
    _check_error(ret)
    return k
end

function fit!(k::MultiOutputKriging, Y::Matrix{Float64}, X::Matrix{Float64};
              regmodel::String="constant",
              normalize::Bool=false,
              optim::String="BFGS4",
              objective::String="LL",
              theta::Union{Nothing,AbstractVecOrMat{Float64}}=nothing,
              is_theta_estim::Bool=true,
              output_theta::Union{Nothing,AbstractVecOrMat{Float64}}=nothing,
              parameters::Union{Nothing,AbstractDict}=nothing)
    # `parameters` is an alternative to the individual theta / output_theta keywords
    if parameters !== nothing
        for (key, v) in parameters
            if key == "theta"
                theta = v
            elseif key == "is_theta_estim"
                is_theta_estim = Bool(v)
            elseif key == "output_theta"
                output_theta = v
            else
                throw(ArgumentError("parameters: unknown key \"$key\" (expected theta, is_theta_estim, output_theta)"))
            end
        end
    end
    n, q = size(Y)
    nX, d = size(X)
    th = theta === nothing ? nothing : Matrix{Float64}(reshape(theta, :, d))
    # a vector is one starting point (1 × d_t)
    ot = output_theta === nothing ? nothing :
         Matrix{Float64}(output_theta isa AbstractVector ? reshape(output_theta, 1, :) : output_theta)
    ret = ccall(dlsym(_lk(), :lk_mo_kriging_fit), Cint,
                (Ptr{Nothing}, Ptr{Float64}, Cint, Cint, Ptr{Float64}, Cint, Cint,
                 Cstring, Cint, Cstring, Cstring, Ptr{Float64}, Cint, Cint, Ptr{Float64}, Cint, Cint),
                k.ptr, Y, n, q, X, nX, d,
                regmodel, normalize ? 1 : 0, optim, objective,
                th === nothing ? C_NULL : th, th === nothing ? 0 : size(th, 1),
                is_theta_estim ? 1 : 0,
                ot === nothing ? C_NULL : ot, ot === nothing ? 0 : size(ot, 1), ot === nothing ? 0 : size(ot, 2))
    _check_error(ret)
    k.lastsim = (0, 0)
    return k
end

"""
    predict(k::MultiOutputKriging, X_n; return_stdev=true, return_cov=false, return_deriv=false)

Named tuple `(mean, stdev, cov, mean_deriv)`: `mean` and `stdev` are `m × q`,
`cov` is the joint `mq × mq` covariance over `vec(Y_n)` (the `m` points of
output 1, then output 2, …) and `mean_deriv` is `m × d × q`; `nothing` when not
requested.
"""
function predict(k::MultiOutputKriging, X_n::Matrix{Float64};
                 return_stdev::Bool=true, return_cov::Bool=false, return_deriv::Bool=false)
    m, d = size(X_n)
    q = nb_outputs(k)
    mean_out = Matrix{Float64}(undef, m, q)
    stdev_out = return_stdev ? Matrix{Float64}(undef, m, q) : Matrix{Float64}(undef, 0, 0)
    cov_out = return_cov ? Matrix{Float64}(undef, m * q, m * q) : Matrix{Float64}(undef, 0, 0)
    deriv_out = return_deriv ? Array{Float64,3}(undef, m, d, q) : Array{Float64,3}(undef, 0, 0, 0)
    ret = ccall(dlsym(_lk(), :lk_mo_kriging_predict), Cint,
                (Ptr{Nothing}, Ptr{Float64}, Cint, Cint, Cint, Cint, Cint,
                 Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}),
                k.ptr, X_n, m, d, return_stdev ? 1 : 0, return_cov ? 1 : 0, return_deriv ? 1 : 0,
                mean_out, return_stdev ? stdev_out : C_NULL,
                return_cov ? cov_out : C_NULL, return_deriv ? deriv_out : C_NULL)
    _check_error(ret)
    return (mean=mean_out,
            stdev=return_stdev ? stdev_out : nothing,
            cov=return_cov ? cov_out : nothing,
            mean_deriv=return_deriv ? deriv_out : nothing)
end

"""
    simulate(k::MultiOutputKriging, nsim, seed, X_n; will_update=false)
    simulate(k::MultiOutputKriging, X_n; nsim=1, seed=123, will_update=false)

Joint conditional draws, an `m × q × nsim` array (`sims[:, :, s]` is one draw
of all outputs).
"""
function simulate(k::MultiOutputKriging, nsim::Int, seed::Int, X_n::Matrix{Float64}; will_update::Bool=false)
    m, d = size(X_n)
    out = Array{Float64,3}(undef, m, nb_outputs(k), nsim)
    ret = ccall(dlsym(_lk(), :lk_mo_kriging_simulate), Cint,
                (Ptr{Nothing}, Cint, Cint, Ptr{Float64}, Cint, Cint, Cint, Ptr{Float64}),
                k.ptr, nsim, seed, X_n, m, d, will_update ? 1 : 0, out)
    _check_error(ret)
    k.lastsim = will_update ? (m, nsim) : (0, 0)
    return out
end

simulate(k::MultiOutputKriging, X_n::Matrix{Float64}; nsim::Int=1, seed::Int=123, kwargs...) =
    simulate(k, nsim, seed, X_n; kwargs...)

"""
    update_simulate(k::MultiOutputKriging, Y_u, X_u)

Condition the draws of the last `simulate(...; will_update=true)` on new data
`(X_u, Y_u)` without changing the model: an `m × q × nsim` array.
"""
function update_simulate(k::MultiOutputKriging, Y_u::Matrix{Float64}, X_u::Matrix{Float64})
    m, nsim = k.lastsim
    m == 0 && error("libKriging error: MultiOutputKriging::update_simulate: call simulate(...; will_update=true) first")
    nu, q = size(Y_u)
    out = Array{Float64,3}(undef, m, q, nsim)
    ret = ccall(dlsym(_lk(), :lk_mo_kriging_update_simulate), Cint,
                (Ptr{Nothing}, Ptr{Float64}, Cint, Cint, Ptr{Float64}, Cint, Ptr{Float64}),
                k.ptr, Y_u, nu, q, X_u, size(X_u, 2), out)
    _check_error(ret)
    return out
end

"""
    update!(k::MultiOutputKriging, Y_u, X_u; refit=true)

Add observations. `refit=true` refits on all data (PCA basis recomputed for
`"pca"`); `refit=false` keeps θ (and the basis) and conditions on the new data.
"""
function update!(k::MultiOutputKriging, Y_u::Matrix{Float64}, X_u::Matrix{Float64}; refit::Bool=true)
    nu, q = size(Y_u)
    ret = ccall(dlsym(_lk(), :lk_mo_kriging_update), Cint,
                (Ptr{Nothing}, Ptr{Float64}, Cint, Cint, Ptr{Float64}, Cint, Cint),
                k.ptr, Y_u, nu, q, X_u, size(X_u, 2), refit ? 1 : 0)
    _check_error(ret)
    k.lastsim = (0, 0)
    return k
end

"""
    leave_one_out_mat(k::MultiOutputKriging)

Closed-form leave-one-out predictions `(mean, stdev)`, both `n × q`.
"""
function leave_one_out_mat(k::MultiOutputKriging)
    n = size(X(k), 1)
    q = nb_outputs(k)
    mean_out = Matrix{Float64}(undef, n, q)
    stdev_out = Matrix{Float64}(undef, n, q)
    ret = ccall(dlsym(_lk(), :lk_mo_kriging_leave_one_out_mat), Cint,
                (Ptr{Nothing}, Ptr{Float64}, Ptr{Float64}), k.ptr, mean_out, stdev_out)
    _check_error(ret)
    return (mean=mean_out, stdev=stdev_out)
end

function _mo_scalar(sym::Symbol, k::MultiOutputKriging)
    v = ccall(dlsym(_lk(), sym), Float64, (Ptr{Nothing},), k.ptr)
    isnan(v) && _check_error(Cint(-1))
    return v
end

leave_one_out(k::MultiOutputKriging) = _mo_scalar(:lk_mo_kriging_leave_one_out, k)
log_likelihood(k::MultiOutputKriging) = _mo_scalar(:lk_mo_kriging_log_likelihood, k)

function _mo_fun(sym::Symbol, k::MultiOutputKriging, theta::Vector{Float64}, return_grad::Bool)
    d = length(theta)
    val = Ref{Float64}(0.0)
    grad = return_grad ? Vector{Float64}(undef, d) : Float64[]
    ret = ccall(dlsym(_lk(), sym), Cint,
                (Ptr{Nothing}, Ptr{Float64}, Cint, Cint, Ptr{Float64}, Ptr{Float64}),
                k.ptr, theta, d, return_grad ? 1 : 0, val, return_grad ? grad : C_NULL)
    _check_error(ret)
    return val[], (return_grad ? grad : nothing)
end

function log_likelihood_fun(k::MultiOutputKriging, theta::Vector{Float64}; return_grad::Bool=false)
    ll, g = _mo_fun(:lk_mo_kriging_log_likelihood_fun, k, theta, return_grad)
    return (ll=ll, grad=g)
end

function leave_one_out_fun(k::MultiOutputKriging, theta::Vector{Float64}; return_grad::Bool=false)
    loo, g = _mo_fun(:lk_mo_kriging_leave_one_out_fun, k, theta, return_grad)
    return (loo=loo, grad=g)
end

"""
    predict_cov_factors(k::MultiOutputKriging, X_n)

Kronecker factors `(Cx, Sigma)` of the predictive covariance of `"shared"` and
`"separable"`: `Cov(vec Y_n) = kron(Sigma, Cx)`, with `Cx` `m × m` and `Sigma`
`q × q` on the original scale.
"""
function predict_cov_factors(k::MultiOutputKriging, X_n::Matrix{Float64})
    m, d = size(X_n)
    q = nb_outputs(k)
    Cx = Matrix{Float64}(undef, m, m)
    S = Matrix{Float64}(undef, q, q)
    ret = ccall(dlsym(_lk(), :lk_mo_kriging_predict_cov_factors), Cint,
                (Ptr{Nothing}, Ptr{Float64}, Cint, Cint, Ptr{Float64}, Ptr{Float64}),
                k.ptr, X_n, m, d, Cx, S)
    _check_error(ret)
    return (Cx=Cx, Sigma=S)
end

"""
    component(k::MultiOutputKriging, i)

Copy of the `i`-th latent `Kriging` of a `"pca"` model (1-based).
"""
function component(k::MultiOutputKriging, i::Int)
    ptr = ccall(dlsym(_lk(), :lk_mo_kriging_component), Ptr{Nothing}, (Ptr{Nothing}, Cint), k.ptr, i - 1)
    return Kriging(_check_ptr(ptr))
end

function _mo_string(sym::Symbol, k::MultiOutputKriging)
    s = ccall(dlsym(_lk(), sym), Cstring, (Ptr{Nothing},), k.ptr)
    s == C_NULL && _check_error(Cint(-1))
    return unsafe_string(s)
end

summary(k::MultiOutputKriging) = _mo_string(:lk_mo_kriging_summary, k)
kernel(k::MultiOutputKriging) = _mo_string(:lk_mo_kriging_kernel, k)
output_model(k::MultiOutputKriging) = _mo_string(:lk_mo_kriging_output_model, k)
regmodel(k::MultiOutputKriging) = _mo_string(:lk_mo_kriging_regmodel, k)
optim(k::MultiOutputKriging) = _mo_string(:lk_mo_kriging_optim, k)
objective(k::MultiOutputKriging) = _mo_string(:lk_mo_kriging_objective, k)
normalize(k::MultiOutputKriging) = ccall(dlsym(_lk(), :lk_mo_kriging_normalize), Cint, (Ptr{Nothing},), k.ptr) != 0
nb_outputs(k::MultiOutputKriging) = Int(ccall(dlsym(_lk(), :lk_mo_kriging_nb_outputs), Cint, (Ptr{Nothing},), k.ptr))
nb_components(k::MultiOutputKriging) = Int(ccall(dlsym(_lk(), :lk_mo_kriging_nb_components), Cint, (Ptr{Nothing},), k.ptr))

function _mo_mat(sym::Symbol, k::MultiOutputKriging)
    r = Ref{Cint}(0)
    c = Ref{Cint}(0)
    _check_error(ccall(dlsym(_lk(), sym), Cint, (Ptr{Nothing}, Ptr{Float64}, Ptr{Cint}, Ptr{Cint}), k.ptr, C_NULL, r, c))
    out = Matrix{Float64}(undef, r[], c[])
    _check_error(ccall(dlsym(_lk(), sym), Cint, (Ptr{Nothing}, Ptr{Float64}, Ptr{Cint}, Ptr{Cint}), k.ptr, out, r, c))
    return out
end

function _mo_vec(sym::Symbol, k::MultiOutputKriging)
    n = Ref{Cint}(0)
    _check_error(ccall(dlsym(_lk(), sym), Cint, (Ptr{Nothing}, Ptr{Float64}, Ptr{Cint}), k.ptr, C_NULL, n))
    out = Vector{Float64}(undef, n[])
    _check_error(ccall(dlsym(_lk(), sym), Cint, (Ptr{Nothing}, Ptr{Float64}, Ptr{Cint}), k.ptr, out, n))
    return out
end

X(k::MultiOutputKriging) = _mo_mat(:lk_mo_kriging_get_X, k)
Y(k::MultiOutputKriging) = _mo_mat(:lk_mo_kriging_get_Y, k)
output_coordinates(k::MultiOutputKriging) = _mo_mat(:lk_mo_kriging_get_output_coordinates, k)
beta(k::MultiOutputKriging) = _mo_mat(:lk_mo_kriging_get_beta, k)
output_cov(k::MultiOutputKriging) = _mo_mat(:lk_mo_kriging_get_output_cov, k)
pca_basis(k::MultiOutputKriging) = _mo_mat(:lk_mo_kriging_get_pca_basis, k)
pca_residual(k::MultiOutputKriging) = _mo_mat(:lk_mo_kriging_get_pca_residual, k)
centerY(k::MultiOutputKriging) = _mo_vec(:lk_mo_kriging_get_centerY, k)
scaleY(k::MultiOutputKriging) = _mo_vec(:lk_mo_kriging_get_scaleY, k)
theta(k::MultiOutputKriging) = _mo_vec(:lk_mo_kriging_get_theta, k)
sigma2(k::MultiOutputKriging) = _mo_vec(:lk_mo_kriging_get_sigma2, k)
output_theta(k::MultiOutputKriging) = _mo_vec(:lk_mo_kriging_get_output_theta, k)

function save(k::MultiOutputKriging, filename::String)
    ret = ccall(dlsym(_lk(), :lk_mo_kriging_save), Cint, (Ptr{Nothing}, Cstring), k.ptr, filename)
    _check_error(ret)
end

"""
    load_multi_output_kriging(filename)

Load a `MultiOutputKriging` saved by `save` (also reached by `load`). The state
of the last `simulate` is not saved: simulate again before `update_simulate`.
"""
function load_multi_output_kriging(filename::String)
    ptr = ccall(dlsym(_lk(), :lk_mo_kriging_load), Ptr{Nothing}, (Cstring,), filename)
    return MultiOutputKriging(_check_ptr(ptr))
end
pca_explained(k::MultiOutputKriging) = _mo_vec(:lk_mo_kriging_get_pca_explained, k)

Base.show(io::IO, k::MultiOutputKriging) = print(io, summary(k))


export Kriging, WarpKriging, MLPKriging, NestedKriging, MultiOutputKriging
export get_chol_jitter, set_chol_jitter, get_num_nugget, set_num_nugget, linearalgebra_check
export set_chol_warning, check_chol_rcond, chol_rcond_checked
export nb_groups, aggregation, beta0, groups, set_predict_chunk!, set_warp_subsample!
export set_output_coordinates!, leave_one_out_mat, predict_cov_factors, component
export output_model, nb_outputs, nb_components, Y, output_coordinates, output_cov, output_theta
export pca_basis, pca_explained, pca_residual
export fit!, predict, subsetOfData, simulate, update!, update_simulate, save, summary
export load, load_kriging, load_warp_kriging, load_mlp_kriging, load_nested_kriging, load_multi_output_kriging
export log_likelihood_fun, leave_one_out_fun, log_marg_post_fun
export log_likelihood, leave_one_out, log_marg_post
export leave_one_out_vec, cov_mat
export kernel, optim, objective, normalize, regmodel, noise_model, model
export chol_jitter, model_chol_jitter
export nystrom_rank, vecchia_neighbors
export method
export X, centerX, scaleX, y, centerY, scaleY
export F, T, M, z, beta, theta, sigma2, warp_params, mlp_params
export is_beta_estim, is_theta_estim, is_sigma2_estim
export nugget, is_nugget_estim, noise
export is_fitted, feature_dim, warping
export activation, hidden_dims

end # module
