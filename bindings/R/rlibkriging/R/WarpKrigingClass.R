## *************************************************************************
##  WarpKriging S3 class for rlibkriging
##
##  Kriging with per-variable input warping.
##  Warping specs are plain strings, parsed by C++ WarpSpec::from_string.
## *************************************************************************

## Register WarpKriging as a known S3 class to the S4 system so that
## packages that override generics (e.g. RobustGaSP overriding simulate)
## can still dispatch to the S3 simulate.WarpKriging method.
setOldClass("WarpKriging")

#' Shortcut to provide functions to the S3 class "WarpKriging"
#' @param obj A list with a \code{ptr} element pointing to a C++ WarpKriging object
#' @return An object of class "WarpKriging" with methods accessible via \code{$}
classWarpKriging <- function(obj) {
    class(obj) <- "WarpKriging"
    # Allow `k$method(...)` as well as R-style `method(k, ...)`
    for (f in c('as.list','copy','fit','save','covMat',
                'logLikelihood','logLikelihoodFun',
                'predict','print','show','simulate','update','update_simulate',
                'is_fitted')) {
        eval(parse(text=paste0("obj$", f, " <- function(...) ", f, "(obj,...)")))
    }
    # Allow `k$prop()` data accessors
    for (d in c('kernel','theta','sigma2','warping','feature_dim',
                'X','centerX','scaleX','y','centerY','scaleY',
                'normalize','regmodel','F_','T_','M','z','beta',
                'noise','warp_params')) {
        eval(parse(text=paste0("obj$", d, " <- function() ", d, "(obj)")))
    }
    # Config accessors exposed as plain binding calls (no S3 generic, so that
    # `optim` does not mask stats::optim), matching the Kriging binding style.
    obj$optim <- function() warpKriging_optim(obj$ptr)
    obj$objective <- function() warpKriging_objective(obj$ptr)
    obj$method <- function() warpKriging_method(obj$ptr)
    obj$chol_jitter <- function() warpKriging_chol_jitter(obj$ptr)
    obj$model_chol_jitter <- function() warpKriging_model_chol_jitter(obj$ptr)
    # `k$F()` / `k$T()` as for Kriging (the S3 generics are named F_ / T_ so
    # as not to mask base::F / base::T)
    obj$F <- function() F_(obj)
    obj$T <- function() T_(obj)
    obj
}

# -----------------------------------------------------------------------
#  Warp specification helpers  (return strings)
#
#  These are convenience functions for tab-completion and documentation.
#  They simply build the canonical string that WarpSpec::from_string expects.
# -----------------------------------------------------------------------

#' @title No warping (identity)
#' @return string \code{"none"}
#' @export
warp_none <- function() "none"

#' @title Affine warping: w(x) = a*x + b
#' @return string \code{"affine"}
#' @export
warp_affine <- function() "affine"

#' @title Box-Cox warping
#' @return string \code{"boxcox"}
#' @export
warp_boxcox <- function() "boxcox"

#' @title Kumaraswamy CDF warping on [0,1]
#' @return string \code{"kumaraswamy"}
#' @export
warp_kumaraswamy <- function() "kumaraswamy"

#' @title Monotone neural network warping
#' @param n_hidden number of hidden units (default 8)
#' @return string e.g. \code{"neural_mono(16)"}
#' @export
warp_neural_mono <- function(n_hidden = 8) {
  paste0("neural_mono(", n_hidden, ")")
}

#' @title Per-variable MLP warping (unconstrained, multi-dim output)
#' @param hidden_dims integer vector of hidden layer sizes
#' @param d_out output dimensionality (default 2)
#' @param activation activation: "relu","selu","tanh","sigmoid","elu"
#' @return string e.g. \code{"mlp(16:8,3,selu)"}
#' @export
warp_mlp <- function(hidden_dims, d_out = 2, activation = "selu") {
  h <- paste(as.integer(hidden_dims), collapse = ":")
  paste0("mlp(", h, ",", d_out, ",", activation, ")")
}

#' @title Categorical embedding
#' @param n_levels number of levels (integer-coded 0..n_levels-1)
#' @param embed_dim embedding dimensionality (default 2)
#' @return string e.g. \code{"categorical(5,2)"}
#' @export
warp_categorical <- function(n_levels, embed_dim = 2) {
  paste0("categorical(", n_levels, ",", embed_dim, ")")
}

#' @title Ordinal warping (learned ordered positions)
#' @param n_levels number of ordered levels (0..n_levels-1)
#' @return string e.g. \code{"ordinal(4)"}
#' @export
warp_ordinal <- function(n_levels) {
  paste0("ordinal(", n_levels, ")")
}

#' @title Piecewise-linear monotone warping with knots (Xiong et al. 2007)
#'
#' @description
#' Implements the non-stationary input warping of Xiong, Chen, Apley & Ding (2007,
#' \emph{Int. J. Numer. Meth. Engng}).  The domain \eqn{[0,1]} is split into
#' \eqn{K+1} intervals by \eqn{K} interior knots, each carrying a learnable
#' positive slope \eqn{s_k = \exp(r_k)}.  The warp is:
#' \deqn{w(x) = \sum_{j<k} s_j (t_{j+1}-t_j) + s_k (x-t_k)}
#' for \eqn{x \in [t_k, t_{k+1})}, giving a continuous, monotone
#' piecewise-linear function with \eqn{K+1} free parameters.
#'
#' This is the same construction as the \code{knots} argument in
#' \pkg{DiceKriging}.
#'
#' @param n_knots number of interior knots \eqn{K \ge 1} (default 3)
#' @param knot_positions optional numeric vector of \eqn{K} knot positions
#'   strictly inside \eqn{(0,1)}, in increasing order.
#'   When \code{NULL} (default), knots are placed uniformly at
#'   \eqn{1/(K+1), 2/(K+1), \ldots, K/(K+1)}.
#' @return warp specification string, e.g. \code{"knots(3)"} or
#'   \code{"knots(0.25:0.5:0.75)"}
#' @references
#'   Xiong, Y., Chen, W., Apley, D. & Ding, X. (2007).
#'   A non-stationary covariance-based Kriging method for metamodelling
#'   in engineering design.
#'   \emph{International Journal for Numerical Methods in Engineering},
#'   71(6), 733--756.
#' @seealso \code{\link{WarpKriging}}
#' @export
warp_knots <- function(n_knots = 3, knot_positions = NULL) {
  if (!is.null(knot_positions) && length(knot_positions) > 0) {
    paste0("knots(", paste(knot_positions, collapse = ":"), ")")
  } else {
    paste0("knots(", as.integer(n_knots), ")")
  }
}

# -----------------------------------------------------------------------
#  String / factor column encoding helper
# -----------------------------------------------------------------------

# TRUE for a single spec that warps all the columns at once and must be the
# only spec (C++ WarpKriging::build_warps): mlp_joint(...). It is passed
# unchanged, never recycled to one per column (#503).
.is_joint_warping <- function(warping) {
  length(warping) == 1L &&
    grepl("^\\s*mlp_joint\\s*(\\(.*)?$", tolower(warping[1]))
}

# Detect character or factor columns in X (data.frame, matrix, or vector),
# encode them as integers 0..L-1, and rewrite the warping spec to include
# level names.  Returns list(X = numeric_matrix, warping = updated_specs).
.encode_string_columns <- function(X, warping) {
  if (is.data.frame(X)) {
    d <- ncol(X)
  } else {
    X <- as.matrix(X)
    d <- ncol(X)
  }
  warping <- as.character(warping)
  joint <- .is_joint_warping(warping)
  if (length(warping) == 1 && d > 1 && !joint)
    warping <- rep(warping, d)

  X_num <- matrix(NA_real_, nrow = nrow(X), ncol = d)
  warping_out <- warping

  for (j in seq_len(d)) {
    col <- if (is.data.frame(X)) X[[j]] else X[, j]
    if (is.factor(col) || is.character(col)) {
      if (joint)
        stop(sprintf(
          "Column %d contains strings/factors but warping '%s' is a joint spec: mlp_joint takes numeric columns only",
          j, warping[1]))
      col <- as.character(col)
      labels <- sort(unique(col))
      label_map <- setNames(seq_along(labels) - 1L, labels)
      X_num[, j] <- as.numeric(label_map[col])

      # Parse and rewrite warping spec
      spec <- trimws(warping_out[j])
      spec_lower <- tolower(spec)
      names_str <- paste0('[', paste0('"', labels, '"', collapse = ','), ']')

      if (grepl('^categorical', spec_lower)) {
        # Extract embed_dim if present
        embed_dim <- 2L
        m <- regmatches(spec, regexec('\\(([^)]*)\\)', spec))[[1]]
        if (length(m) == 2 && nchar(m[2]) > 0) {
          parts <- trimws(strsplit(m[2], ',')[[1]])
          if (length(parts) >= 2)
            embed_dim <- as.integer(parts[length(parts)])
        }
        warping_out[j] <- paste0('categorical(', names_str, ',', embed_dim, ')')
      } else if (grepl('^ordinal', spec_lower)) {
        warping_out[j] <- paste0('ordinal(', names_str, ')')
      } else {
        stop(sprintf(
          "Column %d contains strings/factors but warping spec '%s' is not 'categorical' or 'ordinal'",
          j, spec))
      }
    } else {
      X_num[, j] <- as.numeric(col)
    }
  }

  list(X = X_num, warping = warping_out)
}

# Check whether X has any string or factor columns.
.has_string_columns <- function(X) {
  if (is.data.frame(X)) {
    any(vapply(X, function(col) is.character(col) || is.factor(col), logical(1)))
  } else {
    is.character(X)
  }
}

# Encode X using level names already stored in warping specs.
# Used by predict/simulate/update after the model is fitted.
.encode_X_from_warping <- function(X, warping) {
  if (!.has_string_columns(X))
    return(as.matrix(X))
  res <- .encode_string_columns(X, warping)
  res$X
}

# -----------------------------------------------------------------------
#  Constructor
# -----------------------------------------------------------------------

#' @title Create a WarpKriging model
#'
#' @description Kriging with per-variable input warping.  Each input
#' dimension is independently transformed before the GP kernel is
#' evaluated.  Supports continuous, categorical, ordinal variables
#' and joint deep kernel learning.
#'
#' @param y numeric vector of observations (n)
#' @param X numeric matrix of inputs (n x d)
#' @param warping character vector of warp specifications, one per column
#'   of X. Use \code{warp_*()} helpers or plain strings:
#'   \code{"none"}, \code{"affine"}, \code{"boxcox"}, \code{"kumaraswamy"},
#'   \code{"neural_mono(8)"}, \code{"mlp(16:8,2,selu)"},
#'   \code{"knots(3)"}, \code{"knots(0.25:0.5:0.75)"},
#'   \code{"categorical(5,2)"}, \code{"ordinal(4)"}. A single per-variable
#'   spec is recycled to every column. A single joint spec
#'   \code{"mlp_joint(h1:h2,d_out,act)"} (e.g. \code{"mlp_joint(16:8,2,selu)"})
#'   takes all the columns at once and is passed as is, for any number of
#'   columns; it must be the only spec.
#' @param kernel covariance kernel: "gauss", "matern3_2", "matern5_2", "exp"
#' @param regmodel trend: "constant", "linear", "quadratic"
#' @param normalize logical; normalise continuous inputs?
#' @param optim optimiser: \code{"BFGS"} (default; joint L-BFGS-B on the warp
#'   parameters and theta), \code{"BFGSk"} for k starts (e.g.
#'   \code{"BFGS10"}), \code{"BFGS+Adam"} (bi-level: Adam on the warp
#'   parameters, L-BFGS-B on theta), or \code{"none"} to skip optimisation and
#'   keep the values passed in \code{parameters} (e.g. to rebuild a model with
#'   frozen hyper-parameters). The default is \code{"BFGS"} for every warping
#'   (1.2.2: \code{"BFGS+Adam"}), while \code{MLPKriging}, the \code{mlp_joint}
#'   model, defaults to \code{"BFGS4"}: a known inconsistency of 2.0 (see
#'   \code{docs/Migration-2.0.md}, section 27). With \code{mlp_joint}, pass
#'   \code{optim = "BFGS4"}, e.g.
#'   \code{WarpKriging(y, X, "mlp_joint(16:8,2,selu)", "gauss", optim = "BFGS4")},
#'   or use \code{MLPKriging}.
#' @param objective "LL" (log-likelihood)
#' @param parameters optional named list of initial hyper-parameter values
#'   and/or optimiser knobs. Recognised entries:
#'   \itemize{
#'     \item \code{theta}: numeric vector of GP range parameters (length
#'       \code{feature_dim}), used as the L-BFGS start point (or kept as-is
#'       when \code{optim = "none"}).
#'     \item \code{warp_params}: numeric vector of packed warping parameters
#'       (see \code{warp_params()}), same convention as \code{theta}.
#'     \item \code{noise}: numeric vector of per-observation noise variances
#'       (length n); equivalent to passing \code{noise=}.
#'     \item \code{adam_lr}, \code{max_iter_adam}, \code{max_iter_bfgs}:
#'       optimiser knobs, numeric or string.
#'     \item \code{calibration_folds}: number of folds of the K-fold
#'       calibration of the predictive variance of a joint MLP warp
#'       (default 5, 0 disables).
#'   }
#' @param noise numeric vector of per-observation noise variances (length n),
#'   or \code{NULL} (default) for noise-free interpolation. When set, the GP
#'   uses the NoiseKriging likelihood \eqn{diag(C) = \sigma^2 + noise_i}.
#'   (Homogeneous-nugget \emph{estimation} is not available for WarpKriging.)
#' @param method covariance method: only \code{"exact"} is implemented for
#'   WarpKriging (same argument as \code{\link{Kriging}}).
#'
#' @return An S3 object of class "WarpKriging".
#'
#' @examples
#' # Continuous with Kumaraswamy warping
#' X <- as.matrix(c(0.0, 0.25, 0.5, 0.75, 1.0))
#' f <- function(x) 1 - 1/2 * (sin(12*x)/(1+x) + 2*cos(7*x)*x^5 + 0.7)
#' y <- f(X)
#' k <- WarpKriging(y, X, warping = "kumaraswamy", kernel = "gauss")
#' print(k)
#'
#' # Mixed: 1 continuous + 1 categorical (3 levels)
#' n <- 15
#' X_mix <- cbind(runif(n), rep(0:2, length.out = n))
#' y_mix <- sin(2 * pi * X_mix[, 1]) * c(1, 2, 0.5)[X_mix[, 2] + 1]
#' k2 <- WarpKriging(y_mix, X_mix,
#'          warping = c("mlp(16:8,2,selu)", "categorical(3,2)"),
#'          kernel = "matern5_2")
#'
#' @export
WarpKriging <- function(y, X, warping,
                        kernel = "gauss",
                        regmodel = "constant",
                        normalize = FALSE,
                        optim = "BFGS",
                        objective = "LL",
                        parameters = NULL,
                        noise = NULL,
                        method = "exact") {
  y <- as.numeric(y)
  warping <- as.character(warping)

  if (.has_string_columns(X)) {
    enc <- .encode_string_columns(X, warping)
    X <- enc$X
    warping <- enc$warping
  } else {
    X <- as.matrix(X)
  }

  # Recycle a single per-variable warp spec to one per input dimension; a
  # single joint spec (mlp_joint) takes every column and stays alone.
  if (length(warping) == 1L && ncol(X) > 1L && !.is_joint_warping(warping))
    warping <- rep(warping, ncol(X))

  ptr <- warpKriging_new(y, X, warping, kernel,
                         regmodel, normalize, optim, objective,
                         parameters, noise, method)
  obj <- list(ptr = ptr)
  return(classWarpKriging(obj))
}

# -----------------------------------------------------------------------
#  S3 methods
# -----------------------------------------------------------------------

#' @method print WarpKriging
#' @export
print.WarpKriging <- function(x, ...) {
  cat(warpKriging_summary(x$ptr))
  invisible(x)
}

#' @method summary WarpKriging
#' @export
summary.WarpKriging <- function(object, ...) {
  warpKriging_summary(object$ptr)
}

#' @title Fit a WarpKriging model to data
#'
#' @description (Re-)fit an already-constructed WarpKriging object on new
#'   data.  The warping specification and kernel are kept from construction.
#'
#' @param object WarpKriging object (created with the constructor or an
#'   empty-kernel call)
#' @param y numeric vector of observations (n)
#' @param X numeric matrix of inputs (n x d)
#' @param regmodel trend: "constant", "linear", "quadratic"
#' @param normalize logical; normalise continuous inputs?
#' @param optim optimiser; \code{"none"} keeps the values from \code{parameters}
#' @param objective "LL" (log-likelihood)
#' @param parameters optional named list of initial hyper-parameter values
#'   (\code{theta}, \code{warp_params}, \code{noise}) and/or optimiser knobs
#'   (\code{adam_lr}, \code{max_iter_adam}, \code{max_iter_bfgs},
#'   \code{calibration_folds}). See
#'   \code{\link{WarpKriging}}.
#' @param noise numeric vector of per-observation noise variances (length n),
#'   or \code{NULL} (default) for noise-free interpolation.
#' @param method covariance method: only \code{"exact"} is implemented.
#' @param ... ignored
#'
#' @return No return value. WarpKriging object argument is modified.
#'
#' @method fit WarpKriging
#' @export
fit.WarpKriging <- function(object, y, X,
                            regmodel = "constant",
                            normalize = FALSE,
                            optim = "BFGS",
                            objective = "LL",
                            parameters = NULL,
                            noise = NULL,
                            method = "exact", ...) {
  warping <- warpKriging_warping(object$ptr)
  X <- .encode_X_from_warping(X, warping)
  warpKriging_fit(object$ptr,
                  as.numeric(y), X,
                  regmodel, normalize, optim, objective,
                  parameters, noise, method)
  invisible(NULL)
}

#' @title Predict with a WarpKriging model
#' @param object WarpKriging object
#' @param x prediction matrix (m x d)
#' @param return_stdev return standard deviations?
#' @param return_cov return full covariance?
#' @param return_deriv return derivatives of mean and stdev wrt x?
#' @param method \code{"exact"} (default) or \code{"iterative"} /
#'   \code{"iterative(rank)"}: matrix-free conjugate gradient (mean / stdev
#'   only, no per-point noise)
#' @param ... ignored
#' @return list with \code{mean}, optionally \code{stdev}, \code{cov},
#'   \code{mean_deriv}, \code{stdev_deriv}
#' @examples
#' f <- function(x) 1 - 1 / 2 * (sin(12 * x) / (1 + x) + 2 * cos(7 * x) * x^5 + 0.7)
#' X <- as.matrix(seq(0.05, 0.95, length.out = 10))
#' y <- f(X)
#'
#' wk <- WarpKriging(y, X, warping = "kumaraswamy", kernel = "gauss", optim = "BFGS")
#' x <- as.matrix(seq(0, 1, length.out = 101))
#' p <- wk$predict(x, return_stdev = TRUE)
#'
#' plot(f)
#' points(X, y, col = "blue", pch = 16)
#' lines(x, p$mean, col = "blue")
#' polygon(c(x, rev(x)), c(p$mean - 2 * p$stdev, rev(p$mean + 2 * p$stdev)),
#'         border = NA, col = rgb(0, 0, 1, 0.2))
#' @method predict WarpKriging
#' @export
predict.WarpKriging <- function(object, x, return_stdev = TRUE, return_cov = FALSE,
                                return_deriv = FALSE, method = "exact", ...) {
  x <- .encode_X_from_warping(x, warpKriging_warping(object$ptr))
  warpKriging_predict(object$ptr, x, return_stdev, return_cov, return_deriv, method)
}

#' @title Simulate from a WarpKriging model
#' @param object WarpKriging object
#' @param nsim number of simulations
#' @param seed random seed
#' @param x simulation matrix (m x d)
#' @param will_update logical; if TRUE, cache data for update_simulate
#' @param with_noise \code{NULL} (default) or \code{FALSE}: no observation
#'   noise (the simulated latent process). A numeric value gives the
#'   observation-noise \emph{variances} (a scalar or one per row of \code{x},
#'   in the units of \code{y}, like \code{noise} at fit) added as independent
#'   N(0, \code{with_noise}) draws; with \code{will_update = TRUE},
#'   \code{update_simulate()} adds fresh draws again. Negative or \code{NA}
#'   values raise an error. Unlike \code{simulate.Kriging}, there is no
#'   fitted-nugget shortcut: \code{with_noise = TRUE} raises an error.
#' @param ... ignored (a warning is issued for unused arguments)
#' @return matrix (m x nsim)
#' @method simulate WarpKriging
#' @export
simulate.WarpKriging <- function(object, nsim = 1, seed = 123, x,
                                 will_update = FALSE, with_noise = NULL, ...) {
  args <- list(...)
  if (length(args) > 0) warnOnDots(args)
  with_noise <- .simulate_noise_variances(with_noise)
  x <- .encode_X_from_warping(x, warpKriging_warping(object$ptr))
  warpKriging_simulate(object$ptr, as.integer(nsim),
                       as.integer(seed), x,
                       as.logical(will_update), with_noise)
}

## simulate's with_noise for WarpKriging / MLPKriging: NULL / FALSE -> NULL (no
## noise), numeric -> noise variances (validated in C++). TRUE (Kriging's
## "fitted nugget" flag) has no equivalent here.
.simulate_noise_variances <- function(with_noise) {
  if (is.null(with_noise)) return(NULL)
  if (is.logical(with_noise)) {
    if (length(with_noise) == 1 && !is.na(with_noise) && !with_noise) return(NULL)
    stop("simulate: with_noise must be NULL or numeric noise variances ",
         "(no fitted-nugget shortcut for this model)")
  }
  if (!is.numeric(with_noise))
    stop("simulate: with_noise must be NULL or numeric noise variances")
  as.numeric(with_noise)
}

#' @title Update simulated paths with new observations (FOXY algorithm)
#' @param object WarpKriging object (must have called simulate with will_update=TRUE)
#' @param y_u new observations
#' @param X_u new input matrix
#' @param noise_u optional numeric vector of per-observation noise variances
#'   for the update points (length nrow(X_u)); required when the model was
#'   fitted with \code{noise}.
#' @param ... ignored
#' @return matrix (m x nsim) of updated simulated paths
#' @method update_simulate WarpKriging
#' @export
update_simulate.WarpKriging <- function(object, y_u, X_u, noise_u = NULL, ...) {
  X_u <- .encode_X_from_warping(X_u, warpKriging_warping(object$ptr))
  warpKriging_update_simulate(object$ptr, as.numeric(y_u), X_u,
                              if (is.null(noise_u)) NULL else as.numeric(noise_u))
}

#' @title Update a WarpKriging model with new observations
#' @param object WarpKriging object
#' @param y_u new observations
#' @param X_u new input matrix
#' @param refit logical; if TRUE (default), re-optimise hyperparameters.
#'   Set to FALSE for a fast incremental Cholesky update that keeps all
#'   hyper-parameters (and warping parameters) fixed.
#' @param noise_u optional numeric vector of per-observation noise variances
#'   for the update points (length nrow(X_u)). Required when the model was
#'   fitted with \code{noise}; must be omitted otherwise.
#' @param ... ignored
#' @method update WarpKriging
#' @export
update.WarpKriging <- function(object, y_u, X_u, refit = TRUE, noise_u = NULL, ...) {
  X_u <- .encode_X_from_warping(X_u, warpKriging_warping(object$ptr))
  warpKriging_update(object$ptr, as.numeric(y_u), X_u,
                     as.logical(refit),
                     if (is.null(noise_u)) NULL else as.numeric(noise_u))
  invisible(object)
}

#' @title Log-likelihood of the fitted model
#' @param object A Kriging/MLPKriging/WarpKriging model object.
#' @param ... Unused.
#' @method logLikelihood WarpKriging
#' @export
logLikelihood.WarpKriging <- function(object, ...) {
  warpKriging_logLikelihood(object$ptr)
}

#' @title Evaluate log-likelihood at given theta
#' @param object WarpKriging object
#' @param theta range parameter vector
#' @param return_grad return gradient?
#' @param ... ignored
#' @return list with \code{logLikelihood} and optionally \code{gradient}
#' @method logLikelihoodFun WarpKriging
#' @export
logLikelihoodFun.WarpKriging <- function(object, theta, return_grad = FALSE, ...) {
  warpKriging_logLikelihoodFun(object$ptr, theta, return_grad)
}

#' @title Get GP range parameters
#' @param object A Kriging/MLPKriging/WarpKriging model object.
#' @param ... Unused.
#' @return Numeric vector of range parameters.
#' @export
theta <- function(object, ...) UseMethod("theta")

#' @title Get GP range parameters
#' @param object A Kriging/MLPKriging/WarpKriging model object.
#' @param ... Unused.
#' @method theta WarpKriging
#' @export
theta.WarpKriging <- function(object, ...) {
  warpKriging_theta(object$ptr)
}

#' @title Get process variance
#' @param object A Kriging/MLPKriging/WarpKriging model object.
#' @param ... Unused.
#' @return Numeric process variance estimate.
#' @export
sigma2 <- function(object, ...) UseMethod("sigma2")

#' @title Get process variance (concentrated MLE)
#' @param object A Kriging/MLPKriging/WarpKriging model object.
#' @param ... Unused.
#' @method sigma2 WarpKriging
#' @export
sigma2.WarpKriging <- function(object, ...) {
  warpKriging_sigma2(object$ptr)
}

#' @title Get kernel name
#' @param object A Kriging/MLPKriging/WarpKriging model object.
#' @param ... Unused.
#' @return Character scalar naming the covariance kernel.
#' @export
kernel <- function(object, ...) UseMethod("kernel")

#' @title Get kernel name
#' @param object A Kriging/MLPKriging/WarpKriging model object.
#' @param ... Unused.
#' @method kernel WarpKriging
#' @export
kernel.WarpKriging <- function(object, ...) {
  warpKriging_kernel(object$ptr)
}

#' @title Get warping specifications as strings
#' @param object A Kriging/MLPKriging/WarpKriging model object.
#' @param ... Unused.
#' @export
warping <- function(object, ...) UseMethod("warping")

#' @title Get warping specification for a WarpKriging model
#' @param object A Kriging/MLPKriging/WarpKriging model object.
#' @param ... Unused.
#' @method warping WarpKriging
#' @export
warping.WarpKriging <- function(object, ...) {
  warpKriging_warping(object$ptr)
}

#' @title Get feature dimensionality of warped space
#' @param object A Kriging/MLPKriging/WarpKriging model object.
#' @param ... Unused.
#' @method feature_dim WarpKriging
#' @export
feature_dim.WarpKriging <- function(object, ...) {
  warpKriging_featureDim(object$ptr)
}

#' @title Check if the model has been fitted
#' @param object A Kriging/MLPKriging/WarpKriging model object.
#' @param ... Unused.
#' @export
is_fitted <- function(object, ...) UseMethod("is_fitted")

#' @title Check whether a WarpKriging model is fitted
#' @param object A Kriging/MLPKriging/WarpKriging model object.
#' @param ... Unused.
#' @method is_fitted WarpKriging
#' @export
is_fitted.WarpKriging <- function(object, ...) {
  warpKriging_isFitted(object$ptr)
}

#' @title Get training input matrix
#' @param object A fitted model object
#' @param ... ignored
#' @return matrix of training inputs
#' @export
X <- function(object, ...) UseMethod("X")

#' @method X WarpKriging
#' @export
X.WarpKriging <- function(object, ...) {
  warpKriging_X(object$ptr)
}

#' @title Get training output vector
#' @param object A fitted model object
#' @param ... ignored
#' @return vector of training outputs
#' @export
y <- function(object, ...) UseMethod("y")

#' @method y WarpKriging
#' @export
y.WarpKriging <- function(object, ...) {
  warpKriging_y(object$ptr)
}

#' @title Get input centering vector
#' @param object A Kriging/MLPKriging/WarpKriging model object.
#' @param ... Unused.
#' @export
centerX <- function(object, ...) UseMethod("centerX")

#' @title Get input centering vector for a WarpKriging model
#' @param object A Kriging/MLPKriging/WarpKriging model object.
#' @param ... Unused.
#' @method centerX WarpKriging
#' @export
centerX.WarpKriging <- function(object, ...) {
  warpKriging_centerX(object$ptr)
}

#' @title Get input scaling vector
#' @param object A Kriging/MLPKriging/WarpKriging model object.
#' @param ... Unused.
#' @export
scaleX <- function(object, ...) UseMethod("scaleX")

#' @title Get input scaling vector for a WarpKriging model
#' @param object A Kriging/MLPKriging/WarpKriging model object.
#' @param ... Unused.
#' @method scaleX WarpKriging
#' @export
scaleX.WarpKriging <- function(object, ...) {
  warpKriging_scaleX(object$ptr)
}

#' @title Get output centering value
#' @param object A Kriging/MLPKriging/WarpKriging model object.
#' @param ... Unused.
#' @export
centerY <- function(object, ...) UseMethod("centerY")

#' @title Get output centering value for a WarpKriging model
#' @param object A Kriging/MLPKriging/WarpKriging model object.
#' @param ... Unused.
#' @method centerY WarpKriging
#' @export
centerY.WarpKriging <- function(object, ...) {
  warpKriging_centerY(object$ptr)
}

#' @title Get output scaling value
#' @param object A Kriging/MLPKriging/WarpKriging model object.
#' @param ... Unused.
#' @export
scaleY <- function(object, ...) UseMethod("scaleY")

#' @title Get output scaling value for a WarpKriging model
#' @param object A Kriging/MLPKriging/WarpKriging model object.
#' @param ... Unused.
#' @method scaleY WarpKriging
#' @export
scaleY.WarpKriging <- function(object, ...) {
  warpKriging_scaleY(object$ptr)
}

#' @title Get normalize flag
#' @param object A Kriging/MLPKriging/WarpKriging model object.
#' @param ... Unused.
#' @export
normalize <- function(object, ...) UseMethod("normalize")

#' @title Get normalize flag for a WarpKriging model
#' @param object A Kriging/MLPKriging/WarpKriging model object.
#' @param ... Unused.
#' @method normalize WarpKriging
#' @export
normalize.WarpKriging <- function(object, ...) {
  warpKriging_normalize(object$ptr)
}

#' @title Get regression model type
#' @param object A Kriging/MLPKriging/WarpKriging model object.
#' @param ... Unused.
#' @export
regmodel <- function(object, ...) UseMethod("regmodel")

#' @title Get regression model type for a WarpKriging model
#' @param object A Kriging/MLPKriging/WarpKriging model object.
#' @param ... Unused.
#' @method regmodel WarpKriging
#' @export
regmodel.WarpKriging <- function(object, ...) {
  warpKriging_regmodel(object$ptr)
}

#' @title Get trend matrix F
#' @param object A Kriging/MLPKriging/WarpKriging model object.
#' @param ... Unused.
#' @export
F_ <- function(object, ...) UseMethod("F_")

#' @title Get trend matrix F for a WarpKriging model
#' @param object A Kriging/MLPKriging/WarpKriging model object.
#' @param ... Unused.
#' @method F_ WarpKriging
#' @export
F_.WarpKriging <- function(object, ...) {
  warpKriging_F(object$ptr)
}

#' @title Get Cholesky factor T
#' @param object A Kriging/MLPKriging/WarpKriging model object.
#' @param ... Unused.
#' @export
T_ <- function(object, ...) UseMethod("T_")

#' @title Get Cholesky factor T for a WarpKriging model
#' @param object A Kriging/MLPKriging/WarpKriging model object.
#' @param ... Unused.
#' @method T_ WarpKriging
#' @export
T_.WarpKriging <- function(object, ...) {
  warpKriging_T(object$ptr)
}

#' @title Get whitened trend matrix M
#' @param object A Kriging/MLPKriging/WarpKriging model object.
#' @param ... Unused.
#' @export
M <- function(object, ...) UseMethod("M")

#' @title Get whitened trend matrix M for a WarpKriging model
#' @param object A Kriging/MLPKriging/WarpKriging model object.
#' @param ... Unused.
#' @method M WarpKriging
#' @export
M.WarpKriging <- function(object, ...) {
  warpKriging_M(object$ptr)
}

#' @title Get whitened residuals z
#' @param object A Kriging/MLPKriging/WarpKriging model object.
#' @param ... Unused.
#' @export
z <- function(object, ...) UseMethod("z")

#' @title Get whitened residuals z for a WarpKriging model
#' @param object A Kriging/MLPKriging/WarpKriging model object.
#' @param ... Unused.
#' @method z WarpKriging
#' @export
z.WarpKriging <- function(object, ...) {
  warpKriging_z(object$ptr)
}

#' @title Get trend coefficients beta
#' @param object A Kriging/MLPKriging/WarpKriging model object.
#' @param ... Unused.
#' @export
beta <- function(object, ...) UseMethod("beta")

#' @title Get trend coefficients beta for a WarpKriging model
#' @param object A Kriging/MLPKriging/WarpKriging model object.
#' @param ... Unused.
#' @method beta WarpKriging
#' @export
beta.WarpKriging <- function(object, ...) {
  warpKriging_beta(object$ptr)
}

#' @title Get per-observation noise variances
#' @param object A WarpKriging model object.
#' @param ... Unused.
#' @return numeric vector of per-observation noise variances, or a length-0
#'   vector when the model was fitted noise-free.
#' @export
noise <- function(object, ...) UseMethod("noise")

#' @title Get per-observation noise variances for a WarpKriging model
#' @param object A WarpKriging model object.
#' @param ... Unused.
#' @method noise WarpKriging
#' @export
noise.WarpKriging <- function(object, ...) {
  warpKriging_noise(object$ptr)
}

#' @title Get the packed warping parameters
#' @param object A WarpKriging model object.
#' @param ... Unused.
#' @return numeric vector of packed per-dimension warping parameters, in the
#'   optimiser layout (concatenation of each warp's own parameters). Can be
#'   passed back through \code{parameters = list(warp_params = ...)}.
#' @export
warp_params <- function(object, ...) UseMethod("warp_params")

#' @title Get the packed warping parameters for a WarpKriging model
#' @param object A WarpKriging model object.
#' @param ... Unused.
#' @method warp_params WarpKriging
#' @export
warp_params.WarpKriging <- function(object, ...) {
  warpKriging_warpParams(object$ptr)
}

#' @title Covariance matrix between two sets of points (warped kernel)
#' @param object A WarpKriging model object.
#' @param X1 numeric matrix (n1 x d) of input points.
#' @param X2 numeric matrix (n2 x d) of input points.
#' @param ... Unused.
#' @return the n1 x n2 covariance matrix \eqn{\sigma^2 k(\Phi(X1), \Phi(X2))}.
#' @method covMat WarpKriging
#' @export
covMat.WarpKriging <- function(object, X1, X2, ...) {
  w <- warpKriging_warping(object$ptr)
  X1 <- .encode_X_from_warping(X1, w)
  X2 <- .encode_X_from_warping(X2, w)
  warpKriging_covMat(object$ptr, X1, X2)
}

#' @title Deep copy of WarpKriging model
#' @param object WarpKriging object
#' @param ... ignored
#' @return a new independent WarpKriging object
#' @method copy WarpKriging
#' @export
copy.WarpKriging <- function(object, ...) {
  ptr_copy <- warpKriging_copy(object$ptr)
  classWarpKriging(list(ptr = ptr_copy))
}

#' @title Save a WarpKriging model to file
#' @param object WarpKriging object
#' @param filename path to save file
#' @param ... ignored
#' @method save WarpKriging
#' @export
save.WarpKriging <- function(object, filename, ...) {
  if (!is.character(filename))
    stop("'filename' must be a string")
  warpKriging_save(object$ptr, filename)
  invisible(NULL)
}

#' @title Load a WarpKriging model from file
#' @param filename path to saved file
#' @param ... ignored
#' @return WarpKriging object
#' @method load WarpKriging
#' @export
#' @export load.WarpKriging
load.WarpKriging <- function(filename, ...) {
  if (!is.character(filename))
    stop("'filename' must be a string")
  ptr <- warpkriging_load(filename)
  classWarpKriging(list(ptr = ptr))
}
