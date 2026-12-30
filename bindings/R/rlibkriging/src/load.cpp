// clang-format off
// Must before any other include
#include "libKriging/utils/lkalloc.hpp"

#include <RcppArmadillo.h>
// clang-format on

#include "libKriging/Covariance.hpp"
#include "libKriging/Kriging.hpp"
#include "libKriging/KrigingLoader.hpp"
#include "libKriging/LinearAlgebra.hpp"
#include "libKriging/MLPKriging.hpp"
#include "libKriging/Random.hpp"
#include "libKriging/Trend.hpp"
#include "libKriging/WarpKriging.hpp"

#include <optional>
#include "handle.hpp"
#include "retrofit_utils.hpp"

// [[Rcpp::export]]
Rcpp::List kriging_load(std::string filename) {
  Kriging ok = Kriging::load(filename);

  Rcpp::List obj;
  Rcpp::XPtr<Kriging> impl_copy(new Kriging(ok, ExplicitCopySpecifier{}));
  obj.attr("object") = lk_wrap(impl_copy, "Kriging");
  obj.attr("class") = "Kriging";
  return obj;
}

// [[Rcpp::export]]
SEXP warpkriging_load(std::string filename) {
  auto* wk = new libKriging::WarpKriging(libKriging::WarpKriging::load(filename));
  Rcpp::XPtr<libKriging::WarpKriging> ptr(wk);
  return lk_wrap(ptr, "WarpKriging");
}

// [[Rcpp::export]]
SEXP mlpkriging_load(std::string filename) {
  auto* mk = new libKriging::MLPKriging(libKriging::MLPKriging::load(filename));
  Rcpp::XPtr<libKriging::MLPKriging> ptr(mk);
  return lk_wrap(ptr, "MLPKriging");
}

//' Class of a model saved by libKriging
//'
//' Reads the class of the model stored in a file written by \code{save()} in
//' any libKriging binding, without loading it: \code{load()} uses it to
//' dispatch to \code{load.Kriging}, \code{load.WarpKriging},
//' \code{load.MLPKriging} or \code{load.NestedKriging}.
//'
//' @param filename Path of the file written by \code{save()}.
//' @return \code{"Kriging"} (also for the files of the former
//'   \code{NuggetKriging} / \code{NoiseKriging} classes), \code{"WarpKriging"},
//'   \code{"MLPKriging"} or \code{"NestedKriging"}.
//' @export
//' @examples
//' X <- as.matrix(c(0.0, 0.25, 0.5, 0.75, 1.0))
//' y <- sin(6 * X[, 1])
//' k <- Kriging(y, X, "gauss")
//' f <- tempfile(fileext = ".json")
//' save(k, f)
//' class_saved(f)
// [[Rcpp::export]]
std::string class_saved(std::string filename) {
  switch (KrigingLoader::describe(filename)) {
    case KrigingLoader::KrigingType::Kriging:
      return "Kriging";
      break;
    case KrigingLoader::KrigingType::NuggetKriging:
      return "Kriging";  // NuggetKriging merged into Kriging(noise="nugget")
      break;
    case KrigingLoader::KrigingType::NoiseKriging:
      return "Kriging";  // NoiseKriging merged into Kriging(noise=noise_vector)
      break;
    case KrigingLoader::KrigingType::WarpKriging:
      return "WarpKriging";
      break;
    case KrigingLoader::KrigingType::MLPKriging:
      return "MLPKriging";
      break;
    case KrigingLoader::KrigingType::NestedKriging:
      return "NestedKriging";
      break;
    case KrigingLoader::KrigingType::MultiOutputKriging:
      return "MultiOutputKriging";
      break;
    case KrigingLoader::KrigingType::Unknown:
      Rcpp::stop("Kriging object type unknown.");
      break;
  }
  Rcpp::stop("Kriging object not identified by loader.");
}