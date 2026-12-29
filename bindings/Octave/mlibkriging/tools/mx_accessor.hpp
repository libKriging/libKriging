#ifndef LIBKRIGING_BINDINGS_OCTAVE_TOOLS_MX_ACCESSOR_HPP
#define LIBKRIGING_BINDINGS_OCTAVE_TOOLS_MX_ACCESSOR_HPP

#include "libKriging/utils/lk_armadillo.hpp"

#include <cmath>
#include <cstring>

#include "ObjectAccessor.hpp"
#include "mex.h"

enum class eMxType { String, Matrix, Uint64, Int32, Logical, Scalar, Unknown };

std::ostream& operator<<(std::ostream& o, eMxType type);

eMxType get_type(mxArray*);

// mxArrayToString that also accepts a MATLAB string scalar (what a double-quoted literal is in
// MATLAB; a char array in Octave), which mxArrayToString rejects. Returns nullptr if x is neither;
// the caller frees the result with mxFree.
inline char* mxStringOrCharToString(const mxArray* x) {
  if (mxIsClass(x, "string")) {
    mxArray* in = const_cast<mxArray*>(x);
    mxArray* out[1] = {};
    if (mexCallMATLAB(1, out, 1, &in, "char") != 0 || out[0] == nullptr)
      return nullptr;
    char* str = mxArrayToString(out[0]);
    mxDestroyArray(out[0]);
    return str;
  }
  return mxArrayToString(x);
}

template <typename T>
struct converter_trait {
  using type = T;
};

template <>
struct converter_trait<ObjectRef> {
  using type = ObjectCollector::ref_t;
};

template <typename T>
auto converter(mxArray*, const std::string& parameter);

template <typename T>
void setter(const T&, mxArray*&);

/* Specialization */

template <>
inline auto converter<mxArray*>(mxArray* x, const std::string& /*parameter*/) {
  return x;
}

template <>
inline auto converter<std::string>(mxArray* x, const std::string& parameter) {
  if (mxIsClass(x, "string")) {
    // Matlab's String class is encapsulated, use Matlab call to convert it to char array
    mxArray* char_array[1] = {};
    mexCallMATLAB(1, char_array, 1, &x, "char");
    x = char_array[0];
  }

  auto* chars = mxArrayToString(x);
  if (chars == nullptr) {
    throw MxException(LOCATION(), "mLibKriging:badType", parameter, " is not a string");
  }

  return std::string{chars};
}

template <>
inline auto converter<arma::vec>(mxArray* x, const std::string& parameter) {
  if (!mxIsDouble(x) || mxIsComplex(x) || mxGetNumberOfDimensions(x) > 2) {
    throw MxException(LOCATION(), "mLibKriging:badType", parameter, " is not a vector of double");
  }
  const arma::uword nrow = mxGetM(x);
  const arma::uword ncol = mxGetN(x);
  if (ncol > 1) {
    throw MxException(LOCATION(), "mLibKriging:badType", parameter, " is not a vector of double");
  }
  double* data = mxGetPr(x);
  return arma::vec{data, nrow, false, true};
}

template <>
inline auto converter<arma::rowvec>(mxArray* x, const std::string& parameter) {
  if (!mxIsDouble(x) || mxIsComplex(x) || mxGetNumberOfDimensions(x) > 2) {
    throw MxException(LOCATION(), "mLibKriging:badType", parameter, " is not a row vector of double");
  }
  const arma::uword nrow = mxGetM(x);
  const arma::uword ncol = mxGetN(x);
  if (nrow > 1) {
    throw MxException(LOCATION(), "mLibKriging:badType", parameter, " is not a row vector of double");
  }
  double* data = mxGetPr(x);
  return arma::rowvec{data, ncol, false, true};
}

template <>
inline auto converter<arma::mat>(mxArray* x, const std::string& parameter) {
  if (!mxIsDouble(x) || mxIsComplex(x) || mxGetNumberOfDimensions(x) > 2) {
    throw MxException(LOCATION(), "mLibKriging:badType", parameter, " is not a matrix of double");
  }
  const arma::uword nrow = mxGetM(x);
  const arma::uword ncol = mxGetN(x);
  double* data = mxGetPr(x);
  return arma::mat{data, nrow, ncol, false, true};
}

template <>
inline auto converter<ObjectRef>(mxArray* x, const std::string& /*parameter*/) {
  return getObject(x);
}

// A real double scalar holding an integer in [lo, hi]: the default numeric type
// of Octave / MATLAB, so that k.simulate(10, 123, X, false) works as well as
// k.simulate(int32(10), int32(123), X, false).
inline bool is_integer_valued_double(mxArray* x, double lo, double hi) {
  if (!mxIsDouble(x) || mxIsComplex(x) || mxGetNumberOfElements(x) != 1) {
    return false;
  }
  const double v = mxGetScalar(x);
  return std::isfinite(v) && v == std::floor(v) && v >= lo && v <= hi;
}

template <>
inline auto converter<uint64_t>(mxArray* x, const std::string& parameter) {
  if (mxIsUint64(x) && !mxIsComplex(x) && mxGetNumberOfElements(x) == 1) {
    return *static_cast<uint64_t*>(mxGetData(x));
  }
  if (is_integer_valued_double(x, 0.0, 9007199254740992.0)) {  // 2^53, exact in a double
    return static_cast<uint64_t>(mxGetScalar(x));
  }
  throw MxException(LOCATION(),
                    "mLibKriging:badType",
                    parameter,
                    " is not an unsigned 64bits int (nor a non-negative integer-valued double)");
}

template <>
inline auto converter<int32_t>(mxArray* x, const std::string& parameter) {
  if (mxIsInt32(x) && !mxIsComplex(x) && mxGetNumberOfElements(x) == 1) {
    return *static_cast<int32_t*>(mxGetData(x));
  }
  if (is_integer_valued_double(x, -2147483648.0, 2147483647.0)) {
    return static_cast<int32_t>(mxGetScalar(x));
  }
  throw MxException(
      LOCATION(), "mLibKriging:badType", parameter, " is not a 32bits int (nor an integer-valued double)");
}

template <>
inline auto converter<bool>(mxArray* x, const std::string& parameter) {
  if (!mxIsLogicalScalar(x) || mxIsComplex(x) || mxGetNumberOfElements(x) != 1) {
    throw MxException(LOCATION(), "mLibKriging:badType", parameter, " is not an logical");
  }
  return mxIsLogicalScalarTrue(x);
}

template <>
inline auto converter<double>(mxArray* x, const std::string& parameter) {
  if (!mxIsDouble(x) || mxIsComplex(x) || mxGetNumberOfElements(x) != 1) {
    throw MxException(LOCATION(), "mLibKriging:badType", parameter, " is not a double");
  }
  return *static_cast<double*>(mxGetData(x));
}

template <>
inline void setter<std::string>(const std::string& v, mxArray*& x) {
  x = mxCreateString(v.c_str());
}

template <>
inline void setter<arma::vec>(const arma::vec& v, mxArray*& x) {
  x = mxCreateNumericMatrix(v.n_rows, v.n_cols, mxDOUBLE_CLASS, mxREAL);
  if (false && v.mem_state == 0 && v.n_elem > arma::arma_config::mat_prealloc) {
    // FIXME hard trick; use internal implementation of arma::~Mat
    arma::access::rw(v.mem_state) = 2;
    mxSetPr(x, const_cast<double*>(v.memptr()));
  } else {
    std::memcpy(mxGetPr(x), v.memptr(), sizeof(double) * v.n_rows * v.n_cols);
  }
}

template <>
inline void setter<arma::rowvec>(const arma::rowvec& v, mxArray*& x) {
  x = mxCreateNumericMatrix(v.n_rows, v.n_cols, mxDOUBLE_CLASS, mxREAL);
  if (false && v.mem_state == 0 && v.n_elem > arma::arma_config::mat_prealloc) {
    // FIXME hard trick; use internal implementation of arma::~Mat
    arma::access::rw(v.mem_state) = 2;
    mxSetPr(x, const_cast<double*>(v.memptr()));
  } else {
    std::memcpy(mxGetPr(x), v.memptr(), sizeof(double) * v.n_rows * v.n_cols);
  }
}

template <>
inline void setter<arma::mat>(const arma::mat& v, mxArray*& x) {
  x = mxCreateNumericMatrix(v.n_rows, v.n_cols, mxDOUBLE_CLASS, mxREAL);
  if (false && v.mem_state == 0 && v.n_elem > arma::arma_config::mat_prealloc) {
    // FIXME hard trick; use internal implementation of arma::~Mat
    arma::access::rw(v.mem_state) = 2;
    mxSetPr(x, const_cast<double*>(v.memptr()));
  } else {
    std::memcpy(mxGetPr(x), v.memptr(), sizeof(double) * v.n_rows * v.n_cols);
  }
}

template <>
inline void setter<arma::cube>(const arma::cube& v, mxArray*& x) {
  const mwSize dims[3] = {v.n_rows, v.n_cols, v.n_slices};
  x = mxCreateNumericArray(3, dims, mxDOUBLE_CLASS, mxREAL);
  std::memcpy(mxGetPr(x), v.memptr(), sizeof(double) * v.n_elem);
}

template <>
inline void setter<uint64_t>(const uint64_t& v, mxArray*& x) {
  x = mxCreateNumericMatrix(1, 1, mxUINT64_CLASS, mxREAL);
  *static_cast<uint64_t*>(mxGetData(x)) = v;
}

template <>
inline void setter<int32_t>(const int32_t& v, mxArray*& x) {
  // int32, not uint64: a uint64 array with only its low 4 bytes written turned
  // -1 (e.g. Parallel.get_blas_threads_min_n(), automatic) into 4294967295
  x = mxCreateNumericMatrix(1, 1, mxINT32_CLASS, mxREAL);
  *static_cast<int32_t*>(mxGetData(x)) = v;
}

template <>
inline void setter<bool>(const bool& v, mxArray*& x) {
  x = mxCreateLogicalScalar(v);
}

template <>
inline void setter<double>(const double& v, mxArray*& x) {
  x = mxCreateDoubleScalar(v);
}

template <>
inline void setter<EmptyObject>(const EmptyObject& /*v*/, mxArray*& x) {
  x = mxCreateNumericMatrix(0, 0, mxUINT64_CLASS, mxREAL);
}

// Specialization for mxArray* - just pass through (already an mxArray*)
template <>
inline void setter<mxArray*>(mxArray* const& v, mxArray*& x) {
  x = v;
}

#endif  // LIBKRIGING_BINDINGS_OCTAVE_TOOLS_MX_ACCESSOR_HPP
