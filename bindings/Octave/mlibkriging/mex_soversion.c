/* This file defines the SOVERSION symbol required by Octave 10+ */
/* It is included in every build of the MEX file: older versions of Octave ignore it, */
/* and a MEX file built with one of them then also loads in Octave 10+ */

/* OCTAVE_MEX_SOVERSION should be defined at compile time via -D flag */
#ifndef OCTAVE_MEX_SOVERSION
#error "OCTAVE_MEX_SOVERSION must be defined"
#endif

const int __octave_mex_soversion__ = OCTAVE_MEX_SOVERSION;
