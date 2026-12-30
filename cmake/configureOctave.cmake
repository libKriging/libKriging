if (NOT LIBKRIGING_SOURCE_DIR)
    message(FATAL_ERROR "LIBKRIGING_SOURCE_DIR not defined")
endif ()

include(${LIBKRIGING_SOURCE_DIR}/cmake/configuration.cmake)

if (NOT OCTAVE_CONFIG_EXECUTABLE)
    find_program(OCTAVE_CONFIG_EXECUTABLE NAMES octave-config)
endif ()

execute_process(COMMAND ${OCTAVE_CONFIG_EXECUTABLE} -p BINDIR
        OUTPUT_VARIABLE OCTAVE_BIN_PATHS
        OUTPUT_STRIP_TRAILING_WHITESPACE)

find_program(OCTAVE_EXECUTABLE
        HINTS ${OCTAVE_BIN_PATHS}
        NAMES octave-cli octave
        )
find_program(OCTAVE_MKOCTFILE
        HINTS ${OCTAVE_BIN_PATHS}
        NAMES mkoctfile
        )

# ── Flatpak detection ────────────────────────────────────────────────────
# Flatpak-installed Octave reports /app/... paths (include dirs, library
# dirs, compiler flags) that only exist inside the sandbox.  We detect this
# early and compute a host-side prefix so that every /app/ path can be
# rewritten to the real location on the host filesystem.
set(_FLATPAK_APP_PREFIX "")
execute_process(COMMAND ${OCTAVE_MKOCTFILE} -p OCTLIBDIR
        OUTPUT_VARIABLE _oct_libdir_check
        OUTPUT_STRIP_TRAILING_WHITESPACE)
if (_oct_libdir_check MATCHES "^/app/" AND NOT EXISTS "${_oct_libdir_check}")
    execute_process(
        COMMAND bash -c "find $ENV{HOME}/.local/share/flatpak/app/org.octave.Octave -path '*/files/lib' -type d -print -quit 2>/dev/null || true"
        OUTPUT_VARIABLE _flatpak_lib
        OUTPUT_STRIP_TRAILING_WHITESPACE)
    if (_flatpak_lib)
        # _flatpak_lib is e.g. .../files/lib  →  prefix is .../files
        get_filename_component(_FLATPAK_APP_PREFIX "${_flatpak_lib}" DIRECTORY)
        message(STATUS "Flatpak Octave detected – host prefix: ${_FLATPAK_APP_PREFIX}")
    endif()
endif()

# Helper macro: rewrite /app/... → <flatpak-prefix>/... in a variable
macro(_flatpak_rewrite VAR)
    if (_FLATPAK_APP_PREFIX AND ${VAR} MATCHES "/app/")
        string(REPLACE "/app/" "${_FLATPAK_APP_PREFIX}/" ${VAR} "${${VAR}}")
    endif()
endmacro()

# below: shell script to list all paramters of mkoctfile
#  for i in ALL_CFLAGS ALL_CXXFLAGS ALL_FFLAGS ALL_LDFLAGS BLAS_LIBS CC CFLAGS CPICFLAG CPPFLAGS CXX CXXFLAGS CXXPICFLAG DL_LD DL_LDFLAGS F77 F77_INTEGER8_FLAG FFLAGS FPICFLAG INCFLAGS INCLUDEDIR LAPACK_LIBS LDFLAGS LD_CXX LD_STATIC_FLAG LFLAGS LIBDIR LIBOCTAVE LIBOCTINTERP OCTAVE_LINK_OPTS OCTINCLUDEDIR OCTAVE_LIBS OCTAVE_LINK_DEPS OCTLIBDIR OCT_LINK_DEPS OCT_LINK_OPTS RDYNAMIC_FLAG SPECIAL_MATH_LIB XTRA_CFLAGS XTRA_CXXFLAGS ; do echo $i=$(mkoctfile -p $i); done
execute_process(COMMAND ${OCTAVE_MKOCTFILE} -p CPPFLAGS
        OUTPUT_VARIABLE OCT_CPPFLAGS
        OUTPUT_STRIP_TRAILING_WHITESPACE)
_flatpak_rewrite(OCT_CPPFLAGS)
if (CMAKE_BUILD_TYPE STREQUAL "Debug")
    set(OCT_CPPFLAGS "${OCT_CPPFLAGS} -DMEX_DEBUG")
endif ()

execute_process(COMMAND ${OCTAVE_MKOCTFILE} -p CXXPICFLAG
        OUTPUT_VARIABLE OCT_CXXPICFLAGS
        OUTPUT_STRIP_TRAILING_WHITESPACE)
execute_process(COMMAND ${OCTAVE_MKOCTFILE} -p ALL_CXXFLAGS
        OUTPUT_VARIABLE OCT_CXXFLAGS
        OUTPUT_STRIP_TRAILING_WHITESPACE)
_flatpak_rewrite(OCT_CXXFLAGS)
if (WIN32)
	# Provided options from mkoctfile could be better if they are split into target_include_directories and set_target_properties(... COMPILE_FLAGS ...)
	# Work around misunderstanding of compiler with backslashs include paths
	if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
		string(REPLACE "\\" "/" OCT_CXXFLAGS ${OCT_CXXFLAGS})
	else()
		logFatalError("Unexpected configuration : WIN32 + ${CMAKE_CXX_COMPILER_ID}")
	endif()
endif()

execute_process(COMMAND ${OCTAVE_MKOCTFILE} -p DL_LDFLAGS
        OUTPUT_VARIABLE OCT_DLLDFLAGS
        OUTPUT_STRIP_TRAILING_WHITESPACE)
_flatpak_rewrite(OCT_DLLDFLAGS)
separate_arguments(OCT_DLLDFLAGS) # transform in list
execute_process(COMMAND ${OCTAVE_MKOCTFILE} -p LDFLAGS
        OUTPUT_VARIABLE OCT_LDFLAGS
        OUTPUT_STRIP_TRAILING_WHITESPACE)
_flatpak_rewrite(OCT_LDFLAGS)
separate_arguments(OCT_LDFLAGS) # transform in list
#execute_process(COMMAND ${OCTAVE_MKOCTFILE} -p LFLAGS
#        OUTPUT_VARIABLE OCT_LFLAGS
#        OUTPUT_STRIP_TRAILING_WHITESPACE)
#separate_arguments(OCT_LFLAGS) # transform in list
#execute_process(COMMAND ${OCTAVE_MKOCTFILE} -p OCTAVE_LIBS
#        OUTPUT_VARIABLE OCT_LIBS
#        OUTPUT_STRIP_TRAILING_WHITESPACE)
#separate_arguments(OCT_LIBS) # transform in list

#foreach (VAR OCT_CPPFLAGS OCT_CXXPICFLAGS OCT_CXXFLAGS OCT_DLLDFLAGS OCT_LDFLAGS OCT_LFLAGS OCT_LIBS)
#    message(STATUS "${VAR} = ${${VAR}}")
#endforeach ()

execute_process(COMMAND ${OCTAVE_MKOCTFILE} -p OCTLIBDIR
        OUTPUT_VARIABLE OCTAVE_LIBRARIES_PATHS
        OUTPUT_STRIP_TRAILING_WHITESPACE)
_flatpak_rewrite(OCTAVE_LIBRARIES_PATHS)

execute_process(COMMAND ${OCTAVE_CONFIG_EXECUTABLE} -v
        OUTPUT_VARIABLE OCTAVE_VERSION_STRING
        OUTPUT_STRIP_TRAILING_WHITESPACE)

if (OCTAVE_VERSION_STRING)
    string(REGEX REPLACE "([0-9]+)\\..*" "\\1" OCTAVE_MAJOR_VERSION ${OCTAVE_VERSION_STRING})
    string(REGEX REPLACE "[0-9]+\\.([0-9]+).*" "\\1" OCTAVE_MINOR_VERSION ${OCTAVE_VERSION_STRING})
    string(REGEX REPLACE "[0-9]+\\.[0-9]+\\.([0-9]+).*" "\\1" OCTAVE_PATCH_VERSION ${OCTAVE_VERSION_STRING})
endif ()

# Octave 10+ uses liboctmex instead of liboctinterp/liboctave for MEX files
if (OCTAVE_MAJOR_VERSION AND OCTAVE_MAJOR_VERSION GREATER_EQUAL 10)
    find_library(OCTAVE_OCTMEX_LIBRARY
            NAMES octmex liboctmex
            HINTS ${OCTAVE_LIBRARIES_PATHS}
            )
    set(OCTAVE_LIBRARIES ${OCTAVE_OCTMEX_LIBRARY})
else()
    find_library(OCTAVE_OCTINTERP_LIBRARY
            NAMES octinterp liboctinterp
            HINTS ${OCTAVE_LIBRARIES_PATHS}
            )
    find_library(OCTAVE_OCTAVE_LIBRARY
            NAMES octave liboctave
            HINTS ${OCTAVE_LIBRARIES_PATHS}
            )
    set(OCTAVE_LIBRARIES ${OCTAVE_OCTINTERP_LIBRARY})
    list(APPEND OCTAVE_LIBRARIES ${OCTAVE_OCTAVE_LIBRARY})
endif()

# On Linux and macOS, do not link the Octave libraries: the MEX file only uses the C MEX API (mx*, mex*), whose symbols are
# resolved from the Octave process that loads it. Linking them records the soname of the Octave used at build time
# (liboctinterp.so.9 for Octave 6; on macOS, the path of the Homebrew package, .../octave/11.3.0/liboctmex.1.dylib), and
# the MEX file then loads in no other version. macOS also needs a link option, in octave_add_mex.
# Windows (import libraries) needs the link.
if (CMAKE_SYSTEM_NAME STREQUAL "Linux" OR APPLE)
    set(OCTAVE_LIBRARIES "")
endif()

# Octave 10+ refuses a MEX file that does not export __octave_mex_soversion__ (see mex_soversion.c). Its value is the
# version of the MEX ABI, 1 since liboctmex was introduced in Octave 10. Always exported, whatever the Octave used at
# build time (older ones ignore it), so that a MEX file built with Octave < 10 also loads in Octave 10+.
set(OCTAVE_MEX_SOVERSION 1)


macro(octave_add_mex)
    set(options)
    set(oneValueArgs NAME)
    set(multiValueArgs SOURCES LINK_LIBRARIES)

    cmake_parse_arguments(ARGS "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if (ARGS_UNPARSED_ARGUMENTS)
        logFatalError("unparsed arguments '${ARGS_UNPARSED_ARGUMENTS}'")
    endif ()

    if (NOT ARGS_NAME)
        logFatalError("octave_add_mex needs NAME")
    endif ()

    if (NOT ARGS_SOURCES)
        logFatalError("octave_add_mex needs SOURCES")
    endif ()

    add_library(${ARGS_NAME} MODULE ${ARGS_SOURCES}
            "${LIBKRIGING_SOURCE_DIR}/bindings/Octave/mlibkriging/mex_soversion.c")
    target_link_libraries(${ARGS_NAME} ${ARGS_LINK_LIBRARIES} ${OCTAVE_LIBRARIES})
    target_compile_definitions(${ARGS_NAME} PRIVATE OCTAVE_MEX_SOVERSION=${OCTAVE_MEX_SOVERSION})
    
    # https://cmake.org/cmake/help/latest/manual/cmake-properties.7.html#properties-on-targets
    set_target_properties(${ARGS_NAME} PROPERTIES
            PREFIX ""
            SUFFIX ".mex")
    # On macOS, MODULE libraries are bundles and must not have VERSION properties
    # as they cause -current_version linker flags which are incompatible with -bundle
    if(APPLE)
        set_target_properties(${ARGS_NAME} PROPERTIES
                VERSION ""
                SOVERSION "")
        # the symbols of the MEX API are looked up at load time, in the libraries of the running Octave
        target_link_options(${ARGS_NAME} PRIVATE "LINKER:-undefined,dynamic_lookup")
    endif()
    #mkoctfile compile = CXX OCT_CPPFLAGS OCT_CXXPICFLAGS OCT_CXXFLAGS -I. -DMEX_DEBUG
    set_target_properties(${ARGS_NAME} PROPERTIES
            COMPILE_FLAGS "${OCT_CPPFLAGS} ${OCT_CXXPICFLAGS} ${OCT_CXXFLAGS}")
    # https://stackoverflow.com/questions/48176641/linking-to-an-executable-under-osx-with-cmake si pb avec bundle_loader
    #mkoctfile link = CXX OCT_CXXFLAGS OCT_DLLDFLAGS OCT_LDFLAGS OCT_LFLAGS OCT_LIBS
    target_link_options(${ARGS_NAME}
            PRIVATE ${OCT_DLLDFLAGS} ${OCT_LDFLAGS}
            )
    # Flatpak remaps host /usr/lib/... to /run/host/usr/lib/... inside the
    # sandbox.  Add the /run/host mirror to RPATH so the mex can find system
    # libs (libblas, liblapack, libgomp, …) when loaded by Flatpak Octave.
    # We also resolve symlinks (e.g. /etc/alternatives) to find the real
    # library directories, since those symlink chains are broken in Flatpak.
    if (_FLATPAK_APP_PREFIX AND NOT APPLE)
        # Include both the Flatpak-internal path (/app/lib/...) for liboctmex
        # and the /run/host mirror for system libs (libblas, liblapack, …)
        set(_flatpak_rpaths "${_oct_libdir_check};/run/host/usr/lib/x86_64-linux-gnu;/run/host/usr/lib")
        # Resolve actual BLAS/LAPACK library paths (they may go through
        # /etc/alternatives symlinks that are broken inside Flatpak)
        foreach(_lib BLAS_LIBRARY LAPACK_LIBRARY)
            if (${_lib})
                get_filename_component(_real "${${_lib}}" REALPATH)
                get_filename_component(_dir "${_real}" DIRECTORY)
                list(APPEND _flatpak_rpaths "/run/host${_dir}")
            endif()
        endforeach()
        list(REMOVE_DUPLICATES _flatpak_rpaths)
        set_target_properties(${ARGS_NAME} PROPERTIES
                BUILD_RPATH "${_flatpak_rpaths}"
                INSTALL_RPATH "${_flatpak_rpaths}")
    endif()
endmacro()

macro(octave_add_test)
    set(options WILL_FAIL)
    set(oneValueArgs NAME FILENAME)
    # https://cmake.org/cmake/help/latest/manual/cmake-properties.7.html#test-properties
    set(multiValueArgs PROPERTIES)

    cmake_parse_arguments(ARGS "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if (ARGS_UNPARSED_ARGUMENTS)
        logFatalError("unparsed arguments '${ARGS_UNPARSED_ARGUMENTS}'")
    endif ()

    if (NOT ARGS_NAME)
        logFatalError("add_mex_function needs NAME")
    endif ()

    if (NOT ARGS_FILENAME)
        logFatalError("add_mex_function needs NAME")
    endif ()

    # to configure command line : http://kirste.userpage.fu-berlin.de/chemnet/use/info/octave/octave_7.html
    if (NOT ARGS_WILL_FAIL)
        add_test(NAME Octave/${ARGS_NAME}
                COMMAND ${OCTAVE_EXECUTABLE} --path ${LIBKRIGING_OCTAVE_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/test_wrapper.m)
    else ()
        # requires crash management for Octave 4 (where exit command causes 'abort')
        add_test(NAME Octave/${ARGS_NAME}
                COMMAND manage_test_crash ${OCTAVE_EXECUTABLE} --path ${LIBKRIGING_OCTAVE_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/test_wrapper.m)
        set_tests_properties(Octave/${ARGS_NAME}
                PROPERTIES
                WILL_FAIL TRUE)
    endif ()
    set_tests_properties(Octave/${ARGS_NAME}
            PROPERTIES
            WORKING_DIRECTORY ${LIBKRIGING_OCTAVE_BINARY_DIR}
            ENVIRONMENT "TESTFILE=${CMAKE_CURRENT_SOURCE_DIR}/${ARGS_FILENAME}"
            LABELS Octave
            ${ARGS_PROPERTIES})
endmacro()




# https://cmake.org/cmake/help/latest/command/mark_as_advanced.html
#mark_as_advanced() # TODO
