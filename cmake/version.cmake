# VERSION must follow pattern : <major>.<minor>.<patch>
set(KRIGING_VERSION_MAJOR 2)
set(KRIGING_VERSION_MINOR 0)
set(KRIGING_VERSION_PATCH 0)
# Pre-release label, empty for a release: "rc<N>" for a release candidate of
# MAJOR.MINOR.PATCH (see RELEASE.md, "Pre-releases"). CMake versions are numeric only, so
# KRIGING_VERSION (project VERSION, library VERSION / SOVERSION, CMake package version) stays
# MAJOR.MINOR.PATCH; the label is carried by KRIGING_VERSION_FULL (semver: libKriging::version(),
# Julia, CITATION, plugin) and KRIGING_VERSION_PEP440 (Python).
set(KRIGING_VERSION_PRERELEASE "rc2")
set(KRIGING_VERSION "${KRIGING_VERSION_MAJOR}.${KRIGING_VERSION_MINOR}.${KRIGING_VERSION_PATCH}")
if(KRIGING_VERSION_PRERELEASE)
  set(KRIGING_VERSION_FULL "${KRIGING_VERSION}-${KRIGING_VERSION_PRERELEASE}")
  set(KRIGING_VERSION_PEP440 "${KRIGING_VERSION}${KRIGING_VERSION_PRERELEASE}")
else()
  set(KRIGING_VERSION_FULL "${KRIGING_VERSION}")
  set(KRIGING_VERSION_PEP440 "${KRIGING_VERSION}")
endif()
