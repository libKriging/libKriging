#!/usr/bin/env bash
set -eo pipefail

if [ $# -ne 3 ] && [ $# -ne 4 ]; then
  echo "libKriging version updater"
  echo "Usage: $0 MAJOR MINOR PATCH [rcN]"
  echo "Updates cmake/version.cmake and the R DESCRIPTION only: see RELEASE.md for the other files"
  echo "(CITATION.cff, plugin.json, Project.toml, CHANGELOG.md) and run tools/release/check_versions.py."
  exit 1
fi

BASEDIR=$(git rev-parse --show-toplevel)

KRIGING_VERSION_MAJOR=$1
KRIGING_VERSION_MINOR=$2
KRIGING_VERSION_PATCH=$3
KRIGING_VERSION_PRERELEASE=${4:-}
DATE=$(date +'%Y-%m-%d')

# Update main libKriging version
cat > "${BASEDIR}"/cmake/version.cmake <<EOF
# VERSION must follow pattern : <major>.<minor>.<patch>
set(KRIGING_VERSION_MAJOR $KRIGING_VERSION_MAJOR)
set(KRIGING_VERSION_MINOR $KRIGING_VERSION_MINOR)
set(KRIGING_VERSION_PATCH $KRIGING_VERSION_PATCH)
# Pre-release label, empty for a release: "rc<N>" for a release candidate of
# MAJOR.MINOR.PATCH (see RELEASE.md, "Pre-releases"). CMake versions are numeric only, so
# KRIGING_VERSION (project VERSION, library VERSION / SOVERSION, CMake package version) stays
# MAJOR.MINOR.PATCH; the label is carried by KRIGING_VERSION_FULL (semver: libKriging::version(),
# Julia, CITATION, plugin) and KRIGING_VERSION_PEP440 (Python).
set(KRIGING_VERSION_PRERELEASE "$KRIGING_VERSION_PRERELEASE")
set(KRIGING_VERSION "\${KRIGING_VERSION_MAJOR}.\${KRIGING_VERSION_MINOR}.\${KRIGING_VERSION_PATCH}")
if(KRIGING_VERSION_PRERELEASE)
  set(KRIGING_VERSION_FULL "\${KRIGING_VERSION}-\${KRIGING_VERSION_PRERELEASE}")
  set(KRIGING_VERSION_PEP440 "\${KRIGING_VERSION}\${KRIGING_VERSION_PRERELEASE}")
else()
  set(KRIGING_VERSION_FULL "\${KRIGING_VERSION}")
  set(KRIGING_VERSION_PEP440 "\${KRIGING_VERSION}")
endif()
EOF

# Update rlibKriging version (R has no pre-release syntax: set a pre-release version by hand,
# strictly between the last release and the target, e.g. 1.99-1 for 2.0.0-rc1)
if [ -z "${KRIGING_VERSION_PRERELEASE}" ]; then
  sed -i.bak -e "s/^Version: .*$/Version: ${KRIGING_VERSION_MAJOR}.${KRIGING_VERSION_MINOR}-${KRIGING_VERSION_PATCH}/" \
    "${BASEDIR}"/bindings/R/rlibkriging/DESCRIPTION
fi
sed -i.bak -e "s/^Date: .*$/Date: $DATE/" \
  "${BASEDIR}"/bindings/R/rlibkriging/DESCRIPTION
rm -f "${BASEDIR}"/bindings/R/rlibkriging/DESCRIPTION.bak

# The Python test (loading_test.py) reads cmake/version.cmake: nothing to update there.
# No commit and no tag: the version is bumped on a release branch through a pull request
# and the maintainer tags the merge commit on master (RELEASE.md).
