# Releasing libKriging

How a version is prepared, checked and published. Maintainers only.

## Version numbers

`MAJOR.MINOR.PATCH` ([Semantic Versioning](https://semver.org/)):

- **patch**: fixes, documentation, packaging, CI; no API or numerical change;
- **minor**: new features or new supported platforms, backward compatible;
- **major**: incompatible changes.

A released number is never reused: PyPI refuses to upload a version twice, and a tag that was already built has published
assets. If a release is wrong, fix it forward with the next patch, as 1.2.1 did for 1.2.0.

## 1. Prepare the release

Work on a `release/X.Y.Z` branch and open a pull request into `master`. Never push to `master` directly.

1. **CHANGELOG.md**
   - rename `## [Unreleased]` into `## [X.Y.Z] - YYYY-MM-DD` and add a fresh empty `## [Unreleased]` above it. The
     GitHub release notes are extracted from the section whose heading starts with `## [X.Y.Z]`, so keep that form
     (for `X.Y.0`, they are `docs/release-notes-X.Y.md` if it exists: update it too);
   - add the `[X.Y.Z]: https://github.com/libKriging/libKriging/compare/vPREVIOUS...vX.Y.Z` link at the bottom and
     point `[Unreleased]` at `vX.Y.Z...master`;
   - add the row of the version to the "Released versions" table;
   - list breaking changes explicitly, with the migration.
2. **Version and date**, in all of these files (the release date must be the same in the three that carry one):

   | File | Field |
   |---|---|
   | `cmake/version.cmake` | `KRIGING_VERSION_MAJOR`, `_MINOR`, `_PATCH` (the reference) |
   | `CITATION.cff` | `version`, `date-released` |
   | `.claude-plugin/plugin.json` | `version` |
   | `bindings/Julia/jlibkriging/Project.toml` | `version` |
   | `bindings/R/rlibkriging/DESCRIPTION` | `Version` (written `X.Y-Z`, e.g. `1.2-2`), `Date` |

3. Run the check; CI runs it on every push (job `guideline-checks`) and again on the tag:

   ```shell
   python3 tools/release/check_versions.py
   ```

4. Merge the pull request once CI is green.

## 2. Publish

Tag the merge commit on `master` and push the tag:

```shell
git tag vX.Y.Z
git push origin vX.Y.Z
```

Every `v*` tag starts the `release-*` workflows (they can also be started by hand with a `release-tag` input). Each one
first checks the tag against the code (`check_versions.py --tag`): a `vX.Y.Z` tag must equal the version exactly. A tag whose
patch is not a number (such as `v1.2.h`) only has to match `MAJOR.MINOR` and is published as a draft release.

| Workflow | Result |
|---|---|
| `release-cpp.yml` | C++ library archives (Linux, macOS, Windows) |
| `release-python.yml` | `pylibkriging` wheels, attached to the release and uploaded to PyPI (refused if the version is already there; needs the `TWINE_PASSWORD` secret). macOS wheels: arm64, macOS ≥ 11 (`MACOSX_DEPLOYMENT_TARGET` in `tools/release/python-release.sh`) |
| `release-octave.yml` | `mLibKriging` packages for Octave (Linux, macOS, Windows) |
| `release-matlab.yml` | `mLibKriging` package for MATLAB, Linux x86-64 only (`..._MATLAB-<release>.tgz`); its tests run in `matlab-actions/run-command`, the only place where MATLAB is licensed for a public repository without a token. It fails if no package is built |
| `release-r.yml` | `rlibkriging` archives |
| `release-julia.yml` | tests the Julia binding on the tag; it does not publish anything |

The `cpp`, `python`, `r`, `octave` and `matlab` workflows each create the GitHub release if it does not exist yet, with
the same notes whichever is first (`tools/release/release_notes.py`): `docs/release-notes-X.Y.md` for `X.Y.0` and its
candidates if the file exists, else the `[X.Y.Z]` section of the changelog. GitHub refuses notes of more than 125000
characters: a longer section needs a `docs/release-notes-X.Y.md`. CI checks it (job `guideline-checks`); to read the notes
before the tag:

```shell
python3 tools/release/release_notes.py --tag vX.Y.Z
```

A `workflow_dispatch` run with a `release-tag` input is **not** a dry run: it builds, creates the GitHub release (and
the tag, on the default branch, if it does not exist), uploads the assets and, for a `vX.Y.Z` tag, uploads to PyPI.
Only `release-julia.yml` publishes nothing.

The other packages follow `master` through `sync-as-submodule.yml`, on every push to `master`:

- `rlibkriging` (R package repository) gets the new submodule commits;
- `JLibKriging.jl` (the installable Julia package) gets the new libKriging sources. It is installed from its URL: it is
  not in Julia's General registry, and nothing asks for its registration (see its README before any request).

## Pre-releases (release candidates)

A release candidate `X.Y.Z-rcN` is prepared like a release (section 1, on a `release/X.Y.Z-rcN` branch), with these
differences:

| File | Field | Example for `2.0.0-rc1` |
|---|---|---|
| `cmake/version.cmake` | `KRIGING_VERSION_MAJOR/MINOR/PATCH` = the target, `KRIGING_VERSION_PRERELEASE` = `"rcN"` (`""` for a release) | `2`, `0`, `0`, `"rc1"` |
| `CITATION.cff`, `.claude-plugin/plugin.json`, `bindings/Julia/jlibkriging/Project.toml` | version, semver form | `2.0.0-rc1` |
| `bindings/R/rlibkriging/DESCRIPTION` | `Version`: R has no pre-release syntax, so any number strictly between the last release and the target | `1.99-1` |
| `CHANGELOG.md` | keep `## [X.Y.Z] - unreleased`; add an empty `## [Unreleased]` above it (changes after the candidate, moved into `[X.Y.Z]` at the release), a "Released versions" row and a compare link `[X.Y.Z-rcN]` | |

What follows from it:

- CMake versions are numeric: `project(VERSION)`, the library file (`libKriging.so.2.0.0`, SONAME `libKriging.so.2`)
  and the CMake package version are those of the target. `libKriging::version()` returns `2.0.0-rc1`, the Python package
  is `2.0.0rc1` (PEP 440, `pip install --pre`), the R archives are named `rlibkriging_2.0.0rc1_*`.
- `check_versions.py --tag` accepts only the tag `vX.Y.Z-rcN` while the label is set, and refuses `vX.Y.Z`.
- The `release-*` workflows publish a GitHub **pre-release** (not shown as the latest release), with the notes of
  its target `X.Y.Z`; a tag other than a plain `vX.Y.Z` also skips the PyPI upload, so a release candidate is not
  on PyPI.
- `sync-as-submodule.yml` does not update `JLibKriging.jl` while the label is set: its `update_sources.sh` reads only
  MAJOR.MINOR.PATCH and would give the final version number `X.Y.Z` to the candidate's code.
  JLibKriging.jl follows master again at the release.

The last candidate becomes the release when, with its code:
- the notebooks of this repository (`bindings/`, `docs/`) run in every binding: Python, R, Octave and Julia;
- the notebooks of the [gallery](https://github.com/libKriging/gallery) run (its `notebooks` workflow, `master` channel)
  **and** are up to date with the new version: defaults, API, known issues, baseline.

For the release itself: set `KRIGING_VERSION_PRERELEASE ""`, the plain `X.Y.Z` (and `X.Y-Z` in R) everywhere, give
`## [X.Y.Z]` its date, move the `[Unreleased]` entries into it, point `[X.Y.Z]` at `vPREVIOUS...vX.Y.Z`, and keep the
`X.Y.Z-rcN` row and link.

## 3. After the release

- Check that the release page shows the notes, and that the wheels are on
  [PyPI](https://pypi.org/project/pylibkriging/).
- Check that `JLibKriging.jl` picked up the version, and the R package repository.
- Tag `JLibKriging.jl` `vX.Y.Z`, once its CI passes, on a commit whose `deps/sources.toml` has the `sha` of the
  libKriging tag: `Pkg.add(url=..., rev="vX.Y.Z")` installs this tag.
- Update the example version in the install instructions once the assets and this tag exist:
  - the wheel URL, `VERSION=` and `vX.Y.Z` in `README.md`, and `VERSION=` in `bindings/Octave/README.md`;
  - the Julia `rev="vX.Y.Z"` in `README.md`, `bindings/Julia/README.md`, `skills/libkriging/references/julia.md`, and in
    the repositories `JLibKriging.jl` (`README.md`), `readthedocs` (`docs/source/install.md`), `gallery` (`README.md`)
    and `.github` (`profile/README.md`).
