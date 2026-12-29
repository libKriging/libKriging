#!/usr/bin/env python3
"""Check that every file carrying the libKriging version agrees with it.

The reference is cmake/version.cmake (KRIGING_VERSION_MAJOR/MINOR/PATCH). The
version is also written by hand in:

  - CITATION.cff                              (version, date-released)
  - .claude-plugin/plugin.json                (version)
  - bindings/Julia/jlibkriging/Project.toml   (version)
  - bindings/R/rlibkriging/DESCRIPTION        (Version as X.Y-Z, Date)
  - CHANGELOG.md                              (section, compare link, table row)

and forgetting one of them has already broken a release (1.2.0, fixed by 1.2.1).
The release dates of CITATION.cff, DESCRIPTION and the CHANGELOG section must
also agree.

Pre-release (KRIGING_VERSION_PRERELEASE "rc<N>" in cmake/version.cmake, e.g.
2.0.0-rc1; see RELEASE.md, "Pre-releases"):
  - CITATION.cff, plugin.json and Project.toml carry the semver form 2.0.0-rc1;
  - R has no pre-release syntax: the DESCRIPTION Version must sort strictly
    between the last release of the "Released versions" table and the target
    (1.99-1 for 2.0.0-rc1), so that the final 2.0-0 is not reused;
  - CHANGELOG.md keeps the target section '## [2.0.0] - unreleased' and has a
    'Released versions' row and a compare link for 2.0.0-rc1, whose date is the
    one of CITATION.cff and DESCRIPTION;
  - the tag must be exactly v2.0.0-rc1, and a final tag vX.Y.Z is refused.

Usage (from anywhere):
  python3 tools/release/check_versions.py                # files agree with each other
  python3 tools/release/check_versions.py --tag v1.2.2   # ... and with the release tag

A tag vX.Y.Z must match the version exactly. A pre-release tag such as v1.2.h
(published as a draft) only has to match major.minor.
"""
import argparse
import json
import re
import sys
from pathlib import Path

DEFAULT_ROOT = Path(__file__).resolve().parents[2]
DATE = r"(\d{4}-\d{2}-\d{2})"


def read(root, rel):
    return (root / rel).read_text(encoding="utf-8")


def search(pattern, text, what):
    m = re.search(pattern, text, re.M)
    if not m:
        raise ValueError(f"cannot find {what}")
    return m.group(1)


PRERELEASE = r"rc[1-9]\d*"


def code_version(root):
    """Return (core, prerelease): ("2.0.0", "rc1"), or ("1.2.2", "") for a release."""
    text = read(root, "cmake/version.cmake")
    parts = [search(rf"^set\(KRIGING_VERSION_{k} (\d+)\)$", text, f"KRIGING_VERSION_{k}")
             for k in ("MAJOR", "MINOR", "PATCH")]
    m = re.search(r'^set\(KRIGING_VERSION_PRERELEASE "([^"]*)"\)$', text, re.M)
    pre = m.group(1) if m else ""
    if pre and not re.fullmatch(PRERELEASE, pre):
        raise ValueError(f'KRIGING_VERSION_PRERELEASE "{pre}" is not of the form rc<N>')
    return ".".join(parts), pre


def full_version(core, pre):
    return f"{core}-{pre}" if pre else core


def r_key(v):
    """R's ordering of a version: the numbers separated by '.' or '-'."""
    return tuple(int(x) for x in re.split(r"[.-]", v))


def last_release(root, core):
    """Highest final version of the 'Released versions' table below `core`."""
    rows = re.findall(r"^\| \[(\d+\.\d+\.\d+)\]\(", read(root, "CHANGELOG.md"), re.M)
    below = [v for v in rows if r_key(v) < r_key(core)]
    if not below:
        raise ValueError("no released version below the target in the 'Released versions' table")
    return max(below, key=r_key)


def collect(root, core, pre):
    """Return ([(label, found, expected, error_or_None)], {label: date})."""
    version = full_version(core, pre)
    versions, dates = [], {}

    def add(label, getter, expected=version):
        try:
            found = getter()
            versions.append((label, found, expected, None))
        except (ValueError, OSError, KeyError) as exc:
            versions.append((label, None, expected, str(exc)))

    add("CITATION.cff", lambda: search(r"^version:\s*\"?([^\s\"]+)", read(root, "CITATION.cff"), "version"))
    add(".claude-plugin/plugin.json", lambda: json.loads(read(root, ".claude-plugin/plugin.json"))["version"])
    add("bindings/Julia/jlibkriging/Project.toml",
        lambda: search(r"^version\s*=\s*\"([^\"]+)\"", read(root, "bindings/Julia/jlibkriging/Project.toml"), "version"))
    r_version = lambda: search(r"^Version:\s*(\S+)", read(root, "bindings/R/rlibkriging/DESCRIPTION"), "Version")
    if not pre:
        # R writes its version as X.Y-Z
        add("bindings/R/rlibkriging/DESCRIPTION", lambda: r_version().replace("-", "."))
    else:
        # R has no pre-release syntax: any version strictly between the last release and the target
        def r_between():
            found, last = r_version(), last_release(root, core)
            if not r_key(last) < r_key(found) < r_key(core):
                raise ValueError(f"Version {found} does not sort strictly between the last release {last} and {core}"
                                 f" (e.g. {int(core.split('.')[0]) - 1}.99-{pre[2:]} for {version})")
            return found
        add("bindings/R/rlibkriging/DESCRIPTION", r_between, expected=None)

    if not pre:
        changelog_date = ("CHANGELOG.md", lambda: search(rf"^## \[{re.escape(version)}\] - {DATE}",
                                                         read(root, "CHANGELOG.md"), f"a '## [{version}] - <date>' section"))
    else:
        def changelog_date():
            text = read(root, "CHANGELOG.md")
            search(rf"^## \[{re.escape(core)}\] - (unreleased)$", text, f"a '## [{core}] - unreleased' section")
            return search(rf"^\| \[{re.escape(version)}\]\([^)]*\) \| {DATE} \|", text,
                          f"a dated 'Released versions' row for {version}")
        changelog_date = ("CHANGELOG.md", changelog_date)

    for label, getter in (
        ("CITATION.cff", lambda: search(rf"^date-released:\s*\"?{DATE}", read(root, "CITATION.cff"), "date-released")),
        ("bindings/R/rlibkriging/DESCRIPTION",
         lambda: search(rf"^Date:\s*{DATE}", read(root, "bindings/R/rlibkriging/DESCRIPTION"), "Date")),
        changelog_date,
    ):
        try:
            dates[label] = getter()
        except (ValueError, OSError) as exc:
            dates[label] = f"MISSING ({exc})"
    return versions, dates


def changelog_errors(root, version):
    text = read(root, "CHANGELOG.md")
    errors = []
    if not re.search(rf"^\[{re.escape(version)}\]: https://", text, re.M):
        errors.append(f"CHANGELOG.md: no '[{version}]: https://...' compare link at the bottom")
    if not re.search(rf"^\| \[{re.escape(version)}\]\(", text, re.M):
        errors.append(f"CHANGELOG.md: no row for {version} in the 'Released versions' table")
    return errors


def tag_error(tag, version, pre=""):
    if pre:
        if tag != f"v{version}":
            return f"tag {tag} does not match the pre-release code version {version} (expected v{version})"
        return None
    if re.fullmatch(rf"v\d+\.\d+\.\d+-{PRERELEASE}", tag):
        return f"tag {tag} is a pre-release tag, but the code version {version} has no KRIGING_VERSION_PRERELEASE"
    m = re.fullmatch(r"v(\d+)\.(\d+)\.(\d+)", tag)
    if m:
        if ".".join(m.groups()) != version:
            return f"tag {tag} does not match the code version {version}"
        return None
    major_minor = ".".join(version.split(".")[:2])
    if not re.match(rf"v{re.escape(major_minor)}\.", tag):
        return f"tag {tag} does not start with v{major_minor}. (code version {version})"
    return None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tag", help="release tag to check against, e.g. v1.2.2")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="repository root (default: this checkout)")
    args = parser.parse_args(argv)
    root = args.root

    try:
        core, pre = code_version(root)
    except (ValueError, OSError) as exc:
        print(f"FAIL cmake/version.cmake: {exc}")
        return 1
    version = full_version(core, pre)
    print(f"libKriging version (cmake/version.cmake): {version}" + (" (pre-release)" if pre else ""))

    errors = []
    versions, dates = collect(root, core, pre)
    for label, found, expected, err in versions:
        if err:
            errors.append(f"{label}: {err}")
            print(f"  FAIL {label}: {err}")
        elif expected is not None and found != expected:
            errors.append(f"{label}: version is {found}, expected {expected}")
            print(f"  FAIL {label}: {found}")
        else:
            print(f"  ok   {label}: {found}")

    try:
        errors += changelog_errors(root, version)
    except OSError as exc:
        errors.append(f"CHANGELOG.md: {exc}")

    print("release dates:")
    for label, date in dates.items():
        print(f"  {'FAIL' if date.startswith('MISSING') else 'ok  '} {label}: {date}")
    real = {d for d in dates.values() if not d.startswith("MISSING")}
    errors += [f"{label}: date {date}" for label, date in dates.items() if date.startswith("MISSING")]
    if len(real) > 1:
        errors.append("release dates differ between CITATION.cff, DESCRIPTION and CHANGELOG.md: " + ", ".join(sorted(real)))

    if args.tag:
        err = tag_error(args.tag, version, pre)
        print(f"  {'FAIL' if err else 'ok  '} tag {args.tag}")
        if err:
            errors.append(err)

    if errors:
        print("\nVersion consistency check FAILED:")
        for e in errors:
            print(f"  - {e}")
        print("\nSee RELEASE.md for the files to update together.")
        return 1
    print("Version consistency check passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
