#!/usr/bin/env python3
"""Text of the GitHub release of a tag: a title line, a blank line, the notes (Markdown).

The five workflows that attach files to a release (release-cpp, -python, -r, -octave, -matlab) each create it if it
does not exist yet. They all call this script, so that the notes do not depend on which one is first.

The notes are, for the tag vX.Y.Z or vX.Y.Z-rcN:
  1. docs/release-notes-X.Y.md if Z is 0 and the file exists (without its first heading);
  2. else the section [X.Y.Z] of CHANGELOG.md, if it fits in the limit of GitHub;
  3. else a link to CHANGELOG.md.
Their relative links are made absolute, at the tag: a release page has no directory to resolve them from.

Usage: python3 tools/release/release_notes.py --tag v2.0.0 > RELEASE_NOTE.md
--title: print only the title.
--check: print only the source and the size, and fail on case 3 or on a broken relative link (default tag: the version
of the code).
"""
import argparse
import pathlib
import posixpath
import re
import sys

import check_versions

REPOSITORY = "https://github.com/libKriging/libKriging"
# GitHub refuses a longer body (125000 characters); some room is kept for the title and the last line
MAX_BODY = 120000


def changelog_section(text, version):
    m = re.search(rf"^## \[{re.escape(version)}\][^\n]*\n(.*?)(?=^## |\Z)", text, re.M | re.S)
    return m.group(1).strip() if m else ""


def absolute_links(text, directory, tag, root, broken):
    """Rewrite the targets of [text](target) that are paths relative to `directory`."""

    def replace(m):
        target = m.group(1)
        if re.match(r"[a-z][a-z0-9+.-]*:|#", target):
            return m.group(0)
        path, _, anchor = target.partition("#")
        path = posixpath.normpath(posixpath.join(directory, path))
        if not (root / path).exists():
            broken.append(target)
        return f"]({REPOSITORY}/blob/{tag}/{path}{'#' + anchor if anchor else ''})"

    return re.sub(r"\]\(([^)\s]+)\)", replace, text)


def notes(root, tag):
    """(source, body, broken links)"""
    broken = []
    footer = f"\n\n_Full changelog: [CHANGELOG.md]({REPOSITORY}/blob/{tag}/CHANGELOG.md)_\n"
    m = re.fullmatch(r"v(\d+)\.(\d+)\.(\d+)(-rc\d+)?", tag)
    if m:
        major, minor, patch = m.group(1, 2, 3)
        path = root / "docs" / f"release-notes-{major}.{minor}.md"
        if patch == "0" and path.exists():
            text = re.sub(r"\A# .*\n+", "", path.read_text(encoding="utf-8")).strip()
            body = absolute_links(text, "docs", tag, root, broken) + footer
            if len(body) <= MAX_BODY:
                return str(path.relative_to(root)), body, broken
        broken = []
        section = changelog_section((root / "CHANGELOG.md").read_text(encoding="utf-8"), f"{major}.{minor}.{patch}")
        body = absolute_links(section, "", tag, root, broken) + footer
        if section and len(body) <= MAX_BODY:
            return "CHANGELOG.md", body, broken
    return "", f"See [CHANGELOG.md]({REPOSITORY}/blob/{tag}/CHANGELOG.md).\n", []


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tag")
    parser.add_argument("--title", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = pathlib.Path(__file__).resolve().parents[2]

    if not args.tag:
        if not args.check:
            parser.error("--tag is required")
        args.tag = "v" + check_versions.full_version(*check_versions.code_version(root))
    # a candidate is a pre-release; "draft": the other tags, such as v1.2.h (RELEASE.md)
    plain = re.fullmatch(r"v\d+\.\d+\.\d+(-rc\d+)?", args.tag)
    title = f"{'Release' if plain else 'Draft Release'} {args.tag}"
    if args.title:
        print(title)
        return 0

    source, body, broken = notes(root, args.tag)
    if args.check:
        print(f"Notes of {args.tag}: {source or 'none'}, {len(body)} characters")
        for target in broken:
            print(f"::error::release notes: broken link {target}")
        if not source:
            print(f"::error::no release notes for {args.tag}: neither docs/release-notes-X.Y.md nor a section of "
                  f"CHANGELOG.md of less than {MAX_BODY} characters")
        return 1 if broken or not source else 0

    sys.stdout.reconfigure(encoding="utf-8")
    print(f"{title}\n\n{body}", end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
