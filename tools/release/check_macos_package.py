#!/usr/bin/env python3
"""Check that the macOS packages of a release run on another machine than the one that built them.

For each Mach-O file of a package (Python wheel, or .tgz / .tar.gz archive of the C++ library or of R):
- the macOS version it was built for (`minos`) is not newer than the one of the wheel's tag, or than
  `--max-macos` (required for an archive, whose name has no tag);
- its architectures are those of the wheel's tag (`universal2`: x86_64 and arm64);
- it only links to libraries of the system, of the package, or to R whatever its version;
- it has no absolute run path: a library found there on the build machine is missing elsewhere.

    python3 tools/release/check_macos_package.py [--max-macos 11.0] dist/*.whl
    python3 tools/release/check_macos_package.py --max-macos 11.0 rlibkriging_*_macOS*.tgz

Standard library only; runs on any system.
"""

import argparse
import posixpath
import re
import struct
import sys
import tarfile
import zipfile

CPU = {0x01000007: "x86_64", 0x0100000C: "arm64"}
LC_VERSION_MIN_MACOSX, LC_BUILD_VERSION = 0x24, 0x32
# LC_LOAD_DYLIB, LC_LOAD_WEAK_DYLIB, LC_REEXPORT_DYLIB
LC_DYLIBS = (0xC, 0x80000018, 0x8000001F)
LC_RPATH = 0x8000001C
SYSTEM = ("/usr/lib/", "/System/Library/")
# R of CRAN, any version: this path is a link to the current one
R_LIBS = "/Library/Frameworks/R.framework/Resources/lib/"


def version(text):
    major, minor = (text.split(".") + ["0"])[:2]
    return int(major), int(minor)


def slices(data):
    """The 64-bit Mach-O images of a file (several in a universal binary)."""
    if data[:4] == b"\xcf\xfa\xed\xfe":
        return [data]
    # 0xcafebabe is also the magic of Java classes: a universal binary has a few architectures
    if data[:4] == b"\xca\xfe\xba\xbe" and struct.unpack(">I", data[4:8])[0] < 20:
        images = []
        for i in range(struct.unpack(">I", data[4:8])[0]):
            _, _, offset, size, _ = struct.unpack(">5I", data[8 + 20 * i : 28 + 20 * i])
            images.append(data[offset : offset + size])
        return images
    return []


def describe(image):
    """(architecture, minimum macOS, linked libraries, run paths) of a 64-bit Mach-O image."""
    cpu, _, _, ncmds = struct.unpack("<4I", image[4:20])
    minos, libs, rpaths, pos = None, [], [], 32
    for _ in range(ncmds):
        cmd, size = struct.unpack("<2I", image[pos : pos + 8])
        if cmd in (LC_BUILD_VERSION, LC_VERSION_MIN_MACOSX):
            at = pos + (12 if cmd == LC_BUILD_VERSION else 8)
            packed = struct.unpack("<I", image[at : at + 4])[0]
            minos = (packed >> 16, (packed >> 8) & 0xFF)
        elif cmd in LC_DYLIBS or cmd == LC_RPATH:
            name = struct.unpack("<I", image[pos + 8 : pos + 12])[0]
            text = image[pos + name : pos + size].split(b"\0")[0].decode()
            (rpaths if cmd == LC_RPATH else libs).append(text)
        pos += size
    return CPU.get(cpu, hex(cpu)), minos, libs, rpaths


def members(path):
    """(names of all the entries, iterator on (name, content) of the files) of a package."""
    if path.endswith(".whl"):
        with zipfile.ZipFile(path) as wheel:
            files = [(n, wheel.read(n)) for n in wheel.namelist()]
        return {n for n, _ in files}, files
    with tarfile.open(path) as archive:
        entries = archive.getmembers()
        files = [(m.name, archive.extractfile(m).read()) for m in entries if m.isfile()]
    return {m.name for m in entries}, files


def check(path, max_macos):
    errors, binaries, archs, macos = [], 0, None, max_macos
    if path.endswith(".whl"):
        tag = re.search(r"-macosx_(\d+)_(\d+)_(\w+)\.whl$", path)
        if not tag:
            return [f"{path}: no macOS platform tag"]
        macos = (int(tag[1]), int(tag[2]))
        archs = {"x86_64", "arm64"} if tag[3] == "universal2" else {tag[3]}
        if max_macos and macos > max_macos:
            errors.append(f"tag asks for macOS {macos[0]}.{macos[1]}, newer than {max_macos[0]}.{max_macos[1]}")
    elif not max_macos:
        return [f"{path}: --max-macos is required for an archive"]
    names, files = members(path)
    # by name only: where a library is looked for depends on the run paths of the program too
    provided = {posixpath.basename(n) for n in names}
    for name, data in files:
        found = set()
        for image in slices(data):
            arch, minos, libs, rpaths = describe(image)
            found.add(arch)
            print(f"{name}: {arch}, macOS >= {minos and '%d.%d' % minos}, links to {', '.join(libs)}")
            if minos is None or minos > macos:
                errors.append(f"{name}: built for macOS {minos}, expected at most {macos}")
            for lib in libs:
                if lib.startswith("@"):
                    if posixpath.basename(lib) not in provided:
                        errors.append(f"{name}: links to {lib}, not in the package")
                elif not lib.startswith((*SYSTEM, R_LIBS)):
                    errors.append(f"{name}: links to {lib}")
            errors += [f"{name}: run path {r}" for r in rpaths if not r.startswith("@")]
        if found:
            binaries += 1
            if archs and found != archs:
                errors.append(f"{name}: architectures {sorted(found)}, tag says {sorted(archs)}")
    if not binaries:
        errors.append("no Mach-O binary found")
    return [f"{path}: {e}" for e in errors]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--max-macos", type=version, help="newest macOS version accepted")
    parser.add_argument("packages", nargs="+")
    args = parser.parse_args()
    errors = [e for path in args.packages for e in check(path, args.max_macos)]
    for e in errors:
        print("ERROR", e, file=sys.stderr)
    if not errors:
        print(f"OK: {len(args.packages)} package(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
