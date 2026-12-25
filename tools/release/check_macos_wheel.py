#!/usr/bin/env python3
"""Check that the platform tag of macOS wheels says what their binaries need.

For each Mach-O file of a wheel:
- its architectures are those of the tag (`universal2`: x86_64 and arm64);
- the macOS version it was built for (`minos`) is not newer than the one of the tag;
- it only links to libraries of the system or of the wheel (no Homebrew path).

    python3 tools/release/check_macos_wheel.py [--max-macos 11.0] dist/*.whl

`--max-macos` also refuses a tag asking for a newer macOS. Standard library only; runs on any system.
"""

import argparse
import re
import struct
import sys
import zipfile

CPU = {0x01000007: "x86_64", 0x0100000C: "arm64"}
LC_VERSION_MIN_MACOSX, LC_BUILD_VERSION = 0x24, 0x32
# LC_LOAD_DYLIB, LC_LOAD_WEAK_DYLIB, LC_REEXPORT_DYLIB
LC_DYLIBS = (0xC, 0x80000018, 0x8000001F)
SYSTEM = ("/usr/lib/", "/System/Library/", "@rpath/", "@loader_path/")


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
    """(architecture, minimum macOS, linked libraries) of a 64-bit Mach-O image."""
    cpu, _, _, ncmds = struct.unpack("<4I", image[4:20])
    minos, libs, pos = None, [], 32
    for _ in range(ncmds):
        cmd, size = struct.unpack("<2I", image[pos : pos + 8])
        if cmd in (LC_BUILD_VERSION, LC_VERSION_MIN_MACOSX):
            at = pos + (12 if cmd == LC_BUILD_VERSION else 8)
            packed = struct.unpack("<I", image[at : at + 4])[0]
            minos = (packed >> 16, (packed >> 8) & 0xFF)
        elif cmd in LC_DYLIBS:
            name = struct.unpack("<I", image[pos + 8 : pos + 12])[0]
            libs.append(image[pos + name : pos + size].split(b"\0")[0].decode())
        pos += size
    return CPU.get(cpu, hex(cpu)), minos, libs


def check(path, max_macos):
    tag = re.search(r"-macosx_(\d+)_(\d+)_(\w+)\.whl$", path)
    if not tag:
        return [f"{path}: no macOS platform tag"]
    macos = (int(tag[1]), int(tag[2]))
    archs = {"x86_64", "arm64"} if tag[3] == "universal2" else {tag[3]}
    errors, binaries = [], 0
    if max_macos and macos > max_macos:
        errors.append(f"tag asks for macOS {macos[0]}.{macos[1]}, newer than {max_macos[0]}.{max_macos[1]}")
    with zipfile.ZipFile(path) as wheel:
        for name in wheel.namelist():
            found = set()
            for image in slices(wheel.read(name)):
                arch, minos, libs = describe(image)
                found.add(arch)
                print(f"{name}: {arch}, macOS >= {minos and '%d.%d' % minos}, links to {', '.join(libs)}")
                if minos is None or minos > macos:
                    errors.append(f"{name}: built for macOS {minos}, tag says {macos}")
                errors += [f"{name}: links to {lib}" for lib in libs if not lib.startswith(SYSTEM)]
            if found:
                binaries += 1
                if found != archs:
                    errors.append(f"{name}: architectures {sorted(found)}, tag says {sorted(archs)}")
    if not binaries:
        errors.append("no Mach-O binary found")
    return [f"{path}: {e}" for e in errors]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--max-macos", type=version, help="newest macOS version accepted in the tag")
    parser.add_argument("wheels", nargs="+")
    args = parser.parse_args()
    errors = [e for path in args.wheels for e in check(path, args.max_macos)]
    for e in errors:
        print("ERROR", e, file=sys.stderr)
    if not errors:
        print(f"OK: {len(args.wheels)} wheel(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
