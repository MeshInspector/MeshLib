#!/usr/bin/env python3
"""Check the architecture and the macOS deployment target of every packaged Mach-O binary."""

import argparse
from pathlib import Path
import re
import subprocess
import sys


# First four bytes of a Mach-O file: 32- and 64-bit thin binaries and universal
# (fat) ones, each in both byte orders; and of a static archive (`!<arch>`), whose
# members lipo and otool read as well.
MACH_O_MAGICS = (
    b'!<ar',
    b'\xfe\xed\xfa\xce', b'\xce\xfa\xed\xfe',
    b'\xfe\xed\xfa\xcf', b'\xcf\xfa\xed\xfe',
    b'\xca\xfe\xba\xbe', b'\xbe\xba\xfe\xca',
    b'\xca\xfe\xba\xbf', b'\xbf\xba\xfe\xca',
)
# A Java class file starts with the magic of a universal binary.
JAVA_CLASS_MAGIC = b'\xca\xfe\xba\xbe'


def output(*args):
    """Run a command and return its stdout."""
    return subprocess.check_output(args, text=True).strip()


def version(value):
    """'12.7' -> (12, 7, 0), so that versions compare numerically."""
    parts = tuple(map(int, value.split('.')))
    return parts + (0,) * (3 - len(parts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('framework', type=Path, help='directory to scan recursively')
    parser.add_argument('--arch', required=True, help='architecture every binary must have')
    parser.add_argument(
        '--floor',
        help='highest macOS deployment target any binary may require; '
             'default: the host version',
    )
    args = parser.parse_args()
    root = args.framework.resolve(strict=True)
    host_version = output('sw_vers', '-productVersion')
    floor = args.floor or host_version
    failures = []
    count = 0
    highest = None
    for path in sorted(root.rglob('*')):
        if path.is_symlink() or not path.is_file():
            continue
        with path.open('rb') as binary:
            magic = binary.read(4)
        if magic not in MACH_O_MAGICS:
            continue
        count += 1
        name = path.relative_to(root)
        try:
            arches = output('lipo', '-archs', str(path)).split()
        except subprocess.CalledProcessError:
            if magic == JAVA_CLASS_MAGIC:
                count -= 1
            else:
                failures.append(f'{name}: lipo cannot read its architectures')
            continue
        if args.arch not in arches:
            failures.append(f'{name}: missing {args.arch}; found {arches}')
            continue
        # The deployment target is in LC_VERSION_MIN_MACOSX (old linkers) or in
        # LC_BUILD_VERSION.
        commands = output('otool', '-arch', args.arch, '-l', str(path))
        minimums = re.findall(
            r'cmd LC_VERSION_MIN_MACOSX\s+cmdsize \d+\s+version ([\d.]+)',
            commands,
        )
        minimums += re.findall(
            r'cmd LC_BUILD_VERSION\s+cmdsize \d+\s+platform (?:1|macos)\s+minos ([\d.]+)',
            commands,
        )
        if not minimums:
            failures.append(f'{name}: no macOS deployment target found')
        for minimum in minimums:
            if highest is None or version(minimum) > version(highest[0]):
                highest = (minimum, name)
            if version(minimum) > version(floor):
                failures.append(
                    f'{name}: needs macOS {minimum}, allowed {floor} (host {host_version})'
                )
    if not count:
        failures.append('No Mach-O binaries found')
    print(f'Checked {count} Mach-O files for {args.arch} on macOS {host_version}, floor {floor}')
    if highest:
        print(f'Highest deployment target: macOS {highest[0]} ({highest[1]})')
    for failure in failures:
        print(failure, file=sys.stderr)
    return bool(failures)


if __name__ == '__main__':
    sys.exit(main())
