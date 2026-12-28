#!/usr/bin/env python3
"""Builds python3XY.zip, the pure-Python standard library of an embedded interpreter, from the CPython
sources of vcpkg's python3 port, in the format of python.org's Windows embeddable package.

Usage: update_python_zip.py [--vcpkg-tag TAG | --lib-dir DIR] [--output PATH]
  --vcpkg-tag  vcpkg release tag (default: the vcpkg version in .github/workflows/config.yml)
  --lib-dir    take the standard library from this directory instead of downloading it: tools/python3/Lib
               of vcpkg's python3 installed on Windows, which has the port's patches; run the script with
               that Python
  --output     zip file or directory to write to (default: the current directory); a directory
               gets the file name python3XY.zip

Without --lib-dir, the port's version, source checksum and patches are read at that vcpkg tag, so the
zip matches the Python that vcpkg builds. Run it with that Python minor version (e.g.
`uv run --python 3.12`), or have `uv` on PATH and the script re-runs itself under the right version.

The Windows builds of MREmbeddedPython run it with vcpkg's python.exe and its Lib to put the zip next to
python3XY.dll; the repository no longer stores it.
"""
import argparse
import hashlib
import http.client
import io
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
import zipfile

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
# the packages python.org's Windows embeddable package leaves out, plus test data and caches
EXCLUDE_DIRS = {'test', 'tests', 'idlelib', 'tkinter', 'turtledemo', 'ensurepip', 'venv', '__pycache__', 'site-packages'}
EXCLUDE_FILES = {'turtle.py'}


def fetch(url, attempts=6):
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except (OSError, http.client.HTTPException) as e:  # URLError, HTTPError and timeouts are OSError
            code = getattr(e, 'code', None)
            if attempt == attempts or (code and code != 429 and code < 500):
                raise
            delay = 5 * 2 ** (attempt - 1)
            retry_after = e.headers.get('Retry-After', '') if code and e.headers else ''
            if retry_after.isdecimal():
                delay = min(max(delay, int(retry_after)), 120)
            print(f'{url}: {e}; attempt {attempt} of {attempts}, retrying in {delay} s', file=sys.stderr, flush=True)
            time.sleep(delay)


def vcpkg_tag_from_config():
    with open(os.path.join(ROOT, '.github', 'workflows', 'config.yml')) as f:
        return re.search(r'vcpkg_version:.*?value:\s*"([^"]+)"', f.read(), re.S).group(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--vcpkg-tag')
    parser.add_argument('--lib-dir')
    parser.add_argument('--output', default='.')
    args = parser.parse_args()
    if args.lib_dir:
        major, minor = sys.version_info[:2]
        source = args.lib_dir
    else:
        tag = args.vcpkg_tag or vcpkg_tag_from_config()
        port = f'https://raw.githubusercontent.com/microsoft/vcpkg/{tag}/ports/python3'
        version = re.search(r'"version":\s*"([^"]+)"', fetch(f'{port}/vcpkg.json').decode()).group(1)
        major, minor = (int(x) for x in version.split('.')[:2])
        if sys.version_info[:2] != (major, minor):
            if shutil.which('uv'):
                sys.exit(subprocess.call(['uv', 'run', '--no-project', '--python', f'{major}.{minor}',
                                          'python', os.path.abspath(__file__), '--vcpkg-tag', tag,
                                          '--output', os.path.abspath(args.output)]))
            sys.exit(f'vcpkg {tag} has Python {version}; run this script with Python {major}.{minor}')

        portfile = fetch(f'{port}/portfile.cmake').decode()
        sha512 = re.search(r'REPO python/cpython.*?SHA512\s+([0-9a-f]+)', portfile, re.S).group(1)
        patches = re.findall(r'^\s+(\d{4}-[\w.-]+\.patch)', re.search(r'set\(PATCHES(.*?)\)', portfile, re.S).group(1), re.M)
        archive = fetch(f'https://github.com/python/cpython/archive/v{version}.tar.gz')
        if hashlib.sha512(archive).hexdigest() != sha512:
            sys.exit(f'SHA512 of CPython {version} does not match vcpkg {tag}')
        source = f'CPython {version} (vcpkg {tag})'

    with tempfile.TemporaryDirectory() as tmp:
        lib = os.path.join(tmp, 'Lib')
        if args.lib_dir:
            shutil.copytree(args.lib_dir, lib, ignore=shutil.ignore_patterns(*EXCLUDE_DIRS))
        else:
            with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
                # GitHub archives start with a pax_global_header entry, so find the root via Lib/os.py
                prefix = next(n for n in tar.getnames() if n.endswith('/Lib/os.py'))[:-len('os.py')]
                members = [m for m in tar.getmembers() if m.name.startswith(prefix)]
                for m in members:
                    m.name = 'Lib/' + m.name[len(prefix):]
                tar.extractall(tmp, members, filter='data')
            for patch in patches:
                path = os.path.join(tmp, patch)
                with open(path, 'wb') as f:
                    f.write(fetch(f'{port}/{patch}'))
                subprocess.check_call(['git', 'apply', '--include=Lib/*', path], cwd=tmp)

        for address, dirs, files in os.walk(lib):
            for d in [d for d in dirs if d in EXCLUDE_DIRS]:
                shutil.rmtree(os.path.join(address, d))
                dirs.remove(d)
            for f in files:
                if f in EXCLUDE_FILES and address == lib:
                    os.remove(os.path.join(address, f))
        # as in the embeddable package: no docstrings or asserts (-OO), and unchecked-hash .pyc,
        # since there is no source in the zip to check against; file names relative to Lib (-s)
        subprocess.check_call([sys.executable, '-I', '-m', 'compileall', '-q', '-b', '-o', '2',
                               '--invalidation-mode', 'unchecked-hash', '-s', lib, lib])

        zip_path = args.output
        if os.path.isdir(zip_path):
            zip_path = os.path.join(zip_path, f'python{major}{minor}.zip')
        with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as z:
            for address, dirs, files in sorted(os.walk(lib)):
                dirs.sort()
                for f in sorted(files):
                    if f.endswith('.py'):
                        continue
                    src = os.path.join(address, f)
                    info = zipfile.ZipInfo(os.path.relpath(src, lib).replace(os.sep, '/'))
                    with open(src, 'rb') as data:
                        z.writestr(info, data.read(), zipfile.ZIP_DEFLATED, 9)
    print(f'Wrote {zip_path} from {source}')


main()
