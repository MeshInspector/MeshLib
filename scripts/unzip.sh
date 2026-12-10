#!/bin/bash
# Usage: unzip.sh ARCHIVE DIR - extracts a zip archive into DIR, overwriting existing files.
# Git Bash on the Windows runners has no `unzip` since the 20261207 images; Windows' own tar (bsdtar) reads zip.
set -eu

mkdir -p "$2"
if [ "${OS:-}" = Windows_NT ]; then
    "$SYSTEMROOT/System32/tar.exe" -xf "$1" -C "$2"
else
    unzip -qo "$1" -d "$2"
fi
