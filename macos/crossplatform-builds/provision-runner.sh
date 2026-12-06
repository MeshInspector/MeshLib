#!/bin/bash
# Provision a self-hosted arm64 macOS runner for the native x86_64 cross build of
# MeshLib (see README.md). Idempotent. Run as the CI service account:
#   ./macos/crossplatform-builds/provision-runner.sh
#
# The service account has no sudo. Wherever root is needed this script prints the
# exact one-time command for an administrator and exits 1; re-run it afterwards.
# The runner must carry the labels  [self-hosted, macos, arm64, crossplatform-build].
set -euo pipefail

if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
  echo "Run on an arm64 macOS host (cross-builds x86_64)." >&2
  exit 1
fi
ME="$(id -un)"
# The Homebrew stays pinned: nothing already installed is updated or upgraded.
export HOMEBREW_NO_AUTO_UPDATE=1 HOMEBREW_NO_INSTALL_UPGRADE=1

die() {
  echo "    ERROR: $1" >&2
  exit 1
}

need_admin() {  # $1 = what is missing; the rest = command(s) for the administrator
  echo "    NEEDS ADMINISTRATOR: $1" >&2
  echo "    Run once from an admin account, then re-run this script as ${ME}:" >&2
  shift
  printf '      %s\n' "$@" >&2
  exit 1
}

echo "==> 1/3  Xcode Command Line Tools"
xcode-select -p >/dev/null 2>&1 ||
  need_admin "Command Line Tools are not installed" "xcode-select --install"
echo "    $(xcode-select -p)"

echo "==> 2/3  native arm64 toolchain (cmake + ninja)"
# Same discovery as the CI shim: the fleet has brew at /opt/homebrew or ~/.homebrew.
ARM_BREW=""
for p in /opt/homebrew "$HOME/.homebrew"; do
  if [[ -x "$p/bin/brew" ]]; then
    ARM_BREW="$p"
    break
  fi
done
if [[ -z "$ARM_BREW" ]]; then
  echo "    ERROR: no native Homebrew at /opt/homebrew or ~/.homebrew. Install it" >&2
  echo "    (https://brew.sh), or clone a per-user copy:" >&2
  echo "      git clone https://github.com/Homebrew/brew ~/.homebrew" >&2
  exit 1
fi
for t in cmake ninja; do
  [[ -x "$ARM_BREW/bin/$t" ]] || "$ARM_BREW/bin/brew" install --quiet "$t"
  [[ "$(file -b "$ARM_BREW/bin/$t")" == *arm64* ]] || die "$ARM_BREW/bin/$t is not an arm64 binary"
  echo "    $t: $ARM_BREW (arm64) ok"
done

echo "==> 3/3  Rosetta 2 (runs the x86_64 host tools of vcpkg and the built x86_64 binaries)"
/usr/bin/pgrep -q oahd ||
  need_admin "Rosetta 2 is not installed" "sudo softwareupdate --install-rosetta --agree-to-license"
echo "    present"

KEG_DIR="$ARM_BREW/Cellar/llvm-pgo"
if [[ -d "$KEG_DIR" ]]; then
  echo "==> done. llvm-pgo keg: $(ls "$KEG_DIR" | tr '\n' ' ')"
elif [[ "$ARM_BREW" == /opt/homebrew ]]; then
  echo "==> done. The llvm-pgo keg is installed by the first CI run."
else
  echo "==> done, except for the llvm-pgo keg: CI installs the published one into"
  echo "    /opt/homebrew only. Put it into $KEG_DIR by hand."
fi
