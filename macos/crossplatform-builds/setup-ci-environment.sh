#!/bin/bash
# CI step of the x86_64 cross builds (build-test-macos.yml, pip-build.yml): prepares
# the job for building x86_64 on the arm64 runner with the native toolchain, see README.md.
# Must run before the compiler setup and any other `brew --prefix`.
#
# Puts a shim directory first on the job's PATH ($GITHUB_PATH) with the native arm64
# cmake and ninja, so that the compiler is not run under Rosetta, and exports
# ($GITHUB_ENV) CMAKE_OSX_ARCHITECTURES, which cmake reads from the environment, and
# CMAKE_MAKE_PROGRAM, which scripts/build_source.sh forwards to cmake.
#
# The Homebrew is the runner's own, the one its other legs use: its llvm-pgo keg
# compiles MeshLib and the bindings, its GNU make drives the latter. It has to be a
# native one; the keg of an x86_64 Homebrew at /usr/local would compile under Rosetta.
#
# VCPKG_DEFAULT_HOST_TRIPLET is deliberately left alone: the host triplet stays
# equal to the target one (README.md, "How it works").
set -euo pipefail

fail() {
  echo "::error::x86_64 cross setup: $1"
  exit 1
}

SHIM="$RUNNER_TEMP/x86_64-cross-shim"

# Rosetta 2 runs the x86_64 host tools of vcpkg and the built binaries in the tests.
if ! arch -x86_64 /usr/bin/true 2>/dev/null; then
  [ "${RUNNER_ENVIRONMENT:-}" = github-hosted ] || fail "Rosetta 2 is not installed"
  sudo softwareupdate --install-rosetta --agree-to-license
  arch -x86_64 /usr/bin/true || fail "Rosetta 2 does not work after its installation"
fi

# The native arm64 Homebrew prefix varies across the self-hosted fleet; find it by
# its arm64 cmake and ninja. The x86_64 copies under /usr/local must not be used.
ARM_BREW=""
for prefix in /opt/homebrew "$HOME/.homebrew"; do
  if file -b "$prefix/bin/cmake" 2>/dev/null | grep -q arm64 &&
     file -b "$prefix/bin/ninja" 2>/dev/null | grep -q arm64; then
    ARM_BREW="$prefix"
    break
  fi
done
[ -n "$ARM_BREW" ] || fail "no arm64 Homebrew cmake and ninja found"

# Not necessarily $ARM_BREW: a runner may have more than one native prefix, and only
# the one on its PATH is known to carry a working keg.
BREW_PREFIX="$(brew --prefix)"
[ "$BREW_PREFIX" != /usr/local ] ||
  fail "the brew on PATH is the x86_64 Homebrew at /usr/local, the job needs a native one"
echo "Homebrew: $BREW_PREFIX; cmake and ninja: $ARM_BREW"

mkdir -p "$SHIM"
ln -sf "$ARM_BREW/bin/cmake" "$SHIM/cmake"
ln -sf "$ARM_BREW/bin/ninja" "$SHIM/ninja"

echo "$SHIM" >> "$GITHUB_PATH"
{
  echo "CMAKE_OSX_ARCHITECTURES=x86_64"
  echo "CMAKE_MAKE_PROGRAM=$ARM_BREW/bin/ninja"
} >> "$GITHUB_ENV"
