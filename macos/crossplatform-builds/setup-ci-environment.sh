#!/bin/bash
# CI step that prepares an arm64 macOS runner for building x86_64, see README.md.
#
# Puts the arm64 cmake and ninja of Homebrew first on PATH, so that the compiler
# does not run under Rosetta, and sets CMAKE_OSX_ARCHITECTURES and CMAKE_MAKE_PROGRAM
# for the following steps.
set -euo pipefail

fail() {
  echo "::error::x86_64 cross setup: $1"
  exit 1
}

SHIM="$RUNNER_TEMP/x86_64-cross-shim"

# Rosetta runs the x86_64 build tools of vcpkg and the tests.
if ! arch -x86_64 /usr/bin/true 2>/dev/null; then
  [ "${RUNNER_ENVIRONMENT:-}" = github-hosted ] || fail "Rosetta 2 is not installed"
  sudo softwareupdate --install-rosetta --agree-to-license
  arch -x86_64 /usr/bin/true || fail "Rosetta 2 does not work after its installation"
fi

# The arm64 Homebrew is at /opt/homebrew or, on some self-hosted Macs, in the home directory.
ARM_BREW=""
for prefix in /opt/homebrew "$HOME/.homebrew"; do
  if file -b "$prefix/bin/cmake" 2>/dev/null | grep -q arm64 &&
     file -b "$prefix/bin/ninja" 2>/dev/null | grep -q arm64; then
    ARM_BREW="$prefix"
    break
  fi
done
[ -n "$ARM_BREW" ] || fail "no arm64 Homebrew cmake and ninja found"

# The compiler (llvm-pgo keg) is taken from the brew on PATH, which must be arm64 too.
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
