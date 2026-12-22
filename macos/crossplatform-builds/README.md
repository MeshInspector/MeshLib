# macOS x86_64 cross build

The Intel (`x86_64`) macOS package and wheels are built on Apple Silicon runners. cmake,
ninja and clang run as native arm64 programs and produce x86_64 code. The dependencies
come from vcpkg. The tests run the result under Rosetta.

## In CI

- [`build-test-macos.yml`](../../.github/workflows/build-test-macos.yml): the `x64` `vcpkg`
  entry of [`macos-config.json`](../../.github/workflows/matrix/macos-config.json) builds
  `meshlib_x64.pkg` and the x64 libraries of the NuGet package.
- [`pip-build.yml`](../../.github/workflows/pip-build.yml): the `x64` entry of
  `macos-pip-build` builds the wheels.
- [`test-distribution.yml`](../../.github/workflows/test-distribution.yml) tests the package
  on Intel macOS 12, 15 and 26, and checks that every binary in it is x86_64 and runs on
  macOS 12.

The package is built on our self-hosted Mac with the labels `[self-hosted, macos, arm64, build]`:
its tests gave wrong results under Rosetta in the virtual machine of GitHub's `macos-15`.
The wheels are built on GitHub's `macos-15`. The cross-only steps of both builds have a
condition on `matrix.cross-osx-arch`.

## How it works

- [`setup-ci-environment.sh`](setup-ci-environment.sh) sets `CMAKE_OSX_ARCHITECTURES=x86_64`
  and puts the arm64 cmake and ninja first on PATH. An x86_64 ninja would run the compiler
  under Rosetta.
- Homebrew provides only build tools: cmake, ninja, make and the compiler. No library comes
  from it.
- The package is compiled with our LLVM build, the llvm-pgo keg from
  [MeshInspector/toolchains](https://github.com/MeshInspector/toolchains/releases). The
  AppleClang 14.0.3 of one self-hosted Mac cannot compile MeshLib. The wheels are compiled
  with AppleClang, their bindings with the keg.
- `-D MR_PLATFORM=APPLE_x86_64` is passed because cmake detects the processor as arm64.
- The vcpkg triplet
  [`x64-cross-osx-meshlib`](../../thirdparty/vcpkg/triplets/x64-cross-osx-meshlib.cmake) is
  `x64-osx-meshlib` under another name, which keeps its caches apart from those built on
  Intel runners. The host triplet is x64 too: with an arm64 host triplet the CPython port
  fails to build. So the build tools of vcpkg run under Rosetta.
- The bindings: Python is compiled with `-arch x86_64`, Rust for the target
  `x86_64-apple-darwin`, Java is tested with an x64 JDK.

## Self-hosted runners

The package is already built on one of our own Apple Silicon Macs, see above.

[`provision-runner.sh`](provision-runner.sh) prepares such a Mac. Run it as the CI account,
without sudo. It checks the Command Line Tools and Rosetta, and installs the arm64 cmake and
ninja with Homebrew. The runner gets the labels
`[self-hosted, macos, arm64, crossplatform-build]`.

The published llvm-pgo keg works only in a Homebrew at `/opt/homebrew`, where the first CI
run installs it. A Homebrew elsewhere must already have the keg.

## Building locally

With the dependencies installed by `scripts/build_vcpkg_thirdparty.sh` for the triplet:

```bash
export VCPKG_TRIPLET=x64-cross-osx-meshlib MESHLIB_USE_VCPKG=ON VCPKG_MANIFEST_MODE=ON
export CMAKE_OSX_ARCHITECTURES=x86_64 CMAKE_MAKE_PROGRAM="$(brew --prefix)/bin/ninja"
export CMAKE_CXX_COMPILER="$(brew --prefix)/Cellar/llvm-pgo/22.1.8_2/bin/clang++"
export MESHLIB_BUILD_RELEASE=ON MESHLIB_BUILD_DEBUG=OFF
MR_CMAKE_OPTIONS="-D MR_PLATFORM=APPLE_x86_64 -D MR_CXX_STANDARD=23" ./scripts/build_source.sh
lipo -archs build/Release/bin/libMRMesh.dylib   # x86_64
```
