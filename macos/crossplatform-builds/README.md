# macOS Intel (x86_64) cross build on Apple Silicon

Builds the **Intel (`x86_64`)** macOS target of MeshLib on an **Apple Silicon (`arm64`)**
runner with the **native arm64 toolchain cross-targeting x86_64**: cmake, ninja and clang run
natively and emit x86_64 (`CMAKE_OSX_ARCHITECTURES=x86_64`), the dependencies come from vcpkg.
The binaries run on Intel Macs, and on the build host under Rosetta, which is how CI tests
them. On a self-hosted runner the Build step takes about 1.5 minutes against 12-17 on the
GitHub-hosted Intel runner; the leg can also run on a GitHub-hosted arm64 runner (Build step
about 7 minutes).

## Where it lives in CI

- The `x64-cross` leg of
  [`matrix/macos-config.json`](../../.github/workflows/matrix/macos-config.json), run by the
  `macos-build-test` job of
  [`build-test-macos.yml`](../../.github/workflows/build-test-macos.yml). The cross-only steps
  (the shim setup in [`setup-ci-environment.sh`](setup-ci-environment.sh),
  `-DMR_PLATFORM=APPLE_x86_64`, `Verify x86_64 output`) are gated on `matrix.cross-osx-arch`.
- The matrix lists the leg once per kind of runner, and at most one of the entries is scheduled
  ([`config.yml`](../../.github/workflows/config.yml), step `set-macos-matrix`):
  - `self-hosted`, the default: a runner labelled
    `[self-hosted, macos, arm64, crossplatform-build]`;
  - `github-hosted`: the `macos-15` runner of GitHub. Slower (about 18 minutes with a warm
    vcpkg cache, 45 with a cold one), and independent of the self-hosted runners;
  - `none`: no leg, and no distribution tests of its package.
- Two switches choose, so that a down or busy self-hosted runner blocks neither the hosted
  macOS legs nor a release:
  - the repository variable `MACOS_CROSSPLATFORM_RUNNER` set to one of the three values, for
    every run, master and scheduled ones included;
  - the PR labels `macos-crossplatform-github-hosted` and `disable-build-macos-crossplatform`,
    for that PR.

  A run that already waits for the runner has to be re-run to pick the choice up.
- The leg produces `meshlib_x64-cross.pkg`. It is uploaded to test releases only: the draft
  releases of PR runs with the label `upload-binaries` or `full-ci`. There
  [`test-distribution.yml`](../../.github/workflows/test-distribution.yml) installs it on
  Intel macOS 12 (a real Mac Pro), 15 and 26, checks that every Mach-O in it is x86_64 with a
  deployment target of at most 12.0, and runs MeshViewer and the examples. The releases of
  master and scheduled runs do not carry it
  ([`upload-distributions.yml`](../../.github/workflows/upload-distributions.yml)):
  `sign-notarize-macos-pkg.yml` signs the `x64` and `arm64` packages only.

> **Intent:** once proven, this replaces the GitHub-hosted `macos-15-intel` x64 leg (Intel
> runners are being retired). Until then both run, and releases ship the hosted `x64` package.

## How it works

- **cmake / ninja / clang run natively as arm64.** A PATH shim puts the arm64 `cmake` and `ninja`
  first, and `CMAKE_MAKE_PROGRAM` pins that ninja: CMake's `find_program` would otherwise pick an
  x86_64 ninja from `/usr/local/bin`, which spawns clang under Rosetta and silently loses the
  speed. A translated parent makes every child translated.
- **The compiler is our LLVM build**: the arm64 llvm-pgo keg of the native Homebrew
  ([MeshInspector/toolchains](https://github.com/MeshInspector/toolchains/releases)), the one
  the arm64 Debug leg uses. MeshLib and the bindings are thus compiled by the same compiler on
  every runner, whatever Command Line Tools or Xcode it has; those still provide the SDK and the
  AppleClang that builds the vcpkg ports.
- **The Homebrew is the runner's own**, the one its other legs use, and it has to be a native
  one. With the x86_64 Homebrew of `/usr/local` first on PATH the setup step fails: the keg of
  that one would compile under Rosetta.
- **`-D MR_PLATFORM=APPLE_x86_64`** labels the binaries: cmake is native, so
  `CMAKE_SYSTEM_PROCESSOR` stays `arm64`.
- **vcpkg** uses the triplet
  [`x64-cross-osx-meshlib`](../../thirdparty/vcpkg/triplets/x64-cross-osx-meshlib.cmake), which is
  `x64-osx-meshlib` under another name so that the caches (S3, GitHub) of the cross and the
  hosted leg stay apart. The host triplet is left equal to the target one, as on an Intel
  runner: the cmake-driven compiles still use the native clang, and the x86_64 host tools vcpkg
  builds (boost's b2, CPython's own build steps) run under Rosetta. With `arm64-osx-meshlib` as
  the host triplet CPython is configured in cross mode and fails on an undeclared `sendfile`.
  The first run builds every port from source (about 10 minutes on the self-hosted runner, 27
  on a GitHub-hosted one); later runs restore them.
- **The Python bindings** are compiled with an explicit `-arch x86_64` (`EXTRA_CFLAGS` and
  `EXTRA_LDFLAGS` of `scripts/mrbind/generate.mk`): the keg's clang targets the host otherwise.
- **Rust bindings** are built with `CARGO_BUILD_TARGET=x86_64-apple-darwin` (the `target` input
  of `build-rust-bindings`). **Java bindings** are skipped: the host's arm64 JVM cannot load
  x86_64 libraries.

## What still runs under Rosetta

1. The x86_64 host tools of vcpkg.
2. Running the Intel output: MRTest, MRTestC2, MeshViewer, the Python tests (with vcpkg's x86_64
   `python3`), the Rust examples and tests. On the self-hosted runner `DYLD_*` variables set in
   a step's `env` are stripped by System Integrity Protection; export them inside the script.

## Provisioning a self-hosted runner

Run [`provision-runner.sh`](provision-runner.sh) as the CI service account (no sudo). It checks
the Command Line Tools and Rosetta 2, printing the one-time command for an administrator where
root is needed, and installs the arm64 `cmake` and `ninja` into the native Homebrew. No x86_64
Homebrew is needed. The first CI run fetches the llvm-pgo keg into a Homebrew at `/opt/homebrew`;
under another prefix the keg has to be there already, the published one is built for that
prefix. The keg is looked up in the Homebrew that is first on the runner's PATH. The runner gets
the labels `[self-hosted, macos, arm64, crossplatform-build]`.

## Reproducing locally

With a vcpkg tree for the triplet installed by `scripts/build_vcpkg_thirdparty.sh`:

```bash
export VCPKG_TRIPLET=x64-cross-osx-meshlib MESHLIB_USE_VCPKG=ON VCPKG_MANIFEST_MODE=ON
export CMAKE_OSX_ARCHITECTURES=x86_64 CMAKE_MAKE_PROGRAM="$(brew --prefix)/bin/ninja"
export CMAKE_CXX_COMPILER="$(brew --prefix)/Cellar/llvm-pgo/22.1.8_2/bin/clang++"
export MESHLIB_BUILD_RELEASE=ON MESHLIB_BUILD_DEBUG=OFF
MR_CMAKE_OPTIONS="-D MR_PLATFORM=APPLE_x86_64 -D MR_CXX_STANDARD=23" ./scripts/build_source.sh
lipo -archs build/Release/bin/libMRMesh.dylib   # x86_64
```
