# MSVC iterator ABI regression checks

## Run both checks

From an x64 Visual Studio Developer Command Prompt with Ninja, CMake 3.22+
and PowerShell 7.4+, set `VCPKG_ROOT` and `VCPKG_INSTALLED_DIR` (the directory
containing `x64-windows`). The dependency list is in
[`msvc-iterator-abi.yml`](../../../.github/workflows/msvc-iterator-abi.yml).
Run from the repository root:

```cmd
pwsh -NoProfile -File scripts/ci/msvc-iterator-abi/run.ps1
```

The script tests the current checkout in Debug and Release. It compiles the
parent project probes, builds and installs MRMesh, then builds and runs the
installed consumer. Each configuration uses a separate temporary install prefix.
Both MeshLib builds share [options.cmake](options.cmake). The installed consumer
gets its ABI settings from the installed package alone.

## Parent CMake project

The fixture uses the real `MRMesh` target through `add_subdirectory()` and does not
inject the opt-in macro or use MeshLib's generated build headers. It compiles
the public header before and after the STL in both configurations.

From a Visual Studio Developer Command Prompt, provide the vcpkg toolchain and
the location of the existing standard `x64-windows` dependency installation.
Run from the repository root:

```cmd
cmake -S scripts/ci/msvc-iterator-abi -B build/iterator-abi -A x64 -DCMAKE_TOOLCHAIN_FILE="%VCPKG_ROOT%/scripts/buildsystems/vcpkg.cmake" -DVCPKG_TARGET_TRIPLET=x64-windows -DVCPKG_MANIFEST_INSTALL=OFF -DVCPKG_INSTALLED_DIR="%VCPKG_INSTALLED_DIR%"
cmake --build build/iterator-abi --config Debug --target meshlib_abi_header_first meshlib_abi_stl_first
cmake --build build/iterator-abi --config Release --target meshlib_abi_header_first meshlib_abi_stl_first
```

These are compile checks; they do not prove that the DLL runs.

## Installed consumer

Use CMake 3.22 or newer and clean Debug and Release installations of this revision
built with `MESHLIB_USE_DEFAULT_MSVC_ITERATOR_DEBUG_LEVEL=ON` and standard `x64-windows`
dependencies without the overlay patch. Leave both Python options at their default of OFF. Set
`MR_DEBUG` and `MR_RELEASE` to the respective install prefixes. Use separate
prefixes when installing directly with CMake because the DLL names are identical.
Use absolute paths. The test requires `meshlib-config.cmake` in the specified
`MeshLib_DIR` and rejects a different installation even if it is on `CMAKE_PREFIX_PATH`.

Run these commands from the repository root in a Visual Studio Developer Command
Prompt. Use fresh build directories. The consumer gets the headers, import library
and DLL from the installed CMake package. Do not define the ABI marker manually.

```cmd
set "ABI_TEST=scripts/ci/msvc-iterator-abi/installed"
set "TOOLCHAIN=%VCPKG_ROOT%/scripts/buildsystems/vcpkg.cmake"
cmake -S %ABI_TEST% -B build/abi-debug -A x64 -DCMAKE_CONFIGURATION_TYPES=Debug -DMeshLib_DIR="%MR_DEBUG%/lib/cmake/MeshLib" -DCMAKE_TOOLCHAIN_FILE="%TOOLCHAIN%" -DVCPKG_TARGET_TRIPLET=x64-windows -DVCPKG_INSTALLED_DIR="%VCPKG_INSTALLED_DIR%"
cmake --build build/abi-debug --config Debug
ctest --test-dir build/abi-debug -C Debug --output-on-failure --no-tests=error

cmake -S %ABI_TEST% -B build/abi-release -A x64 -DCMAKE_CONFIGURATION_TYPES=Release -DMeshLib_DIR="%MR_RELEASE%/lib/cmake/MeshLib" -DCMAKE_TOOLCHAIN_FILE="%TOOLCHAIN%" -DVCPKG_TARGET_TRIPLET=x64-windows -DVCPKG_INSTALLED_DIR="%VCPKG_INSTALLED_DIR%"
cmake --build build/abi-release --config Release
ctest --test-dir build/abi-release -C Release --output-on-failure --no-tests=error
```

Build before running CTest. Both include orders must compile at level 2
in Debug and 0 in Release. The executable doubles the unit cube's coordinates
in the consumer and checks that MRMesh reports a volume of 8.

Expect four tests in Debug and one in Release. The three Debug rejection tests
force the STL level, the MeshLib level or both to 0. Each must produce MeshLib's
specific mismatch diagnostic. An unrelated compilation failure fails the test.

## Optional header-only checks

To verify the installed headers, open a Developer Command Prompt and set `MR_INCLUDE` to the
directory in the install prefix containing `MRMesh/`, and `VCPKG_INCLUDE` to the matching vcpkg
triplet's include directory. Run these commands from the repository root:

```cmd
cl /nologo /std:c++20 /EHsc /Zs /MDd /I"%MR_INCLUDE%" /I"%VCPKG_INCLUDE%" /DEXPECTED_LEVEL=2 scripts/ci/msvc-iterator-abi/probe.cpp
cl /nologo /std:c++20 /EHsc /Zs /MDd /I"%MR_INCLUDE%" /I"%VCPKG_INCLUDE%" /DEXPECTED_LEVEL=2 /DSTL_FIRST scripts/ci/msvc-iterator-abi/probe.cpp
cl /nologo /std:c++20 /EHsc /Zs /MD /I"%MR_INCLUDE%" /I"%VCPKG_INCLUDE%" /DEXPECTED_LEVEL=0 scripts/ci/msvc-iterator-abi/probe.cpp
cl /nologo /std:c++20 /EHsc /Zs /MD /I"%MR_INCLUDE%" /I"%VCPKG_INCLUDE%" /DEXPECTED_LEVEL=0 /DSTL_FIRST scripts/ci/msvc-iterator-abi/probe.cpp
cl /nologo /std:c++20 /EHsc /Zs /MDd /I"%MR_INCLUDE%" /I"%VCPKG_INCLUDE%" /DMR_TEST_EXPECT_MISMATCH /D_ITERATOR_DEBUG_LEVEL=0 /DMR_ITERATOR_DEBUG_LEVEL=0 scripts/ci/msvc-iterator-abi/probe.cpp
```

The first four commands must pass; the last must fail with MeshLib's
`does not match the value expected for this configuration` diagnostic.
This checks the header contract, not linking or running the DLL.
