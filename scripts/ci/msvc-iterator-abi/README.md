# MSVC iterator ABI regression checks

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

## Installed headers

To verify the installed headers, open a Developer Command Prompt and set `MR_INCLUDE` to the
directory in the install prefix containing `MRMesh/`, and `VCPKG_INCLUDE` to the matching vcpkg
triplet's include directory. Run these commands from the repository root:

```cmd
cl /nologo /std:c++20 /EHsc /Zs /MDd /I"%MR_INCLUDE%" /I"%VCPKG_INCLUDE%" /DEXPECTED_LEVEL=2 scripts/ci/test_msvc_iterator_abi.cpp
cl /nologo /std:c++20 /EHsc /Zs /MDd /I"%MR_INCLUDE%" /I"%VCPKG_INCLUDE%" /DEXPECTED_LEVEL=2 /DSTL_FIRST scripts/ci/test_msvc_iterator_abi.cpp
cl /nologo /std:c++20 /EHsc /Zs /MD /I"%MR_INCLUDE%" /I"%VCPKG_INCLUDE%" /DEXPECTED_LEVEL=0 scripts/ci/test_msvc_iterator_abi.cpp
cl /nologo /std:c++20 /EHsc /Zs /MD /I"%MR_INCLUDE%" /I"%VCPKG_INCLUDE%" /DEXPECTED_LEVEL=0 /DSTL_FIRST scripts/ci/test_msvc_iterator_abi.cpp
cl /nologo /std:c++20 /EHsc /Zs /MDd /I"%MR_INCLUDE%" /I"%VCPKG_INCLUDE%" /DEXPECTED_LEVEL=2 /D_ITERATOR_DEBUG_LEVEL=0 /DMR_ITERATOR_DEBUG_LEVEL=0 scripts/ci/test_msvc_iterator_abi.cpp
```

The first four commands must pass; the last must fail with MeshLib's
`does not match the value expected for this configuration` diagnostic.
This checks the header contract, not linking or running the DLL.
