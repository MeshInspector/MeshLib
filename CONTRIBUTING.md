## Contributor License Agreement

MeshLib is owned by AMV Consulting, LLC and distributed under a [non-commercial license](./LICENSE) and under commercial licenses, so we can merge a pull request from outside the MeshInspector team only if everyone who wrote its commits has accepted our [Contributor License Agreement](./CLA.md). Material by third parties, submitted as described below, is reviewed under its own license instead.

The author of a pull request accepts the agreement by adding this line to its description; a check in CI fails on a pull request from a fork while the line is missing:

```
I agree to the MeshLib Contributor License Agreement version 1.0
```

Other people who wrote some of the commits each post the same line as a comment in the pull request; we check this before merging. If you accept on behalf of a company, state its full legal name next to the line. Your acceptance covers all your present and future contributions to MeshLib and other AMV products.

You may fork MeshLib and change it to prepare a contribution, even before you accept the agreement: AMV permits you to use, reproduce, modify, publicly display and distribute MeshLib solely as necessary to prepare, test and submit contributions, including through public forks and pull requests, and will not enforce the restrictions of the non-commercial license against these activities.

## Before you start

* For anything bigger than a small fix, open an issue first and wait until a maintainer agrees with the approach. We may implement a proposal ourselves, in a different way, or decline it.
* Submit material that you did not write yourself separately, as section 7 of the agreement describes: mark it "Submitted on behalf of a third-party:" followed by the name of the third party, and give its source, its license and any restrictions you know of. We accept it only under a license that allows its use in closed-source commercial products, such as MIT, BSD, Boost, zlib or Apache-2.0, and we keep the notices that the license requires. We do not accept material under the GPL, LGPL, AGPL or a similar license; MPL-2.0 is accepted, as for Eigen.
* If you used an AI tool for a substantial part of the change, say so in the pull request description. Review everything the tool generated: using a tool does not change what you confirm in the agreement.

## Code style

* Indentation is 4 spaces. Braces on a separate line.

  ```cpp
  int foo()
  {
  ⸱⸱⸱⸱return 42;
  }
  ```

* Namespaces are not indented and should have a comment at the closing brace:

  ```cpp
  namespace MR
  {
  void foo() {}
  } // namespace MR
  ```

* Add spaces inside non-empty `(...)` and `{...}`:

  ```cpp
  int x = ( a + b ) / blah( c, d ) * foo();
  ```
  ```cpp
  int foo() { return 42; }
  ```

* Naming style:

  * Namespaces, types: `FooBar`.<br/>
    `namespace detail` is an exception, use it for things intended for internal use.

  * Functions, variables: `fooBar`.

  * Macros: `MR_FOO_BAR`

  * We never use `foo_bar`.

  * Non-public members (functions, variables, etc) should be suffixed with `_`, e.g. `fooBar_`.

  * Constant variables should be prefixed with `c`, e.g. `cFooBar`.

  * Enum constants are usually named `FooBar`, but some enums use other conventions.

## Export macros

Each project (`source/MRFoo/`) normally has its own `exports.h` that declares following macros:

* `MRFOO_API` — use it on all public functions in the headers.
* `MRFOO_CLASS` — sometimes you need to use this on classes and enums.

  If you're applying `typeid` to a class (or enum!) declared in a header, that class/enum **must** be marked `MRFOO_CLASS`, or on Arm Macs `typeid(...)` will return different IDs for it in different shared libraries, causing all sorts of issues.

CMake automatically defines `MRFoo_EXPORTS` when building each project, this is used in `exports.h`.

## Generated language bindings

We parse our headers to automatically generate Python/C/C# bindings, so you need to follow some additional rules when writing the headers. Consult [the bindings manual](./scripts/mrbind/README-coding.md) for that.

## Misc

### Flag enums

Flag enums should look like this:
```cpp
enum class MyFlags
{
    A = 1 << 0,
    B = 1 << 1,
    C = 1 << 2,
};
MR_MAKE_FLAG_OPERATORS( MyFlags )
```

The macro generates all the appropriate operators. Don't forget to include `<MRMesh/MRFlagOperators.h>`.

## Tests

A change in the library should come with a test that fails without it. There are three kinds of tests.

### C++ unit tests

They live in `source/MRTest/` and use GoogleTest.

* Put the tests of one topic in a file named `MR<Topic>Tests.cpp`. CMake takes all `*.cpp` files of the folder, but the Visual Studio project lists them, so add a new file to `MRTest.vcxproj` and `MRTest.vcxproj.filters` as well.
* The test suite is named after the library being tested, and the test after what it checks:

  ```cpp
  TEST( MRMesh, PolylineTotalLength )
  {
      const Polyline3 a( Contour3f{ { 0, 0, 0 }, { 1, 0, 0 } } );
      EXPECT_EQ( a.totalLength(), 1.0f );
  }
  ```

* A test makes its input itself (`makeCube`, `makeUVSphere`, ... or a string with file content read through `std::istringstream`) and does not depend on files in the repository. If it needs files, it writes them in `UniqueTemporaryFolder`.
* Check what must be true on every platform: floating-point results differ in the last bits between compilers and processors, so compare them with a tolerance (`EXPECT_NEAR`), unless the exact value is guaranteed.
* The tests run in CI in both Release and Debug builds, where `assert`s are active, so a test must not pass wrong arguments to the library even if a Release build tolerates them.
* The code of an optional component is tested inside the same guard as the component itself, e.g. `#ifndef MRIOEXTRAS_NO_LAS`.
* To run the tests, start `MRTest` from the folder with the built binaries. `--gtest_filter=MRMesh.Polyline*` selects the tests to run, and `--with-python-tests` also checks the embedded Python.

### Python sanity tests

`test_python/` has small self-contained tests of the Python bindings; they also make their input themselves. See [test_python/readme.md](./test_python/readme.md) for how to run them.

### Python regression tests

`test_regression/` has the tests that compare results with reference data from the `test_data` submodule, for example the meshes from fixed issues. A new reference file is added in the repository of the submodule first, and then the pull request with the test updates the submodule to that commit.
