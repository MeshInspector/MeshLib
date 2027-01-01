# this file must be included AFTER the `project' command because it relies on the detected compiler information

# make link to fail if there are unresolved symbols (GCC and Clang)
IF(NOT APPLE)
  IF(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -Wl,-z,defs")
    set(CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS} -Wl,-z,defs")
  ENDIF()
ELSE() # if APPLE
  # add `-fno-assume-unique-vtables` to fix reinterpret cast of `spdlog::rotating_file_sink_mt`
  # https://github.com/llvm/llvm-project/issues/120129
  # https://stackoverflow.com/a/79378704/16680013
  # the flag added in this commit https://github.com/llvm/llvm-project/commit/9d525bf94b255df89587db955b5fa2d3c03c2c3e
  IF( CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 17 ) # ethier AppleClang or Clang
    set(MESHLIB_COMMON_C_CXX_FLAGS "${MESHLIB_COMMON_C_CXX_FLAGS} -fno-assume-unique-vtables")
  ENDIF()
  # Drop local Mach-O symbols in non-Debug builds (most of __LINKEDIT).
  add_link_options($<$<NOT:$<CONFIG:Debug>>:-Wl,-x>)
ENDIF()

# mold and lld can merge identical functions (GNU ld cannot); choose one with -DCMAKE_LINKER_TYPE=MOLD or LLD
IF(UNIX AND NOT APPLE AND NOT MR_EMSCRIPTEN AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND CMAKE_LINKER_TYPE MATCHES "^(MOLD|LLD)$")
  # CMAKE_LINKER_TYPE needs CMake 3.29; our minimum is 3.18.
  IF(CMAKE_VERSION VERSION_LESS "3.29")
    string(TOLOWER ${CMAKE_LINKER_TYPE} MESHLIB_LINKER)
    add_link_options("-fuse-ld=${MESHLIB_LINKER}")
  ENDIF()
  # Merge functions with identical machine code to make the libraries smaller.
  # `safe` never merges a function whose address is taken, so comparing function pointers still works.
  add_link_options($<$<NOT:$<CONFIG:Debug>>:-Wl,--icf=safe>)
  # Put each function in its own section, otherwise only template and inline functions can be merged.
  add_compile_options($<$<AND:$<COMPILE_LANGUAGE:C,CXX>,$<NOT:$<CONFIG:Debug>>>:-ffunction-sections>)
ENDIF()

# Warnings and misc compiler settings.
option(MESHLIB_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)
set(MESHLIB_GCC_CLANG_WARNINGS "-Wall -Wextra -Wdeprecated -Wno-missing-field-initializers -Wno-unknown-pragmas -Wno-sign-compare")
IF(MESHLIB_WARNINGS_AS_ERRORS)
  set(MESHLIB_GCC_CLANG_WARNINGS "${MESHLIB_GCC_CLANG_WARNINGS} -Werror")
ENDIF()
IF(CMAKE_CXX_COMPILER_ID STREQUAL "Clang" OR CMAKE_CXX_COMPILER_ID STREQUAL "AppleClang")
  set(MESHLIB_GCC_CLANG_WARNINGS "${MESHLIB_GCC_CLANG_WARNINGS} -Wno-newline-eof")

  if(CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 22)
    # required for __COUNTER__
    set(MESHLIB_GCC_CLANG_WARNINGS "${MESHLIB_GCC_CLANG_WARNINGS} -Wno-c2y-extensions")
  endif()
ENDIF()

IF(MSVC)
  # C++-specific flags.
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /DImDrawIdx=unsigned /D_SILENCE_CXX17_CODECVT_HEADER_DEPRECATION_WARNING /D_SILENCE_CXX20_OLD_SHARED_PTR_ATOMIC_SUPPORT_DEPRECATION_WARNING /D_SILENCE_CXX23_ALIGNED_STORAGE_DEPRECATION_WARNING /D_SILENCE_CXX23_DENORM_DEPRECATION_WARNING /D_DISABLE_CONSTEXPR_MUTEX_CONSTRUCTOR")

  # Common C/C++ flags:

  # _CRT_SECURE_NO_WARNINGS is defined explicitly to match OCCT and avoid a C4005 clash in the shared PCH.
  set(MESHLIB_COMMON_C_CXX_FLAGS "/utf-8 /fp:precise /permissive- /Zc:wchar_t /Zc:forScope /Zc:inline /DNOMINMAX /D_CRT_SECURE_NO_DEPRECATE /D_CRT_SECURE_NO_WARNINGS")

  # Vcpkg automatically adds `/external:W0`, but we duplicate it here because it somehow doesn't propagate to Lazperf.
  set(MESHLIB_COMMON_C_CXX_FLAGS "${MESHLIB_COMMON_C_CXX_FLAGS} /external:W0 /external:env:INCLUDE")
  IF(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    # clang-cl: both /Wall and -Wall mean -Weverything there, so take the Clang warning set with /W4 (= -Wall -Wextra);
    # it ignores the MSVC /wd numbers below, and -Wno-clang-cl-pch is its C4605/C4651 (macros differing from the shared PCH)
    string(REPLACE "-Wall -Wextra" "/W4" MESHLIB_CLANG_CL_WARNINGS "${MESHLIB_GCC_CLANG_WARNINGS}")
    set(MESHLIB_COMMON_C_CXX_FLAGS "${MESHLIB_COMMON_C_CXX_FLAGS} ${MESHLIB_CLANG_CL_WARNINGS} -Wno-clang-cl-pch")
    # clang-cl relaxes aliasing as MSVC does; type-based alias analysis as in the GCC and Clang builds of other platforms
    set(MESHLIB_COMMON_C_CXX_FLAGS "${MESHLIB_COMMON_C_CXX_FLAGS} -fstrict-aliasing")
  ELSE()
    set(MESHLIB_COMMON_C_CXX_FLAGS "${MESHLIB_COMMON_C_CXX_FLAGS} /Wall")
    IF(MESHLIB_WARNINGS_AS_ERRORS)
      set(MESHLIB_COMMON_C_CXX_FLAGS "${MESHLIB_COMMON_C_CXX_FLAGS} /WX")
    ENDIF()
  ENDIF()

  # Following warnings are silenced:
  # !! NOTE: Sync this list with `common.props` !!
  #   warning C4061: enumerator V in switch of enum E is not explicitly handled by a case label
  #   warning C4250: 'class1': inherits 'class2' via dominance
  #   warning C4324: structure was padded due to alignment specifier
  #   warning C4365: conversion from 'unsigned int' to 'int', signed/unsigned mismatch
  #   warning C4371: layout of class may have changed from a previous version of the compiler due to better packing of member
  #   warning C4388: '<': signed/unsigned mismatch
  #   warning C4435: Object layout under /vd2 will change due to virtual base
  #   warning C4514: unreferenced inline function has been removed
  #   warning C4582: constructor is not implicitly called
  #   warning C4583: destructor is not implicitly called
  #   warning C4599: command line argument number N does not match precompiled header
  #   warning C4605: 'MACRO' specified on current command line, but was not specified when precompiled header was built
  #   warning C4623: default constructor was implicitly defined as deleted
  #   warning C4625: copy constructor was implicitly defined as deleted
  #   warning C4626: assignment operator was implicitly defined as deleted
  #   warning C4651: 'MACRO' specified for precompiled header but not for current compile (e.g. imgui defines in the shared PCH that a non-viewer consumer reusing it lacks)
  #   warning C4866: compiler may not enforce left-to-right evaluation order for call to
  #   warning C4668: MACRO is not defined as a preprocessor macro, replacing with '0' for '#if/#elif'
  #   warning C4686: possible change in behavior, change in UDT return calling convention
  #   warning C4710: function not inlined
  #   warning C4711: function selected for automatic inline expansion
  #   warning C4820: N bytes padding added after data member
  #   warning C4865: the underlying type will change from 'int' to '__int64' when '/Zc:enumTypes' is specified on the command line (VS2026 v18.0.0, https://developercommunity.visualstudio.com/t/VS2026-MSVC-Warning-C4865-lies-about-und/10966873)
  #   warning C4866: compiler may not enforce left-to-right evaluation order for call to
  #   warning C4868: compiler may not enforce left-to-right evaluation order in braced initializer list
  #   warning C5026: move constructor was implicitly defined as deleted
  #   warning C5027: move assignment operator was implicitly defined as deleted
  #   warning C5031: #pragma warning(pop): likely mismatch, popping warning state pushed in different file
  #   warning C5039: pointer or reference to potentially throwing function passed to 'extern "C"' function under -EHc. Undefined behavior may occur if this function throws an exception.
  #   warning C5045: Compiler will insert Spectre mitigation for memory load if /Qspectre switch specified
  #   warning C5104: found 'L#x' in macro replacement list, did you mean 'L""#x'?
  #   warning C5105: macro expansion producing 'defined' has undefined behavior
  #   warning C5219: implicit conversion from 'int' to 'float', possible loss of data
  #   warning C5243: using incomplete class can cause potential one definition rule violation due to ABI limitation
  #   warning C5246: the initialization of a subobject should be wrapped in braces
  #   warning C5262: implicit fall-through occurs here; are you missing a break statement? Use [[fallthrough]] when a break statement is intentionally omitted between cases
  #   warning C5264: 'const' variable is not used
  #   warning C26451: Arithmetic overflow: Using operator '+' on a 4 byte value and then casting the result to a 8 byte value. Cast the value to the wider type before calling operator '+' to avoid overflow (io.2).
  # !! NOTE: Sync this list with `common.props` !!
  set(MESHLIB_COMMON_C_CXX_FLAGS "${MESHLIB_COMMON_C_CXX_FLAGS} /wd4061 /wd4250 /wd4324 /wd4365 /wd4371 /wd4388 /wd4435 /wd4514 /wd4582 /wd4583 /wd4599 /wd4605 /wd4623 /wd4625 /wd4626 /wd4651 /wd4668 /wd4686 /wd4710 /wd4711 /wd4820 /wd4865 /wd4866 /wd4868 /wd5026 /wd5027 /wd5031 /wd5039 /wd5045 /wd5104 /wd5105 /wd5219 /wd5243 /wd5246 /wd5262 /wd5264 /wd26451")
ELSE()
  set(MESHLIB_COMMON_C_CXX_FLAGS "${MESHLIB_COMMON_C_CXX_FLAGS} ${MESHLIB_GCC_CLANG_WARNINGS} -fvisibility=hidden -pedantic-errors")
  # command line option '-fvisibility-inlines-hidden' is valid for C++/ObjC++ but not for C, so we cannot put it in MESHLIB_COMMON_C_CXX_FLAGS
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fvisibility-inlines-hidden")
ENDIF()

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${MESHLIB_COMMON_C_CXX_FLAGS}")
set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} ${MESHLIB_COMMON_C_CXX_FLAGS}")

IF(WIN32)
  IF(MINGW)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wa,-mbig-obj")
  ELSE()
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /bigobj")
  ENDIF()

  IF(${CMAKE_GENERATOR} MATCHES "^Visual Studio")
    # enable parallel build
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /MP")
  ENDIF()
ENDIF()

IF(NOT EMSCRIPTEN AND NOT MSVC)
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -pthread")
ENDIF()

IF(MSVC)
  add_definitions(-DUNICODE -D_UNICODE)
  # Set _ITERATOR_DEBUG_LEVEL based on vcpkg triplet
  # default val is 0 for backward compatibility
  IF(MESHLIB_USE_DEFAULT_MSVC_ITERATOR_DEBUG_LEVEL)
    # Opt-in: let the MSVC STL pick _ITERATOR_DEBUG_LEVEL itself, no fixed value here.
    # config_dist.h from this folder tells MRMeshFwd.h which level to expect
    set(MR_DEFAULT_LEVEL_INCLUDE_DIR "${CMAKE_CURRENT_LIST_DIR}/../DefaultMsvcIteratorDebugLevel")
    include_directories("${MR_DEFAULT_LEVEL_INCLUDE_DIR}")
  ELSEIF(DEFINED VCPKG_TARGET_TRIPLET AND VCPKG_TARGET_TRIPLET MATCHES ".*iterator-debug.*")
    add_definitions(-D_ITERATOR_DEBUG_LEVEL=2)
    add_definitions(-DMR_ITERATOR_DEBUG_LEVEL=2)
  ELSE()
    add_definitions(-D_ITERATOR_DEBUG_LEVEL=0)
    add_definitions(-DMR_ITERATOR_DEBUG_LEVEL=0)
  ENDIF()
ENDIF()

IF(NOT MSVC)
  set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -Wstrict-prototypes")
ENDIF()

# Warn about ABI incompatibilities.
# GCC 12 fixed a bug, and this fix affects the ABI: https://github.com/gcc-mirror/gcc/commit/a37e8ce3b66325f0c6de55c80d50ac1664c3d0eb
# Because of this fix GCC 11 and older are incompatible with GCC 12+, and also with Clang that we use the build the Python bindings.
# This breaks the bindings on Ubuntu 20.04 (where we use GCC 10).
# This ABI change affects inheriting from certain classes with trailing padding, and the fix is always to add a dummy member variable at the end (mark it with
#   MR_BIND_IGNORE to hide from the bindings) to make sure there's no trailing padding. This affects only those bases that are aggregates and have default
#   member initializers.
# We can remove this flag when we stop supporting Ubuntu 20.04. In theory, Ubuntu 22.04 also uses GCC 11 by default, but it also has GCC 12, and on it we
#   use GCC 12 for Meshlib, so the resulting MeshLib library is probably incompatible with GCC 11 anyway, so we don't care about this bug there.
# We only enable this on GCC 12, because the next versions introduce more ABI changes that warn here, and we don't care about them (about much newer GCCs being
#   incompatible with GCC 11.)
IF(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 12 AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 13)
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wabi=16")
ENDIF()
# completely ignore "maybe-uninitialized" for GCC because of false positives
# https://gcc.gnu.org/bugzilla/show_bug.cgi?id=109561
# https://gcc.gnu.org/bugzilla/show_bug.cgi?id=116090
IF(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-maybe-uninitialized")
ENDIF()

# more info: https://bugs.openjdk.org/browse/JDK-8244653
IF(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 11 AND CMAKE_SYSTEM_PROCESSOR MATCHES "(aarch64|arm64)")
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-psabi")
ENDIF()

# GCC 16 introduces a new diagnostic that leads to multiple hard-to-diagnose (oh, the irony) compile errors;
# disable it for now and investigate these cases later
IF(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 16)
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}  -Wno-sfinae-incomplete")
ENDIF()

# required for older libstdc++'s <stacktrace>
# fixed for 13.4+, 14.2+, 15+
# https://gcc.gnu.org/bugzilla/show_bug.cgi?id=114940
IF(CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 19)
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fsized-deallocation")
ENDIF()

# libstdc++ keeps the implementation of std::stacktrace in the separate library stdc++exp;
# the check links a shared library against it, as MRMesh is one
IF(NOT MSVC AND NOT EMSCRIPTEN)
  include(CheckCXXSourceCompiles)
  set(CMAKE_REQUIRED_FLAGS -fPIC)
  set(CMAKE_REQUIRED_LINK_OPTIONS -shared)
  set(CMAKE_REQUIRED_LIBRARIES stdc++exp)
  check_cxx_source_compiles("
    #include <stacktrace>
    int f() { return int( to_string( std::stacktrace::current() ).size() ); }
  " HAVE_STD_STACKTRACE)
  unset(CMAKE_REQUIRED_FLAGS)
  unset(CMAKE_REQUIRED_LINK_OPTIONS)
  unset(CMAKE_REQUIRED_LIBRARIES)
ENDIF()

# Clang 20+ conflicts with fmt prior to 12
# https://github.com/fmtlib/fmt/issues/4177
# https://github.com/fmtlib/fmt/issues/4247
IF(CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 20)
  find_package(fmt QUIET)
  IF(NOT fmt_VERSION OR fmt_VERSION VERSION_LESS 12)
    add_compile_definitions(FMT_CONSTEVAL=)
  ENDIF()
ENDIF()

# Apple Clang 17 conflicts with OpenVDB 12.1
IF(CMAKE_CXX_COMPILER_ID STREQUAL "AppleClang" AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 17)
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-c++23-attribute-extensions")
ENDIF()

IF(MSVC)
  # Disable incremental linking in debug modes, to avoid generating the large `.ilk` files.
  # It already defaults to off in other configurations.
  string(REGEX REPLACE "/INCREMENTAL(:YES|:NO|)" "/INCREMENTAL:NO" CMAKE_EXE_LINKER_FLAGS_DEBUG "${CMAKE_EXE_LINKER_FLAGS_DEBUG}")
  string(REGEX REPLACE "/INCREMENTAL(:YES|:NO|)" "/INCREMENTAL:NO" CMAKE_EXE_LINKER_FLAGS_RELWITHDEBINFO "${CMAKE_EXE_LINKER_FLAGS_RELWITHDEBINFO}")
  string(REGEX REPLACE "/INCREMENTAL(:YES|:NO|)" "/INCREMENTAL:NO" CMAKE_SHARED_LINKER_FLAGS_DEBUG "${CMAKE_SHARED_LINKER_FLAGS_DEBUG}")
  string(REGEX REPLACE "/INCREMENTAL(:YES|:NO|)" "/INCREMENTAL:NO" CMAKE_SHARED_LINKER_FLAGS_RELWITHDEBINFO "${CMAKE_SHARED_LINKER_FLAGS_RELWITHDEBINFO}")
  string(REGEX REPLACE "/INCREMENTAL(:YES|:NO|)" "/INCREMENTAL:NO" CMAKE_MODULE_LINKER_FLAGS_DEBUG "${CMAKE_MODULE_LINKER_FLAGS_DEBUG}")
  string(REGEX REPLACE "/INCREMENTAL(:YES|:NO|)" "/INCREMENTAL:NO" CMAKE_MODULE_LINKER_FLAGS_RELWITHDEBINFO "${CMAKE_MODULE_LINKER_FLAGS_RELWITHDEBINFO}")

  # to overcome https://stackoverflow.com/q/68334645/7325599
  # CMAKE_MSVC_DEBUG_INFORMATION_FORMAT doesn't seem to work properly
  string(REPLACE "/Zi" "/Z7" CMAKE_C_FLAGS_DEBUG "${CMAKE_C_FLAGS_DEBUG}")
  string(REPLACE "/Zi" "/Z7" CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG}")
  string(REPLACE "/Zi" "/Z7" CMAKE_C_FLAGS_RELWITHDEBINFO "${CMAKE_C_FLAGS_RELWITHDEBINFO}")
  string(REPLACE "/Zi" "/Z7" CMAKE_CXX_FLAGS_RELWITHDEBINFO "${CMAKE_CXX_FLAGS_RELWITHDEBINFO}")

  # No run-time error checks in Debug, as in `common.props`: they make the tests noticeably slower
  string(REPLACE "/RTC1" "" CMAKE_C_FLAGS_DEBUG "${CMAKE_C_FLAGS_DEBUG}")
  string(REPLACE "/RTC1" "" CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG}")

  # Emit debug symbols in Release as well, matching `common.props`, which enables them in every
  # configuration; they are packed into a separate archive, see `scripts/split_install_pdb.py`.
  # `/OPT:REF /OPT:ICF` are the defaults that `/DEBUG` turns off, so the binaries stay unchanged.
  set(CMAKE_C_FLAGS_RELEASE "${CMAKE_C_FLAGS_RELEASE} /Z7")
  set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} /Z7")
  FOREACH(TARGET_KIND EXE SHARED MODULE)
    set(CMAKE_${TARGET_KIND}_LINKER_FLAGS_RELEASE "${CMAKE_${TARGET_KIND}_LINKER_FLAGS_RELEASE} /DEBUG /OPT:REF /OPT:ICF")
  ENDFOREACH()

  # Ninja: the binaries record bare PDB file names, e.g. MRMesh.pdb.
  # Visual Studio generator: CMake mangles the option into %%%MRMesh.pdb%%%, a name the PDB cannot be found by, so the option is skipped there and those builds keep full paths.
  # $<HOST_LINK:...> keeps the option away from CUDA device-link steps.
  IF(NOT CMAKE_GENERATOR MATCHES "Visual Studio")
    add_link_options($<HOST_LINK:/PDBALTPATH:%_PDB%>)
  ENDIF()
ENDIF()

# macOS: force Clang to use system libc++
if(APPLE AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
  execute_process(
    COMMAND xcrun --show-sdk-path
    OUTPUT_VARIABLE MACOS_SDK_PATH
    OUTPUT_STRIP_TRAILING_WHITESPACE
  )
  add_compile_options(-nostdinc++ -isystem ${MACOS_SDK_PATH}/usr/include/c++/v1 -isysroot ${MACOS_SDK_PATH})
  add_link_options(-nostdlib++ -L${MACOS_SDK_PATH}/usr/lib -lc++ -lc++abi)
endif()
