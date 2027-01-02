cmake_minimum_required(VERSION 3.18 FATAL_ERROR)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake/Modules")
include(DefaultOptions)
include(ConfigureVcpkg)

IF(APPLE)
    # assume built-in pthreads on macOS
    # https://stackoverflow.com/a/54606606/7325599
    set(CMAKE_THREAD_LIBS_INIT "-lpthread")
    set(CMAKE_HAVE_THREADS_LIBRARY 1)
    set(CMAKE_USE_WIN32_THREADS_INIT 0)
    set(CMAKE_USE_PTHREADS_INIT 1)
    set(THREADS_PREFER_PTHREAD_FLAG ON)
ENDIF()

project(MeshLib CXX)

set(MESHLIB_PROJECT_NAME "MeshLib" CACHE STRING "Project name")
add_compile_definitions(MR_PROJECT_NAME=\"${MESHLIB_PROJECT_NAME}\")

option(MESHLIB_USE_DEFAULT_MSVC_ITERATOR_DEBUG_LEVEL "Use the Microsoft STL's default iterator debug level for the active CRT" OFF)
IF(MESHLIB_USE_DEFAULT_MSVC_ITERATOR_DEBUG_LEVEL)
  IF(NOT MSVC)
    message(FATAL_ERROR "MESHLIB_USE_DEFAULT_MSVC_ITERATOR_DEBUG_LEVEL requires the MSVC ABI.")
  ENDIF()
  IF(VCPKG_TARGET_TRIPLET MATCHES "iterator-debug" OR VCPKG_TARGET_TRIPLET MATCHES "^(arm64|x64)-windows(-vs2019|-vs2022)?-meshlib$")
    message(FATAL_ERROR "Triplet ${VCPKG_TARGET_TRIPLET} forces _ITERATOR_DEBUG_LEVEL; use a compatible triplet such as x64-windows with MESHLIB_USE_DEFAULT_MSVC_ITERATOR_DEBUG_LEVEL.")
  ENDIF()
ENDIF()

include(CompilerOptions)
include(ConfigurePch)

# all binaries will be located in ./build/Release/bin
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
# work-around for Visual Studio generator
# see: https://stackoverflow.com/a/7750816
IF(${CMAKE_GENERATOR} MATCHES "^Visual Studio")
  foreach(BUILD_TYPE ${CMAKE_CONFIGURATION_TYPES})
    string(TOUPPER ${BUILD_TYPE} BUILD_TYPE)
    set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY_${BUILD_TYPE} ${CMAKE_BINARY_DIR}/bin)
    set(CMAKE_LIBRARY_OUTPUT_DIRECTORY_${BUILD_TYPE} ${CMAKE_BINARY_DIR}/bin)
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_${BUILD_TYPE} ${CMAKE_BINARY_DIR}/bin)
  endforeach()
ENDIF()

# Multi-config builds share these options. Debug can use a different CRT from vcpkg's Release Python.
set(_meshlib_python_default ON)
IF(MESHLIB_USE_DEFAULT_MSVC_ITERATOR_DEBUG_LEVEL)
  IF(MESHLIB_PYTHON_SUPPORT OR MESHLIB_BUILD_PYTHON_MODULES)
    message(FATAL_ERROR "The standard MSVC iterator ABI requires MESHLIB_PYTHON_SUPPORT=OFF and MESHLIB_BUILD_PYTHON_MODULES=OFF in all configurations.")
  ENDIF()
  IF(NOT DEFINED MESHLIB_PYTHON_SUPPORT OR NOT DEFINED MESHLIB_BUILD_PYTHON_MODULES)
    message(WARNING "MESHLIB_USE_DEFAULT_MSVC_ITERATOR_DEBUG_LEVEL=ON disables Python by default in all configurations, including Release.")
  ENDIF()
  set(_meshlib_python_default OFF)
ENDIF()

option(MESHLIB_PYTHON_SUPPORT "Python support" ${_meshlib_python_default})
option(MESHLIB_BUILD_MRVIEWER "Build MRViewer library" ON)
option(MESHLIB_BUILD_MESHVIEWER "Build MeshViewer application" ON)
option(MESHLIB_BUILD_PYTHON_MODULES "Build Python modules" ${_meshlib_python_default})
option(MESHLIB_BUILD_MESHCONV "Build meshconv utility" ON)
option(MESHLIB_BUILD_SYMBOLMESH "Build symbol-to-mesh library" ON)
option(MESHLIB_BUILD_VOXELS "Build voxels library" ON)
option(MESHLIB_BUILD_EXTRA_IO_FORMATS "Build extra IO format support library" ON)
include(CMakeDependentOption)
# OpenCASCADE is expected where STEP files are supported
cmake_dependent_option(MESHLIB_BUILD_CAD "Build CAD model library (requires OpenCASCADE)" ON "MESHLIB_BUILD_EXTRA_IO_FORMATS;NOT MRIOEXTRAS_NO_STEP" OFF)
option(MESHLIB_BUILD_MCP "Enable MCP server" ON)
option(MESHLIB_BUILD_GENERATED_C_BINDINGS "Build C bindings (assuming they are already generated)" OFF)
option(MESHLIB_BUILD_WASM_MODULE "Build the headless WebAssembly module" OFF)
option(MESHLIB_BUILD_JS_BINDINGS "Build the wasm module of the generated JS bindings (Emscripten only, needs the C and JS bindings already generated)" OFF)

option(MESHLIB_BUILD_MRCUDA "Build MRCuda library" ON)
option(MESHLIB_EXPERIMENTAL_HIP "(experimental) Use HIP toolkit for MRCuda library" OFF)
IF(MR_EMSCRIPTEN OR APPLE)
  set(MESHLIB_BUILD_MRCUDA OFF)
ENDIF()
IF(MESHLIB_BUILD_MRCUDA)
  IF(MESHLIB_EXPERIMENTAL_HIP)
    include(ConfigureHip)
  ELSE()
    include(ConfigureCuda)
  ENDIF()
ENDIF()

IF(EMSCRIPTEN)
  include(ConfigureEmscripten)
  set(MESHLIB_PYTHON_SUPPORT OFF)
  set(MESHLIB_BUILD_PYTHON_MODULES OFF)
  set(MESHLIB_BUILD_MESHCONV OFF)
  set(MESHLIB_BUILD_MCP OFF)
  set(MESHLIB_BUILD_CAD OFF)
ELSE()
  set(MESHLIB_BUILD_WASM_MODULE OFF)
ENDIF()

# Python modules are incompatible with _ITERATOR_DEBUG_LEVEL=2 because the
# vcpkg python3 port ships pre-built Release binaries (IDL=0) that cannot load
# .pyd files built against a different debug CRT (error 1114 on Windows).
# Only affects Debug builds; Release with this triplet uses IDL=0 (the default).
IF(DEFINED VCPKG_TARGET_TRIPLET AND VCPKG_TARGET_TRIPLET MATCHES ".*iterator-debug.*" AND CMAKE_BUILD_TYPE STREQUAL "Debug")
  set(MESHLIB_PYTHON_SUPPORT OFF)
  set(MESHLIB_BUILD_PYTHON_MODULES OFF)
ENDIF()

set(MESHLIB_THIRDPARTY_DIR "${PROJECT_SOURCE_DIR}/thirdparty")

IF(EXISTS "${PROJECT_SOURCE_DIR}/installed")
  set(MESHLIB_THIRDPARTY_ROOT_DIR "${PROJECT_SOURCE_DIR}/installed" CACHE PATH "Thirdparty library location")
ELSE()
  set(MESHLIB_THIRDPARTY_ROOT_DIR "${PROJECT_SOURCE_DIR}" CACHE PATH "Thirdparty library location")
ENDIF()
IF(NOT APPLE)
  # FIXME: the line below breaks building Python modules on macOS
  list(APPEND CMAKE_FIND_ROOT_PATH ${MESHLIB_THIRDPARTY_ROOT_DIR})
ENDIF()
IF(NOT EXISTS "${MESHLIB_THIRDPARTY_ROOT_DIR}/include" OR NOT EXISTS "${MESHLIB_THIRDPARTY_ROOT_DIR}/lib")
  message("thirdparty build directory not found! Make sure to point CMAKE_PREFIX_PATH at an existing thirdparty install")
ENDIF()
IF(EXISTS "${MESHLIB_THIRDPARTY_ROOT_DIR}/include")
  include_directories(${MESHLIB_THIRDPARTY_ROOT_DIR}/include)
ENDIF()
IF(EXISTS "${MESHLIB_THIRDPARTY_ROOT_DIR}/lib")
  link_directories(${MESHLIB_THIRDPARTY_ROOT_DIR}/lib)
ENDIF()

option(MESHLIB_KEEP_CTEST_TARGETS "Keep default CTest targets (Continuous*, Experimental*, Nightly*, etc.)" OFF)
IF(NOT MESHLIB_KEEP_CTEST_TARGETS)
  set_property(GLOBAL PROPERTY
    CTEST_TARGETS_ADDED 1
  )
ENDIF()
include(CTest)

IF(APPLE AND NOT MESHLIB_USE_VCPKG)
  include(ConfigureHomebrew)

  # need to hardcode some path to fix wheel (no option to pass path)
  # TODO: revise
  set(CMAKE_INSTALL_RPATH "@loader_path;@loader_path/..;@loader_path/../lib;@loader_path/../lib/lib;@loader_path/meshlib;${MESHLIB_THIRDPARTY_ROOT_DIR}/lib;${CMAKE_BINARY_DIR}/bin")
  set(CMAKE_BUILD_WITH_INSTALL_RPATH TRUE)
ENDIF()

include(DetectPlatform)
IF(MESHLIB_PYTHON_SUPPORT AND NOT MR_EMSCRIPTEN)
  IF(NOT DEFINED MESHLIB_PYTHON_VERSION)
    # TODO: drop Python version hard-coding; set -DMESHLIB_PYTHON_VERSION explicitly in the CI config if needed
    IF(APPLE AND NOT MESHLIB_USE_VCPKG)
      set(MESHLIB_PYTHON_VERSION "3.12")
    ELSEIF(DEFINED MR_LINUX_DISTRO)
      IF(${MR_LINUX_DISTRO} STREQUAL "Ubuntu")
        set(MESHLIB_PYTHON_VERSION "3.8")
        IF(MR_PLATFORM MATCHES "^Ubuntu_22(_|$)")
          set(MESHLIB_PYTHON_VERSION "3.10")
        ELSEIF(MR_PLATFORM MATCHES "^Ubuntu_24(_|$)")
          set(MESHLIB_PYTHON_VERSION "3.12")
        ELSEIF(MR_PLATFORM MATCHES "^Ubuntu_26(_|$)")
          set(MESHLIB_PYTHON_VERSION "3.14")
        ENDIF()
      ENDIF()
    ENDIF()

    IF($ENV{MESHLIB_PYTHON_VERSION})
      set(MESHLIB_PYTHON_VERSION $ENV{MESHLIB_PYTHON_VERSION})
    ENDIF()
  ENDIF()

  IF(APPLE AND MESHLIB_USE_HOMEBREW)
    set(Python_ROOT_DIR "${HOMEBREW_PREFIX}/opt/python@${MESHLIB_PYTHON_VERSION}")
  ENDIF()

  IF(DEFINED MESHLIB_PYTHON_VERSION)
    find_package(Python ${MESHLIB_PYTHON_VERSION} EXACT REQUIRED COMPONENTS Interpreter Development)
  ELSE()
    find_package(Python REQUIRED COMPONENTS Interpreter Development)
  ENDIF()

  IF(APPLE AND MESHLIB_USE_HOMEBREW)
    # TODO: revise
    link_directories(${HOMEBREW_PREFIX}/opt/python@${MESHLIB_PYTHON_VERSION}/Frameworks/Python.framework/Versions/${MESHLIB_PYTHON_VERSION}/lib/)
  ENDIF()
ENDIF()

set(PROJECT_SOURCE_DIR ./source)
include_directories(${PROJECT_SOURCE_DIR})

IF(NOT $ENV{MR_VERSION} STREQUAL "")
  set(MESHLIB_VERSION $ENV{MR_VERSION})
ELSE()
  set(MESHLIB_VERSION 0.0.0)
ENDIF()
message("version: ${MESHLIB_VERSION}")

set(MESHLIB_LIB_SUBDIR "${MESHLIB_PROJECT_NAME}" CACHE STRING "Subdirectory in the library directory to place the MeshLib libraries at")
if(APPLE)
  if(MESHLIB_USE_VCPKG)
    set(MR_BIN_DIR       "bin")
    set(MR_INCLUDE_DIR   "include/MeshLib")
    set(MR_MAIN_LIB_DIR  "lib")
    set(MR_PY_LIB_DIR    "lib/meshlib")
    set(MR_RESOURCES_DIR "Resources")
    set(MR_CONFIG_DIR    "Resources/cmake")
    set(MR_FONTS_DIR     "Resources/fonts")
    set(CMAKE_INSTALL_RPATH "@loader_path;@loader_path/..;@loader_path/../lib;@loader_path/../Frameworks")
  else()
    # TODO: correct directory structure for macOS
    # TODO: https://cmake.org/cmake/help/latest/prop_tgt/RESOURCE.html
    if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
      set(MR_BIN_DIR       "bin")
      set(MR_INCLUDE_DIR   "include")
      set(MR_MAIN_LIB_DIR  "lib")
      set(MR_PY_LIB_DIR    "lib/meshlib")
      set(MR_RESOURCES_DIR "Resources")
      set(MR_CONFIG_DIR    "Resources/cmake")
      set(MR_FONTS_DIR     "Resources/fonts")
    else()
      set(MESHLIB_MACOS_INSTALL_PATH "./usr/local" CACHE PATH "")
      set(MR_ROOT ${MESHLIB_MACOS_INSTALL_PATH})
      set(MR_BIN_DIR "${MR_ROOT}/bin")
      set(MR_INCLUDE_DIR "${MR_ROOT}/include/MeshLib")
      set(MR_MAIN_LIB_DIR "${MR_ROOT}/lib/MeshLib")
      set(MR_PY_LIB_DIR "${MR_ROOT}/lib/MeshLib/meshlib")
      set(MR_RESOURCES_DIR "${MR_ROOT}/etc/MeshLib")
      set(MR_FONTS_DIR "${MR_ROOT}/share/fonts")
      set(MR_CONFIG_DIR "${MR_ROOT}/lib/MeshLib")
    endif()
  endif()
else()
  if(MESHLIB_USE_VCPKG)
    # use OS-agnostic directory structure for vcpkg
    set(MR_BIN_DIR bin)
    set(MR_INCLUDE_DIR include/MeshLib)
    set(MR_MAIN_LIB_DIR lib/${MESHLIB_LIB_SUBDIR})
    set(MR_PY_LIB_DIR lib/${MESHLIB_LIB_SUBDIR}/meshlib)
    set(MR_CONFIG_DIR lib/cmake/MeshLib)
    set(MR_RESOURCES_DIR share/${MESHLIB_PROJECT_NAME})
    set(MR_FONTS_DIR share/${MESHLIB_PROJECT_NAME}/fonts)
    # set rpath manually for both executables and shared libraries
    # related issue: https://gitlab.kitware.com/cmake/cmake/-/issues/23727
    list(APPEND CMAKE_INSTALL_RPATH "$ORIGIN" "$ORIGIN/.." "$ORIGIN/../lib" "$ORIGIN/../lib/${MESHLIB_LIB_SUBDIR}")
  else()
    include(GNUInstallDirs)
    set(MR_BIN_DIR "${CMAKE_INSTALL_BINDIR}")
    set(MR_INCLUDE_DIR "${CMAKE_INSTALL_INCLUDEDIR}/MeshLib")
    set(MR_MAIN_LIB_DIR "${CMAKE_INSTALL_LIBDIR}/${MESHLIB_LIB_SUBDIR}")
    set(MR_PY_LIB_DIR "${CMAKE_INSTALL_LIBDIR}/${MESHLIB_LIB_SUBDIR}/meshlib")
    set(MR_CONFIG_DIR "${CMAKE_INSTALL_LIBDIR}/cmake/MeshLib")
    set(MR_RESOURCES_DIR "${CMAKE_INSTALL_DATADIR}/${MESHLIB_PROJECT_NAME}")
    set(MR_FONTS_DIR "${CMAKE_INSTALL_DATADIR}/${MESHLIB_PROJECT_NAME}/fonts")
  endif()
endif()

include(CMakeDependentOption)
cmake_dependent_option(MESHLIB_INSTALL_VCPKG_DEPENDENCIES "Install the vcpkg-built dependencies together with MeshLib" ON "MESHLIB_USE_VCPKG" OFF)
if(MESHLIB_INSTALL_VCPKG_DEPENDENCIES)
  set(VCPKG_TRIPLET_DIR "${VCPKG_INSTALLED_DIR}/${VCPKG_TARGET_TRIPLET}")
  # headers of private dependencies, not reachable from MeshLib's public headers
  set(VCPKG_PRIVATE_HEADERS
    opencascade xercesc openssl curl cpr
    gdcm[^/]* socketxx openjph openjpeg-[^/]*
    E57Format hpdf[^/]* tiff[^/]* tinyxml2\\.h tiny_?gltf[^/]* stb_[^/]*
  )
  list(JOIN VCPKG_PRIVATE_HEADERS "|" VCPKG_PRIVATE_HEADERS)
  install(
    DIRECTORY
      "$<$<PLATFORM_ID:Windows>:${VCPKG_TRIPLET_DIR}/bin>"
      "${VCPKG_TRIPLET_DIR}/include"
      "${VCPKG_TRIPLET_DIR}/lib"
      "${VCPKG_TRIPLET_DIR}/share"
    DESTINATION .
    PATTERN "pkgconfig" EXCLUDE
    PATTERN "__pycache__" EXCLUDE
    # OpenSSL looks for its modules only in the build-time vcpkg path
    PATTERN "ossl-modules" EXCLUDE
    REGEX "/${VCPKG_TARGET_TRIPLET}/include/(${VCPKG_PRIVATE_HEADERS})$" EXCLUDE
    # vcpkg bookkeeping
    PATTERN "vcpkg_abi_info.txt" EXCLUDE
    PATTERN "vcpkg.spdx.json" EXCLUDE
    PATTERN "vcpkg-spdx-resources.json" EXCLUDE
    REGEX "/share/[^/]+/usage$" EXCLUDE
    # the debug/ tree is not installed, so neither are the exported targets' Debug files referring to it
    REGEX "/share/.+-debug[.]cmake$" EXCLUDE
  )
endif()

# MRMesh library is always built
add_subdirectory(${PROJECT_SOURCE_DIR}/MRPch ./MRPch)
add_subdirectory(${PROJECT_SOURCE_DIR}/MRMesh ./MRMesh)

IF(MESHLIB_BUILD_EXTRA_IO_FORMATS)
  add_subdirectory(${PROJECT_SOURCE_DIR}/MRIOExtras ./MRIOExtras)
ENDIF()

IF(MESHLIB_BUILD_GENERATED_C_BINDINGS)
  option(MESHLIB_C_BINDINGS_UNITY_BUILD "Use unity build for C bindings" ON)
  add_subdirectory(${PROJECT_SOURCE_DIR}/MeshLibC2 ./MeshLibC2)
  add_subdirectory(${PROJECT_SOURCE_DIR}/MRTestC2 ./MRTestC2)

  # The Cuda is always enabled. Even if we don't want to actually build Cuda, we still need the stubs.
  add_subdirectory(${PROJECT_SOURCE_DIR}/MeshLibC2Cuda ./MeshLibC2Cuda)

  IF(MESHLIB_BUILD_JS_BINDINGS)
    IF(NOT MR_EMSCRIPTEN)
      message(FATAL_ERROR "MESHLIB_BUILD_JS_BINDINGS needs an Emscripten build (MR_EMSCRIPTEN=ON).")
    ENDIF()
    add_subdirectory(${PROJECT_SOURCE_DIR}/MeshLibJS ./MeshLibJS)
  ENDIF()
ELSEIF(MESHLIB_BUILD_JS_BINDINGS)
  message(FATAL_ERROR "MESHLIB_BUILD_JS_BINDINGS needs MESHLIB_BUILD_GENERATED_C_BINDINGS=ON.")
ENDIF()

IF(MESHLIB_BUILD_SYMBOLMESH)
  add_subdirectory(${PROJECT_SOURCE_DIR}/MRSymbolMesh ./MRSymbolMesh)
ENDIF()

IF(MESHLIB_BUILD_CAD)
  add_subdirectory(${PROJECT_SOURCE_DIR}/MRCad ./MRCad)
ENDIF()

IF(MESHLIB_BUILD_VOXELS)
  add_subdirectory(${PROJECT_SOURCE_DIR}/MRVoxels ./MRVoxels)
ENDIF()

IF(MESHLIB_BUILD_MRVIEWER)
  IF(MR_EMSCRIPTEN)
    include(EmscriptenHelpers)
    mr_emscripten_pack_directory("${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/assets" "/")
    IF(MR_EMSCRIPTEN_ASYNCIFY)
      mr_emscripten_set_async_func_list("${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/wasm_async_func_list.txt")
    ENDIF()
  ENDIF()

  include(ResourceHelpers)
  add_subdirectory(${PROJECT_SOURCE_DIR}/imgui ./imgui)
  add_subdirectory(${PROJECT_SOURCE_DIR}/MRViewer ./MRViewer)
  add_subdirectory(${PROJECT_SOURCE_DIR}/MRCommonPlugins ./MRCommonPlugins)

  IF(MESHLIB_BUILD_MESHVIEWER)
    add_subdirectory(${PROJECT_SOURCE_DIR}/MRViewerApp ./MRViewerApp)
  ENDIF()
ENDIF()

IF(NOT MR_EMSCRIPTEN)
  IF(MESHLIB_PYTHON_SUPPORT)
    add_subdirectory(${PROJECT_SOURCE_DIR}/MRPython ./MRPython)
    add_subdirectory(${PROJECT_SOURCE_DIR}/MREmbeddedPython ./MREmbeddedPython)

    IF(MESHLIB_BUILD_PYTHON_MODULES)
      # pure Python over mrmeshpy, which scripts/mrbind/generate.mk builds and copies it next to
      install(FILES ${PROJECT_SOURCE_DIR}/mrmeshnumpy/mrmeshnumpy.py ${PROJECT_SOURCE_DIR}/mrmeshnumpy/mrmeshnumpy.pyi DESTINATION "${MR_PY_LIB_DIR}")
      # the C++ side of `mrviewerpy`, which scripts/mrbind/generate.mk generates over its C bindings
      IF(MESHLIB_BUILD_MRVIEWER AND MESHLIB_BUILD_GENERATED_C_BINDINGS)
        add_subdirectory(${PROJECT_SOURCE_DIR}/MeshLibC2PythonViewer ./MeshLibC2PythonViewer)
      ENDIF()
    ENDIF()
  ENDIF()
ENDIF()

IF(NOT MR_EMSCRIPTEN)
  IF(MESHLIB_BUILD_MESHCONV)
    add_subdirectory(${PROJECT_SOURCE_DIR}/meshconv ./meshconv)
  ENDIF()
ENDIF()

IF(NOT MR_EMSCRIPTEN AND NOT APPLE)
  IF(MESHLIB_BUILD_MRCUDA)
    add_subdirectory(${PROJECT_SOURCE_DIR}/MRCuda ./MRCuda)
  ELSE()
    message(STATUS "MESHLIB_BUILD_MRCUDA is ${MESHLIB_BUILD_MRCUDA}")
  ENDIF()
ENDIF()

IF(MESHLIB_BUILD_MCP AND NOT MR_EMSCRIPTEN)
  add_subdirectory(${PROJECT_SOURCE_DIR}/MRMcp ./MRMcp)
  add_subdirectory(${PROJECT_SOURCE_DIR}/MRMCPGateway ./MRMCPGateway)
ENDIF()

IF(MESHLIB_BUILD_WASM_MODULE)
  add_subdirectory(${PROJECT_SOURCE_DIR}/MRWasmModule ./MRWasmModule)
ENDIF()

IF(BUILD_TESTING)
  enable_testing()
  add_subdirectory(${PROJECT_SOURCE_DIR}/MRTest ./MRTest)
  IF(MESHLIB_BUILD_MRCUDA)
    add_subdirectory(${PROJECT_SOURCE_DIR}/MRTestCuda ./MRTestCuda)
  ENDIF()
ENDIF()

include(CMakePackageConfigHelpers)
include(GNUInstallDirs)
configure_package_config_file(meshlib-config.cmake.in ${CMAKE_CURRENT_BINARY_DIR}/meshlib-config.cmake
  INSTALL_DESTINATION ${MR_CONFIG_DIR}
  PATH_VARS CMAKE_INSTALL_INCLUDEDIR CMAKE_INSTALL_LIBDIR MR_INCLUDE_DIR MR_MAIN_LIB_DIR MR_RESOURCES_DIR
)

write_basic_package_version_file(${CMAKE_CURRENT_BINARY_DIR}/meshlib-config-version.cmake
  VERSION ${MESHLIB_VERSION}
  COMPATIBILITY ExactVersion
)

install(
  FILES
    ${CMAKE_CURRENT_BINARY_DIR}/meshlib-config.cmake
    ${CMAKE_CURRENT_BINARY_DIR}/meshlib-config-version.cmake
  DESTINATION ${MR_CONFIG_DIR}
)

install(
  DIRECTORY cmake/Modules
  DESTINATION ${MR_CONFIG_DIR}
)

install(
  FILES ${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/licenses/THIRD-PARTY-NOTICES.txt
  DESTINATION ${MR_RESOURCES_DIR}
)

install(
  FILES ${CMAKE_CURRENT_BINARY_DIR}/MeshLib.spdx.json
  DESTINATION ${MR_RESOURCES_DIR}
  OPTIONAL
)

IF(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  set(CPACK_GENERATOR "DRAGNDROP")
  include(CPack)
ENDIF()

# vim: ts=2:sw=2
