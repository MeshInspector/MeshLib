# https://cmake.org/cmake/help/latest/manual/cmake-developer.7.html#a-sample-find-module
#
# Provides the imported target tinyxml2::tinyxml2.

# the package's own CMake config, if any (vcpkg, MeshLib's thirdparty build, recent distributions)
find_package(tinyxml2 CONFIG QUIET)
if(TARGET tinyxml2::tinyxml2)
  include(FindPackageHandleStandardArgs)
  find_package_handle_standard_args(tinyxml2 CONFIG_MODE)
  return()
endif()

find_package(PkgConfig QUIET)
if(PkgConfig_FOUND)
  pkg_check_modules(PC_tinyxml2 QUIET tinyxml2)
endif()

find_path(tinyxml2_INCLUDE_DIR
  NAMES tinyxml2.h
  HINTS
    ${PC_tinyxml2_INCLUDE_DIRS}
    # within MeshLib's own build
    ${MESHLIB_THIRDPARTY_ROOT_DIR}/include
    # from an installed MeshLib, where meshlib-config.cmake defines this before find_dependency
    ${MESHLIB_THIRDPARTY_INCLUDE_DIR}
)
find_library(tinyxml2_LIBRARY_RELEASE
  NAMES tinyxml2
  HINTS
    ${PC_tinyxml2_LIBRARY_DIRS}
    ${MESHLIB_THIRDPARTY_ROOT_DIR}/lib
    ${MESHLIB_THIRDPARTY_LIB_DIR}
)
find_library(tinyxml2_LIBRARY_DEBUG
  NAMES tinyxml2d
  HINTS
    ${PC_tinyxml2_LIBRARY_DIRS}
    ${MESHLIB_THIRDPARTY_ROOT_DIR}/lib
    ${MESHLIB_THIRDPARTY_LIB_DIR}
)
include(SelectLibraryConfigurations)
select_library_configurations(tinyxml2)

if(tinyxml2_INCLUDE_DIR)
  file(READ "${tinyxml2_INCLUDE_DIR}/tinyxml2.h" tinyxml2_VERSION_FILE)
  string(REGEX MATCH "TIXML2_MAJOR_VERSION = ([0-9]+)" _ "${tinyxml2_VERSION_FILE}")
  set(tinyxml2_VERSION_MAJOR "${CMAKE_MATCH_1}")
  string(REGEX MATCH "TIXML2_MINOR_VERSION = ([0-9]+)" _ "${tinyxml2_VERSION_FILE}")
  set(tinyxml2_VERSION_MINOR "${CMAKE_MATCH_1}")
  string(REGEX MATCH "TIXML2_PATCH_VERSION = ([0-9]+)" _ "${tinyxml2_VERSION_FILE}")
  set(tinyxml2_VERSION_PATCH "${CMAKE_MATCH_1}")
  set(tinyxml2_VERSION "${tinyxml2_VERSION_MAJOR}.${tinyxml2_VERSION_MINOR}.${tinyxml2_VERSION_PATCH}")
endif()

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(tinyxml2
  REQUIRED_VARS tinyxml2_INCLUDE_DIR tinyxml2_LIBRARY
  VERSION_VAR tinyxml2_VERSION
)
mark_as_advanced(
  tinyxml2_INCLUDE_DIR
  tinyxml2_LIBRARY_RELEASE
  tinyxml2_LIBRARY_DEBUG
)

if(tinyxml2_FOUND AND NOT TARGET tinyxml2::tinyxml2)
  add_library(tinyxml2::tinyxml2 UNKNOWN IMPORTED)
  set_target_properties(tinyxml2::tinyxml2 PROPERTIES
    INTERFACE_INCLUDE_DIRECTORIES "${tinyxml2_INCLUDE_DIR}"
  )
  if(tinyxml2_LIBRARY_RELEASE)
    set_property(TARGET tinyxml2::tinyxml2 APPEND PROPERTY IMPORTED_CONFIGURATIONS RELEASE)
    set_target_properties(tinyxml2::tinyxml2 PROPERTIES IMPORTED_LOCATION_RELEASE "${tinyxml2_LIBRARY_RELEASE}")
  endif()
  if(tinyxml2_LIBRARY_DEBUG)
    set_property(TARGET tinyxml2::tinyxml2 APPEND PROPERTY IMPORTED_CONFIGURATIONS DEBUG)
    set_target_properties(tinyxml2::tinyxml2 PROPERTIES IMPORTED_LOCATION_DEBUG "${tinyxml2_LIBRARY_DEBUG}")
  endif()
  if(NOT tinyxml2_LIBRARY_RELEASE)
    set_target_properties(tinyxml2::tinyxml2 PROPERTIES IMPORTED_LOCATION "${tinyxml2_LIBRARY_DEBUG}")
  else()
    set_target_properties(tinyxml2::tinyxml2 PROPERTIES IMPORTED_LOCATION "${tinyxml2_LIBRARY_RELEASE}")
  endif()
endif()
