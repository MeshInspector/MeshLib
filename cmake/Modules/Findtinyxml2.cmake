# https://cmake.org/cmake/help/latest/manual/cmake-developer.7.html#a-sample-find-module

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
  HINTS ${PC_tinyxml2_INCLUDE_DIRS}
)
find_library(tinyxml2_LIBRARY
  NAMES tinyxml2
  HINTS ${PC_tinyxml2_LIBRARY_DIRS}
)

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
  tinyxml2_LIBRARY
)

if(tinyxml2_FOUND AND NOT TARGET tinyxml2::tinyxml2)
  add_library(tinyxml2::tinyxml2 UNKNOWN IMPORTED)
  set_target_properties(tinyxml2::tinyxml2 PROPERTIES
    INTERFACE_INCLUDE_DIRECTORIES "${tinyxml2_INCLUDE_DIR}"
    IMPORTED_LOCATION "${tinyxml2_LIBRARY}"
  )
endif()
