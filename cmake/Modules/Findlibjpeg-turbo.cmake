# https://cmake.org/cmake/help/latest/manual/cmake-developer.7.html#a-sample-find-module

find_package(libjpeg-turbo CONFIG QUIET)
if(TARGET libjpeg-turbo::turbojpeg OR TARGET libjpeg-turbo::turbojpeg-static)
  if(NOT TARGET libjpeg-turbo::turbojpeg)
    add_library(libjpeg-turbo::turbojpeg INTERFACE IMPORTED)
    set_target_properties(libjpeg-turbo::turbojpeg PROPERTIES
      INTERFACE_LINK_LIBRARIES libjpeg-turbo::turbojpeg-static
    )
  endif()
  include(FindPackageHandleStandardArgs)
  find_package_handle_standard_args(libjpeg-turbo CONFIG_MODE)
  return()
endif()

find_package(PkgConfig QUIET)
if(PkgConfig_FOUND)
  pkg_check_modules(PC_libjpeg_turbo QUIET libturbojpeg)
endif()

find_path(libjpeg-turbo_INCLUDE_DIR
  NAMES turbojpeg.h
  HINTS ${PC_libjpeg_turbo_INCLUDE_DIRS}
)
find_library(libjpeg-turbo_LIBRARY
  NAMES turbojpeg turbojpeg-static
  HINTS ${PC_libjpeg_turbo_LIBRARY_DIRS}
)
set(libjpeg-turbo_VERSION "${PC_libjpeg_turbo_VERSION}")

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(libjpeg-turbo
  REQUIRED_VARS libjpeg-turbo_INCLUDE_DIR libjpeg-turbo_LIBRARY
  VERSION_VAR libjpeg-turbo_VERSION
)
mark_as_advanced(
  libjpeg-turbo_INCLUDE_DIR
  libjpeg-turbo_LIBRARY
)

if(libjpeg-turbo_FOUND AND NOT TARGET libjpeg-turbo::turbojpeg)
  add_library(libjpeg-turbo::turbojpeg UNKNOWN IMPORTED)
  set_target_properties(libjpeg-turbo::turbojpeg PROPERTIES
    INTERFACE_INCLUDE_DIRECTORIES "${libjpeg-turbo_INCLUDE_DIR}"
    IMPORTED_LOCATION "${libjpeg-turbo_LIBRARY}"
  )
endif()
