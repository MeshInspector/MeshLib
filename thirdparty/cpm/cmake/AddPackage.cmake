get_filename_component(MESHLIB_THIRDPARTY_SOURCES_DIR "${CMAKE_CURRENT_LIST_DIR}/../../../thirdparty_sources" ABSOLUTE)

# Adds a package and links `thirdparty_sources/<package>/current` to its sources, wherever CPM_SOURCE_CACHE is.
#
# CPM takes any directory in its source cache for a complete package, even after a failed or interrupted download,
# so a `.done` file marks the complete ones. The cache can be shared with other projects: the custom key keeps their
# directories apart from ours, so that only ours are removed.
macro(meshlib_add_package name)
  string(TOLOWER "${name}" _package)
  string(SHA1 _key "${MESHLIB_PACKAGE_${name}}")
  set(_sources "${CPM_SOURCE_CACHE}/${_package}/${_key}")

  file(LOCK "${_sources}.lock")
  if(NOT EXISTS "${_sources}" OR NOT EXISTS "${_sources}.done")
    file(REMOVE_RECURSE "${_sources}" "${_sources}.done")
  endif()
  CPMAddPackage(NAME ${name} ${MESHLIB_PACKAGE_${name}} CUSTOM_CACHE_KEY ${_key} ${ARGN})
  file(TOUCH "${_sources}.done")
  file(LOCK "${_sources}.lock" RELEASE)

  file(MAKE_DIRECTORY "${MESHLIB_THIRDPARTY_SOURCES_DIR}/${_package}")
  file(CREATE_LINK "${${name}_SOURCE_DIR}" "${MESHLIB_THIRDPARTY_SOURCES_DIR}/${_package}/current" SYMBOLIC)
endmacro()
