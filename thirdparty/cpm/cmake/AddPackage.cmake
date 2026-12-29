# Adds a package and links `<CPM_SOURCE_CACHE>/<package>/current` to its sources.
#
# CPM takes any directory in its source cache for a complete package, even after a failed or interrupted download.
# The link is created only after a success, so the directories it doesn't point to are removed first.
macro(meshlib_add_package name)
  string(TOLOWER "${name}" _package_dir)
  set(_package_dir "${CPM_SOURCE_CACHE}/${_package_dir}")
  get_filename_component(_current "${_package_dir}/current" REALPATH)
  file(GLOB _versions LIST_DIRECTORIES true "${_package_dir}/*")
  foreach(_version IN LISTS _versions)
    get_filename_component(_real_version "${_version}" REALPATH)
    if(IS_DIRECTORY "${_version}" AND NOT _real_version STREQUAL _current)
      file(REMOVE_RECURSE "${_version}")
    endif()
  endforeach()

  CPMAddPackage(NAME ${name} ${MESHLIB_PACKAGE_${name}} ${ARGN})

  get_filename_component(_version "${${name}_SOURCE_DIR}" NAME)
  file(CREATE_LINK "${_version}" "${_package_dir}/current" SYMBOLIC)
endmacro()
