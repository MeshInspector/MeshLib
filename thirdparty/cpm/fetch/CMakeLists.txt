cmake_minimum_required(VERSION 3.18 FATAL_ERROR)

# Materializes dependency sources without building them.
# scripts/mrbind/generate.mk uses this to parse MeshLib headers against raw dependency sources
# on platforms that never run scripts/build_cpm_thirdparty.sh.
#
# project(... NONE) skips compiler detection, so this configures with no toolchain file even
# when the caller is targeting Emscripten.
project(MeshLib_thirdparty_fetch NONE)

include(${CMAKE_CURRENT_LIST_DIR}/../cmake/CPM.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/../package-lock.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/../cmake/AddPackage.cmake)

foreach(pkg IN LISTS MESHLIB_FETCH_PACKAGES)
  meshlib_add_package(${pkg} DOWNLOAD_ONLY YES)
endforeach()
