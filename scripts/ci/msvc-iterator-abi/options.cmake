# Included by the parent project and loaded with cmake -C for the standalone build.
set(MESHLIB_USE_DEFAULT_MSVC_ITERATOR_DEBUG_LEVEL ON CACHE BOOL "")
set(MESHLIB_PYTHON_SUPPORT OFF CACHE BOOL "")
set(BUILD_TESTING OFF CACHE BOOL "")
foreach(component EXTRA_IO_FORMATS GENERATED_C_BINDINGS MCP MESHCONV MESHVIEWER
                  MRCUDA MRVIEWER PYTHON_MODULES SYMBOLMESH VOXELS)
  set(MESHLIB_BUILD_${component} OFF CACHE BOOL "")
endforeach()

# Use the triplet's dependencies directly, including its Debug DLLs.
set(MESHLIB_INSTALL_VCPKG_DEPENDENCIES OFF CACHE BOOL "")
set(CMAKE_INSTALL_INCLUDEDIR include CACHE STRING "")
set(CMAKE_INSTALL_LIBDIR lib CACHE STRING "")
