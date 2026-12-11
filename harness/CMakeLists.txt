# MRMesh built from a MeshLib checkout (everything else off, as a subproject) + dec
#   cmake -S harness -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DMESHLIB_SOURCE=<checkout> [-DVCPKG_ROOT=<vcpkg> on Windows]
cmake_minimum_required(VERSION 3.18 FATAL_ERROR)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(MESHLIB_SOURCE "" CACHE PATH "MeshLib checkout")
# what MeshLib's top-level CMakeLists.txt does before project(): the vcpkg toolchain and triplet on Windows
list(APPEND CMAKE_MODULE_PATH "${MESHLIB_SOURCE}/cmake/Modules")
include(DefaultOptions)
include(ConfigureVcpkg)
project(dec CXX)
# MeshLib applies these in its own directory only, after its project(): dec needs the Emscripten link flags and the prebuilt third-party headers too
if(EMSCRIPTEN)
  include(ConfigureEmscripten)
endif()
if(MESHLIB_THIRDPARTY_ROOT_DIR AND EXISTS "${MESHLIB_THIRDPARTY_ROOT_DIR}/include")
  include_directories("${MESHLIB_THIRDPARTY_ROOT_DIR}/include")
  link_directories("${MESHLIB_THIRDPARTY_ROOT_DIR}/lib")
endif()

foreach(opt PYTHON_SUPPORT BUILD_MRVIEWER BUILD_MESHVIEWER BUILD_PYTHON_MODULES BUILD_MESHCONV BUILD_SYMBOLMESH
            BUILD_VOXELS BUILD_EXTRA_IO_FORMATS BUILD_MCP BUILD_MRCUDA)
  set(MESHLIB_${opt} OFF)
endforeach()
set(BUILD_TESTING OFF)
include(GNUInstallDirs)
add_subdirectory("${MESHLIB_SOURCE}" meshlib EXCLUDE_FROM_ALL)

add_executable(dec dec.cpp)
target_include_directories(dec PRIVATE "${MESHLIB_SOURCE}/source")
target_link_libraries(dec PRIVATE MRMesh)
# next to MRMesh.dll, which MeshLib puts into <build>/bin
set_target_properties(dec PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
if(MSVC)
  set_target_properties(dec PROPERTIES CXX_STANDARD 23)
  target_compile_options(dec PRIVATE /bigobj /utf-8 /Zc:preprocessor /permissive-)
endif()
file(READ "${MESHLIB_SOURCE}/source/MRMesh/MRMeshDecimate.h" DECH)
string(FIND "${DECH}" "DecimatePartsMode" POS)
if(NOT POS EQUAL -1)
  target_compile_definitions(dec PRIVATE HAS_PARTS_MODE)
endif()
