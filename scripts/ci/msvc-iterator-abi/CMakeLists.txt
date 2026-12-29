cmake_minimum_required(VERSION 3.27)
project(MsvcIteratorAbiTest CXX)

if(DEFINED MeshLib_DIR)
  find_package(MeshLib CONFIG REQUIRED)
  link_libraries(MeshLib::MRMesh)
else()
  set(MESHLIB_USE_DEFAULT_MSVC_ITERATOR_DEBUG_LEVEL ON)
  set(MESHLIB_INSTALL_VCPKG_DEPENDENCIES OFF)
  set(BUILD_TESTING OFF)
  foreach(component EXTRA_IO_FORMATS MCP MESHCONV MESHVIEWER MRCUDA MRVIEWER SYMBOLMESH VOXELS)
    set(MESHLIB_BUILD_${component} OFF)
  endforeach()
  include(GNUInstallDirs) # meshlib-config.cmake.in needs CMAKE_INSTALL_*DIR
  add_subdirectory(../../.. MeshLib)
  include_directories(../../../source)
  link_libraries(MRMesh)
endif()

set(CMAKE_CXX_STANDARD 20)
add_compile_definitions(EXPECTED_LEVEL=$<IF:$<CONFIG:Debug>,2,0>)
enable_testing()

foreach(test header_first stl_first)
  add_executable(${test} main.cpp)
  add_test(NAME ${test} COMMAND ${test})
  set_tests_properties(${test} PROPERTIES
    ENVIRONMENT_MODIFICATION "$<LIST:TRANSFORM,$<TARGET_RUNTIME_DLL_DIRS:${test}>,PREPEND,PATH=path_list_prepend:>")
endforeach()
target_compile_definitions(stl_first PRIVATE STL_FIRST)

set(wrong_level $<IF:$<CONFIG:Debug>,0,2>)
add_library(forced_level OBJECT EXCLUDE_FROM_ALL main.cpp)
target_compile_definitions(forced_level PRIVATE _ITERATOR_DEBUG_LEVEL=${wrong_level} MR_ITERATOR_DEBUG_LEVEL=${wrong_level})
add_test(NAME forced_level_is_rejected
  COMMAND ${CMAKE_COMMAND} --build ${CMAKE_BINARY_DIR} --config $<CONFIG> --target forced_level)
set_tests_properties(forced_level_is_rejected PROPERTIES
  PASS_REGULAR_EXPRESSION "_ITERATOR_DEBUG_LEVEL is inconsistent with MeshLib")
