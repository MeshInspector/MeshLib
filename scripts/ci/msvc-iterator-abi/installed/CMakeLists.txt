cmake_minimum_required(VERSION 3.22)
project(MeshLibInstalledIteratorAbi LANGUAGES CXX)

if(NOT MSVC)
  message(FATAL_ERROR "This test requires an MSVC-compatible compiler and the Microsoft STL.")
endif()

# An invalid MeshLib_DIR must not silently select a different installation.
if(NOT IS_ABSOLUTE "${MeshLib_DIR}" OR NOT EXISTS "${MeshLib_DIR}/meshlib-config.cmake")
  message(FATAL_ERROR "Set MeshLib_DIR to the absolute directory containing meshlib-config.cmake (got '${MeshLib_DIR}')")
endif()
file(REAL_PATH "${MeshLib_DIR}/meshlib-config.cmake" expected_config)
find_package(MeshLib CONFIG REQUIRED CONFIGS meshlib-config.cmake NO_DEFAULT_PATH)
file(REAL_PATH "${MeshLib_CONFIG}" loaded_config)
if(NOT loaded_config STREQUAL expected_config)
  message(FATAL_ERROR "Expected ${expected_config}, found ${loaded_config}")
endif()

# Do not let CMake substitute a Release DLL for a missing Debug installation.
set_target_properties(MeshLib::MRMesh PROPERTIES
  MAP_IMPORTED_CONFIG_DEBUG Debug
  MAP_IMPORTED_CONFIG_RELEASE Release)

enable_testing()
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Get the ABI policy exclusively from the installation.
set(probe ../../test_msvc_iterator_abi.cpp)
foreach(order header_first stl_first)
  add_library(${order} OBJECT ${probe})
  target_link_libraries(${order} PRIVATE MeshLib::MRMesh)
  target_compile_definitions(${order} PRIVATE EXPECTED_LEVEL=$<IF:$<CONFIG:Debug>,2,0>)
endforeach()
target_compile_definitions(stl_first PRIVATE STL_FIRST)

add_executable(cube main.cpp)
add_dependencies(cube header_first stl_first)
target_link_libraries(cube PRIVATE MeshLib::MRMesh)
add_test(NAME installed_cube COMMAND cube)
set_tests_properties(installed_cube PROPERTIES
  ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:$<TARGET_FILE_DIR:MeshLib::MRMesh>")

# A missing include or an unrelated compiler error must not count as rejection.
function(check_rejected name)
  add_library(${name} OBJECT EXCLUDE_FROM_ALL ${probe})
  target_link_libraries(${name} PRIVATE MeshLib::MRMesh)
  target_compile_definitions(${name} PRIVATE MR_TEST_EXPECT_MISMATCH ${ARGN})
  add_test(NAME ${name} COMMAND "${CMAKE_COMMAND}" --build "${CMAKE_BINARY_DIR}"
    --config Debug --target ${name} CONFIGURATIONS Debug)
  set_tests_properties(${name} PROPERTIES
    RUN_SERIAL TRUE
    PASS_REGULAR_EXPRESSION "(C1189|error:)[^\r\n]*does not match the value expected for this configuration")
endfunction()

check_rejected(reject_stl _ITERATOR_DEBUG_LEVEL=0)
check_rejected(reject_meshlib MR_ITERATOR_DEBUG_LEVEL=0)
check_rejected(reject_both _ITERATOR_DEBUG_LEVEL=0 MR_ITERATOR_DEBUG_LEVEL=0)
