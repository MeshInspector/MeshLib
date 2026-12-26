project(MRMesh CXX)

file(GLOB SOURCES "*.cpp")
file(GLOB HEADERS "*.h" "*.hpp")
# MRPchCreate.cpp only drives the MSVC/MSBuild precompiled header; CMake generates its own.
list(REMOVE_ITEM SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/MRPchCreate.cpp")

add_library(${PROJECT_NAME} SHARED ${SOURCES} ${HEADERS})

IF(MESHLIB_USE_DEFAULT_MSVC_ITERATOR_DEBUG_LEVEL)
  # Parent projects using add_subdirectory() do not inherit our directory definitions.
  # Installed consumers get the same policy from config_msvc_abi.h instead.
  target_compile_definitions(${PROJECT_NAME} INTERFACE
    $<BUILD_INTERFACE:MR_USE_DEFAULT_MSVC_ITERATOR_DEBUG_LEVEL=1>)
ENDIF()

# SLP vectorization makes sumMinValue slower: https://github.com/llvm/llvm-project/issues/253696
IF(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  IF(MSVC)
    set(MR_NO_SLP_OPTION "/clang:-fno-slp-vectorize")
  ELSE()
    set(MR_NO_SLP_OPTION "-fno-slp-vectorize")
  ENDIF()
  set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/MRQuadraticFormSumMinValue.cpp" PROPERTIES
    COMPILE_OPTIONS "${MR_NO_SLP_OPTION}"
  )
ENDIF()

include(Mimalloc)
configure_file(${CMAKE_CURRENT_SOURCE_DIR}/config_cmake.h.in ${CMAKE_CURRENT_SOURCE_DIR}/config_cmake.h)

IF(MSVC)
  # Debug and Release install the same ABI policy header.
  set(MR_USE_DEFAULT_MSVC_ITERATOR_DEBUG_LEVEL ${MESHLIB_USE_DEFAULT_MSVC_ITERATOR_DEBUG_LEVEL})
  configure_file(${CMAKE_CURRENT_SOURCE_DIR}/config_msvc_abi.h.in ${CMAKE_CURRENT_BINARY_DIR}/config_msvc_abi.h)
ENDIF()

# Emscripten's Boost package doesn't contain CMake config files
IF(EMSCRIPTEN)
  IF(POLICY CMP0167)
    cmake_policy(SET CMP0167 OLD)
  ENDIF()
  find_package(Boost 1.73 REQUIRED)
ELSE()
  find_package(Boost 1.73 CONFIG COMPONENTS headers REQUIRED)
ENDIF()
find_package(Eigen3 REQUIRED)
find_package(fmt 8 REQUIRED)
find_package(JsonCpp REQUIRED)
find_package(phmap 2.0 REQUIRED)
find_package(spdlog 1.9 REQUIRED)
find_package(TBB 2020.1 COMPONENTS tbb REQUIRED)
find_package(tl-expected REQUIRED)
find_package(zlib-ng CONFIG REQUIRED)

target_link_libraries(${PROJECT_NAME}
  PUBLIC
    Boost::headers
    Eigen3::Eigen
    fmt::fmt
    JsonCpp::JsonCpp
    phmap::phmap
    spdlog::spdlog
    TBB::tbb
    tl::expected
  PRIVATE
    ${CMAKE_DL_LIBS}
    zlib-ng::zlib
)
target_include_directories(${PROJECT_NAME} INTERFACE $<INSTALL_INTERFACE:${MR_INCLUDE_DIR}>)

# libzip on Emscripten is unable to resolve its dependencies by itself
IF(EMSCRIPTEN)
  find_package(MbedTLS 1.0 REQUIRED)
ENDIF()
find_package(ZLIB REQUIRED)
target_link_libraries(${PROJECT_NAME} PRIVATE ZLIB::ZLIB)
# libzip prior to version 1.11.4 has incorrect CMake config that requires
# libzip tools to be installed; trying to use it causes a configuration error.
find_package(libzip 1.11.4 CONFIG QUIET)
if(NOT libzip_FOUND)
  # fallback to pkg-config for older versions
  find_package(PkgConfig REQUIRED)
  pkg_check_modules(libzip REQUIRED IMPORTED_TARGET libzip)
  add_library(libzip::zip ALIAS PkgConfig::libzip)
endif()
target_link_libraries(${PROJECT_NAME} PRIVATE libzip::zip)

# MR::Allocator, see MRAllocator.h
IF(MRMESH_NO_MIMALLOC)
  # also for code built against installed MeshLib, which does not see config_cmake.h
  target_compile_definitions(${PROJECT_NAME} PUBLIC MRMESH_NO_MIMALLOC=1)
ELSE()
  mr_find_mimalloc()
  target_link_libraries(${PROJECT_NAME} PUBLIC mimalloc)
ENDIF()

IF(APPLE)
  # for Boost.Stacktrace
  target_compile_definitions(${PROJECT_NAME} PUBLIC _GNU_SOURCE)

  find_library(COCOA_LIBRARY Cocoa ONLY)
  target_link_libraries(${PROJECT_NAME} PRIVATE ${COCOA_LIBRARY})
ENDIF()

if(HAVE_STD_STACKTRACE AND NOT MSVC)
  target_link_libraries(${PROJECT_NAME} PUBLIC stdc++exp)
endif()

IF(EMSCRIPTEN)
  target_compile_definitions(${PROJECT_NAME} PUBLIC
    EIGEN_STACK_ALLOCATION_LIMIT=0
  )
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -s USE_BOOST_HEADERS=1")
ENDIF()

IF(MR_PCH)
  IF(MSVC AND MR_PCH_USE_EXTRA_HEADERS)
    # MRMesh exports MRMESH_API, so it cannot reuse the shared (dllimport) PCH once that PCH
    # contains MeshLib headers; it builds its own from MRPch.h in its (dllexport) context.
    # MESHLIB_NO_VIEWER drops the viewer/imgui section of MRPch.h, which MRMesh (a lower layer)
    # neither needs nor has on its include path. See cmake/Modules/ConfigurePch.cmake.
    # Without the extra headers the shared PCH holds no MeshLib headers, so MRMesh just reuses it.
    target_compile_definitions(${PROJECT_NAME} PRIVATE MESHLIB_NO_VIEWER)
    target_precompile_headers(${PROJECT_NAME} PRIVATE
      "$<$<COMPILE_LANGUAGE:CXX>:${CMAKE_CURRENT_SOURCE_DIR}/../MRPch/MRPch.h>")
  ELSE()
    target_precompile_headers(${PROJECT_NAME} REUSE_FROM MRPch)
  ENDIF()
ENDIF()

install(
  FILES ${HEADERS} "config_cmake.h"
  DESTINATION "${MR_INCLUDE_DIR}/${PROJECT_NAME}"
)
IF(MSVC)
  install(
    FILES ${CMAKE_CURRENT_BINARY_DIR}/config_msvc_abi.h
    DESTINATION "${MR_INCLUDE_DIR}/${PROJECT_NAME}"
  )
ENDIF()

install(
  TARGETS ${PROJECT_NAME}
  EXPORT ${PROJECT_NAME}
  LIBRARY DESTINATION "${MR_MAIN_LIB_DIR}"
  ARCHIVE DESTINATION "${MR_MAIN_LIB_DIR}"
  RUNTIME DESTINATION "${MR_BIN_DIR}"
)
install(
  EXPORT ${PROJECT_NAME}
  FILE ${PROJECT_NAME}Targets.cmake
  NAMESPACE MeshLib::
  DESTINATION ${MR_CONFIG_DIR}
)

include(CMakePackageConfigHelpers)
configure_package_config_file(
  ${PROJECT_NAME}Config.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/${PROJECT_NAME}Config.cmake
  INSTALL_DESTINATION ${MR_CONFIG_DIR}
  PATH_VARS MR_MAIN_LIB_DIR
)
install(
  FILES ${CMAKE_CURRENT_BINARY_DIR}/${PROJECT_NAME}Config.cmake
  DESTINATION ${MR_CONFIG_DIR}
)
