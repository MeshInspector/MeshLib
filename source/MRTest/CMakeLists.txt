project(MRTest CXX)

file(GLOB SOURCES "*.cpp")
include(Mimalloc)
# malloc is not mimalloc
IF((EMSCRIPTEN AND NOT MR_EMSCRIPTEN_MIMALLOC) OR (NOT EMSCRIPTEN AND MRMESH_NO_MIMALLOC AND NOT (APPLE AND MESHLIB_USE_HOMEBREW)))
  list(FILTER SOURCES EXCLUDE REGEX "MRMimallocRedirectTests\.cpp$")
ENDIF()

add_executable(${PROJECT_NAME} ${SOURCES})

find_package(GTest REQUIRED)
IF(NOT EMSCRIPTEN)
  find_package(cpr REQUIRED)
  target_link_libraries(${PROJECT_NAME}
    PRIVATE
      MRIOExtras
      MRViewer
      MRSymbolMesh
      cpr::cpr
      GTest::gtest
      ${CMAKE_DL_LIBS}
  )
ELSE()
  set(CMAKE_EXECUTABLE_SUFFIX ".html")
  set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} --emrun")
  target_link_libraries(${PROJECT_NAME}
    PRIVATE
      -Wl,--whole-archive
      MRViewer
      -Wl,--no-whole-archive
      MRSymbolMesh
      GTest::gtest
      ${CMAKE_DL_LIBS}
  )
ENDIF()

mr_enable_mimalloc(${PROJECT_NAME})

add_test(
  NAME ${PROJECT_NAME}
  COMMAND ${PROJECT_NAME}
)

IF(MESHLIB_BUILD_VOXELS)
  target_link_libraries(${PROJECT_NAME} PRIVATE MRVoxels)
ELSE()
  target_compile_definitions(${PROJECT_NAME} PRIVATE MESHLIB_NO_VOXELS)
ENDIF()

IF(MESHLIB_BUILD_CAD)
  target_link_libraries(${PROJECT_NAME} PRIVATE MRCad)
  # the CAD tests build their shapes with OpenCASCADE
  find_package(OpenCASCADE REQUIRED COMPONENTS FoundationClasses ModelingData ModelingAlgorithms)
  target_include_directories(${PROJECT_NAME} BEFORE PRIVATE ${OpenCASCADE_INCLUDE_DIR})
  target_link_directories(${PROJECT_NAME} BEFORE PRIVATE ${OpenCASCADE_LIBRARY_DIR})
  set(MRTEST_OCCT_LIBRARIES TKernel TKMath TKG3d TKBRep TKTopAlgo)
  foreach(LIBRARY_NAME ${OpenCASCADE_LIBRARIES})
    IF(${LIBRARY_NAME} IN_LIST MRTEST_OCCT_LIBRARIES)
      target_link_libraries(${PROJECT_NAME} PRIVATE ${LIBRARY_NAME})
    ENDIF()
  endforeach()
ELSE()
  target_compile_definitions(${PROJECT_NAME} PRIVATE MESHLIB_NO_CAD)
ENDIF()

IF(MESHLIB_PYTHON_SUPPORT)
  target_link_libraries(${PROJECT_NAME} PRIVATE
    MREmbeddedPython
    MRPython
  )
  IF(NOT WIN32)
    target_link_libraries(${PROJECT_NAME} PRIVATE Python::Python)
  ENDIF()
ELSE()
  target_compile_definitions(${PROJECT_NAME} PRIVATE MESHLIB_NO_PYTHON)
ENDIF()

IF(MR_PCH)
  target_precompile_headers(${PROJECT_NAME} REUSE_FROM MRPch)
ENDIF()
