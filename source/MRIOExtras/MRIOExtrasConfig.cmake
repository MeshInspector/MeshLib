include(CMakeFindDependencyMacro)

# static builds require to find private dependencies
if(EMSCRIPTEN)
  find_dependency(OpenCTM)
  find_dependency(draco)
  find_dependency(LAZPERF)
  find_dependency(Freetype)
  # linked by target only if their configs were found at build time
  find_package(tinyxml2 CONFIG QUIET)
  find_package(libjpeg-turbo CONFIG QUIET)
endif()

include("${CMAKE_CURRENT_LIST_DIR}/MRIOExtrasTargets.cmake")
