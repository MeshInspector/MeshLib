include(CMakeFindDependencyMacro)

# static builds require to find private dependencies
if(EMSCRIPTEN)
  find_dependency(OpenCTM)
  find_dependency(draco)
  find_dependency(LAZPERF)
  find_dependency(Freetype)
  find_dependency(tinyxml2)
  find_dependency(libjpeg-turbo)
endif()

include("${CMAKE_CURRENT_LIST_DIR}/MRIOExtrasTargets.cmake")
