include(CMakeFindDependencyMacro)

# static builds require to find private dependencies
if(EMSCRIPTEN)
  find_dependency(OpenCTM)
  find_dependency(draco)
  find_dependency(LAZPERF)
  find_dependency(Threads) # plutovg 1.3.1's config does not find it
  find_dependency(lunasvg)
endif()

include("${CMAKE_CURRENT_LIST_DIR}/MRIOExtrasTargets.cmake")
