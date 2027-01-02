include(CMakeFindDependencyMacro)

if(NOT EMSCRIPTEN)
  find_dependency(fastmcpp)
endif()

include("${CMAKE_CURRENT_LIST_DIR}/MRMcpTargets.cmake")
