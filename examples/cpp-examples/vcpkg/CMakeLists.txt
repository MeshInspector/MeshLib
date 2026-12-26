# Standalone consumer of the overlay port scripts/vcpkg/ports/meshlib, which vcpkg-configuration.json points at:
#   cmake -S examples/cpp-examples/vcpkg -B build -G Ninja -DCMAKE_BUILD_TYPE=Debug -DCMAKE_TOOLCHAIN_FILE=<vcpkg>/scripts/buildsystems/vcpkg.cmake
cmake_minimum_required(VERSION 3.18 FATAL_ERROR)

project(MeshLibVcpkgTest CXX)

find_package(MeshLib 3.2.0 CONFIG REQUIRED)

add_executable(MeshLibVcpkgTest main.cpp)
target_compile_features(MeshLibVcpkgTest PRIVATE cxx_std_20)
target_link_libraries(MeshLibVcpkgTest PRIVATE MeshLib::MRMesh)
