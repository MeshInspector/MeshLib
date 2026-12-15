# MRMesh is a shared library in every build
vcpkg_check_linkage(ONLY_DYNAMIC_LIBRARY)

vcpkg_from_github(
    OUT_SOURCE_PATH SOURCE_PATH
    REPO MeshInspector/MeshLib
    REF 5cfb1af970e8c5782f0c428e055937a76e5a81ac
    SHA512 6d8876f61492539450f2ec23a5e5eafeea521a9287de2365ab99c8c450022176512dc5b0125e53019088664aca7979986b4c576988747c395c71206a70aac5f9
    HEAD_REF master
    PATCHES
        # MeshLib's CMake forces _ITERATOR_DEBUG_LEVEL=0, which in Debug differs from the dependencies built for a standard triplet
        triplet-iterator-debug-level.patch
)

# MeshLib takes the version of its CMake package from the environment
set(ENV{MR_VERSION} 3.2.0)

# Only MRMesh is built. Its precompiled header stays on, as in every Windows build of MeshLib;
# it includes gtest/gtest.h, hence the gtest dependency.
vcpkg_cmake_configure(
    SOURCE_PATH "${SOURCE_PATH}"
    # MRMesh/config_cmake.h is configured into the source tree
    DISABLE_PARALLEL_CONFIGURE
    OPTIONS
        -DMESHLIB_USE_VCPKG=ON
        -DMESHLIB_INSTALL_VCPKG_DEPENDENCIES=OFF
        -DMESHLIB_WARNINGS_AS_ERRORS=OFF
        # lib/ instead of lib/MeshLib/
        -DMESHLIB_LIB_SUBDIR=
        # MeshLib's package config needs it, but with the vcpkg layout only FindOpenVDB.cmake of the voxels defines it
        -DCMAKE_INSTALL_INCLUDEDIR=include
        -DBUILD_TESTING=OFF
        -DMESHLIB_BUILD_EXTRA_IO_FORMATS=OFF
        -DMESHLIB_BUILD_MCP=OFF
        -DMESHLIB_BUILD_MESHCONV=OFF
        -DMESHLIB_BUILD_MESHVIEWER=OFF
        -DMESHLIB_BUILD_MRCUDA=OFF
        -DMESHLIB_BUILD_MRVIEWER=OFF
        -DMESHLIB_BUILD_PYTHON_MODULES=OFF
        -DMESHLIB_BUILD_SYMBOLMESH=OFF
        -DMESHLIB_BUILD_VOXELS=OFF
        -DMESHLIB_PYTHON_SUPPORT=OFF
)

vcpkg_cmake_install()

# share/MeshLib has only THIRD-PARTY-NOTICES.txt, which goes into the copyright file below;
# removed before the fixup, so that share/meshlib gets this spelling on a case-insensitive file system too
file(REMOVE_RECURSE "${CURRENT_PACKAGES_DIR}/share" "${CURRENT_PACKAGES_DIR}/debug/share")

vcpkg_cmake_config_fixup(CONFIG_PATH lib/cmake/MeshLib)

file(REMOVE_RECURSE "${CURRENT_PACKAGES_DIR}/debug/include" "${CURRENT_PACKAGES_DIR}/debug/share")

file(INSTALL "${CMAKE_CURRENT_LIST_DIR}/usage" DESTINATION "${CURRENT_PACKAGES_DIR}/share/${PORT}")
# the notices also cover the third-party code compiled into MRMesh (miniply)
vcpkg_install_copyright(FILE_LIST "${SOURCE_PATH}/LICENSE" "${SOURCE_PATH}/thirdparty/licenses/THIRD-PARTY-NOTICES.txt")
