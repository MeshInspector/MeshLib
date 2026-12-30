# MRMesh is a shared library in every build
vcpkg_check_linkage(ONLY_DYNAMIC_LIBRARY)

vcpkg_from_github(
    OUT_SOURCE_PATH SOURCE_PATH
    REPO MeshInspector/MeshLib
    REF 8bc53dc2a7016e9a3c27945b9bb55b1786eea94e
    SHA512 c8c031ba93e52c26d0ba7ee15665244e574d41fea1d33a4632d94998a4875f6643c352883fe4235791d285f40c87a735251e6e85bcfdd9e66b2fee34e78f1878
    HEAD_REF master
)

# MeshLib takes the version of its CMake package from the environment
set(ENV{MR_VERSION} 3.2.1)

# Only MRMesh is built. Its precompiled header stays on, as in every Windows build of MeshLib.
vcpkg_cmake_configure(
    SOURCE_PATH "${SOURCE_PATH}"
    # MRMesh/config_cmake.h is configured into the source tree
    DISABLE_PARALLEL_CONFIGURE
    OPTIONS
        -DMESHLIB_USE_VCPKG=ON
        -DMESHLIB_USE_DEFAULT_MSVC_ITERATOR_DEBUG_LEVEL=ON
        -DMESHLIB_INSTALL_VCPKG_DEPENDENCIES=OFF
        -DMESHLIB_WARNINGS_AS_ERRORS=OFF
        # lib/ instead of lib/MeshLib/
        -DMESHLIB_LIB_SUBDIR=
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
