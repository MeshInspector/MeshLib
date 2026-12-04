vcpkg_from_github(
  OUT_SOURCE_PATH SOURCE_PATH
  REPO sammycage/lunasvg
  # v3.5.0 has no LUNASVG_DISABLE_EXTERNAL_RESOURCES yet
  REF 470e78e2953dcf0d4b46322d64eed6ca84156fec
  SHA512 f258ebeb17876f22786b4df25b2f01314e04917dad7061a5413e43bc5e9668904ed4527c138350bc4755e3f30cda1fb802391c67cc6fff2e2cbe775224b11808
  HEAD_REF master
)

vcpkg_cmake_configure(
  SOURCE_PATH "${SOURCE_PATH}"
  OPTIONS
    -DCMAKE_REQUIRE_FIND_PACKAGE_plutovg=1
    -DUSE_SYSTEM_PLUTOVG=ON
    -DLUNASVG_BUILD_EXAMPLES=OFF
    -DLUNASVG_DISABLE_EXTERNAL_RESOURCES=ON
    -DLUNASVG_DISABLE_LOAD_SYSTEM_FONTS=ON
)

vcpkg_cmake_install()
vcpkg_copy_pdbs()
vcpkg_cmake_config_fixup(CONFIG_PATH lib/cmake/lunasvg)
vcpkg_fixup_pkgconfig()

if(VCPKG_LIBRARY_LINKAGE STREQUAL "static")
  vcpkg_replace_string("${CURRENT_PACKAGES_DIR}/include/lunasvg/lunasvg.h" "defined(LUNASVG_BUILD_STATIC)" "1")
endif()

file(REMOVE_RECURSE "${CURRENT_PACKAGES_DIR}/debug/include")

vcpkg_install_copyright(FILE_LIST "${SOURCE_PATH}/LICENSE")
