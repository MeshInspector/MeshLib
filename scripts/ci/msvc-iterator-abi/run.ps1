#Requires -Version 7.4
# Builds MeshLib in Debug and Release with MESHLIB_USE_DEFAULT_MSVC_ITERATOR_DEBUG_LEVEL=ON as a part of the test project,
# installs it, and builds the same test project against the installation.
# Run it from the repository root; VCPKG_ROOT must have the x64-windows packages listed in msvc-iterator-abi.yml.
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true

function Test-Consumer($Config, $BuildDir) {
    cmake -S $PSScriptRoot -B $BuildDir --toolchain "$env:VCPKG_ROOT/scripts/buildsystems/vcpkg.cmake" `
        -DVCPKG_TARGET_TRIPLET=x64-windows -DVCPKG_APPLOCAL_DEPS=OFF "-DCMAKE_CONFIGURATION_TYPES=$Config" "-DCMAKE_BUILD_TYPE=$Config" @args
    cmake --build $BuildDir --config $Config
    ctest --test-dir $BuildDir --build-config $Config --output-on-failure
}

foreach ($config in 'Debug', 'Release') {
    $dir = "$PWD/build/msvc-iterator-abi/$config"
    Test-Consumer $config "$dir/parent"
    cmake --install "$dir/parent" --config $config --prefix "$dir/install"
    Test-Consumer $config "$dir/installed" "-DMeshLib_DIR=$dir/install/lib/cmake/MeshLib"
}
