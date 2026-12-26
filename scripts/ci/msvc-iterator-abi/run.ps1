#Requires -Version 7.4
# Run from an x64 Visual Studio Developer Command Prompt.
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true

$source = Resolve-Path -LiteralPath "$PSScriptRoot/../../.."
$toolchain = Resolve-Path -LiteralPath "$env:VCPKG_ROOT/scripts/buildsystems/vcpkg.cmake"
$installed = Resolve-Path -LiteralPath $env:VCPKG_INSTALLED_DIR
$originalPath = $env:PATH
$temp = [IO.Directory]::CreateTempSubdirectory('abi-')
try {
    foreach ($config in 'Debug', 'Release') {
        $build = "$($temp.FullName)/$config"
        $prefix = "$build/prefix"
        $common = @(
            '-G', 'Ninja', '-DCMAKE_CXX_COMPILER=cl', "-DCMAKE_BUILD_TYPE=$config",
            "-DCMAKE_TOOLCHAIN_FILE:FILEPATH=$toolchain", "-DVCPKG_INSTALLED_DIR:PATH=$installed",
            '-DVCPKG_TARGET_TRIPLET=x64-windows', '-DVCPKG_MANIFEST_MODE=OFF', '-DVCPKG_APPLOCAL_DEPS=OFF'
        )

        cmake -S $PSScriptRoot -B "$build/parent" @common
        cmake --build "$build/parent" --target meshlib_abi_header_first meshlib_abi_stl_first

        cmake -S $source -B "$build/library" -C "$PSScriptRoot/options.cmake" @common
        cmake --build "$build/library"
        cmake --install "$build/library" --prefix $prefix

        $consumer = "$build/consumer"
        cmake -S "$PSScriptRoot/installed" -B $consumer @common "-DMeshLib_DIR:PATH=$prefix/lib/cmake/MeshLib"
        cmake --build $consumer

        $bin = if ($config -eq 'Debug') { 'debug/bin' } else { 'bin' }
        $env:PATH = "$installed/x64-windows/$bin" + [IO.Path]::PathSeparator + $originalPath
        $tests = @('installed_cube')
        if ($config -eq 'Debug') {
            $tests += 'reject_stl', 'reject_meshlib', 'reject_both'
        }
        # A single CTest invocation would miss a partially registered suite.
        foreach ($test in $tests) {
            ctest --test-dir $consumer -C $config --output-on-failure --no-tests=error -R "^$test$"
        }
        $env:PATH = $originalPath
    }
}
finally {
    $env:PATH = $originalPath
    Remove-Item -LiteralPath $temp.FullName -Recurse -Force
}
