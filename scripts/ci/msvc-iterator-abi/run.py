"""Check the current source tree from an x64 Visual Studio Developer Command Prompt."""

import os
from pathlib import Path
import subprocess
import tempfile
import xml.etree.ElementTree as ET


def run(*args, env=None):
    print("+", subprocess.list2cmdline(args), flush=True)
    subprocess.run(args, env=env, check=True)


def check(config, build):
    fixture = Path(__file__).resolve().parent
    source = fixture.parents[2]
    toolchain = Path(os.environ["VCPKG_ROOT"]) / "scripts/buildsystems/vcpkg.cmake"
    installed = Path(os.environ["VCPKG_INSTALLED_DIR"]).resolve()
    prefix = build / "prefix"
    common = [
        "-G", "Ninja", "-DCMAKE_CXX_COMPILER=cl", f"-DCMAKE_BUILD_TYPE={config}",
        f"-DCMAKE_TOOLCHAIN_FILE={toolchain.as_posix()}",
        f"-DVCPKG_INSTALLED_DIR={installed.as_posix()}", "-DVCPKG_TARGET_TRIPLET=x64-windows",
        "-DVCPKG_MANIFEST_MODE=OFF", "-DVCPKG_APPLOCAL_DEPS=OFF",
    ]

    # Let the parent fixture enable the option itself and consume MRMesh's build interface.
    parent = build / "parent"
    run("cmake", "-S", fixture, "-B", parent, *common)
    run("cmake", "--build", parent, "--target", "meshlib_abi_header_first", "meshlib_abi_stl_first")

    # Install a standalone build into a clean prefix for this configuration.
    library = build / "library"
    run("cmake", "-S", source, "-B", library, "-C", fixture / "options.cmake", *common)
    run("cmake", "--build", library)
    run("cmake", "--install", library, "--prefix", prefix)

    consumer = build / "consumer"
    run("cmake", "-S", fixture / "installed", "-B", consumer, *common,
        f"-DMeshLib_DIR={prefix.as_posix()}/lib/cmake/MeshLib")
    run("cmake", "--build", consumer)
    deps = installed / "x64-windows" / ("debug/bin" if config == "Debug" else "bin")
    env = dict(os.environ, PATH=str(deps) + os.pathsep + os.environ["PATH"])
    report = build / "results.xml"
    run("ctest", "--test-dir", consumer, "-C", config, "--output-on-failure", "--no-tests=error",
        "--output-junit", report, env=env)
    expected = {"installed_cube"}
    if config == "Debug":
        expected.update(("reject_stl", "reject_meshlib", "reject_both"))
    passed = {test.get("name") for test in ET.parse(report).iter("testcase") if test.get("status") == "run"}
    if not expected <= passed:
        raise RuntimeError(f"{config} tests missing or skipped: {sorted(expected - passed)}")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="abi-") as tmp:
        for config in ("Debug", "Release"):
            check(config, Path(tmp) / config)
