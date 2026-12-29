import ast
import functools
import os
import re
import shutil
import subprocess
import sys

from argparse import ArgumentParser

from build_constants import *

def install_packages():
    packages = [
        "pybind11-stubgen",
        "typing-extensions",
    ]

    subprocess.check_call(
        ["pip", "install", "--upgrade", "pip"]
    )
    subprocess.check_call(
        ["pip", "install", "--upgrade", *packages]
    )


def setup_workspace( modules, clear_folder = True ):
    if clear_folder and WHEEL_ROOT_DIR.exists():
        shutil.rmtree(WHEEL_ROOT_DIR)

    if not WHEEL_ROOT_DIR.exists():
        WHEEL_SRC_DIR.mkdir(parents=True)

    init_file = LIB_DIR_MESHLIB / "__init__.py"
    if init_file.exists():
        shutil.copy(init_file, WHEEL_SRC_DIR / "__init__.py")
    else:
        shutil.copy(WHEEL_SCRIPT_DIR / "init.py", WHEEL_SRC_DIR / "__init__.py")

    print(f"Copying {SYSTEM} files...")
    for module in modules:
        lib = LIB_DIR_MESHLIB / module_file_name(module)
        print(lib)
        shutil.copy(lib, WHEEL_SRC_DIR)
        if module in PYTHON_SOURCE_MODULES:
            shutil.copy(LIB_DIR_MESHLIB / f"{module}.pyi", WHEEL_SRC_DIR)

def fix_stub(stub_file):
    # An enum member named `None` can't be declared in Python syntax, and type checkers reject the whole file because of it.
    stub = stub_file.read_text(encoding="utf-8")
    stub = re.sub(r"^( *)(None|True|False): typing\.ClassVar\[", r"\1# \2: typing.ClassVar[", stub, flags=re.MULTILINE)
    ast.parse(stub, filename=str(stub_file))
    stub_file.write_text(stub, encoding="utf-8")


def generate_stubs(modules):
    env = dict(os.environ)
    env['PYTHONPATH'] = str(WHEEL_ROOT_DIR)

    if SYSTEM == "Windows":
        env['PYBIND11_STUBGEN_PATH'] = str(LIB_DIR)
        pybind11_stubgen_command = [sys.executable, "..\\pybind11-stubgen.py"]
    else:
        pybind11_stubgen_command = ["pybind11-stubgen"]

    os.chdir(WHEEL_ROOT_DIR)
    for module in modules:
        if module in PYTHON_SOURCE_MODULES:
            continue
        subprocess.check_call(
            [*pybind11_stubgen_command, "--exit-code", "--output-dir", ".", f"meshlib.{module}"],
            env=env,
        )
        fix_stub(WHEEL_SRC_DIR / f"{module}.pyi")

if __name__ == "__main__":
    csv = functools.partial(str.split, sep=",")

    parser = ArgumentParser()
    parser.add_argument("--modules", type=csv, default=MODULES)
    args = parser.parse_args()

    try:
        install_packages()
        setup_workspace( modules=args.modules)
        generate_stubs(modules=args.modules)
    except subprocess.CalledProcessError as e:
        sys.exit(e.returncode)
