"""TEMPORARY: decimation time of MeshLib builds (dec.cpp) on one machine.

    python run.py --build A=<MeshLib sha> --build B=<sha>[:<patch next to this script>][@<compiler>+...] --out <dir> [--rounds N] [--ml msvc,clang]
        --case "<dec arguments>" ...

Builds MRMesh of every build + dec.cpp with each compiler of --ml, then runs every case in alternating rounds.
Writes <out>/dec.csv: round,build-compiler,<dec CSV line>.
"""
import argparse
import glob
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
WIN = sys.platform == "win32"
MAC = sys.platform == "darwin"
ARM = platform.machine().lower() in ("arm64", "aarch64")
EXE = ".exe" if WIN else ""


def run(cmd, env=None, cwd=None):
    print("+ " + " ".join(cmd), flush=True)
    if env:  # Windows looks the program up in this process's PATH, not in env's
        cmd = [shutil.which(cmd[0], path=env.get("PATH")) or cmd[0], *cmd[1:]]
    subprocess.run(cmd, env=env, cwd=cwd, check=True)


def cpath(p):
    return p.replace("\\", "/")


def clone(url, ref, dst):
    run(["git", "init", "-q", dst])
    run(["git", "-C", dst, "config", "core.autocrlf", "false"])
    run(["git", "-C", dst, "fetch", "-q", "--depth", "1", url, ref])
    run(["git", "-C", dst, "checkout", "-q", "FETCH_HEAD"])


def vs_env(vcvars=""):
    vswhere = os.path.join(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"), r"Microsoft Visual Studio\Installer\vswhere.exe")
    vs = subprocess.run([vswhere, "-latest", "-products", "*", "-version", "[18.0,19.0)", "-property", "installationPath"],
                        capture_output=True, text=True, check=True).stdout.strip()
    arch = "arm64" if ARM else "x64"
    bat = os.path.join(vs, r"Common7\Tools\VsDevCmd.bat")
    out = subprocess.run(f'"{bat}" -arch={arch} -host_arch={arch} -no_logo{vcvars} && set', shell=True, capture_output=True, text=True, check=True).stdout
    env = {k.upper(): v for k, v in (line.split("=", 1) for line in out.splitlines() if "=" in line and not line.startswith("="))}
    print(f"VS: {vs}, MSVC {env.get('VCTOOLSVERSION', '?')}", flush=True)
    return env


def triplet():
    return ("arm64" if ARM else "x64") + "-windows-meshlib"


def vcpkg_root():
    roots = [os.environ.get("VCPKG_ROOT", ""), r"C:\vcpkg", r"C:\Work\vcpkg", r"C:\code\vcpkg", r"D:\lib\vcpkg", r"D:\git\vcpkg"]
    v = shutil.which("vcpkg")
    if v:
        roots.insert(0, os.path.dirname(v))
    p = os.path.join(os.environ.get("LOCALAPPDATA", ""), "vcpkg", "vcpkg.path.txt")
    if os.path.exists(p):
        roots.insert(0, open(p).read().strip())
    for r in roots:
        if r and os.path.isdir(os.path.join(r, "installed", triplet(), "share", "tbb")):
            return r
    raise RuntimeError(f"no vcpkg with {triplet()}")


def find_clang_cl(env):
    if env.get("AB_CLANG_CL"):
        return env["AB_CLANG_CL"]
    c = shutil.which("clang-cl", path=env.get("PATH"))
    if c:
        return c
    vs = env.get("VSINSTALLDIR", "")
    for c in [os.path.join(vs, "VC", "Tools", "Llvm", "ARM64" if ARM else "x64", "bin", "clang-cl.exe"), r"C:\Program Files\LLVM\bin\clang-cl.exe"]:
        if os.path.exists(c):
            return c
    return None


# a lambda capturing a structured binding, which MeshLib uses and AppleClang 14 rejects
CXX_PROBE = "#include <utility>\nint main() { auto [a, b] = std::pair{ 1, 2 }; return [&] { return a + b; }() - 3; }\n"


def mac_compiler(env):
    """(env, cxx, cc): llvm-pgo 22, the default one, Xcode apps, Homebrew LLVM - the first that builds CXX_PROBE"""
    probe = os.path.join(tempfile.mkdtemp(), "probe.cpp")
    open(probe, "w").write(CXX_PROBE)
    clt = {**env, "DEVELOPER_DIR": "/Library/Developer/CommandLineTools"}
    cands = []
    for d in sorted(glob.glob("/opt/homebrew/Cellar/llvm-pgo/22.*/bin") + glob.glob("/usr/local/Cellar/llvm-pgo/22.*/bin")
                    + glob.glob(os.path.expanduser("~/.homebrew/Cellar/llvm-pgo/22.*/bin")), reverse=True):
        cands.append((clt, os.path.join(d, "clang++"), os.path.join(d, "clang")))
    cands.append((env, "clang++", "clang"))
    for app in sorted(glob.glob("/Applications/Xcode*.app"), reverse=True):
        cands.append(({**env, "DEVELOPER_DIR": os.path.join(app, "Contents", "Developer")}, "clang++", "clang"))
    for d in sorted(glob.glob("/opt/homebrew/opt/llvm*/bin") + glob.glob("/usr/local/opt/llvm*/bin"), reverse=True):
        cands.append((env, os.path.join(d, "clang++"), os.path.join(d, "clang")))
    for e, cxx, cc in cands:
        ok = subprocess.run([cxx, "-std=c++20", probe, "-o", probe + ".out"], env=e, capture_output=True).returncode == 0
        ver = subprocess.run([cxx, "--version"], env=e, capture_output=True, text=True).stdout.split("\n")[0]
        print(f"compiler {cxx} DEVELOPER_DIR={e.get('DEVELOPER_DIR', '-')}: {ver}: {'ok' if ok else 'fails the probe'}", flush=True)
        if ok:
            return e, cxx, cc
    raise RuntimeError("no clang++ compiles lambdas capturing structured bindings")


def toolchain(kind):
    """(env, cmake args) for one compiler: msvc / clang (clang-cl) on Windows, clang on macOS, gcc / clang on Linux"""
    if WIN:
        # MSVC 2022: the v143 toolset of the VS 2026 install
        env = vs_env(" -vcvars_ver=14.4" if kind == "msvc22" else "")
        args = [f"-DVCPKG_ROOT={cpath(vcpkg_root())}"]
        if kind == "clang":
            cl = find_clang_cl({**env, **os.environ})
            if not cl:
                raise RuntimeError("no clang-cl")
            args += [f"-DCMAKE_CXX_COMPILER={cpath(cl)}", f"-DCMAKE_C_COMPILER={cpath(cl)}"]
            args += os.environ.get("AB_CLANG_CMAKE_ARGS", "").split()
        return env, args
    if MAC:
        env, cxx, cc = mac_compiler(dict(os.environ))
        brew = subprocess.run(["brew", "--prefix"], capture_output=True, text=True).stdout.strip()
        return env, [f"-DCMAKE_PREFIX_PATH={brew}", f"-DCMAKE_CXX_COMPILER={cxx}", f"-DCMAKE_C_COMPILER={cc}"]
    env = dict(os.environ)
    if kind == "wasm":  # MeshLib's emscripten image: emsdk in $EMSDK, the third party in /usr/local/lib/emscripten, multithreaded wasm32
        em = os.path.join(env["EMSDK"], "upstream", "emscripten")
        tp = "/usr/local/lib/emscripten"
        return env, [f"-DCMAKE_TOOLCHAIN_FILE={em}/cmake/Modules/Platform/Emscripten.cmake", f"-DCMAKE_FIND_ROOT_PATH={tp}",
                     f"-DMESHLIB_THIRDPARTY_ROOT_DIR={tp}", "-DMR_EMSCRIPTEN=1", "-DMR_EMSCRIPTEN_SINGLETHREAD=0",
                     "-DMR_EMSCRIPTEN_WASM64=0", "-DMR_EMSCRIPTEN_WASM2023=1", "-DMR_EMSCRIPTEN_MIMALLOC=1"]
    if env.get("LLVM_PREFIX"):  # MeshLib's images: their own Clang, as in MeshLib's Linux CI
        env["PATH"] = os.path.join(env["LLVM_PREFIX"], "bin") + os.pathsep + env["PATH"]
    cxx, cc = {"gcc": (os.environ.get("AB_GXX", "g++"), os.environ.get("AB_GCC", "gcc")), "clang": ("clang++", "clang")}[kind]
    cxx, cc = shutil.which(cxx, path=env["PATH"]) or cxx, shutil.which(cc, path=env["PATH"]) or cc
    args = [f"-DCMAKE_CXX_COMPILER={cxx}", f"-DCMAKE_C_COMPILER={cc}"]
    if os.environ.get("AB_CXX_FLAGS"):
        args.append("-DCMAKE_CXX_FLAGS=" + os.environ["AB_CXX_FLAGS"])
    if kind == "clang":
        args.append("-DCMAKE_LINKER_TYPE=LLD")
    tp = "/usr/local/lib/MeshLib"  # the third-party install of MeshLib's images
    if os.path.isdir(tp):
        args += [f"-DCMAKE_PREFIX_PATH={tp}", f"-DMESHLIB_THIRDPARTY_ROOT_DIR={tp}"]
    return env, args


def node(env):
    n = shutil.which("node", path=env.get("PATH"))
    if not n:
        n = sorted(glob.glob(os.path.join(env.get("EMSDK", "/emsdk"), "node", "*", "bin", "node")))[-1]
    return n


def version(env, args):
    cxx = next((a.split("=", 1)[1] for a in args if a.startswith("-DCMAKE_CXX_COMPILER=")), "em++" if any("MR_EMSCRIPTEN" in a for a in args) else "cl")
    exe = shutil.which(cxx, path=env.get("PATH")) or cxx
    try:
        r = subprocess.run([exe] if cxx == "cl" else [exe, "--version"], env=env, capture_output=True, text=True)
    except OSError as e:
        return f"? ({e})"
    return ((r.stdout + r.stderr).strip().split("\n") or ["?"])[0]


def build_ml(tag, spec, work, kinds):
    """builds one variant; the variants of one sha share the checkout and the build folders (only the patched files recompile),
    and each one's bin and lib folders are copied to <tag>-<kind> to be run from there"""
    spec, _, fl = spec.partition("^")  # ^flag,flag: extra compiler flags of this build, in its own build folder
    spec, _, kk = spec.partition("@")
    if kk:
        kinds = kk.split("+")
    sha, _, patch = spec.partition(":")
    src = os.path.join(work, "MeshLib-" + sha)
    if not os.path.isdir(src):
        clone("https://github.com/MeshInspector/MeshLib.git", sha, src)
    run(["git", "-C", src, "checkout", "-q", "--", "."])
    if patch:
        lf = os.path.join(work, tag + ".diff")  # the checkout of this repo may have given the patch CRLF lines
        open(lf, "wb").write(open(os.path.join(HERE, patch), "rb").read().replace(b"\r\n", b"\n"))
        run(["git", "-C", src, "apply", lf])
    res = {}
    for k in kinds:
        env, args = toolchain(k)
        b = os.path.join(work, "build-" + sha + "-" + k + ( "-" + tag if fl else "" ))
        if fl:
            args = [a for a in args if not a.startswith("-DCMAKE_CXX_FLAGS=")]
            args.append("-DCMAKE_CXX_FLAGS=" + " ".join([os.environ.get("AB_CXX_FLAGS", ""), *fl.split(",")]).strip())
        flags = ["-DCMAKE_CXX_FLAGS=/DWIN32 /D_WINDOWS /EHsc -Wno-microsoft-include"] if WIN and k == "clang" else []
        if not os.path.isdir(b):
            run(["cmake", "-S", HERE, "-B", b, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", f"-DMESHLIB_SOURCE={cpath(src)}", *args, *flags], env=env)
        run(["cmake", "--build", b, "--target", "dec", "--parallel"], env=env)
        snap = os.path.join(work, tag + "-" + k)
        for d in ("bin", "lib"):
            if os.path.isdir(os.path.join(b, d)):
                shutil.copytree(os.path.join(b, d), os.path.join(snap, d), symlinks=True)
        exe = os.path.join(snap, "bin", "dec" + (".js" if k == "wasm" else EXE))
        libs = os.path.join(snap, "bin") + os.pathsep + os.path.join(snap, "lib")
        if WIN:
            env["PATH"] = libs + os.pathsep + os.path.join(vcpkg_root(), "installed", triplet(), "bin") + os.pathsep + env["PATH"]
        elif MAC:
            env["DYLD_LIBRARY_PATH"] = libs
        else:
            env["LD_LIBRARY_PATH"] = libs + os.pathsep + env.get("LD_LIBRARY_PATH", "")
        print(f"{tag}-{k}: {version(env, args)}", flush=True)
        res[tag + "-" + k] = (exe, env)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="append", required=True, help="NAME=SHA[:PATCH]")
    ap.add_argument("--case", action="append", required=True, help="dec arguments; {data} = the folder of the dragon meshes")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--ml", default="msvc,clang" if WIN else "clang" if MAC else "gcc,clang")
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    work = os.path.join(os.environ.get("RUNNER_TEMP", tempfile.gettempdir()), "decpf")
    shutil.rmtree(work, ignore_errors=True)
    exes = []
    for spec in a.build:
        tag, rest = spec.split("=", 1)
        exes += list(build_ml(tag, rest, work, a.ml.split(",")).items())
    for b in [] if WIN else glob.glob(os.path.join(work, "build-*")):  # Windows loads the DLLs next to the exe first
        os.rename(b, b + ".built")  # the runs must find the libraries of their own copies, never by an rpath into the build folder
    data = ""
    print(f"{platform.platform()}, {os.cpu_count()} logical CPUs", flush=True)
    with open(os.path.join(out, "dec.csv"), "w", encoding="utf-8") as csv:
        for r in range(1, a.rounds + 1):
            for case in a.case:
                k = (r - 1) % len(exes)
                for tag, (exe, env) in exes[k:] + exes[:k]:
                    args = [x.replace("{data}", data) for x in case.split()]
                    cmd = [node(env), exe, *args] if exe.endswith(".js") else [exe, *args]
                    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
                    text = (res.stdout + (res.stderr if os.environ.get("DEC_TIMING") else "")).strip() or f"FAILED exit={res.returncode} {res.stderr.strip()[-300:]}"
                    for line in text.splitlines():
                        csv.write(f"{r},{tag},{line}\n")
                        print(f"r{r} {tag}: {line}", flush=True)
                    csv.flush()
    if not os.environ.get("AB_KEEP"):
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
