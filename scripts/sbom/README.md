# SBOM generation

`generate_sbom.py` writes an SPDX 2.3 JSON SBOM for a MeshLib build whose dependencies come from vcpkg: the Windows build, the Linux vcpkg build and the macOS vcpkg build. It runs after `vcpkg install`, against the installed tree of one triplet.

## Inputs

- `<installed>/<triplet>/share/<port>/vcpkg.spdx.json` and `vcpkg_abi_info.txt` of every installed port.
- The top-level ports. A classic-mode install passes its port list with `--requirements` (`requirements/windows.txt`), and the script fails when a listed port is not installed. A manifest-mode install passes its `vcpkg.json` with `--manifest`, and the script takes the listed dependencies that are installed.
- `thirdparty/licenses/manifest.json` and `vcpkg-sources.json`.
- The git tree: submodule SHAs, `.gitmodules` URLs, `HEAD` and `LICENSE`.

## Output

| Element | Content | Relationship |
|---|---|---|
| `MeshLib` package | `--version`, `HEAD` commit, license `LicenseRef-MeshLib` with the text of `LICENSE` | `SPDXRef-DOCUMENT DESCRIBES` |
| One package per installed port, except `BUILD_ONLY_PORTS` | vcpkg's package data; `versionInfo` without the vcpkg port revision (`#N`) | top-level ports: `MeshLib DEPENDS_ON`; dependencies from `vcpkg_abi_info.txt`: `port DEPENDS_ON` |
| One package per upstream source of a port | vcpkg's source data | `port GENERATED_FROM` |
| One file per shared library a port installs to `bin/` or `lib/` | SHA-1, SHA-256 and SHA-512 | `port GENERATES` |
| One package per `in-tree` component | `manifest.json` license and upstream; submodule SHA or in-tree hash as `versionInfo` | `MeshLib CONTAINS` |
| CUDA runtime, with `--cuda-version` | license `LicenseRef-NVIDIA-CUDA-EULA` | `MeshLib STATIC_LINK` |

License fields come from vcpkg. Where vcpkg records no license for a port, the port's `licenseConcluded` takes the `manifest.json` license of the component that lists the port, in `manifest.json` or in `vcpkg-sources.json`.

## vcpkg-sources.json

Every `manifest.json` component whose source type is `submodule`, `hash` or `manual` has one entry:

| Value | Meaning |
|---|---|
| list of port names | vcpkg builds take the component from these ports |
| `"in-tree"` | vcpkg builds compile or embed the component from this repository |
| `"none"` | vcpkg builds do not include the component |
| `"cuda-toolkit"` | builds with MRCuda link the CUDA runtime of the installed CUDA toolkit |

The script fails when the entries and these `manifest.json` components differ.

## Examples

Windows, classic mode, with MRCuda:

```
python scripts\sbom\generate_sbom.py --installed C:\vcpkg\installed --triplet x64-windows-meshlib --requirements requirements\windows.txt --version 3.1.3.429 --cuda-version 12.4.1 --output meshlib-x64-windows.spdx.json
```

Linux vcpkg build in the Rocky Linux 8 image, manifest mode:

```
python3 scripts/sbom/generate_sbom.py --installed /opt/vcpkg_installed --triplet x64-linux-meshlib --manifest thirdparty/vcpkg/vcpkg.json --version 3.1.3.429 --output meshlib-x64-linux-vcpkg.spdx.json
```

macOS, manifest mode:

```
python3 scripts/sbom/generate_sbom.py --installed vcpkg_installed --triplet arm64-osx-meshlib --manifest thirdparty/vcpkg/vcpkg.json --version 3.1.3.429 --output meshlib-arm64-osx.spdx.json
```

## Third-party file

The Windows, Linux vcpkg and macOS vcpkg jobs upload their SBOMs as `<label>.spdx.json` in the `SBOM_<label>` artifacts, with the labels `MeshLibDist<VS tag>`, `linux-vcpkg-<arch>` and `macos-<arch>`. `upload-distributions.yml` writes them to `meshlib_<version>_thirdparty.json`, a JSON object that maps each label to its SBOM, and uploads that file to the release for vulnerability monitoring. The file is not an SBOM.

When the release already has the file, the step downloads it and replaces the SBOMs of the labels the run built, so a restarted run or `distro-release.yml` keeps the SBOMs of the other packages. A run without SBOM artifacts leaves the file as it is.

The labels and the SBOM names, `MeshLib-<version>-<triplet>`, in a third-party file:

```
jq -r 'to_entries[] | "\(.key) \(.value.name)"' meshlib_v3.1.3.429_thirdparty.json
```
