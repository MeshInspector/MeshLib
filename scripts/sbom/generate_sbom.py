#!/usr/bin/env python3
"""Generate an SPDX 2.3 SBOM for a MeshLib build that takes its dependencies from vcpkg.

Inputs, the format of vcpkg-sources.json and examples are in scripts/sbom/README.md.
"""
import argparse
import datetime
import hashlib
import json
import re
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from check_third_party_licenses import MANIFEST, REPO_ROOT, files_hash, git, submodule_sha  # noqa: E402

SOURCES = Path(__file__).with_name("vcpkg-sources.json")
ROOT = "SPDXRef-MeshLib"

BUILD_ONLY_PORTS = {
    "boost-uninstall",
    "gperf",
    "vcpkg-boost",
    "vcpkg-cmake",
    "vcpkg-cmake-config",
    "vcpkg-cmake-get-vars",
    "vcpkg-make",
    "vcpkg-tool-meson",
}

SHARED_LIBRARY = re.compile(r"\./(bin/[^/]+\.dll|lib/[^/]+\.dylib|lib/[^/]+\.so(\.\d+)*)")

# vcpkg writes this id for ports without a license, but emits no extracted-license entry for it.
VCPKG_NULL_LICENSE = "LicenseRef-vcpkg-null"


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--installed", required=True, type=Path,
                    help="vcpkg installed root, the parent of <triplet>/ and vcpkg/")
    ap.add_argument("--triplet", required=True)
    ap.add_argument("--platform",
                    help="platform in the document name, when the triplet's name is not it; default: the triplet")
    ap.add_argument("--version", required=True, help="MeshLib version")
    top = ap.add_mutually_exclusive_group(required=True)
    top.add_argument("--requirements", type=Path, help="port list of a classic-mode install")
    top.add_argument("--manifest", type=Path, help="vcpkg.json of a manifest-mode install")
    ap.add_argument("--cuda-version", help="version of the CUDA runtime linked into MRCuda")
    ap.add_argument("--output", required=True, type=Path)
    return ap.parse_args()


def relationship(a, kind, b):
    return {"spdxElementId": a, "relationshipType": kind, "relatedSpdxElement": b}


def top_level_ports(args, ports):
    if args.requirements:
        names = {re.sub(r"\[.*\]", "", line).strip()
                 for line in args.requirements.read_text(encoding="utf-8").splitlines() if line.strip()}
        if missing := names - ports.keys():
            sys.exit(f"requirements not in the installed tree: {sorted(missing)}")
        return names
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    return {d if isinstance(d, str) else d["name"] for d in manifest["dependencies"]} & ports.keys()


def dependencies(share, port, ports):
    # vcpkg_abi_info.txt lists each dependency as "<port> <abi hash>" among the other ABI inputs.
    lines = (share / port / "vcpkg_abi_info.txt").read_text(encoding="utf-8").splitlines()
    return {key for key in (line.partition(" ")[0] for line in lines) if key in ports}


def file_entry(spdx_id, triplet_dir, name):
    data = (triplet_dir / name).read_bytes()
    return {
        "fileName": name,
        "SPDXID": spdx_id,
        "fileTypes": ["BINARY"],
        "checksums": [{"algorithm": algorithm.upper(), "checksumValue": hashlib.new(algorithm, data).hexdigest()}
                      for algorithm in ("sha1", "sha256", "sha512")],
    }


def submodule_urls():
    out = git("config", "-f", ".gitmodules", "--get-regexp", r"^submodule\..*\.(path|url)$")
    fields = {}
    for line in out.splitlines():
        key, value = line.split(maxsplit=1)
        name, _, field = key.removeprefix("submodule.").rpartition(".")
        fields.setdefault(name, {})[field] = value
    return {f["path"]: f["url"] for f in fields.values()}


def in_tree_package(comp, urls):
    src = comp["source"]
    pkg = {
        "name": comp["id"],
        "SPDXID": f"SPDXRef-component-{comp['id']}",
        "homepage": comp["upstream"],
        "filesAnalyzed": False,
        "licenseConcluded": comp["license"],
        "licenseDeclared": comp["license"],
        "copyrightText": "NOASSERTION",
    }
    if src["type"] == "hash":
        return pkg | {"versionInfo": files_hash(src["track"]), "downloadLocation": "NOASSERTION"}
    sha = submodule_sha(src["path"])
    url = urls[src["path"]]
    pkg |= {"versionInfo": sha, "downloadLocation": f"git+{url}@{sha}"}
    if m := re.fullmatch(r"https://github\.com/([^/]+)/(.+?)(\.git)?", url):
        pkg["externalRefs"] = [{"referenceCategory": "PACKAGE-MANAGER", "referenceType": "purl",
                                "referenceLocator": f"pkg:github/{m[1]}/{m[2]}@{sha}"}]
    return pkg


def main():
    args = parse_args()
    triplet_dir = args.installed / args.triplet
    platform = args.platform or args.triplet
    share = triplet_dir / "share"

    components = json.loads(MANIFEST.read_text(encoding="utf-8"))["components"]
    sources = json.loads(SOURCES.read_text(encoding="utf-8"))
    classified = {c["id"] for c in components if c["source"]["type"] in ("submodule", "hash", "manual")}
    if mismatch := classified ^ sources.keys():
        sys.exit(f"{SOURCES.name} and {MANIFEST.name} disagree on: {sorted(mismatch)}")

    curated_license = {}
    for comp in components:
        src = comp["source"]
        if src["type"] == "vcpkg-registry":
            port_names = src["ports"]
        elif src["type"] == "vcpkg-overlay":
            port_names = [src["port"]]
        else:
            port_names = sources[comp["id"]]
        if isinstance(port_names, list):
            curated_license.update(dict.fromkeys(port_names, comp["license"]))

    ports = {p.parent.name.lower(): json.loads(p.read_text(encoding="utf-8")) for p in sorted(share.glob("*/vcpkg.spdx.json"))}
    top = top_level_ports(args, ports)

    def licenses(pkg, fallback):
        declared = "NOASSERTION" if pkg["licenseDeclared"] == VCPKG_NULL_LICENSE else pkg["licenseDeclared"]
        concluded = pkg["licenseConcluded"]
        if concluded in (VCPKG_NULL_LICENSE, "NOASSERTION"):
            concluded = fallback
        return {"licenseConcluded": concluded, "licenseDeclared": declared}

    packages = [{
        "name": "MeshLib",
        "SPDXID": ROOT,
        "versionInfo": args.version,
        "downloadLocation": f"git+https://github.com/MeshInspector/MeshLib@{git('rev-parse', 'HEAD').strip()}",
        "homepage": "https://meshlib.io",
        "filesAnalyzed": False,
        "licenseConcluded": "LicenseRef-MeshLib",
        "licenseDeclared": "LicenseRef-MeshLib",
        "copyrightText": "NOASSERTION",
    }]
    extracted = [{
        "licenseId": "LicenseRef-MeshLib",
        "name": "MeshLib License",
        "extractedText": (REPO_ROOT / "LICENSE").read_text(encoding="utf-8"),
    }]
    files = []
    relationships = [relationship("SPDXRef-DOCUMENT", "DESCRIBES", ROOT)]

    for port in sorted(ports.keys() - BUILD_ONLY_PORTS):
        doc = ports[port]
        pid = f"SPDXRef-port-{port}"
        for pkg in doc["packages"]:
            if pkg["SPDXID"] == "SPDXRef-port":
                packages.append(pkg | licenses(pkg, curated_license.get(port, "NOASSERTION")) | {
                    "SPDXID": pid,
                    "versionInfo": pkg["versionInfo"].split("#")[0],
                    "filesAnalyzed": False,
                })
            elif pkg["SPDXID"].startswith("SPDXRef-resource-"):
                sid = pkg["SPDXID"].replace("SPDXRef-resource-", f"SPDXRef-source-{port}-")
                packages.append(pkg | licenses(pkg, "NOASSERTION") | {"SPDXID": sid, "filesAnalyzed": False})
                relationships.append(relationship(pid, "GENERATED_FROM", sid))
        shipped = [f["fileName"] for f in doc["files"]
                   if f["SPDXID"].startswith("SPDXRef-binary-file-") and SHARED_LIBRARY.fullmatch(f["fileName"])
                   and not (triplet_dir / f["fileName"]).is_symlink()]
        for n, name in enumerate(shipped):
            fid = f"SPDXRef-file-{port}-{n}"
            files.append(file_entry(fid, triplet_dir, name))
            relationships.append(relationship(pid, "GENERATES", fid))
        if port in top:
            relationships.append(relationship(ROOT, "DEPENDS_ON", pid))
        for dep in sorted(dependencies(share, port, ports) - BUILD_ONLY_PORTS):
            relationships.append(relationship(pid, "DEPENDS_ON", f"SPDXRef-port-{dep}"))

    urls = submodule_urls()
    for comp in components:
        kind = sources.get(comp["id"])
        if kind == "in-tree":
            pkg = in_tree_package(comp, urls)
            packages.append(pkg)
            relationships.append(relationship(ROOT, "CONTAINS", pkg["SPDXID"]))
        elif kind == "cuda-toolkit" and args.cuda_version:
            packages.append({
                "name": comp["id"],
                "SPDXID": "SPDXRef-component-CUDA",
                "versionInfo": args.cuda_version,
                "downloadLocation": "NOASSERTION",
                "filesAnalyzed": False,
                "licenseConcluded": "LicenseRef-NVIDIA-CUDA-EULA",
                "licenseDeclared": "LicenseRef-NVIDIA-CUDA-EULA",
                "copyrightText": "NOASSERTION",
            })
            extracted.append({
                "licenseId": "LicenseRef-NVIDIA-CUDA-EULA",
                "name": "NVIDIA CUDA Toolkit End User License Agreement",
                "extractedText": f"The license text is published at {comp['upstream']}",
                "seeAlsos": [comp["upstream"]],
            })
            relationships.append(relationship(ROOT, "STATIC_LINK", "SPDXRef-component-CUDA"))

    document = {
        "spdxVersion": "SPDX-2.3",
        "dataLicense": "CC0-1.0",
        "SPDXID": "SPDXRef-DOCUMENT",
        "name": f"MeshLib-{args.version}-{platform}",
        "documentNamespace": f"https://meshlib.io/spdx/MeshLib-{args.version}-{platform}-{uuid.uuid4()}",
        "creationInfo": {
            "created": datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "creators": ["Tool: MeshLib-generate_sbom.py"],
        },
        "packages": packages,
        "files": files,
        "relationships": relationships,
        "hasExtractedLicensingInfos": extracted,
    }
    args.output.write_bytes((json.dumps(document, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))


if __name__ == "__main__":
    main()
