import pytest
from module_helper import *

from constants import test_files_path
from pathlib import Path
from helpers.meshlib_helpers import compare_mesh, compare_meshes_similarity, compare_points_similarity
from pytest_check import check
from test_compiled_samples import EXAMPLES, prepare_inputs, printed_numbers

import shutil
import runpy

SAMPLES_FOLDER = Path("../examples/python-examples")


def run_code_sample(code_path: str, args: list):
    """
    Function to run code sample with CLI args
    :param code_path: path to code sample
    :param args: arguments to pass to code sample
    """
    # Preserving original args
    original_sys_argv = sys.argv.copy()
    # setting new args for code to execute
    sys.argv = [code_path] + args
    try:
        runpy.run_path(code_path)
    finally:
        # restoring original args
        sys.argv = original_sys_argv

@pytest.mark.parametrize("doc_case",
                         [
                             pytest.param({'sample': "BooleanBenchmark.dox.py", 'input_files': [], 'output_files': [],
                                           'args': ["10"]}, id="BooleanBenchmark.dox.py"),
                             pytest.param({'sample': "FreeFormDeformation.dox.py", 'input_files': ['mesh.stl'],
                                           'output_files': ['deformed_mesh.stl']}, id="FreeFormDeformation.dox.py"),
                             pytest.param({'sample': "LaplacianExample.dox.py", 'input_files': ['mesh.stl'],
                                           'output_files': ['deformed_mesh.stl']}, id="LaplacianExample.dox.py"),
                             # the reference has pairs of cut vertices at almost the same point, which boolean merges now
                             pytest.param({'sample': "MeshBoolean.dox.py", 'input_files': [],
                                           'output_files': ['out_boolean.stl'],
                                           'compare_args': {'verts_thresh': 0.02, 'edges_thresh': 0.02}},
                                          id="MeshBoolean.dox.py"),
                             pytest.param({'sample': "MeshDecimate.dox.py", 'input_files': ['mesh.stl'],
                                           'output_files': ['decimatedMesh.stl']}, id="MeshDecimate.dox.py"),
                             pytest.param({'sample': "MeshExtrude.dox.py", 'input_files': ['mesh.stl'],
                                           'output_files': ['extrudedMesh.stl']}, id="MeshExtrude.dox.py"),
                             pytest.param({'sample': "MeshFillHole.dox.py", 'input_files': ['mesh.stl'],
                                           'output_files': ['filledMesh.stl']}, id="MeshFillHole.dox.py"),
                             pytest.param({'sample': "MeshICP.dox.py", 'input_files': ['meshA.stl', 'meshB.stl'],
                                           'output_files': ['meshA_icp.stl']}, id="MeshICP.dox.py"),
                             pytest.param({'sample': "MeshLoadSave.dox.py", 'input_files': ['mesh.stl'],
                                           'output_files': ['mesh.ply']}, id="MeshLoadSave.dox.py"),
                             pytest.param({'sample': "MeshModification.dox.py", 'input_files': [],
                                           'output_files': []}, id="MeshModification.dox.py"),
                             pytest.param({'sample': "MeshOffset.dox.py", 'input_files': ['mesh.stl'],
                                           'output_files': ['offsetMesh.stl']}, id="MeshOffset.dox.py"),
                             pytest.param({'sample': "MeshStitchHole.dox.py",
                                           'input_files': ['meshAwithHole.stl', 'meshBwithHole.stl'],
                                           'output_files': ['stitchedMesh.stl']}, id="MeshStitchHole.dox.py"),
                             pytest.param({'sample': "NoiseDenoiseExample.dox.py", 'input_files': ['mesh.stl'],
                                           'output_files': ['noised_mesh.stl', 'denoised_mesh.stl']},
                                          id="NoiseDenoiseExample.dox.py"),
                             pytest.param({'sample': "Numpy.dox.py", 'input_files': [], 'output_files': []},
                                          id="Numpy.dox.py"),
                             pytest.param(
                                 {'sample': "NumpyTriangulation.dox.py", 'input_files': [], 'output_files': []},
                                 id="NumpyTriangulation.dox.py"),
                             pytest.param(
                                 {'sample': "NumpyStructVector.dox.py", 'input_files': [], 'output_files': []},
                                 id="NumpyStructVector.dox.py"),
                             pytest.param(
                                 {'sample': "Triangulation_v3.dox.py", 'input_files': [], 'output_files': []},
                                 id="Triangulation_v3.dox.py"),
                             pytest.param(
                                 {'sample': "PointsToMesh.dox.py",
                                  'input_files': ['Points.ply'],
                                  'output_files': ['Mesh.ctm']
                                 },
                                 id="PointsToMesh.dox.py" ),

                             pytest.param(
                                 {'sample': "TerrainTriangulation.dox.py",
                                  'input_files': ['TerrainPoints.ply'],
                                  'output_files': ['TerrainMesh.ctm']
                                 },
                                 id="TerrainTriangulation.dox.py" ),
                             pytest.param(
                                 {'sample': "Fusion.dox.py",
                                  'input_files': ['Points.ply'],
                                  'output_files': ['Mesh.ctm']
                                 },
                                 id="Fusion.dox.py" ),
                             pytest.param(
                                 {'sample': "GlobalRegistration.dox.py",
                                  'input_files': ["cloud0.ply", "cloud1.ply", "cloud2.ply"],
                                  'output_files': ["out.ply"],
                                  'args': ["cloud0.ply", "cloud1.ply", "cloud2.ply", "out.ply"],
                                  'verify': 'points'
                                  },
                                 id="GlobalRegistration.dox.py"),
                             pytest.param(
                                 {'sample': "MeshOffsetWeighted.dox.py", 'input_files': [], 'output_files': ["offset_weighted.ctm"]},
                                 id="MeshOffsetWeighted.dox.py"),
                         ])
@pytest.mark.smoke
def test_python_doc_samples(tmp_path, doc_case):
    """
    Test copies python files from examples to tmp_path, and executes them.
    """
    # Copy files from examples to tmp_path
    py_file = doc_case['sample']
    shutil.copy(SAMPLES_FOLDER / py_file, tmp_path / py_file)
    for mesh in doc_case['input_files']:
        shutil.copy(Path(test_files_path) / "doc_samples" / "python" / py_file / mesh, mesh)

    # Execute file in tmp_path
    if 'args' in doc_case:
        run_code_sample(tmp_path / py_file, doc_case['args'])
    else:
        run_code_sample(tmp_path / py_file, [])

    for out_mesh in doc_case['output_files']:
        shutil.copy(out_mesh, tmp_path / out_mesh)

    # Compare files in tmp_path with reference files
    if 'verify' in doc_case and doc_case['verify'] == 'points':
        for out_cloud in doc_case['output_files']:
            with check:
                compare_points_similarity(tmp_path / out_cloud,
                                    Path(test_files_path) / "doc_samples" / "python" / py_file / out_cloud)
    else:
        for out_mesh in doc_case['output_files']:
            with check:
                mesh1 = mrmeshpy.loadMesh(tmp_path / out_mesh)
                mesh2 = mrmeshpy.loadMesh(Path(test_files_path) / "doc_samples" / "python" / py_file / out_mesh)
                compare_meshes_similarity(mesh1, mesh2, **doc_case.get('compare_args', {}))


# Samples having the same name, inputs and arguments as in test_compiled_samples.EXAMPLES:
# `numbers`: the last numbers printed by the sample (True is 1),
# `outputs`: output mesh -> its reference in doc_samples/python, or None to check only that the mesh is not empty
@pytest.mark.parametrize("name, numbers, outputs",
                         [
                             pytest.param(name, numbers, outputs, id=f"{name}.dox.py")
                             for name, numbers, outputs in [
                                 ("Collision", [68, 68, 1], {}),
                                 ("CollisionPrecise", [], {}),
                                 ("CollisionSelf", [64, 1], {}),
                                 ("ContourTriangulation", [], {"LogoMesh.ctm": "LogoMesh.ctm"}),
                                 ("MeshExport", [8, 12], {}),
                                 ("MeshFixDegeneracies", [], {"fixed_mesh.stl": None}),
                                 ("MeshFromText", [], {"mesh.ply": None}),
                                 ("SignedDistance", [-0.595984], {}),
                                 ("SignedDistancePointToMesh", [0.864932], {}),
                                 ("SignedDistances", [-0.0358697, 1.194585], {}),
                             ]
                         ])
@pytest.mark.smoke
def test_python_doc_samples_shared_inputs(tmp_path, monkeypatch, capsys, name, numbers, outputs):
    """
    Test executes python examples in tmp_path with the same inputs as the examples in the compiled languages.
    """
    sample = (SAMPLES_FOLDER / f"{name}.dox.py").resolve()
    ref_folder = Path(test_files_path).resolve() / "doc_samples" / "python" / sample.name
    case = EXAMPLES[name]
    prepare_inputs(case, tmp_path)
    monkeypatch.chdir(tmp_path)

    run_code_sample(sample, case.get("args", []))

    printed = printed_numbers(capsys.readouterr().out)
    if name == "CollisionPrecise":
        assert printed, "no collisions found"
    assert printed[len(printed) - len(numbers):] == pytest.approx(numbers, rel=1e-3)

    for out, ref in outputs.items():
        mesh = mrmeshpy.loadMesh(tmp_path / out)
        with check:
            assert mesh.topology.numValidFaces() > 0, f"{out} has no triangles"
        if ref:
            compare_meshes_similarity(mesh, mrmeshpy.loadMesh(ref_folder / ref),
                                      skip_volume=True)  # the only reference is a planar mesh


@pytest.mark.smoke
def test_python_open_dicom_sample(tmp_path, monkeypatch):
    """
    Test executes OpenDicomFiles.dox.py on a real DICOM folder, placed where the sample looks for it.
    """
    sample = (SAMPLES_FOLDER / "OpenDicomFiles.dox.py").resolve()
    shutil.copytree(Path(test_files_path) / "conversion" / "dcm_folder" / "input", tmp_path / "path" / "to" / "folder")
    monkeypatch.chdir(tmp_path)

    variables = runpy.run_path(str(sample))

    assert len(variables["dicoms"]) == 1
    dims = variables["vdb_volume"].dims
    assert (dims.x, dims.y, dims.z) == (581, 581, 5)
