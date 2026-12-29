import unittest as ut

import numpy as np
import pytest
from helper import *


def test_numpy_conversions():
    faces = np.ndarray(
        shape=(2, 3),
        dtype=np.int32,
        buffer=np.array([[0, 1, 2], [2, 3, 0]], dtype=np.int32),
    )

    # mrmesh uses float32 for vertex coordinates
    # however, you could also use float64
    verts = np.ndarray(
        shape=(4, 3),
        dtype=np.float32,
        buffer=np.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
            dtype=np.float32,
        ),
    )

    mesh = mrmeshnumpy.meshFromFacesVerts(faces, verts)

    assert mesh.topology.getValidFaces().count() == 2

    vertNorms = mrmesh.computePerVertNormals(mesh)
    faceNorms = mrmesh.computePerFaceNormals(mesh)

    vertNormsNp = mrmeshnumpy.toNumpyArray(vertNorms)
    faceNormsNp = mrmeshnumpy.toNumpyArray(faceNorms)

    vertNormsFromNp = mrmeshnumpy.fromNumpyArray(vertNormsNp)

    assert vertNormsFromNp.size() == vertNorms.size()
    assert vertNormsNp.shape[0] == vertNorms.size()
    assert faceNormsNp.shape[0] == faceNorms.size()


def test_numpy_scalars():
    sphere = mrmesh.makeUVSphere(1, 32, 32)
    points = np.array([[0, 0, 0], [2, 0, 0], [0, -3, 0]], dtype=np.float32)
    distances = mrmeshnumpy.toNumpyArray(mrmesh.findSignedDistances(sphere, mrmeshnumpy.fromNumpyArray(points)))
    assert distances.dtype == np.float32
    assert distances.shape == (3,)
    assert distances.flags.owndata
    np.testing.assert_allclose(distances, [-1, 1, 2], atol=0.02)

    for cls in (mrmesh.VertScalars, mrmesh.FaceScalars, mrmesh.EdgeScalars, mrmesh.UndirectedEdgeScalars, mrmesh.std_vector_float):
        assert mrmeshnumpy.toNumpyArray(cls()).shape == (0,)
        scalars = cls()
        scalars.resize(5)
        assert mrmeshnumpy.toNumpyArray(coords=scalars).shape == (5,)

    with pytest.raises(TypeError):
        mrmeshnumpy.toNumpyArray(mrmesh.VertBitSet())


# the larger size is converted in several threads
@pytest.mark.parametrize("n", [0, 1, 1000, 600000])
def test_numpy_projections(n):
    sphere = mrmesh.makeUVSphere(1, 32, 32)
    points = np.random.default_rng(0).uniform(-2, 2, (n, 3)).astype(np.float32)
    projector = mrmesh.PointsToMeshProjector()
    projector.updateMeshData(sphere)
    projections = mrmesh.std_vector_MeshProjectionResult()
    projector.findProjections(projections, mrmeshnumpy.fromNumpyArray(points), mrmesh.AffineXf3f(), mrmesh.AffineXf3f(), 1e10, 0)

    res = mrmeshnumpy.getNumpyProjections(projections)
    assert res.faces.shape == (n,) and res.faces.dtype == np.int32
    assert res.points.shape == (n, 3) and res.points.dtype == np.float32
    assert res.barycentrics.shape == (n, 3) and res.barycentrics.dtype == np.float32
    assert res.distSq.shape == (n,) and res.distSq.dtype == np.float32
    assert all(a.flags.owndata for a in res)

    for i in range(0, n, max(1, n // 10)):
        p = projections[i]
        assert res.faces[i] == int(p.proj.face)
        assert tuple(res.points[i]) == (p.proj.point.x, p.proj.point.y, p.proj.point.z)
        assert res.distSq[i] == p.distSq

    corners = mrmeshnumpy.getNumpyVerts(sphere)[mrmeshnumpy.getNumpyFaces(sphere.topology)[res.faces]]
    np.testing.assert_allclose((corners * res.barycentrics[:, :, None]).sum(axis=1), res.points, atol=1e-5)
    np.testing.assert_allclose(((points - res.points) ** 2).sum(axis=1), res.distSq, atol=1e-5)


def test_numpy_projections_transformed():
    sphere = mrmesh.makeUVSphere(1, 32, 32)
    projector = mrmesh.PointsToMeshProjector()
    projector.updateMeshData(sphere)
    projections = mrmesh.std_vector_MeshProjectionResult()
    scale = mrmesh.AffineXf3f.linear(mrmesh.Matrix3f.scale(2))
    points = np.array([[7, 0, 0]], dtype=np.float32)
    projector.findProjections(projections, mrmeshnumpy.fromNumpyArray(points), mrmesh.AffineXf3f(), scale, 1e10, 0)
    res = mrmeshnumpy.getNumpyProjections(projections)
    # the point is in the space of the mesh, the distance is in world space
    np.testing.assert_allclose(np.linalg.norm(res.points, axis=1), 1, atol=0.02)
    np.testing.assert_allclose(((points - 2 * res.points) ** 2).sum(axis=1), res.distSq, rtol=1e-5)


def test_numpy_projections_not_found():
    sphere = mrmesh.makeUVSphere(1, 32, 32)
    projector = mrmesh.PointsToMeshProjector()
    projector.updateMeshData(sphere)
    projections = mrmesh.std_vector_MeshProjectionResult()
    points = np.array([[1.1, 0, 0], [9, 0, 0]], dtype=np.float32)
    projector.findProjections(projections, mrmeshnumpy.fromNumpyArray(points), mrmesh.AffineXf3f(), mrmesh.AffineXf3f(), 1.0, 0)
    faces = mrmeshnumpy.getNumpyProjections(projections).faces
    assert faces[0] >= 0
    assert faces[1] == -1

    with pytest.raises(TypeError):
        mrmeshnumpy.getNumpyProjections(mrmesh.VertScalars())
