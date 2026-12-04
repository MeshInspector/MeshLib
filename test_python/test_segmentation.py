import shutil

import pytest
from helper import *


def test_segmentation():
    mesh = mrmesh.makeTorus()
    metric = mrmesh.edgeLengthMetric(mesh)
    source = mrmesh.FaceBitSet()
    sink = mrmesh.FaceBitSet()
    source.resize(mesh.topology.getValidFaces().size(), False)
    sink.resize(mesh.topology.getValidFaces().size(), False)

    source.set(mrmesh.FaceId(0), True)
    sink.set(mrmesh.FaceId(5), True)

    res = mrmesh.segmentByGraphCut(mesh.topology, source, sink, metric)

    assert res.count() != 0
    assert res.test(mrmesh.FaceId(0))
    assert not res.test(mrmesh.FaceId(5))


def test_segmentation_add_seeds():
    mesh = mrmesh.makeTorus()
    metric = mrmesh.edgeLengthMetric(mesh)
    n = mesh.topology.getValidFaces().size()

    def seeds(*ids):
        res = mrmesh.FaceBitSet()
        res.resize(n, False)
        for i in ids:
            res.set(mrmesh.FaceId(i), True)
        return res

    segmentation = mrmesh.GraphCutSegmentation(mesh.topology, metric)
    segmentation.addSeeds(seeds(0), seeds(5))
    res = segmentation.segment()
    assert res.test(mrmesh.FaceId(0))
    assert not res.test(mrmesh.FaceId(5))

    segmentation.addSeeds(seeds(10), seeds())
    res = segmentation.segment()
    assert res.test(mrmesh.FaceId(10))
    assert not res.test(mrmesh.FaceId(5))
