import ctypes

import numpy as np
from meshlib import mrmeshnumpy, mrmeshpy


def field_to_numpy(vector, offset, dtype, count=1):
    """Returns the field at `offset` bytes of every structure in `vector`, `count` values of type `dtype`, without copying"""
    size = vector.element_type_byte_size
    buffer = (ctypes.c_byte * (size * vector.size())).from_address(vector.data_pointer())
    buffer.vector = vector  # the array refers to the buffer, so the vector lives as long as the array
    field = np.ndarray((vector.size(), count), dtype, buffer, offset, strides=(size, np.dtype(dtype).itemsize))
    return field if count > 1 else field[:, 0]


mesh = mrmeshpy.makeUVSphere()
query_points = mrmeshnumpy.fromNumpyArray(np.random.default_rng(0).uniform(-2, 2, (1000, 3)).astype(np.float32))

# Closest points on the mesh: the fields are in the nested structure `proj`, so its offset is added
# (for this type, `mrmeshnumpy.getNumpyProjections` does the same)
mesh_projector = mrmeshpy.PointsToMeshProjector()
mesh_projector.updateMeshData(mesh)
mesh_projections = mrmeshpy.std_vector_MeshProjectionResult()
mesh_projector.findProjections(mesh_projections, query_points, None, None, 1e30, 0)

proj_offset = mrmeshpy.MeshProjectionResult._offsetof_proj
face_ids = field_to_numpy(mesh_projections, proj_offset + mrmeshpy.PointOnFace._offsetof_face, np.int32)
points = field_to_numpy(mesh_projections, proj_offset + mrmeshpy.PointOnFace._offsetof_point, np.float32, 3)

print(face_ids.shape)  # (1000,)
print(points.shape)  # (1000, 3)

# Closest points in the point cloud: another structure, the same function
cloud = mrmeshpy.meshToPointCloud(mesh)
cloud_projector = mrmeshpy.PointsProjector()
cloud_projector.setPointCloud(cloud)
cloud_projections = mrmeshpy.std_vector_PointsProjectionResult()
cloud_projector.findProjections(cloud_projections, query_points, mrmeshpy.FindProjectionOnPointsSettings())

vert_ids = field_to_numpy(cloud_projections, mrmeshpy.PointsProjectionResult._offsetof_vId, np.int32)
dist_sq = field_to_numpy(cloud_projections, mrmeshpy.PointsProjectionResult._offsetof_distSq, np.float32)

print(vert_ids.shape)  # (1000,)
print(dist_sq.shape)  # (1000,)
