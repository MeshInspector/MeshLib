from __future__ import annotations
import meshlib.mrmeshpy
import numpy
import numpy.typing
import typing
__all__: list[str] = ['NumpyProjections', 'edgeBitSetFromBools', 'faceBitSetFromBools', 'fromNumpyArray', 'getNumpy3Darray', 'getNumpyBitSet', 'getNumpyCurvature', 'getNumpyFaces', 'getNumpyGaussianCurvature', 'getNumpyMeanCurvature', 'getNumpyProjections', 'getNumpyVerts', 'meshFromFacesVerts', 'meshFromUVPoints', 'pointCloudFromPoints', 'polyline2FromPoints', 'simpleVolumeFrom3Darray', 'toNumpyArray', 'undirectedEdgeBitSetFromBools', 'vertBitSetFromBools', 'voxelBitSetFrom3Darray', 'voxelBitSetFromBools']
class NumpyProjections(typing.NamedTuple):
    faces: numpy.typing.NDArray[numpy.int32]
    points: numpy.typing.NDArray[numpy.float32]
    barycentrics: numpy.typing.NDArray[numpy.float32]
    distSq: numpy.typing.NDArray[numpy.float32]
def edgeBitSetFromBools(boolArray: numpy.typing.ArrayLike) -> meshlib.mrmeshpy.EdgeBitSet:
    """
    returns EdgeBitSet from numpy array with bools
    """
def faceBitSetFromBools(boolArray: numpy.typing.ArrayLike) -> meshlib.mrmeshpy.FaceBitSet:
    """
    returns FaceBitSet from numpy array with bools
    """
def fromNumpyArray(coords: numpy.typing.ArrayLike) -> meshlib.mrmeshpy.VertCoords:
    """
    constructs mrmeshpy.VertCoords from numpy ndarray with shape (n,3)
    """
@typing.overload
def getNumpy3Darray(simpleVolume: meshlib.mrmeshpy.ConstSimpleVolume) -> numpy.typing.NDArray[numpy.float32]:
    """
    Convert SimpleVolume to numpy 3D array
    """
@typing.overload
def getNumpy3Darray(voxelBitSet: meshlib.mrmeshpy.ConstVoxelBitSet, dims: meshlib.mrmeshpy.Vector3i) -> numpy.typing.NDArray[numpy.bool_]:
    """
    Convert VoxelBitSet of the volume with given dimensions to numpy 3D array of bools with shape (x,y,z)
    """
def getNumpyBitSet(bitset: meshlib.mrmeshpy.ConstBitSet) -> numpy.typing.NDArray[numpy.bool_]:
    """
    returns numpy array with bools for each bit of given bitset
    """
def getNumpyCurvature(mesh: meshlib.mrmeshpy.ConstMesh) -> numpy.typing.NDArray[numpy.float32]:
    """
    retunrs numpy array with discrete mean curvature for each vertex of a mesh
    """
def getNumpyFaces(topology: meshlib.mrmeshpy.ConstMeshTopology) -> numpy.typing.NDArray[numpy.int32]:
    """
    returns numpy array shapes [num faces,3] which represents vertices of mesh valid faces 
    """
def getNumpyGaussianCurvature(mesh: meshlib.mrmeshpy.ConstMesh) -> numpy.typing.NDArray[numpy.float32]:
    """
    retunrs numpy array with discrete Gaussian curvature for each vertex of a mesh
    """
def getNumpyMeanCurvature(mesh: meshlib.mrmeshpy.ConstMesh) -> numpy.typing.NDArray[numpy.float32]:
    """
    retunrs numpy array with discrete mean curvature for each vertex of a mesh
    """
def getNumpyProjections(projections: meshlib.mrmeshpy.Const_std_vector_MeshProjectionResult) -> NumpyProjections:
    """
    returns named tuple of numpy arrays with the results of PointsToMeshProjector.findProjections:
    faces - int32 [num projections], the face containing each projection, or -1 if it was not found (then the other values are not meaningful);
    points - float32 [num projections,3], the closest points on the mesh, in its own space (before refObjXf);
    barycentrics - float32 [num projections,3], the weights of the face vertices in the order of getNumpyFaces;
    distSq - float32 [num projections], squared distances to the closest points in world space (after objXf and refObjXf)
    """
def getNumpyVerts(mesh: meshlib.mrmeshpy.ConstMesh) -> numpy.typing.NDArray[numpy.float32]:
    """
    returns numpy array shapes [num verts,3] which represents coordinates of all mesh points (including invalid ones)
    """
def meshFromFacesVerts(faces: numpy.typing.ArrayLike, verts: numpy.typing.ArrayLike, settings: meshlib.mrmeshpy.MeshBuilder.BuildSettings = ..., duplicateNonManifoldVertices: bool = True) -> meshlib.mrmeshpy.Mesh:
    """
    constructs mesh from given numpy ndarrays of faces (N VertId x3, FaceId x1), verts (M vec3 x3)
    """
def meshFromUVPoints(xArray: numpy.typing.ArrayLike, yArray: numpy.typing.ArrayLike, zArray: numpy.typing.ArrayLike) -> meshlib.mrmeshpy.Mesh:
    """
    constructs mesh from three 2d numpy ndarrays with x,y,z positions of mesh
    """
def pointCloudFromPoints(points: numpy.typing.ArrayLike, normals: numpy.typing.ArrayLike = ...) -> meshlib.mrmeshpy.PointCloud:
    """
    creates point cloud object from numpy arrays, first arg - points, second optional arg - normals
    """
def polyline2FromPoints(points: numpy.typing.ArrayLike) -> meshlib.mrmeshpy.Polyline2:
    """
    creates polyline2 object from numpy array
    """
def simpleVolumeFrom3Darray(voxelsArray: numpy.typing.ArrayLike, /) -> meshlib.mrmeshpy.SimpleVolumeMinMax:
    """
    Convert numpy 3D array to SimpleVolume
    """
@typing.overload
def toNumpyArray(coords: meshlib.mrmeshpy.ConstVertCoords) -> numpy.typing.NDArray[numpy.float32]:
    """
    returns numpy array shapes [num coords,3] which represents coordinates from given vector
    """
@typing.overload
def toNumpyArray(coords: meshlib.mrmeshpy.ConstFaceNormals) -> numpy.typing.NDArray[numpy.float32]:
    """
    returns numpy array shapes [num coords,3] which represents coordinates from given vector
    """
@typing.overload
def toNumpyArray(coords: meshlib.mrmeshpy.Const_std_vector_Vector3_float) -> numpy.typing.NDArray[numpy.float32]:
    """
    returns numpy array shapes [num coords,3] which represents coordinates from given vector
    """
@typing.overload
def toNumpyArray(coords: meshlib.mrmeshpy.ConstVertScalars | meshlib.mrmeshpy.ConstFaceScalars | meshlib.mrmeshpy.ConstEdgeScalars | meshlib.mrmeshpy.ConstUndirectedEdgeScalars | meshlib.mrmeshpy.Const_std_vector_float) -> numpy.typing.NDArray[numpy.float32]:
    """
    returns numpy array shapes [num scalars] with the values from given vector, e.g. from findSignedDistances
    """
def undirectedEdgeBitSetFromBools(boolArray: numpy.typing.ArrayLike) -> meshlib.mrmeshpy.UndirectedEdgeBitSet:
    """
    returns UndirectedEdgeBitSet from numpy array with bools
    """
def vertBitSetFromBools(boolArray: numpy.typing.ArrayLike) -> meshlib.mrmeshpy.VertBitSet:
    """
    returns VertBitSet from numpy array with bools
    """
def voxelBitSetFrom3Darray(boolsArray: numpy.typing.ArrayLike) -> meshlib.mrmeshpy.VoxelBitSet:
    """
    Convert numpy 3D array of bools with shape (x,y,z) to VoxelBitSet indexed as in VolumeIndexer
    """
def voxelBitSetFromBools(boolArray: numpy.typing.ArrayLike) -> meshlib.mrmeshpy.VoxelBitSet:
    """
    returns VoxelBitSet from numpy array with bools
    """
