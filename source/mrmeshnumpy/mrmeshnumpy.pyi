from __future__ import annotations
import meshlib.mrmeshpy
import numpy
import typing
import typing_extensions
__all__: list[str] = ['NumpyProjections', 'edgeBitSetFromBools', 'faceBitSetFromBools', 'fromNumpyArray', 'getNumpy3Darray', 'getNumpyBitSet', 'getNumpyCurvature', 'getNumpyFaces', 'getNumpyGaussianCurvature', 'getNumpyMeanCurvature', 'getNumpyProjections', 'getNumpyVerts', 'meshFromFacesVerts', 'meshFromUVPoints', 'pointCloudFromPoints', 'polyline2FromPoints', 'simpleVolumeFrom3Darray', 'toNumpyArray', 'undirectedEdgeBitSetFromBools', 'vertBitSetFromBools', 'voxelBitSetFrom3Darray', 'voxelBitSetFromBools']
class NumpyProjections(typing.NamedTuple):
    faces: numpy.ndarray[numpy.int32]
    points: numpy.ndarray[numpy.float32]
    barycentrics: numpy.ndarray[numpy.float32]
    distSq: numpy.ndarray[numpy.float32]
def edgeBitSetFromBools(boolArray: typing_extensions.Buffer) -> meshlib.mrmeshpy.EdgeBitSet:
    """
    returns EdgeBitSet from numpy array with bools
    """
def faceBitSetFromBools(boolArray: typing_extensions.Buffer) -> meshlib.mrmeshpy.FaceBitSet:
    """
    returns FaceBitSet from numpy array with bools
    """
def fromNumpyArray(coords: typing_extensions.Buffer) -> meshlib.mrmeshpy.VertCoords:
    """
    constructs mrmeshpy.VertCoords from numpy ndarray with shape (n,3)
    """
@typing.overload
def getNumpy3Darray(simpleVolume: meshlib.mrmeshpy.SimpleVolume) -> numpy.ndarray[numpy.float32]:
    """
    Convert SimpleVolume to numpy 3D array
    """
@typing.overload
def getNumpy3Darray(voxelBitSet: meshlib.mrmeshpy.VoxelBitSet, dims: meshlib.mrmeshpy.Vector3i) -> numpy.ndarray[bool]:
    """
    Convert VoxelBitSet of the volume with given dimensions to numpy 3D array of bools with shape (x,y,z)
    """
def getNumpyBitSet(bitset: meshlib.mrmeshpy.BitSet) -> numpy.ndarray[bool]:
    """
    returns numpy array with bools for each bit of given bitset
    """
def getNumpyCurvature(mesh: meshlib.mrmeshpy.Mesh) -> numpy.ndarray[numpy.float32]:
    """
    retunrs numpy array with discrete mean curvature for each vertex of a mesh
    """
def getNumpyFaces(topology: meshlib.mrmeshpy.MeshTopology) -> numpy.ndarray[numpy.int32]:
    """
    returns numpy array shapes [num faces,3] which represents vertices of mesh valid faces 
    """
def getNumpyGaussianCurvature(mesh: meshlib.mrmeshpy.Mesh) -> numpy.ndarray[numpy.float32]:
    """
    retunrs numpy array with discrete Gaussian curvature for each vertex of a mesh
    """
def getNumpyMeanCurvature(mesh: meshlib.mrmeshpy.Mesh) -> numpy.ndarray[numpy.float32]:
    """
    retunrs numpy array with discrete mean curvature for each vertex of a mesh
    """
def getNumpyProjections(projections: meshlib.mrmeshpy.std_vector_MeshProjectionResult) -> NumpyProjections:
    """
    returns named tuple of numpy arrays with the results of PointsToMeshProjector.findProjections:
    faces - int32 [num projections], the face containing each projection, or -1 if it was not found (then the other values are not meaningful);
    points - float32 [num projections,3], the closest points on the mesh, in its own space (before refObjXf);
    barycentrics - float32 [num projections,3], the weights of the face vertices in the order of getNumpyFaces;
    distSq - float32 [num projections], squared distances to the closest points in world space (after objXf and refObjXf)
    """
def getNumpyVerts(mesh: meshlib.mrmeshpy.Mesh) -> numpy.ndarray[numpy.float32]:
    """
    returns numpy array shapes [num verts,3] which represents coordinates of all mesh points (including invalid ones)
    """
def meshFromFacesVerts(faces: typing_extensions.Buffer, verts: typing_extensions.Buffer, settings: meshlib.mrmeshpy.MeshBuilder.BuildSettings = ..., duplicateNonManifoldVertices: bool = True) -> meshlib.mrmeshpy.Mesh:
    """
    constructs mesh from given numpy ndarrays of faces (N VertId x3, FaceId x1), verts (M vec3 x3)
    """
def meshFromUVPoints(xArray: typing_extensions.Buffer, yArray: typing_extensions.Buffer, zArray: typing_extensions.Buffer) -> meshlib.mrmeshpy.Mesh:
    """
    constructs mesh from three 2d numpy ndarrays with x,y,z positions of mesh
    """
def pointCloudFromPoints(points: typing_extensions.Buffer, normals: typing_extensions.Buffer = ...) -> meshlib.mrmeshpy.PointCloud:
    """
    creates point cloud object from numpy arrays, first arg - points, second optional arg - normals
    """
def polyline2FromPoints(points: typing_extensions.Buffer) -> meshlib.mrmeshpy.Polyline2:
    """
    creates polyline2 object from numpy array
    """
def simpleVolumeFrom3Darray(voxelsArray: typing_extensions.Buffer, /) -> meshlib.mrmeshpy.SimpleVolumeMinMax:
    """
    Convert numpy 3D array to SimpleVolume
    """
@typing.overload
def toNumpyArray(coords: meshlib.mrmeshpy.VertCoords) -> numpy.ndarray[numpy.float32]:
    """
    returns numpy array shapes [num coords,3] which represents coordinates from given vector
    """
@typing.overload
def toNumpyArray(coords: meshlib.mrmeshpy.FaceNormals) -> numpy.ndarray[numpy.float32]:
    """
    returns numpy array shapes [num coords,3] which represents coordinates from given vector
    """
@typing.overload
def toNumpyArray(coords: meshlib.mrmeshpy.std_vector_Vector3_float) -> numpy.ndarray[numpy.float32]:
    """
    returns numpy array shapes [num coords,3] which represents coordinates from given vector
    """
@typing.overload
def toNumpyArray(coords: meshlib.mrmeshpy.VertScalars | meshlib.mrmeshpy.FaceScalars | meshlib.mrmeshpy.EdgeScalars | meshlib.mrmeshpy.UndirectedEdgeScalars | meshlib.mrmeshpy.std_vector_float) -> numpy.ndarray[numpy.float32]:
    """
    returns numpy array shapes [num scalars] with the values from given vector, e.g. from findSignedDistances
    """
def undirectedEdgeBitSetFromBools(boolArray: typing_extensions.Buffer) -> meshlib.mrmeshpy.UndirectedEdgeBitSet:
    """
    returns UndirectedEdgeBitSet from numpy array with bools
    """
def vertBitSetFromBools(boolArray: typing_extensions.Buffer) -> meshlib.mrmeshpy.VertBitSet:
    """
    returns VertBitSet from numpy array with bools
    """
def voxelBitSetFrom3Darray(boolsArray: typing_extensions.Buffer) -> meshlib.mrmeshpy.VoxelBitSet:
    """
    Convert numpy 3D array of bools with shape (x,y,z) to VoxelBitSet indexed as in VolumeIndexer
    """
def voxelBitSetFromBools(boolArray: typing_extensions.Buffer) -> meshlib.mrmeshpy.VoxelBitSet:
    """
    returns VoxelBitSet from numpy array with bools
    """
