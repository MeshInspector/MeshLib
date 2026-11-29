#pragma once

#include "MRUnionFind.h"
#include "MRExpected.h"
#include <functional>

namespace MR
{

namespace MeshComponents
{

/// \defgroup MeshComponentsGroup MeshComponents
/// \ingroup ComponentsGroup
/// \{

/// Face incidence type
enum FaceIncidence
{
    PerEdge, ///< face can have neighbor only via edge
    PerVertex ///< face can have neighbor via vertex
};

/// returns one connected component containing given face, 
/// not effective to call more than once, if several components are needed use getAllComponents
[[nodiscard]] MRMESH_API FaceBitSet getComponent( const MeshPart& meshPart, FaceId id,
    FaceIncidence incidence = FaceIncidence::PerEdge, const UndirectedEdgeBitSet * isCompBd = {} );

/// returns one connected component containing given vertex, 
/// not effective to call more than once, if several components are needed use getAllComponentsVerts
[[nodiscard]] MRMESH_API VertBitSet getComponentVerts( const Mesh& mesh, VertId id, const VertBitSet* region = nullptr );

/// returns the largest by number of elements component
[[nodiscard]] MRMESH_API VertBitSet getLargestComponentVerts( const Mesh& mesh, const VertBitSet* region = nullptr );

/// returns the union of vertex connected components, each having at least \param minVerts vertices
[[nodiscard]] MRMESH_API VertBitSet getLargeComponentVerts( const Mesh& mesh, int minVerts, const VertBitSet* region = nullptr );


/// returns the area of the largest by surface area component, and zero if there are no components at all
[[nodiscard]] MRMESH_API double getLargestComponentArea( const MeshPart& meshPart,
    FaceIncidence incidence = FaceIncidence::PerEdge, const UndirectedEdgeBitSet * isCompBd = {}, FaceBitSet * largestComponent = nullptr, ///< optional output with the faces of the largest by area component
    int * numSmallerComponents = nullptr ); ///< optional output: the number of components in addition to returned one

/// returns the largest by surface area component or empty set if its area is smaller than \param minArea
[[nodiscard]] MRMESH_API FaceBitSet getLargestComponent( const MeshPart& meshPart,
    FaceIncidence incidence = FaceIncidence::PerEdge, const UndirectedEdgeBitSet * isCompBd = {}, float minArea = 0,
    int * numSmallerComponents = nullptr ); ///< optional output: the number of components in addition to returned one

/// the rule of selecting one component by its signed volume
enum class VolumeSelection
{
    Abs,      ///< the component with the largest absolute volume, whatever its sign is
    Positive, ///< the component with the largest positive volume (its normals look outside)
    Negative  ///< the component with the smallest negative volume (its normals look inside)
};

/// returns the signed volume of the component selected by given rule, and zero if no component satisfies it,
/// which is possible for Positive and Negative rules only, since they never select a component of zero volume;
/// the volume of each component is computed as if it were closed, so the result is correct
/// only for a closed mesh part (or if the area of holes in it is almost zero)
[[nodiscard]] MRMESH_API double getLargestComponentVolume( const MeshPart& meshPart, VolumeSelection selection = VolumeSelection::Abs,
    FaceIncidence incidence = FaceIncidence::PerEdge, const UndirectedEdgeBitSet * isCompBd = {}, FaceBitSet * largestComponent = nullptr, ///< optional output with the faces of the selected component
    int * numSmallerComponents = nullptr ); ///< optional output: the number of components in addition to returned one, so all components if none was selected

/// returns union of connected components, each of which contains at least one seed face
[[nodiscard]] MRMESH_API FaceBitSet getComponents( const MeshPart& meshPart, const FaceBitSet & seeds,
    FaceIncidence incidence = FaceIncidence::PerEdge, const UndirectedEdgeBitSet * isCompBd = {} );
[[nodiscard]] MRMESH_API FaceBitSet getComponents( const MeshTopology& topology, const FaceBitSet & seeds, const FaceBitSet* region = nullptr,
    FaceIncidence incidence = FaceIncidence::PerEdge, const UndirectedEdgeBitSet * isCompBd = {} );

/// returns the union of connected components, each having at least given area
MR_BIND_OVERLOAD_SUFFIX() [[nodiscard]] MRMESH_API FaceBitSet getLargeByAreaComponents( const MeshPart& meshPart, float minArea, const UndirectedEdgeBitSet * isCompBd );

/// returns the union of connected components, each having at least given volume
/// note that function require closed mesh part
[[nodiscard]] MRMESH_API FaceBitSet getLargeByVolumeComponents( const MeshPart& meshPart, float minVolume );

/// given prepared union-find structure returns the union of connected components, each having at least given area
MR_BIND_OVERLOAD_SUFFIX(unionFind) [[nodiscard]] MRMESH_API FaceBitSet getLargeByAreaComponents( const MeshPart& meshPart, BaseUnionFind<FaceId> & unionFind, float minArea,
    UndirectedEdgeBitSet * outBdEdgesBetweenLargeComps = nullptr );

struct ExpandToComponentsParams
{
    /// expands only if seeds cover at least this ratio of the component area
    /// <=0 - expands all seeds
    /// > 1 - none
    float coverRatio = 0.0f;
    
    FaceIncidence incidence = FaceIncidence::PerEdge;

    /// optional predicate of boundaries between components
    const UndirectedEdgeBitSet * isCompBd = nullptr;

    /// optional output number of components
    int* optOutNumComponents = nullptr;

    ProgressCallback cb;
};

/// expands given seeds to whole components
[[nodiscard]] MRMESH_API Expected<FaceBitSet> expandToComponents( const MeshPart& mp, const FaceBitSet& seeds, const ExpandToComponentsParams& params = {} );

struct LargeByAreaComponentsSettings
{
    /// return at most given number of largest by area connected components
    int maxLargeComponents = 2;

    /// optional output: the number of components in addition to returned ones
    int * numSmallerComponents = nullptr;

    /// do not consider a component large if its area is below this value
    float minArea = 0;

    /// optional predicate of boundaries between components
    const UndirectedEdgeBitSet * isCompBd = nullptr;
};

/// returns requested number of largest by area connected components in descending by area order
[[nodiscard]] MRMESH_API std::vector<FaceBitSet> getNLargeByAreaComponents( const MeshPart& meshPart, const LargeByAreaComponentsSettings & settings );

/// returns the union of connected components, each having at least given area,
/// and any two faces in a connected component have a path along the surface across the edges, where surface does not deviate from plane more than on given angle
[[nodiscard]] MRMESH_API FaceBitSet getLargeByAreaSmoothComponents( const MeshPart& meshPart, float minArea, float angleFromPlanar,
    UndirectedEdgeBitSet * outBdEdgesBetweenLargeComps = nullptr );

/// returns union of connected components, each of which contains at least one seed vert
[[nodiscard]] MRMESH_API VertBitSet getComponentsVerts( const Mesh& mesh, const VertBitSet& seeds, const VertBitSet* region = nullptr );


/// returns the number of connected components in mesh part
[[nodiscard]] MRMESH_API size_t getNumComponents( const MeshPart& meshPart,
    FaceIncidence incidence = FaceIncidence::PerEdge, const UndirectedEdgeBitSet * isCompBd = {} );

/// topological characteristics of a mesh part, where all not-region faces are considered missing
struct MeshPartTopologyMetrics
{
    int numFaces = 0;           ///< the number of region faces
    int numUndirectedEdges = 0; ///< the number of undirected edges having a region face at least on one side
    int numBdEdges = 0;         ///< the number of undirected edges having a region face exactly on one side
    int numVerts = 0;           ///< the number of vertices incident to region faces
    int numVertFans = 0;        ///< sum over all vertices of the number of separate fans of region faces around the vertex
    int numNonManifoldVerts = 0;///< the number of vertices having more than one fan of region faces around
    int numHoles = 0;           ///< the number of boundary loops of the region (each non-manifold vertex is considered split in fans)
    int numComponents = 0;      ///< the number of connected (via edges) components of the region
    int eulerCharacteristic = 0;///< numVertFans - numUndirectedEdges + numFaces
    int numHandles = 0;         ///< the total genus of all components: numComponents - ( eulerCharacteristic + numHoles ) / 2
};

/// computes topological characteristics of given mesh part, where all not-region faces are considered missing;
/// unlike ObjectMeshHolder::numHandles(), each vertex is counted as many times as it has separate fans of region faces around
[[nodiscard]] MRMESH_API MeshPartTopologyMetrics computeTopologyMetrics( const MeshPart& meshPart );

/// gets all connected components of mesh part
/// \note be careful, if mesh is large enough and has many components, the memory overflow will occur
[[nodiscard]] MRMESH_API std::vector<FaceBitSet> getAllComponents( const MeshPart& meshPart,
    FaceIncidence incidence = FaceIncidence::PerEdge, const UndirectedEdgeBitSet * isCompBd = {} );

/// gets all connected components of mesh part
/// \details if components  number more than the maxComponentCount, they will be combined into groups of the same size
/// \param maxComponentCount should be more than 1
/// \return pair components bitsets vector and number components in one group if components number more than maxComponentCount
[[nodiscard]] MRMESH_API std::pair<std::vector<FaceBitSet>, int> getAllComponents( const MeshPart& meshPart, int maxComponentCount,
    FaceIncidence incidence = FaceIncidence::PerEdge, const UndirectedEdgeBitSet * isCompBd = {} );

/// gets all connected components from components map ( FaceId => RegionId )
/// \details if components  number more than the maxComponentCount, they will be combined into groups of the same size (this similarly changes componentsMap)
/// \param maxComponentCount should be more than 1
/// \return components bitsets vector
[[nodiscard]] MRMESH_API std::vector<FaceBitSet> getAllComponents( Face2RegionMap& componentsMap, int componentsCount, const FaceBitSet& region,
    int maxComponentCount );

/// gets all connected components of mesh part as
/// 1. the mapping: FaceId -> Component ID in [0, 1, 2, ...)
/// 2. the total number of components
[[nodiscard]] MRMESH_API std::pair<Face2RegionMap, int> getAllComponentsMap( const MeshPart& meshPart,
    FaceIncidence incidence = FaceIncidence::PerEdge, const UndirectedEdgeBitSet * isCompBd = {} );

/// gets all components of mesh part separated by sharp edges with dihedral angle in [angleThreshold, PI-angleThreshold]
/// (see findSharpEdges); nearly planar and nearly folded edges do not separate components, so overlapping coplanar triangles stay together
/// \param angleThreshold in (0, PI/2)
/// \return the mapping FaceId -> component id (meaningful only for the faces of mesh part) and the number of components
[[nodiscard]] MRMESH_API std::pair<Face2RegionMap, int> getAllComponentsMapBySharpEdges( const MeshPart& meshPart, float angleThreshold = 0.5f );

/// faces of all components in one flat array
struct ComponentsFaces
{
    /// faces of component 0, then faces of component 1, ...;
    /// the faces of component i are faces[offsets[i]], ..., faces[offsets[i+1]-1] in increasing order
    std::vector<FaceId> faces;
    Vector<int, RegionId> offsets; ///< the number of components + 1 elements, offsets.back() == faces.size()

    /// sets in given bit set the bits of all faces of component compId; bs must be large enough to contain them
    MRMESH_API void setComponentBits( RegionId compId, FaceBitSet& bs ) const;
};

/// gets all connected components of mesh part as a list of faces per component;
/// unlike getAllComponents, the memory is proportional to the number of faces in the part and not to the number of components
[[nodiscard]] MRMESH_API ComponentsFaces getAllComponentsFaces( const MeshPart& meshPart,
    FaceIncidence incidence = FaceIncidence::PerEdge, const UndirectedEdgeBitSet * isCompBd = {} );

/// gets all connected components from components map ( FaceId => RegionId in [0, componentsCount) ) for the faces of given region
[[nodiscard]] MRMESH_API ComponentsFaces getAllComponentsFaces( const Face2RegionMap& componentsMap, int componentsCount, const FaceBitSet& region );

/// given some face pairs, collects them in regions, where for each face in a region
/// its pair face and its incident faces from other pairs are also attributed to that region;
/// returns 1. the mapping: FaceId -> RegionId, 2. the total number of regions
[[nodiscard]] MRMESH_API std::pair<Face2RegionMap, int> getFacePairRegionMap( const Mesh& mesh, const std::vector<FaceFace>& facePairs,
    FaceIncidence incidence = FaceIncidence::PerEdge, const UndirectedEdgeBitSet * isCompBd = {} );

/// computes the area of each region given via the map
[[nodiscard]] MRMESH_API Vector<double, RegionId> getRegionAreas( const MeshPart& meshPart,
    const Face2RegionMap & regionMap, int numRegions );

/// returns
/// 1. the union of all regions with area >= minArea
/// 2. the number of such regions
[[nodiscard]] MRMESH_API std::pair<FaceBitSet, int> getLargeByAreaRegions( const MeshPart& meshPart,
    const Face2RegionMap & regionMap, int numRegions, float minArea );

/// gets all connected components of mesh part
[[nodiscard]] MRMESH_API std::vector<VertBitSet> getAllComponentsVerts( const Mesh& mesh, const VertBitSet* region = nullptr );

/// gets all connected components, separating vertices by given path (either closed or from boundary to boundary)
[[nodiscard]] MRMESH_API std::vector<VertBitSet> getAllComponentsVertsSeparatedByPath( const Mesh& mesh, const SurfacePath& path );

/// gets all connected components, separating vertices by given paths (either closed or from boundary to boundary)
[[nodiscard]] MRMESH_API std::vector<VertBitSet> getAllComponentsVertsSeparatedByPaths( const Mesh& mesh, const std::vector<SurfacePath>& paths );

/// subdivides given edges on connected components
[[nodiscard]] MRMESH_API std::vector<EdgeBitSet> getAllComponentsEdges( const Mesh& mesh, const EdgeBitSet & edges );

/// subdivides given edges on connected components
[[nodiscard]] MRMESH_API std::vector<UndirectedEdgeBitSet> getAllComponentsUndirectedEdges( const Mesh& mesh, const UndirectedEdgeBitSet& edges );

/// returns true if all vertices of a mesh connected component are present in selection
[[nodiscard]] MRMESH_API bool hasFullySelectedComponent( const Mesh& mesh, const VertBitSet & selection );
[[nodiscard]] MRMESH_API bool hasFullySelectedComponent( const MeshTopology& topology, const VertBitSet & selection );

/// if all vertices of a mesh connected component are present in selection, excludes these vertices
MRMESH_API void excludeFullySelectedComponents( const Mesh& mesh, VertBitSet& selection );

/// gets union-find structure for faces with different options of face-connectivity
[[nodiscard]] MRMESH_API BaseUnionFind<FaceId> getUnionFindStructureFaces( const MeshPart& meshPart, FaceIncidence incidence = FaceIncidence::PerEdge, const UndirectedEdgeBitSet * isCompBd = {} );
[[nodiscard]] MRMESH_API BaseUnionFind<FaceId> getUnionFindStructureFaces( const MeshTopology& topology, const FaceBitSet* region = nullptr, FaceIncidence incidence = FaceIncidence::PerEdge, const UndirectedEdgeBitSet * isCompBd = {} );

/// gets union-find structure for faces with connectivity by shared edge, and optional edge predicate whether to skip uniting components over it
/// it is guaranteed that isCompBd is invoked in a thread-safe manner (that left and right face are always processed by one thread)
[[nodiscard]] MRMESH_API BaseUnionFind<FaceId> getUnionFindStructureFacesPerEdge( const MeshPart& meshPart, const UndirectedEdgeBitSet * isCompBd = {} );
[[nodiscard]] MRMESH_API BaseUnionFind<FaceId> getUnionFindStructureFacesPerEdge( const MeshTopology& topology, const FaceBitSet* region = nullptr, const UndirectedEdgeBitSet * isCompBd = {} );

/// gets union-find structure for vertices
[[nodiscard]] MRMESH_API UnionFind<VertId> getUnionFindStructureVerts( const Mesh& mesh, const VertBitSet* region = nullptr );
[[nodiscard]] MRMESH_API UnionFind<VertId> getUnionFindStructureVerts( const MeshTopology& topology, const VertBitSet* region = nullptr );

/// gets union-find structure for vertices, considering connections by given edges only
[[nodiscard]] MRMESH_API UnionFind<VertId> getUnionFindStructureVerts( const Mesh& mesh, const EdgeBitSet & edges );

/// gets union-find structure for vertices, considering connections by given undirected edges only
[[nodiscard]] MRMESH_API UnionFind<VertId> getUnionFindStructureVerts( const Mesh& mesh, const UndirectedEdgeBitSet& edges );

/// gets union-find structure for vertices, considering connections by all edges excluding given ones
[[nodiscard]] MRMESH_API UnionFind<VertId> getUnionFindStructureVertsEx( const Mesh& mesh, const UndirectedEdgeBitSet & ignoreEdges );


/**
 * \brief gets union-find structure for vertices, separating vertices by given path (either closed or from boundary to boundary)
 * \param outPathVerts this set receives all vertices passed by the path
 */
[[nodiscard]] MRMESH_API UnionFind<VertId> getUnionFindStructureVertsSeparatedByPath( const Mesh& mesh, const SurfacePath& path, 
    VertBitSet * outPathVerts = nullptr );

[[nodiscard]] MRMESH_API UnionFind<VertId> getUnionFindStructureVertsSeparatedByPaths( const Mesh& mesh, const std::vector<SurfacePath>& paths,
    VertBitSet* outPathVerts = nullptr );

/// gets union-find structure for all undirected edges in \param mesh
/// \param allPointToRoots if true, then every element in the structure will point directly to the root of its respective component
[[nodiscard]] MRMESH_API UnionFind<UndirectedEdgeId> getUnionFindStructureUndirectedEdges( const Mesh& mesh, bool allPointToRoots = false );

/// returns union of connected components, each of which contains at least one seed edge
[[nodiscard]] MRMESH_API UndirectedEdgeBitSet getComponentsUndirectedEdges( const Mesh& mesh, const UndirectedEdgeBitSet& seeds );

// \}

} // namespace MeshComponents

} // namespace MR
