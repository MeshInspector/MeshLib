#pragma once

#include "MRId.h"
#include "MRProgressCallback.h"
#include "MRExpected.h"
#include "MRConstants.h"
#include "MRphmap.h"
#include <cfloat>
#include <string>

namespace MR
{

/// \defgroup MeshFixerGroup Mesh Fixer
/// \ingroup MeshAlgorithmGroup
/// \{

/// Duplicates all vertices having more than two boundary edges (and returns the number of duplications);
/// this is equivalent to duplicateMultiHoleVertices( mesh, 1 )
MRMESH_API int duplicateMultiHoleVertices( Mesh & mesh );

/// Duplicates each vertex having more than \p maxHoles edges without left face in its edge ring
/// until at most \p maxHoles such edges remain everywhere, and returns the number of duplications;
/// (optional) \p dups receives the pair (source vertex, duplicate vertex) of every duplication made;
/// after calling it with maxHoles = 2, MeshBuilder::fromTriangles can reconstruct this mesh from its triangulation
/// without dropping any face, and the vertices with just two triangle fans are not duplicated unnecessarily
MRMESH_API int duplicateMultiHoleVertices( Mesh & mesh, int maxHoles, std::vector<MeshBuilder::VertDuplication> * dups = nullptr );

/// finds multiple edges in the mesh
using MultipleEdge = VertPair;
[[nodiscard]] MRMESH_API Expected<std::vector<MultipleEdge>> findMultipleEdges( const MeshTopology & topology, ProgressCallback cb = {} );
[[nodiscard]] inline bool hasMultipleEdges( const MeshTopology & topology ) { return !findMultipleEdges( topology ).value().empty(); }

/// resolves given multiple edges, but splitting all but one edge in each group;
/// \param new2Old receives the mapping from each new face to the original face it was split from
MRMESH_API void fixMultipleEdges( Mesh & mesh, const std::vector<MultipleEdge> & multipleEdges, FaceHashMap * new2Old = nullptr );
/// finds and resolves multiple edges
MRMESH_API void fixMultipleEdges( Mesh & mesh );

/// finds faces having aspect ratio >= criticalAspectRatio
[[nodiscard]] MRMESH_API Expected<FaceBitSet> findDegenerateFaces( const MeshPart& mp, float criticalAspectRatio = FLT_MAX, ProgressCallback cb = {} );

/// find inner faces of the given mesh part, which has large angles with its 3 neighbours
/// \param minAngle threshold in radians, which is used in comparison of angles of face's planes, the large minAngle the less number of faces will be found
[[nodiscard]] MRMESH_API Expected<FaceBitSet> findNotSmoothFaces( const MeshPart& mp, float minAngle = 0.3f, ProgressCallback cb = {} );

/// finds edges having length <= criticalLength
[[nodiscard]] MRMESH_API Expected<UndirectedEdgeBitSet> findShortEdges( const MeshPart& mp, float criticalLength, ProgressCallback cb = {} );

/// deletes all faces having at least one edge longer than maxEdgeLength
MRMESH_API void deleteFacesWithLongEdges( Mesh& mesh, float maxEdgeLength );

struct FixMeshDegeneraciesParams
{
    /// maximum permitted deviation from the original surface
    float maxDeviation{ 0.0f };

    /// edges not longer than this value will be collapsed ignoring normals and aspect ratio checks
    float tinyEdgeLength{ 0.0f };

    /// the algorithm will ignore dihedral angle check if one of triangles had aspect ratio equal or more than this value;
    /// and the algorithm will permit temporary increase in aspect ratio after collapse, if before collapse one of the triangles had larger aspect ratio
    float criticalTriAspectRatio{ 1e4f };

    /// Permit edge flips if it does not change dihedral angle more than on this value
    float maxAngleChange{ PI_F / 3 };

    /// Small stabilizer is important to achieve good results on completely planar mesh parts,
    /// if your mesh is not-planer everywhere, then you can set it to zero
    float stabilizer = 1e-6f;

    /// degenerations will be fixed only in given region, it is updated during the operation
    FaceBitSet* region = nullptr;

    enum class Mode
    {
        Decimate, ///< use decimation only to fix degeneracies
        Remesh,   ///< if decimation does not succeed, perform subdivision too
        RemeshPatch ///< if both decimation and subdivision does not succeed, removes degenerate areas and fills occurred holes
    } mode{ Mode::Remesh };

    /// trying to stay close to initial surface when patching
    /// also disables smoothing on patch
    bool mimicPatch = false;

    /// only for fixMeshDataDegeneracies (fixMeshDegeneracies ignores it): never flip the edges between faces with different colors or texture ids,
    /// the selected edges and the creases, so that the fixing does not move them, but their vertices can still shift by up to max( maxDeviation, tinyEdgeLength )
    /// in the collapses of nearby edges; a degenerate triangle with the longest edge among them is then fixed
    /// only if its opposite vertex is within max( maxDeviation, tinyEdgeLength ) from that edge, or by Mode::RemeshPatch
    bool protectAttributeBorders = true;

    ProgressCallback cb;
};

/// Fixes degenerate faces and short edges in mesh (changes topology);
/// it can also flip the edges between good triangles and does not tell where the changed elements come from,
/// see \ref eliminateTinyDegeneracies for the opposite
MRMESH_API Expected<void> fixMeshDegeneracies( Mesh& mesh, const FixMeshDegeneraciesParams& params );

/// Fixes degenerate faces and short edges in the mesh of data like fixMeshDegeneracies, and keeps all per-element attributes of data valid:
/// the elements from edge splits get the attributes of the split elements (interpolated for vertices),
/// and the new elements of Mode::RemeshPatch get the attributes of the nearest points of the removed surface;
/// with params.protectAttributeBorders = false the mesh is the same as from fixMeshDegeneracies, but an edge flip keeps the ids of the edge and of its two faces,
/// so it can move a border between different face attributes, a selected edge or a crease to the other diagonal of the quadrangle
MRMESH_API Expected<void> fixMeshDataDegeneracies( ObjectMeshData& data, const FixMeshDegeneraciesParams& params );

/// parameters of \ref eliminateTinyDegeneracies
struct TinyDegeneraciesSettings
{
    /// the edges not longer than this value are collapsed in one of their ends where it keeps the mesh manifold;
    /// a closed tetrahedron is deleted if all its edges are not longer than this value;
    /// zero means that only the edges with both ends at the same point are collapsed, a negative value prohibits collapses
    float maxEdgeLen = 0;

    /// if a triangle has the height on its longest edge not larger than this value (a needle), then this edge is flipped, except for the flips
    /// making the mesh worse; the surface deviates within the same limit; a negative value prohibits flips;
    /// rarely a needle remains if it appears only after other changes, since its longest edge is not considered then
    float maxNeedleHeight = -1;

    /// if given (all vertices must be valid), then only the edges and the triangles having a vertex in the region are considered, which is much faster if the region is small
    const VertBitSet* region = nullptr;

    /// if given, then these edges are never flipped, but they can be collapsed or replaced during collapse of nearby edges,
    /// so it is updated during the operation
    UndirectedEdgeBitSet* notFlippable = nullptr;
};

/// the changes made by \ref eliminateTinyDegeneracies; the ids of not deleted elements do not change;
/// the maps do not mention deleted triangles, and the vertices deleted together with their whole tiny component, which can be checked in the topology
struct TinyDegeneraciesResult
{
    /// deleted vertex -> the vertex, in which it was merged; the latter can be deleted only together with its whole component
    VertHashMap vertMap;

    /// deleted or flipped edge -> the edge in its place, or invalid edge if there is none; see \ref mapEdge
    WholeEdgeHashMap edgeMap;

    /// a triangle changed by a flip -> the original triangle, which it is a part of now (within maxNeedleHeight), possibly itself;
    /// both triangles of each flipped edge are here; the key can be deleted by a later collapse
    FaceHashMap faceMap;

    /// true if the mesh was changed
    [[nodiscard]] bool changed() const { return !edgeMap.empty(); }
};

/// eliminates the degeneracies appearing when several vertices are (almost) in one point and are rounded: collapses too short edges and flips the longest edges
/// of needle triangles, which otherwise can be folded onto each other; the remaining vertices do not move;
/// both limits must be tiny compared with the size of ordinary triangles, e.g. a few last digits of float coordinates.
/// Unlike \ref fixMeshDegeneracies, it does not touch the edges between good triangles, and it is known where each changed element comes from
MRMESH_API TinyDegeneraciesResult eliminateTinyDegeneracies( Mesh& mesh, const TinyDegeneraciesSettings& settings = {} );

/// finds all inner vertices in region with the given number of incident edges each
[[nodiscard]] MRMESH_API VertBitSet findInnerVertsOfDegree( const MeshTopology& topology, int n, const VertBitSet* region = nullptr );

/// returns true if the edge e has both left and right triangular faces and the degree of dest( e ) is 2
[[nodiscard]] MRMESH_API bool isEdgeBetweenDoubleTris( const MeshTopology& topology, EdgeId e );

/// if the edge e has both left and right triangular faces and the degree of dest( e ) is 2,
/// then eliminates left( e ), right( e ), e, e.sym(), next( e ), dest( e ), and returns prev( e );
/// if the degree of org( e ) is 2 as well (a pillow: two triangles glued along all three edges, a closed part without volume),
/// then eliminates both triangles with all their edges and vertices only if both triangles are present and \p eliminatePillows,
/// and returns e (a lone edge now); with \p eliminatePillows the same happens if no faces are beyond both prev( e ) and next( e ),
/// since merged they would make an edge without faces;
/// if region is provided then eliminated faces are excluded from it;
/// otherwise returns invalid edge
MRMESH_API EdgeId eliminateDoubleTris( MeshTopology& topology, EdgeId e, FaceBitSet * region = nullptr, bool eliminatePillows = false );

/// eliminates all double triangles around given vertex preserving vertex valid;
/// if region is provided then eliminated triangles are excluded from it
MRMESH_API void eliminateDoubleTrisAround( MeshTopology & topology, VertId v, FaceBitSet * region = nullptr );

/// returns true if the destination of given edge has degree 3 and 3 incident triangles
[[nodiscard]] MRMESH_API bool isDegree3Dest( const MeshTopology& topology, EdgeId e );

/// if the destination of given edge has degree 3 and 3 incident triangles,
/// then eliminates the destination vertex with all its edges and all but one faces, and returns valid remaining edge with same origin as e;
/// if region is provided then eliminated triangles are excluded from it;
/// otherwise returns invalid edge
MRMESH_API EdgeId eliminateDegree3Dest( MeshTopology& topology, EdgeId e, FaceBitSet * region = nullptr );

/// eliminates from the mesh all vertices having degree 3 and 3 incident triangles from given region (which is updated);
/// if \param fs is provided then eliminated triangles are excluded from it;
/// \return the number of vertices eliminated
MRMESH_API int eliminateDegree3Vertices( MeshTopology& topology, VertBitSet & region, FaceBitSet * fs = nullptr );

/// if given vertex is present on the boundary of some hole several times then returns an edge of this hole (without left);
/// returns invalid edge otherwise (not a boundary vertex, or it is present only once on the boundary of each hole it pertains to)
[[nodiscard]] MRMESH_API EdgeId isVertexRepeatedOnHoleBd( const MeshTopology& topology, VertId v );

/// returns set bits for all vertices present on the boundary of a hole several times;
[[nodiscard]] MRMESH_API VertBitSet findRepeatedVertsOnHoleBd( const MeshTopology& topology );

/// returns all faces that complicate one of mesh holes;
/// hole is complicated if it passes via one vertex more than once;
/// deleting such faces simplifies the holes and makes them easier to fill
[[nodiscard]] MRMESH_API FaceBitSet findHoleComplicatingFaces( const Mesh & mesh );

/// Parameters structure for `fixMeshCreases` function
struct FixCreasesParams
{
    /// edges with dihedral angle sharper this will be considered as creases
    float creaseAngle = PI_F * 175.0f / 180.0f;

    /// planar check is skipped for faces with worse aspect ratio
    float criticalTriAspectRatio = 1e3f;

    /// maximum number of algorithm iterations
    int maxIters = 10;
};

/// Finds creases edges and re-triangulates planar areas around them, useful to fix double faces
MRMESH_API void fixMeshCreases( Mesh& mesh, const FixCreasesParams& params = {} );

/// Parameters for `findDisorientedFaces` function
struct FindDisorientationParams
{
    /// Mode of detecting disoriented face
    enum class RayMode
    {
        Positive, ///< positive (normal) direction of face should have even number of intersections
        Shallowest, ///< positive or negative (normal or -normal) direction (the one with lowest number of intersections) should have even/odd number of intersections
        Both ///< both direction should have correct number of intersections (positive - even; negative - odd)
    } mode{ RayMode::Shallowest };

    /// if set - copy mesh, and fills holes for better quality in case of ray going out through hole
    bool virtualFillHoles{ false };

    ProgressCallback cb;
};

/// returns all faces that are oriented inconsistently, based on number of ray intersections
[[nodiscard]] MRMESH_API Expected<FaceBitSet> findDisorientedFaces( const Mesh& mesh, const FindDisorientationParams& params = {} );


/// \}

} // namespace MR
