#pragma once

#include "MRPch/MRBindingMacros.h"
#include "MRMeshFwd.h"
#include "MRProgressCallback.h"
#include "MRConstants.h"
#include <cfloat>
#include <climits>
#include <functional>
#include <optional>

namespace MR
{
/**
 * \defgroup DecimateGroup Decimate overview
 * \brief This chapter represents documentation about mesh decimation
 * \{
 */

/// Defines the order of edge collapses inside Decimate algorithm
enum DecimateStrategy
{
    MinimizeError,    ///< the next edge to collapse will be the one that introduced minimal error to the surface
    ShortestEdgeFirst ///< the next edge to collapse will be the shortest one
};

/// Defines how decimation finds the parts of the mesh for parallel processing (DecimateSettings::subdivideParts > 1)
enum class DecimatePartsMode
{
    /// the mesh is already packed optimally (e.g. by mesh.packOptimally()), and the parts are ranges of face ids
    PackedMesh,
    /// the parts are subtrees of mesh's AABB tree (taken from the mesh if present, otherwise constructed), no packing is needed;
    /// the number of parts is rounded up to a power of two
    AABBTree
};

/// Defines where the vertex remaining after an edge collapse is located
enum class CollapsePosition
{
    /// in the point minimizing local shape change
    Optimized,
    /// in the end of the edge with the smaller error, so the remaining vertices do not move
    BetterEnd,
    /// in any end of the edge, so the remaining vertices do not move as well; then quadratic forms are not computed for the whole mesh,
    /// which is much faster if only few edges are to be collapsed;
    /// it is the same as BetterEnd if the forms are necessary for another reason: strategy is not ShortestEdgeFirst,
    /// or any of adjustCollapse, vertForms, finite maxError is given
    AnyEnd
};

/**
 * \struct MR::DecimateSettings
 * \brief Parameters structure for MR::decimateMesh
 * \ingroup DecimateGroup
 *
 * \sa \ref decimateMesh
 */
struct DecimateSettings
{
    DecimateStrategy strategy = DecimateStrategy::MinimizeError;

    /// an edge is not collapsed if the estimated distance deviation from the original mesh would be more than this value;
    /// DecimateStrategy::MinimizeError collapses edges in the order of their deviation, so it stops the decimation
    float maxError = FLT_MAX;

    /// an edge longer than this value is not collapsed (but can be flipped);
    /// DecimateStrategy::ShortestEdgeFirst collapses edges in the order of their length, so it stops the decimation
    float maxCollapsibleEdgeLen = FLT_MAX;

    /// Maximal possible edge length created during decimation
    float maxEdgeLenAfterCollapse = FLT_MAX;

    /// Maximal shift of a boundary during one edge collapse
    float maxBdShift = FLT_MAX;

    /// Maximal possible aspect ratio of a triangle introduced during decimation
    float maxTriangleAspectRatio = 20;

    /// the algorithm will ignore dihedral angle check if one of triangles had aspect ratio equal or more than this value;
    /// and the algorithm will permit temporary increase in aspect ratio after collapse, if before collapse one of the triangles had larger aspect ratio
    float criticalTriAspectRatio = FLT_MAX;

    /// whether to prohibit a collapse if it inverts the normal of a remaining triangle, or folds two triangles onto each other;
    /// turning it off (together with maxTriangleAspectRatio = FLT_MAX) makes decimation faster, but some triangles may appear inverted
    bool preventNormalFlips = true;

    /// edges not longer than this value will be collapsed even if it results in appearance of a triangle with high aspect ratio
    float tinyEdgeLength = -1;

    /// Small stabilizer is important to achieve good results on completely planar mesh parts,
    /// if your mesh is not-planer everywhere, then you can set it to zero;
    /// larger values make triangles more regular, but increase the error of decimated mesh and stop decimation earlier by maxError
    float stabilizer = 1e-6f;

    /// if false, then quadratic error metric is equal to the sum of distances to the planes of original mesh triangles;
    /// if true, then the sum is weighted, and the weight is equal to the angle of adjacent triangle at the vertex divided on PI (to get one after summing all 3 vertices of the triangle)
    bool angleWeightedDistToPlane = false;

    /// where the vertex remaining after an edge collapse is located
    CollapsePosition collapsePosition = CollapsePosition::Optimized;

    /// Limit on the number of deleted vertices
    int maxDeletedVertices = INT_MAX;

    /// Limit on the number of deleted faces
    int maxDeletedFaces = INT_MAX;

    /// Region on mesh to be decimated, it is updated during the operation
    FaceBitSet * region = nullptr;

    /// Edges specified by this bit-set will never be flipped, but they can be collapsed or replaced during collapse of nearby edges so it is updated during the operation
    UndirectedEdgeBitSet* notFlippable = nullptr;

    /// Whether to allow collapse of edges incident to notFlippable edges,
    /// which can move vertices of notFlippable edges unless they are fixed
    bool collapseNearNotFlippable = false;

    /// If pointer is not null, then only edges from here can be collapsed (and some nearby edges can disappear);
    /// the algorithm updates this map during collapses, removing or replacing elements
    UndirectedEdgeBitSet * edgesToCollapse = nullptr;

    /// if an edge present as a key in this map is flipped or collapsed, then same happens to the value-edge (with same collapse position);
    /// the algorithm updates this map during collapses, removing or replacing elements
    UndirectedEdgeHashMap * twinMap = nullptr;

    /// Whether to allow collapsing or flipping edges having at least one vertex on (region) boundary
    bool touchNearBdEdges = true;

    /// touchBdVerts=true: allow moving and eliminating boundary vertices during edge collapses;
    /// touchBdVerts=false: allow only collapsing an edge having only one boundary vertex in that vertex, so position and count of boundary vertices do not change;
    /// this setting is ignored if touchNearBdEdges=false
    bool touchBdVerts = true;

    /// if touchNearBdEdges=false or touchBdVerts=false then the algorithm needs to know about all boundary vertices;
    /// if the pointer is not null then boundary vertices detection is replaced with testing values in this bit-set;
    /// the algorithm updates this set if it packs the mesh
    VertBitSet * bdVerts = nullptr;

    /// if region is not null and this pointer is not null, then it shall contain all edges incident to region faces
    /// (as returned by getIncidentEdges( topology, *region )), and the algorithm does not compute them itself
    const UndirectedEdgeBitSet * regionEdges = nullptr;

    /// Permit edge flips (in addition to collapsing) to improve Delone quality of the mesh
    /// if it does not change dihedral angle more than on this value (negative value prohibits any edge flips)
    float maxAngleChange = -1;

    /**
     * \brief The user can provide this optional callback that is invoked immediately before edge collapse;
     * \details It receives the edge being collapsed: its destination vertex will disappear,
     * and its origin vertex will get new position (provided as the second argument) after collapse;
     * If the callback returns false, then the collapse is prohibited
     */
    PreCollapseCallback preCollapse;

    /**
     * \brief The user can provide this optional callback for adjusting error introduced by this
     * edge collapse and the collapse position.
     * \details On input the callback gets the squared error and position computed by standard means,
     * and callback can modify any of them. The larger the error, the later this edge will be collapsed.
     * This callback can be called from many threads in parallel and must be thread-safe.
     * This callback can be called many times for each edge before real collapsing, and it is important to make the same adjustment.
     */
    std::function<void( UndirectedEdgeId ue, float & collapseErrorSq, Vector3f & collapsePos )> adjustCollapse;

    /// this function is called each time edge (del) is deleted;
    /// if valid (rem) is given then dest(del) = dest(rem) and their origins are in different ends of collapsing edge, (rem) shall take the place of (del)
    std::function<void( EdgeId del, EdgeId rem )> onEdgeDel;

    /// if this function returns false, then the edge is not flipped in the current state of the mesh, but it still can be collapsed;
    /// it is called only for the edges satisfying all other conditions of flipping, and can be called many times for each edge;
    /// it can be called from many threads in parallel and must be thread-safe;
    /// if twinMap is given, then the function must return the same value for both twin edges
    std::function<bool( UndirectedEdgeId ue )> canFlip;

    /// this function is called immediately before each flip of an edge, when its left and right triangles are not changed yet;
    /// the flip keeps the ids of the edge and of both triangles;
    /// if twinMap is given, then the function is called for both twin edges;
    /// if subdivideParts > 1, then it can be called from many threads in parallel
    std::function<void( UndirectedEdgeId ue )> preFlip;

    /**
     * \brief  If not null, then vertex quadratic forms are stored there;
     * if on input the vector is not empty then initialization is skipped in favor of values from there;
     * on output: quadratic form for each remaining vertex is returned there.
     * If null, then the forms may be not computed if only zero-length edges are collapsed without moving vertices
     * (ShortestEdgeFirst, maxCollapsibleEdgeLen = 0, not CollapsePosition::Optimized, no adjustCollapse), since they do not affect the result;
     * see also CollapsePosition::AnyEnd
     */
    Vector<QuadraticForm3f, VertId> * vertForms = nullptr;

    ///  whether to pack mesh at the end
    bool packMesh = false;

    /// callback to report algorithm progress and cancel it by user request
    ProgressCallback progressCallback;

    /// If this value is more than 1, then virtually subdivides the mesh on given number of parts to process them in parallel (using many threads);
    /// IMPORTANT: with default partsMode, please call mesh.packOptimally() before calling decimating with subdivideParts > 1, otherwise performance will be bad
    int subdivideParts = 1;

    /// how the parts are found for subdivideParts > 1; ignored if partFaces is given
    DecimatePartsMode partsMode = DecimatePartsMode::PackedMesh;

    /// Whether to decimate near the borders of individual parts to eliminate small edges there:
    /// as soon as two sibling nodes in the binary tree of parts are decimated, their union is decimated in parallel with other nodes,
    /// and only the border between two halves of the mesh remains for the final decimation of whole mesh region
    bool decimateBetweenParts = true;

    /// if not null, then it contains the faces of each subdivision part on input, which must not overlap,
    /// and after decimation of all parts, the region inside each part is put here;
    /// decimateBetweenParts=true or packMesh=true are not compatible with this option
    std::vector<FaceBitSet> * partFaces = nullptr;

    /// minimum number of faces in one subdivision part for ( subdivideParts > 1 ) mode
    int minFacesInPart = 0;
};

/**
 * \struct MR::DecimateResult
 * \brief Results of MR::decimateMesh
 * \ingroup DecimateGroup
 *
 * \sa \ref decimateMesh
 * \sa \ref resolveMeshDegenerations
 */
struct DecimateResult
{
    int vertsDeleted = 0; ///< Number deleted verts. Same as the number of performed collapses
    int facesDeleted = 0; ///< Number deleted faces
    /// for DecimateStrategy::MinimizeError:
    ///    estimated distance deviation of decimated mesh from the original mesh
    /// for DecimateStrategy::ShortestEdgeFirst:
    ///    the shortest remaining edge in the mesh
    /// if the decimation stopped because no more edges could be collapsed, it is maxError or maxCollapsibleEdgeLen respectively
    float errorIntroduced = 0;
    /// whether the algorithm was cancelled by the callback
    bool cancelled = true;
};

/**
 * \brief Performs mesh simplification in mesh region according to the settings
 * \details A closed tetrahedron is never collapsed in two triangles lying on each other: it is removed completely
 * if its four vertices can be collapsed in one point within maxError, none of its edges is longer than maxCollapsibleEdgeLen,
 * and preCollapse, the limits on deleted faces and vertices, region, fixed boundary vertices, notFlippable and edgesToCollapse permit it;
 * otherwise it is kept whole.
 * \ingroup DecimateGroup
 * \snippet cpp-examples/MeshDecimate.dox.cpp 0
 *
 * \image html decimate/decimate_before.png "Before" width = 350cm
 * \image html decimate/decimate_after.png "After" width = 350cm
 */
MRMESH_API DecimateResult decimateMesh( Mesh & mesh, const DecimateSettings & settings = {} );

/// Performs mesh simplification with per-element attributes according to given settings;
/// \details settings.region limits the simplification like in decimateMesh (whole mesh if null), and face selection is not used as a region;
/// the attributes without values for some mesh elements are padded with default values (see resizeAttributesToMesh)
MRMESH_API DecimateResult decimateObjectMeshData( ObjectMeshData & data, const DecimateSettings & settings );

/// returns the data of decimated mesh given ObjectMesh (which remains unchanged) and decimation parameters
[[nodiscard]] MRMESH_API std::optional<ObjectMeshData> makeDecimatedObjectMeshData( const ObjectMesh & obj, const DecimateSettings & settings,
    DecimateResult * outRes = nullptr );


/**
 * \brief Computes quadratic form at given vertex of the initial surface before decimation
 * \ingroup DecimateGroup
 */
[[nodiscard]] MRMESH_API QuadraticForm3f computeFormAtVertex( const MeshPart & mp, VertId v, float stabilizer, bool angleWeigted, const UndirectedEdgeBitSet * creases = nullptr );

/**
 * \brief Computes quadratic forms at every vertex of mesh part before decimation
 * \ingroup DecimateGroup
 */
[[nodiscard]] MRMESH_API Vector<QuadraticForm3f, VertId> computeFormsAtVertices( const MeshPart & mp, float stabilizer, bool angleWeigted, const UndirectedEdgeBitSet * creases = nullptr );

/**
 * \brief returns given subdivision part of all valid faces;
 * parallel threads shall be able to safely modify these bits because they do not share any block with other parts
 * \ingroup DecimateGroup
 */
[[nodiscard]] MRMESH_API FaceBitSet getSubdividePart( const FaceBitSet & valids, size_t subdivideParts, size_t myPart );

struct ResolveMeshDegenSettings
{
    /// maximum permitted deviation from the original surface
    float maxDeviation = 0;

    /// edges not longer than this value will be collapsed ignoring normals and aspect ratio checks
    float tinyEdgeLength = 0;

    /// Permit edge flips if it does not change dihedral angle more than on this value
    float maxAngleChange = PI_F / 3;

    /// the algorithm will ignore dihedral angle check if one of triangles had aspect ratio equal or more than this value;
    /// and the algorithm will permit temporary increase in aspect ratio after collapse, if before collapse one of the triangles had larger aspect ratio
    float criticalAspectRatio = 10000;

    /// Small stabilizer is important to achieve good results on completely planar mesh parts,
    /// if your mesh is not-planer everywhere, then you can set it to zero
    float stabilizer = 1e-6f;

    /// degenerations will be fixed only in given region, which is updated during the processing
    FaceBitSet * region = nullptr;
};

/**
 * \brief Removes degenerate triangles in a mesh by calling decimateMesh function with appropriate settings
 * \details consider using \ref fixMeshDegeneracies for more complex cases
 * \ingroup DecimateGroup
 * \return true if the mesh has been changed
 *
 * \sa \ref decimateMesh
 */
MRMESH_API bool resolveMeshDegenerations( Mesh & mesh, const ResolveMeshDegenSettings & settings = {} );


struct RemeshSettings
{
    /// the algorithm will try to keep the length of all edges close to this value,
    /// splitting the edges longer than targetEdgeLen, and then eliminating the edges shorter than targetEdgeLen;
    /// the elimination keeps the estimated surface deviation below targetEdgeLen / 2,
    /// so regions curved tighter than about targetEdgeLen / 4 keep more and shorter edges
    float targetEdgeLen = 0.001f;
    /// Maximum number of edge splits allowed during subdivision
    int maxEdgeSplits = 10'000'000;
    /// Improves local mesh triangulation by doing edge flips if it does not change dihedral angle more than on this value
    float maxAngleChangeAfterFlip = 30 * PI_F / 180.0f;
    /// Allows or prohibits splitting and/or collapse boundary edges
    /// it recommended to keep default value here for better quality
    bool frozenBoundary = false;
    /// Maximal shift of a boundary during one edge collapse
    /// only makes sense if `frozenBoundary=false`
    float maxBdShift = FLT_MAX;
    /// This option in subdivision works best for natural surfaces, where all triangles are close to equilateral and have similar area,
    /// and no sharp edges in between
    bool useCurvature = false;
    /// An edge is subdivided only if both its left and right triangles have aspect ratio below or equal to this value.
    /// So this is a maximum aspect ratio of a triangle that can be split on two before Delone optimization.
    /// Please set it to a smaller value only if frozenBoundary==true, otherwise many narrow triangles can appear near border
    float maxSplittableTriAspectRatio = FLT_MAX;
    /// the number of iterations of final relaxation of mesh vertices;
    /// few iterations can give almost perfect uniformity of the vertices and edge lengths but deviate from the original surface
    int finalRelaxIters = 0;
    /// if true prevents the surface from shrinkage after many iterations
    bool finalRelaxNoShrinkage = false;
    /// Region on mesh to be changed, it is updated during the operation
    FaceBitSet * region = nullptr;
    /// Edges specified by this bit-set will never be flipped or collapsed, but they can be replaced during collapse of nearby edges so it is updated during the operation;
    /// also the vertices incident to these edges are excluded from relaxation
    UndirectedEdgeBitSet* notFlippable = nullptr;
    ///  whether to pack mesh at the end
    bool packMesh = false;
    /// if true, then every new vertex after subdivision will be projected on the original mesh (before smoothing);
    /// this does not affect the vertices moved on other stages of the processing
    bool projectOnOriginalMesh = false;
    /// this function is called each time edge (e) is split into (e1->e), but before the ring is made Delone
    std::function<void(EdgeId e1, EdgeId e)> onEdgeSplit;
    /// if valid (e1) is given then dest(e) = dest(e1) and their origins are in different ends of collapsing edge, e1 shall take the place of e
    std::function<void(EdgeId e, EdgeId e1)> onEdgeDel;
    /**
     * \brief The user can provide this optional callback that is invoked immediately before edge collapse;
     * \details It receives the edge being collapsed: its destination vertex will disappear,
     * and its origin vertex will get new position (provided as the second argument) after collapse;
     * If the callback returns false, then the collapse is prohibited
     */
    std::function<bool( EdgeId edgeToCollapse, const Vector3f& newEdgeOrgPos )> preCollapse;
    /// callback to report algorithm progress and cancel it by user request
    ProgressCallback progressCallback;
};
/// Splits too long and eliminates too short edges from the mesh
MRMESH_API bool remesh( Mesh& mesh, const RemeshSettings & settings );

/// \}

} // end namespace MR
