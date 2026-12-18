#pragma once

#include "MRId.h"
#include "MRMeshPart.h"
#include "MRPrecisePredicates3.h"
#include "MRVector.h"

#include <functional>

namespace MR
{

/// \addtogroup AABBTreeGroup
/// \{

/// edge from one mesh and triangle from another mesh
struct EdgeTri
{
    EdgeId edge;
    FaceId tri;
    EdgeTri() = default;
    EdgeTri( EdgeId e, FaceId t ) : edge( e ), tri( t ) { }

    friend bool operator==( const EdgeTri& a, const EdgeTri& b ) { return a.edge.undirected() == b.edge.undirected() && a.tri == b.tri; }
};

/// if isEdgeATriB() == true,  then stores edge from mesh A and triangle from mesh B
/// if isEdgeATriB() == false, then stores edge from mesh B and triangle from mesh A
struct VarEdgeTri
{
    EdgeId edge;
    struct FlaggedTri
    {
        unsigned int isEdgeATriB : 1 = 0;
        unsigned int face : 31 = 0;
        friend bool operator==( const FlaggedTri&, const FlaggedTri& ) = default;
    } flaggedTri;

    [[nodiscard]] FaceId tri() const { return FaceId( flaggedTri.face ); }
    [[nodiscard]] bool isEdgeATriB() const { return bool( flaggedTri.isEdgeATriB ); }
    [[nodiscard]] EdgeTri edgeTri() const { return EdgeTri( edge, tri() ); }

    [[nodiscard]] bool valid() const { return edge.valid(); }
    [[nodiscard]] explicit operator bool() const { return edge.valid(); }

    VarEdgeTri() = default;
    VarEdgeTri( bool isEdgeATriB, EdgeId e, FaceId t )
    {
        assert( t.valid() );
        edge = e;
        flaggedTri.isEdgeATriB = isEdgeATriB;
        flaggedTri.face = t;
    }
    VarEdgeTri( bool isEdgeATriB, const EdgeTri& et ) : VarEdgeTri( isEdgeATriB, et.edge, et.tri ) {}

    [[nodiscard]] friend bool operator==( const VarEdgeTri&, const VarEdgeTri& ) = default;
};
static_assert( sizeof( VarEdgeTri ) == 8 );

/// In each VarEdgeTri = pair of (intersected edge, intersected triangle), the intersected edge
/// is directed from negative half-space of the intersected triangle B to its positive half-space
using PreciseCollisionResult = Vector<VarEdgeTri>;

/**
 * \brief finds all pairs of colliding edges from one mesh and triangle from another mesh
 * \param rigidB2A rigid transformation from B-mesh space to A mesh space, nullptr considered as identity transformation
 * \param anyIntersection if true then the function returns as fast as it finds any intersection
 */
MR_BIND_OVERLOAD_SUFFIX() MRMESH_API PreciseCollisionResult findCollidingEdgeTrisPrecise( const MeshPart & a, const MeshPart & b,
    ConvertToIntVector conv, const AffineXf3f* rigidB2A = nullptr, bool anyIntersection = false );

/**
 * \brief the same with the trees given by the caller instead of the cached trees of the meshes
 * \param aTree, bTree each tree must contain at least all the faces of its mesh that can collide with the other mesh,
 * e.g. it can be a temporary tree of only the faces near the other mesh, which is much faster to construct than the tree of the whole mesh;
 * then give these faces as the region of the mesh part too, otherwise an edge is missed if its other triangle is not in the tree
 */
MR_BIND_IGNORE MRMESH_API PreciseCollisionResult findCollidingEdgeTrisPrecise( const MeshPart & a, const AABBTree & aTree, const MeshPart & b, const AABBTree & bTree,
    ConvertToIntVector conv, const AffineXf3f* rigidB2A = nullptr, bool anyIntersection = false );

/**
 * \brief updates the result of findCollidingEdgeTrisPrecise( a, b, conv, rigidB2A ) after some faces or edges of the meshes were split
 * (e.g. in subdivideLoneContours) with no other changes in the meshes: removes all intersections with the triangles around new vertices
 * (the split triangles and their new parts) and with their edges, and finds them again,
 * which is much faster than new search if few faces were split, but slower if many were split:
 * so if more than 1/32 of all vertices are new, the function makes new search instead;
 * the AABB trees of the meshes must be updated after the splits (e.g. by Mesh::updateCachesAfterSplits) or invalidated
 * \param res the result of findCollidingEdgeTrisPrecise with the same conv and rigidB2A before the splits
 * \param aFirstNewVert (bFirstNewVert) all vertices of mesh A (B) with this or larger ids appeared in the splits
 */
[[deprecated( "cutMesh connects lone contours itself, and the boolean no longer uses this" )]]
MRMESH_API void updateCollidingEdgeTrisPrecise( PreciseCollisionResult & res,
    const Mesh & a, VertId aFirstNewVert, const Mesh & b, VertId bFirstNewVert,
    ConvertToIntVector conv, const AffineXf3f* rigidB2A = nullptr );

/**
 * \brief finds all pairs of colliding edges and triangle within one mesh
 * \param anyIntersection if true then the function returns as fast as it finds any intersection
 * \param rigidB2A rigid transformation from B-mesh space to A mesh space, nullptr considered as identity transformation, might be useful to obtain same result as in boolean operation would for mesh B
 * \param aVertSizes used in float to int conversion, might be useful to obtain same result as in boolean operation would for mesh B
 */
MRMESH_API std::vector<EdgeTri> findSelfCollidingEdgeTrisPrecise( const MeshPart& mp,
    ConvertToIntVector conv, bool anyIntersection = false, const AffineXf3f* rigidB2A = nullptr, int aVertSizes = 0 );

/// finds all intersections between every given edge from A and given triangles from B
MR_BIND_OVERLOAD_SUFFIX(edgesA) MRMESH_API std::vector<EdgeTri> findCollidingEdgeTrisPrecise( 
    const Mesh & a, const std::vector<EdgeId> & edgesA,
    const Mesh & b, const std::vector<FaceId> & facesB,
    ConvertToIntVector conv, const AffineXf3f * rigidB2A = nullptr );

/// finds all intersections between every given triangle from A and given edge from B
MR_BIND_OVERLOAD_SUFFIX(facesA) MRMESH_API std::vector<EdgeTri> findCollidingEdgeTrisPrecise( 
    const Mesh & a, const std::vector<FaceId> & facesA,
    const Mesh & b, const std::vector<EdgeId> & edgesB,
    ConvertToIntVector conv, const AffineXf3f * rigidB2A = nullptr );

/**
 * \brief creates simple converters from Vector3f to Vector3i and back in mesh part area range
 */
MR_BIND_OVERLOAD_SUFFIX(onePart) MRMESH_API CoordinateConverters getVectorConverters( const MeshPart& a );

/**
 * \brief creates simple converters from Vector3f to Vector3i and back in mesh parts area range
 * \param rigidB2A rigid transformation from B-mesh space to A mesh space, nullptr considered as identity transformation
 */
MR_BIND_OVERLOAD_SUFFIX() MRMESH_API CoordinateConverters getVectorConverters( const MeshPart& a, const MeshPart& b,
    const AffineXf3f* rigidB2A = nullptr );

/// \}

} // namespace MR
