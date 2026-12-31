#pragma once

#include "MRFaceFace.h"
#include "MRMeshPart.h"
#include "MRProgressCallback.h"
#include "MRExpected.h"

namespace MR
{

/// \addtogroup AABBTreeGroup
/// \{

/**
 * \brief finds all pairs of colliding triangles from two meshes or two mesh regions
 * \param rigidB2A rigid transformation from B-mesh space to A mesh space, nullptr considered as identity transformation
 * \param firstIntersectionOnly if true then the function returns at most one pair of intersecting triangles (the same in every run),
 *        testing the triangles during the tree traversal and stopping it as soon as an intersection is found
 */
[[nodiscard]] MRMESH_API std::vector<FaceFace> findCollidingTriangles( const MeshPart & a, const MeshPart & b, 
    const AffineXf3f * rigidB2A = nullptr, bool firstIntersectionOnly = false );

/// the same as \ref findCollidingTriangles, but returns one bite set per mesh with colliding triangles
[[nodiscard]] MRMESH_API std::pair<FaceBitSet, FaceBitSet> findCollidingTriangleBitsets( const MeshPart& a, const MeshPart& b,
    const AffineXf3f* rigidB2A = nullptr );

/// finds all pairs (or the fact of any self-collision) of colliding triangles from one mesh or a region
MR_BIND_OVERLOAD_SUFFIX(outPairs) [[nodiscard]] MRMESH_API Expected<bool> findSelfCollidingTriangles( const MeshPart& mp,
    std::vector<FaceFace>* outCollidingPairs, ///< if nullptr then the algorithm returns with true as soon as first collision is found
    ProgressCallback cb = {},
    const Face2RegionMap* regionMap = nullptr, ///< if regionMap is provided then only self-intersections within a region are returned
    bool touchIsIntersection = false ); ///< if true then treat touching faces as self-intersections too

/// finds all pairs of colliding triangles from one mesh or a region
MR_BIND_OVERLOAD_SUFFIX() [[nodiscard]] MRMESH_API Expected<std::vector<FaceFace>> findSelfCollidingTriangles( const MeshPart& mp, ProgressCallback cb = {},
    const Face2RegionMap * regionMap = nullptr, ///< if regionMap is provided then only self-intersections within a region are returned
    bool touchIsIntersection = false ); ///< if true then treat touching faces as self-intersections too

/// the same \ref findSelfCollidingTriangles but returns the union of all self-intersecting faces
[[nodiscard]] MRMESH_API Expected<FaceBitSet> findSelfCollidingTrianglesBS( const MeshPart & mp, ProgressCallback cb = {},
    const Face2RegionMap* regionMap = nullptr, ///< if regionMap is provided then only self-intersections within a region are returned
    bool touchIsIntersection = false ); ///< if true then treat touching faces as self-intersections too

/// returns whether some triangles of the mesh or of the region cross or touch each other (as \ref findSelfCollidingTriangles with touchIsIntersection = true),
/// but does not count the contacts of a degenerate triangle (aspect ratio at least 1e5) with its neighbors and between these neighbors,
/// because they lie on one another if the triangle has zero area; the neighbors folded onto each other with opposite orientations are still counted.
/// The degenerate triangles outside the region are not considered, so the contacts of their neighbors in the region are counted
[[nodiscard]] MRMESH_API Expected<bool> hasSelfCollisionsOrTouches( const MeshPart& mp, const ProgressCallback& progress = {} );

/**
 * \brief checks that arbitrary mesh part A is inside of closed mesh part B
 * \param rigidB2A rigid transformation from B-mesh space to A mesh space, nullptr considered as identity transformation
 */
[[nodiscard]] MRMESH_API bool isInside( const MeshPart & a, const MeshPart & b, const AffineXf3f * rigidB2A = nullptr );

/**
 * \brief checks that arbitrary mesh part A is inside of closed mesh part B
 * The version of `isInside` without collision check; it is user's responsibility to guarantee that the meshes don't collide
 * If B is open, A is outside of B when the point of A tested projects on the boundary of B
 * \param rigidB2A rigid transformation from B-mesh space to A mesh space, nullptr considered as identity transformation
 */
[[nodiscard]] MRMESH_API bool isNonIntersectingInside( const MeshPart & a, const MeshPart & b, const AffineXf3f * rigidB2A = nullptr );

/**
 * \brief checks that arbitrary mesh A part (whole part is represented by one face `partFace`) is inside of closed mesh part B
 * The version of `isInside` without collision check; it is user's responsibility to guarantee that the meshes don't collide
 * If B is open, A is outside of B when the point of A tested projects on the boundary of B
 * \param rigidB2A rigid transformation from B-mesh space to A mesh space, nullptr considered as identity transformation
 */
[[nodiscard]] MRMESH_API bool isNonIntersectingInside( const Mesh& a, FaceId partFace, const MeshPart& b, const AffineXf3f* rigidB2A = nullptr );

/**
 * \brief checks that arbitrary mesh A part (whole part is represented by one face `partFace`) is inside of closed mesh part B
 * The version of `isNonIntersectingInside` deciding by the precise orient3d predicate, which is never undefined,
 * unlike the sign of the distance in the area where the meshes touch one another
 * If B is open, A is outside of B when the vertex of A tested projects on the boundary of B
 * \param conv float-to-int converter valid for the points of both meshes after the transformations below
 * \param aVertShift the value added to the vertex ids of mesh a, and \param bVertShift - of mesh b;
 * the shifted ids must be distinct, and every call on the same meshes must shift them equally,
 * because the simulation of simplicity of orient3d depends on them
 * \param xfA transformation of mesh a into the space of conv, nullptr considered as identity transformation
 * \param xfB transformation of mesh b into the space of conv, nullptr considered as identity transformation
 */
[[nodiscard]] MRMESH_API bool isNonIntersectingInsidePrecise( const Mesh& a, FaceId partFace, const MeshPart& b,
    const CoordinateConverters& conv, int aVertShift, int bVertShift,
    const AffineXf3f* xfA = nullptr, const AffineXf3f* xfB = nullptr );

/// \}

} // namespace MR
