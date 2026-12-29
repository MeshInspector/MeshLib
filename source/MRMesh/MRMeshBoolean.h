#pragma once

#include "MRBooleanOperation.h"
#include "MRContoursCut.h"
#include "MRMesh.h"
#include "MRBitSet.h"
#include "MRExpected.h"
#include <optional>
#include <string>

namespace MR
{

/** \defgroup BooleanGroup Surface Boolean overview
  * \brief Chapter about Constructive Solid Geometry operations
  * 
  * This chapter represents documentation of MeshLib CSG
  */

/// \ingroup BooleanGroup
/// \{

/** \struct MR::BooleanResult
  * \ingroup BooleanGroup
  * \brief Structure contain boolean result
  * 
  * This structure store result mesh of MR::boolean or some error info
  */
struct BooleanResult
{    
    /// Result mesh of boolean operation, if error occurred it would be empty
    Mesh mesh;
    /// If input contours have intersections, this face bit set presents faces of mesh `A` on which contours intersect
    FaceBitSet meshABadContourFaces;
    /// If input contours have intersections, this face bit set presents faces of mesh `B` on which contours intersect
    FaceBitSet meshBBadContourFaces;
    /// Holds error message, empty if boolean succeed
    std::string errorString;
    /// Returns true if boolean succeed, false otherwise
    bool valid() const { return errorString.empty(); }
    Mesh& operator*() { return mesh; }
    const Mesh& operator*() const { return mesh; }
    Mesh* operator->() { return &mesh; }
    const Mesh* operator->() const { return &mesh; }
    operator bool()const { return valid(); }
};

/** \brief Performs CSG operation on two meshes
* 
  * \ingroup BooleanGroup
  * Makes new mesh - result of boolean operation on mesh `A` and mesh `B`
  * \snippet cpp-examples/MeshBoolean.dox.cpp 0
  *
  * \param meshA Input mesh `A`
  * \param meshB Input mesh `B`
  * \param operation CSG operation to perform
  * \param rigidB2A Transform from mesh `B` space to mesh `A` space
  * \param mapper Optional output structure to map mesh `A` and mesh `B` topology to result mesh topology
  * 
  * \note Input meshes should have no self-intersections in intersecting zone
  * \note If meshes are not closed in intersecting zone some boolean operations are not allowed (as far as input meshes interior and exterior cannot be determined)
  */
MR_BIND_OVERLOAD_SUFFIX(withXf) MRMESH_API BooleanResult boolean( const Mesh& meshA, const Mesh& meshB, BooleanOperation operation,
                                  const AffineXf3f* rigidB2A, BooleanResultMapper* mapper = nullptr, ProgressCallback cb = {} );
// no version of the function with rvalue-referenced meshes, because meshes' copies are currently used for sorting intersections


/// a mesh of the boolean and its contours of intersection with the other mesh before the cut, with the boolean's data for an exact cut;
/// the contours can include lone ones (inside one face, crossing none of its edges), which cutMesh connects exactly only given
/// the boolean's sorting data, see sortData
struct BooleanPreCutResult
{
    Mesh mesh;
    OneMeshContours contours;

    /// the boolean's ordered intersections of both meshes, without the closed contours of two points
    ContinuousContours intersections;

    /// the boolean's conversion of the coordinates of both meshes to integers
    ConvertToIntVector toInt;

    /// a copy of the boolean's transformation from mesh B to mesh A
    std::optional<AffineXf3f> rigidB2A;

    /// the number of vertices of mesh A before any cut
    size_t meshAVertsNum = 0;

    /// whether mesh is mesh A of the boolean
    bool isMeshA = false;

    /// the data to pass cutMesh( mesh, contours ) in CutMeshParameters::sortData for the boolean's exact cut, where otherMesh is the other mesh
    /// of the boolean as it was passed to it; the result points into this struct and otherMesh, so both must outlive its use
    [[nodiscard]] SortIntersectionsData sortData( const Mesh& otherMesh ) const
        { return { otherMesh, intersections, toInt, rigidB2A ? &*rigidB2A : nullptr, meshAVertsNum, !isMeshA }; }
};

/** \struct MR::BooleanResult
  * \ingroup BooleanGroup
  * \brief Structure with parameters for boolean call
  */
struct BooleanParameters
{
    /// Transform from mesh `B` space to mesh `A` space
    const AffineXf3f* rigidB2A = nullptr;
    
    /// Optional output structure to map mesh `A` and mesh `B` topology to result mesh topology
    BooleanResultMapper* mapper = nullptr;
    
    /// Optional precut output of meshA, if present - does not perform boolean and just return them
    BooleanPreCutResult* outPreCutA = nullptr;
    
    /// Optional precut output of meshB, if present - does not perform boolean and just return them
    BooleanPreCutResult* outPreCutB = nullptr;
    
    /// Optional output cut edges of booleaned meshes;
    /// if collapseZeroLengthEdges or collapseTinyEdges is set, then a loop can pass one edge there and back after the collapse,
    /// and the loops with all edges deleted by the collapse are not returned
    std::vector<EdgeLoop>* outCutEdges = nullptr;
    
    /// By default produce valid operation on disconnected components
    /// if set merge all non-intersecting components
    bool mergeAllNonIntersectingComponents = false;
    
    /// If this option is enabled boolean will try to cut meshes even if there are self-intersections in intersecting area
    /// if enabled returned meshes will not be stitched but merged, consider \ref MR::MeshBuilder::uniteCloseVertices and \ref MR::fillHoles afterwards
    /// \warning not recommended in most cases
    bool forceCut = false;

    /// Optional float-to-int converters in the space of mesh `A`, see getCoordinateConverters;
    /// by default they are made for the common box of both meshes; the vertices of the result are rounded to their integer grid,
    /// so a chain of booleans with the same converters does not move the vertices already rounded by the previous booleans;
    /// returns an error if a mesh is out of the integer range of the converters
    const CoordinateConverters* converters = nullptr;

    /// if true, the edges of the result with both ends at the same point (e.g. cut vertices rounded to one point of the integer grid) are collapsed
    /// where it keeps the mesh manifold; this moves no point and deletes only triangles of zero area, and a vertex merged into another one is mapped to it;
    /// only the edges at the cuts are checked (all edges if forceCut is set), so zero-length edges can remain elsewhere;
    /// if both this and collapseTinyEdges are false, no edges are collapsed, and the next boolean with the result can fail because of them
    bool collapseZeroLengthEdges = true;

    /// if true, not only zero-length edges are collapsed as described above (whatever collapseZeroLengthEdges is), but also the edges with the length
    /// of only a few last digits of float coordinates; the remaining vertices do not move;
    /// together with flipNeedles it is recommended for long chains of booleans, where new cuts pass almost exactly via the vertices and edges of old cuts
    bool collapseTinyEdges = false;

    /// if true, the longest edges of needle triangles at the cuts (everywhere if forceCut is set) are flipped, except for the cut edges;
    /// a triangle is a needle if its height is only a few last digits of float coordinates, and the surface deviates within the same limit;
    /// this moves no point, but \ref BooleanResultMapper::Maps::cut2origin changes for the needles, and flipped edges have no counterparts in the original meshes
    bool flipNeedles = false;

    ProgressCallback cb = {};
};

/// constructs the AABB trees of the whole meshes if they are not cached yet and caches them in the meshes,
/// so that the next calls of Boolean with the same meshes are faster
MR_BIND_OVERLOAD_SUFFIX() MRMESH_API BooleanResult boolean( const Mesh& meshA, const Mesh& meshB, BooleanOperation operation,
                                  const BooleanParameters& params = {} );
/// consumes the meshes; if a mesh has no cached AABB tree and only a small part of it is near the other mesh,
/// then only a temporary tree of that part is constructed, which is much faster
MR_BIND_OVERLOAD_SUFFIX(move) MRMESH_API BooleanResult boolean( Mesh&& meshA, Mesh&& meshB, BooleanOperation operation,
                                  const BooleanParameters& params = {} );
/// keeps meshA as the first overload does (its whole tree is cached in it) and consumes meshB as the second one does
MR_BIND_OVERLOAD_SUFFIX(moveB) MRMESH_API BooleanResult boolean( const Mesh& meshA, Mesh&& meshB, BooleanOperation operation,
                                  const BooleanParameters& params = {} );
/// consumes meshA as the second overload does and keeps meshB as the first one does (its whole tree is cached in it),
/// e.g. for many subtractions of the same small mesh in different positions from a large mesh
MR_BIND_OVERLOAD_SUFFIX(moveA) MRMESH_API BooleanResult boolean( Mesh&& meshA, const Mesh& meshB, BooleanOperation operation,
                                  const BooleanParameters& params = {} );

/// calls boolean in force mode, also unites close vertices and fills holes afterwards
/// \note expects closed mesh on input, and fills all holes
/// \warning params.mapper might be not correctly updated when new holes are filled
MRMESH_API BooleanResult forceBoolean( const Mesh& meshA, const Mesh& meshB, BooleanOperation operation,
                                  const BooleanParameters& params = {} );


/// performs boolean operation on a mesh of triangles with itself, cutting its self-intersection contours and flipping their connectivity;
/// the contours may cross one another where three sheets of the mesh meet at a point (nested intersections);
/// all parts without volume of two triangles with the same vertices glued along two edges (fins) or all three are eliminated first,
/// also those that cross nothing (see eliminateDoubleTris), and fins with no faces beyond both third edges are deleted whole;
/// then all edges but one of every multiple edge are split at their middles (see fixMultipleEdges).
/// If none of these fixes is needed, the AABB tree of the mesh is constructed (if not cached yet) and stays cached in it for later calls.
/// This function is experimental and likely to change signature and/or behavior in future 
/// \param new2Old optional output, set on success: for every valid face of the result, the face of the input mesh that it is or is a part of;
/// the faces with new ids (not less than the face size of the input mesh) are the parts of the cut input faces,
/// or of those split at the multiple edges, which keep their ids for one part
MRMESH_API Expected<Mesh> selfBoolean( const Mesh& mesh, FaceMap* new2Old = nullptr );

/// returns intersection contours of given meshes; can return none for crossing meshes if one of them has a face that is not a triangle
MRMESH_API Contours3f findIntersectionContours( const Mesh& meshA, const Mesh& meshB, const AffineXf3f* rigidB2A = nullptr );

/// vertices and points representing mesh intersection result
struct BooleanResultPoints
{
    VertBitSet meshAVerts;
    VertBitSet meshBVerts;
    std::vector<Vector3f> intersectionPoints;
};

/** \brief Returns the points of mesh boolean's result mesh
 *
 * \ingroup BooleanGroup
 * Returns vertices and intersection points of mesh that is result of boolean operation of mesh `A` and mesh `B`.
 * Calls boolean() and returns only the points, for cases where the mesh topology can be ignored (bounding box, convex hull, etc.)
 * If boolean() merges several input vertices in one (see BooleanParameters::collapseZeroLengthEdges), all of them are returned
 * \param meshA Input mesh `A`
 * \param meshB Input mesh `B`
 * \param operation Boolean operation to perform
 * \param rigidB2A Transform from mesh `B` space to mesh `A` space
 */
 [[deprecated( "Use boolean() with BooleanResultMapper" )]]
 MRMESH_API Expected<BooleanResultPoints,std::string> getBooleanPoints( const Mesh& meshA, const Mesh& meshB, BooleanOperation operation,
                                                               const AffineXf3f* rigidB2A = nullptr );


/// converts all vertices of the mesh first in integer-coordinates, and then back in float-coordinates;
/// this is necessary to avoid small self-intersections near newly introduced vertices on cut-contours;
/// this actually sligntly moves only small perentage of vertices near x=0 or y=0 or z=0 planes, where float-precision is higher than int-precision;
/// newly introduced vertices on cut-contours are also converted, but we expected that they remain unchanged due to idempotent property of the conversion
MRMESH_API void convertIntFloatAllVerts( Mesh & mesh, const CoordinateConverters& conv );

/// \}

} // end namespace MR
