#pragma once

#include "MRBitSet.h"
#include "MRVector.h"
#include "MRExpected.h"
#include "MRId.h"
#include "MRPch/MRBindingMacros.h"
#include <array>

namespace MR
{

/// \addtogroup BooleanGroup
/// \{

/**
  * Enum class of available CSG operations
  * \image html boolean/no_bool.png "Two separate meshes" width = 300cm
  * \sa \ref MR::boolean
  */
enum class BooleanOperation
{
    /// Part of mesh `A` that is inside of mesh `B`
    /// \image html boolean/inside_a.png "Inside A" width = 300cm
    InsideA,
    /// Part of mesh `B` that is inside of mesh `A`
    /// \image html boolean/inside_b.png "Inside B" width = 300cm
    InsideB,
    /// Part of mesh `A` that is outside of mesh `B`
    /// \image html boolean/outside_a.png "Outside A" width = 300cm
    OutsideA,
    /// Part of mesh `B` that is outside of mesh `A`
    /// \image html boolean/outside_b.png "Outside B" width = 300cm
    OutsideB,
    /// Union surface of two meshes (outside parts)
    /// \image html boolean/union.png "Union" width = 300cm
    Union,
    /// Intersection surface of two meshes (inside parts)
    /// \image html boolean/intersection.png "Intersection" width = 300cm
    Intersection,
    /// Surface of mesh `B` - surface of mesh `A` (outside `B` - inside `A`)
    /// \image html boolean/b-a.png "Difference B-A" width = 300cm
    DifferenceBA,
    /// Surface of mesh `A` - surface of mesh `B` (outside `A` - inside `B`)
    /// \image html boolean/a-b.png "Difference A-B" width = 300cm
    DifferenceAB,

    Count ///< not a valid operation
};

/** \struct MR::BooleanResultMapper
  * \brief Structure to map old mesh BitSets to new
  * \details Structure to easily map topology of MR::boolean input meshes to result mesh
  *
  * This structure allows to map faces, vertices and edges of mesh `A` and mesh `B` input of MR::boolean to result mesh topology primitives
  * \snippet cpp-examples/MeshBoolean.dox.cpp 1
  * \snippet cpp-examples/MeshBoolean.dox.cpp 2
  * \sa \ref MR::boolean
  */
struct BooleanResultMapper
{
    /// Input object index enum
    enum class MapObject { A, B, Count };

    BooleanResultMapper() = default;

    /// Returns faces bitset of result mesh corresponding input one
    MRMESH_API FaceBitSet map( const FaceBitSet& oldBS, MapObject obj ) const;

    /// Returns vertices bitset of result mesh corresponding input one
    MRMESH_API VertBitSet map( const VertBitSet& oldBS, MapObject obj ) const;

    /// Returns edges bitset of result mesh corresponding input one
    MRMESH_API EdgeBitSet map( const EdgeBitSet& oldBS, MapObject obj ) const;

    /// Returns undirected edges bitset of result mesh corresponding input one
    MRMESH_API UndirectedEdgeBitSet map( const UndirectedEdgeBitSet& oldBS, MapObject obj ) const;

    /// Returns only new faces that are created during boolean operation,
    /// including both faces of each edge flipped because of BooleanParameters::fixTinyDegeneracies
    MRMESH_API FaceBitSet newFaces() const;

    /// returns updated oldBS leaving only faces that has corresponding ones in result mesh
    MRMESH_API FaceBitSet filteredOldFaceBitSet( const FaceBitSet& oldBS, MapObject obj ) const;

    /// returns map: new_face_id->old_obj_face_id for faces from \param obj
    [[nodiscard]] MRMESH_API FaceMap getNew2OldFaceMap( MapObject obj ) const;

    struct Maps
    {
        /// "after cut" faces to "origin" faces
        /// this map is not 1-1, but N-1;
        /// if an edge of a needle face was flipped (see BooleanParameters::fixTinyDegeneracies), then the needle maps to the origin of the other face of the edge
        FaceMap cut2origin;
        /// "after cut" faces to "after stitch" faces (1-1)
        FaceMap cut2newFaces;
        /// "after cut" faces changed by the flips of their edges (see BooleanParameters::fixTinyDegeneracies), including not cut ones
        FaceBitSet flippedFaces;
        /// "origin" edges to "after stitch" edges
        /// this map is 1-1, but N-1 after the collapse of zero-length or tiny edges: two edges of a deleted triangle map to one edge;
        /// a flipped edge maps to invalid edge
        WholeEdgeMap old2newEdges;
        /// "origin" vertices to "after stitch" vertices
        /// this map is 1-1, but N-1 after the collapse of zero-length or tiny edges: a merged vertex maps to the remaining one
        VertMap old2newVerts;
    };
    std::array<Maps, size_t( MapObject::Count )> maps;

    [[nodiscard]] const Maps& getMaps( MapObject index ) const { return maps[ int( index ) ]; }
};

/// Parameters will be useful if specified
struct BooleanInternalParameters
{
    /// Instance of original mesh with tree for better speed
    const Mesh* originalMeshA{ nullptr };
    /// Instance of original mesh with tree for better speed
    const Mesh* originalMeshB{ nullptr };
    /// Optional output cut edges of booleaned meshes
    std::vector<EdgeLoop>* optionalOutCut{ nullptr };
    /// If true uses graphcut for inside/outside separation
    bool graphCutSeparation{ false };
    /// Float-to-int converters of both meshes in the space of mesh A; if given, the inside/outside
    /// test of the components without cuts is made by the precise orient3d predicate
    const CoordinateConverters* converters{ nullptr };
};

/// Perform boolean operation on cut meshes
/// \return mesh in space of meshA or error.
/// \note: actually this function is meant to be internal, use "boolean" instead
MRMESH_API Expected<Mesh> doBooleanOperation( Mesh&& meshACut, Mesh&& meshBCut,
    std::vector<EdgePath>&& cutEdgesA, std::vector<EdgePath>&& cutEdgesB,
    BooleanOperation operation, const AffineXf3f* rigidB2A = nullptr,
    BooleanResultMapper* mapper = nullptr,
    bool mergeAllNonIntersectingComponents = false,
    const BooleanInternalParameters& intParams = {} );

/// internal version of \ref selfBoolean; with \p onlyWindingBoundary, the mesh must be closed, and only the boundary of the union of its solids is kept
/// (see \ref findWindingBoundary), which can include parts without volume between coincident surfaces
MR_BIND_IGNORE MRMESH_API Expected<Mesh> doSelfBoolean( const Mesh& mesh, FaceMap* new2Old, bool onlyWindingBoundary );

/// returns the faces of a closed mesh, cut along its self-intersections, that bound the union of its solids:
/// with winding number 0 in front of them and 1 behind; surfaces that touch or coincide are told apart by the exact predicates, as in the cut
/// \param src the mesh before the cut, without multiple edges and vertices of degree 2
/// \param cut the mesh after \ref cutMesh, or in the call of \ref CutMeshParameters::facesToSkip from it
/// \param paths \ref CutMeshResult::resultCut of this cut: the contours of all crossings on both sheets, the open ones prolonged to the vertices where they end
/// \param new2Old \ref CutMeshParameters::new2OldMap of this cut
/// \param converters used to find the self-intersections
/// \note: actually this function is meant to be internal
MR_BIND_IGNORE MRMESH_API FaceBitSet findWindingBoundary( const Mesh& src, const Mesh& cut, const std::vector<EdgePath>& paths,
    const FaceMap& new2Old, const CoordinateConverters& converters );

/// \}

} //namespace MR
