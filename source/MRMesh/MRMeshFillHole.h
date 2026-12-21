#pragma once

#include "MRMeshFwd.h"
#include "MRMeshMetrics.h"
#include "MRId.h"
#include "MRHoleFillPlan.h"
#include "MRFunctional.h"
#include <functional>
#include <memory>

namespace MR
{

/** \defgroup FillHoleGroup Fill/Stitch Holes overview
  * \brief This chapter represents documentation about hole triangulations or stitching two holes
  * \ingroup MeshAlgorithmGroup
  * \{
  */

/** \struct MR::FillHoleParams
  * \brief Parameters structure for MR::fillHole\n
  * Structure has some options to control MR::fillHole
  * 
  * \sa \ref fillHole
  * \sa \ref FillHoleMetric
  */
struct FillHoleParams
{
    /** Specifies triangulation metric\n
      * default for MR::fillHole: getCircumscribedFillMetric\n
      * \sa \ref FillHoleMetric
      */
    FillHoleMetric metric;

    /** If true, hole filling will minimize the sum of metrics including boundary edges,
    *   where one triangle was present before hole filling, and another is added during hole filling.
    *   This makes boundary edges same smooth as inner edges of the patch.
    *   If false, edge metric will not be applied to boundary edges, and the patch tends to make a sharper turn there.
    */
    bool smoothBd{ true };

    /// If not nullptr accumulate new faces
    FaceBitSet* outNewFaces{ nullptr };

    /** If Strong makes additional efforts to avoid creating multiple edges, 
      * in some rare cases it is not possible (cases with extremely bad topology), 
      * if you faced one try to use \ref MR::duplicateMultiHoleVertices before \ref MR::fillHole
      * 
      * If Simple avoid creating edges that already exist in topology (default)
      * 
      * If None do not avoid multiple edges
      */
    enum class MultipleEdgesResolveMode
    {
        None,
        Simple,
        Strong
    } multipleEdgesResolveMode{ MultipleEdgesResolveMode::Simple };

    /** If true creates degenerate faces band around hole to have sharp angle visualization
      * \warning This flag bad for result topology, most likely you do not need it
      */
    bool makeDegenerateBand{ false };

    /** The maximum number of polygon subdivisions on a triangle and two smaller polygons,
      * must be 2 or larger
      */
    int maxPolygonSubdivisions{ 20 };

    /** Input/output value, if it is present: 
      * returns true if triangulation was bad and do not actually fill hole, 
      * if triangulation is ok returns false; 
      * if it is not present fill hole trivially in case of bad triangulation, (or leaves bad triangulation, depending on metric)
      */
    bool* stopBeforeBadTriangulation{ nullptr };
};

/** \struct MR::StitchHolesParams
  * \brief Parameters structure for MR::stitchHoles\n
  * Structure has some options to control MR::stitchHoles
  *
  * \sa \ref stitchHoles
  * \sa \ref FillHoleMetric
  */
struct StitchHolesParams
{
    /** Specifies triangulation metric\n
      * default for MR::stitchHoles: getComplexStitchMetric
      * \sa \ref FillHoleMetric
      */
    FillHoleMetric metric;
    /// If not nullptr accumulate new faces
    FaceBitSet* outNewFaces{ nullptr };
};

/** \brief Stitches two holes in Mesh\n
  *
  * Build cylindrical patch to fill space between two holes represented by one of their edges each,\n
  * default metric: ComplexStitchMetric
  *
  * \image html fill/before_stitch.png "Before" width = 250cm
  * \image html fill/stitch.png "After" width = 250cm
  * 
  * Next picture show, how newly generated faces can be smoothed
  * \ref MR::positionVertsSmoothly
  * \ref MR::subdivideMesh
  * \image html fill/stitch_smooth.png "Stitch with smooth" width = 250cm
  * 
  * \snippet cpp-examples/MeshStitchHole.dox.cpp 0
  * 
  * \param mesh mesh with hole
  * \param a EdgeId which represents 1st hole (should not have valid left FaceId)
  * \param b EdgeId which represents 2nd hole (should not have valid left FaceId)
  * \param params parameters of holes stitching
  *
  * \sa \ref fillHole
  * \sa \ref StitchHolesParams
  */
MR_BIND_OVERLOAD_SUFFIX() MRMESH_API void stitchHoles( Mesh& mesh, EdgeId a, EdgeId b, const StitchHolesParams& params = {} );
[[deprecated( "Use stitchHoles( mesh, a, b, params )" )]]
MRMESH_API void buildCylinderBetweenTwoHoles( Mesh & mesh, EdgeId a, EdgeId b, const StitchHolesParams& params = {} );

/// this version finds holes in the mesh by itself and returns false if they are not found
MR_BIND_OVERLOAD_SUFFIX(auto) MRMESH_API bool stitchHoles( Mesh& mesh, const StitchHolesParams& params = {} );
[[deprecated( "Use stitchHoles( mesh, params )" )]]
MRMESH_API bool buildCylinderBetweenTwoHoles( Mesh & mesh, const StitchHolesParams& params = {} );


/** \brief Fills hole in mesh\n
  * 
  * Fills given hole represented by one of its edges (having no valid left face),\n
  * uses fillHoleTrivially if cannot fill hole without multiple edges,\n
  * default metric: CircumscribedFillMetric
  * 
  * \image html fill/before_fill.png "Before" width = 250cm
  * \image html fill/fill.png "After" width = 250cm
  *
  * Next picture show, how newly generated faces can be smoothed
  * \ref MR::positionVertsSmoothly
  * \ref MR::subdivideMesh
  * \image html fill/fill_smooth.png "Fill with smooth" width = 250cm
  * 
  * \param mesh mesh with hole
  * \param a EdgeId which represents hole (should not have valid left FaceId)
  * \param params parameters of hole filling
  * 
  * \sa \ref stitchHoles
  * \sa \ref fillHoleTrivially
  * \sa \ref FillHoleParams
  */
MRMESH_API void fillHole( Mesh& mesh, EdgeId a, const FillHoleParams& params = {} );

/// fill all holes given by their representative edges in \param as
MRMESH_API void fillHoles( Mesh& mesh, const std::vector<EdgeId> & as, const FillHoleParams& params = {} );

/// returns true if given loop is a boundary of one hole in given mesh topology:
/// * every edge in the loop does not have left face,
/// * next/prev edges in the loop are related as follows: next = topology.prev( prev.sym() )
/// if the function returns true, then any edge from the loop passed to \ref fillHole will fill the same hole
[[nodiscard]] MRMESH_API bool isHoleBd( const MeshTopology & topology, const EdgeLoop & loop );

/// prepares the plan how to triangulate the face or hole to the left of (e) (not filling it immediately),
/// several getHoleFillPlan can work in parallel
[[nodiscard]] MRMESH_API HoleFillPlan getHoleFillPlan( const Mesh& mesh, EdgeId e, const FillHoleParams& params = {} );

/// prepares the plans how to triangulate the faces or holes, each given by a boundary edge (with filling target to the left),
/// the plans are prepared in parallel with minimal memory allocation compared to manual calling of several getHoleFillPlan(), but it can inefficient when some holes are very complex
[[nodiscard]] MRMESH_API std::vector<HoleFillPlan> getHoleFillPlans( const Mesh& mesh, const std::vector<EdgeId>& holeRepresentativeEdges, const FillHoleParams& params = {} );

/// prepares the plan how to triangulate the planar face or planar hole to the left of (e) (not filling it immediately),
/// several getPlanarHoleFillPlan can work in parallel
/// if `allowSweptLine` is set - tries to use faster swept line triangulation for larger holes but do not resolve multiple edges in any way (OK in most cases)
[[nodiscard]] MRMESH_API HoleFillPlan getPlanarHoleFillPlan( const Mesh& mesh, EdgeId e, bool allowSweptLine = true );

/// prepares the plans how to triangulate the planar faces or holes, each given by a boundary edge (with filling target to the left),
/// the plans are prepared in parallel with minimal memory allocation compared to manual calling of several getPlanarHoleFillPlan(), but it can inefficient when some holes are very complex
[[nodiscard]] MRMESH_API std::vector<HoleFillPlan> getPlanarHoleFillPlans( const Mesh& mesh, const std::vector<EdgeId>& holeRepresentativeEdges );

/// same as getPlanarHoleFillPlans, and calls onPlan( i, plan ) for every hole in the thread that made its plan, right after making it,
/// while the hole is in the cache; the calls for different holes run concurrently, so onPlan must be thread-safe
[[nodiscard]] MRMESH_API std::vector<HoleFillPlan> getPlanarHoleFillPlansWithCallback( const Mesh& mesh, const std::vector<EdgeId>& holeRepresentativeEdges,
    FunctionRef<void( size_t i, HoleFillPlan& plan )> onPlan );

/// the same for the holes in an MR::Vector, with the plans in one
[[nodiscard]] MR_BIND_IGNORE MRMESH_API Vector<HoleFillPlan> getPlanarHoleFillPlansWithCallback( const Mesh& mesh, const Vector<EdgeId>& holeRepresentativeEdges,
    FunctionRef<void( size_t i, HoleFillPlan& plan )> onPlan );

/// quickly triangulates the face or hole to the left of (e) given the plan (quickly compared to fillHole function)
MRMESH_API void executeHoleFillPlan( Mesh & mesh, EdgeId a0, HoleFillPlan & plan, FaceBitSet * outNewFaces = nullptr );

/// triangulates the face or hole to the left of (a0) given the plan (plan.numTris > 0) as executeHoleFillPlan() does, but takes
/// every new edge from newEdge() and every new face from newFace() in the order executeHoleFillPlan() makes them:
/// plan.items.size() edges and plan.numTris - 1 faces (one more for a hole), which covers a triangle; a trivial fill
/// (no items and plan.numTris > 1, with a new vertex added to the mesh) takes plan.numTris edges instead;
/// e.g. the ids made in advance by MeshTopology::makeEdges and MeshTopology::faceResize let the plans with items of different faces
/// be executed in parallel while the topology does not update its valid faces
MRMESH_API void executeHoleFillPlanWithIds( Mesh & mesh, EdgeId a0, HoleFillPlan & plan, FunctionRef<EdgeId()> newEdge, FunctionRef<FaceId()> newFace );

/// returns true if executeHoleFillPlan() with the same topology and plan
/// does not introduce any edge with the same end-vertices as any existed edge in the mesh;
/// note: this function can be used for checking a fill plan that was generated before filling other holes
[[nodiscard]] MRMESH_API bool isFillingMultipleEdgeFree( const MeshTopology & topology, const HoleFillPlan & plan );

/** \brief Triangulates face of hole in mesh trivially\n
  * \ingroup FillHoleGroup
  *
  * Fills given hole represented by one of its edges (having no valid left face)\n
  * by creating one new vertex in the centroid of boundary vertices and connecting new vertex with all boundary vertices.
  *
  * \image html fill/before_fill.png "Before" width = 250cm
  * \image html fill/fill_triv.png "After" width = 250cm
  *
  * Next picture show, how newly generated faces can be smoothed
  * \ref MR::positionVertsSmoothly
  * \ref MR::subdivideMesh
  * \image html fill/fill_triv_smooth.png "Trivial fill with smooth" width = 250cm
  *
  * \param mesh mesh with hole
  * \param a EdgeId points on the face or hole to the left that will be triangulated
  * \param outNewFaces optional output newly generated faces
  * \return new vertex
  * 
  * \sa \ref fillHole
  */
MRMESH_API VertId fillHoleTrivially( Mesh& mesh, EdgeId a, FaceBitSet * outNewFaces = nullptr );

/// adds cylindrical extension of given hole represented by one of its edges (having no valid left face)
/// by adding new vertices located in given plane and 2 * number_of_hole_edge triangles;
/// \return the edge of new hole opposite to input edge (a)
MRMESH_API EdgeId extendHole( Mesh& mesh, EdgeId a, const Plane3f & plane, FaceBitSet * outNewFaces = nullptr );

/// adds cylindrical extension of too all holes of the mesh by calling extendHole(...);
/// \return representative edges of one per every hole after extension
MRMESH_API std::vector<EdgeId> extendAllHoles( Mesh& mesh, const Plane3f & plane, FaceBitSet * outNewFaces = nullptr );

/// adds extension of given hole represented by one of its edges (having no valid left face)
/// by adding new vertices located at getVertPos( existing vertex position );
/// \return the edge of new hole opposite to input edge (a)
MRMESH_API EdgeId extendHole( Mesh& mesh, EdgeId a, std::function<Vector3f(const Vector3f &)> getVertPos, FaceBitSet * outNewFaces = nullptr );

/// adds cylindrical extension of given hole represented by one of its edges (having no valid left face)
/// by adding new vertices located in lowest point of the hole -dir*holeExtension and 2 * number_of_hole_edge triangles;
/// \return the edge of new hole opposite to input edge (a)
MRMESH_API EdgeId buildBottom( Mesh& mesh, EdgeId a, Vector3f dir, float holeExtension, FaceBitSet* outNewFaces = nullptr );

/// creates a band of degenerate triangles around given hole;
/// \return the edge of new hole opposite to input edge (a)
MRMESH_API EdgeId makeDegenerateBandAroundHole( Mesh& mesh, EdgeId a, FaceBitSet * outNewFaces = nullptr );

struct MakeBridgeResult
{
    /// the number of faces added to the mesh
    int newFaces = 0;

    /// the edge na (nb) if valid is a new boundary edge of the created bridge without left face,
    /// having the same origin as input edge a (b)
    EdgeId na, nb;

    /// bridge construction is successful if at least one new face was created
    explicit operator bool() const { return newFaces > 0; }
};

/// creates a bridge between two boundary edges a and b (both having no valid left face);
/// bridge consists of one quadrangle in general (beware that it cannot be rendered) or of one triangle if a and b are neighboring edges on the boundary;
/// \return false if bridge cannot be created because otherwise multiple edges appear
MRMESH_API MakeBridgeResult makeQuadBridge( MeshTopology & topology, EdgeId a, EdgeId b, FaceBitSet * outNewFaces = nullptr );

/// creates a bridge between two boundary edges a and b (both having no valid left face);
/// bridge consists of two triangles in general or of one triangle if a and b are neighboring edges on the boundary;
/// \return MakeBridgeResult evaluating to false if bridge cannot be created because otherwise multiple edges appear
MRMESH_API MakeBridgeResult makeBridge( MeshTopology & topology, EdgeId a, EdgeId b, FaceBitSet * outNewFaces = nullptr );

/// creates a bridge between two boundary edges a and b (both having no valid left face);
/// bridge consists of strip of quadrangles (each consisting of two triangles) in general or of some triangles if a and b are neighboring edges on the boundary;
/// the bridge is made as smooth as possible with small angles in between its links and on the boundary with existed triangles;
/// \param samplingStep boundaries of the bridge will be subdivided until the distance between neighbor points becomes less than this distance
/// \return MakeBridgeResult evaluating to false if bridge cannot be created because otherwise multiple edges appear
MRMESH_API MakeBridgeResult makeSmoothBridge( Mesh & mesh, EdgeId a, EdgeId b, float samplingStep, FaceBitSet * outNewFaces = nullptr );

/// creates a new bridge edge between origins of two boundary edges a and b (both having no valid left face);
/// \return invalid id if bridge cannot be created because otherwise multiple edges appear
MRMESH_API EdgeId makeBridgeEdge( MeshTopology & topology, EdgeId a, EdgeId b );

/// creates bridge edges between pairs of vertices of different holes, if both vertices in a pair are closest one to another,
/// every holeRepresentativeEdges[h] must have no left face (hole to the left),
/// \return all created bridge edges
MRMESH_API std::vector<EdgeId> makeInterHoleBridgeEdges( Mesh& mesh, const std::vector<EdgeId>& holeRepresentativeEdges );
MRMESH_API std::vector<EdgeId> makeInterHoleBridgeEdges( MeshTopology& topology, const VertCoords& points, const std::vector<EdgeId>& holeRepresentativeEdges );

/// creates bridge edges between all holes of the mesh by calling makeInterHoleBridgeEdges, and fills all remaining holes;
/// \return false if the mesh had no holes and was not changed, true otherwise
MRMESH_API bool bridgeFillAllHoles( Mesh& mesh, const FillHoleParams& params = {} );

/// given quadrangle face to the left of a, splits it in two triangles with new diagonal edge via dest(a)
MRMESH_API void splitQuad( MeshTopology & topology, EdgeId a, FaceBitSet * outNewFaces = nullptr );

/// \}

} // namespace MR
