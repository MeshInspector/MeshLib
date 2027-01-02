#pragma once

#include "MRBitSet.h"
#include "MRAffineXf3.h"
#include "MROneMeshContours.h"

namespace MR
{

/// \ingroup BooleanGroup
/// Map structure to find primitives of old topology by edges introduced in cutMesh
struct NewEdgesMap
{
    /// true here means that a subdivided edge is a part of some original edge edge before mesh subdivision;
    /// false here is both for unmodified edges and for new edges introduced within original triangles
    UndirectedEdgeBitSet splitEdges;

    /// maps every edge appeared during subdivision to an original edge before mesh subdivision;
    /// for splitEdges[key]=true, the value is arbitrary oriented original edge, for which key-edge is its part;
    /// for splitEdges[key]=false, the value is an original triangle
    HashMap<UndirectedEdgeId, int> map;
};

/** \struct MR::CutMeshParameters
  * \ingroup BooleanGroup
  * \brief Parameters of MR::cutMesh
  * 
  * This structure contains some options and optional outputs of MR::cutMesh function
  * \sa \ref MR::CutMeshResult
  */
struct CutMeshParameters
{
    /// This is optional input for better contours resolving\n
    /// it provides additional info from other mesh used in boolean operation, useful to solve some degeneration
    /// \note Most likely you don't need this in case you call MR::cutMesh manualy, use case of it is MR::boolean
    const SortIntersectionsData* sortData{nullptr};

    /// This is optional output - map from newly generated faces to old faces (N-1);
    /// it has an entry for every face id of the cut mesh: old faces map to themselves, and the ids deleted before the cut are invalid
    FaceMap* new2OldMap{nullptr};

    /// Caller can avoid filling non-needed part of cut faces to speedup cutting
    /// still add pseudo FaceId to opposite side to keep connectivity
    enum class FillPart
    {
        Both,
        Left,
        Right
    } fillPart{ FillPart::Both };

    /// This enum defines the MR::cutMesh behaviour in case bad faces occur:
    /// basically MR::cutMesh removes all faces which contours pass through, adds new edges to topology and fills all removed parts
    ///
    /// \note Bad faces here mean faces where contours have intersections and cannot be cut and filled in a good way
    enum class ForceFill
    {
        None, ///< if bad faces occur, nothing is filled, and the mesh can get unused face ids, mapped to old faces in \ref CutMeshParameters::new2OldMap
        All,  ///< bad faces are filled too, but their triangulation can be bad (may have self-intersections or tunnels)
        /// as All, but the contours are first split where they cross in bad faces (see \ref CutMeshResult::resultCut), found on the exact
        /// predicates consistent with the boolean with sortData, or on the float coordinates of the contours otherwise, whose rounding
        /// can miss or add a crossing near another point or edge; where the split fails, as All: e.g. in a face where an open contour ends on
        /// a side of the face, or, with sortData, a contour segment ends at a mesh vertex that is not a corner of the triangle
        /// of the other mesh along the segment (unlike the fold vertices of selfBoolean)
        SplitCrossings
    } forceFillMode{ ForceFill::None };

    /// Optional output map for each new edge introduced after cut maps edge from old topology or old face
    NewEdgesMap* new2oldEdgesMap{ nullptr };

    /// Optional callback that returns the faces not to triangulate, as the caller will delete them: called when every hole has one face,
    /// with the future \ref CutMeshResult::resultCut, unless there are bad faces; requires \ref new2OldMap
    MR_BIND_IGNORE std::function<FaceBitSet( const std::vector<EdgePath>& paths )> facesToSkip;
};

/** \struct MR::CutMeshResult
  * \ingroup BooleanGroup
  * This structure contains result of MR::cutMesh function
  */
struct CutMeshResult
{
    /// Paths of new edges on mesh, they represent same contours as input, but already cut;
    /// a contour going from a mesh vertex to a point and back has an edge followed by its sym there;
    /// with \ref CutMeshParameters::ForceFill::SplitCrossings, a path also passes the vertices where its contour crosses others (or itself) in bad faces
    std::vector<EdgePath> resultCut;
    /// Bitset of bad triangles - triangles where input contours have intersections and cannot be cut and filled in a good way,
    /// or, without sortData, where the rounding of the points changes the order of the segments around one of them;
    /// under force fill, also the triangles where two segments of the contours cross (segments that follow each other along a contour
    /// or have a common mesh vertex do not), even if their cut is valid; the triangles where that cannot be told may be reported too:
    /// where the exact predicates fail on the points of the contours that they compare (e.g. coincident contours of a double-sided sheet),
    /// or, without sortData, where the corners of the triangle are on one line and more than three points of the contours are inside it;
    /// under \ref CutMeshParameters::ForceFill::SplitCrossings, not the triangles where the crossings were split, unless their cut or fill
    /// is bad otherwise (as a hole that passes a crossing twice and cannot be split in monotone parts); without sortData, a crossing that
    /// the float rounding misses in a triangle where others are split is not reported either, nor is a triangle with a contour point given
    /// in it but just outside it in floats (as one on a side), whose cut leaves a sliver of negative area there
    /// \sa \ref MR::CutMeshParameters
    FaceBitSet fbsWithContourIntersections;
};

/** \ingroup BooleanGroup
  * \brief Cuts mesh by given contours
  * 
  * This function cuts mesh making new edges paths on place of input contours;
  * a contour inside one face is connected with the rest of the face by new edges
  * \param mesh Input mesh that will be cut
  * \param contours Input contours to cut mesh with, find more \ref MR::OneMeshContours
  * \param params Parameters describing some cut options, find more \ref MR::CutMeshParameters
  * \return New edges that correspond to given contours, find more \ref MR::CutMeshResult
  * \parblock
  * \warning Input contours should have no intersections, faces where contours intersects (`bad faces`) will not be allowed for fill,
  * unless a force fill mode is set (see \ref CutMeshParameters::ForceFill)
  * \endparblock
  * \parblock
  * \warning Every two consecutive intersections of a contour should lie in one face, and a contour should not fold back
  * at a point inside an edge: a mesh vertex next to such a point is the third vertex of the face the contour goes in there
  * \endparblock
  * \parblock
  * \warning Input mesh will be changed in any case, if `bad faces` are in mesh, mesh will be spoiled, \n
  * so if you cannot guarantee contours without intersections better make copy of mesh, before using this function
  * \endparblock
  */
MRMESH_API CutMeshResult cutMesh( Mesh& mesh, const OneMeshContours& contours, const CutMeshParameters& params = {} );

/// \ingroup BooleanGroup
/// reserves the capacity in \p mesh for a mesh with the sizes of \p sizeOf (e.g. \p mesh itself, or the mesh to be copied in it)
/// together with the elements that \ref cutMesh by \p contours adds, so the cut does not reallocate the mesh
MRMESH_API void reserveForCut( Mesh& mesh, const Mesh& sizeOf, const OneMeshContours& contours );


/// Cuts \p mesh by \p contour by projecting all the points
/// \param xf transformation from the CSYS of \p contour to the CSYS of \p mesh
/// \note \p mesh is modified, see \ref cutMesh for info
/// \note it might be useful to subdivide mesh before cut, to avoid issues related to lone contours
/// \return Faces to the left of the polyline
[[nodiscard]] MRMESH_API Expected<FaceBitSet> cutMeshByContour( Mesh& mesh, const Contour3f& contour, const AffineXf3f& xf = {} );

/// Cuts \p mesh by \p contours by projecting all the points
/// \param xf transformation from the CSYS of \p contour to the CSYS of \p mesh
/// \note \p mesh is modified, see \ref cutMesh for info
/// \note it might be useful to subdivide mesh before cut, to avoid issues related to lone contours
/// \note the contours are split where they cross (see \ref CutMeshParameters::ForceFill::SplitCrossings), fails if a crossing cannot be split
/// \return Faces to the left of the polyline, or, where its left side is not defined, on the side by the even-odd rule
/// that most of its length has on the left (see \ref orientContoursEvenOdd)
[[nodiscard]] MRMESH_API Expected<FaceBitSet> cutMeshByContours( Mesh& mesh, const Contours3f& contours, const AffineXf3f& xf = {} );


/// Settings structurer for cutMeshByProjection function
struct CutByProjectionSettings
{
    /// direction of projection (in mesh space)
    Vector3f direction;

    /// if set - used to transform contours form its local space to mesh local space
    const AffineXf3f* cont2mesh{ nullptr };
};

/// <summary>
/// Performs orthographic projection with of given contours to mesh and cut result lines, 
/// fails if any point of contours has missed mesh on projection stage or cut contours cross where the crossing cannot be split
/// (see \ref CutMeshParameters::ForceFill::SplitCrossings)
/// \note it might be useful to subdivide mesh before cut, to avoid issues related to lone contours
/// </summary>
/// <param name="mesh"> for cutting, it will be changed</param>
/// <param name="contours"> for projection onto mesh</param>
/// <param name="settings"> to specify direction and \p contours to \p mesh space transformation</param>
/// <returns>newly appeared edges on the mesh after cut or error</returns>
[[nodiscard]] MRMESH_API Expected<std::vector<EdgePath>> cutMeshByProjection( Mesh& mesh, const Contours3f& contours, const CutByProjectionSettings& settings );

/** \ingroup BooleanGroup
  * \brief Makes continuous contour by iso-line from mesh tri points, if first and last meshTriPoint is the same, makes closed contour
  *
  * Finds shortest paths between neighbor \p surfaceLine and build offset contour on surface for MR::cutMesh input.
  * An isoline that reaches the mesh boundary is an open contour (closed = false) from a boundary edge to a boundary edge;
  * the other isolines are closed, with the last intersection equal to the first one
  * \param offset amount of offset form given point, note that absolute value is used and isoline in both direction returned
  * \param searchSettings settings for search geodesic path
  */
/// \sa offsetSurfaceLine to get the same contours as plain points
[[nodiscard]]
MRMESH_API Expected<OneMeshContours> offsetSurfaceLineToMeshContours( const Mesh& mesh, const std::vector<MeshTriPoint>& surfaceLine,
    float offset, SearchPathSettings searchSettings = {} );

/** \ingroup BooleanGroup
  * \brief Makes continuous contour by iso-line from mesh tri points, if first and last meshTriPoint is the same, makes closed contour
  *
  * Finds shortest paths between neighbor \p surfaceLine and build offset contour on surface for MR::cutMesh input.
  * An isoline that reaches the mesh boundary is an open contour (closed = false) from a boundary edge to a boundary edge;
  * the other isolines are closed, with the last intersection equal to the first one
  * \param offsetAtPoint functor that returns amount of offset form arg point, note that absolute value is used and isoline in both direction returned
  * \param searchSettings settings for search geodesic path
  */
/// \sa offsetSurfaceLine to get the same contours as plain points
[[nodiscard]]
MRMESH_API Expected<OneMeshContours> offsetSurfaceLineToMeshContours( const Mesh& mesh, const std::vector<MeshTriPoint>& surfaceLine,
    const std::function<float(int)>& offsetAtPoint, SearchPathSettings searchSettings = {} );

// the old names stay in the bindings, since scripts call them
[[deprecated( "use offsetSurfaceLineToMeshContours" )]] [[nodiscard]]
inline Expected<OneMeshContours> convertMeshTriPointsSurfaceOffsetToMeshContours( const Mesh& mesh, const std::vector<MeshTriPoint>& surfaceLine,
    float offset, SearchPathSettings searchSettings = {} )
{
    return offsetSurfaceLineToMeshContours( mesh, surfaceLine, offset, searchSettings );
}

[[deprecated( "use offsetSurfaceLineToMeshContours" )]] [[nodiscard]]
inline Expected<OneMeshContours> convertMeshTriPointsSurfaceOffsetToMeshContours( const Mesh& mesh, const std::vector<MeshTriPoint>& surfaceLine,
    const std::function<float(int)>& offsetAtPoint, SearchPathSettings searchSettings = {} )
{
    return offsetSurfaceLineToMeshContours( mesh, surfaceLine, offsetAtPoint, searchSettings );
}

} //namespace MR
