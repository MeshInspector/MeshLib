#pragma once

#include "MREdgePaths.h"
#include "MRExpected.h"
#include <functional>
#include <memory>
#include <vector>

namespace MR
{
/**
 * \defgroup MeshSegmentationGroup Mesh Segmentation overwiev
 * \brief A set of functions for selecting segments on a mesh
 * 
 * \section MeshSegmentationGroup_HowTo How To
 * 1. Make Contour(-s)\n
 * First step to get a mesh segment by two (/three) points, is getting the contour that bounds the segment.\n
 * To do this, you can use \ref surroundingContour
 * 2. Get Segment\n
 * For getting segment of mesh by contour(-s) use \ref fillContourLeftByGraphCut.
 *
 * <table border=0> <caption id="fillContourLeftByGraphCut_examples"></caption>
 * <tr> <td> \image html segmentation/mesh_segmentation_0.png "Before" width = 350cm </td>
 *      <td> \image html segmentation/mesh_segmentation_1.png "After" width = 350cm </td> </tr>
 * </table>
 */

/**
 * \brief Fills region located to the left from given contour, by minimizing the sum of metric over the boundary
 * If the computations are terminated by \p progress, then returns the best approximation found by the moment of termination
 * \ingroup MeshSegmentationGroup
 */
MRMESH_API FaceBitSet fillContourLeftByGraphCut( const MeshTopology & topology, const EdgePath & contour,
    const EdgeMetric & metric, const ProgressCallback& progress = {} );

/**
 * \brief Fills region located to the left from given contours, by minimizing the sum of metric over the boundary
 * If the computations are terminated by \p progress, then returns the best approximation found by the moment of termination
 * \ingroup MeshSegmentationGroup
 */
MRMESH_API FaceBitSet fillContourLeftByGraphCut( const MeshTopology & topology, const std::vector<EdgePath> & contours,
    const EdgeMetric & metric, const ProgressCallback& progress = {} );

/**
 * \brief Directs the edges of given contours so that the inside by the even-odd rule is on their left, for \ref fillContourLeftByGraphCut,
 * where the left side is not defined, e.g. after \ref cutMesh splits crossing contours at the crossings, or with nested loops of one direction.
 *
 * - The edges passed an even number of times are removed (a contour may become empty).
 * - The regions, the faces connected across the remaining edges, are inside and outside in turn across them,
 *   and the side beyond the mesh border is opposite to the face on the edge.
 * - In each connected set of regions, the side to the right of most of the contours' length there (by \p metric, which must not be negative) is outside;
 *   on a tie, the region of the set met first along the contours (left of an edge before right) is inside.
 *   So holes drawn in the direction of their outer loop and longer than it in total are taken as the inside; draw holes the other way.
 * - An edge with one region on both sides (as a loop around a tunnel) or between two regions that cannot alternate keeps its direction and does not count,
 *   so the graph cut splits such a region; which link of an odd cycle of regions stops alternating depends on the order of the contours.
 * - Where the left side is defined (every region, after the removal, only to the left or only to the right of the contours),
 *   the contours stay as they are apart from the removed edges.
 * - One contour without repeated vertices or edges and with no edge on the mesh border is returned as is;
 *   otherwise the regions take a pass over all faces of the mesh, as the graph cut does.
 * \note the result contours are no longer continuous paths where edges turned or were removed, which the graph cut does not need
 * \ingroup MeshSegmentationGroup
 */
MRMESH_API void orientContoursEvenOdd( const MeshTopology & topology, std::vector<EdgePath> & contours, const EdgeMetric & metric );

/**
 * \brief Finds segment that divide mesh on source and sink (source included, sink excluded), by minimizing the sum of metric over the boundary
 * If the computations are terminated by \p progress, then returns the best approximation found by the moment of termination
 * \ingroup MeshSegmentationGroup
 */
MRMESH_API FaceBitSet segmentByGraphCut( const MeshTopology& topology, const FaceBitSet& source,
    const FaceBitSet& sink, const EdgeMetric& metric, const ProgressCallback& progress = {} );

/**
 * \brief Finds segment that divide mesh on source and sink seeds, by minimizing the sum of metric over the boundary;
 * keeps the found flow, so after adding more seeds the next segmentation is much faster than \ref segmentByGraphCut from scratch.
 * \ingroup MeshSegmentationGroup
 */
class GraphCutSegmentation
{
public:
    /// \param topology must stay alive and unchanged while this object is used
    MRMESH_API GraphCutSegmentation( const MeshTopology& topology, const EdgeMetric& metric );
    MRMESH_API GraphCutSegmentation( GraphCutSegmentation&& ) noexcept;
    MRMESH_API GraphCutSegmentation& operator=( GraphCutSegmentation&& ) noexcept;
    MRMESH_API ~GraphCutSegmentation();

    /// adds source and sink seed faces; a face in both is ignored, a seed already on the opposite side moves to the given one
    MRMESH_API void addSeeds( const FaceBitSet& source, const FaceBitSet& sink );

    /// finds the faces of source side (source included, sink excluded) for all seeds added so far, continuing from the previous call;
    /// after cancellation by \p progress, the next call continues from the moment of cancellation
    [[nodiscard]] MRMESH_API Expected<FaceBitSet> segment( const ProgressCallback& progress = {} );

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

/**
 * \brief Finds the edges of minimal total length separating two boundaries of given region.
 * \details A boundary is formed by the edges between region faces and not-region faces: a whole boundary loop if it has no hole edges,
 * otherwise each path of the loop between hole edges. Source and sink are the region faces to the left of the first and of the second boundary;
 * the graph cut runs with \ref edgeLengthMetric on a copy of the region, which is faster for small regions.
 * \param onCutEdge on success, is called for every edge of the original mesh between region faces on different sides
 * \return false if the region has not exactly two boundaries, or if a face is incident to both of them
 * \ingroup MeshSegmentationGroup
 */
MRMESH_API bool findMinCutBetweenRegionBoundaries( const Mesh& mesh, const FaceBitSet& region,
    const std::function<void( UndirectedEdgeId )>& onCutEdge );

} //namespace MR
