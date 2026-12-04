#pragma once

#include "MRMeshFwd.h"
#include "MRExpected.h"
#include "MRFaceFace.h"
#include <cfloat>

namespace MR
{

/// the order of segments construction starting from individual faces;
/// each pair of faces are representatives of two distinct segments to be merged together
using GroupOrder = std::vector<FaceFace>;

/// the value to return from Policy::mergePenalty of MeshSegmenter to forbid merging of two segments
inline constexpr double prohibitMergePenalty = DBL_MAX;

/// starting from individual faces, merge them in progressively larger segments until every connected component contains only 1 segment;
/// merge order is guided by the preferences:
/// 1) prefer merging smaller by area segments,
/// 2) prefer merging two segment with long common boundary,
/// 3) prefer merging two segments with low average value of the given curvMetric on the common boundary;
/// take e.g. edgeDihedralAngleMetric() as curvMetric
MRMESH_API Expected<GroupOrder> segmentMesh( const Mesh& mesh,
    const EdgeMetric& curvMetric,
    const ProgressCallback& progress = {} );

/// segments the mesh using MeshSegmenter with NarrowNeckSegmentPolicy till no more merges are allowed,
/// and returns the faces of the largest by area segment;
/// the parts attached to it only by a narrow neck (e.g. scanning artifacts) are not included in the result;
/// segment boundaries tend to pass over the edges with HIGH values of curvMetric (e.g. sharp convex edges for edgeDihedralAngleMetric)
/// \param maxNeckLength two segments are not merged if their common boundary (neck) is shorter than this value,
///        and the area of each of them is larger than minAreaFactor * sqr( neck length )
/// \param minAreaFactor two segments are not merged over a narrow neck only if the area of each of them is larger than this factor multiplied by the square of the neck length
[[nodiscard]] MRMESH_API Expected<FaceBitSet> findLargestNarrowNeckSegment( const Mesh& mesh,
    const EdgeMetric& curvMetric, double maxNeckLength, double minAreaFactor,
    const ProgressCallback& progress = {} );

/// finds narrow necks as loops in the mesh, and returns the faces of the largest by area component bounded by them:
/// 1) builds the minimal spanning tree of the mesh vertices with given metric (e.g. edgeLengthMetric),
/// 2) for every edge not from the tree, considers the loop formed by the edge and the path in the tree between its ends,
/// 3) cuts the mesh along all loops with euclidean length at most maxNeckLength and the area of the mesh on each side at least minSideArea
///    (the area is considered infinite if the loop does not separate the mesh or has handles on both sides, see computeTreeLoopLeftAreas,
///    so e.g. a thin torus is cut into small pieces);
/// only closed tube-like necks are found: a strip-like neck ending on mesh holes is not a loop, see findLargestNarrowNeckSegment for it;
/// loops tend to pass over the edges with LOW values of the metric (opposite to curvMetric in findLargestNarrowNeckSegment)
[[nodiscard]] MRMESH_API Expected<FaceBitSet> findLargestSegmentByNarrowLoops( const Mesh& mesh,
    const EdgeMetric& metric, double maxNeckLength, double minSideArea,
    const ProgressCallback& progress = {} );

/// executes grouping of segments till desired number of segments is reached,
/// then returns for each face the root face of its segment (all faces of one segment share the same root);
/// call getUniqueRootIds( roots, topology.getValidFaces() ) to convert it into Face2RegionMap
[[nodiscard]] MRMESH_API FaceMap findSegmentRoots( const MeshTopology& topology,
    const GroupOrder& groupOrder, int numSegments );

/// returns the boundary edges in between the segments,
/// given for each face the root face of its segment, e.g. from findSegmentRoots
[[nodiscard]] MRMESH_API UndirectedEdgeBitSet findSegmentBoundaries( const MeshTopology& topology, const FaceMap& segmentRoots );

/// executes grouping of segments till desired number of segments is reached,
/// then returns the boundary edges in between the segments
[[deprecated( "use findSegmentBoundaries( topology, findSegmentRoots( topology, groupOrder, numSegments ) ) and getSegmentColors" )]]
[[nodiscard]] MRMESH_API UndirectedEdgeBitSet findSegmentBoundaries( const MeshTopology& topology,
    const GroupOrder& groupOrder, int numSegments,
    FaceColors* outFaceColors = nullptr ); ///< optional output face coloring where all faces of one segment share the same color

/// returns face coloring where all faces of one segment share the same color,
/// given for each face the root face of its segment, e.g. from findSegmentRoots
[[nodiscard]] MRMESH_API FaceColors getSegmentColors( const MeshTopology& topology, const FaceMap& segmentRoots );

} //namespace MR
