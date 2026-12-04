#pragma once

#include "MRProgressCallback.h"
#include "MRExpected.h"
#include <cfloat>

namespace MR
{

/// \defgroup TunnelDetectorGroup Tunnel Detector
/// \ingroup SurfacePathGroup
/// \{

/// builds a spanning tree (or a forest, one tree per connected component) of the vertices of given mesh part;
/// if includeBoundaryEdges is false, then only the edges inner to the region (having region faces from both sides) are used,
/// and some boundary vertices (e.g. having only boundary edges) can remain outside of the tree;
/// if includeBoundaryEdges is true, then also the boundary edges of the region (having a region face from one side) are used;
/// among all such trees, the one with the minimal sum of the given metric for its edges is returned (Kruskal's algorithm);
/// with includeBoundaryEdges = false, this is the primary tree used internally by \ref detectBasisTunnels
[[nodiscard]] MRMESH_API Expected<UndirectedEdgeBitSet> findMinimalSpanningTree( const MeshPart& mp, bool includeBoundaryEdges,
    const EdgeMetric& metric, const ProgressCallback& progressCallback = {} );

/// detects all not-contractible-in-point and not-equivalent tunnel loops on the mesh;
/// trying to include in the loops the edges with the smallest metric;
/// if no metric is given then discreteMinusAbsMeanCurvatureMetric will be used
MRMESH_API Expected<std::vector<EdgeLoop>> detectBasisTunnels( const MeshPart& mp, EdgeMetric metric = {}, const ProgressCallback& progressCallback = {} );

/// given not-separating loop on input, finds the loop (also not-separation) that
/// 1) goes from left side of input loop
/// 2) returns to the input loop from its right side
/// 3) goes along the input loop to become closed
/// such that the resulting loop has minimal sum of given metric for its edges;
/// edges 1) and 2) can be only inner or boundary to the given region (they must have region from left or from right)
MRMESH_API Expected<EdgeLoop> findSmallestMetricCoLoop( const MeshTopology& topology, const EdgeLoop& loop, const EdgeMetric& metric,
    const FaceBitSet* region = nullptr );

/// same as \ref findSmallestMetricCoLoop with euclidean edge length metric
MRMESH_API Expected<EdgeLoop> findShortestCoLoop( const MeshPart& mp, const EdgeLoop& loop );

/// given not-separating loop on input, finds one or several loops such that
/// 1) resulting loops together with input loop separate a part of mesh,
/// 2) returned loops are oriented the same as input loop (and have the separated mesh part from the other side compared to input loop);
/// 3) the sum of the given metric for their edges is minimal;
/// 4) resulting edges can be only inner to the given region.
[[nodiscard]] MRMESH_API std::vector<EdgeLoop> findSmallestMetricEquivalentLoops( const MeshTopology& topology, const EdgeLoop& loop, const EdgeMetric& metric,
    const FaceBitSet* region = nullptr );

/// same as \ref findSmallestMetricEquivalentLoops with euclidean edge length metric
[[nodiscard]] MRMESH_API std::vector<EdgeLoop> findShortestEquivalentLoops( const MeshPart& mp, const EdgeLoop& loop );

/// returns true if the loop mostly surrounds a mesh (loop's geometrical center is located inside of mesh at an average loop's point),
/// or false if the loop mostly surrounds a tunnel inside mesh (loop's geometrical center is located outside of mesh at an average loop's point)
[[nodiscard]] MRMESH_API bool isLoopOuter( const Mesh& mesh, const EdgeLoop& loop );

enum class TunnelLoopType
{
    Any,
    Outer, ///< handle-like
    Inner  ///< tunnel-like
};

struct DetectTunnelSettings
{
    /// maximal euclidean length of tunnel loops to detect
    float maxTunnelLength = FLT_MAX;

    /// maximal number of iterations to detect all tunnels;
    /// on a big mesh with many tunnels even one iteration can take a while
    int maxIters = 1;

    /// edge metric that will be used in optimizations,
    /// if co-loops are enabled then this metric must be not-negative,
    /// if no metric is given then either discreteMinusAbsMeanCurvatureMetric (if buildCoLoops = false) or edgeLengthMetric (if buildCoLoops = true) will be used,
    /// using caching via edgeTableSymMetric function can improve the performance, especially in buildCoLoops = true mode
    EdgeMetric metric;

    /// if true then for every basis loop, findSmallestMetricCoLoop will be called;
    /// it typically results in shorter tunnels found, but requires more time per iteration, and more iterations to find all tunnels
    bool buildCoLoops = true;

    /// if ( buildCoLoops ) then some tunnel loops can be equivalent (e.g. they cut the same handle twice),
    /// this option activates their filtering out, but it is very slow
    bool filterEquivalentCoLoops = false;

    /// selects what kind of loops to return
    TunnelLoopType loopType = TunnelLoopType::Any;

    /// to report algorithm progress and cancel from outside
    ProgressCallback progress;
};

/// returns tunnels as a number of faces;
/// if you remove these faces and patch every boundary with disk, then the surface will be topology equivalent to sphere
MRMESH_API Expected<FaceBitSet> detectTunnelFaces( const MeshPart& mp, const DetectTunnelSettings & settings = {} );

/// gets rid of the tunnels in the given region of mesh (or whole mesh if region is nullptr) by
/// 1) detecting tunnels, 2) calling patchMesh, which 2a) deletes tunnel faces, and 2b) fills holes appeared
MRMESH_API Expected<void> eliminateTunnels( Mesh& mesh, const FaceBitSet* region = {}, const DetectTunnelSettings& settings = {} );
MRMESH_API Expected<void> eliminateTunnels( Mesh& mesh, const FillHoleNicelySettings& fillSettings, const FaceBitSet* region = {}, const DetectTunnelSettings& detectSettings = {} );

struct MultiBoundaryNeighborhoodsSettings
{
    /// the neighborhood of a vertex v is the region of all triangles incident to the vertices within this edge-path distance from v
    float radius = 0.5f;

    /// a triangle is returned only if it belongs to at least this number of neighborhoods with several boundaries
    int minNeighborhoods = 5;

    /// if false, every boundary loop of a neighborhood is counted, including the ones passing along mesh holes or surrounding them;
    /// if true, only the boundaries with not-neighborhood triangles are counted, so a neighborhood touching holes can have several boundary paths instead of loops
    bool ignoreHoleBoundaries = false;
};

/// returns the triangles belonging to at least settings.minNeighborhoods vertex neighborhoods having more than one boundary
/// (e.g. wrapping around a thin handle or tunnel)
[[nodiscard]] MRMESH_API Expected<FaceBitSet> findMultiBoundaryNeighborhoods( const Mesh& mesh, const MultiBoundaryNeighborhoodsSettings& settings = {}, const ProgressCallback& cb = {} );

/// \}

} // namespace MR
