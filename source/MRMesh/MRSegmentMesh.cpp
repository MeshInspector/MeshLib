#include "MRSegmentMesh.h"
#include "MRMeshSegmenter.h"
#include "MRSimpleSegmentPolicy.h"
#include "MRNarrowNeckSegmentPolicy.h"
#include "MRMesh.h"
#include "MRMeshComponents.h"
#include "MRBitSetParallelFor.h"
#include "MRUnionFind.h"
#include "MRColor.h"
#include "MRHexPalette.h"
#include "MRTunnelDetector.h"
#include "MRInTreePathBuilder.h"
#include "MREdgeMetric.h"
#include "MRTimer.h"

namespace MR
{

Expected<GroupOrder> segmentMesh( const Mesh& mesh, const EdgeMetric& curvMetric, const ProgressCallback& progress )
{
    MR_TIMER;
    if ( !curvMetric )
        return unexpected( "no curvMetric given" );

    return MeshSegmenter<SimpleSegmentPolicy>::run( mesh.topology, { mesh, curvMetric }, progress );
}

Expected<FaceBitSet> findLargestNarrowNeckSegment( const Mesh& mesh, const EdgeMetric& curvMetric, double maxNeckLength, double minArtifactArea, const ProgressCallback& progress )
{
    MR_TIMER;
    if ( !curvMetric )
        return unexpected( "no curvMetric given" );

    auto maybeOrder = MeshSegmenter<NarrowNeckSegmentPolicy>::run( mesh.topology,
        { mesh, curvMetric, maxNeckLength, minArtifactArea }, subprogress( progress, 0.0f, 0.9f ) );
    if ( !maybeOrder )
        return unexpected( std::move( maybeOrder.error() ) );

    const auto segmentBds = findSegmentBoundaries( mesh.topology, findSegmentRoots( mesh.topology, *maybeOrder,
        mesh.topology.numValidFaces() - (int)maybeOrder->size() ) );
    auto res = MeshComponents::getLargestComponent( mesh, MeshComponents::PerEdge, &segmentBds );

    if ( !reportProgress( progress, 1.0f ) )
        return unexpectedOperationCanceled();
    return res;
}

Expected<FaceBitSet> findLargestSegmentByNarrowLoops( const Mesh& mesh, const EdgeMetric& metric, double maxNeckLength, double minSideArea, const ProgressCallback& progress )
{
    MR_TIMER;
    if ( !metric )
        return unexpected( "no metric given" );
    const auto& topology = mesh.topology;

    auto maybeTree = findMinimalSpanningTree( mesh, true, metric, subprogress( progress, 0.0f, 0.4f ) );
    if ( !maybeTree )
        return unexpected( std::move( maybeTree.error() ) );
    const auto& tree = *maybeTree;

    const auto leftArea = computeTreeLoopLeftAreas( mesh, tree );
    if ( !reportProgress( progress, 0.6f ) )
        return unexpectedOperationCanceled();

    // not-tree edges forming narrow loops with large areas on both sides
    const InTreePathBuilder builder( topology, tree );
    const auto lengthMetric = edgeLengthMetric( mesh );
    UndirectedEdgeBitSet loopEdges( topology.undirectedEdgeSize() );
    if ( !BitSetParallelForAll( loopEdges, [&]( UndirectedEdgeId ue )
    {
        if ( topology.isLoneEdge( ue ) || tree.test( ue ) )
            return;
        const EdgeId e = ue;
        if ( leftArea[e] < minSideArea || leftArea[e.sym()] < minSideArea )
            return;
        const double maxPathLength = maxNeckLength - lengthMetric( e );
        if ( maxPathLength < 0 || builder.calcPathMetric( topology.dest( e ), topology.org( e ), lengthMetric, maxPathLength ) > maxPathLength )
            return;
        loopEdges.set( ue );
    }, subprogress( progress, 0.6f, 0.9f ) ) )
        return unexpectedOperationCanceled();

    // add the tree edges of all found loops
    UndirectedEdgeBitSet cutEdges = loopEdges;
    BitSetWalk( loopEdges, cutEdges, true, [&]( UndirectedEdgeId ue, auto && add )
    {
        const EdgeId e = ue;
        for ( auto pe : builder.build( topology.dest( e ), topology.org( e ) ) )
            add( pe.undirected() );
    } );

    auto res = MeshComponents::getLargestComponent( mesh, MeshComponents::PerEdge, &cutEdges );

    if ( !reportProgress( progress, 1.0f ) )
        return unexpectedOperationCanceled();
    return res;
}

FaceMap findSegmentRoots( const MeshTopology& topology, const GroupOrder& groupOrder, int numSegments )
{
    MR_TIMER;
    int numMerges = topology.numValidFaces() - numSegments;
    assert( numMerges >= 0 );
    assert( numMerges <= groupOrder.size() );
    numMerges = std::clamp( numMerges, 0, (int)groupOrder.size() );

    UnionFind<FaceId> unionFindStruct( topology.faceSize() );
    for ( int i = 0; i < numMerges; ++i )
    {
       [[maybe_unused]] auto p = unionFindStruct.unite( groupOrder[i].aFace, groupOrder[i].bFace );
       assert( p.second );
    }
    return unionFindStruct.roots();
}

UndirectedEdgeBitSet findSegmentBoundaries( const MeshTopology& topology, const FaceMap& segmentRoots )
{
    MR_TIMER;
    UndirectedEdgeBitSet res( topology.undirectedEdgeSize() );
    BitSetParallelForAll( res, [&]( UndirectedEdgeId ue )
    {
        const auto l = topology.left( ue );
        if ( !l )
            return;
        const auto r = topology.right( ue );
        if ( !r )
            return;
        if ( segmentRoots[l] != segmentRoots[r] )
            res.set( ue );
    } );
    return res;
}

UndirectedEdgeBitSet findSegmentBoundaries( const MeshTopology& topology,
    const GroupOrder& groupOrder, int numSegments, FaceColors* outFaceColors )
{
    MR_TIMER;
    const auto roots = findSegmentRoots( topology, groupOrder, numSegments );
    if ( outFaceColors )
        *outFaceColors = getSegmentColors( topology, roots );
    return findSegmentBoundaries( topology, roots );
}

FaceColors getSegmentColors( const MeshTopology& topology, const FaceMap& segmentRoots )
{
    MR_TIMER;
    FaceColors res;
    res.resizeNoInit( topology.faceSize() );
    HashMap<FaceId, Color> root2Color;
    // give colors to segments ignoring the contrast on their boundaries
    int nextColor = 0;
    for ( auto f : topology.getValidFaces() )
    {
        if ( segmentRoots[f] != f )
            continue;
        root2Color[f] = HexPalette::colorAtStep( nextColor++ );
    }
    BitSetParallelFor( topology.getValidFaces(), [&]( FaceId f )
    {
        auto it = root2Color.find( segmentRoots[f] );
        assert( it != root2Color.end() );
        res[f] = it->second;
    } );
    return res;
}

} //namespace MR
