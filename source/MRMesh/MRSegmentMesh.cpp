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

Expected<FaceBitSet> findLargestNarrowNeckSegment( const Mesh& mesh, const EdgeMetric& curvMetric, double maxNeckLength, const ProgressCallback& progress )
{
    MR_TIMER;
    if ( !curvMetric )
        return unexpected( "no curvMetric given" );

    auto maybeOrder = MeshSegmenter<NarrowNeckSegmentPolicy>::run( mesh.topology,
        { mesh, curvMetric, maxNeckLength }, subprogress( progress, 0.0f, 0.9f ) );
    if ( !maybeOrder )
        return unexpected( std::move( maybeOrder.error() ) );

    const auto segmentBds = findSegmentBoundaries( mesh.topology, *maybeOrder,
        mesh.topology.numValidFaces() - (int)maybeOrder->size() );
    auto res = MeshComponents::getLargestComponent( mesh, MeshComponents::PerEdge, &segmentBds );

    if ( !reportProgress( progress, 1.0f ) )
        return unexpectedOperationCanceled();
    return res;
}

namespace
{

/// executes grouping of segments till desired number of segments is reached, and returns the root face of each face's segment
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

} //anonymous namespace

UndirectedEdgeBitSet findSegmentBoundaries( const MeshTopology& topology,
    const GroupOrder& groupOrder, int numSegments, FaceColors* outFaceColors )
{
    MR_TIMER;
    const auto roots = findSegmentRoots( topology, groupOrder, numSegments );

    UndirectedEdgeBitSet res( topology.undirectedEdgeSize() );
    BitSetParallelForAll( res, [&]( UndirectedEdgeId ue )
    {
        const auto l = topology.left( ue );
        if ( !l )
            return;
        const auto r = topology.right( ue );
        if ( !r )
            return;
        if ( roots[l] != roots[r] )
            res.set( ue );
    } );

    if ( outFaceColors )
    {
        outFaceColors->resizeNoInit( topology.faceSize() );
        HashMap<FaceId, Color> root2Color;
        // give colors to segments ignoring the contrast on their boundaries
        int nextColor = 0;
        for ( auto f : topology.getValidFaces() )
        {
            if ( roots[f] != f )
                continue;
            root2Color[f] = HexPalette::colorAtStep( nextColor++ );
        }
        BitSetParallelFor( topology.getValidFaces(), [&]( FaceId& f )
        {
            auto it = root2Color.find( roots[f] );
            assert( it != root2Color.end() );
            (*outFaceColors)[f] = it->second;
        } );
    }

    return res;
}

Face2RegionMap findSegmentRegions( const MeshTopology& topology, const GroupOrder& groupOrder, int numSegments )
{
    MR_TIMER;
    const auto roots = findSegmentRoots( topology, groupOrder, numSegments );
    return getUniqueRootIds( roots, topology.getValidFaces() ).first;
}

} //namespace MR
