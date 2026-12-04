#include "MRMultiBoundaryNeighborhoods.h"
#include "MRMesh.h"
#include "MREdgeMetric.h"
#include "MREdgePathsBuilder.h"
#include "MRRegionBoundary.h"
#include "MRRingIterator.h"
#include "MRBitSetParallelFor.h"
#include "MRTimer.h"
#include "MRPch/MRTBB.h"
#include <atomic>

namespace MR
{

Expected<FaceBitSet> findMultiBoundaryNeighborhoods( const Mesh& mesh, const MultiBoundaryNeighborhoodsSettings& settings, const ProgressCallback& cb )
{
    MR_TIMER;
    const auto& topology = mesh.topology;
    const auto metric = edgeLengthMetric( mesh );

    struct ThreadData
    {
        EdgePathsBuilder builder;
        VertBitSet reached;
        Vector<VertId> reachedList;
        FaceBitSet region;
        Vector<FaceId> regionList;
        EdgeBitSet bd;
        Vector<EdgeId> bdList;
        EdgeLoop loop;
    };
    tbb::enumerable_thread_specific<ThreadData> tls( [&] { return ThreadData{ .builder = EdgePathsBuilder( topology, metric ) }; } );

    // the number of multi-boundary neighborhoods containing each face
    Vector<std::atomic<int>, FaceId> numContaining( topology.faceSize() );

    if ( !BitSetParallelFor( topology.getValidVerts(), tls, [&]( VertId v, ThreadData& td )
    {
        if ( td.reached.size() != topology.vertSize() )
            td.reached.resize( topology.vertSize() );
        if ( td.region.size() != topology.faceSize() )
            td.region.resize( topology.faceSize() );
        if ( td.bd.size() != topology.edgeSize() )
            td.bd.resize( topology.edgeSize() );

        td.builder.reset( metric );
        td.builder.addStart( v, 0 );
        while ( td.builder.doneDistance() <= settings.radius )
        {
            const auto u = td.builder.growOneEdge().v;
            td.reached.set( u );
            td.reachedList.push_back( u );
        }

        // same as getIncidentFaces( topology, td.reached ), but in time proportional to the region size and not to the mesh size
        for ( auto u : td.reachedList )
        {
            for ( auto e : orgRing( topology, u ) )
            {
                const auto f = topology.left( e );
                if ( f && !td.region.test_set( f ) )
                    td.regionList.push_back( f );
            }
        }

        // all edges with the region on the left and not-region face or hole on the right
        for ( auto f : td.regionList )
        {
            for ( auto e : leftRing( topology, f ) )
            {
                const auto r = topology.right( e );
                if ( r && td.region.test( r ) )
                    continue;
                td.bd.set( e );
                td.bdList.push_back( e );
            }
        }

        // count the boundaries of the region; if hole edges are ignored,
        // then a loop of the region boundary passing through holes splits in several paths
        int numBds = 0;
        for ( auto e0 : td.bdList )
        {
            if ( numBds > 1 )
                break;
            if ( !td.bd.test( e0 ) )
                continue; // already in a tracked loop
            trackLeftBoundaryLoop( topology, e0, td.loop, &td.region );
            if ( !settings.ignoreHoleBoundaries )
            {
                for ( auto e : td.loop )
                    td.bd.reset( e );
                ++numBds;
                continue;
            }
            bool hasHole = false;
            for ( size_t i = 0; i < td.loop.size(); ++i )
            {
                const auto e = td.loop[i];
                td.bd.reset( e );
                if ( !topology.right( e ) )
                    hasHole = true;
                else if ( !topology.right( td.loop[( i + 1 ) % td.loop.size()] ) )
                    ++numBds; // end of a path before a hole
            }
            if ( !hasHole )
                ++numBds; // closed loop
        }
        if ( numBds > 1 )
            for ( auto f : td.regionList )
                numContaining[f].fetch_add( 1, std::memory_order_relaxed );

        for ( auto u : td.reachedList )
            td.reached.reset( u );
        td.reachedList.clear();
        for ( auto f : td.regionList )
            td.region.reset( f );
        td.regionList.clear();
        for ( auto e : td.bdList )
            td.bd.reset( e );
        td.bdList.clear();
    }, cb ) )
        return unexpectedOperationCanceled();

    FaceBitSet res( topology.faceSize() );
    BitSetParallelFor( topology.getValidFaces(), [&]( FaceId f )
    {
        if ( numContaining[f].load( std::memory_order_relaxed ) >= settings.minNeighborhoods )
            res.set( f );
    } );
    return res;
}

} //namespace MR
