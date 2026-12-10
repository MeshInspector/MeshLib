#include "MRNarrowConnections.h"
#include "MRMesh.h"
#include "MREdgeMetric.h"
#include "MREdgePaths.h"
#include "MREdgePathsBuilder.h"
#include "MRFillContourByGraphCut.h"
#include "MRMeshComponents.h"
#include "MRPointCloud.h"
#include "MRUniformSampling.h"
#include "MRRegionBoundary.h"
#include "MRRingIterator.h"
#include "MRBitSetParallelFor.h"
#include "MRTimer.h"
#include "MRPch/MRTBB.h"
#include <span>

namespace MR
{

Expected<FaceBitSet> findNarrowConnections( const Mesh& mesh, const NarrowConnectionsSettings& settings, const ProgressCallback& cb )
{
    MR_TIMER;
    const auto& topology = mesh.topology;
    const auto metric = edgeLengthMetric( mesh );
    const double maxAreaBehind = double( settings.minAreaBehindFactor ) * sqr( settings.radius );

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
        Vector<EdgeId> path;
        FaceBitSet behind;
        Vector<FaceId> behindList;
        FaceBitSet found; // the triangles of this thread's multi-boundary neighborhoods
    };
    tbb::enumerable_thread_specific<ThreadData> tls( [&] { return ThreadData{ .builder = EdgePathsBuilder( topology, metric ) }; } );

    // the neighborhoods of nearby vertices overlap a lot, so they are analyzed only around
    // the vertices uniformly sampled with the distance of sampleDistanceFactor * radius between them
    VertBitSet centers;
    if ( settings.sampleDistanceFactor <= 0 )
        centers = topology.getValidVerts();
    else
    {
        PointCloud cloud;
        cloud.points = mesh.points;
        cloud.validPoints = topology.getValidVerts();
        auto maybeCenters = pointUniformSampling( cloud, {
            .distance = settings.sampleDistanceFactor * settings.radius,
            .progress = subprogress( cb, 0.0f, 0.2f ) } );
        if ( !maybeCenters )
            return unexpectedOperationCanceled();
        centers = std::move( *maybeCenters );
    }

    if ( !BitSetParallelFor( centers, tls, [&]( VertId v, ThreadData& td )
    {
        if ( td.reached.size() != topology.vertSize() )
            td.reached.resize( topology.vertSize() );
        if ( td.region.size() != topology.faceSize() )
            td.region.resize( topology.faceSize() );
        if ( td.bd.size() != topology.edgeSize() )
            td.bd.resize( topology.edgeSize() );
        if ( td.behind.size() != topology.faceSize() )
            td.behind.resize( topology.faceSize() );
        if ( td.found.size() != topology.faceSize() )
            td.found.resize( topology.faceSize() );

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

        // count the boundaries of the region with more area than maxAreaBehind on their other side,
        // flooding from a boundary over the triangles not in the region until that area is exceeded;
        // if settings.findBetweenHoles, then a loop of the region boundary passing through holes splits in several paths
        int numBds = 0;
        auto countIfEnoughBehind = [&]( std::span<const EdgeId> bdPath )
        {
            double area = 0;
            auto add = [&]( FaceId f )
            {
                if ( !f || td.region.test( f ) || td.behind.test_set( f ) )
                    return;
                td.behindList.push_back( f );
                area += mesh.area( f );
            };
            for ( auto e : bdPath )
                add( topology.right( e ) );
            for ( size_t i = 0; i < td.behindList.size() && area <= maxAreaBehind; ++i )
                for ( auto e : leftRing( topology, td.behindList[i] ) )
                    add( topology.right( e ) );
            if ( area > maxAreaBehind )
                ++numBds;
            for ( auto f : td.behindList )
                td.behind.reset( f );
            td.behindList.clear();
        };
        for ( auto e0 : td.bdList )
        {
            if ( numBds > 1 )
                break;
            if ( !td.bd.test( e0 ) )
                continue; // already in a tracked loop
            trackLeftBoundaryLoop( topology, e0, td.loop, &td.region );
            size_t holeEdge = td.loop.size();
            for ( size_t i = 0; i < td.loop.size(); ++i )
            {
                td.bd.reset( td.loop[i] );
                if ( !topology.right( td.loop[i] ) )
                    holeEdge = i;
            }
            if ( !settings.findBetweenHoles || holeEdge == td.loop.size() )
            {
                countIfEnoughBehind( td.loop );
                continue;
            }
            // the paths between holes, starting after a hole edge
            td.path.clear();
            for ( size_t j = 1; j <= td.loop.size() && numBds <= 1; ++j )
            {
                const auto e = td.loop[( holeEdge + j ) % td.loop.size()];
                if ( topology.right( e ) )
                    td.path.push_back( e );
                else if ( !td.path.empty() )
                {
                    countIfEnoughBehind( td.path );
                    td.path.clear();
                }
            }
        }
        if ( numBds > 1 )
            for ( auto f : td.regionList )
                td.found.set( f );

        for ( auto u : td.reachedList )
            td.reached.reset( u );
        td.reachedList.clear();
        for ( auto f : td.regionList )
            td.region.reset( f );
        td.regionList.clear();
        for ( auto e : td.bdList )
            td.bd.reset( e );
        td.bdList.clear();
    }, subprogress( cb, 0.2f, 1.0f ) ) )
        return unexpectedOperationCanceled();

    FaceBitSet res( topology.faceSize() );
    for ( const auto & td : tls )
        res |= td.found;
    return res;
}

Expected<FaceBitSet> findNarrowConnectedArtifacts( const Mesh& mesh, const NarrowConnectionsSettings& settings, const ProgressCallback& cb )
{
    MR_TIMER;
    auto narrow = findNarrowConnections( mesh, settings, subprogress( cb, 0.0f, 0.5f ) );
    if ( !narrow )
        return narrow;

    const auto rest = mesh.topology.getValidFaces() - *narrow;
    const auto sink = MeshComponents::getLargestComponent( { mesh, &rest } );
    const auto source = rest - sink;
    if ( source.none() )
        return FaceBitSet{};

    auto res = segmentByGraphCut( mesh.topology, source, sink, edgeLengthMetric( mesh ), subprogress( cb, 0.5f, 1.0f ) );
    if ( !reportProgress( cb, 1.0f ) )
        return unexpectedOperationCanceled();
    return res;
}

} //namespace MR
