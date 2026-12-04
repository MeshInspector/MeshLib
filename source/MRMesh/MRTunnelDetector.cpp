#include "MRTunnelDetector.h"
#include "MRMesh.h"
#include "MREdgePaths.h"
#include "MREdgeMetric.h"
#include "MRInTreePathBuilder.h"
#include "MRRegionBoundary.h"
#include "MRUnionFind.h"
#include "MRTimer.h"
#include "MREdgePathsBuilder.h"
#include "MRParallelFor.h"
#include "MRFillContourByGraphCut.h"
#include "MRMeshPatch.h"
#include "MRBitSetParallelFor.h"
#include "MRRingIterator.h"
#include "MRPch/MRTBB.h"
#include <atomic>

namespace MR
{

namespace
{

struct EdgeCurvature
{
    UndirectedEdgeId edge;
    float metric = 0;

    std::pair<float, int> asSortablePair() const { return { metric, (int)edge }; }
    bool operator < ( const EdgeCurvature & b ) const { return asSortablePair() < b.asSortablePair(); }
};

class BasisTunnelsDetector
{
public:
    /// includeBoundaryEdges = true is only for building the primary tree, not for detect(...)
    BasisTunnelsDetector( const MeshPart & mp, EdgeMetric metric, bool includeBoundaryEdges = false );
    Expected<void> prepare( const ProgressCallback & cb );
    // after prepare(...) region can only shrink, not become larger
    Expected<std::vector<EdgeLoop>> detect( const ProgressCallback & cb );

    // constructs spanning tree (forest) from inner (and optionally boundary) edges of the region, preferring the edges with the smallest metric;
    // must be called after prepare(...)
    void buildPrimaryTree();
    UndirectedEdgeBitSet takePrimaryTree() { return std::move( primaryTree_ ); }

private:
    // whether given edge can be a part of the primary tree
    bool isTreeCandidate_( EdgeId e ) const
    {
        return includeBoundaryEdges_ ? mp_.mesh.topology.isInnerOrBdEdge( e, mp_.region ) : mp_.mesh.topology.isInnerEdge( e, mp_.region );
    }

    std::vector<EdgeCurvature> innerEdges_; // sorted by metric, also contains boundary edges if includeBoundaryEdges_
    const MeshPart & mp_;
    EdgeMetric metric_;
    bool includeBoundaryEdges_ = false;

    UndirectedEdgeBitSet primaryTree_;
    UnionFind<VertId> treeConnectedVertices_;
    UnionFind<FaceId> cotreeConnectedFace_;
};

BasisTunnelsDetector::BasisTunnelsDetector( const MeshPart & mp, EdgeMetric metric, bool includeBoundaryEdges )
    : mp_( mp )
    , metric_( std::move( metric ) )
    , includeBoundaryEdges_( includeBoundaryEdges )
{
    assert( metric_ );
}

Expected<void> BasisTunnelsDetector::prepare( const ProgressCallback & cb )
{
    MR_TIMER;

    // count inner edges
    size_t numInnerEdges = 0;
    for ( EdgeId e{ 0 }; e < mp_.mesh.topology.edgeSize(); e += 2 )
    {
        if ( mp_.mesh.topology.isLoneEdge( e ) || !isTreeCandidate_( e ) )
            continue;
        ++numInnerEdges;
    }

    if ( !reportProgress( cb, 0.25f ) )
        return unexpectedOperationCanceled();

    // collect all mesh inner edges
    innerEdges_.clear();
    innerEdges_.reserve( numInnerEdges );
    for ( EdgeId e{ 0 }; e < mp_.mesh.topology.edgeSize(); e += 2 )
    {
        if ( mp_.mesh.topology.isLoneEdge( e ) || !isTreeCandidate_( e ) )
            continue;
        innerEdges_.push_back( { e.undirected(), 0.0f } );
    }
    assert( innerEdges_.size() == numInnerEdges );

    if ( !reportProgress( cb, 0.5f ) )
        return unexpectedOperationCanceled();

    // compute curvature for every collected edge
    ParallelFor( innerEdges_, [&] ( size_t i )
    {
        innerEdges_[i].metric = metric_( innerEdges_[i].edge );
    } );

    if ( !reportProgress( cb, 0.75f ) )
        return unexpectedOperationCanceled();

    // sort edges from most curved to least curved
    tbb::parallel_sort( innerEdges_.begin(), innerEdges_.end() );
    return {};
}

void BasisTunnelsDetector::buildPrimaryTree()
{
    MR_TIMER;
    // construct spanning tree from the primary mesh edges
    primaryTree_.clear();
    primaryTree_.resize( mp_.mesh.topology.undirectedEdgeSize() );
    treeConnectedVertices_.reset( mp_.mesh.topology.lastValidVert() + 1 );
    for ( size_t i = 0; i < innerEdges_.size(); ++i)
    {
        const auto& ec = innerEdges_[i];
        if ( !ec.edge )
            continue;
        if ( !isTreeCandidate_( ec.edge ) )
        {
            // region can only shrink, so some more edges become not-inner
            innerEdges_[i] = {}; // invalidate such edges
            continue;
        }

        const auto o = mp_.mesh.topology.org( ec.edge );
        const auto d = mp_.mesh.topology.dest( ec.edge );
        assert( o != d );
        if ( !treeConnectedVertices_.unite( o, d ).second )
        {
            // o and d are already connected by the tree, so adding this edge will introduce a loop
            continue;
        }
        // now o and d are united; add edge to the tree
        primaryTree_.set( ec.edge );
    }
}

Expected<std::vector<EdgeLoop>> BasisTunnelsDetector::detect( const ProgressCallback & cb )
{
    MR_TIMER;

    if ( !reportProgress( cb, 0.0f ) )
        return unexpectedOperationCanceled();

    buildPrimaryTree();

    if ( !reportProgress( cb, 0.25f ) )
        return unexpectedOperationCanceled();

    // construct maximal co-tree from the dual mesh edges
    cotreeConnectedFace_.reset( mp_.mesh.topology.lastValidFace() + 1 );

    // consider faces around each hole pre-united
    std::vector<EdgePath> bounds = findLeftBoundary( mp_.mesh.topology, mp_.region );

    for ( size_t i = 0; i < bounds.size(); ++i )
    {
        const auto& loop = bounds[i];
        if ( loop.empty() )
            continue;
        FaceId first;
        for ( auto e : loop )
        {
            auto l = mp_.mesh.topology.left( e );
            if ( !l )
                continue;
            if ( first )
                cotreeConnectedFace_.unite( first, l );
            else
                first = l;
        }
    }

    if ( !reportProgress( cb, 0.5f ) )
        return unexpectedOperationCanceled();

    std::vector<EdgeId> joinEdges;
    // check all edges not from primary tree, and build co-tree
    for ( int i = (int)innerEdges_.size() - 1; i >= 0; --i )
    {
        const auto & ec = innerEdges_[i];
        if ( !ec.edge )
            continue;
        if ( primaryTree_.test( ec.edge ) )
            continue;
        const auto l = mp_.mesh.topology.left( ec.edge );
        const auto r = mp_.mesh.topology.right( ec.edge );
        assert( l && r && l != r );
        if ( !cotreeConnectedFace_.unite( l, r ).second )
        {
            // l and r are already connected by the co-tree, so adding this edge will introduce a loop
            joinEdges.push_back( ec.edge );
            continue;
        }
    }

    if ( !reportProgress( cb, 0.75f ) )
        return unexpectedOperationCanceled();

    std::vector<EdgeLoop> res( joinEdges.size() );
    InTreePathBuilder inTreePathBuilder( mp_.mesh.topology, primaryTree_ );

    ParallelFor( res, [&] ( size_t i )
    {
        auto edge = joinEdges[i];
        const auto o = mp_.mesh.topology.org( edge );
        const auto d = mp_.mesh.topology.dest( edge );
        assert( o != d );
        assert( !primaryTree_.test( edge ) );
        assert( treeConnectedVertices_.find( o ) == treeConnectedVertices_.find( d ) );

        auto tunnel = inTreePathBuilder.build( d, o );
        tunnel.push_back( edge );
        assert( isEdgeLoop( mp_.mesh.topology, tunnel ) );
        res[i] = std::move( tunnel );
    } );

    return res;
}

} //anonymous namespace

Expected<std::vector<EdgeLoop>> detectBasisTunnels( const MeshPart & mp, EdgeMetric metric, const ProgressCallback & cb )
{
    MR_TIMER;
    if ( !metric )
        metric = discreteMinusAbsMeanCurvatureMetric( mp.mesh );

    BasisTunnelsDetector d( mp, metric );
    if ( auto v = d.prepare( subprogress( cb, 0.0f, 0.25f ) ); !v.has_value() )
        return unexpected( std::move( v.error() ) );
    return d.detect( subprogress( cb, 0.25f, 1.0f ) );
}

Expected<UndirectedEdgeBitSet> findMinimalSpanningTree( const MeshPart & mp, bool includeBoundaryEdges, const EdgeMetric & metric, const ProgressCallback & cb )
{
    MR_TIMER;
    BasisTunnelsDetector d( mp, metric, includeBoundaryEdges );
    if ( auto v = d.prepare( subprogress( cb, 0.0f, 0.9f ) ); !v.has_value() )
        return unexpected( std::move( v.error() ) );
    d.buildPrimaryTree();
    if ( !reportProgress( cb, 1.0f ) )
        return unexpectedOperationCanceled();
    return d.takePrimaryTree();
}

Expected<EdgeLoop> findSmallestMetricCoLoop( const MeshTopology& topology, const EdgeLoop& loop, const EdgeMetric& metric0, const FaceBitSet* region )
{
    MR_TIMER;
    if ( !isEdgeLoop( topology, loop ) )
        return unexpected( "no initial loop" );

    // edges from one of loop's vertices exiting to the left from the oriented loop
    EdgeBitSet toLeft( topology.edgeSize() );

    // construct paths from right-side to left-side, to have back-path in opposite direction
    EdgeId bestCoLoopFirstEdge;
    float bestCoLoopMetric = FLT_MAX;
    EdgePathsBuilder ebuilder( topology );

    struct LoopVertInfo
    {
        int index = 0; // index of the vertex in the loop: org(loop[i])
        float lenFrom0 = 0; // length along the loop from vertex #0: org(loop[0])
    };
    HashMap<VertId, LoopVertInfo> vert2info;
    float loopLen = 0;
    auto minPathAlongLoop = [&]( VertId v0, VertId v1, EdgePath * res = nullptr )
    {
        if ( v0 == v1 )
            return 0.f;
        auto it0 = vert2info.find( v0 );
        if ( it0 == vert2info.end() )
        {
            assert( false );
            return 0.f;
        }
        auto it1 = vert2info.find( v1 );
        if ( it1 == vert2info.end() )
        {
            assert( false );
            return 0.f;
        }
        assert( it1->second.index != it0->second.index );
        bool forward = it1->second.index > it0->second.index;
        float d = forward ?
            it1->second.lenFrom0 - it0->second.lenFrom0 :
            it0->second.lenFrom0 - it1->second.lenFrom0;
        if ( 2 * d > loopLen )
        {
            forward = !forward;
            d = loopLen - d;
        }
        if ( res )
        {
            if ( forward )
            {
                if ( it1->second.index > it0->second.index )
                {
                    for ( int i = it0->second.index; i < it1->second.index; ++i )
                        res->push_back( loop[i] );
                }
                else
                {
                    for ( int i = it0->second.index; i < loop.size(); ++i )
                        res->push_back( loop[i] );
                    for ( int i = 0; i < it1->second.index; ++i )
                        res->push_back( loop[i] );
                }
            }
            else //backward
            {
                if ( it0->second.index > it1->second.index )
                {
                    for ( int i = it0->second.index; i > it1->second.index; --i )
                        res->push_back( loop[i - 1].sym() );
                }
                else
                {
                    for ( int i = it0->second.index; i > 0; --i )
                        res->push_back( loop[i - 1].sym() );
                    for ( int i = (int)loop.size(); i > it1->second.index; --i )
                        res->push_back( loop[i - 1].sym() );
                }
            }
        }
        return d;
    };

    auto metric = [&]( EdgeId e )
    {
        if ( !topology.isInnerOrBdEdge( e, region ) )
            return FLT_MAX;
        if ( toLeft.test( e ) )
            return FLT_MAX;
        const auto m = metric0( e );
        if ( m < 0 )
        {
            assert( !"metric must be not-negative" );
            return FLT_MAX;
        }
        if ( toLeft.test( e.sym() ) )
        {
            const auto v = topology.org( e );
            const auto loopD = topology.dest( e );
            const auto vi = ebuilder.getVertInfo( v );
            assert( vi );
            if ( vi )
            {
                const auto loopO = ebuilder.trackPathBack( loopD );
                auto candidateMetric = vi->metric + m + minPathAlongLoop( loopO, loopD );
                if ( candidateMetric < bestCoLoopMetric )
                {
                    bestCoLoopMetric = candidateMetric;
                    bestCoLoopFirstEdge = e.sym();
                }
            }
        }
        return m;
    };
    ebuilder.reset( metric );

    for ( int i = 0; i < loop.size(); ++i )
    {
        EdgeId e0 = loop[i];
        EdgeId e1 = ( i > 0 ? loop[i - 1] : loop.back() ).sym();
        auto v = topology.org( e0 );
        assert( v == topology.org( e1 ) );
        for ( EdgeId e : orgRing0( topology, e0 ) )
        {
            if ( e == e1 )
                break;
            toLeft.set( e );
        }
        ebuilder.addStart( v, 0 );
        if ( !vert2info.insert( { v, LoopVertInfo{ i, loopLen } } ).second )
            return unexpected( "initial loop passes some vertex twice" );
        loopLen += metric0( e0 );
    }

    while( ebuilder.doneDistance() < bestCoLoopMetric )
    {
        auto c = ebuilder.growOneEdge();
        if ( !c.v )
            break;
    }
    if ( !bestCoLoopFirstEdge )
        return unexpected( "not found" );

    EdgePath res;
    res.push_back( bestCoLoopFirstEdge );
    const auto loopD = topology.org( bestCoLoopFirstEdge );
    const auto loopO = ebuilder.trackPathBack( topology.dest( bestCoLoopFirstEdge ), &res );
    assert( isEdgePath( topology, res ) );
    minPathAlongLoop( loopO, loopD, &res );
    assert( isEdgeLoop( topology, res ) );
    return res;
}

Expected<EdgeLoop> findShortestCoLoop( const MeshPart& mp, const EdgeLoop& loop )
{
    return findSmallestMetricCoLoop( mp.mesh.topology, loop, edgeLengthMetric( mp.mesh ), mp.region );
}

std::vector<EdgeLoop> findSmallestMetricEquivalentLoops( const MeshTopology& topology, const EdgeLoop& loop, const EdgeMetric& metric0,
    const FaceBitSet* region )
{
    MR_TIMER;
    auto metric = [&]( EdgeId e )
    {
        if ( !topology.isInnerEdge( e, region ) )
            return FLT_MAX;
        return metric0( e );
    };

    const auto fs = fillContourLeftByGraphCut( topology, loop, metric );

    auto es = findAllLeftBdEdges( topology, &fs, true );
    // exclude input loop from (es)
    for ( auto e : loop )
    {
        assert( es.test( e ) );
        es.reset( e );
    }

    auto res = extractAllLoops( topology, es, Turn::Leftmost ); // turn parameter can be arbitrary, since no path splitting is expected
    assert( es.none() ); // no not-closed paths remain
    return res;
}

std::vector<EdgeLoop> findShortestEquivalentLoops( const MeshPart& mp, const EdgeLoop& loop )
{
    return findSmallestMetricEquivalentLoops( mp.mesh.topology, loop, edgeLengthMetric( mp.mesh ), mp.region );
}

bool isLoopOuter( const Mesh& mesh, const EdgeLoop& loop )
{
    assert( isEdgeLoop( mesh.topology, loop ) );
    if ( loop.empty() )
        return false;

    Vector3f sumLenPos;
    float sumLen = 0;
    for ( EdgeId e : loop )
    {
        const auto elen = mesh.edgeLength( e );
        sumLenPos += elen * mesh.edgeCenter( e );
        sumLen += elen;
    }
    const Vector3f center = sumLenPos / sumLen;

    float sumMetric = 0;
    for ( EdgeId e : loop )
    {
        const auto elen = mesh.edgeLength( e );
        const auto epos = mesh.edgeCenter( e );
        const auto enorm = mesh.pseudonormal( e );
        sumMetric += elen * dot( epos - center, enorm );
    }
    return sumMetric > 0;
}

Expected<FaceBitSet> detectTunnelFaces( const MeshPart & mp, const DetectTunnelSettings & settings )
{
    MR_TIMER;
    auto metric = settings.metric;
    if ( !metric )
        metric = settings.buildCoLoops ? edgeLengthMetric( mp.mesh ) : discreteMinusAbsMeanCurvatureMetric( mp.mesh );

    FaceBitSet activeRegion = mp.mesh.topology.getFaceIds( mp.region );
    MeshPart activeMeshPart{ mp.mesh, &activeRegion };
    FaceBitSet tunnelFaces;
    VertBitSet tunnelVerts( mp.mesh.topology.lastValidVert() + 1 );

    BasisTunnelsDetector d( activeMeshPart, metric );
    if ( auto v = d.prepare( subprogress( settings.progress, 0.0f, 0.33f ) ); !v.has_value() )
        return unexpected( std::move( v.error() ) );

    float initialProgress = 0.33f;
    float targetProgress = 0.66f;

    for ( int iter = 0; iter < settings.maxIters; ++iter )
    {
        auto basisTunnels = d.detect( MR::subprogress( settings.progress, initialProgress, targetProgress ) );
        if ( !basisTunnels.has_value() )
            return unexpected( basisTunnels.error() );
        auto& allLoops = *basisTunnels;
        const auto numBasisTunnels = allLoops.size();

        if ( settings.buildCoLoops )
        {
            allLoops.resize( numBasisTunnels * 2 );
            ParallelFor( size_t( 0 ), numBasisTunnels, [&]( size_t i )
            {
                if ( auto maybeCoLoop = findSmallestMetricCoLoop( mp.mesh.topology, allLoops[i], metric, &activeRegion ) )
                {
                    // first co-loop is always from a distinct topology class than original loop, so add co-loop in the list
                    allLoops[numBasisTunnels + i] = std::move( maybeCoLoop.value() );

                    // second co-loop can be from the same topology class as original loop, but with smaller metric, so replace original loop
                    if ( auto maybeCoLoop2 = findSmallestMetricCoLoop( mp.mesh.topology, allLoops[numBasisTunnels + i], metric, &activeRegion ) )
                        allLoops[i] = std::move( maybeCoLoop2.value() );
                    else assert( false );
                }
                else assert( false );
            } );
            std::erase_if( allLoops, [](const auto& v) { return v.empty(); } );
        }

        // sort loops by the sum of the given metric in ascending order
        sortPathsByMetric( allLoops, metric );
        for ( int i = 0; i < allLoops.size(); ++i )
        {
            // and skip too long loops by their euclidean length, and not by the given metric
            if ( calcPathLength( (allLoops)[i], mp.mesh ) > settings.maxTunnelLength )
            {
                allLoops.erase( allLoops.begin() + i, allLoops.end() );
                break;
            }
        }
        if ( allLoops.empty() )
            break;

        tunnelVerts.set( 0_v, tunnelVerts.size(), false );
        int numSelectedTunnels = 0;
        for ( const auto & t : allLoops )
        {
            bool touchAlreadySelectedTunnel = false;
            for ( EdgeId e : t )
            {
                if ( tunnelVerts.test( mp.mesh.topology.org( e ) ) )
                {
                    touchAlreadySelectedTunnel = true;
                    break;
                }
            }
            if ( touchAlreadySelectedTunnel )
                continue;

            if ( settings.loopType == TunnelLoopType::Outer && !isLoopOuter( mp.mesh, t ) )
                continue;
            if ( settings.loopType == TunnelLoopType::Inner && isLoopOuter( mp.mesh, t ) )
                continue;

            if ( settings.buildCoLoops && settings.filterEquivalentCoLoops && numSelectedTunnels > 0 )
            {
                auto maybeCoLoop = findSmallestMetricCoLoop( mp.mesh.topology, t, metric, &activeRegion );
                if ( !maybeCoLoop )
                    continue;
            }

            ++numSelectedTunnels;

            for ( EdgeId e : t )
            {
                tunnelVerts.set( mp.mesh.topology.org( e ) );
            }
            addLeftBand( mp.mesh.topology, t, tunnelFaces );
            activeRegion -= tunnelFaces; // reduce region
        }
        if ( !reportProgress( settings.progress, targetProgress + 0.01f ) )
            return unexpectedOperationCanceled();

        initialProgress = targetProgress + 0.01f;
        targetProgress = ( ( initialProgress  + 1.0f ) * 0.5f ) - 0.01f;

        if ( numSelectedTunnels == 0 )
            break;
        if ( numSelectedTunnels >= numBasisTunnels && ( !settings.buildCoLoops || settings.filterEquivalentCoLoops ) )
            break; // maximal not-intersection set of tunnels has been used
    }

    return tunnelFaces;
}

Expected<void> eliminateTunnels( Mesh& mesh, const FillHoleNicelySettings& fillSettings, const FaceBitSet* region, const DetectTunnelSettings& detectSettings )
{
    MR_TIMER;

    return detectTunnelFaces( { mesh, region }, detectSettings ).transform( [&]( FaceBitSet && tunnelFaces )
    {
        patchMesh( mesh, tunnelFaces, fillSettings );
    } );
}

Expected<void> eliminateTunnels( Mesh& mesh, const FaceBitSet* region, const DetectTunnelSettings& detectSettings )
{
    return eliminateTunnels( mesh, {}, region, detectSettings );
}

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
