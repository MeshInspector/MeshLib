#include "MRFillContourByGraphCut.h"
#include "MRMeshTopology.h"
#include "MRMesh.h"
#include "MRRegionBoundary.h"
#include "MREdgeMetric.h"
#include "MRphmap.h"
#include "MRMeshComponents.h"
#include "MREdgeIterator.h"
#include "MRRingIterator.h"
#include "MRBitSet.h"
#include "MRTimer.h"
#include <algorithm>
#include <cfloat>
#include <deque>

namespace MR
{

static constexpr int Left = 0;
static constexpr int Right = 1;

static constexpr float ContourEdge = FLT_MAX;

class GraphCut
{
public:
    GraphCut( const MeshTopology & topology, const EdgeMetric & metric );
    void addContour( const EdgePath & contour );
    void addFaces( FaceBitSet source, FaceBitSet sink );
    FaceBitSet fillLeft( const ProgressCallback& progress );

private:
    const MeshTopology & topology_;
    Vector<float, EdgeId> capacity_; // residual capacity of dual edge from left to right
    FaceBitSet filled_[2];
    Vector<EdgeId, FaceId> parent_;  // edge having parent to the right and this face to the left, invalid edge for root faces
    std::deque<FaceId, Allocator<FaceId>> active_[2];
    Vector<FaceId> orphans_;

    // process given active face which should belong to given side (left or right)
    void processActive_( FaceId f, int side );
    // augment the path joined at edge e
    void augment_( EdgeId e );
    // adapt orphans_ from given side
    void adapt_( int side );
    // tests whether grand is a grandparent of child
    bool isGrandparent_( FaceId child, FaceId grand ) const;
    // checks that there is not saturated path from f to a root
    bool checkNotSaturatedPath_( FaceId f, int side ) const;
};

GraphCut::GraphCut( const MeshTopology & topology, const EdgeMetric & metric ) : topology_( topology )
{
    MR_TIMER;

        auto szF = topology.lastValidFace() + 1;
    filled_[0].resize( szF );
    filled_[1].resize( szF );
    parent_.resize( szF );

    capacity_.resize( topology.edgeSize() );
    for ( EdgeId e : undirectedEdges( topology ) )
        capacity_[e] = capacity_[e.sym()] = metric( e );
}

void GraphCut::addContour( const EdgePath & contour )
{
    MR_TIMER;

    for ( auto e : contour )
        capacity_[e] = ContourEdge;

    for ( auto e : contour )
    {
        if ( capacity_[e.sym()] == ContourEdge )
            continue;
        capacity_[e.sym()] = ContourEdge;
        auto l = topology_.left( e );
        if ( l )
        {
            if ( !filled_[Left].test_set( l ) )
                active_[Left].push_back( l );
        }

        auto r = topology_.right( e );
        if ( r )
        {
            if ( !filled_[Right].test_set( r ) )
                active_[Right].push_back( r );
        }
    }

    auto bothLabels = filled_[Left] & filled_[Right];
    filled_[Left] -= bothLabels;
    filled_[Right] -= bothLabels;
}

void GraphCut::addFaces( FaceBitSet source, FaceBitSet sink )
{
    MR_TIMER;
    assert( !filled_[Left].intersects( filled_[Right] ) );

    // ignore faces marked simultaneously as source and sink
    const auto bothLabels = source & sink;
    source -= bothLabels;
    sink -= bothLabels;

    // do not change already filled faces
    const auto alreadyFilled = filled_[Left] | filled_[Right];
    source -= alreadyFilled;
    sink -= alreadyFilled;

    for ( auto f : source )
        active_[Left].push_back( f );

    for ( auto f : sink )
        active_[Right].push_back( f );

    filled_[Left] |= source;
    filled_[Right] |= sink;

    assert( !filled_[Left].intersects( filled_[Right] ) );
}

FaceBitSet GraphCut::fillLeft( const ProgressCallback& progress )
{
    MR_TIMER;

    size_t numCycles = 0;
    while ( !active_[Left].empty() )
    {
        auto lf = active_[Left].front();
        active_[Left].pop_front();
        processActive_( lf, Left );

        if ( !active_[Right].empty() )
        {
            auto rf = active_[Right].front();
            active_[Right].pop_front();
            processActive_( rf, Right );
        }

        ++numCycles;
        if ( !reportProgress( progress,
            [numCycles]() { return std::erf( numCycles * 1e-7f ); }, // report 84% for numCycles == 10'000'000
            numCycles, 65536 ) )
            break;
    }

    // this will return all connected components without single Left seed on them
    // if ( active_[Right].empty() )
    //    return topology_.getValidFaces() - filled_[Right];

    return filled_[Left];
}

void GraphCut::processActive_( FaceId f, int side )
{
    if ( !filled_[side].test( f ) )
        return; // face has changed the side since the moment it was put in the queue
    assert( !filled_[1 - side].test( f ) );

    auto parent = parent_[f];
    assert( !parent || topology_.left( parent ) == f );

    for ( EdgeId e : leftRing( topology_, f ) )
    {
        if ( e == parent || capacity_[e] == ContourEdge )
            continue;
        auto r = topology_.right( e );
        if ( !r )
            continue;
        if ( filled_[1 - side].test( r ) )
        {
            augment_( side ? e.sym() : e );
            if ( !filled_[side].test( f ) )
                return; // face has changed the side during augmentation
        }
        else if ( !filled_[side].test( r ) && capacity_[side == Left ? e : e.sym()] > 0 )
        {
            filled_[side].set( r );
            parent_[r] = e.sym();
            assert( checkNotSaturatedPath_( r, side ) );
            active_[side].push_back( r );
        }
    }
}

void GraphCut::augment_( EdgeId e )
{
    auto l = topology_.left( e );
    auto r = topology_.right( e );
    assert( l && r );

    for ( ;; )
    {
        assert( filled_[Left].test( l ) );
        assert( !filled_[Left].test( r ) );
        assert( filled_[Right].test( r ) );
        assert( !filled_[Right].test( l ) );
        assert( checkNotSaturatedPath_( l, Left ) );
        assert( checkNotSaturatedPath_( r, Right ) );

        auto minResidualCapacity = capacity_[e];
        assert( minResidualCapacity >= 0 );
        if ( minResidualCapacity == 0 )
            break;

        for ( auto f = l;; )
        {
            auto parent = parent_[f];
            if ( !parent )
                break;
            assert( topology_.left( parent ) == f );
            minResidualCapacity = std::min( minResidualCapacity, capacity_[parent.sym()] );
            f = topology_.right( parent );
        }
        for ( auto f = r;; )
        {
            auto parent = parent_[f];
            if ( !parent )
                break;
            assert( topology_.left( parent ) == f );
            minResidualCapacity = std::min( minResidualCapacity, capacity_[parent] );
            f = topology_.right( parent );
        }

        assert( minResidualCapacity > 0 );
        capacity_[e] -= minResidualCapacity;
        capacity_[e.sym()] += minResidualCapacity;

        assert( orphans_.empty() );
        for ( auto f = l;; )
        {
            auto parent = parent_[f];
            if ( !parent )
                break;
            assert( topology_.left( parent ) == f );
            capacity_[parent] += minResidualCapacity;
            if ( ( capacity_[parent.sym()] -= minResidualCapacity ) == 0 )
            {
                orphans_.push_back( f );
                parent_[f] = EdgeId{};
            }
            f = topology_.right( parent );
        }
        adapt_( Left );

        assert( orphans_.empty() );
        for ( auto f = r;; )
        {
            auto parent = parent_[f];
            if ( !parent )
                break;
            assert( topology_.left( parent ) == f );
            capacity_[parent.sym()] += minResidualCapacity;
            if ( ( capacity_[parent] -= minResidualCapacity ) == 0 )
            {
                orphans_.push_back( f );
                parent_[f] = EdgeId{};
            }
            f = topology_.right( parent );
        }
        adapt_( Right );

        if ( !filled_[Left].test( l ) || !filled_[Right].test( r ) )
            break;
    }
}

void GraphCut::adapt_( int side )
{
    while ( !orphans_.empty() )
    {
        auto f = orphans_.back();
        orphans_.pop_back();
        if ( !filled_[side].test( f ) )
            continue;
        parent_[f] = EdgeId();
        for ( EdgeId e : leftRing( topology_, f ) )
        {
            auto r = topology_.right( e );
            if ( !r || !filled_[side].test( r ) )
                continue;
            auto cap = capacity_[side == Right ? e : e.sym()];
            if ( cap > 0 )
            {
                if ( isGrandparent_( r, f ) )
                    active_[side].push_front( r );
                else
                {
                    parent_[f] = e;
                    assert( checkNotSaturatedPath_( f, side ) );
                    break;
                }
            }
        }
        if ( !parent_[f] )
        {
            // parent has not been found
            filled_[side].reset( f );
            for ( EdgeId e : leftRing( topology_, f ) )
            {
                auto r = topology_.right( e );
                if ( !r )
                    continue;
                if ( e.sym() == parent_[r] )
                {
                    assert( filled_[side].test( r ) );
                    parent_[r] = EdgeId();
                    orphans_.push_back( r );
                }
                if ( filled_[1 - side].test( r ) )
                {
                    auto cap = capacity_[side == Left ? e : e.sym()];
                    if ( cap > 0 )
                        active_[1 - side].push_front( r );
                }
            }
        }
    }
}

bool GraphCut::isGrandparent_( FaceId f, FaceId grand ) const
{
    while ( f != grand )
    {
        auto parent = parent_[f];
        if ( !parent )
            return false;
        assert( topology_.left( parent ) == f );
        f = topology_.right( parent );
    }
    return true;
}

bool GraphCut::checkNotSaturatedPath_( FaceId f, int side ) const
{
    for ( ;; )
    {
        assert( filled_[side].test( f ) );
        assert( !filled_[1 - side].test( f ) );
        auto parent = parent_[f];
        if ( !parent )
            return true;
        assert( topology_.left( parent ) == f );
        if ( side == Left )
            assert( capacity_[parent.sym()] > 0 );
        else
            assert( capacity_[parent] > 0 );
        f = topology_.right( parent );
    }
}

FaceBitSet fillContourLeftByGraphCut( const MeshTopology & topology, const EdgePath & contour, const EdgeMetric & metric, const ProgressCallback& progress )
{
    MR_TIMER;
    GraphCut filler( topology, metric );
    filler.addContour( contour );
    return filler.fillLeft( progress );
}

FaceBitSet fillContourLeftByGraphCut( const MeshTopology & topology, const std::vector<EdgePath> & contours, const EdgeMetric & metric, const ProgressCallback& progress )
{
    MR_TIMER;
    GraphCut filler( topology, metric );
    for ( auto & contour : contours )
        filler.addContour( contour );
    return filler.fillLeft( progress );
}

void orientContoursEvenOdd( const MeshTopology & topology, std::vector<EdgePath> & contours, const EdgeMetric & metric )
{
    MR_TIMER;
    UndirectedEdgeBitSet bd( topology.undirectedEdgeSize() ); // the edges passed an odd number of times
    for ( const auto & contour : contours )
        for ( auto e : contour )
            bd.flip( e.undirected() );
    if ( contours.size() == 1 && bd.count() == contours[0].size() )
    {
        // one contour without repeated vertices or edges and off the mesh border has the left side defined, or one region on both sides
        VertBitSet passed( topology.vertSize() );
        if ( std::none_of( contours[0].begin(), contours[0].end(), [&] ( EdgeId e ) { return topology.isBdEdge( e ) || passed.test_set( topology.org( e ) ); } ) )
            return;
    }
    // the other edges separate nothing, and the graph cut would get seeds on both their sides in one region
    for ( auto & contour : contours )
        std::erase_if( contour, [&] ( EdgeId e ) { return !bd.test( e.undirected() ); } );
    if ( bd.none() )
        return;

    // the regions between the contours: the faces connected across other edges, numbered in the order of the contours
    auto unionFind = MeshComponents::getUnionFindStructureFacesPerEdge( topology, nullptr, &bd );
    Vector<int, FaceId> rootRegion( unionFind.size(), -1 );
    int numRegions = 0;
    for ( const auto & contour : contours )
        for ( auto e : contour )
            for ( auto f : { topology.left( e ), topology.right( e ) } )
                if ( f && rootRegion[unionFind.find( f )] < 0 )
                    rootRegion[unionFind.find( f )] = numRegions++;
    auto region = [&] ( FaceId f ) { return rootRegion[unionFind.find( f )]; };

    // the pairs of different regions on both sides of the edges, both ways
    Vector<std::pair<int, int>> links;
    for ( const auto & contour : contours )
    {
        for ( auto e : contour )
        {
            const auto l = topology.left( e ), r = topology.right( e );
            if ( l && r && region( l ) != region( r ) )
            {
                links.push_back( { region( l ), region( r ) } );
                links.push_back( { region( r ), region( l ) } );
            }
        }
    }
    std::sort( links.begin(), links.end() );

    // 2 * (connected set of regions) + parity, alternating across the links of a spanning tree of the set
    Vector<int> color( size_t( numRegions ), -1 );
    int numSets = 0;
    Vector<int> todo;
    for ( int r = 0; r < numRegions; ++r )
    {
        if ( color[r] >= 0 )
            continue;
        color[r] = 2 * numSets++;
        todo.push_back( r );
        while ( !todo.empty() )
        {
            const int a = todo.back();
            todo.pop_back();
            for ( auto it = std::lower_bound( links.begin(), links.end(), std::pair( a, -1 ) ); it != links.end() && it->first == a; ++it )
            {
                if ( color[it->second] >= 0 )
                    continue;
                color[it->second] = color[a] ^ 1;
                todo.push_back( it->second );
            }
        }
    }

    // the colors to the left and to the right of an edge, beyond the mesh border the other parity than the face on the edge;
    // equal colors for an edge that separates nothing: it neither counts nor turns
    auto colors = [&] ( EdgeId e )
    {
        const auto l = topology.left( e ), r = topology.right( e );
        if ( !l && !r )
            return std::pair( 0, 0 );
        const int cl = l ? color[region( l )] : color[region( r )] ^ 1;
        return std::pair( cl, r ? color[region( r )] : cl ^ 1 );
    };

    // in every set, the parity to the right of the most of the contours' length is outside, on a tie parity 1
    Vector<double> rightLength( size_t( 2 * numSets ), 0.0 );
    for ( const auto & contour : contours )
        for ( auto e : contour )
            if ( const auto [cl, cr] = colors( e ); cl != cr )
            {
                assert( metric( e ) >= 0 );
                rightLength[cr] += metric( e );
            }

    // an edge with the outside on its left goes the other way
    for ( auto & contour : contours )
        for ( auto & e : contour )
            if ( const auto [cl, cr] = colors( e ); cl != cr && ( cl & 1 ) == int( rightLength[cl | 1] >= rightLength[cl & ~1] ) )
                e = e.sym();
}

FaceBitSet segmentByGraphCut( const MeshTopology& topology, const FaceBitSet& source, const FaceBitSet& sink, const EdgeMetric& metric, const ProgressCallback& progress )
{
    MR_TIMER;
    GraphCut filler( topology, metric );
    filler.addFaces( source, sink );
    return filler.fillLeft( progress );
}

bool findMinCutBetweenRegionBoundaries( const Mesh& mesh, const FaceBitSet& region, const Vector<FaceId>& regionList,
    UndirectedEdgeBitSet& cut )
{
    MR_TIMER;
    const auto& topology = mesh.topology;
    // the edges with a region face on the left and a not-region face or a hole on the right
    EdgePath bdEdges;
    for ( auto f : regionList )
        for ( auto e : leftRing( topology, f ) )
            if ( const auto r = topology.right( e ); !r || !region.test( r ) )
                bdEdges.push_back( e );
    std::sort( bdEdges.begin(), bdEdges.end() );

    // the boundaries are the paths of the loops between holes, or whole loops without holes
    EdgePath boundaries[2];
    int numBoundaries = 0;
    BitSet tracked( bdEdges.size() );
    EdgeLoop loop;
    for ( size_t i = 0; i < bdEdges.size(); ++i )
    {
        if ( tracked.test( i ) )
            continue;
        trackLeftBoundaryLoop( topology, bdEdges[i], loop, &region );
        for ( auto e : loop )
        {
            const auto it = std::lower_bound( bdEdges.begin(), bdEdges.end(), e );
            assert( it != bdEdges.end() && *it == e );
            tracked.set( size_t( it - bdEdges.begin() ) );
        }
        // start the loop from a hole edge, if any, so that no boundary passes over the loop's end
        std::rotate( loop.begin(), std::find_if( loop.begin(), loop.end(), [&] ( EdgeId e ) { return !topology.right( e ); } ), loop.end() );
        bool inBoundary = false;
        for ( auto e : loop )
        {
            if ( !topology.right( e ) )
            {
                inBoundary = false;
                continue;
            }
            if ( !inBoundary )
            {
                if ( numBoundaries == 2 )
                    return false;
                ++numBoundaries;
                inBoundary = true;
            }
            boundaries[numBoundaries - 1].push_back( e );
        }
    }
    if ( numBoundaries != 2 )
        return false;

    // copy of the region, part face i is regionList[i]
    VertHashMap src2tgtVerts;
    Vector<VertId, VertId> tgt2srcVerts;
    Triangulation t;
    t.reserve( regionList.size() );
    for ( auto f : regionList )
    {
        auto vs = topology.getTriVerts( f );
        for ( auto& v : vs )
        {
            auto [it, inserted] = src2tgtVerts.insert( { v, tgt2srcVerts.endId() } );
            if ( inserted )
                tgt2srcVerts.push_back( v );
            v = it->second;
        }
        t.push_back( vs );
    }
    VertCoords points;
    points.reserve( tgt2srcVerts.size() );
    for ( auto v : tgt2srcVerts )
        points.push_back( mesh.points[v] );
    const auto part = Mesh::fromTriangles( std::move( points ), t );

    auto leftPartFaces = [&] ( const EdgePath& boundary )
    {
        FaceBitSet res( part.topology.faceSize() );
        for ( auto e : boundary )
            res.set( part.topology.left( part.topology.findEdge(
                src2tgtVerts.at( topology.org( e ) ), src2tgtVerts.at( topology.dest( e ) ) ) ) );
        return res;
    };
    const auto source = leftPartFaces( boundaries[0] );
    const auto sink = leftPartFaces( boundaries[1] );
    if ( source.intersects( sink ) )
        return false;

    const auto segment = segmentByGraphCut( part.topology, source, sink, edgeLengthMetric( part ) );

    if ( cut.size() < topology.undirectedEdgeSize() )
        cut.resize( topology.undirectedEdgeSize() );
    for ( auto ue : undirectedEdges( part.topology ) )
    {
        const auto l = part.topology.left( ue );
        const auto r = part.topology.right( ue );
        if ( l && r && segment.test( l ) != segment.test( r ) )
            cut.set( topology.findEdge( tgt2srcVerts[part.topology.org( ue )], tgt2srcVerts[part.topology.dest( ue )] ).undirected() );
    }
    return true;
}

} // namespace MR
