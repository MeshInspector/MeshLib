#include "MRFillContourByGraphCut.h"
#include "MRMeshTopology.h"
#include "MRMeshComponents.h"
#include "MREdgeIterator.h"
#include "MRRingIterator.h"
#include "MRBitSet.h"
#include "MRParallelFor.h"
#include "MRTimer.h"
#include <algorithm>
#include <cfloat>
#include <deque>

namespace MR
{

static constexpr int Left = 0;
static constexpr int Right = 1;

static constexpr float ContourEdge = FLT_MAX;

// cached information about the edge toward tree root in a face
struct CachePath
{
    FaceId parent;
    // valid capacity of the edge to the parent in the current forest (from the parent for Left side and to the parent for Right side),
    // both capacities of the same edge in capacity_ are outdated
    float capacityToParent = -1;
};
static_assert( sizeof( CachePath ) == 8 );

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
    Vector<CachePath, FaceId> cachePath_;
    std::deque<FaceId, Allocator<FaceId>> active_[2];
    Vector<FaceId> orphans_;

    // process given active face which should belong to given side (left or right)
    void processActive_( FaceId f, int side );
    // augment the path joined at edge e
    void augment_( EdgeId e );
    // adapt orphans_ from given side
    void adapt_( int side );
    // makes the face to the right of e the parent of f = left( e )
    void setParent_( FaceId f, EdgeId e, int side );
    // converts f in orphan, writing cached capacity to its parent back into capacity_
    void addOrphan_( FaceId f, int side );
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
    cachePath_.resize( szF );

    capacity_.resize( topology.edgeSize() );
    ParallelFor( 0_ue, UndirectedEdgeId( topology.undirectedEdgeSize() ), [&]( UndirectedEdgeId ue )
    {
        if ( topology.isLoneEdge( ue ) )
            return;
        const EdgeId e( ue );
        capacity_[e] = capacity_[e.sym()] = metric( e );
    } );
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
            setParent_( r, e.sym(), side );
            assert( checkNotSaturatedPath_( r, side ) );
            active_[side].push_back( r );
        }
    }
}

void GraphCut::setParent_( FaceId f, EdgeId e, int side )
{
    assert( topology_.left( e ) == f );
    parent_[f] = e;
    cachePath_[f] = CachePath{ topology_.right( e ), capacity_[side == Left ? e.sym() : e] };
}

void GraphCut::addOrphan_( FaceId f, int side )
{
    const auto e = parent_[f];
    assert( e && topology_.left( e ) == f );
    auto & treeCapacity = capacity_[side == Left ? e.sym() : e];
    auto & backCapacity = capacity_[side == Left ? e : e.sym()];
    const auto cached = cachePath_[f].capacityToParent;
    assert( cached >= 0 && treeCapacity >= cached );
    backCapacity += treeCapacity - cached;
    treeCapacity = cached;
    parent_[f] = EdgeId{};
    cachePath_[f].parent = FaceId{};
#ifndef NDEBUG
    cachePath_[f].capacityToParent = -1;
#endif
    orphans_.push_back( f );
}

void GraphCut::augment_( EdgeId e )
{
    auto l = topology_.left( e );
    auto r = topology_.right( e );
    assert( l && r );

    // minimal capacities along the paths from l and r to roots, zero means "need update"
    float leftCapacity = 0;
    float rightCapacity = 0;
    for ( ;; )
    {
        assert( filled_[Left].test( l ) );
        assert( !filled_[Left].test( r ) );
        assert( filled_[Right].test( r ) );
        assert( !filled_[Right].test( l ) );
        assert( checkNotSaturatedPath_( l, Left ) );
        assert( checkNotSaturatedPath_( r, Right ) );

        const auto joinCapacity = capacity_[e];
        assert( joinCapacity >= 0 );
        if ( joinCapacity == 0 )
            break;

        if ( leftCapacity <= 0 )
        {
            leftCapacity = FLT_MAX;
            for ( auto f = l;; )
            {
                const auto & c = cachePath_[f];
                if ( !c.parent )
                    break;
                leftCapacity = std::min( leftCapacity, c.capacityToParent );
                f = c.parent;
            }
        }
        if ( rightCapacity <= 0 )
        {
            rightCapacity = FLT_MAX;
            for ( auto f = r;; )
            {
                const auto & c = cachePath_[f];
                if ( !c.parent )
                    break;
                rightCapacity = std::min( rightCapacity, c.capacityToParent );
                f = c.parent;
            }
        }

        const auto minResidualCapacity = std::min( { joinCapacity, leftCapacity, rightCapacity } );
        assert( minResidualCapacity > 0 );
        capacity_[e] -= minResidualCapacity;
        capacity_[e.sym()] += minResidualCapacity;
        leftCapacity -= minResidualCapacity;
        rightCapacity -= minResidualCapacity;

        assert( orphans_.empty() );
        for ( auto f = l;; )
        {
            const auto parent = cachePath_[f].parent;
            if ( !parent )
                break;
            if ( ( cachePath_[f].capacityToParent -= minResidualCapacity ) == 0 )
                addOrphan_( f, Left );
            f = parent;
        }
        adapt_( Left );

        assert( orphans_.empty() );
        for ( auto f = r;; )
        {
            const auto parent = cachePath_[f].parent;
            if ( !parent )
                break;
            if ( ( cachePath_[f].capacityToParent -= minResidualCapacity ) == 0 )
                addOrphan_( f, Right );
            f = parent;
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
        assert( !parent_[f] );
        bool hasChildren = false;
        for ( EdgeId e : leftRing( topology_, f ) )
        {
            auto r = topology_.right( e );
            if ( !r || !filled_[side].test( r ) || parent_[r] != e.sym() )
                continue;
            // r is a child of f, the capacities of the edge between them in capacity_ are outdated
            hasChildren = true;
            if ( capacity_[e] + capacity_[e.sym()] - cachePath_[r].capacityToParent > 0 )
                active_[side].push_front( r );
        }
        for ( EdgeId e : leftRing( topology_, f ) )
        {
            auto r = topology_.right( e );
            if ( !r || !filled_[side].test( r ) || parent_[r] == e.sym() )
                continue;
            auto cap = capacity_[side == Right ? e : e.sym()];
            if ( cap > 0 )
            {
                // without children, f cannot be a grandparent of anyone
                if ( hasChildren && isGrandparent_( r, f ) )
                    active_[side].push_front( r );
                else
                {
                    setParent_( f, e, side );
                    assert( checkNotSaturatedPath_( f, side ) );
                    break;
                }
            }
        }
        if ( !parent_[f] )
        {
            // parent has not been found
            filled_[side].reset( f );
            EdgeId otherSideParent;
            for ( EdgeId e : leftRing( topology_, f ) )
            {
                auto r = topology_.right( e );
                if ( !r )
                    continue;
                if ( e.sym() == parent_[r] )
                {
                    assert( filled_[side].test( r ) );
                    addOrphan_( r, side );
                }
                if ( !otherSideParent && filled_[1 - side].test( r ) && capacity_[e] != ContourEdge && capacity_[side == Left ? e : e.sym()] > 0 )
                    otherSideParent = e;
            }
            if ( otherSideParent )
            {
                // join the tree of the other side immediately instead of waiting for its growth
                filled_[1 - side].set( f );
                setParent_( f, otherSideParent, 1 - side );
                assert( checkNotSaturatedPath_( f, 1 - side ) );
                active_[1 - side].push_front( f );
            }
        }
    }
}

bool GraphCut::isGrandparent_( FaceId f, FaceId grand ) const
{
    while ( f != grand )
    {
        f = cachePath_[f].parent;
        if ( !f )
            return false;
    }
    return true;
}

bool GraphCut::checkNotSaturatedPath_( FaceId f, int side ) const
{
    for ( ;; )
    {
        assert( filled_[side].test( f ) );
        assert( !filled_[1 - side].test( f ) );
        const auto & c = cachePath_[f];
        if ( !c.parent )
            return true;
        assert( c.capacityToParent > 0 );
        f = c.parent;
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

} // namespace MR
