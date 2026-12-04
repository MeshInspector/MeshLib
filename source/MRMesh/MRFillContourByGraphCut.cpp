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

class SlotTag;
/// id of a dual edge going out of a face; the dual edges of each face have consecutive ids
using SlotId = Id<SlotTag>;

// dual edge from a face to its neighbor
struct Slot
{
    FaceId nei;   // the face to the right of the primal edge, invalid for boundary edges
    SlotId back;  // the slot of the opposite dual edge from nei to this face
    float cap = 0; // residual capacity of this dual edge
};
static_assert( sizeof( Slot ) == 12 );

// cached information about the edge toward tree root in a face
struct CachePath
{
    FaceId parent;
    // valid capacity of the edge to the parent in the current forest (from the parent for Left side and to the parent for Right side),
    // both capacities of the same edge in slots_ are outdated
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
    Vector<SlotId, FaceId> firstSlot_; // the slots of face f are [firstSlot_[f], firstSlot_[f+1])
    Vector<Slot, SlotId> slots_;
    FaceBitSet filled_[2];
    Vector<SlotId, FaceId> parentSlot_; // the slot of this face pointing to its parent, invalid for root faces
    Vector<CachePath, FaceId> cachePath_;
    std::deque<FaceId, Allocator<FaceId>> active_[2];
    Vector<FaceId> orphans_;

    // returns the slot of given primal edge in its left face
    SlotId slotOf_( EdgeId e ) const;
    // residual capacity of the dual edge in given slot from the side of the tree root
    float treeCapacity_( SlotId s, int side ) const { return side == Left ? slots_[slots_[s].back].cap : slots_[s].cap; }
    // process given active face which should belong to given side (left or right)
    void processActive_( FaceId f, int side );
    // augment the path joined at the dual edge going from a left face l in slot s
    void augment_( FaceId l, SlotId s );
    // adapt orphans_ from given side
    void adapt_( int side );
    // makes the neighbor in slot s the parent of f
    void setParent_( FaceId f, SlotId s, int side );
    // converts f in orphan, writing cached capacity to its parent back into slots_
    void addOrphan_( FaceId f, int side );
    // tests whether grand is a grandparent of child
    bool isGrandparent_( FaceId child, FaceId grand ) const;
    // checks that there is not saturated path from f to a root
    bool checkNotSaturatedPath_( FaceId f, int side ) const;
};

GraphCut::GraphCut( const MeshTopology & topology, const EdgeMetric & metric ) : topology_( topology )
{
    MR_TIMER;

    const auto szF = topology.lastValidFace() + 1;
    filled_[0].resize( szF );
    filled_[1].resize( szF );
    parentSlot_.resize( szF );
    cachePath_.resize( szF );

    firstSlot_.resize( szF + 1 );
    SlotId n( 0 );
    for ( FaceId f( 0 ); f < szF; ++f )
    {
        firstSlot_[f] = n;
        if ( topology.hasFace( f ) )
            n += topology.getFaceDegree( f );
    }
    firstSlot_[FaceId( szF )] = n;

    slots_.resize( n );
    Vector<EdgeId, SlotId> slotEdge( n );
    ParallelFor( 0_f, FaceId( szF ), [&]( FaceId f )
    {
        if ( !topology.hasFace( f ) )
            return;
        auto s = firstSlot_[f];
        for ( EdgeId e : leftRing( topology, f ) )
        {
            slots_[s].nei = topology.right( e );
            slotEdge[s] = e;
            ++s;
        }
        assert( s == firstSlot_[f + 1] );
    } );
    ParallelFor( 0_f, FaceId( szF ), [&]( FaceId f )
    {
        for ( auto s = firstSlot_[f]; s < firstSlot_[f + 1]; ++s )
        {
            const auto r = slots_[s].nei;
            if ( !r )
                continue;
            const auto e = slotEdge[s];
            auto bs = firstSlot_[r];
            while ( slotEdge[bs] != e.sym() )
                ++bs;
            assert( bs < firstSlot_[r + 1] );
            slots_[s].back = bs;
            if ( e.even() )
                slots_[s].cap = slots_[bs].cap = metric( e );
        }
    } );
}

SlotId GraphCut::slotOf_( EdgeId e ) const
{
    const auto f = topology_.left( e );
    assert( f );
    auto s = firstSlot_[f];
    for ( EdgeId ei : leftRing( topology_, f ) )
    {
        if ( ei == e )
            return s;
        ++s;
    }
    assert( false );
    return {};
}

void GraphCut::addContour( const EdgePath & contour )
{
    MR_TIMER;

    for ( auto e : contour )
        if ( topology_.left( e ) )
            slots_[slotOf_( e )].cap = ContourEdge;

    for ( auto e : contour )
    {
        auto l = topology_.left( e );
        auto r = topology_.right( e );
        if ( r )
        {
            auto & backCap = slots_[slotOf_( e.sym() )].cap;
            if ( backCap == ContourEdge )
                continue;
            backCap = ContourEdge;
        }
        if ( l )
        {
            if ( !filled_[Left].test_set( l ) )
                active_[Left].push_back( l );
        }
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

    const auto parent = parentSlot_[f];
    for ( auto s = firstSlot_[f]; s < firstSlot_[f + 1]; ++s )
    {
        const auto & slot = slots_[s];
        if ( s == parent || slot.cap == ContourEdge )
            continue;
        const auto r = slot.nei;
        if ( !r )
            continue;
        if ( filled_[1 - side].test( r ) )
        {
            side == Left ? augment_( f, s ) : augment_( r, slot.back );
            if ( !filled_[side].test( f ) )
                return; // face has changed the side during augmentation
        }
        else if ( !filled_[side].test( r ) && ( side == Left ? slot.cap : slots_[slot.back].cap ) > 0 )
        {
            filled_[side].set( r );
            setParent_( r, slot.back, side );
            assert( checkNotSaturatedPath_( r, side ) );
            active_[side].push_back( r );
        }
    }
}

void GraphCut::setParent_( FaceId f, SlotId s, int side )
{
    assert( s >= firstSlot_[f] && s < firstSlot_[f + 1] );
    parentSlot_[f] = s;
    cachePath_[f] = CachePath{ slots_[s].nei, treeCapacity_( s, side ) };
}

void GraphCut::addOrphan_( FaceId f, int side )
{
    const auto s = parentSlot_[f];
    assert( s );
    const auto bs = slots_[s].back;
    auto & treeCapacity = slots_[side == Left ? bs : s].cap;
    auto & backCapacity = slots_[side == Left ? s : bs].cap;
    const auto cached = cachePath_[f].capacityToParent;
    assert( cached >= 0 && treeCapacity >= cached );
    backCapacity += treeCapacity - cached;
    treeCapacity = cached;
    parentSlot_[f] = SlotId{};
    cachePath_[f].parent = FaceId{};
#ifndef NDEBUG
    cachePath_[f].capacityToParent = -1;
#endif
    orphans_.push_back( f );
}

void GraphCut::augment_( FaceId l, SlotId s )
{
    assert( s >= firstSlot_[l] && s < firstSlot_[l + 1] );
    const auto r = slots_[s].nei;
    const auto bs = slots_[s].back;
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

        const auto joinCapacity = slots_[s].cap;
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
        slots_[s].cap -= minResidualCapacity;
        slots_[bs].cap += minResidualCapacity;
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
        assert( !parentSlot_[f] );
        bool hasChildren = false;
        for ( auto s = firstSlot_[f]; s < firstSlot_[f + 1]; ++s )
        {
            const auto & slot = slots_[s];
            const auto r = slot.nei;
            if ( !r || !filled_[side].test( r ) || parentSlot_[r] != slot.back )
                continue;
            // r is a child of f, the capacities of the edge between them in slots_ are outdated
            hasChildren = true;
            if ( slot.cap + slots_[slot.back].cap - cachePath_[r].capacityToParent > 0 )
                active_[side].push_front( r );
        }
        for ( auto s = firstSlot_[f]; s < firstSlot_[f + 1]; ++s )
        {
            const auto & slot = slots_[s];
            const auto r = slot.nei;
            if ( !r || !filled_[side].test( r ) || parentSlot_[r] == slot.back )
                continue;
            if ( treeCapacity_( s, side ) > 0 )
            {
                // without children, f cannot be a grandparent of anyone
                if ( hasChildren && isGrandparent_( r, f ) )
                    active_[side].push_front( r );
                else
                {
                    setParent_( f, s, side );
                    assert( checkNotSaturatedPath_( f, side ) );
                    break;
                }
            }
        }
        if ( !parentSlot_[f] )
        {
            // parent has not been found
            filled_[side].reset( f );
            SlotId otherSideParent;
            for ( auto s = firstSlot_[f]; s < firstSlot_[f + 1]; ++s )
            {
                const auto & slot = slots_[s];
                const auto r = slot.nei;
                if ( !r )
                    continue;
                if ( parentSlot_[r] == slot.back )
                {
                    assert( filled_[side].test( r ) );
                    addOrphan_( r, side );
                }
                if ( !otherSideParent && filled_[1 - side].test( r ) && slot.cap != ContourEdge && treeCapacity_( s, 1 - side ) > 0 )
                    otherSideParent = s;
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
