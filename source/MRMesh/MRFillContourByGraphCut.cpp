#include "MRFillContourByGraphCut.h"
#include "MRMeshTopology.h"
#include "MRMesh.h"
#include "MRRegionBoundary.h"
#include "MREdgeMetric.h"
#include "MRMapOrHashMap.h"
#include "MRPartMapping.h"
#include "MRMeshComponents.h"
#include "MREdgeIterator.h"
#include "MRRingIterator.h"
#include "MRBitSet.h"
#include "MRBitSetParallelFor.h"
#include "MRParallelFor.h"
#include "MRTimer.h"
#include "MRPch/MRTBB.h"
#include <algorithm>
#include <atomic>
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
    float cap;    // residual capacity of this dual edge (of the opposite dual edge during push-relabel)
    Slot() : cap( 0 ) {}
    Slot( NoInit ) : nei( noInit ), back( noInit ) {}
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

// push-relabel data of a face
struct Node
{
    int label = 0;     // lower bound of the distance to a source face in the residual graph
    float excess = 0;  // the flow that entered the face and has not left it yet
    FaceId next, prev; // the neighbors in the list of faces with the same label
};
static_assert( sizeof( Node ) == 16 );

/// completes the maximal flow by push-relabel method with the highest label selection, global relabeling and gap heuristics;
/// it pushes the flow backward from sink faces to source faces, so in the end the faces that can reach a source face
/// are exactly the faces reachable from source faces in the residual graph, same as Left tree of augmenting paths
class PushRelabel
{
public:
    /// \param slots with residual capacities exchanged in every pair of opposite dual edges
    /// \param state Left + 1 for source faces, Right + 1 for sink faces, 0 for other faces
    PushRelabel( const Vector<SlotId, FaceId> & firstSlot, Vector<Slot, SlotId> slots, Vector<std::uint8_t, FaceId> state,
        Vector<FaceId> sources, const Vector<FaceId> & sinks );
    /// returns the faces on the left side of the minimal cut, or nothing if stopped from outside
    FaceBitSet run( const ProgressCallback& progress, size_t numCycles, const std::atomic<bool> & stop );

private:
    const Vector<SlotId, FaceId> & firstSlot_;
    Vector<Slot, SlotId> slots_;
    Vector<std::uint8_t, FaceId> state_;
    Vector<FaceId> sources_; // only the source faces having other neighbors, where global relabeling starts
    Vector<Node, FaceId> nodes_;
    Vector<std::uint8_t, FaceId> cur_; // local index of the first slot of the face not yet found inadmissible
    Vector<FaceId> activeHead_, inactiveHead_; // per label: the lists of faces with and without excess
    Vector<FaceId> queue_;
    Vector<SlotId> sinkSlots_; // not saturated dual edges from sink faces
    int n_ = 0;    // the label of faces that cannot reach source faces
    int aMax_ = 0; // no active faces have larger label
    int dMax_ = 0; // no listed faces have larger label
    size_t relabels_ = 0; // after the last global relabeling

    void addActive_( FaceId f, int label );
    void addInactive_( FaceId f, int label );
    void removeInactive_( FaceId f, int label );
    // pushes the excess of f to its neighbors with relabeling of f as necessary
    void discharge_( FaceId f );
    // layer g became empty, so all faces with larger labels cannot reach source faces
    void gap_( int g );
    // sets exact distances to source faces in the residual graph as labels
    void globalRelabel_();
    // pushes 1/parts of remaining capacities of the edges from sink faces;
    // all capacities at once would make much more excess than the maximal flow, and it takes long to find that it cannot reach sources
    void release_( int parts );
};

/// finds the minimal cut between source (Left) and sink (Right) faces:
/// starts by augmenting paths between two search trees, which is the fastest while the paths are short,
/// and if that takes too much work, push-relabel method starts from the same flow in parallel, and the first to finish gives the result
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
    // two lower bits: 1 for Left side, 2 for Right side, 0 for no side;
    // upper bits: 1 + local index of the slot pointing to the parent, 0 for root faces
    Vector<std::uint8_t, FaceId> state_;
    Vector<CachePath, FaceId> cachePath_;
    std::deque<FaceId, Allocator<FaceId>> active_[2];
    Vector<FaceId> orphans_;
    Vector<FaceId> seeds_[2];
    Vector<SlotId> contourSlots_;
    size_t work_ = 0; // the number of orphans and path steps processed
    size_t augmentations_ = 0;

    // returns true if face f is on given side
    bool isSide_( FaceId f, int side ) const { return ( state_[f] & 3 ) == side + 1; }
    // returns true if face f is on no side
    bool isFree_( FaceId f ) const { return ( state_[f] & 3 ) == 0; }
    // the slot of this face pointing to its parent, invalid for root faces
    SlotId parentSlot_( FaceId f ) const { const int i = state_[f] >> 2; return i ? SlotId( int( firstSlot_[f] ) + i - 1 ) : SlotId{}; }
    // returns the slot of given primal edge in its left face
    SlotId slotOf_( EdgeId e ) const;
    // residual capacity of the dual edge in given slot from the side of the tree root
    float treeCapacity_( SlotId s, int side ) const { return side == Left ? slots_[slots_[s].back].cap : slots_[s].cap; }
    // process one active face from each side
    void step_();
    // returns the faces on the left side
    FaceBitSet leftFaces_() const;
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
    // races push-relabel method against further path augmentation, returns the faces on the left side of the minimal cut
    FaceBitSet race_( const ProgressCallback& progress, size_t numCycles );
};

GraphCut::GraphCut( const MeshTopology & topology, const EdgeMetric & metric ) : topology_( topology )
{
    MR_TIMER;

    const auto szF = topology.lastValidFace() + 1;
    state_.resize( szF );
    cachePath_.resize( szF );

    firstSlot_.resize( szF + 1 );
    // the number of slots in each face, then their prefix sums
    ParallelFor( 0_f, FaceId( szF ), [&]( FaceId f )
    {
        const int d = topology.hasFace( f ) ? topology.getFaceDegree( f ) : 0;
        assert( d < 63 ); // local slot index must fit in state_
        firstSlot_[f + 1] = SlotId( d );
    } );
    firstSlot_[0_f] = SlotId( 0 );
    for ( FaceId f( 0 ); f < szF; ++f )
        firstSlot_[f + 1] += firstSlot_[f];
    const auto n = firstSlot_[FaceId( szF )];

    slots_.resizeNoInit( n );
    ParallelFor( 0_f, FaceId( szF ), [&]( FaceId f )
    {
        if ( !topology.hasFace( f ) )
            return;
        auto s = firstSlot_[f];
        for ( EdgeId e : leftRing( topology, f ) )
        {
            auto & slot = slots_[s++];
            const auto r = slot.nei = topology.right( e );
            if ( !r )
            {
                slot.back = SlotId{};
                slot.cap = 0;
                continue;
            }
            // the position of e.sym() among the edges of r
            auto bs = firstSlot_[r];
            for ( auto x = topology.edgeWithLeft( r ); x != e.sym(); x = topology.prev( x.sym() ) )
                ++bs;
            assert( bs < firstSlot_[r + 1] );
            slot.back = bs;
            // both capacities of an edge are written by one thread
            if ( e.even() )
                slot.cap = slots_[bs].cap = metric( e );
        }
        assert( s == firstSlot_[f + 1] );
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
        {
            const auto s = slotOf_( e );
            slots_[s].cap = ContourEdge;
            contourSlots_.push_back( s );
        }

    for ( auto e : contour )
    {
        auto l = topology_.left( e );
        auto r = topology_.right( e );
        if ( r )
        {
            const auto bs = slotOf_( e.sym() );
            auto & backCap = slots_[bs].cap;
            if ( backCap == ContourEdge )
                continue;
            backCap = ContourEdge;
            contourSlots_.push_back( bs );
        }
        if ( l && !( state_[l] & 1 ) )
        {
            state_[l] |= 1;
            seeds_[Left].push_back( l );
        }
        if ( r && !( state_[r] & 2 ) )
        {
            state_[r] |= 2;
            seeds_[Right].push_back( r );
        }
    }

    // faces on both sides belong to none
    for ( int side : { Left, Right } )
        for ( auto f : seeds_[side] )
            if ( state_[f] == 3 )
                state_[f] = 0;
}

void GraphCut::addFaces( FaceBitSet source, FaceBitSet sink )
{
    MR_TIMER;

    // ignore faces marked simultaneously as source and sink
    const auto bothLabels = source & sink;
    source -= bothLabels;
    sink -= bothLabels;

    // do not change already filled faces
    for ( auto f : source )
    {
        if ( isFree_( f ) )
        {
            state_[f] = Left + 1;
            seeds_[Left].push_back( f );
        }
    }
    for ( auto f : sink )
    {
        if ( isFree_( f ) )
        {
            state_[f] = Right + 1;
            seeds_[Right].push_back( f );
        }
    }
}

FaceBitSet GraphCut::fillLeft( const ProgressCallback& progress )
{
    MR_TIMER;

    // the flow does not pass through contour edges
    for ( auto s : contourSlots_ )
        slots_[s].cap = 0;
    for ( int side : { Left, Right } )
    {
        std::erase_if( seeds_[side].vec, [&]( FaceId f ) { return state_[f] != side + 1; } );
        active_[side].assign( seeds_[side].vec.begin(), seeds_[side].vec.end() );
    }

    // too much work in total, or some work with long paths and many orphans per augmentation: push-relabel is typically faster
    const size_t maxWork = 16 * state_.size();
    const size_t minWork = 4 * state_.size();
    const size_t maxWorkPerAugmentation = 500;
    size_t numCycles = 0;
    while ( !active_[Left].empty() )
    {
        if ( work_ > maxWork || ( work_ > minWork && work_ > maxWorkPerAugmentation * augmentations_ ) )
            return race_( progress, numCycles );

        step_();
        ++numCycles;
        if ( !reportProgress( progress,
            [numCycles]() { return std::erf( numCycles * 1e-7f ); }, // report 84% for numCycles == 10'000'000
            numCycles, 65536 ) )
            break;
    }

    // this will return all connected components without single Left seed on them
    // if ( active_[Right].empty() )
    //    return topology_.getValidFaces() - (faces on Right side);

    return leftFaces_();
}

inline void GraphCut::step_()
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
}

FaceBitSet GraphCut::leftFaces_() const
{
    FaceBitSet res( state_.size() );
    BitSetParallelForAll( res, [&]( FaceId f )
    {
        if ( isSide_( f, Left ) )
            res.set( f );
    } );
    return res;
}

void GraphCut::processActive_( FaceId f, int side )
{
    if ( !isSide_( f, side ) )
        return; // face has changed the side since the moment it was put in the queue

    const auto parent = parentSlot_( f );
    for ( auto s = firstSlot_[f]; s < firstSlot_[f + 1]; ++s )
    {
        const auto & slot = slots_[s];
        if ( s == parent )
            continue;
        const auto r = slot.nei;
        if ( !r )
            continue;
        if ( isSide_( r, 1 - side ) )
        {
            side == Left ? augment_( f, s ) : augment_( r, slot.back );
            if ( !isSide_( f, side ) )
                return; // face has changed the side during augmentation
        }
        else if ( isFree_( r ) && ( side == Left ? slot.cap : slots_[slot.back].cap ) > 0 )
        {
            state_[r] = std::uint8_t( side + 1 );
            setParent_( r, slot.back, side );
            assert( checkNotSaturatedPath_( r, side ) );
            active_[side].push_back( r );
        }
    }
}

void GraphCut::setParent_( FaceId f, SlotId s, int side )
{
    assert( s >= firstSlot_[f] && s < firstSlot_[f + 1] );
    state_[f] = std::uint8_t( ( state_[f] & 3 ) | ( ( int( s ) - int( firstSlot_[f] ) + 1 ) << 2 ) );
    cachePath_[f] = CachePath{ slots_[s].nei, treeCapacity_( s, side ) };
}

void GraphCut::addOrphan_( FaceId f, int side )
{
    const auto s = parentSlot_( f );
    assert( s );
    const auto bs = slots_[s].back;
    auto & treeCapacity = slots_[side == Left ? bs : s].cap;
    auto & backCapacity = slots_[side == Left ? s : bs].cap;
    const auto cached = cachePath_[f].capacityToParent;
    assert( cached >= 0 && treeCapacity >= cached );
    backCapacity += treeCapacity - cached;
    treeCapacity = cached;
    state_[f] &= 3;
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
        assert( isSide_( l, Left ) );
        assert( isSide_( r, Right ) );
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

        ++augmentations_;
        assert( orphans_.empty() );
        for ( auto f = l;; )
        {
            const auto parent = cachePath_[f].parent;
            if ( !parent )
                break;
            ++work_;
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
            ++work_;
            if ( ( cachePath_[f].capacityToParent -= minResidualCapacity ) == 0 )
                addOrphan_( f, Right );
            f = parent;
        }
        adapt_( Right );

        if ( !isSide_( l, Left ) || !isSide_( r, Right ) )
            break;
    }
}

void GraphCut::adapt_( int side )
{
    while ( !orphans_.empty() )
    {
        auto f = orphans_.back();
        orphans_.pop_back();
        ++work_;
        if ( !isSide_( f, side ) )
            continue;
        assert( !parentSlot_( f ) );
        bool hasChildren = false;
        for ( auto s = firstSlot_[f]; s < firstSlot_[f + 1]; ++s )
        {
            const auto & slot = slots_[s];
            const auto r = slot.nei;
            if ( !r || cachePath_[r].parent != f )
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
            if ( !r || !isSide_( r, side ) || cachePath_[r].parent == f )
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
        if ( !parentSlot_( f ) )
        {
            // parent has not been found
            state_[f] = 0;
            SlotId otherSideParent;
            for ( auto s = firstSlot_[f]; s < firstSlot_[f + 1]; ++s )
            {
                const auto & slot = slots_[s];
                const auto r = slot.nei;
                if ( !r )
                    continue;
                if ( cachePath_[r].parent == f )
                {
                    assert( isSide_( r, side ) );
                    addOrphan_( r, side );
                }
                if ( !otherSideParent && isSide_( r, 1 - side ) && treeCapacity_( s, 1 - side ) > 0 )
                    otherSideParent = s;
            }
            if ( otherSideParent )
            {
                // join the tree of the other side immediately instead of waiting for its growth
                state_[f] = std::uint8_t( 2 - side );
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

bool GraphCut::checkNotSaturatedPath_( FaceId f, [[maybe_unused]] int side ) const
{
    for ( ;; )
    {
        assert( isSide_( f, side ) );
        const auto & c = cachePath_[f];
        if ( !c.parent )
            return true;
        assert( c.capacityToParent > 0 );
        f = c.parent;
    }
}

FaceBitSet GraphCut::race_( const ProgressCallback& progress, size_t numCycles )
{
    MR_TIMER;

    // push-relabel gets a copy of the residual graph with the capacities of opposite dual edges exchanged,
    // to continue with the same flow in backward direction
    Vector<Slot, SlotId> slots;
    slots.resizeNoInit( slots_.size() );
    ParallelFor( state_, [&]( FaceId f )
    {
        const auto parent = parentSlot_( f );
        for ( auto s = firstSlot_[f]; s < firstSlot_[f + 1]; ++s )
        {
            const auto & slot = slots_[s];
            auto & res = slots[s];
            res.nei = slot.nei;
            res.back = slot.back;
            res.cap = 0;
            const auto r = slot.nei;
            if ( !r )
                continue;
            res.cap = slots_[slot.back].cap;
            // actual capacity of a tree edge from the side of the root is in the cache of the child face
            if ( s == parent )
            {
                const auto cached = cachePath_[f].capacityToParent;
                res.cap = isSide_( f, Left ) ? cached : res.cap + ( slot.cap - cached );
            }
            else if ( slot.back == parentSlot_( r ) )
            {
                const auto cached = cachePath_[r].capacityToParent;
                res.cap = isSide_( r, Left ) ? res.cap + ( slot.cap - cached ) : cached;
            }
        }
    } );
    // path augmentation continues in another thread: it can be near the end, where push-relabel takes longer
    std::atomic<bool> stop{ false };
    bool augmented = false;
    tbb::task_group group;
    group.run( [&]
    {
        while ( !active_[Left].empty() )
        {
            if ( stop.load( std::memory_order_relaxed ) )
                return;
            step_();
        }
        augmented = true;
        stop = true;
    } );
    // isolation prevents this thread from taking the above task while it waits for parallel loops
    auto res = tbb::this_task_arena::isolate( [&]
    {
        Vector<std::uint8_t, FaceId> state( state_.size() );
        for ( int side : { Left, Right } )
            for ( auto f : seeds_[side] )
                state[f] = std::uint8_t( side + 1 );
        PushRelabel pr( firstSlot_, std::move( slots ), std::move( state ), std::move( seeds_[Left] ), seeds_[Right] );
        return pr.run( progress, numCycles, stop );
    } );
    stop = true;
    group.wait();
    return augmented ? leftFaces_() : res;
}

PushRelabel::PushRelabel( const Vector<SlotId, FaceId> & firstSlot, Vector<Slot, SlotId> slots, Vector<std::uint8_t, FaceId> state,
    Vector<FaceId> sources, const Vector<FaceId> & sinks )
    : firstSlot_( firstSlot ), slots_( std::move( slots ) ), state_( std::move( state ) ), sources_( std::move( sources ) )
{
    std::erase_if( sources_.vec, [&]( FaceId f )
    {
        for ( auto s = firstSlot_[f]; s < firstSlot_[f + 1]; ++s )
            if ( const auto r = slots_[s].nei; r && state_[r] != Left + 1 )
                return false;
        return true;
    } );

    const auto szF = state_.size();
    n_ = int( szF );
    nodes_.resize( szF );
    cur_.resize( szF );
    activeHead_.resize( szF + 1 );
    inactiveHead_.resize( szF + 1 );
    queue_.reserve( szF );

    for ( auto f : sinks )
    {
        for ( auto s = firstSlot_[f]; s < firstSlot_[f + 1]; ++s )
        {
            auto & slot = slots_[s];
            if ( slot.cap <= 0 || state_[slot.nei] == Right + 1 )
                continue;
            if ( state_[slot.nei] == 0 )
                sinkSlots_.push_back( s );
            else
            {
                // saturate the edge from sink to source
                slots_[slot.back].cap += slot.cap;
                slot.cap = 0;
            }
        }
    }
}

FaceBitSet PushRelabel::run( const ProgressCallback& progress, size_t numCycles, const std::atomic<bool> & stop )
{
    MR_TIMER;

    globalRelabel_();
    int stagesLeft = 16;
    release_( stagesLeft-- );

    const size_t relabelsBetweenGlobal = state_.size();
    for ( ;; )
    {
        if ( stop.load( std::memory_order_relaxed ) )
            return {};
        if ( aMax_ <= 0 )
        {
            if ( stagesLeft <= 0 )
                break;
            release_( stagesLeft-- );
            continue;
        }
        const auto f = activeHead_[aMax_];
        if ( !f )
        {
            --aMax_;
            continue;
        }
        activeHead_[aMax_] = nodes_[f].next;
        discharge_( f );
        if ( relabels_ >= relabelsBetweenGlobal )
            globalRelabel_();

        ++numCycles;
        if ( !reportProgress( progress,
            [numCycles]() { return std::erf( numCycles * 1e-7f ); },
            numCycles, 65536 ) )
            break;
    }

    globalRelabel_();
    FaceBitSet res( state_.size() );
    BitSetParallelForAll( res, [&]( FaceId f )
    {
        if ( nodes_[f].label < n_ )
            res.set( f );
    } );
    return res;
}

inline void PushRelabel::addActive_( FaceId f, int label )
{
    nodes_[f].next = activeHead_[label];
    activeHead_[label] = f;
    if ( label > aMax_ )
        aMax_ = label;
}

inline void PushRelabel::addInactive_( FaceId f, int label )
{
    auto & n = nodes_[f];
    auto & head = inactiveHead_[label];
    n.next = head;
    n.prev = FaceId{};
    if ( head )
        nodes_[head].prev = f;
    head = f;
}

inline void PushRelabel::removeInactive_( FaceId f, int label )
{
    const auto & n = nodes_[f];
    if ( n.next )
        nodes_[n.next].prev = n.prev;
    if ( n.prev )
        nodes_[n.prev].next = n.next;
    else
        inactiveHead_[label] = n.next;
}

void PushRelabel::discharge_( FaceId f )
{
    auto & nf = nodes_[f];
    assert( nf.excess > 0 );
    const auto s0 = firstSlot_[f], s1 = firstSlot_[f + 1];
    for ( ;; )
    {
        const int label = nf.label;
        assert( label > 0 && label < n_ );
        auto s = s0 + cur_[f];
        for ( ; s < s1; ++s )
        {
            auto & slot = slots_[s];
            if ( slot.cap <= 0 )
                continue;
            const auto r = slot.nei;
            auto & nr = nodes_[r];
            if ( nr.label != label - 1 )
                continue;
            const auto d = std::min( nf.excess, slot.cap );
            slot.cap -= d;
            slots_[slot.back].cap += d;
            nf.excess -= d;
            if ( label > 1 ) // otherwise r is a source face
            {
                if ( nr.excess == 0 )
                {
                    removeInactive_( r, label - 1 );
                    addActive_( r, label - 1 );
                }
                nr.excess += d;
            }
            if ( nf.excess == 0 )
                break;
        }
        if ( s < s1 )
        {
            cur_[f] = std::uint8_t( s - s0 );
            addInactive_( f, label );
            return;
        }

        // relabel
        ++relabels_;
        int minLabel = n_;
        auto minSlot = s0;
        for ( s = s0; s < s1; ++s )
        {
            const auto & slot = slots_[s];
            if ( slot.cap <= 0 )
                continue;
            const auto l = nodes_[slot.nei].label;
            if ( l < minLabel )
            {
                minLabel = l;
                minSlot = s;
            }
        }
        if ( !activeHead_[label] && !inactiveHead_[label] )
        {
            nf.label = n_;
            gap_( label );
            return;
        }
        if ( minLabel + 1 >= n_ )
        {
            nf.label = n_;
            return;
        }
        nf.label = minLabel + 1;
        cur_[f] = std::uint8_t( minSlot - s0 );
        if ( nf.label > dMax_ )
            dMax_ = nf.label;
    }
}

void PushRelabel::release_( int parts )
{
    for ( auto s : sinkSlots_ )
    {
        auto & slot = slots_[s];
        auto & n = nodes_[slot.nei];
        if ( n.label >= n_ || slot.cap <= 0 )
            continue;
        const auto d = parts > 1 ? slot.cap / parts : slot.cap;
        if ( d <= 0 )
            continue;
        if ( n.excess == 0 )
        {
            removeInactive_( slot.nei, n.label );
            addActive_( slot.nei, n.label );
        }
        n.excess += d;
        slot.cap -= d;
        slots_[slot.back].cap += d;
    }
}

void PushRelabel::gap_( int g )
{
    for ( int l = g + 1; l <= dMax_; ++l )
    {
        assert( !activeHead_[l] );
        for ( auto f = inactiveHead_[l]; f; f = nodes_[f].next )
        {
            nodes_[f].label = n_;
        }
        inactiveHead_[l] = FaceId{};
    }
    dMax_ = aMax_ = g - 1;
}

void PushRelabel::globalRelabel_()
{
    relabels_ = 0;
    std::fill( activeHead_.vec.begin(), activeHead_.vec.begin() + dMax_ + 1, FaceId{} );
    std::fill( inactiveHead_.vec.begin(), inactiveHead_.vec.begin() + dMax_ + 1, FaceId{} );
    ParallelFor( nodes_, [&]( FaceId f )
    {
        nodes_[f].label = state_[f] == Left + 1 ? 0 : n_;
        cur_[f] = 0;
    } );
    queue_.assign( sources_.vec.begin(), sources_.vec.end() );
    aMax_ = dMax_ = 0;
    for ( size_t i = 0; i < queue_.size(); ++i )
    {
        const auto f = queue_[i];
        const int label = nodes_[f].label + 1;
        for ( auto s = firstSlot_[f]; s < firstSlot_[f + 1]; ++s )
        {
            const auto & slot = slots_[s];
            const auto r = slot.nei;
            if ( !r )
                continue;
            auto & nr = nodes_[r];
            if ( nr.label != n_ || slots_[slot.back].cap <= 0 || state_[r] != 0 )
                continue;
            nr.label = label;
            queue_.push_back( r );
            if ( nr.excess > 0 )
                addActive_( r, label );
            else
                addInactive_( r, label );
            dMax_ = label;
        }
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

bool findMinCutBetweenRegionBoundaries( const Mesh& mesh, const FaceBitSet& region,
    const std::function<void( UndirectedEdgeId )>& onCutEdge )
{
    MR_TIMER;
    const auto& topology = mesh.topology;

    // the paths of region boundary loops between hole edges, or whole loops without hole edges
    Vector<EdgePath> boundaries;
    for ( auto loop : findLeftBoundary( topology, region ) )
    {
        std::rotate( loop.begin(), std::find_if( loop.begin(), loop.end(), [&] ( EdgeId e ) { return !topology.right( e ); } ), loop.end() );
        for ( size_t i = 0; i < loop.size(); ++i )
        {
            if ( !topology.right( loop[i] ) )
                continue;
            if ( i == 0 || !topology.right( loop[i - 1] ) )
                boundaries.emplace_back();
            boundaries.back().push_back( loop[i] );
        }
    }
    if ( boundaries.size() != 2 )
        return false;

    auto src2tgtFaces = FaceMapOrHashMap::createHashMap();
    auto tgt2srcEdges = WholeEdgeMapOrHashMap::createMap();
    const auto part = mesh.cloneRegion( region, false, { .src2tgtFaces = &src2tgtFaces, .tgt2srcEdges = &tgt2srcEdges } );

    auto leftPartFaces = [&] ( const EdgePath& boundary )
    {
        FaceBitSet res( part.topology.faceSize() );
        for ( auto e : boundary )
            res.set( getAt( src2tgtFaces, topology.left( e ) ) );
        return res;
    };
    const auto source = leftPartFaces( boundaries[0] );
    const auto sink = leftPartFaces( boundaries[1] );
    if ( source.intersects( sink ) )
        return false;

    const auto segment = segmentByGraphCut( part.topology, source, sink, edgeLengthMetric( part ) );

    for ( auto ue : undirectedEdges( part.topology ) )
    {
        const auto l = part.topology.left( ue );
        const auto r = part.topology.right( ue );
        if ( l && r && segment.test( l ) != segment.test( r ) )
            onCutEdge( getAt( tgt2srcEdges, ue ).undirected() );
    }
    return true;
}

} // namespace MR
