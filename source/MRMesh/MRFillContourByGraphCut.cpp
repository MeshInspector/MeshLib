#include "MRFillContourByGraphCut.h"
#include "MRMeshTopology.h"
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

std::optional<FaceBitSet> fillContoursEvenOdd( const MeshTopology & topology, const std::vector<EdgePath> & contours, const EdgeMetric & metric )
{
    MR_TIMER;
    if ( contours.size() == 1 )
    {
        // one contour without repeated vertices has the left side defined or does not bound regions
        VertBitSet passed( topology.vertSize() );
        if ( std::none_of( contours[0].begin(), contours[0].end(), [&] ( EdgeId e ) { return passed.test_set( topology.org( e ) ); } ) )
            return {};
    }
    UndirectedEdgeBitSet bd( topology.undirectedEdgeSize() ); // the edges passed an odd number of times
    for ( const auto & contour : contours )
        for ( auto e : contour )
            bd.flip( e.undirected() );

    // 2 * (connected component) + (parity of the boundary edges crossed from its first face)
    Vector<int, FaceId> label( topology.faceSize(), -1 );
    int numComps = 0;
    std::vector<FaceId> stack;
    for ( const auto & contour : contours )
    {
        for ( auto e : contour )
        {
            for ( auto f : { topology.left( e ), topology.right( e ) } )
            {
                if ( !f || label[f] >= 0 )
                    continue;
                label[f] = 2 * numComps++;
                stack.push_back( f );
                while ( !stack.empty() )
                {
                    const auto g = stack.back();
                    stack.pop_back();
                    for ( auto ge : leftRing( topology, g ) )
                    {
                        const auto h = topology.right( ge );
                        if ( !h )
                            continue;
                        const int lh = label[g] ^ int( bd.test( ge.undirected() ) );
                        if ( label[h] < 0 )
                        {
                            label[h] = lh;
                            stack.push_back( h );
                        }
                        else if ( label[h] != lh )
                            return {}; // the contours do not bound regions
                    }
                }
            }
        }
    }

    // the length of the boundary edges with faces of each label to their right, negative if none
    std::vector<double> rightLength( 2 * numComps, -1 );
    for ( const auto & contour : contours )
    {
        for ( auto e : contour )
        {
            if ( !bd.test( e.undirected() ) )
                continue;
            if ( auto r = topology.right( e ) )
            {
                auto & len = rightLength[label[r]];
                len = std::max( len, 0.0 ) + metric( e );
            }
        }
    }
    bool leftDefined = true;
    for ( int i = 0; i < numComps; ++i )
        leftDefined = leftDefined && ( rightLength[2 * i] < 0 || rightLength[2 * i + 1] < 0 );
    if ( leftDefined )
        return {};

    FaceBitSet res( topology.faceSize() );
    for ( auto f = label.beginId(); f < label.endId(); ++f )
    {
        const int l = label[f];
        if ( l >= 0 && ( l & 1 ) == int( rightLength[l & ~1] > rightLength[l | 1] ) )
            res.set( f );
    }
    return res;
}

FaceBitSet segmentByGraphCut( const MeshTopology& topology, const FaceBitSet& source, const FaceBitSet& sink, const EdgeMetric& metric, const ProgressCallback& progress )
{
    MR_TIMER;
    GraphCut filler( topology, metric );
    filler.addFaces( source, sink );
    return filler.fillLeft( progress );
}

} // namespace MR
