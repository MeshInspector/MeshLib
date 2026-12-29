#include "MRMeshDecimate.h"
#include "MRMesh.h"
#include "MRQuadraticForm.h"
#include "MRRegionBoundary.h"
#include "MRBitSetParallelFor.h"
#include "MRParallelFor.h"
#include "MRParallelCompact.h"
#include "MRRingIterator.h"
#include "MRTriMath.h"
#include "MRTimer.h"
#include "MRMeshDelone.h"
#include "MRMeshSubdivide.h"
#include "MRMeshRelax.h"
#include "MRLineSegm.h"
#include "MRCacheLinePriorityQueue.h"
#include "MRBuffer.h"
#include "MRTbbThreadMutex.h"
#include "MRMeshFixer.h"
#include "MRObjectMeshData.h"
#include "MRMeshAttributesToUpdate.h"
#include "MRMeshDecimateCallbacks.h"
#include "MRMapEdge.h"
#include "MRObjectMesh.h"
#include "MRAABBTree.h"
#include "MRPrefetch.h"
#include "MRBitCast.h"
#include "MRSelectByKey.hpp"

#include <atomic>
#include <bit>

namespace MR
{

namespace
{

enum class EdgeOp : unsigned int
{
    CollapseOptPos,   ///< collapse the edge with target position optimization
    CollapseEnd,      ///< collapse the edge in one of its current vertices
    CollapseOtherEnd, ///< collapse the edge in its vertex not selected by CollapseEnd
    Flip              ///< flip the edge inside quadrangle
};

struct QueueElement
{
    /// the cost in the high 32 bits, mapped so that greater cost gives smaller key, then the edge id and the operation:
    /// the queue order is one integer comparison without data-dependent branches, unlike float comparison with MSVC and GCC
    std::uint64_t key = 0;

    QueueElement() = default;
    QueueElement( float c, UndirectedEdgeId ue, EdgeOp op )
    {
        const auto b = bit_cast<std::uint32_t>( c + 0.0f ); // -0 becomes +0
        const auto decreasing = b ^ ( ~std::uint32_t( std::int32_t( b ) >> 31 ) >> 1 ); // decreases with c
        key = ( std::uint64_t( decreasing ) << 32 ) | ( std::uint32_t( ue ) << 2 ) | std::uint32_t( op );
    }
    float c() const
    {
        const auto decreasing = std::uint32_t( key >> 32 );
        return bit_cast<float>( decreasing ^ ( ~std::uint32_t( std::int32_t( decreasing ) >> 31 ) >> 1 ) );
    }
    UndirectedEdgeId uedgeId() const { return UndirectedEdgeId{ int( std::uint32_t( key ) >> 2 ) }; }
    EdgeOp edgeOp() const { return EdgeOp( key & 3 ); }
    friend bool operator < ( const QueueElement & a, const QueueElement & b ) { return a.key < b.key; }
    static constexpr std::size_t cAllocAlignment = 64; // for CacheLinePriorityQueue
    static constexpr bool cUint64Key = true; // operator < compares key
};
static_assert( sizeof( QueueElement ) == 8 );

} // anonymous namespace

/// MeshDecimator keeps in its queue only the elements with the smallest costs: 1/cQueueShare of all, but at least cMinQueueSize;
/// a larger minimum is slower on small meshes, where the whole queue is never updated
constexpr size_t cQueueShare = 16;
constexpr size_t cMinQueueSize = 4096;

class MeshDecimator
{
public:
    /// if initialEdges is given, then only these edges are put in the queue initially, and other region edges only after nearby changes;
    /// parallelPart means that other threads can change the mesh around the vertices from settings.bdVerts at the same time
    MeshDecimator( Mesh & mesh, const DecimateSettings & settings, const UndirectedEdgeBitSet * initialEdges = nullptr, bool parallelPart = false );
    DecimateResult run();

private:
    Mesh & mesh_;
    const DecimateSettings & settings_;
    const DeloneSettings deloneSettings_;
    const float maxErrorSq_;
    const float maxCollapsibleEdgeLenSq_;
    const float maxKeySq_; // the limit of queue keys: squared maxError for MinimizeError, squared maxCollapsibleEdgeLen for ShortestEdgeFirst
    const EdgeOp firstOp_; // the operation for edges entering the queue
    /// false if only zero-length edges can be collapsed and no vertex moves: then both ends of an edge are equally good
    /// and the error is zero (within any maxError), or if the user accepts any end (CollapsePosition::AnyEnd) and any error;
    /// then the forms are not computed for the whole mesh and are considered zero
    const bool useVertForms_;
    Vector<QuadraticForm3f, VertId> myVertForms_;
    Vector<QuadraticForm3f, VertId> * pVertForms_ = nullptr;
    UndirectedEdgeBitSet regionEdges_;
    VertBitSet myBdVerts_;
    const VertBitSet * pBdVerts_ = nullptr;
    const UndirectedEdgeBitSet * initialEdges_ = nullptr;
    const bool parallelPart_ = false;
    std::function<void( EdgeId del, EdgeId rem )> onEdgeDel_;

    /// the elements with key >= minQueueKey_; small, so it is fast, and its elements are not recomputed before they reach the top
    CacheLinePriorityQueue<QueueElement> queue_;
    /// not ordered elements with key < minQueueKey_, they are updated and the best of them move in queue_ only when it becomes empty
    Vector<QueueElement> waiting_;
    std::uint64_t minQueueKey_ = 0;
    // below, "in the queue" means in queue_ or in waiting_
    UndirectedEdgeBitSet validInQueue_; // bit set if the edge is both present in the queue and not lone
    UndirectedEdgeBitSet outdated_; // true if edge's error in the queue may be outdated (too optimistic) due to nearby collapse
    size_t numOutdated_ = 0; // total number of not lone outdated edges in the queue
    size_t maxRemainingFlips_ = 0; // the number of flip-edge operations that can be performed before stop adding them in the queue
    DecimateResult res_;
    Vector<VertId> originNeis_;
    Vector<Vector3f> triDblAreas_; // directed double areas of newly formed triangles to check that they are consistently oriented
    class EdgeMetricCalc;

    bool initialize_();
    void initializeQueue_();
    Vector<QueueElement> makeQueueElements_();
    /// moves the elements with the smallest costs from waiting_ in empty queue_
    void fillQueue_();
    /// removes the elements of deleted edges from waiting_ and recomputes outdated ones, queue_ must be empty
    void updateWaiting_();
    /// puts the element in queue_ or in waiting_ depending on its key
    void push_( QueueElement qe );
    /// the same as queue_.pop( path ) and push_( qe ), but faster
    void replaceTop_( QueueElement qe, const CacheLinePriorityQueue<QueueElement>::TopPath & path );
    /// the current quadratic form of given vertex
    QuadraticForm3f vertForm_( VertId v ) const { return useVertForms_ ? (*pVertForms_)[v] : QuadraticForm3f{}; }
    /// returns false if the edge is not flippable, or if in a parallel part its flip would connect a vertex from bdVerts, which can be shared with another part;
    /// bdVerts also has the vertices fixed for other reasons (holes, region boundary, settings.bdVerts): the flips towards them are race-free,
    /// but they are postponed till the final pass as well, and never happen if decimateBetweenParts = false
    bool mayFlip_( UndirectedEdgeId ue ) const;
    QuadraticForm3f collapseForm_( UndirectedEdgeId ue, const Vector3f & collapsePos ) const;
    std::optional<QueueElement> computeQueueElement_( UndirectedEdgeId ue, EdgeOp op,
        QuadraticForm3f * outCollapseForm = nullptr, Vector3f * outCollapsePos = nullptr ) const;

    /// adds given edge in the queue if it was missing there;
    /// returns true only if the edge was already in queue with probably outdated error
    bool addInQueueIfMissing_( UndirectedEdgeId ue );

    /// adds given edges (currently missing) in queue
    void addInQueue_( UndirectedEdgeId ue, EdgeOp op );

    void flipEdge_( UndirectedEdgeId ue );
    /// returns the twin of given edge, or invalid id if there is none
    UndirectedEdgeId twin_( UndirectedEdgeId ue ) const { return settings_.twinMap ? getAt( *settings_.twinMap, ue ) : UndirectedEdgeId{}; }
    /// whether settings_.canFlip permits the flip of given edge and of its twin
    bool userCanFlip_( UndirectedEdgeId ue ) const;

    enum class CollapseStatus
    {
        Ok,          ///< collapse is possible or was successful
        SharedEdge,  ///< cannot collapse internal edge if its left and right faces share another edge
        PosFarBd,    ///< new vertex position is too far from collapsing boundary edge
        MultipleEdge,///< cannot collapse an edge because there is another edge in mesh with same ends
        Flippable,   ///< cannot collapse a flippable edge incident to a not-flippable edge
        TouchBd,     ///< prohibit collapse of an inner edge if it brings two boundaries in touch
        TriAspect,   ///< new triangle aspect ratio would be larger than all of old triangle aspect ratios and larger than allowed in settings
        LongEdge,    ///< new edge would be longer than all of old edges and longer than allowed in settings
        NormalFlip,  ///< if at least one triangle normal flips, checks that all new normals are consistent (do not check for degenerate edges); or two triangles would fold onto each other
        User,        ///< user callback prohibits the collapse
        Tetrahedron  ///< the edge is of a closed tetrahedron, which cannot be collapsed in two triangles lying on each other, only removed completely
    };

    /// true if collapse failed due to a geometric criterion, and may succeed for another collapse position
    static bool geomFail_( CollapseStatus s )
    {
        return
            s == CollapseStatus::TriAspect || s == CollapseStatus::NormalFlip ||
            s == CollapseStatus::PosFarBd || s == CollapseStatus::LongEdge;
    }

    struct CanCollapseRes
    {
        /// if collapse cannot be done then it is invalid (except for CollapseStatus::Tetrahedron),
        /// otherwise it is input edge, oriented such that org( e ) will be the remaining vertex after collapse
        EdgeId e;
        CollapseStatus status = CollapseStatus::Ok;
    };
    CanCollapseRes canCollapse_( EdgeId edgeToCollapse, const Vector3f & collapsePos ); // not const because it changes temporary originNeis_ and triDblAreas_

    /// performs edge collapse after previous successful check by canCollapse_,
    /// if one of the edge's vertices remain, then stores (collapseForm) as its new form and updates error of its neighbor edges
    /// \return org( edgeToCollapse ) or invalid id if it was the last edge
    VertId forceCollapse_( EdgeId edgeToCollapse, const Vector3f & collapsePos, const QuadraticForm3f & collapseForm );

    struct CollapseRes
    {
        /// if collapse failed (or it was the last edge) then it is invalid, otherwise it is the remaining vertex
        VertId v;
        CollapseStatus status = CollapseStatus::Ok;
    };
    /// canCollapse_ + forceCollapse_
    CollapseRes collapse_( EdgeId edgeToCollapse, const Vector3f & collapsePos, const QuadraticForm3f & collapseForm );

    /// after canCollapse_ returned CollapseStatus::Tetrahedron for the edge, removes its tetrahedron completely if its four vertices can be collapsed in one point within maxError,
    /// none of its edges is longer than maxCollapsibleEdgeLen,
    /// and the limits, region, fixed boundary vertices, not-flippable edges, edgesToCollapse and finally preCollapse permit; otherwise keeps it whole
    void removeTetrahedron_( EdgeId e );

    /// hints the processor to load the data that the next iterations of the main loop read first;
    /// to be called with the path from the current top, which is still in the queue
    void prefetchNextTops_( const CacheLinePriorityQueue<QueueElement>::TopPath & path ) const;

    /// hints the processor to load the records of the edges around both ends of e and the coordinates of their destinations
    void prefetchRings_( EdgeId e ) const;

    /// requests the memory that the collapse of given edge (with remaining origin) will change, except for what canCollapse_ reads anyway;
    /// vl and vr are the vertices opposite to the edge in its left and right faces if any
    void prefetchCollapse_( EdgeId e, VertId vl, VertId vr ) const;
};

void MeshDecimator::prefetchNextTops_( const CacheLinePriorityQueue<QueueElement>::TopPath & path ) const
{
    if ( path.child >= queue_.size() )
        return;
    const auto & topology = mesh_.topology;
    // the next top will be replaced among the children of the heap's root by its best child;
    // the records of the other children were mostly requested the same way before
    // (except for the ones that came there by a push or after restoring of the heap)
    if ( path.grandChild < queue_.size() )
        topology.prefetchEdge( queue_[path.grandChild].uedgeId() );

    // the record of the next top was requested one iteration ago, so now what it refers to can be requested
    const auto ue = queue_[path.child].uedgeId();
    if ( !validInQueue_.uncheckedTest( ue ) )
        return;
    for ( EdgeId e : { EdgeId( ue ), EdgeId( ue ).sym() } )
    {
        topology.prefetchEdge( topology.next( e ).undirected() );
        topology.prefetchEdge( topology.prev( e ).undirected() );
        const auto v = topology.org( e );
        MR_PREFETCH( &mesh_.points[v] );
        if ( useVertForms_ )
            MR_PREFETCH( &(*pVertForms_)[v] );
        // the collapse of the edge deletes one of these vertices and both faces, and changes the ring of the other vertex
        if ( v )
            topology.prefetchVert( v );
        if ( auto f = topology.left( e ) )
            topology.prefetchFace( f );
    }
    MR_PREFETCH( &outdated_.bits()[ size_t( ue ) / BitSet::bits_per_block ] );
}

void MeshDecimator::prefetchCollapse_( EdgeId e, VertId vl, VertId vr ) const
{
    // the collapse of an edge is fast by itself, and waits mostly for the memory that the checks before it did not read;
    // the checks take enough time for these requests to complete
    const auto & topology = mesh_.topology;
    const EdgeId a = topology.next( e.sym() );
    const EdgeId b = topology.prev( e.sym() );

    // the only half-edges outside of the rings of two vertices, which the collapse changes
    topology.prefetchEdge( topology.prev( a.sym() ).undirected() );
    topology.prefetchEdge( topology.next( b.sym() ).undirected() );

    // two more edges are deleted with the collapsed one, and their flags are reset
    for ( EdgeId x : { a, b } )
    {
        MR_PREFETCH( &validInQueue_.bits()[ size_t( x.undirected() ) / BitSet::bits_per_block ] );
        MR_PREFETCH( &outdated_.bits()[ size_t( x.undirected() ) / BitSet::bits_per_block ] );
    }

    // the rings of the opposite vertices lose one edge each
    if ( vl )
        topology.prefetchVert( vl );
    if ( vr )
        topology.prefetchVert( vr );

    // the faces sharing an edge with the deleted faces get two edges merged in one
    for ( EdgeId x : { topology.next( e ), topology.prev( e ).sym(), a, b.sym() } )
        if ( auto f = topology.left( x ) )
            topology.prefetchFace( f );
}

void MeshDecimator::prefetchRings_( EdgeId e ) const
{
    // canCollapse_ passes each ring edge by edge, where every step waits for the record of the previous edge;
    // here both rings are passed in both directions at once, so that the cache misses of four walks overlap
    const auto & topology = mesh_.topology;
    EdgeId n0 = e, p0 = e, n1 = e.sym(), p1 = e.sym();
    for ( int i = 0; i < 3; ++i ) // enough for the rings of 6 edges
    {
        n0 = topology.next( n0 );
        p0 = topology.prev( p0 );
        n1 = topology.next( n1 );
        p1 = topology.prev( p1 );
        for ( EdgeId x : { n0, p0, n1, p1 } )
            MR_PREFETCH( &mesh_.points[topology.dest( x )] );
    }
}

MeshDecimator::MeshDecimator( Mesh & mesh, const DecimateSettings & settings, const UndirectedEdgeBitSet * initialEdges, bool parallelPart )
    : mesh_( mesh )
    , settings_( settings )
    , deloneSettings_{
        .maxAngleChange = settings.maxAngleChange,
        .criticalTriAspectRatio = settings.criticalTriAspectRatio,
        .region = settings.region }
    , maxErrorSq_( sqr( settings.maxError ) )
    , maxCollapsibleEdgeLenSq_( sqr( settings.maxCollapsibleEdgeLen ) )
    , maxKeySq_( settings.strategy == DecimateStrategy::ShortestEdgeFirst ? maxCollapsibleEdgeLenSq_ : maxErrorSq_ )
    , firstOp_( settings.collapsePosition == CollapsePosition::Optimized ? EdgeOp::CollapseOptPos : EdgeOp::CollapseEnd )
    , useVertForms_( settings.vertForms || settings.collapsePosition == CollapsePosition::Optimized || settings.adjustCollapse
        || settings.strategy != DecimateStrategy::ShortestEdgeFirst
        || ( settings.maxCollapsibleEdgeLen != 0 && ( settings.collapsePosition != CollapsePosition::AnyEnd || settings.maxError < FLT_MAX ) ) )
    , initialEdges_( initialEdges )
    , parallelPart_( parallelPart )
{
    onEdgeDel_ =
    [
        this,
        notFlippable = settings_.notFlippable,
        edgesToCollapse = settings_.edgesToCollapse,
        twinMap = settings_.twinMap,
        onEdgeDel = settings_.onEdgeDel
    ] ( EdgeId del, EdgeId rem )
    {
        validInQueue_.reset( del );
        if ( outdated_.test_set( del, false ) )
            --numOutdated_;

        // the parts decimated in parallel share these bit sets, and their edges can be in the same block, so the bits are changed and read atomically
        auto replaceEdge = [&]( UndirectedEdgeBitSet * edges )
        {
            if ( edges && edges->atomicTestResetQuick( del.undirected() ) && rem )
                edges->atomicTestSet( rem.undirected() ); // the size is enough, see decimateMesh
        };
        replaceEdge( notFlippable );
        replaceEdge( edgesToCollapse );

        if ( twinMap )
        {
            auto itDel = twinMap->find( del );
            if ( itDel != twinMap->end() )
            {
                auto tgt = itDel->second;
                auto itTgt = twinMap->find( tgt );
                assert( itTgt != twinMap->end() );
                assert( itTgt->second == del.undirected() );
                twinMap->erase( itDel );
                if ( rem )
                {
                    assert( twinMap->count( rem ) == 0 );
                    (*twinMap)[rem] = tgt;
                    itTgt->second = rem;
                }
                else
                    twinMap->erase( itTgt );
            }
        }

        if ( onEdgeDel )
            onEdgeDel( del, rem );
    };
}

QuadraticForm3f computeFormAtVertex( const MR::MeshPart & mp, MR::VertId v, float stabilizer, bool angleWeigted, const UndirectedEdgeBitSet * creases )
{
    QuadraticForm3f qf = mp.mesh.quadraticForm( v, angleWeigted, mp.region, creases );
    qf.addDistToOrigin( stabilizer );
    return qf;
}

Vector<QuadraticForm3f, VertId> computeFormsAtVertices( const MeshPart & mp, float stabilizer, bool angleWeigted, const UndirectedEdgeBitSet * creases )
{
    MR_TIMER;

    VertBitSet store;
    const VertBitSet & regionVertices = getIncidentVerts( mp.mesh.topology, mp.region, store );

    Vector<QuadraticForm3f, VertId> res( regionVertices.find_last() + 1 );
    BitSetParallelFor( regionVertices, [&]( VertId v )
    {
        res[v] = computeFormAtVertex( mp, v, stabilizer, angleWeigted, creases );
    } );

    return res;
}

bool resolveMeshDegenerations( Mesh & mesh, const ResolveMeshDegenSettings & settings )
{
    MR_TIMER;

    DecimateSettings dsettings
    {
        .maxError = settings.maxDeviation,
        .criticalTriAspectRatio = settings.criticalAspectRatio,
        .tinyEdgeLength = settings.tinyEdgeLength,
        .stabilizer = settings.stabilizer,
        .collapsePosition = CollapsePosition::BetterEnd, // this decreases probability of normal inversion near mesh degenerations
        .region = settings.region,
        .maxAngleChange = settings.maxAngleChange
    };
    return decimateMesh( mesh, dsettings ).vertsDeleted > 0;
}

bool MeshDecimator::initialize_()
{
    MR_TIMER;

    if ( settings_.vertForms )
        pVertForms_ = settings_.vertForms;
    else
        pVertForms_ = &myVertForms_;

    if ( useVertForms_ && pVertForms_->empty() )
        *pVertForms_ = computeFormsAtVertices( MeshPart{ mesh_, settings_.region }, settings_.stabilizer, settings_.angleWeightedDistToPlane, settings_.notFlippable );

    if ( settings_.progressCallback && !settings_.progressCallback( 0.1f ) )
        return false;

    // initialize regionEdges_ if some edges (out-of-region or touching boundary) cannot be collapsed
    if ( settings_.region )
    {
        // all region edges
        regionEdges_ = settings_.regionEdges ? *settings_.regionEdges : getIncidentEdges( mesh_.topology, *settings_.region );
        if ( settings_.edgesToCollapse )
            regionEdges_ &= *settings_.edgesToCollapse; // not atomic for speed; other parts can change only the bits outside of regionEdges_ now
        if ( !settings_.touchNearBdEdges )
        {
            // exclude edges touching boundary
            BitSetParallelFor( regionEdges_, [&]( UndirectedEdgeId ue )
            {
                if ( pBdVerts_->uncheckedTest( mesh_.topology.org( ue ) ) ||
                     pBdVerts_->uncheckedTest( mesh_.topology.dest( ue ) ) )
                    regionEdges_.reset( ue );
            } );
        }
    }
    else if ( !settings_.touchNearBdEdges )
    {
        assert( !settings_.region );
        regionEdges_.clear();
        regionEdges_.resize( mesh_.topology.undirectedEdgeSize(), true );
        // exclude lone edges and edges touching boundary
        BitSetParallelForAll( regionEdges_, [&]( UndirectedEdgeId ue )
        {
            if ( ( settings_.edgesToCollapse && !settings_.edgesToCollapse->test( ue ) ) ||
                 mesh_.topology.isLoneEdge( ue ) ||
                 pBdVerts_->uncheckedTest( mesh_.topology.org( ue ) ) ||
                 pBdVerts_->uncheckedTest( mesh_.topology.dest( ue ) ) )
                regionEdges_.reset( ue );
        } );
    }
    else if ( settings_.edgesToCollapse )
        regionEdges_ = *settings_.edgesToCollapse;
    if ( !regionEdges_.empty() )
        regionEdges_.resize( mesh_.topology.undirectedEdgeSize() );

    if ( settings_.progressCallback && !settings_.progressCallback( 0.15f ) )
        return false;

    // (maxRemainingFlips_ = 1) allows adding flip operations in the queue
    maxRemainingFlips_ = settings_.maxAngleChange >= 0 ? 1 : 0;
    initializeQueue_();

    if ( settings_.progressCallback && !settings_.progressCallback( 0.25f ) )
        return false;
    return true;
}

auto MeshDecimator::makeQueueElements_() -> Vector<QueueElement>
{
    MR_TIMER;

    const auto sz = mesh_.topology.undirectedEdgeSize();
    validInQueue_.clear();
    validInQueue_.resize( sz, false );

    tbb::enumerable_thread_specific<Vector<QueueElement>> threadData;
    if ( initialEdges_ )
    {
        // few initial edges in a large bit set
        Vector<UndirectedEdgeId> edges;
        for ( auto ue : *initialEdges_ )
            if ( regionEdges_.empty() ? !mesh_.topology.isLoneEdge( ue ) : regionEdges_.uncheckedTest( ue ) )
                edges.push_back( ue );
        ParallelFor( edges, [&]( size_t i )
        {
            if ( auto qe = computeQueueElement_( edges[i], firstOp_ ) )
                threadData.local().push_back( *qe );
        } );
        for ( const auto & v : threadData )
            for ( const auto & qe : v )
                validInQueue_.set( qe.uedgeId() );
    }
    else
    {
        BitSetParallelForAll( validInQueue_, [&]( UndirectedEdgeId ue )
        {
            if ( regionEdges_.empty() )
            {
                if ( mesh_.topology.isLoneEdge( ue ) )
                    return;
            }
            else
            {
                if ( !regionEdges_.uncheckedTest( ue ) )
                    return;
            }
            if ( auto qe = computeQueueElement_( ue, firstOp_ ) )
            {
                threadData.local().push_back( *qe );
                validInQueue_.set( ue );
            }
        } );
    }

    size_t queueSize = 0;
    for ( const auto & v : threadData )
        queueSize += v.size();

    Vector<QueueElement> elms;
    // the queue takes elms without reallocation
    elms.reserve( queueSize + CacheLinePriorityQueue<QueueElement>::cPad );
    for ( auto & v : threadData )
    {
        elms.insert( elms.end(), v.begin(), v.end() );
        v = {};
    }
    assert( elms.size() == queueSize );
    // prevents never ending flips scenario, (maxRemainingFlips_ = queueSize) was not enough in real cases
    maxRemainingFlips_ = settings_.maxAngleChange >= 0 ? 10 * queueSize : 0;
    return elms;
}

void MeshDecimator::initializeQueue_()
{
    MR_TIMER;

    waiting_ = makeQueueElements_();
    fillQueue_();

    outdated_.clear();
    outdated_.resize( mesh_.topology.undirectedEdgeSize(), false );
    numOutdated_ = 0;
}

void MeshDecimator::fillQueue_()
{
    MR_TIMER;
    assert( queue_.empty() );
    using Queue = CacheLinePriorityQueue<QueueElement>;
    const size_t size = waiting_.size();
    const size_t queueSize = std::max( cMinQueueSize, size / cQueueShare );

    Vector<QueueElement> top;
    if ( size <= queueSize + queueSize / 4 )
    {
        minQueueKey_ = 0;
        waiting_.reserve( size + Queue::cPad ); // the queue takes the elements without reallocation
        top = std::move( waiting_ );
        waiting_ = {};
    }
    else
    {
        // the selected elements do not depend on the order in waiting_, since all keys are different
        const auto first = waiting_.data();
        const auto nth = first + ( size - queueSize );
        selectByKey( first, nth, first + size, []( const QueueElement & qe ) { return qe.key; } );
        minQueueKey_ = nth->key;
        top.reserve( queueSize + Queue::cPad );
        top.insert( top.end(), nth, first + size );
        waiting_.resize( size - queueSize );
    }
    queue_ = Queue{ std::less<QueueElement>(), std::move( top ) };
}

void MeshDecimator::push_( QueueElement qe )
{
    if ( qe.key >= minQueueKey_ )
        queue_.push( qe );
    else
        waiting_.push_back( qe );
}

void MeshDecimator::replaceTop_( QueueElement qe, const CacheLinePriorityQueue<QueueElement>::TopPath & path )
{
    if ( qe.key >= minQueueKey_ )
    {
        queue_.replaceTop( qe, path );
        return;
    }
    queue_.pop( path );
    waiting_.push_back( qe );
}

void MeshDecimator::updateWaiting_()
{
    MR_TIMER;
    assert( queue_.empty() );
    auto & vec = waiting_;
    if ( numOutdated_ == 0 )
    {
        erase_if( vec, [&]( const QueueElement & qe ) { return !validInQueue_.uncheckedTest( qe.uedgeId() ); } );
        return;
    }

    Timer t( "partition" );
    constexpr size_t B = BitSet::bits_per_block;
    assert( ( outdated_ & validInQueue_ ).count() == numOutdated_ ); // every outdated edge is in waiting_
    // the tests of validInQueue_ and outdated_ are at random places; in a large queue they pay off in parallel,
    // but in a small one (e.g. of a part, when parts are decimated in parallel) the overhead dominates
    constexpr size_t cMinParallelSize = 1 << 22;
    const bool parallel = vec.size() >= cMinParallelSize;
    // a small part of a large mesh has fewer outdated edges than the blocks in outdated_, then do not visit all the blocks
    const bool few = !parallel && outdated_.size() / B > numOutdated_;
    // the ids of all outdated edges are in [lo, hi]
    UndirectedEdgeId lo, hi;
    // bits 2*(ue-lo) and 2*(ue-lo)+1 are EdgeOp of outdated edge ue (both in one block)
    BitSet ops;
    if ( !few )
    {
        lo = outdated_.find_first();
        hi = outdated_.find_last();
        ops.resize( 2 * size_t( hi - lo + 1 ) );
    }
    Vector<QueueElement> outs; // outdated elements, only if few

    // keep valid not-outdated elements, drop the rest; remember the operations of outdated elements
    size_t keep = 0;
    if ( parallel )
    {
        BitSet kept( vec.size(), false );
        BitSetParallelForAll( kept, [&]( size_t i )
        {
            const auto qe = vec[i];
            const auto ue = qe.uedgeId();
            if ( !validInQueue_.uncheckedTest( ue ) )
                return;
            if ( !outdated_.uncheckedTest( ue ) )
            {
                kept.set( i );
                return;
            }
            if ( const auto bits = (unsigned)qe.edgeOp() )
                (void)ops.atomicTestSetBits( 2 * size_t( ue - lo ), bits );
        } );
        keep = parallelCompact( vec.data(), kept );
    }
    else
    {
        if ( few )
            outs.reserve( numOutdated_ );
        for ( size_t i = 0; i < vec.size(); ++i )
        {
            const auto qe = vec[i];
            const auto ue = qe.uedgeId();
            if ( !validInQueue_.uncheckedTest( ue ) )
                continue;
            if ( !outdated_.uncheckedTest( ue ) )
            {
                vec[keep++] = qe;
                continue;
            }
            if ( !few )
            {
                ops.setBits( 2 * size_t( ue - lo ), (unsigned)qe.edgeOp() );
                continue;
            }
            if ( outs.empty() )
                lo = hi = ue;
            lo = std::min( lo, ue );
            hi = std::max( hi, ue );
            outs.push_back( QueueElement( 0.0f, ue, qe.edgeOp() ) );
        }
        assert( !few || outs.size() == numOutdated_ ); // no element is missing or duplicate
    }

    // if [lo, hi] is also too wide (it can be almost the whole not packed mesh), then sorting is faster than visiting its blocks
    const bool sort = few && size_t( hi - lo ) / B > outs.size();
    if ( few && !sort )
    {
        ops.resize( 2 * size_t( hi - lo + 1 ) );
        for ( const auto & qe : outs )
            ops.setBits( 2 * size_t( qe.uedgeId() - lo ), (unsigned)qe.edgeOp() );
    }

    t.restart( "collect" );
    // put outdated edges after the kept ones in the order of their ids: neighboring edges are close in memory, unlike in waiting_;
    // each valid edge has exactly one element in the queue, so they take exactly the place of the dropped outdated elements
    size_t end = keep;
    if ( sort )
    {
        std::sort( outs.begin(), outs.end() );
        for ( const auto & qe : outs )
        {
            vec[end++] = qe;
            outdated_.reset( qe.uedgeId() );
        }
    }
    else
    {
        const auto & outBlocks = outdated_.bits();
        const auto & validBlocks = validInQueue_.bits();
        const auto & opBlocks = ops.bits();
        for ( size_t b = lo / B; b <= hi / B; ++b )
        {
            for ( auto w = outBlocks[b] & validBlocks[b]; w; w &= w - 1 )
            {
                const UndirectedEdgeId ue( int( b * B + std::countr_zero( w ) ) );
                const size_t opBit = 2 * size_t( ue - lo );
                const auto op = EdgeOp( ( opBlocks[opBit / B] >> ( opBit % B ) ) & 3 );
                assert( end < vec.size() );
                vec[end++] = QueueElement( 0.0f, ue, op );
            }
        }
        outdated_.reset( lo, size_t( hi - lo + 1 ) );
    }
    assert( end - keep == numOutdated_ );

    t.restart( "compute" );
    BitSet del( end - keep, false );
    const auto & topology = mesh_.topology;
    BitSetParallelForAllRanged( del, [&]( size_t i, const auto & range )
    {
        // the outdated edges are in the order of their ids, but still far apart in memory:
        // request the records of the edges ahead, and the data of the ends of the edges whose records were requested before;
        // do not look beyond the end of this thread's range: other threads write the elements there
        constexpr size_t cAhead = 16;
        if ( i + cAhead < range.end )
            topology.prefetchEdge( vec[keep + i + cAhead].uedgeId() );
        if ( i + cAhead / 2 < range.end )
        {
            const EdgeId e( vec[keep + i + cAhead / 2].uedgeId() );
            for ( VertId v : { topology.org( e ), topology.dest( e ) } )
            {
                MR_PREFETCH( &mesh_.points[v] );
                if ( useVertForms_ )
                    MR_PREFETCH( &(*pVertForms_)[v] );
            }
        }
        auto & qe = vec[keep + i];
        if ( auto n = computeQueueElement_( qe.uedgeId(), qe.edgeOp() ) )
            qe = *n;
        else
            del.set( i );
    } );
    numOutdated_ = 0;

    t.restart( "remove deleted" );
    // remove the edges with failed computeQueueElement_ together with their valid flags
    size_t w = keep;
    for ( size_t i = keep; i < end; ++i )
    {
        if ( del.test( i - keep ) )
            validInQueue_.reset( vec[i].uedgeId() );
        else
            vec[w++] = vec[i];
    }
    vec.resize( w );
}

bool MeshDecimator::mayFlip_( UndirectedEdgeId ue ) const
{
    if ( maxRemainingFlips_ <= 0 || ( settings_.notFlippable && settings_.notFlippable->atomicTest( ue ) ) )
        return false;
    if ( !parallelPart_ )
        return true;
    const EdgeId e = ue;
    const auto & topology = mesh_.topology;
    return !pBdVerts_->uncheckedTest( topology.dest( topology.next( e ) ) ) && !pBdVerts_->uncheckedTest( topology.dest( topology.prev( e ) ) );
}

QuadraticForm3f MeshDecimator::collapseForm_( UndirectedEdgeId ue, const Vector3f & collapsePos ) const
{
    EdgeId e{ ue };
    const auto o = mesh_.topology.org( e );
    const auto d = mesh_.topology.dest( e );
    const auto po = mesh_.points[o];
    const auto pd = mesh_.points[d];
    const auto vo = vertForm_( o );
    const auto vd = vertForm_( d );
    return sumAt( vo, po, vd, pd, collapsePos );
}

auto MeshDecimator::computeQueueElement_( UndirectedEdgeId ue, EdgeOp op,
    QuadraticForm3f * outCollapseForm, Vector3f * outCollapsePos ) const -> std::optional<QueueElement>
{
    EdgeId e{ ue };
    const auto o = mesh_.topology.org( e );
    const auto d = mesh_.topology.dest( e );
    const auto po = mesh_.points[o];
    const auto pd = mesh_.points[d];
    const auto vo = vertForm_( o );
    const auto vd = vertForm_( d );

    bool found = false;
    float resC = 0;
    EdgeOp resOp = op;
    auto res = [&]() -> std::optional<QueueElement> { if ( !found ) return {}; return QueueElement( resC, ue, resOp ); };
    // prepares res; checks flip metric; returns true if the edge does not collpase and function can return
    auto earlyReturn = [&]( float errSq )
    {
        EdgeOp edgeOp = op == EdgeOp::Flip ? EdgeOp::CollapseEnd : op;
        // CollapseOtherEnd is tried after CollapseEnd has failed; the flip had no smaller error than CollapseEnd,
        // so it would become the same failed CollapseEnd again, possibly endlessly
        if ( op != EdgeOp::CollapseOtherEnd && mayFlip_( ue ) )
        {
            float deviationSqAfterFlip = FLT_MAX;
            if ( !checkDeloneQuadrangleInMesh( mesh_, ue, deloneSettings_, &deviationSqAfterFlip )
                && deviationSqAfterFlip < errSq && userCanFlip_( ue ) )
            {
                edgeOp = EdgeOp::Flip;
                errSq = deviationSqAfterFlip;
            }
        }
        if ( ( edgeOp == EdgeOp::Flip || !settings_.adjustCollapse ) && errSq > maxKeySq_ )
            return true;
        found = true;
        resOp = edgeOp;
        resC = errSq;
        return edgeOp == EdgeOp::Flip;
    };

    if ( settings_.strategy == DecimateStrategy::ShortestEdgeFirst )
    {
        if ( earlyReturn( mesh_.edgeLengthSq( e ) ) )
            return res();
    }

    QuadraticForm3f qf;
    Vector3f pos;
    // if only the cost of the optimal position is needed, then it is computed faster without the position and the form
    const bool costOnly = op == EdgeOp::CollapseOptPos && !outCollapseForm && !outCollapsePos && !settings_.adjustCollapse;
    auto sumOpt = [&]
    {
        if ( costOnly )
            qf.c = sumMinValue( vo, po, vd, pd );
        else
            std::tie( qf, pos ) = sum( vo, po, vd, pd, op != EdgeOp::CollapseOptPos );
    };
    bool bdO = false, bdD = false; // fixed ends
    if ( settings_.touchBdVerts // if boundary vertices can be moved ...
        || ( settings_.notFlippable && settings_.notFlippable->atomicTest( ue ) ) ) // ... or this is a not-flippable edge (if you do not want such collapses then exclude it from settings_.edgesToCollapse)
    {
        sumOpt();
    }
    else
    {
        bdO = pBdVerts_->uncheckedTest( o );
        bdD = pBdVerts_->uncheckedTest( d );
        if ( ( bdO || bdD ) && op == EdgeOp::CollapseOtherEnd )
            return {}; // only one end can be kept, and the collapse in it failed
        if ( bdO && bdD )
            qf.c = FLT_MAX;
        else if ( bdO )
            qf = sumAt( vo, po, vd, pd, pos = po );
        else if ( bdD )
            qf = sumAt( vo, po, vd, pd, pos = pd );
        else
            sumOpt();
    }
    if ( op == EdgeOp::CollapseOtherEnd )
        qf = sumAt( vo, po, vd, pd, pos = pos == po ? pd : po );

    if ( settings_.strategy == DecimateStrategy::MinimizeError )
    {
        const bool collapsible = ( po - pd ).lengthSq() <= maxCollapsibleEdgeLenSq_;
        if ( earlyReturn( collapsible ? qf.c : FLT_MAX ) )
            return res();
        if ( !collapsible )
            return {}; // a too long edge can only be flipped
    }
    if ( bdO && bdD )
        return {}; // both ends are fixed, so the edge can only be flipped

    assert( found && resOp != EdgeOp::Flip );
    if ( settings_.adjustCollapse )
    {
        const auto pos0 = pos;
        settings_.adjustCollapse( ue, resC, pos );
        if ( bdO || bdD )
            pos = pos0; // a fixed end keeps its position
        if ( resC > maxKeySq_ )
            return {};
        if ( pos != pos0 )
            qf.c = vo.eval( po - pos ) + vd.eval( pd - pos );
    }
    if ( settings_.strategy == DecimateStrategy::ShortestEdgeFirst && qf.c > maxErrorSq_ )
        return {};

    // without error (planar parts without stabilizer) shorter edges go first: their order by edge id makes many failing collapses
    if ( resC == 0 && settings_.strategy == DecimateStrategy::MinimizeError )
        resC = -1 / std::max( ( po - pd ).lengthSq(), FLT_MIN );

    if ( outCollapseForm )
        *outCollapseForm = qf;
    if ( outCollapsePos )
        *outCollapsePos = pos;

    return res();
}

bool MeshDecimator::addInQueueIfMissing_( UndirectedEdgeId ue )
{
    if ( !regionEdges_.empty() && !regionEdges_.uncheckedTest( ue ) )
        return false;
    if ( validInQueue_.uncheckedTest( ue ) )
        return true;
    addInQueue_( ue, firstOp_ );
    return false;
}

void MeshDecimator::addInQueue_( UndirectedEdgeId ue, EdgeOp op )
{
    assert ( !validInQueue_.uncheckedTest( ue ) );
    if ( auto qe = computeQueueElement_( ue, op ) )
    {
        push_( *qe );
        validInQueue_.set( ue );
        assert( !outdated_.uncheckedTest( ue ) );
    }
}

bool MeshDecimator::userCanFlip_( UndirectedEdgeId ue ) const
{
    if ( !settings_.canFlip )
        return true;
    if ( !settings_.canFlip( ue ) )
        return false;
    const auto twin = twin_( ue );
    return !twin || settings_.canFlip( twin );
}

void MeshDecimator::flipEdge_( UndirectedEdgeId ue )
{
    if ( settings_.preFlip )
        settings_.preFlip( ue );
    EdgeId e = ue;
    mesh_.topology.flipEdge( e );
    assert( mesh_.topology.left( e ) );
    assert( mesh_.topology.right( e ) );
    // if the edges touching the boundary cannot be collapsed or flipped, then the same is true for the edge that touches the boundary after its flip;
    // otherwise it would be collapsed later, moving or deleting a boundary vertex
    if ( !settings_.touchNearBdEdges && ( pBdVerts_->uncheckedTest( mesh_.topology.org( e ) ) || pBdVerts_->uncheckedTest( mesh_.topology.dest( e ) ) ) )
    {
        regionEdges_.reset( ue );
        // the main flipped edge is out of the queue already, but its twin can be there
        if ( validInQueue_.test_set( ue, false ) && outdated_.test_set( ue, false ) )
            --numOutdated_;
    }
    addInQueueIfMissing_( e.undirected() );
    for ( auto oe : orgRing0( mesh_.topology, e ) )
        addInQueueIfMissing_( oe.undirected() );
    for ( auto oe : orgRing0( mesh_.topology, e.sym() ) )
        addInQueueIfMissing_( oe.undirected() );
    for ( auto oe : orgRing0( mesh_.topology, mesh_.topology.next( e ).sym() ) )
        addInQueueIfMissing_( oe.undirected() );
    for ( auto oe : orgRing0( mesh_.topology, mesh_.topology.prev( e ).sym() ) )
        addInQueueIfMissing_( oe.undirected() );

    if ( maxRemainingFlips_ > 0 )
    {
        --maxRemainingFlips_;
        assert( maxRemainingFlips_ > 0 ); // otherwise either the limit on the number of flips is too tight or flips are in never ending cycle
    }
}

auto MeshDecimator::canCollapse_( EdgeId edgeToCollapse, const Vector3f & collapsePos ) -> CanCollapseRes
{
    const auto & topology = mesh_.topology;
    prefetchRings_( edgeToCollapse );
    auto vl = topology.left( edgeToCollapse ).valid()  ? topology.dest( topology.next( edgeToCollapse ) ) : VertId{};
    auto vr = topology.right( edgeToCollapse ).valid() ? topology.dest( topology.prev( edgeToCollapse ) ) : VertId{};

    // cannot collapse internal edge if its left and right faces share another edge
    if ( vl && vr )
    {
        bool oDegree2 = false;
        if ( auto pe = topology.prev( edgeToCollapse ); pe != edgeToCollapse && pe == topology.next( edgeToCollapse ) )
            oDegree2 = true; // (pe) is shared between left and right faces of edgeToCollapse

        bool dDegree2 = false;
        if ( auto pe = topology.prev( edgeToCollapse.sym() ); pe != edgeToCollapse.sym() && pe == topology.next( edgeToCollapse.sym() ) )
            dDegree2 = true; // (pe) is shared between left and right faces of edgeToCollapse
        
        // if both oDegree2 and dDegree2 are true, then vl == vr
        assert( !oDegree2 || !dDegree2 || vl == vr );

        // but can collapse if left and right faces of edgeToCollapse share all 3 edges
        if ( oDegree2 != dDegree2 )
            return { .status =  CollapseStatus::SharedEdge };
    }
    const bool collapsingFlippable = !settings_.notFlippable || !settings_.notFlippable->atomicTest( edgeToCollapse );

    auto vo = topology.org( edgeToCollapse );
    auto vd = topology.dest( edgeToCollapse );
    auto po = mesh_.points[vo];
    auto pd = mesh_.points[vd];
    if ( collapsePos == pd && ( po != pd || !pBdVerts_->uncheckedTest( vo ) ) )
    {
        // reverse the edge to have its origin in remaining fixed vertex (a zero-length edge is not reversed if its origin is fixed)
        edgeToCollapse = edgeToCollapse.sym();
        std::swap( vo, vd );
        std::swap( vl, vr );
        std::swap( po, pd );
    }

    prefetchCollapse_( edgeToCollapse, vl, vr );

    auto smallShift = [maxBdShiftSq = sqr( settings_.maxBdShift )]( const LineSegm3f & segm, const Vector3f & p )
    {
        return ( closestPointOnLineSegm( p, segm ) - p ).lengthSq() <= maxBdShiftSq;
    };
    if ( ( !vl || !vr ) && settings_.maxBdShift < FLT_MAX )
    {
        if ( !smallShift( mesh_.edgeSegment( edgeToCollapse ), collapsePos ) )
            return { .status =  CollapseStatus::PosFarBd }; // new vertex is too far from collapsing boundary edge
        if ( !vr )
        {
            if ( !smallShift( LineSegm3f{ mesh_.orgPnt( mesh_.topology.prevLeftBd( edgeToCollapse ) ), collapsePos }, po ) )
                return { .status =  CollapseStatus::PosFarBd }; // origin of collapsing boundary edge is too far from new boundary segment
            if ( !smallShift( LineSegm3f{ mesh_.destPnt( mesh_.topology.nextLeftBd( edgeToCollapse ) ), collapsePos }, pd ) )
                return { .status =  CollapseStatus::PosFarBd }; // destination of collapsing boundary edge is too far from new boundary segment
        }
        if ( !vl )
        {
            if ( !smallShift( LineSegm3f{ mesh_.orgPnt( mesh_.topology.prevLeftBd( edgeToCollapse.sym() ) ), collapsePos }, pd ) )
                return { .status =  CollapseStatus::PosFarBd }; // destination of collapsing boundary edge is too far from new boundary segment
            if ( !smallShift( LineSegm3f{ mesh_.destPnt( mesh_.topology.nextLeftBd( edgeToCollapse.sym() ) ), collapsePos }, po ) )
                return { .status =  CollapseStatus::PosFarBd }; // origin of collapsing boundary edge is too far from new boundary segment
        }
    }

    // the triangles around the edge are needed for the aspect ratio check, and their aspect ratios find not-degenerate triangles for the normal flip and fold checks
    const bool checkTriangles = settings_.preventNormalFlips || settings_.maxTriangleAspectRatio < FLT_MAX;
    float maxOldAspectRatio = settings_.maxTriangleAspectRatio;
    float maxNewAspectRatio = 0;
    const float edgeLenSq = ( po - pd ).lengthSq();
    float maxOldEdgeLenSq = std::max( sqr( settings_.maxEdgeLenAfterCollapse ), edgeLenSq );
    float maxNewEdgeLenSq = 0;

    originNeis_.clear();
    triDblAreas_.clear(); // new directed areas of triangles that flip their normal or became not-degenerate from degenerate
    Vector3d sumDblArea;
    // new and old directed areas of the faces on the sides of the deleted triangles: [0],[1] around vl, [2],[3] around vr
    std::pair<Vector3f, Vector3f> sideAreas[4];
    EdgeId oBdEdge; // a boundary edge !right(e) incident to org( edgeToCollapse )
    for ( EdgeId e : orgRing0( topology, edgeToCollapse ) )
    {
        const auto eDest = topology.dest( e );
        if ( eDest == vd )
            return { .status =  CollapseStatus::MultipleEdge }; // multiple edge found
        if ( eDest != vl && eDest != vr )
            originNeis_.push_back( eDest );

        const auto pDest = mesh_.points[eDest];
        maxOldEdgeLenSq = std::max( maxOldEdgeLenSq, ( po - pDest ).lengthSq() );
        maxNewEdgeLenSq = std::max( maxNewEdgeLenSq, ( collapsePos - pDest ).lengthSq() );
        if ( !topology.left( e ) )
        {
            oBdEdge = topology.next( e );
            assert( topology.isLeftBdEdge( oBdEdge ) );
            continue;
        }
        if ( !settings_.collapseNearNotFlippable && collapsingFlippable && settings_.notFlippable && settings_.notFlippable->atomicTest( e ) )
            return { .status =  CollapseStatus::Flippable }; // cannot collapse a flippable edge incident to a not-flippable edge

        if ( !checkTriangles )
            continue;
        const auto eDest2 = topology.dest( topology.next( e ) );
        const auto pDest2 = mesh_.points[eDest2];
        if ( eDest != vr )
        {
            const auto triAspect = triangleAspectRatio( collapsePos, pDest, pDest2 );
            maxNewAspectRatio = std::max( maxNewAspectRatio, triAspect );
            if ( settings_.preventNormalFlips )
            {
                auto da = cross( pDest - collapsePos, pDest2 - collapsePos );
                sumDblArea += Vector3d{ da };
                if ( triAspect < settings_.criticalTriAspectRatio ) // can trust direction of not-degenerate triangles only
                {
                    const auto oldA = cross( pDest - po, pDest2 - po );
                    if ( dot( da, oldA ) <= 0 )
                        triDblAreas_.push_back( da );
                    if ( eDest == vl )
                        sideAreas[0] = { da, oldA };
                    if ( eDest2 == vr )
                        sideAreas[2] = { da, oldA };
                }
            }
        }
        maxOldAspectRatio = std::max( maxOldAspectRatio, triangleAspectRatio( po, pDest, pDest2 ) );
    }
    if ( oBdEdge
        && !smallShift( LineSegm3f{ po, mesh_.destPnt( oBdEdge ) }, collapsePos )
        && !smallShift( LineSegm3f{ po, mesh_.orgPnt( topology.prevLeftBd( oBdEdge ) ) }, collapsePos ) )
            return { .status =  CollapseStatus::PosFarBd }; // new vertex is too far from both existed boundary edges
    std::sort( originNeis_.begin(), originNeis_.end() );

    EdgeId dBdEdge; // a boundary edge !right(e) incident to dest( edgeToCollapse )
    // if vd has high degree, then the edges around it can fail here after every collapse nearby;
    // so together with the walk around vd, look for vd around the neighbours of vo if they are few, which typically finds a common neighbour sooner;
    // the neighbours of vo can have high degree as well, so visit only several their edges per one edge of vd
    constexpr int cManyEdges = 32;
    constexpr int cNeiEdgesPerDestEdge = 4;
    int numDestEdges = 0;
    size_t nei = originNeis_.size() < cManyEdges ? 0 : originNeis_.size(); // the index of current neighbour in originNeis_
    EdgeId neiEdge; // the last visited edge with the origin in originNeis_[nei]
    for ( EdgeId e : orgRing0( topology, edgeToCollapse.sym() ) )
    {
        if ( ++numDestEdges >= cManyEdges )
        {
            for ( int i = 0; i < cNeiEdgesPerDestEdge && nei < originNeis_.size(); ++i )
            {
                const auto firstNeiEdge = topology.edgeWithOrg( originNeis_[nei] );
                neiEdge = neiEdge ? topology.next( neiEdge ) : firstNeiEdge;
                if ( topology.dest( neiEdge ) == vd )
                    return { .status =  CollapseStatus::MultipleEdge };
                if ( topology.next( neiEdge ) == firstNeiEdge )
                {
                    ++nei;
                    neiEdge = {};
                }
            }
        }
        const auto eDest = topology.dest( e );
        assert ( eDest != vo );
        if ( std::binary_search( originNeis_.begin(), originNeis_.end(), eDest ) )
            return { .status =  CollapseStatus::MultipleEdge }; // to prevent appearance of multiple edges

        const auto pDest = mesh_.points[eDest];
        maxOldEdgeLenSq = std::max( maxOldEdgeLenSq, ( pd - pDest ).lengthSq() );
        maxNewEdgeLenSq = std::max( maxNewEdgeLenSq, ( collapsePos - pDest ).lengthSq() );
        if ( !topology.left( e ) )
        {
            dBdEdge = topology.next( e );
            assert( topology.isLeftBdEdge( dBdEdge ) );
            continue;
        }
        if ( !settings_.collapseNearNotFlippable && collapsingFlippable && settings_.notFlippable && settings_.notFlippable->atomicTest( e ) )
            return { .status =  CollapseStatus::Flippable }; // cannot collapse a flippable edge incident to a not-flippable edge

        if ( !checkTriangles )
            continue;
        const auto eDest2 = topology.dest( topology.next( e ) );
        const auto pDest2 = mesh_.points[eDest2];
        if ( eDest != vl )
        {
            const auto triAspect = triangleAspectRatio( collapsePos, pDest, pDest2 );
            maxNewAspectRatio = std::max( maxNewAspectRatio, triAspect );
            if ( settings_.preventNormalFlips )
            {
                auto da = cross( pDest - collapsePos, pDest2 - collapsePos );
                sumDblArea += Vector3d{ da };
                if ( triAspect < settings_.criticalTriAspectRatio ) // can trust direction of not-degenerate triangles only
                {
                    const auto oldA = cross( pDest - pd, pDest2 - pd );
                    if ( dot( da, oldA ) <= 0 )
                        triDblAreas_.push_back( da );
                    if ( eDest2 == vl )
                        sideAreas[1] = { da, oldA };
                    if ( eDest == vr )
                        sideAreas[3] = { da, oldA };
                }
            }
        }
        maxOldAspectRatio = std::max( maxOldAspectRatio, triangleAspectRatio( pd, pDest, pDest2 ) );
    }
    if ( dBdEdge
        && !smallShift( LineSegm3f{ pd, mesh_.destPnt( dBdEdge ) }, collapsePos )
        && !smallShift( LineSegm3f{ pd, mesh_.orgPnt( topology.prevLeftBd( dBdEdge ) ) }, collapsePos ) )
            return { .status =  CollapseStatus::PosFarBd }; // new vertex is too far from both existed boundary edges

    if ( vl && vr && oBdEdge && dBdEdge )
        return { .status =  CollapseStatus::TouchBd }; // prohibit collapse of an inner edge if it brings two boundaries in touch

    // if both ends of the edge and its left vertex have three neighbours each, then the four vertices and four faces form a closed tetrahedron:
    // any collapse would leave two triangles lying on each other, so the geometric checks below do not apply, and the tetrahedron can only be removed
    const bool tetrahedron = vl && vr && topology.isOrgInnerAndHasDegree( edgeToCollapse, 3 ) && topology.isOrgInnerAndHasDegree( edgeToCollapse.sym(), 3 )
        && topology.isOrgInnerAndHasDegree( topology.next( edgeToCollapse ).sym(), 3 );

    // special treatment for short edges on the last stage when collapse position is equal to one of edge's ends
    const bool tinyEdge = ( settings_.tinyEdgeLength >= 0 && ( po == collapsePos || pd == collapsePos ) )
        ? edgeLenSq <= sqr( settings_.tinyEdgeLength ) : false;
    if ( !tetrahedron && !tinyEdge && maxNewAspectRatio > maxOldAspectRatio && maxOldAspectRatio <= settings_.criticalTriAspectRatio )
        return { .status =  CollapseStatus::TriAspect }; // new triangle aspect ratio would be larger than all of old triangle aspect ratios and larger than allowed in settings

    if ( !tetrahedron && maxNewEdgeLenSq > maxOldEdgeLenSq )
        return { .status =  CollapseStatus::LongEdge }; // new edge would be longer than all of old edges and longer than allowed in settings

    // if at least one remaining triangle flips its normal, checks that new normal is consistent with the average normal of new vertex neighborhood
    if ( !tetrahedron && !triDblAreas_.empty() && ( ( po != pd ) || ( po != collapsePos ) ) )
    {
        auto n = Vector3f{ sumDblArea.normalized() };
        for ( const auto da : triDblAreas_ )
            if ( dot( da, n ) < 0 )
                return { .status =  CollapseStatus::NormalFlip };
    }

    // the two faces on the sides of a deleted triangle become neighbours; each of them can turn by almost 90 degrees without a flip,
    // so together they can fold onto each other: prohibit their new dihedral angle sharper than 60 degrees, unless it was before
    auto sharp = []( const Vector3f & a, const Vector3f & b ) { return dot( a, b ) < -0.5f * std::sqrt( a.lengthSq() * b.lengthSq() ); };
    for ( int i = 0; !tetrahedron && i < 4; i += 2 )
        if ( sharp( sideAreas[i].first, sideAreas[i + 1].first ) && !sharp( sideAreas[i].second, sideAreas[i + 1].second ) )
            return { .status =  CollapseStatus::NormalFlip };

    assert( topology.org( edgeToCollapse ) == vo );
    if ( tetrahedron )
        return { .e = edgeToCollapse, .status = CollapseStatus::Tetrahedron }; // removeTetrahedron_ calls preCollapse right before the removal

    if ( settings_.preCollapse && !settings_.preCollapse( edgeToCollapse, collapsePos ) )
        return { .status =  CollapseStatus::User }; // user prohibits the collapse

    return { .e = edgeToCollapse };
}

VertId MeshDecimator::forceCollapse_( EdgeId edgeToCollapse, const Vector3f & collapsePos, const QuadraticForm3f & collapseForm )
{
    ++res_.vertsDeleted;

    auto & topology = mesh_.topology;
    const auto l = topology.left( edgeToCollapse );
    const auto r = topology.left( edgeToCollapse.sym() );
    if ( l )
        ++res_.facesDeleted;
    if ( r )
        ++res_.facesDeleted;

    const auto vo = topology.org( edgeToCollapse );
    mesh_.points[vo] = collapsePos;
    if ( settings_.region )
    {
        if ( l )
            settings_.region->reset( l );
        if ( r )
            settings_.region->reset( r );
    }
    auto eo = topology.collapseEdge( edgeToCollapse, onEdgeDel_ );
    if ( !eo )
        return {};

    if ( vo )
    {
        // must be done before computeQueueElement_ in addInQueueIfMissing_
        if ( useVertForms_ )
            (*pVertForms_)[vo] = collapseForm;

        // update edges around remaining vertex
        for ( EdgeId e : orgRing( mesh_.topology, vo ) )
        {
            if ( addInQueueIfMissing_( e.undirected() ) && !outdated_.test_set( e.undirected() ) )
            {
                // collapse error for all the edges (including this one) incident to remaining vertex (vo) must increase,
                // we do not put the edge in the queue again before previous (smaller) error-version is extracted from the queue
                ++numOutdated_;
            }
            if ( mesh_.topology.left( e ) )
            {
                // an edge can be missed in the queue before because some criterion did not allow collapsing it,
                // and after just happened collapse that edge can become eligible again, so we try adding it in the queue;
                // but if the edge was already in the queue, assume that its error does not change so numOutdated_ is not modified
                addInQueueIfMissing_( mesh_.topology.prev( e.sym() ).undirected() );
            }
        }
    }
    return vo;
}

auto MeshDecimator::collapse_( EdgeId edgeToCollapse, const Vector3f & collapsePos, const QuadraticForm3f & collapseForm ) -> CollapseRes
{
    CanCollapseRes can = canCollapse_( edgeToCollapse, collapsePos );
    if ( can.status != CollapseStatus::Ok )
        return { .status = can.status };
    assert( can.e == edgeToCollapse || can.e == edgeToCollapse.sym() );
    return { .v = forceCollapse_( can.e, collapsePos, collapseForm ) };
}

void MeshDecimator::removeTetrahedron_( EdgeId e )
{
    auto & tp = mesh_.topology;
    const FaceId fs[4] = { tp.left( e ), tp.right( e ), tp.left( tp.next( e ) ), tp.left( tp.next( e.sym() ) ) };
    const VertId vs[4] = { tp.org( e ), tp.dest( e ), tp.dest( tp.next( e ) ), tp.dest( tp.prev( e ) ) };
    const EdgeId es[6] = { e, tp.next( e ), tp.prev( e ), tp.next( e.sym() ), tp.prev( e.sym() ), tp.prev( tp.next( e ).sym() ) };
    if ( res_.facesDeleted + 4 > settings_.maxDeletedFaces || res_.vertsDeleted + 4 > settings_.maxDeletedVertices )
        return;
    if ( settings_.region && !std::all_of( fs, fs + 4, [&]( FaceId f ) { return settings_.region->test( f ); } ) )
        return;
    if ( !( settings_.touchBdVerts && settings_.touchNearBdEdges ) && std::any_of( vs, vs + 4, [&]( VertId v ) { return pBdVerts_->uncheckedTest( v ); } ) )
        return; // a fixed boundary vertex
    if ( !settings_.collapseNearNotFlippable && settings_.notFlippable && std::any_of( es, es + 6, [&]( EdgeId x ) { return settings_.notFlippable->atomicTest( x ); } ) )
        return;
    if ( settings_.edgesToCollapse && !std::all_of( es, es + 6, [&]( EdgeId x ) { return settings_.edgesToCollapse->atomicTest( x ); } ) )
        return;

    // the error of collapsing all four vertices in one point, and the longest of the collapsing edges, which maxCollapsibleEdgeLen limits
    const auto & pts = mesh_.points;
    const auto [q01, p01] = sum( vertForm_( vs[0] ), pts[vs[0]], vertForm_( vs[1] ), pts[vs[1]] );
    const auto [q23, p23] = sum( vertForm_( vs[2] ), pts[vs[2]], vertForm_( vs[3] ), pts[vs[3]] );
    auto [q, pos] = sum( q01, p01, q23, p23 );
    const auto pos0 = pos;
    float maxLenSq = 0;
    for ( EdgeId x : es )
        maxLenSq = std::max( maxLenSq, mesh_.edgeLengthSq( x ) );
    if ( settings_.strategy == DecimateStrategy::MinimizeError && maxLenSq > maxCollapsibleEdgeLenSq_ )
        return; // a large tetrahedron is kept
    float errSq = settings_.strategy == DecimateStrategy::ShortestEdgeFirst ? maxLenSq : q.c;
    if ( settings_.adjustCollapse )
        settings_.adjustCollapse( e.undirected(), errSq, pos );
    if ( errSq > maxKeySq_ )
        return; // a large tetrahedron is kept
    if ( settings_.strategy == DecimateStrategy::ShortestEdgeFirst && q.eval( pos - pos0 ) > maxErrorSq_ )
        return; // the final position deviates too much

    // the last check, since preCollapse may update vertex attributes expecting the removal
    if ( settings_.preCollapse && !settings_.preCollapse( e, pos ) )
        return;

    for ( EdgeId x : es )
        onEdgeDel_( x, {} );
    for ( FaceId f : fs )
    {
        if ( settings_.region )
            settings_.region->reset( f );
        tp.deleteFace( f );
    }
    res_.facesDeleted += 4;
    res_.vertsDeleted += 4;
}

static void packMesh( Mesh & mesh, const DecimateSettings & settings,
    FaceMap * outFmap = nullptr, VertMap * outVmap = nullptr, WholeEdgeMap * outEmap = nullptr )
{
    MR_TIMER;
    FaceMap fmap;
    FaceMap *pFmap = settings.region ? &fmap : outFmap;
    VertMap vmap;
    VertMap *pVmap = settings.vertForms ? &vmap : outVmap;
    WholeEdgeMap emap;
    WholeEdgeMap *pEmap = settings.notFlippable ? &emap : outEmap;
    mesh.pack( pFmap, pVmap, pEmap );

    if ( settings.region )
        *settings.region = settings.region->getMapping( fmap, mesh.topology.faceSize() );

    if ( settings.vertForms )
    {
        auto & vertForms = *settings.vertForms;
        for ( VertId oldV{ 0 }; oldV < vmap.size(); ++oldV )
            if ( auto newV = vmap[oldV] )
                if ( newV < oldV )
                    vertForms[newV] = vertForms[oldV];
        vertForms.resize( mesh.topology.vertSize() );
    }

    auto packedUndirectedEdgeId = [&emap]( UndirectedEdgeId unpackedId )
    {
        auto packedEdgeId = emap[unpackedId];
        return packedEdgeId ? packedEdgeId.undirected() : UndirectedEdgeId();
    };

    if ( settings.notFlippable )
        *settings.notFlippable = settings.notFlippable->getMapping( packedUndirectedEdgeId, mesh.topology.undirectedEdgeSize() );

    if ( settings.edgesToCollapse )
        *settings.edgesToCollapse = settings.edgesToCollapse->getMapping( packedUndirectedEdgeId, mesh.topology.undirectedEdgeSize() );

    if ( settings.twinMap )
    {
        UndirectedEdgeHashMap packedTwinMap;
        packedTwinMap.reserve( settings.twinMap->size() );

        for ( const auto& [key, value] : *settings.twinMap )
        {
            auto packedKey = packedUndirectedEdgeId( key );
            auto packedValue = packedUndirectedEdgeId( value );
            if ( packedKey && packedValue )
                packedTwinMap[packedKey] = packedValue;
            else
                assert( !packedKey && !packedValue );
        }

        *settings.twinMap = std::move( packedTwinMap );
    }

    if ( settings.bdVerts )
        *settings.bdVerts = settings.bdVerts->getMapping( vmap, mesh.topology.vertSize() );

    if ( outFmap && outFmap != pFmap )
        *outFmap = std::move( *pFmap );
    if ( outVmap && outVmap != pVmap )
        *outVmap = std::move( *pVmap );
    if ( outEmap && outEmap != pEmap )
        *outEmap = std::move( *pEmap );
}

DecimateResult MeshDecimator::run()
{
    MR_TIMER;

    // the bit sets of the decimator cover all vertices and edges of the mesh, so that they are tested without checking the size
    if ( settings_.bdVerts && settings_.bdVerts->size() >= mesh_.topology.vertSize() )
        pBdVerts_ = settings_.bdVerts;
    else
    {
        pBdVerts_ = &myBdVerts_;
        if ( settings_.bdVerts )
            myBdVerts_ = *settings_.bdVerts;
        else if ( !( settings_.touchNearBdEdges && settings_.touchBdVerts ) )
            myBdVerts_ = getBoundaryVerts( mesh_.topology, settings_.region );
        myBdVerts_.resize( mesh_.topology.vertSize() );
    }

    if ( !initialize_() )
        return res_;

    res_.errorIntroduced = settings_.strategy == DecimateStrategy::ShortestEdgeFirst ? settings_.maxCollapsibleEdgeLen : settings_.maxError;
    int lastProgressFacesDeleted = 0;
    const int maxFacesDeleted = std::min(
        settings_.region ? (int)settings_.region->count() : mesh_.topology.numValidFaces(), settings_.maxDeletedFaces );
    for ( ;; )
    {
        if ( queue_.empty() )
        {
            if ( waiting_.empty() )
                break;
            updateWaiting_();
            fillQueue_();
            continue;
        }
        const auto topQE = queue_.top();
        auto ue = topQE.uedgeId();
        const auto path = queue_.topPath();
        prefetchNextTops_( path );
        if ( res_.facesDeleted >= settings_.maxDeletedFaces || res_.vertsDeleted >= settings_.maxDeletedVertices )
        {
            res_.errorIntroduced = std::sqrt( std::max( topQE.c(), 0.f ) );
            break;
        }

        if ( settings_.progressCallback && res_.facesDeleted >= 1000 + lastProgressFacesDeleted )
        {
            if ( !settings_.progressCallback( 0.25f + 0.75f * res_.facesDeleted / maxFacesDeleted ) )
                return res_;
            lastProgressFacesDeleted = res_.facesDeleted;
        }

        if ( !validInQueue_.uncheckedTest( ue ) )
        {
            // edge has been deleted by this moment, or excluded from regionEdges_ after its flip
            assert( mesh_.topology.isLoneEdge( ue ) || ( !regionEdges_.empty() && !regionEdges_.uncheckedTest( ue ) ) );
            queue_.pop( path );
            continue;
        }
        assert( !mesh_.topology.isLoneEdge( ue ) );

        // below the element either leaves the queue or gets its current cost
        const bool wasOutdated = outdated_.uncheckedTestSet( ue, false ); // validInQueue_ of the same size contains ue
        if ( wasOutdated )
            --numOutdated_;

        // the cost of an outdated collapse has almost always grown, so it returns to the queue without comparing the costs:
        // this is faster, because the branch does not wait for the new cost; if the edge is still the best one, then it is taken again at once
        if ( wasOutdated && topQE.edgeOp() != EdgeOp::Flip && !settings_.adjustCollapse )
        {
            auto qe = computeQueueElement_( ue, topQE.edgeOp() );
            if ( !qe )
            {
                queue_.pop( path );
                validInQueue_.reset( ue );
                continue;
            }
            replaceTop_( *qe, path );
            continue;
        }

        QuadraticForm3f collapseForm;
        Vector3f collapsePos;
        auto qe = computeQueueElement_( ue, topQE.edgeOp(), &collapseForm, &collapsePos );
        if ( !qe )
        {
            queue_.pop( path );
            validInQueue_.reset( ue );
            continue;
        }

        if ( ( topQE.edgeOp() == EdgeOp::Flip || settings_.adjustCollapse ) && qe->c() > topQE.c() )
        {
            replaceTop_( *qe, path );
            continue;
        }

        queue_.pop( path );
        validInQueue_.reset( ue );

        if ( qe->edgeOp() == EdgeOp::Flip )
        {
            flipEdge_( ue );
            if ( auto twin = twin_( ue ) )
                flipEdge_( twin );
        }
        else
        {
            // edge collapse
            auto canCollapseRes = canCollapse_( ue, collapsePos );
            if ( canCollapseRes.status == CollapseStatus::Tetrahedron )
            {
                removeTetrahedron_( canCollapseRes.e );
                continue;
            }
            if ( canCollapseRes.status != CollapseStatus::Ok )
            {
                if ( topQE.edgeOp() != EdgeOp::CollapseOtherEnd && geomFail_( canCollapseRes.status ) )
                {
                    // after the optimal position try the end with smaller error, then the other end
                    addInQueue_( ue, topQE.edgeOp() == EdgeOp::CollapseOptPos ? EdgeOp::CollapseEnd : EdgeOp::CollapseOtherEnd );
                    continue;
                }
                if ( canCollapseRes.status != CollapseStatus::MultipleEdge )
                    continue;

                const bool tinyEdge = ( settings_.tinyEdgeLength >= 0 && qe->edgeOp() == EdgeOp::CollapseEnd )
                    ? mesh_.edgeLengthSq( ue ) <= sqr( settings_.tinyEdgeLength ) : false;
                if ( !tinyEdge )
                    continue;

                // if the collapse of a tiny edge failed because of appearance of multiple edges,
                // test whether left or right triangle contains single 3-degree vertex inside, then collapse it instead
                const auto en = mesh_.topology.next( ue );
                const auto ep = mesh_.topology.prev( ue );
                // the check that left/right triangle exists is done by isOrgInnerAndHasDegree;
                // the vertex is not deleted if it is fixed (e.g. on the seam with another part) or the edge cannot be collapsed
                auto deletable = [&]( EdgeId x )
                {
                    return !pBdVerts_->uncheckedTest( mesh_.topology.dest( x ) ) && ( regionEdges_.empty() || regionEdges_.uncheckedTest( x.undirected() ) )
                        && mesh_.topology.isOrgInnerAndHasDegree( x.sym(), 3 );
                };
                ue = {};
                if ( !ue && deletable( en ) )
                {
                    auto vo = mesh_.topology.org( en );
                    collapsePos = mesh_.points[vo];
                    collapseForm = vertForm_( vo );
                    canCollapseRes = CanCollapseRes{ en };
                    ue = en;
                }
                if ( !ue && deletable( ep ) )
                {
                    auto vo = mesh_.topology.org( ep );
                    collapsePos = mesh_.points[vo];
                    collapseForm = vertForm_( vo );
                    canCollapseRes = CanCollapseRes{ ep };
                    ue = ep;
                }
                if ( !ue )
                    continue;
            }
            if ( settings_.twinMap )
                if ( auto twin = getAt( *settings_.twinMap, ue ) )
                {
                    const auto twinCollapseForm = collapseForm_( twin, collapsePos );
                    const auto twinCollapseRes = collapse_( twin, collapsePos, twinCollapseForm );
                    if ( twinCollapseRes.status != CollapseStatus::Ok )
                        continue;
                }
            forceCollapse_( canCollapseRes.e, collapsePos, collapseForm );
        }
    }

    if ( settings_.progressCallback && !settings_.progressCallback( 1.0f ) )
        return res_;

    if ( settings_.packMesh )
        packMesh( mesh_, settings_ );
    res_.cancelled = false;
    return res_;
}

static DecimateResult decimateMeshSerial( Mesh & mesh, const DecimateSettings & settings, const UndirectedEdgeBitSet * initialEdges = nullptr, bool parallelPart = false )
{
    MR_TIMER;
    if ( settings.maxDeletedFaces <= 0 || settings.maxDeletedVertices <= 0 )
    {
        DecimateResult res;
        res.cancelled = false;
        return res;
    }
    MeshDecimator md( mesh, settings, initialEdges, parallelPart );
    return md.run();
}

/// all edges incident to given vertices
static UndirectedEdgeBitSet getIncidentEdges( const MeshTopology & topology, const VertBitSet & verts )
{
    UndirectedEdgeBitSet res( topology.undirectedEdgeSize() );
    for ( auto v : verts )
        for ( auto e : orgRing( topology, v ) )
            res.set( e.undirected() );
    return res;
}

FaceBitSet getSubdividePart( const FaceBitSet & valids, size_t subdivideParts, size_t myPart )
{
    assert( subdivideParts > 1 );
    const auto sz = subdivideParts;
    assert( myPart < sz );
    const auto facesPerPart = ( valids.size() / ( sz * FaceBitSet::bits_per_block ) ) * FaceBitSet::bits_per_block;

    const auto fromFace = myPart * facesPerPart;
    const auto toFace = ( myPart + 1 ) < sz ? ( myPart + 1 ) * facesPerPart : valids.size();
    FaceBitSet res( toFace );
    res.set( FaceId{ fromFace }, toFace - fromFace, true );
    res &= valids;
    return res;
}

/// returns the faces of the subtrees of mesh's AABB tree (or of a tree constructed for the region), at least subdivideParts of them
static Vector<FaceBitSet> getTreeParts( const Mesh & mesh, const DecimateSettings & settings )
{
    MR_TIMER;
    std::optional<AABBTree> ownTree;
    const AABBTree * tree = mesh.getAABBTreeNotCreate();
    if ( !tree )
        tree = &ownTree.emplace( MeshPart{ mesh, settings.region } );
    const auto roots = tree->getSubtrees( settings.subdivideParts );
    Vector<FaceBitSet> res( roots.size() );
    ParallelFor( res, [&]( size_t i )
    {
        res[i] = tree->getSubtreeFaces( roots[i] );
        res[i].resize( mesh.topology.faceSize() );
    } );
    return res;
}

/// \param treeParts if not null, the faces of each part, used instead of getSubdividePart
static DecimateResult decimateMeshParallelInplace( MR::Mesh & mesh, const DecimateSettings & settings, Vector<FaceBitSet> * treeParts = nullptr )
{
    MR_TIMER;
    assert( settings.subdivideParts > 1 );
    assert( !treeParts || ( !settings.partFaces && treeParts->size() > 1 ) );
    const int sz = treeParts ? int( treeParts->size() ) : settings.subdivideParts;
    // the vertices of the region, which are distributed among the parts to determine their quotas of deletions
    const auto numIniVerts = settings.region ? getIncidentVerts( mesh.topology, *settings.region ).count() : mesh.topology.numValidVerts();
    assert( !settings.partFaces || settings.partFaces->size() == sz );

    DecimateResult res;
    if ( mesh.topology.getFaceIds( settings.region ).none() )
    {
        // nothing to decimate
        res.cancelled = false;
        return res;
    }

    if ( settings.progressCallback && !settings.progressCallback( 0 ) )
        return res;

    // if decimateBetweenParts, then parts are the leaves of a binary tree, and as soon as two sibling nodes are decimated,
    // their union is decimated in parallel with other nodes; only the root (the whole mesh) is decimated at the end alone
    const bool hierarchical = settings.decimateBetweenParts;

    /// a subdivision part (first sz elements) or an internal node of the tree in hierarchical mode
    struct alignas(64) Parts
    {
        /// region faces of the subdivision part
        FaceBitSet region;

        /// vertices to be fixed during subdivision of individual parts
        VertBitSet bdVerts;

        /// these are inner vertices of this part that can be easily deleted during part decimation;
        /// filled only if limitedDeletion, and only for subdivision parts
        VertBitSet removableVerts;

        /// edges incident to region faces
        UndirectedEdgeBitSet regionEdges;

        DecimateResult decimRes;

        /// this node covers subdivision parts [beginPart, endPart)
        int beginPart = 0, endPart = 0;

        /// the links in the tree, -1 if absent
        int parent = -1, left = -1, right = -1;

        /// the distance from the root of the tree, 0 if there is no tree
        int level = 0;

        /// the number of removable vertices in this node, which become removable only after the union of its children
        std::atomic<size_t> extraRemovableVerts{ 0 };

        /// the number of removable vertices in all parts of this node, and the number of deleted vertices/faces in all nodes of this subtree
        size_t numRemovableVerts = 0;
        int subtreeVertsDeleted = 0, subtreeFacesDeleted = 0;

        /// the node is decimated by the thread which finished the second of its children
        std::atomic<int> finishedChildren{ 0 };
    };
    Vector<Parts> parts( hierarchical ? 2 * sz - 1 : sz );
    for ( int i = 0; i < sz; ++i )
    {
        parts[i].beginPart = i;
        parts[i].endPart = i + 1;
    }

    // build the tree with internal nodes after the leaves, a child always has smaller id than its parent
    int root = -1;
    if ( hierarchical )
    {
        int nextNode = sz;
        auto build = [&]( auto && self, int beginPart, int endPart ) -> int
        {
            if ( endPart - beginPart == 1 )
                return beginPart;
            const int midPart = beginPart + ( endPart - beginPart ) / 2;
            const int left = self( self, beginPart, midPart );
            const int right = self( self, midPart, endPart );
            const int id = nextNode++;
            auto & node = parts[id];
            node.beginPart = beginPart;
            node.endPart = endPart;
            node.left = left;
            node.right = right;
            parts[left].parent = parts[right].parent = id;
            return id;
        };
        root = build( build, 0, sz );
        assert( root + 1 == parts.size() );
        for ( int id = root - 1; id >= 0; --id )
            parts[id].level = parts[parts[id].parent].level + 1;
    }

    // returns the smallest node containing all parts in [loPart, hiPart]
    auto smallestNode = [&]( int loPart, int hiPart )
    {
        assert( 0 <= loPart && loPart <= hiPart && hiPart < sz );
        int id = root;
        for ( ;; )
        {
            const auto & node = parts[id];
            if ( node.left < 0 )
                return id;
            if ( hiPart < parts[node.left].endPart )
                id = node.left;
            else if ( loPart >= parts[node.right].beginPart )
                id = node.right;
            else
                return id;
        }
    };

    // determine faces for each part
    ParallelFor( 0, sz, [&]( size_t i )
    {
        if ( settings.partFaces )
            parts[i].region = std::move( (*settings.partFaces)[i] );
        else if ( treeParts )
            parts[i].region = std::move( (*treeParts)[i] );
        else
            parts[i].region = getSubdividePart( mesh.topology.getValidFaces(), settings.subdivideParts, i );
    } );
    if ( settings.progressCallback && !settings.progressCallback( 0.03f ) )
        return res;

    // the part of each face (parts do not overlap), -1 for faces outside all parts
    Vector<int, FaceId> facePart( mesh.topology.faceSize(), -1 );
    ParallelFor( 0, sz, [&]( size_t i )
    {
        for ( auto f : parts[i].region )
            facePart[f] = int( i );
    } );

    // determine edges in between the parts
    UndirectedEdgeBitSet stableEdges( mesh.topology.undirectedEdgeSize() );
    BitSetParallelForAll( stableEdges, [&]( UndirectedEdgeId ue )
    {
        FaceId l = mesh.topology.left( ue );
        FaceId r = mesh.topology.right( ue );
        if ( l && r && facePart[l] != facePart[r] )
            stableEdges.set( ue );
    } );
    if ( settings.progressCallback && !settings.progressCallback( 0.07f ) )
        return res;

    const bool limitedDeletion =
        settings.maxDeletedVertices < mesh.topology.numValidVerts() ||
        settings.maxDeletedFaces < mesh.topology.numValidFaces();

    ParallelFor( 0, sz, [&]( size_t i )
    {
        if ( settings.region )
            parts[i].region &= *settings.region;
        parts[i].bdVerts.resize( mesh.topology.vertSize() );
        if ( limitedDeletion )
            parts[i].removableVerts.resize( mesh.topology.vertSize() );
    } );

    // the range of parts of the faces around a vertex or a face:
    // lo = -1 if it has a face outside of all parts (or a hole or a face outside of region, or it is in bdVerts, if boundary vertices are fixed), so it is fixed till the final decimation,
    // hi = INT_MAX if it has no region faces around, so it cannot be deleted
    struct PartRange
    {
        int lo = INT_MAX, hi = -1;
        void include( const PartRange & r ) { lo = std::min( lo, r.lo ); hi = std::max( hi, r.hi ); }
        bool inside( const Parts & node ) const { return node.beginPart <= lo && hi < node.endPart; }
    };
    Vector<PartRange, VertId> vertRange( mesh.topology.vertSize() );
    // vertices on the boundaries of parts
    tbb::enumerable_thread_specific<Vector<VertId>> threadBdVerts;

    // bdVerts: vertices with incident (region) faces from several parts, and if boundary vertices are fixed also on hole or region boundaries and settings.bdVerts;
    // one pass for all parts instead of a whole-mesh pass per part; writing different VertBitSets by v is race-free
    const bool fixBd = !( settings.touchNearBdEdges && settings.touchBdVerts );
    BitSetParallelFor( mesh.topology.getValidVerts(), [&]( VertId v )
    {
        PartRange r;
        bool outside = fixBd && settings.bdVerts && settings.bdVerts->test( v ), inRegion = false;
        for ( auto e : orgRing( mesh.topology, v ) )
        {
            const auto f = mesh.topology.left( e );
            const bool fInRegion = f && ( !settings.region || settings.region->test( f ) );
            if ( fInRegion )
                inRegion = true;
            else if ( fixBd )
                outside = true;
            if ( !f )
                continue;
            if ( const int p = facePart[f]; p >= 0 )
                r.include( { p, p } );
            else
                outside = true;
        }
        if ( outside )
            r.lo = -1;
        if ( !inRegion )
            r.hi = INT_MAX;
        vertRange[v] = r;
        if ( r.lo == r.hi )
            return; // inside one part, or no faces at all
        for ( auto e : orgRing( mesh.topology, v ) )
            if ( const auto f = mesh.topology.left( e ); f && facePart[f] >= 0 && ( settings.touchNearBdEdges || contains( settings.region, f ) ) )
                parts[facePart[f]].bdVerts.set( v );
        if ( hierarchical )
            threadBdVerts.local().push_back( v );
    } );

    if ( limitedDeletion )
    {
        // removableVerts: vertices of parts excluding the first level of inner vertices, because they cannot be all deleted without violating aspect ratio criterion;
        // extraRemovableVerts: such vertices in a node, but not in its children
        Vector<PartRange, FaceId> faceRange( mesh.topology.faceSize() );
        BitSetParallelFor( mesh.topology.getValidFaces(), [&]( FaceId f )
        {
            PartRange r;
            for ( auto v : mesh.topology.getTriVerts( f ) )
                r.include( vertRange[v] );
            faceRange[f] = r;
        } );
        BitSetParallelFor( mesh.topology.getValidVerts(), [&]( VertId v )
        {
            PartRange r;
            for ( auto e : orgRing( mesh.topology, v ) )
            {
                const auto f = mesh.topology.left( e );
                if ( !f )
                    return;
                r.include( faceRange[f] );
            }
            if ( r.lo < 0 || r.lo > r.hi || r.hi >= sz )
                return;
            if ( r.lo == r.hi )
                parts[r.lo].removableVerts.set( v );
            else if ( hierarchical )
                parts[smallestNode( r.lo, r.hi )].extraRemovableVerts.fetch_add( 1, std::memory_order_relaxed );
        } );
    }

    // edges of each part's region (facePart limited to settings.region) without edges touching part's bdVerts,
    // in one pass over all edges instead of a getIncidentEdges pass per part;
    // all edge bit sets have the same indexing, so threads write disjoint blocks
    ParallelFor( 0, sz, [&]( size_t i ) { parts[i].regionEdges.resize( mesh.topology.undirectedEdgeSize() ); } );
    BitSetParallelForAll( parts[0].regionEdges, [&]( UndirectedEdgeId ue )
    {
        for ( auto f : { mesh.topology.left( ue ), mesh.topology.right( ue ) } )
        {
            if ( !f || facePart[f] < 0 || ( settings.region && !settings.region->test( f ) ) )
                continue;
            auto & part = parts[size_t( facePart[f] )];
            if ( !part.bdVerts.test( mesh.topology.org( ue ) ) && !part.bdVerts.test( mesh.topology.dest( ue ) ) )
                part.regionEdges.set( ue );
        }
    } );

    if ( settings.progressCallback && !settings.progressCallback( 0.14f ) )
        return res;

    mesh.topology.preferEdges( stableEdges );
    if ( hierarchical )
    {
        // the edge of a vertex can be deleted only in the node, where the vertex is not fixed anymore;
        // otherwise the edge of a vertex could change during decimation of one node, while another node reads it
        // the level of the node, where the edge or the vertex stops being fixed
        auto edgeLevel = [&]( EdgeId e )
        {
            const auto l = mesh.topology.left( e );
            const auto r = mesh.topology.right( e );
            const int pl = facePart[l ? l : r]; // a boundary edge belongs to one part
            const int pr = facePart[r ? r : l];
            if ( pl < 0 || pr < 0 )
                return 0;
            return parts[smallestNode( std::min( pl, pr ), std::max( pl, pr ) )].level;
        };
        auto vertLevel = [&]( VertId v )
        {
            const auto r = vertRange[v];
            return ( r.lo < 0 || r.hi >= sz ) ? 0 : parts[smallestNode( r.lo, r.hi )].level;
        };
        Vector<VertId> bdVerts;
        for ( auto & tv : threadBdVerts )
            bdVerts.insert( bdVerts.end(), tv.begin(), tv.end() );
        Vector<EdgeId> betterEdges( bdVerts.size() );
        ParallelFor( bdVerts, [&]( size_t i )
        {
            const auto v = bdVerts[i];
            const int vl = vertLevel( v );
            int bestLevel = edgeLevel( mesh.topology.edgeWithOrg( v ) );
            for ( auto e : orgRing( mesh.topology, v ) )
            {
                if ( bestLevel <= vl )
                    break;
                if ( const int l = edgeLevel( e ); l < bestLevel )
                {
                    bestLevel = l;
                    betterEdges[i] = e;
                }
            }
        } );
        for ( auto e : betterEdges )
        {
            if ( !e )
                continue;
            // make e the edge of its origin
            const auto v = mesh.topology.org( e );
            mesh.topology.setOrg( e, {} );
            mesh.topology.setOrg( e, v );
        }
    }
    if ( settings.progressCallback && !settings.progressCallback( 0.16f ) )
        return res;

    // compute quadratic form in each vertex
    Vector<QuadraticForm3f, VertId> mVertForms;
    if ( settings.vertForms )
        mVertForms = std::move( *settings.vertForms );
    if ( mVertForms.empty() )
        mVertForms = computeFormsAtVertices( MeshPart{ mesh, settings.region }, settings.stabilizer, settings.angleWeightedDistToPlane, settings.notFlippable );
    if ( settings.progressCallback && !settings.progressCallback( 0.2f ) )
        return res;

    mesh.topology.stopUpdatingValids();
    TbbThreadMutex reporterMutex;
    std::atomic<bool> cancelled{ false };
    std::atomic<int> finishedParts{ 0 };
    const int numToDecimate = hierarchical ? root : sz; // all nodes except the root
    tbb::parallel_for( tbb::blocked_range<size_t>( 0, sz ), [&]( const tbb::blocked_range<size_t>& range )
    {
        const auto reporterLock = reporterMutex.tryLock();
        const bool reportProgressFromThisThread = settings.progressCallback && reporterLock;
        auto reportThreadProgress = [&]( float p )
        {
            if ( cancelled.load( std::memory_order_relaxed ) )
                return false;
            if ( reportProgressFromThisThread && !settings.progressCallback( 0.2f + 0.65f * ( finishedParts.load( std::memory_order_relaxed ) + p ) / numToDecimate ) )
            {
                cancelled.store( true, std::memory_order_relaxed );
                return false;
            }
            return true;
        };

        // decimates given part or internal node, whose children are already decimated; returns false if cancelled
        auto decimateNode = [&]( int id )
        {
            if ( !reportThreadProgress( 0 ) )
                return false;
            auto & node = parts[id];
            UndirectedEdgeBitSet seamEdges;
            if ( node.left >= 0 )
            {
                // unite the children, their common boundary is not fixed anymore
                auto & l = parts[node.left];
                auto & r = parts[node.right];
                node.region = std::exchange( l.region, {} );
                node.region |= r.region;
                r.region = {};
                // region edges of the children (may include the ones deleted there) without edges near children's bdVerts
                node.regionEdges = std::exchange( l.regionEdges, {} );
                node.regionEdges |= r.regionEdges;
                r.regionEdges = {};
                node.bdVerts = std::exchange( l.bdVerts, {} );
                node.bdVerts |= r.bdVerts;
                r.bdVerts = {};
                Vector<VertId> freedVerts;
                for ( auto v : node.bdVerts )
                    if ( vertRange[v].inside( node ) )
                        freedVerts.push_back( v );
                for ( auto v : freedVerts )
                    node.bdVerts.reset( v );
                // only the edges near freed vertices were not considered in the children
                seamEdges.resize( mesh.topology.undirectedEdgeSize() );
                for ( auto v : freedVerts )
                {
                    for ( auto e : orgRing( mesh.topology, v ) )
                    {
                        seamEdges.set( e.undirected() );
                        if ( !node.bdVerts.test( mesh.topology.dest( e ) )
                            && ( contains( node.region, mesh.topology.left( e ) ) || contains( node.region, mesh.topology.right( e ) ) ) )
                            node.regionEdges.set( e.undirected() );
                        // the flips of the edges opposite to freed vertices were prohibited in the children
                        if ( settings.maxAngleChange >= 0 && mesh.topology.left( e ) )
                            seamEdges.set( mesh.topology.prev( e.sym() ).undirected() );
                    }
                }
                node.numRemovableVerts = l.numRemovableVerts + r.numRemovableVerts + node.extraRemovableVerts.load( std::memory_order_relaxed );
                node.subtreeVertsDeleted = l.subtreeVertsDeleted + r.subtreeVertsDeleted;
                node.subtreeFacesDeleted = l.subtreeFacesDeleted + r.subtreeFacesDeleted;
            }
            else if ( limitedDeletion )
                node.numRemovableVerts = node.removableVerts.count();

            DecimateSettings subSeqSettings = settings;
            if ( limitedDeletion )
            {
                /// give quota of deletions proportional to the number of removable vertices in the node, minus already deleted in its children
                const auto partFraction = float( node.numRemovableVerts ) / numIniVerts;
                subSeqSettings.maxDeletedVertices = std::max( 0, int( settings.maxDeletedVertices * partFraction ) - node.subtreeVertsDeleted );
                subSeqSettings.maxDeletedFaces = std::max( 0, int( settings.maxDeletedFaces * partFraction ) - node.subtreeFacesDeleted );
            }
            if ( settings.minFacesInPart > 0 )
            {
                const int startFaces = (int)node.region.count();
                const int minFaces = settings.minFacesInPart * ( node.endPart - node.beginPart );
                if ( startFaces > minFaces )
                    subSeqSettings.maxDeletedFaces = std::min( subSeqSettings.maxDeletedFaces, startFaces - minFaces );
                else
                    subSeqSettings.maxDeletedFaces = 0;
            }
            subSeqSettings.packMesh = false;
            subSeqSettings.vertForms = &mVertForms;
            // regionEdges already exclude the edges touching bdVerts
            subSeqSettings.touchNearBdEdges = true;
            // after mesh.topology.stopUpdatingValids(), seq-subdivider cannot find bdVerts by itself
            subSeqSettings.bdVerts = &node.bdVerts;
            subSeqSettings.regionEdges = &node.regionEdges;
            subSeqSettings.region = &node.region;
            if ( reportProgressFromThisThread )
                subSeqSettings.progressCallback = [reportThreadProgress]( float p ) { return reportThreadProgress( p ); };
            else if ( settings.progressCallback )
                subSeqSettings.progressCallback = [&cancelled]( float ) { return !cancelled.load( std::memory_order_relaxed ); };
            // a part puts in its initial queue all its region edges, found by visiting only the set bits (and not by testing every edge of the mesh);
            // a united node only the edges near the former border between its children
            node.decimRes = decimateMeshSerial( mesh, subSeqSettings, node.left >= 0 ? &seamEdges : &node.regionEdges, true );
            node.subtreeVertsDeleted += node.decimRes.vertsDeleted;
            node.subtreeFacesDeleted += node.decimRes.facesDeleted;

            if ( node.decimRes.cancelled || !reportThreadProgress( 1 ) )
                return false;
            finishedParts.fetch_add( 1, std::memory_order_relaxed );
            return true;
        };

        for ( size_t i = range.begin(); i < range.end(); ++i )
        {
            if ( !decimateNode( int( i ) ) )
                break;
            // go up the tree while this thread finishes the second child of a node
            bool ok = true;
            for ( int id = parts[i].parent; ok && id >= 0 && id != root && parts[id].finishedChildren.fetch_add( 1 ) == 1; id = parts[id].parent )
                ok = decimateNode( id );
            if ( !ok )
                break;
        }
    } );

    if ( settings.region )
    {
        // not ParallelFor to allow for subdivisions not aligned to BitSet's block boundaries;
        // united regions of decimated nodes are stored in the nodes, and the regions of their children are empty
        *settings.region = tbb::parallel_reduce( tbb::blocked_range<size_t>( 0, parts.size() ), FaceBitSet{},
            [&] ( const tbb::blocked_range<size_t> range, FaceBitSet cur )
            {
                for ( size_t i = range.begin(); i < range.end(); i++ )
                    cur |= parts[i].region;
                return cur;
            },
            [&] ( FaceBitSet a, const FaceBitSet& b )
            {
                a |= b;
                return a;
            } );
    }

    // restore valids computation before return even if the operation was canceled
    mesh.topology.computeValidsFromEdges();

    if ( cancelled.load( std::memory_order_relaxed ) || ( settings.progressCallback && !settings.progressCallback( 0.9f ) ) )
        return res;

    if ( settings.partFaces )
    {
        assert( !settings.packMesh ); // otherwise, returned partFaces will contain wrong distribution of faces
        assert( !settings.decimateBetweenParts ); // otherwise, returned partFaces will contain some deleted faces, and some faces can actually be in-between original parts
        for ( int i = 0; i < sz; ++i )
            (*settings.partFaces)[i] = std::move( parts[i].region );
    }

    DecimateSettings seqSettings = settings;
    for ( const auto & submesh : parts )
    {
        seqSettings.maxDeletedFaces -= submesh.decimRes.facesDeleted;
        seqSettings.maxDeletedVertices -= submesh.decimRes.vertsDeleted;
    }
    seqSettings.vertForms = &mVertForms;
    seqSettings.progressCallback = subprogress( settings.progressCallback, 0.9f, 1.0f );
    if ( hierarchical )
    {
        // all edges except for the ones near the boundary between two halves of the mesh were already considered in the tree's nodes
        auto & rootNode = parts[root];
        auto seamVerts = std::exchange( parts[rootNode.left].bdVerts, {} );
        seamVerts |= parts[rootNode.right].bdVerts;
        // with flips, also the edges opposite to seam vertices, whose flips were prohibited in the nodes
        const auto seamEdges = settings.maxAngleChange >= 0
            ? getIncidentEdges( mesh.topology, getIncidentFaces( mesh.topology, seamVerts ) )
            : getIncidentEdges( mesh.topology, seamVerts );
        seqSettings.packMesh = false;
        seqSettings.progressCallback = subprogress( settings.progressCallback, 0.9f, 0.95f );
        res = decimateMeshSerial( mesh, seqSettings, &seamEdges );
        if ( !res.cancelled && limitedDeletion && res.facesDeleted < seqSettings.maxDeletedFaces && res.vertsDeleted < seqSettings.maxDeletedVertices )
        {
            // some nodes did not reach their quotas, so others shall delete more
            seqSettings.maxDeletedFaces -= res.facesDeleted;
            seqSettings.maxDeletedVertices -= res.vertsDeleted;
            seqSettings.packMesh = settings.packMesh;
            seqSettings.progressCallback = subprogress( settings.progressCallback, 0.95f, 1.0f );
            const auto seamRes = res;
            res = decimateMeshSerial( mesh, seqSettings );
            res.facesDeleted += seamRes.facesDeleted;
            res.vertsDeleted += seamRes.vertsDeleted;
        }
        else if ( !res.cancelled )
        {
            if ( settings.progressCallback && !settings.progressCallback( 1.0f ) )
                res.cancelled = true;
            else if ( settings.packMesh )
                packMesh( mesh, seqSettings );
        }
    }
    else
    {
        if ( seqSettings.packMesh )
            packMesh( mesh, seqSettings );
        res.cancelled = false;
    }

    // update res from submesh decimations
    for ( const auto & submesh : parts )
    {
        res.facesDeleted += submesh.decimRes.facesDeleted;
        res.vertsDeleted += submesh.decimRes.vertsDeleted;
    }

    if ( settings.vertForms )
        *settings.vertForms = std::move( mVertForms );
    return res;
}

DecimateResult decimateMesh( Mesh & mesh, const DecimateSettings & settings0 )
{
    auto settings = settings0;
    if ( settings.maxError >= FLT_MAX &&
         settings.maxCollapsibleEdgeLen >= FLT_MAX &&
         settings.maxEdgeLenAfterCollapse >= FLT_MAX &&
         settings.maxDeletedFaces >= INT_MAX &&
         settings.maxDeletedVertices >= INT_MAX )
    {
        assert( false ); // below logic can be deleted in future
        // if unexperienced user started decimation with default settings, then decimate half of faces
        settings.maxDeletedFaces = int( settings.region ? settings.region->count() : mesh.topology.numValidFaces() ) / 2;
    }

    DecimateResult res;
#ifndef NDEBUG
    if ( !mesh.topology.checkValidity() )
        return res;
#endif

    if ( settings.edgesToCollapse && settings.edgesToCollapse->none() )
    {
        // no edge can be collapsed; and an empty edgesToCollapse would become an empty regionEdges_, which means all edges
        res.cancelled = false;
        return res;
    }

    // a set bit of a deleted edge can move to any remaining edge, and the sets cannot be resized then, since parallel parts share them
    for ( auto edges : { settings.notFlippable, settings.edgesToCollapse } )
        if ( edges && edges->size() < mesh.topology.undirectedEdgeSize() && edges->any() )
            edges->resize( mesh.topology.undirectedEdgeSize() );

    Vector<FaceBitSet> treeParts;
    if ( settings.subdivideParts > 1 && !settings.partFaces && settings.partsMode == DecimatePartsMode::AABBTree )
        treeParts = getTreeParts( mesh, settings ); // before invalidateCaches() to use the tree of the mesh if any

    mesh.invalidateCaches(); // free memory occupied by trees before running the algorithm, which makes them invalid anyway
    if ( settings.subdivideParts <= 1 || ( settings.partsMode == DecimatePartsMode::AABBTree && !settings.partFaces && treeParts.size() <= 1 ) )
        res = decimateMeshSerial( mesh, settings );
    else
        res = decimateMeshParallelInplace( mesh, settings, treeParts.empty() ? nullptr : &treeParts );
    assert ( !mesh.getAABBTreeNotCreate() ); // make sure that nobody created the tree by mistake
    assert ( mesh.topology.checkValidity() );
    return res;
}

DecimateResult decimateObjectMeshData( ObjectMeshData & data, const DecimateSettings & set0 )
{
    MR_TIMER;
    DecimateResult res;
    if ( !data.mesh )
    {
        assert( false );
        return res;
    }

    DecimateSettings settings = set0;

    const bool finalMeshPack = settings.packMesh;
    settings.packMesh = false;

    if ( settings.subdivideParts > 1 )
        settings.progressCallback = subprogress( set0.progressCallback, 0.2f, 1.0f );

    resizeAttributesToMesh( data );
    const bool updateUV = !data.uvCoordinates.empty();
    const bool updateColorMap = !data.vertColors.empty();
    const bool updateFaceColorMap = !data.faceColors.empty();
    const bool updateTexturePerFace = !data.texturePerFace.empty();

    if ( updateUV || updateColorMap )
    {
        MeshAttributesToUpdate meshParams;
        if ( updateUV )
            meshParams.uvCoords = &data.uvCoordinates;
        if ( updateColorMap )
            meshParams.colorMap = &data.vertColors;
        settings.preCollapse = meshPreCollapseVertAttribute( *data.mesh, meshParams );
    }

    std::shared_ptr<UndirectedEdgeBMap> emap;
    if ( settings.subdivideParts > 1 && settings.partsMode != DecimatePartsMode::AABBTree )
    {
        auto packMapping = data.mesh->packOptimally( false );
        if ( updateUV )
            data.uvCoordinates = rearrangeVectorByMap( data.uvCoordinates, packMapping.v );
        if ( updateColorMap )
            data.vertColors = rearrangeVectorByMap( data.vertColors, packMapping.v );
        if ( updateFaceColorMap )
            data.faceColors = rearrangeVectorByMap( data.faceColors, packMapping.f );
        if ( updateTexturePerFace )
            data.texturePerFace = rearrangeVectorByMap( data.texturePerFace, packMapping.f );
        if ( data.selectedFaces.any() )
            data.selectedFaces = data.selectedFaces.getMapping( packMapping.f );
        if ( settings.region )
            *settings.region = settings.region->getMapping( packMapping.f );
        emap = std::allocate_shared<UndirectedEdgeBMap>( Allocator<UndirectedEdgeBMap>(), std::move( packMapping.e ) );
        if ( !reportProgress( set0.progressCallback, .2f ) )
            return res;
    }

    res = decimateMesh( *data.mesh, settings );
    if ( res.cancelled )
        return res;

    if ( finalMeshPack )
    {
        auto packMapping = data.mesh->packOptimally( false );
        if ( updateUV )
            data.uvCoordinates = rearrangeVectorByMap( data.uvCoordinates, packMapping.v );
        if ( updateColorMap )
            data.vertColors = rearrangeVectorByMap( data.vertColors, packMapping.v );
        if ( updateFaceColorMap )
            data.faceColors = rearrangeVectorByMap( data.faceColors, packMapping.f );
        if ( updateTexturePerFace )
            data.texturePerFace = rearrangeVectorByMap( data.texturePerFace, packMapping.f );
        if ( data.selectedFaces.any() )
            data.selectedFaces = data.selectedFaces.getMapping( packMapping.f );
        if ( settings.region )
            *settings.region = settings.region->getMapping( packMapping.f );
        if ( emap )
            *emap = compose( packMapping.e, *emap );
        else
            emap = std::allocate_shared<UndirectedEdgeBMap>( Allocator<UndirectedEdgeBMap>(), std::move( packMapping.e ) );

        packMapping = {}; //free memory
        data.mesh->shrinkToFit();
    }
    else
    {
        data.selectedFaces &= data.mesh->topology.getValidFaces();
    }

    if ( emap && emap->tsize > 0 )
    {
        data.selectedEdges = mapEdges( *emap, data.selectedEdges );
        data.creases = mapEdges( *emap, data.creases );
    }
    else
    {
        data.mesh->topology.excludeLoneEdges( data.selectedEdges );
        data.mesh->topology.excludeLoneEdges( data.creases );
    }

    return res;
}

MRMESH_API std::optional<ObjectMeshData> makeDecimatedObjectMeshData( const ObjectMesh & obj, const DecimateSettings & settings,
    DecimateResult * outRes )
{
    MR_TIMER;

    ObjectMeshData data = obj.data();
    if ( !data.mesh )
    {
        assert( false );
        return {};
    }
    // clone mesh as well
    data.mesh = std::allocate_shared<Mesh>( Allocator<Mesh>(), *data.mesh );
    auto res = decimateObjectMeshData( data, settings );
    if ( outRes )
        *outRes = res;
    if ( res.cancelled )
        return {};
    return data;
}

bool remesh( MR::Mesh& mesh, const RemeshSettings & settings )
{
    MR_TIMER;
    if ( settings.progressCallback && !settings.progressCallback( 0.0f ) )
        return false;
    if ( settings.targetEdgeLen <= 0 )
    {
        assert( false );
        return false;
    }
    if ( settings.region && !settings.region->any() )
    {
        assert( false );
        return false;
    }

    SubdivideSettings subs;
    subs.maxEdgeLen = settings.targetEdgeLen;
    subs.maxEdgeSplits = settings.maxEdgeSplits;
    subs.maxAngleChangeAfterFlip = settings.maxAngleChangeAfterFlip;
    subs.maxDeviationAfterFlip = 0.1f * settings.targetEdgeLen; // the default 1 cuts off sharp edges of small meshes
    subs.subdivideBorder = !settings.frozenBoundary;
    subs.maxSplittableTriAspectRatio = settings.maxSplittableTriAspectRatio;
    subs.smoothMode = settings.useCurvature;
    subs.region = settings.region;
    subs.notFlippable = settings.notFlippable;
    subs.projectOnOriginalMesh = settings.projectOnOriginalMesh;
    subs.onEdgeSplit = settings.onEdgeSplit;
    subs.progressCallback = subprogress( settings.progressCallback, 0.0f, 0.5f );
    subdivideMesh( mesh, subs );
    if ( !reportProgress( settings.progressCallback, 0.5f ) )
        return false;

    // compute target number of triangles to get desired average edge length
    const auto regionArea = mesh.area( settings.region );
    const auto targetTriArea = sqr( settings.targetEdgeLen ) * ( sqrt( 3.0f ) / 4 ); // for equilateral triangle
    const auto targetNumTriD = regionArea / targetTriArea;
    const int targetNumTri = targetNumTriD < INT_MAX ? int( targetNumTriD ) : INT_MAX; // a tiny targetEdgeLen gives a ratio beyond int
    const auto currNumTri = settings.region ? (int)settings.region->count() : mesh.topology.numValidFaces();

    if ( currNumTri > targetNumTri )
    {
        DecimateSettings decs;
        decs.strategy = DecimateStrategy::ShortestEdgeFirst;
        decs.maxError = 0.5f * settings.targetEdgeLen; // keeps sharp edges and corners
        decs.maxEdgeLenAfterCollapse = 1.5f * settings.targetEdgeLen; // not to over-decimate when there are many notFlippable edges in the region
        decs.maxDeletedFaces = currNumTri - targetNumTri;
        decs.touchBdVerts = !settings.frozenBoundary;
        decs.maxBdShift = settings.maxBdShift;
        decs.region = settings.region;
        decs.notFlippable = settings.notFlippable;
        UndirectedEdgeBitSet edgesToCollapse;
        if ( settings.frozenBoundary && settings.notFlippable )
        {
            // a not-flippable edge collapses even with fixed ends, so such edges near the boundary are not collapsed
            edgesToCollapse = getIncidentEdges( mesh.topology, mesh.topology.getFaceIds( settings.region ) );
            edgesToCollapse -= *settings.notFlippable & getIncidentEdges( mesh.topology, getBoundaryVerts( mesh.topology, settings.region ) );
            decs.edgesToCollapse = &edgesToCollapse;
        }
        decs.packMesh = settings.packMesh;
        decs.progressCallback = subprogress( settings.progressCallback, 0.5f, 0.95f );
        decs.preCollapse = settings.preCollapse;
        decs.onEdgeDel = settings.onEdgeDel;
        decs.stabilizer = 1e-6f;
        // it was a bad idea to make decs.stabilizer = settings.targetEdgeLen;
        // yes, it increased the uniformity of vertices, but shifted boundary vertices after edge collapse inside
        decimateMesh( mesh, decs );
        if ( !reportProgress( settings.progressCallback, 0.95f ) )
            return false;
    }

    if ( settings.finalRelaxIters > 0 )
    {
        // even if region is not given, we need to exclude mesh boundary from relaxation
        VertBitSet innerVerts = getInnerVerts( mesh.topology, settings.region );
        if ( settings.notFlippable )
            innerVerts -= getIncidentVerts( mesh.topology, *settings.notFlippable );
        MeshEqualizeTriAreasParams rp;
        rp.region = &innerVerts;
        rp.hardSmoothTetrahedrons = true;
        rp.noShrinkage = settings.finalRelaxNoShrinkage;
        DeloneSettings ds;
        ds.maxAngleChange = settings.maxAngleChangeAfterFlip;
        ds.region = settings.region;
        ds.notFlippable = settings.notFlippable;
        auto sp = subprogress( settings.progressCallback, 0.95f, 1.0f );
        for ( int i = 0; i < settings.finalRelaxIters; ++i )
        {
            if ( !reportProgress( sp, float( i ) / settings.finalRelaxIters ) )
                return false;
            equalizeTriAreas( mesh, rp );
            makeDeloneEdgeFlips( mesh, ds );
        }
    }

    return reportProgress( settings.progressCallback, 1.0f );
}

} //namespace MR
