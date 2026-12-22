#include "MR2DContoursTriangulation.h"
#include "MRMesh.h"
#include "MRVector.h"
#include "MRVector2.h"
#include "MRContour.h"
#include "MRRingIterator.h"
#include "MRConstants.h"
#include "MRRegionBoundary.h"
#include "MRMeshFixer.h"
#include "MREdgeIterator.h"
#include "MRMeshMetrics.h"
#include "MRMeshFillHole.h"
#include "MRMapEdge.h"
#include "MRMeshDelone.h"
#include "MRMeshCollidePrecise.h"
#include "MRBox.h"
#include "MR2to3.h"
#include "MRBitSetParallelFor.h"
#include "MRPrecisePredicates2.h"
#include "MRPrecisePredicates3.h"
#include "MRCutTrianglePredicates.h"
#include "MRPch/MRTBB.h"
#include <queue>
#include <algorithm>
#include <cstdlib>
#include <limits>
#include <memory>
#include <tuple>

namespace MR
{

namespace PlanarTriangulation
{

// All coordinate-dependent operations of the sweep-line triangulation, factored out so a caller
// can supply alternative geometry. The default implementation is precisePredicates() below, which
// reproduces the historical exact-integer simulation-of-simplicity behavior.
struct SweepLinePredicates
{
    // strict order of vertices along the sweep direction (sweep advances toward the greater vertex)
    std::function<bool( VertId l, VertId r )> less;
    // whether two vertices have the same coordinate along the sweep direction
    std::function<bool( VertId l, VertId r )> sameX;
    // whether the coordinate of l across the sweep direction is smaller than that of r; vertices of one x and y share a position
    std::function<bool( VertId l, VertId r )> lessY;
    // orientation predicate, equivalent to MR::ccw( { a, b, c } )
    std::function<bool( VertId a, VertId b, VertId c )> ccw;
    // orientation of b around pivot relative to the direction the sweep arrives from
    // (i.e. ccw with the first point placed far behind pivot, opposite to the sweep)
    std::function<bool( VertId b, VertId pivot )> ccwFromBehind;
    // store the position of input vertex v, identified by its (contourId, pointId) in the source contours
    std::function<void( VertId v, int contourId, int pointId )> addInputPoint;
    // compute and store the position of intersection vertex v of segments (a,b) and (c,d)
    std::function<void( VertId v, VertId a, VertId b, VertId c, VertId d )> addIntersectionPoint;
    // position of vertex v; tp is passed at call time because the queue's topology is moved into the output mesh
    std::function<Vector3f( const MeshTopology& tp, VertId v )> point;
    // whether the predicates met points they cannot tell apart, after which their answers are arbitrary (empty if they cannot fail);
    // findIntersections and makeMonotone check it after every event, the former also before the first one, and then stop with a failure
    std::function<bool()> failed;
    // whether the vertices of the loops get their ids in the order of the ids in the mesh, which then break the ties in the same way
    bool meshOrder{ false };
};

// the integer points of the sweep: those of the input vertices, and those of the crossings rounded to the grid
struct SweepPoints
{
    Vector<Vector2i, VertId> pts;
    // the ends of the two input segments of every crossing, invalid for an input vertex
    Vector<std::array<VertId, 4>, VertId> crossings;

    void clear() { pts.clear(); crossings.clear(); }
    bool isCrossing( VertId v ) const { return v < crossings.size() && crossings[v][0]; }
    PreciseVertCoords2 coords( VertId v ) const { return { v, pts[v] }; }
    // the argument of smallerX
    PreciseSweepPoint2 sweepPoint( VertId v ) const
    {
        if ( !isCrossing( v ) )
            return { { coords( v ) } };
        const auto& [a, b, c, d] = crossings[v];
        return { { coords( a ), coords( b ), coords( c ), coords( d ) } };
    }
};

// the sweep-line predicates that depend only on the projected integer coordinates `pts2`;
// shared by precisePredicates (2D input) and meshSpacePredicates (3D mesh input projected on the dominant axis)
static void setPts2Predicates( SweepLinePredicates& p, SweepPoints* pts2 )
{
    p.less = [pts2] ( VertId l, VertId r )
    {
        const int lx = pts2->pts[l].x, rx = pts2->pts[r].x;
        const bool lc = pts2->isCrossing( l ), rc = pts2->isCrossing( r );
        if ( !lc && !rc )
            return smaller( { .id = l, .pt = lx }, { .id = r, .pt = rx } );
        if ( l == r )
            return false;
        // a crossing is rounded to the grid by at most 1/2, so a vertex and a crossing with different rounded x,
        // or two crossings with rounded x differing by 2 or more, have the same order exactly
        const std::int64_t gap = lc && rc ? 1 : 0;
        if ( lx + gap < rx )
            return true;
        if ( rx + gap < lx )
            return false;
        return smallerX( pts2->sweepPoint( l ), pts2->sweepPoint( r ) );
    };
    p.sameX = [pts2] ( VertId l, VertId r )
    {
        return pts2->pts[l].x == pts2->pts[r].x;
    };
    p.lessY = [pts2] ( VertId l, VertId r )
    {
        return pts2->pts[l].y < pts2->pts[r].y;
    };
    p.ccw = [pts2] ( VertId a, VertId b, VertId c )
    {
        if ( !pts2->isCrossing( a ) && !pts2->isCrossing( b ) && !pts2->isCrossing( c ) )
            return MR::ccw( { pts2->coords( a ), pts2->coords( b ), pts2->coords( c ) } );
        // rounding moves a crossing by at most 1/2 along each axis, so the doubled area cross( u, v ) of the rounded points
        // differs from the exact one by at most |u.x| + |u.y| + |v.x| + |v.y| + 2
        const Vector2i64 u( pts2->pts[b] - pts2->pts[a] ), v( pts2->pts[c] - pts2->pts[a] );
        if ( const auto ar = cross( u, v ); std::abs( ar ) > std::abs( u.x ) + std::abs( u.y ) + std::abs( v.x ) + std::abs( v.y ) + 2 )
            return ar > 0;
        return ccwWithCrossings( pts2->sweepPoint( a ), pts2->sweepPoint( b ), pts2->sweepPoint( c ) );
    };
    p.ccwFromBehind = [pts2] ( VertId b, VertId pivot )
    {
        Vector2i base = pts2->pts[pivot];
        base.x -= 10000; // far behind pivot along -X (the sweep axis), matching the historical reference
        return MR::ccw( { PreciseVertCoords2{ VertId{}, base }, pts2->coords( b ), pts2->coords( pivot ) } );
    };
    p.addIntersectionPoint = [pts2] ( VertId v, VertId a, VertId b, VertId c, VertId d )
    {
        pts2->pts.autoResizeSet( v, findSegmentSegmentIntersectionPrecise( { pts2->coords( a ), pts2->coords( b ), pts2->coords( c ), pts2->coords( d ) } ) );
        pts2->crossings.autoResizeAt( v ) = { a, b, c, d };
    };
}

// default predicates: exact integer arithmetic with simulation-of-simplicity (historical behavior)
// `pts` is the storage for the projected points, cleared here; a cached buffer keeps its capacity
static SweepLinePredicates precisePredicates( const Contours2f& contours, SweepPoints* pts )
{
    Box3f box;
    int pointsSize = 0;
    for ( const auto& cont : contours )
    {
        for ( const auto& p : cont )
            box.include( to3dim( p ) );
        if ( cont.size() > 3 )
        {
            assert( cont.front() == cont.back() );
            pointsSize += int( cont.size() ) - 1;
        }
    }

    pts->clear();
    pts->pts.reserve( pointsSize );
    auto toInt = [conv = getToIntConverter( Box3d( box ) )] ( const Vector2f& coord )
    {
        return to2dim( conv( to3dim( coord ) ) );
    };
    auto toFloat = [conv = getToFloatConverter( Box3d( box ) )] ( const Vector2i& coord )
    {
        return to2dim( conv( to3dim( coord ) ) );
    };

    SweepLinePredicates p;
    setPts2Predicates( p, pts );
    // resolve an input vertex by (contourId, pointId); initMeshByContours_ drives the order, so
    // `contours` only needs to outlive construction (every caller passes its own input by reference)
    p.addInputPoint = [&contours, pts, toInt] ( VertId v, int contourId, int pointId )
    {
        pts->pts.autoResizeSet( v, toInt( contours[contourId][pointId] ) );
    };
    p.point = [pts, toFloat] ( const MeshTopology&, VertId v )
    {
        return to3dim( toFloat( pts->pts[v] ) );
    };
    return p;
}

// per-contour vertex counts; lets the queue build the initial edge loops independently of coordinate dimension
// filled in the caller's buffer, which a caller triangulating many contour sets reuses
static const Vector<int>& getContourSizes( const Contours2f& contours, Vector<int>& sizes )
{
    sizes.resize( contours.size() );
    for ( int i = 0; i < int( contours.size() ); ++i )
        sizes[i] = int( contours[i].size() );
    return sizes;
}

static int dominantAxis( const Vector3f& normal )
{
    int res = 0;
    for ( int i = 1; i < 3; ++i )
        if ( normal[i] * normal[i] > normal[res] * normal[res] )
            res = i;
    return res;
}

// the two axes kept by the projection along the axis most aligned with `normal`, ordered so that the 2D ccw
// of the projection equals the 3D orientation around +normal (swapped when normal points the other way)
Vector2i projectionAxes( const Vector3f& normal )
{
    const int dropAx = dominantAxis( normal );
    const Vector2i axes( ( dropAx + 1 ) % 3, ( dropAx + 2 ) % 3 );
    return normal[dropAx] < 0 ? Vector2i( axes.y, axes.x ) : axes;
}

// mesh-space predicates: triangulate hole boundary loops of `mesh` in the mesh's own 3D coordinates,
// orienting around `normal`. Combinatorics run on the dominant-axis projection (reusing the exact 2D
// predicates via setPts2Predicates). point() restores each output vertex's exact original mesh position
// through `patchToInEdges`, the patch->input edge map (no separate coordinate copy, no projection round-trip).
// `mesh`, `loops` and `patchToInEdges` only need to outlive the run; the map may be filled after construction.
// `givenToInt` is the converter of the caller, who compares the same points with the mesh ids for the ties, or null for the one of the box of the loops.
// `pointOf` gives the coordinates of the loop vertices for the predicates instead of the mesh points, if set (only with `givenToInt`).
static SweepLinePredicates meshSpacePredicates( const Mesh& mesh, const EdgeLoops& loops, const Vector3f& normal, const WholeEdgeMap& patchToInEdges,
    SweepPoints* pts2, // storage for the dominant-axis projection that drives every predicate
    const ConvertToIntVector* givenToInt = nullptr, std::function<Vector3d( VertId )> pointOf = {} )
{
    assert( givenToInt || !pointOf );
    auto pnt = [&mesh, pointOf = std::move( pointOf )] ( EdgeId e )
    {
        return pointOf ? pointOf( mesh.topology.org( e ) ) : Vector3d( mesh.orgPnt( e ) );
    };
    Box3d box;
    int pointsSize = 0;
    for ( const auto& loop : loops )
    {
        if ( !givenToInt )
            for ( EdgeId e : loop )
                box.include( pnt( e ) );
        if ( loop.size() >= 3 )
            pointsSize += int( loop.size() );
    }

    const auto axes = projectionAxes( normal );
    pts2->clear();
    pts2->pts.reserve( pointsSize );
    auto toInt = givenToInt ? *givenToInt : getToIntConverter( box );

    SweepLinePredicates p;
    p.meshOrder = givenToInt != nullptr;
    setPts2Predicates( p, pts2 );
    p.addInputPoint = [&loops, pts2, toInt, axes, pnt = std::move( pnt )] ( VertId v, int contourId, int pointId )
    {
        const Vector3i q = toInt( pnt( loops[contourId][pointId] ) );
        pts2->pts.autoResizeSet( v, Vector2i( q[axes.x], q[axes.y] ) );
    };
    // every output vertex lies on a copied input edge (disjoint triangulation adds no intersection
    // vertices), so find one in its org ring, skipping the triangulation's own diagonals
    p.point = [&mesh, &patchToInEdges] ( const MeshTopology& patchTp, VertId v )
    {
        for ( EdgeId e : orgRing( patchTp, v ) )
        {
            if ( e.undirected() >= patchToInEdges.size() )
                continue;
            const EdgeId inE = patchToInEdges[e.undirected()];
            if ( !inE )
                continue;
            return mesh.points[mesh.topology.org( e.odd() ? inE.sym() : inE )];
        }
        assert( false ); // a disjoint triangulation vertex always originates from a copied input edge
        return Vector3f{};
    };
    return p;
}

// among candidate edges[1..] sharing one origin and listed in their cyclic ring order, finds the index
// of the one angularly closest to the reference ray from that origin toward baseId: the first candidate
// on the left (counterclockwise) side of the ray if `left`, on the right side otherwise;
// invalid baseId = the ray points against the sweep direction;
// edges[0] is the edge being queried itself - only its slot is used, its topology is never read,
// so it may be a lone edge still under construction
int findClosestToFront( const MeshTopology& tp, const SweepLinePredicates& predicates,
    const Vector<EdgeId>& edges, bool left, VertId baseId )
{
    if ( edges.size() == 2 )
        return 1;
    const VertId org = tp.org( edges[1] );
    // orientation of vertex x around org relative to the reference ray
    auto ccwFromBase = [&] ( VertId x )
    {
        return baseId.valid() ? predicates.ccw( baseId, x, org ) : predicates.ccwFromBehind( x, org );
    };
    auto getNextI = [&] ( int i, bool prev )
    {
        if ( prev )
        {
            if ( i == 1 )
                return int( edges.size() ) - 1;
            return i - 1;
        }
        else
        {
            if ( i == int( edges.size() ) - 1 )
                return 1;
            return i + 1;
        }
    };
    for ( int i = 1; ; )
    {
        const VertId destI = tp.dest( edges[i] );
        bool ccwBI = ccwFromBase( destI );
        int nextI = getNextI( i, ccwBI );

        const VertId destNextI = tp.dest( edges[nextI] );
        bool ccwBIn = ccwFromBase( destNextI );

        if ( ccwBI && !ccwBIn )
            return left ? i : nextI;
        if ( !ccwBI && ccwBIn )
            return left ? nextI : i;

        bool ccwIIn = predicates.ccw( destI, destNextI, org );

        if ( ccwBI && ccwIIn )
            return left ? i : nextI;
        if ( !ccwBI && !ccwIIn )
            return left ? nextI : i;

        if ( nextI == 1 )
            break;
        i = nextI;
    }
    // only failed predicates get here (CutTrianglePredicates on invalid points), whose run stops at the end of the event;
    // 1 is a valid index for every caller, while 0 is the queried edge itself (a position of -1 for the start vertex)
    assert( predicates.failed && predicates.failed() );
    return 1;
}

// same as above, reading the reference ray target from edges[0]'s dest (so edges[0] must be a valid
// spliced edge here, or invalid for the against-the-sweep ray); a candidate pointing to that same
// dest is returned right away
int findClosestToFront( const MeshTopology& tp, const SweepLinePredicates& predicates,
    const Vector<EdgeId>& edges, bool left )
{
    if ( edges.size() == 2 )
        return 1;
    VertId baseId; // origin of the reference ray; invalid => the ray points against the sweep
    if ( edges[0] )
    {
        auto dest = tp.dest( edges[0] );
        for ( int i = 1; i < edges.size(); ++i )
        {
            if ( dest == tp.dest( edges[i] ) )
                return i;
        }
        baseId = dest;
    }
    return findClosestToFront( tp, predicates, edges, left, baseId );
}

/// one edge added by makeMonotone() to split the region in monotone parts:
/// it was created as `splice( anchor1, edge ); splice( anchor2, edge.sym() )`, so it connects
/// org( anchor1 ) with org( anchor2 ) exactly like makeNewEdge( topology, anchor1, anchor2 ) does
struct MonotoneChord
{
    EdgeId anchor1, anchor2, edge;
};

struct SweepLineParams
{
    /// if not set - adds new vertices at intersection points
    /// otherwise aborts
    bool abortWhenIntersect{ false };

    WindingMode windingMode{ WindingMode::NonZero };

    /// if set do not do real triangulation, just marks inside faces as present
    bool needOutline{ false };

    /// one can disable merge for identical vertices, merge is useful on symbol contours
    bool allowMerge{ true };

    /// if set, the loops of 2 edges (a slit: one edge taken both ways) are swept too, otherwise skipped; shorter loops are always skipped
    bool allowTwoEdgeLoops{ false };

    /// if set, the run fails where the predicates sort the edges of the loops around a vertex not as the input mesh does,
    /// since the result would go in the wrong places of the mesh
    bool sameRings{ false };

    /// optional out per-face winding numbers
    Vector<int, FaceId>* outFaceWinding{ nullptr };

    /// optional map of patch topology edges->input topology edges
    WholeEdgeMap* outPatchMap{ nullptr };

    /// optional output: the chords makeMonotone() adds, in creation order. Because makeEdge() only
    /// appends and injectIntersections() maps the parts of the edges it splits in outPatchMap too,
    /// chord k is the undirected edge outPatchMap->size() + k if outPatchMap is set
    Vector<MonotoneChord>* outChords{ nullptr };
};

class SweepLineQueue
{
public:
    struct Cache; // all the buffers reused between runs, defined below

    // constructor makes initial mesh which simply contain input contours as edges
    SweepLineQueue( Cache& cache, SweepLinePredicates predicates, const Vector<int>& contourSizes, const SweepLineParams& params );

    SweepLineQueue( Cache& cache, const MeshTopology& inTp, SweepLinePredicates predicates, const EdgeLoops& holes, const SweepLineParams& params );

    // makes initial mesh with one edge per segment between the points of the predicates, see initMeshBySegments_
    SweepLineQueue( Cache& cache, SweepLinePredicates predicates, const Vector<TwoVertIds>& segments, const SweepLineParams& params );

    size_t vertSize() const { return tp_.vertSize(); }
    std::optional<Mesh> run( IntersectionsMap* interMap = nullptr );
    // same as run(), but the resulting connectivity stays inside the cache (returned pointer valid
    // until the next run on the same cache), and no vertex coordinates are moved to the caller
    MeshTopology* runTopology( IntersectionsMap* interMap = nullptr );

    bool findIntersections();
    void injectIntersections( IntersectionsMap* interMap );
    bool makeMonotone();
    void triangulate();
private:
    // whether the predicates failed, see SweepLinePredicates::failed
    bool predicatesFailed_() const { return predicates_.failed && predicates_.failed(); }

    // clears the cached buffers of the previous run, keeping their capacity
    void resetCache_();

    SweepLinePredicates predicates_;

    SweepLineParams params_;

// INITIALIZATION CLASS BLOCK
    // make base mesh only containing input contours as edge loops
    void initMeshByContours_( const Vector<int>& contourSizes );
    void initMeshByLoops_( const MeshTopology& inTp, const EdgeLoops& loops );
    // vertex v is point v of the predicates, and the edges of every vertex are in angle order, as the sweep needs them;
    // a segment with one point at both ends or already added is skipped
    void initMeshBySegments_( const Vector<TwoVertIds>& segments );
    // two different loop edges join the same two vertices: coincident segments the sweep cannot order, so the run fails
    bool multipleEdge_{ false };
    // the predicates sort the edges of the loops around some vertex not as the input mesh does
    bool differentRing_{ false };
    // merge same points on base mesh
    void mergeSamePoints_();
    void mergeSinglePare_( VertId unique, VertId same );
    // during the merge: the traversals of the contours along the even half-edge of ue, folded into its winding modifier (unset: one)
    int mergedTraversals_( UndirectedEdgeId ue ) const
        { return ue < windingInfo_.size() && windingInfo_[ue].windingModifier != INT_MAX ? windingInfo_[ue].windingModifier : 1; }

    // merging same vertices can make multiple edges, so clear it and update winding modifiers for merged edges
    void removeMultipleAfterMerge_();

    enum Stage
    {
        Init, // start stage of class
        Intersections, // stage of finding and injecting intersections
        Monotonation, // stage of separating monotone polygons and filling winding numbers
        Triangulation // stage of triangulation of monotone blocks
    } stage_{ Init };

// MONOTONATION and TRIANGULATION CLASS BLOCK
    struct EdgeWindingInfo
    {
        bool rightGoing{ false };
        int windingModifier{ INT_MAX }; // modifier for merged edges (they can direct differently so we need to precalculate winding modifier)
        int winding{ INT_MAX };
        bool inside( WindingMode mode ) const
        {
            if ( winding == INT_MAX )
                return false;
            if ( mode == WindingMode::NonZero )
                return winding != 0;
            else if ( mode == WindingMode::Positive )
                return winding > 0;
            else if ( mode == WindingMode::Negative )
                return winding < 0;
            return false;
        }

        EdgeWindingInfo() {} // Make `Vector` notice register the default constructor. :/
    };
    void calculateWinding_();

    void triangulateMonotoneBlock_( EdgeId holeEdgeId );

// INTERSECTION CLASS BLOCK
    struct Intersection
    {
        EdgeId lower;
        EdgeId upper;
        VertId vId;
    };

    void setupStartVertices_();
    // index of next `startVerts`
    int startVertIndex_{ 0 };
    // index of next `sortedVerts`
    int sortedVertIndex_{ 0 };

    struct SweepEdgeInfo
    {
        EdgeId edgeId;
        union Info
        {
            VertId interVertId{}; // without {} here, GCC produces wrong code: https://stackoverflow.com/q/68881411/7325599
            EdgeId loneEdgeId;
        };
        Info lowerInfo;
        Info upperInfo;
    };
    enum class EventType
    {
        Start, // item from `startVerts_`
        Destination, // one of the `activeSweepEdges_` destination vertices
        Intersection // intersection of two edges from `activeSweepEdges_`
    };
    struct Event
    {
        // type of event
        EventType type{ EventType::Start };
        // EventType::Start - position to inject start edges
        // EventType::Destination - id of lowest edge (with this destenation) in `activeSweepEdges_`
        // EventType::Intersection - id of lowest edge (with this intersection) in `activeSweepEdges_`
        int index{ -1 }; // -1 means that we finished queue
        // return true if event is valid
        operator bool() const { return index != -1; }
    };
    // get next queue element
    Event getNext_();

    void invalidateIntersection_( int indexLower );
    bool isIntersectionValid_( int indexLower );

    int findStartIndex_();
    void updateStartRightGoingCache_();
    void processStartEvent_( int index );
    void processDestenationEvent_( int index );
    // adds one monotonation chord org( anchor1 ) -> org( anchor2 ) with the parity of refEdge (which
    // also sources its winding), records it for outChords, and returns the created edge
    EdgeId addChord_( EdgeId anchor1, EdgeId anchor2, EdgeId refEdge );
    void processIntersectionEvent_( int index );

    struct IntersectionInfo
    {
        VertId vId;
        bool processed{ false };
        operator bool() const { return vId.valid(); }
    };
    using IntersectionMap = HashMap<EdgePair, IntersectionInfo>;
    void checkIntersection_( int index, bool lower );
    void checkIntersection_( int indexLower );
    // an intersection was found while params_.abortWhenIntersect, so the run fails
    bool intersectionFound_{ false };

public:
    // all the buffers the sweep-line triangulation reuses between runs sharing the cache;
    // the only implementation of ISweepLineCache
    struct Cache final : public ISweepLineCache
    {
        MeshTopology tp;
        VertCoords pointsCache; // scratch positions of tp's vertices for the Delone flips in triangulate()
        // the projected points of the predicates built for the runs on this cache; they hold a plain
        // pointer to it, which is enough because a run's predicates never outlive the cache
        SweepPoints pts2Buffer;
        Vector<EdgeWindingInfo, UndirectedEdgeId> windingInfo;
        Vector<int> reflexChainCache;
        Vector<Intersection> intersections;
        // scratch bitset of setupStartVertices_()
        VertBitSet startVerticesCache;
        // sorted vertices with no left-going edges
        Vector<VertId> startVerts;
        Vector<EdgeId> startVertLowestRight;
        // sorted vertices
        Vector<VertId> sortedVerts;
        Vector<VertId> sameXRun; // scratch of mergeSamePoints_(): the vertices of one x
        // edges that are intersected by sweep line ordered by position
        Vector<SweepEdgeInfo> activeSweepEdges;
        // ordered events after intersection stage
        Vector<Event> events;
        Vector<SweepEdgeInfo> rightGoingCache;
        Vector<EdgeId> findClosestCache;
        IntersectionMap intersectionsMap; // needed to prevent recreation of same vertices multiple times
        // scratch maps of initMeshByLoops_()
        UndirectedEdgeHashMap in2p;
        WholeEdgeMap p2inCache;
        Vector<int> contourSizes; // vertex count of every input contour
        Vector<EdgeId, UndirectedEdgeId> oldToFirstNewEdgeMap; // scratch of injectIntersections()
        EdgeLoop monotoneBlockLoop; // scratch boundary loop of triangulateMonotoneBlock_()
        DeloneFlipsCache deloneCache; // candidate sets of the Delone flips in triangulate()
    };

private:
    // the buffers of the cache this run works on; every algorithm below reads them by these names,
    // so what a run owns and what the cache keeps stays visible in one place
    Cache& cache_;
    MeshTopology& tp_ = cache_.tp;
    VertCoords& pointsCache_ = cache_.pointsCache;
    Vector<EdgeWindingInfo, UndirectedEdgeId>& windingInfo_ = cache_.windingInfo;
    Vector<int>& reflexChainCache_ = cache_.reflexChainCache;
    Vector<Intersection>& intersections_ = cache_.intersections;
    VertBitSet& startVerticesCache_ = cache_.startVerticesCache;
    Vector<VertId>& startVerts_ = cache_.startVerts;
    Vector<EdgeId>& startVertLowestRight_ = cache_.startVertLowestRight;
    Vector<VertId>& sortedVerts_ = cache_.sortedVerts;
    Vector<VertId>& sameXRun_ = cache_.sameXRun;
    Vector<SweepEdgeInfo>& activeSweepEdges_ = cache_.activeSweepEdges;
    Vector<Event>& events_ = cache_.events;
    Vector<SweepEdgeInfo>& rightGoingCache_ = cache_.rightGoingCache;
    Vector<EdgeId>& findClosestCache_ = cache_.findClosestCache;
    IntersectionMap& intersectionsMap_ = cache_.intersectionsMap;
    UndirectedEdgeHashMap& in2p_ = cache_.in2p;
    WholeEdgeMap& p2inCache_ = cache_.p2inCache;
    Vector<EdgeId, UndirectedEdgeId>& oldToFirstNewEdgeMap_ = cache_.oldToFirstNewEdgeMap;
    EdgeLoop& monotoneBlockLoop_ = cache_.monotoneBlockLoop;
    DeloneFlipsCache& deloneCache_ = cache_.deloneCache;
};

ISweepLineCache::~ISweepLineCache() = default;

std::unique_ptr<ISweepLineCache> makeSweepLineCache()
{
    return std::make_unique<SweepLineQueue::Cache>();
}

SweepLineQueue::SweepLineQueue( Cache& cache, SweepLinePredicates predicates, const Vector<int>& contourSizes, const SweepLineParams& params ) :
    predicates_{ std::move( predicates ) },
    params_{ params },
    cache_( cache )
{
    resetCache_();
    initMeshByContours_( contourSizes );
    mergeSamePoints_();
    setupStartVertices_();
}

SweepLineQueue::SweepLineQueue( Cache& cache, const MeshTopology& inTp, SweepLinePredicates predicates, const EdgeLoops& holes, const SweepLineParams& params ) :
    predicates_{ std::move( predicates ) },
    params_{ params },
    cache_( cache )
{
    resetCache_();
    initMeshByLoops_( inTp, holes );
    if ( !multipleEdge_ )
        setupStartVertices_();
}

SweepLineQueue::SweepLineQueue( Cache& cache, SweepLinePredicates predicates, const Vector<TwoVertIds>& segments, const SweepLineParams& params ) :
    predicates_{ std::move( predicates ) },
    params_{ params },
    cache_( cache )
{
    resetCache_();
    initMeshBySegments_( segments );
    mergeSamePoints_();
    setupStartVertices_();
}

void SweepLineQueue::resetCache_()
{
    tp_.clear(); // empty husk if the previous run() moved it out, filled if runTopology() kept it
    windingInfo_.clear(); // stale winding modifiers would leak into this run through resize()
    intersections_.clear();
    intersectionsMap_.clear(); // keyed by the previous run's edge ids
    startVerts_.clear();
    startVertLowestRight_.clear();
    sortedVerts_.clear();
    activeSweepEdges_.clear();
    events_.clear();
    in2p_.clear(); // keyed by the previous run's input mesh edges
    p2inCache_.clear();
}

std::optional<MR::Mesh> SweepLineQueue::run( IntersectionsMap* interMap )
{
    if ( !runTopology( interMap ) )
        return {};
    // materialize the result, donating the cached buffers to it
    Mesh mesh;
    mesh.topology = std::move( tp_ );
    mesh.points = std::move( pointsCache_ );
    return mesh;
}

MeshTopology* SweepLineQueue::runTopology( IntersectionsMap* interMap )
{
    if ( !findIntersections() )
        return nullptr;
    injectIntersections( interMap );
    if ( !makeMonotone() )
        return nullptr;
    triangulate();
    return &tp_;
}

bool SweepLineQueue::findIntersections()
{
    if ( multipleEdge_ || ( params_.sameRings && differentRing_ ) || predicatesFailed_() )
        return false;
    stage_ = Stage::Intersections;
    events_.clear();
    events_.reserve( tp_.numValidVerts() * 2 );
    while ( auto event = getNext_() )
    {
        if ( event.type == EventType::Start )
            processStartEvent_( event.index );
        else if ( event.type == EventType::Destination )
            processDestenationEvent_( event.index );
        else if ( event.type == EventType::Intersection )
            processIntersectionEvent_( event.index );
        if ( intersectionFound_ || predicatesFailed_() )
            return false;
        events_.push_back( event );
    }
    return true;
}

void SweepLineQueue::injectIntersections( IntersectionsMap* interMap )
{
    if ( interMap )
        interMap->map.resize( intersections_.size() );

    windingInfo_.resize( windingInfo_.size() + intersections_.size() * 2 );
    auto& oldToFirstNewEdgeMap = oldToFirstNewEdgeMap_;
    oldToFirstNewEdgeMap.clear(); // keeping capacity; resize() below fills the fresh part with invalid edges
    oldToFirstNewEdgeMap.resize( tp_.undirectedEdgeSize() );

    if ( interMap )
    {
        // create mapping if needed
        for ( const auto& inter : intersections_ )
        {
            auto ind = size_t( inter.vId ) - interMap->shift;
            assert( ind < interMap->map.size() );
            auto& mapVal = interMap->map[ind];
            mapVal.lOrg = tp_.org( inter.lower );
            mapVal.lDest = tp_.dest( inter.lower );
            mapVal.uOrg = tp_.org( inter.upper );
            mapVal.uDest = tp_.dest( inter.upper );

            auto iP = predicates_.point( tp_, inter.vId );
            auto lO = predicates_.point( tp_, mapVal.lOrg );
            auto lD = predicates_.point( tp_, mapVal.lDest );
            auto uO = predicates_.point( tp_, mapVal.uOrg );
            auto uD = predicates_.point( tp_, mapVal.uDest );
            auto lVec = ( lD - lO );
            auto uVec = ( uD - uO );
            auto lVecLSq = lVec.lengthSq();
            auto uVecLSq = uVec.lengthSq();
            if ( lVecLSq == 0.0f )
                mapVal.lRatio = 0.0f;
            else
                mapVal.lRatio = std::clamp( dot( iP - lO, lD - lO ) / lVecLSq, 0.0f, 1.0f );

            if ( uVecLSq == 0.0f )
                mapVal.uRatio = 0.0f;
            else
                mapVal.uRatio = std::clamp( dot( iP - uO, uD - uO ) / uVecLSq, 0.0f, 1.0f );
        }
    }

    for ( const auto& inter : intersections_ )
    {
        // split edges
        // set new edge ids to the left and save old to the right
        // because of intersections order

        // prev lower
        auto pl = tp_.prev( inter.lower );
        // lower left
        auto ll = tp_.makeEdge();
        if ( inter.lower.odd() )
            ll = ll.sym(); // oddity should stay the same (for winding number)
        if ( pl != inter.lower )
        {
            tp_.splice( pl, inter.lower );
            tp_.splice( pl, ll );
        }
        else
        {
            auto v = tp_.org( inter.lower );
            tp_.setOrg( inter.lower, VertId() );
            tp_.setOrg( ll, v );
        }
        tp_.splice( inter.lower, ll.sym() );

        // prev upper
        auto pu = tp_.prev( inter.upper );
        // upper left
        auto ul = tp_.makeEdge();
        if ( inter.upper.odd() )
            ul = ul.sym(); // oddity should stay the same (for winding number)

        if ( pu != inter.upper )
        {
            tp_.splice( pu, inter.upper );
            tp_.splice( pu, ul );
        }
        else
        {
            auto v = tp_.org( inter.upper );
            tp_.setOrg( inter.upper, VertId() );
            tp_.setOrg( ul, v );
        }
        tp_.splice( inter.lower, ul.sym() );
        tp_.splice( ll.sym(), inter.upper );

        tp_.setOrg( inter.upper, inter.vId );

        // winding modifiers of new parts should be same as old parts
        windingInfo_[ll.undirected()].windingModifier = windingInfo_[inter.lower.undirected()].windingModifier;
        windingInfo_[ul.undirected()].windingModifier = windingInfo_[inter.upper.undirected()].windingModifier;
        // the new parts copy the same input edges in the same directions (as the oddity above)
        if ( auto* p2in = params_.outPatchMap )
        {
            const EdgeId inL = ( *p2in )[inter.lower.undirected()], inU = ( *p2in )[inter.upper.undirected()];
            p2in->autoResizeSet( ll.undirected(), inL );
            p2in->autoResizeSet( ul.undirected(), inU );
        }

        auto& otfnL = oldToFirstNewEdgeMap[inter.lower.undirected()];
        if ( !otfnL )
            otfnL = ll;
        auto& otfnU = oldToFirstNewEdgeMap[inter.upper.undirected()];
        if ( !otfnU )
            otfnU = ul;
    }
    for ( auto& e : startVertLowestRight_ )
        if ( auto newE = oldToFirstNewEdgeMap[e.undirected()] )
            e = newE;
}

bool SweepLineQueue::makeMonotone()
{
    stage_ = Stage::Monotonation;
    startVertIndex_ = 0;
    sortedVertIndex_ = 0;
    for ( auto event : events_ )
    {
        if ( event.type == EventType::Start )
            processStartEvent_( event.index );
        else
            processDestenationEvent_( event.index );
        calculateWinding_();
        if ( predicatesFailed_() )
            return false;
    }
    return true;
}

void SweepLineQueue::triangulate()
{
    stage_ = Stage::Triangulation;
    if ( !params_.needOutline )
        reflexChainCache_.reserve( 256 ); // reserve once to have less allocations later
    for ( auto e : undirectedEdges( tp_ ) )
    {
        if ( e >= windingInfo_.size() )
            continue;
        const auto& windInfo = windingInfo_[e];
        if ( !windInfo.inside( params_.windingMode ) )
            continue;
        auto dirE = EdgeId( e << 1 );
        if ( !windInfo.rightGoing )
            dirE = dirE.sym();
        if ( tp_.left( dirE ) )
            continue;

        const auto firstBlockFace = FaceId( tp_.faceSize() );
        if ( !params_.needOutline )
            triangulateMonotoneBlock_( dirE ); // triangulate
        else
            tp_.setLeft( dirE, tp_.addFaceId() ); // mark present
        if ( params_.outFaceWinding ) // all faces of one monotone block are in the region with same winding number
            params_.outFaceWinding->autoResizeSet( firstBlockFace, tp_.faceSize() - firstBlockFace, windInfo.winding );
    }
    pointsCache_.resize( tp_.vertSize() );
    BitSetParallelFor( tp_.getValidVerts(), [&] ( VertId v )
    {
        pointsCache_[v] = predicates_.point( tp_, v );
    } );
    // Delone flips could cross a contour edge between two inside regions and smear the face winding map
    if ( !params_.needOutline && !params_.outFaceWinding )
        makeDeloneEdgeFlips( tp_, pointsCache_, { .cache = &deloneCache_ }, 300 );
}

void SweepLineQueue::setupStartVertices_()
{
    auto& startVertices = startVerticesCache_;
    startVertices.clear();
    startVertices.resize( tp_.vertSize() );
    BitSetParallelFor( tp_.getValidVerts(), [&] ( VertId v )
    {
        bool startVert = true;
        for ( auto e : orgRing( tp_, v ) )
        {
            if ( predicates_.less( tp_.dest( e ), v ) )
            {
                startVert = false;
                break;
            }
        }
        if ( startVert )
            startVertices.set( v );
    } );
    // all vertices are sorted already
    startVerts_.reserve( startVertices.count() );
    for ( auto v : sortedVerts_ )
        if ( startVertices.test( v ) )
            startVerts_.push_back( v );
    startVertLowestRight_.resize( startVerts_.size() );
}

SweepLineQueue::Event SweepLineQueue::getNext_()
{
    Event outEvent;
    int minInterIndex = -1;

    VertId nextVertId;
    for ( ; sortedVertIndex_ < sortedVerts_.size();)
    {
        nextVertId = sortedVerts_[sortedVertIndex_];
        if ( tp_.hasVert( nextVertId ) )
            break;
        else
        {
            ++sortedVertIndex_;
            nextVertId = {};
        }
    }

    if ( !nextVertId )
        return outEvent;

    VertId minInter;
    VertId minDestId;
    for ( int i = 0; i < activeSweepEdges_.size(); ++i )
    {
        const auto& activeSweep = activeSweepEdges_[i];
        VertId destId = tp_.dest( activeSweep.edgeId );
        if ( !minDestId && destId == nextVertId )
        {
            minDestId = destId; // we need first
            outEvent.type = EventType::Destination;
            outEvent.index = i;
        }
        if ( stage_ != Stage::Intersections || !activeSweep.upperInfo.interVertId )
            continue;
        if ( !minInter || predicates_.less( activeSweep.upperInfo.interVertId, minInter ) )
        {
            minInter = activeSweep.upperInfo.interVertId;
            minInterIndex = i;
        }
    }

    if ( minInter )
    {
        if ( tp_.dest( activeSweepEdges_[minInterIndex].edgeId ) == nextVertId ||
            tp_.dest( activeSweepEdges_[minInterIndex + 1].edgeId ) == nextVertId ||
            predicates_.less( minInter, nextVertId ) )
        {
            outEvent.type = EventType::Intersection;
            outEvent.index = minInterIndex;
            nextVertId = {};
        }
    }

    if ( startVertIndex_ < startVerts_.size() )
    {
        if ( nextVertId == startVerts_[startVertIndex_] )
        {
            outEvent.type = EventType::Start;
            outEvent.index = findStartIndex_();
        }
    }

    return outEvent;
}

void SweepLineQueue::invalidateIntersection_( int indexLower )
{
    if ( indexLower >= 0 && indexLower < activeSweepEdges_.size() )
        activeSweepEdges_[indexLower].upperInfo.interVertId = {};
    if ( indexLower + 1 >= 0 && indexLower + 1 < activeSweepEdges_.size() )
        activeSweepEdges_[indexLower + 1].lowerInfo.interVertId = {};
}

bool SweepLineQueue::isIntersectionValid_( int indexLower )
{
    if ( indexLower < 0 || indexLower + 1 >= activeSweepEdges_.size() )
        return false;
    if ( !activeSweepEdges_[indexLower].upperInfo.interVertId )
        return false;
    return activeSweepEdges_[indexLower].upperInfo.interVertId == activeSweepEdges_[indexLower + 1].lowerInfo.interVertId;
}

int SweepLineQueue::findStartIndex_()
{
    int activeVPosition{ INT_MAX };// index of first edge, under activeV (INT_MAX - all edges are lower, -1 - all edges are upper)
    const VertId activeV = startVerts_[startVertIndex_];
    for ( int i = 0; i < activeSweepEdges_.size(); ++i )
    {
        const VertId org = tp_.org( activeSweepEdges_[i].edgeId );
        const VertId dest = tp_.dest( activeSweepEdges_[i].edgeId );

        if ( activeVPosition == INT_MAX && predicates_.ccw( org, activeV, dest ) )
            activeVPosition = i - 1;
    }

    return activeVPosition == INT_MAX ? int( activeSweepEdges_.size() ) : activeVPosition + 1;
}

void SweepLineQueue::updateStartRightGoingCache_()
{
    rightGoingCache_.clear();
    if ( stage_ == Stage::Intersections )
    {
        findClosestCache_.clear();
        findClosestCache_.emplace_back( EdgeId{} );
    }
    for ( auto e : orgRing( tp_, startVerts_[startVertIndex_] ) )
    {
        rightGoingCache_.emplace_back( SweepEdgeInfo{ .edgeId = e } );
        if ( stage_ == Stage::Intersections )
            findClosestCache_.push_back( e );
    }

    int pos = -1;
    if ( stage_ == Stage::Intersections )
    {
        pos = findClosestToFront( tp_, predicates_, findClosestCache_, true ) - 1;
        assert( pos > -1 );
        startVertLowestRight_[startVertIndex_] = rightGoingCache_[pos].edgeId;
    }
    else
    {
        for ( int i = 0; i < rightGoingCache_.size(); ++i )
        {
            if ( rightGoingCache_[i].edgeId != startVertLowestRight_[startVertIndex_] )
                continue;
            pos = i;
            break;
        }
        assert( pos > -1 );
    }

    std::rotate( rightGoingCache_.begin(), rightGoingCache_.begin() + pos, rightGoingCache_.end() );
}

EdgeId SweepLineQueue::addChord_( EdgeId anchor1, EdgeId anchor2, EdgeId refEdge )
{
    auto newEdge = tp_.makeEdge();
    if ( refEdge.odd() )
        newEdge = newEdge.sym();
    tp_.splice( anchor1, newEdge );
    tp_.splice( anchor2, newEdge.sym() );
    if ( params_.outChords )
        params_.outChords->push_back( { anchor1, anchor2, newEdge } );
    windingInfo_.autoResizeSet( newEdge.undirected(), windingInfo_[refEdge.undirected()] );
    return newEdge;
}

void SweepLineQueue::processStartEvent_( int index )
{
    updateStartRightGoingCache_();

    if ( stage_ == Stage::Intersections )
    {
        invalidateIntersection_( index - 1 );
    }

    if ( stage_ == Stage::Monotonation && index > 0 && index < activeSweepEdges_.size() &&
        windingInfo_[activeSweepEdges_[index - 1].edgeId.undirected()].inside( params_.windingMode ) )
    {
        // find helper:
        // id of rightmost left vertex (it's lower edge) closest to active vertex
        // close to `helper` described here : https://www.cs.umd.edu/class/spring2020/cmsc754/Lects/lect05-triangulate.pdf
        EdgeId helperId;
        auto& lowerLone = activeSweepEdges_[index - 1].upperInfo.loneEdgeId;
        auto& upperLone = activeSweepEdges_[index].lowerInfo.loneEdgeId;
        assert( lowerLone == upperLone );
        if ( lowerLone )
        {
            helperId = lowerLone;
            lowerLone = upperLone = {};
        }
        else
        {
            auto lowerOrg = tp_.org( activeSweepEdges_[index - 1].edgeId );
            auto upperOrg = tp_.org( activeSweepEdges_[index].edgeId );
            if ( predicates_.less( lowerOrg, upperOrg ) )
                helperId = tp_.prev( activeSweepEdges_[index].edgeId );
            else
                helperId = activeSweepEdges_[index - 1].edgeId;
        }
        assert( helperId );

        addChord_( helperId, rightGoingCache_.back().edgeId, activeSweepEdges_[index - 1].edgeId );
    }

    activeSweepEdges_.insert( activeSweepEdges_.begin() + index, rightGoingCache_.begin(), rightGoingCache_.end() );

    if ( stage_ == Stage::Intersections )
    {
        checkIntersection_( index, true );
        checkIntersection_( index + int( rightGoingCache_.size() ) - 1, false );
    }

    ++startVertIndex_;
    ++sortedVertIndex_;
}

void SweepLineQueue::processDestenationEvent_( int index )
{
    int minIndex = index;
    int maxIndex = index;
    for ( int i = minIndex + 1; i < activeSweepEdges_.size(); ++i )
    {
        if ( tp_.dest( activeSweepEdges_[index].edgeId ) != tp_.dest( activeSweepEdges_[i].edgeId ) )
            break;
        maxIndex = i;
    }
    rightGoingCache_.clear();
    for ( auto e : orgRing0( tp_, activeSweepEdges_[minIndex].edgeId.sym() ) )
    {
        if ( e == activeSweepEdges_[maxIndex].edgeId.sym() )
            break;
        rightGoingCache_.emplace_back( SweepEdgeInfo{ .edgeId = e } );
    }
    int numLeft = maxIndex - minIndex + 1;
    int numRight = int( rightGoingCache_.size() );
    EdgeId lowestLeft = activeSweepEdges_[minIndex].edgeId;
    if ( stage_ == Stage::Monotonation )
    {
        // connect with prev lone if needed
        for ( int i = std::max( 0, minIndex - 1 ); i < std::min( maxIndex + 1, int( activeSweepEdges_.size() ) - 1 ); ++i )
        {
            auto& lowerLone = activeSweepEdges_[i].upperInfo.loneEdgeId;
            auto& upperLone = activeSweepEdges_[i + 1].lowerInfo.loneEdgeId;
            assert( lowerLone == upperLone );
            if ( !lowerLone )
                continue;

            EdgeId connectorEdgeId;
            if ( i < maxIndex )
                connectorEdgeId = activeSweepEdges_[i + 1].edgeId.sym();
            else
                connectorEdgeId = tp_.prev( activeSweepEdges_[i].edgeId.sym() );

            const EdgeId newEdge = addChord_( lowerLone, connectorEdgeId, activeSweepEdges_[i].edgeId );

            lowerLone = upperLone = {};

            if ( i == minIndex - 1 )
                lowestLeft = newEdge;
        }
    }
    if ( numRight == 0 )
    {
        if ( stage_ == Stage::Monotonation && minIndex > 0 && maxIndex + 1 < activeSweepEdges_.size() &&
            windingInfo_[activeSweepEdges_[minIndex - 1].edgeId.undirected()].inside( params_.windingMode ) )
        {
            activeSweepEdges_[minIndex - 1].upperInfo.loneEdgeId = lowestLeft.sym();
            activeSweepEdges_[maxIndex + 1].lowerInfo.loneEdgeId = lowestLeft.sym();
        }
        activeSweepEdges_.erase( activeSweepEdges_.begin() + minIndex, activeSweepEdges_.begin() + maxIndex + 1 );
        if ( stage_ == Stage::Intersections )
        {
            checkIntersection_( minIndex - 1, false );
        }
    }
    else
    {
        for ( int i = minIndex; i < minIndex + std::min( numLeft, numRight ); ++i )
        {
            assert( i < activeSweepEdges_.size() );
            activeSweepEdges_[i] = rightGoingCache_[i - minIndex];
        }
        if ( numLeft > numRight )
            activeSweepEdges_.erase( activeSweepEdges_.begin() + minIndex + numRight, activeSweepEdges_.begin() + maxIndex + 1 );
        else if ( numLeft < numRight )
            activeSweepEdges_.insert( activeSweepEdges_.begin() + maxIndex + 1, rightGoingCache_.begin() + numLeft, rightGoingCache_.end() );

        if ( stage_ == Stage::Intersections )
        {
            checkIntersection_( minIndex + numRight, true );
            checkIntersection_( minIndex - 1, false );
        }
    }
    ++sortedVertIndex_;
}

void SweepLineQueue::processIntersectionEvent_( int index )
{
    bool isValid = isIntersectionValid_( index );
    if ( isValid )
    {
        intersections_.emplace_back( Intersection{
            .lower = activeSweepEdges_[index].edgeId,
            .upper = activeSweepEdges_[index + 1].edgeId } );
    }
    invalidateIntersection_( index );
    if ( !isValid )
        return;

    auto minEdgeId = std::min( activeSweepEdges_[index].edgeId, activeSweepEdges_[index + 1].edgeId );
    auto maxEdgeId = std::max( activeSweepEdges_[index].edgeId, activeSweepEdges_[index + 1].edgeId );

    auto& interInfo = intersectionsMap_.at( { minEdgeId,maxEdgeId } );
    assert( !interInfo.processed );
    interInfo.processed = true;
    intersections_.back().vId = interInfo.vId;

    invalidateIntersection_( index - 1 );
    invalidateIntersection_( index + 1 );

    std::swap( activeSweepEdges_[index], activeSweepEdges_[index + 1] );

    checkIntersection_( index, true );
    checkIntersection_( index + 1, false );
}

void SweepLineQueue::checkIntersection_( int index, bool lower )
{
    if ( index < 0 || index >= activeSweepEdges_.size() )
        return;
    if ( lower && index == 0 )
        return;
    if ( !lower && index + 1 == activeSweepEdges_.size() )
        return;
    if ( lower && index >= 1 )
        return checkIntersection_( index - 1 );
    if ( !lower && index + 1 < activeSweepEdges_.size() )
        return checkIntersection_( index );
}

// whether segments (aOrg,aDest) and (bOrg,bDest) properly intersect, which they do iff each separates the endpoints of the other;
// equivalent of MR::doSegmentSegmentIntersect on the ccw of the predicates (cIsLeftFromAB is unused here);
// inlined, since the sweep asks it about every two neighboring active edges
template <typename Preds>
static MR_FORCE_INLINE bool doSegmentsCross( const Preds& preds, VertId aOrg, VertId aDest, VertId bOrg, VertId bDest )
{
    const bool abc = preds.ccw( aOrg, aDest, bOrg );
    const bool abd = preds.ccw( aOrg, aDest, bDest );
    if ( abc == abd )
        return false; // segment (bOrg,bDest) is on one side of line (aOrg,aDest)
    const bool cda = preds.ccw( bOrg, bDest, aOrg );
    const bool cdb = preds.ccw( bOrg, bDest, aDest );
    return cda != cdb; // equal => segment (aOrg,aDest) is on one side of line (bOrg,bDest)
}

void SweepLineQueue::checkIntersection_( int i )
{
    assert( i >= 0 && i + 1 < activeSweepEdges_.size() );

    const VertId org1 = tp_.org( activeSweepEdges_[i].edgeId );
    const VertId dest1 = tp_.dest( activeSweepEdges_[i].edgeId );
    const VertId org2 = tp_.org( activeSweepEdges_[i + 1].edgeId );
    const VertId dest2 = tp_.dest( activeSweepEdges_[i + 1].edgeId );
    bool canIntersect = org1 != org2 && dest1 != dest2;
    if ( !canIntersect || !org1 || !org2 || !dest1 || !dest2 )
        return;

    if ( !doSegmentsCross( predicates_, org1, dest1, org2, dest2 ) )
        return;
    if ( params_.abortWhenIntersect )
    {
        intersectionFound_ = true; // the run fails, so the point of the intersection is not needed
        return;
    }

    auto minEdgeId = std::min( activeSweepEdges_[i].edgeId, activeSweepEdges_[i + 1].edgeId );
    auto maxEdgeId = std::max( activeSweepEdges_[i].edgeId, activeSweepEdges_[i + 1].edgeId );
    auto& interInfo = intersectionsMap_[{minEdgeId, maxEdgeId}];
    if ( !interInfo )
    {
        interInfo.vId = tp_.addVertId();
        predicates_.addIntersectionPoint( interInfo.vId, org1, dest1, org2, dest2 );
    }
    else if ( interInfo.processed )
        return;

    activeSweepEdges_[i].upperInfo.interVertId = interInfo.vId;
    activeSweepEdges_[i + 1].lowerInfo.interVertId = interInfo.vId;
}

void SweepLineQueue::initMeshByContours_( const Vector<int>& contourSizes )
{
    for ( int contourId = 0; contourId < int( contourSizes.size() ); ++contourId )
    {
        if ( contourSizes[contourId] > 3 )
        {
            for ( int pointId = 0; pointId + 1 < contourSizes[contourId]; ++pointId )
            {
                VertId v = tp_.addVertId();
                predicates_.addInputPoint( v, contourId, pointId );
            }
        }
    }

    int firstVert = 0;
    for ( int contSize : contourSizes )
    {
        if ( contSize <= 3 )
            continue;

        int size = contSize - 1;

        for ( int i = 0; i < size; ++i )
        {
            auto newEdgeId = tp_.makeEdge();
            tp_.setOrg( newEdgeId, VertId( firstVert + i ) );
        }
        const auto& edgePerVert = tp_.edgePerVertex();
        for ( int i = 0; i < size; ++i )
            tp_.splice( edgePerVert[VertId( firstVert + i )], edgePerVert[VertId( firstVert + ( ( i + int( size ) - 1 ) % size ) )].sym() );
        firstVert += size;
    }
}

void SweepLineQueue::initMeshByLoops_( const MeshTopology& inTp, const EdgeLoops& loops )
{
    auto& in2p = in2p_; // input mesh edge -> patch edge, cleared by resetCache_()
    WholeEdgeMap& p2in = params_.outPatchMap ? *params_.outPatchMap : p2inCache_;

    // upper bound: capacity hints only, actual sizes come from the built topology
    size_t numLoopEdges = 0;
    for ( const auto& loop : loops )
        if ( loop.size() >= 3 )
            numLoopEdges += loop.size();
    in2p.reserve( numLoopEdges );
    p2in.reserve( numLoopEdges );
    windingInfo_.reserve( numLoopEdges );
    tp_.vertReserve( numLoopEdges );
    tp_.edgeReserve( 2 * numLoopEdges );

    auto isSwept = [&] ( const EdgeLoop& loop ) { return loop.size() >= ( params_.allowTwoEdgeLoops ? 2 : 3 ); };
    Vector<VertId, VertId> inVerts; // with meshOrder: the mesh vertices of the loops, sorted
    if ( predicates_.meshOrder )
    {
        for ( const auto& loop : loops )
            if ( isSwept( loop ) )
                for ( EdgeId e : loop )
                    inVerts.push_back( inTp.org( e ) );
        std::sort( inVerts.begin(), inVerts.end() );
        inVerts.resize( std::unique( inVerts.begin(), inVerts.end() ) - inVerts.begin() );
        tp_.vertResize( inVerts.size() );
    }
    auto addVert = [&] ( VertId inV, int cId, int pId )
    {
        const VertId v = predicates_.meshOrder ? VertId( std::lower_bound( inVerts.begin(), inVerts.end(), inV ) - inVerts.begin() ) : tp_.addVertId();
        predicates_.addInputPoint( v, cId, pId );
        return v;
    };

    // a fresh dest vertex has exactly one mapped edge in its ring - the one just created - so the next
    // loop edge can skip the search below, unless it backtracks along the same undirected edge, which is
    // a re-traversal the dest search cannot see (orgRing0 skips the edge itself)
    EdgeId prevFreshPE;
    UndirectedEdgeId prevInUE;

    // the ring edge to splice lone edge `e` (directed from the shared vertex toward baseV) right after:
    // the one angularly closest to `e` clockwise. `n` maps the next edge of the input-mesh ring, so usually `e` is between it and its
    // ring predecessor; the mesh can have another order than the predicates (e.g. of edges along one line), then it is found in the
    // whole ring, so that the ring being built stays angularly sorted for the sweep
    auto findCCWPrev = [&] ( EdgeId e, EdgeId n, VertId baseV )->EdgeId
    {
        auto p = tp_.prev( n );
        if ( p == n )
            return n;
        findClosestCache_.clear();
        findClosestCache_.push_back( e );
        findClosestCache_.push_back( n );
        findClosestCache_.push_back( p );
        if ( findClosestCache_[findClosestToFront( tp_, predicates_, findClosestCache_, false, baseV )] == p )
            return p;
        differentRing_ = true;
        findClosestCache_.resize( 1 );
        for ( auto r : orgRing( tp_, n ) )
            findClosestCache_.push_back( r );
        return findClosestCache_[findClosestToFront( tp_, predicates_, findClosestCache_, false, baseV )];
    };

    auto addNewEdge = [&] ( EdgeId inE, int cId, int pId )
    {
        EdgeId newPE;
        EdgeId orgNextP, destNextP;
        VertId orgP, destP;
        if ( prevFreshPE && inE.undirected() != prevInUE )
        {
            // org is the previous edge's fresh dest: the carried edge is the only one to splice against
            newPE = tp_.makeEdge();
            orgP = tp_.org( prevFreshPE );
            tp_.splice( tp_.prev( prevFreshPE ), newPE );
        }
        else
        {
            EdgeId inFE;
            UndirectedEdgeId pFE;
            for ( auto ne : orgRing( inTp, inE ) )
            {
                auto it = in2p.find( ne.undirected() );
                if ( it == in2p.end() )
                    continue;
                inFE = ne;
                pFE = it->second;
                break;
            }
            if ( inFE == inE )
            {
                // this edge was already traversed: accumulate both traversals in the winding modifier,
                // seeding from the first one (a single traversal keeps the sentinel = default parity rule)
                const EdgeId pFirst( pFE ); // created along the first traversal
                auto& wind = windingInfo_.autoResizeAt( pFirst ).windingModifier;
                if ( wind == INT_MAX )
                    wind = predicates_.less( tp_.org( pFirst ), tp_.dest( pFirst ) ) ? 1 : -1;
                auto existingInE = p2in[pFE];
                const EdgeId pE = existingInE == inFE ? pFirst : pFirst.sym();
                predicates_.less( tp_.org( pE ), tp_.dest( pE ) ) ? ++wind : --wind;
            }
            else if ( inFE )
            {
                // another ring edge is added but not ours
                auto existingInE = p2in[pFE];
                orgNextP = existingInE == inFE ? EdgeId( pFE ) : EdgeId( pFE ).sym();
                newPE = tp_.makeEdge();
                orgP = tp_.org( orgNextP );
                // deffer splice untill we know dest point
            }
            else
            {
                // no ring edges at all
                orgP = addVert( inTp.org( inE ), cId, pId );
                newPE = tp_.makeEdge();
                tp_.setOrg( newPE, orgP );
            }
        }
        prevFreshPE = {};
        if ( newPE )
        {
            in2p[inE.undirected()] = newPE.undirected();
            p2in.autoResizeSet( newPE.undirected(), inE );
            EdgeId inSE;
            UndirectedEdgeId pSE;
            for ( auto de : orgRing0( inTp, inE.sym() ) )
            {
                auto it = in2p.find( de.undirected() );
                if ( it == in2p.end() )
                    continue;
                inSE = de;
                pSE = it->second;
                break;
            }
            if ( inSE )
            {
                auto existingInE = p2in[pSE];
                destNextP = existingInE == inSE ? EdgeId( pSE ) : EdgeId( pSE ).sym();
                destP = tp_.org( destNextP );
                // deffer splice untill we set org point
            }
            else
            {
                // `pId + 1` can never reach `size` because loops are closed and we will always be in previous "if" block
                destP = addVert( inTp.dest( inE ), cId, pId + 1 );
                tp_.setOrg( newPE.sym(), destP );
                prevFreshPE = newPE.sym();
                prevInUE = inE.undirected();
            }
            if ( destNextP )
            {
                // inE is not mapped yet, so a patch edge already joining these vertices copies another input edge
                for ( EdgeId pe : orgRing( tp_, destNextP ) )
                {
                    if ( tp_.dest( pe ) == orgP )
                    {
                        multipleEdge_ = true;
                        return;
                    }
                }
            }
            if ( orgNextP )
            {
                assert( destP );
                tp_.splice( findCCWPrev( newPE, orgNextP, destP ), newPE );
            }
            if ( destNextP )
            {
                assert( orgP );
                tp_.splice( findCCWPrev( newPE.sym(), destNextP, orgP ), newPE.sym() );
            }
        }
    };


    for ( int loopId = 0; loopId < int( loops.size() ); ++loopId )
    {
        const auto& loop = loops[loopId];
        if ( !isSwept( loop ) )
            continue;
        for ( int lId = 0; lId < loop.size() && !multipleEdge_; ++lId )
            addNewEdge( loop[lId], loopId, lId );
    }
    if ( multipleEdge_ )
        return; // not all vertices have points

    // the sweep indexes windingInfo_ by every edge; those without an explicit modifier keep the sentinel
    windingInfo_.resize( tp_.undirectedEdgeSize() );

    sortedVerts_.reserve( tp_.vertSize() );
    for ( int i = 0; i < tp_.vertSize(); ++i )
        sortedVerts_.emplace_back( VertId( i ) );
    tbb::parallel_sort( sortedVerts_.begin(), sortedVerts_.end(), [&] ( VertId l, VertId r )
    {
        return predicates_.less( l, r );
    } );
}

void SweepLineQueue::initMeshBySegments_( const Vector<TwoVertIds>& segments )
{
    for ( const auto& [a, b] : segments )
    {
        tp_.vertResize( size_t( std::max( a, b ) ) + 1 );
        bool skip = a == b;
        for ( auto e : orgRing( tp_, a ) )
            skip = skip || tp_.dest( e ) == b;
        if ( skip )
            continue;
        const auto e = tp_.makeEdge();
        // every end goes right after the edge of its ring closest to it clockwise
        for ( const auto& [x, v, to] : { std::tuple{ e, a, b }, std::tuple{ e.sym(), b, a } } )
        {
            findClosestCache_.assign( 1, x );
            for ( auto r : orgRing( tp_, v ) )
                findClosestCache_.push_back( r );
            if ( findClosestCache_.size() == 1 )
                tp_.setOrg( x, v );
            else
                tp_.splice( findClosestCache_[findClosestToFront( tp_, predicates_, findClosestCache_, false, to )], x );
        }
    }
}

void SweepLineQueue::mergeSamePoints_()
{
    sortedVerts_.reserve( tp_.vertSize() );
    for ( int i = 0; i < tp_.vertSize(); ++i )
        sortedVerts_.emplace_back( VertId( i ) );
    tbb::parallel_sort( sortedVerts_.begin(), sortedVerts_.end(), [&] ( VertId l, VertId r ) { return predicates_.less( l, r ); } );

    if ( !params_.allowMerge )
    {
        windingInfo_.resize( tp_.undirectedEdgeSize() );
        return;
    }

    // equal points have one x, but other points of that x can lie between them in the sweep order (x, then id):
    // order every run of one x by y, then by the sweep order, and merge each group of equal points into its first vertex
    for ( int begin = 0; begin < sortedVerts_.size(); )
    {
        int end = begin + 1;
        while ( end < sortedVerts_.size() && predicates_.sameX( sortedVerts_[begin], sortedVerts_[end] ) )
            ++end;
        if ( end - begin > 1 )
        {
            sameXRun_.assign( sortedVerts_.begin() + begin, sortedVerts_.begin() + end );
            std::sort( sameXRun_.begin(), sameXRun_.end(), [&] ( VertId l, VertId r )
            {
                return predicates_.lessY( l, r ) || ( !predicates_.lessY( r, l ) && predicates_.less( l, r ) );
            } );
            for ( int unique = 0, i = 1; i < sameXRun_.size(); ++i )
            {
                if ( predicates_.lessY( sameXRun_[unique], sameXRun_[i] ) )
                    unique = i;
                else
                    mergeSinglePare_( sameXRun_[unique], sameXRun_[i] );
            }
        }
        begin = end;
    }

    windingInfo_.resize( tp_.undirectedEdgeSize() );
    removeMultipleAfterMerge_();

    // the merges counted the traversals of folded edges along their even half-edges; the sweep adds the winding of an edge
    // by its direction in the sweep order, where ties of x are decided by ids, final only now
    for ( UndirectedEdgeId ue( 0 ); ue < windingInfo_.size(); ++ue )
    {
        auto& m = windingInfo_[ue].windingModifier;
        if ( m != INT_MAX && !tp_.isLoneEdge( ue ) && !predicates_.less( tp_.org( ue ), tp_.dest( ue ) ) )
            m = -m;
    }
}

void SweepLineQueue::mergeSinglePare_( VertId unique, VertId same )
{
    Vector<EdgeId> sameEdges;
    int sameToUniqueEdgeIndex{ -1 };
    int i = 0;
    for ( auto eSame : orgRing( tp_, same ) )
    {
        sameEdges.push_back( eSame );
        if ( tp_.dest( eSame ) == unique )
        {
            assert( sameToUniqueEdgeIndex == -1 );
            sameToUniqueEdgeIndex = i;
        }
        ++i;
    }

    if ( sameToUniqueEdgeIndex != -1 )
    {
        // if part of same contour
        // disconnect before merge
        auto e = sameEdges[sameToUniqueEdgeIndex];
        tp_.splice( tp_.prev( e ), e );
        tp_.splice( tp_.prev( e.sym() ), e.sym() );
        sameEdges.erase( sameEdges.begin() + sameToUniqueEdgeIndex );
        if ( sameEdges.empty() )
        {
            tp_.setOrg( e, VertId{} ); // the "same" becomes invalid after removing of its only edge
            tp_.setOrg( e.sym(), VertId{}); // the "same" becomes invalid after removing of its only edge
        }
    }

    for ( auto eSame : sameEdges )
    {
        findClosestCache_.clear();
        findClosestCache_.push_back( eSame );
        for ( auto eUnique : orgRing( tp_, unique ) )
        {
            findClosestCache_.emplace_back( eUnique );
        }
        if ( findClosestCache_.size() == 1 )
            return; // unique - lost all edges during merges
        auto minEUnique = findClosestCache_[findClosestToFront( tp_, predicates_, findClosestCache_, false )];
        auto prev = tp_.prev( eSame );
        if ( prev != eSame )
            tp_.splice( prev, eSame );
        else
            tp_.setOrg( eSame, VertId{} );
        tp_.splice( minEUnique, eSame );
        auto uDest = tp_.dest( minEUnique );
        if ( uDest == tp_.dest( eSame ) )
        {
            const int sameTraversals = mergedTraversals_( eSame.undirected() );
            auto& uWM = windingInfo_.autoResizeAt( minEUnique.undirected() ).windingModifier;
            uWM = mergedTraversals_( minEUnique.undirected() ) + ( minEUnique.even() == eSame.even() ? sameTraversals : -sameTraversals );
            tp_.splice( tp_.prev( eSame ), eSame );
            tp_.splice( tp_.prev( eSame.sym() ), eSame.sym() );
            if ( tp_.next( minEUnique ) == minEUnique && eSame == sameEdges.back() ) // nothing left to splice
            {
                // invalidate lone edge
                tp_.splice( tp_.prev( minEUnique.sym() ), minEUnique.sym() );
                tp_.setOrg( minEUnique, VertId{} );
                tp_.setOrg( minEUnique.sym(), VertId{} );
            }
        }
        else
        {
            // seating eSame here renamed its origin from `same` to `unique`; ids break exact
            // coordinate ties in ccw, so the angular slot of eSame.sym() in its own origin ring
            // can change with the rename - re-seat it to keep that ring in sweep order too
            auto vFar = tp_.dest( eSame );
            auto eFar = eSame.sym();
            if ( auto p = tp_.prev( eFar ); vFar != unique && p != eFar )
            {
                tp_.splice( p, eFar ); // take eFar out (its org record clears automatically)
                findClosestCache_.clear();
                findClosestCache_.push_back( eFar );
                for ( auto e : orgRing( tp_, vFar ) )
                    findClosestCache_.emplace_back( e );
                tp_.splice( findClosestCache_[findClosestToFront( tp_, predicates_, findClosestCache_, false )], eFar );
            }
        }
    }
}

void SweepLineQueue::removeMultipleAfterMerge_()
{
    auto multiples = findMultipleEdges( tp_ ).value();
    for ( const auto& multiple : multiples )
    {
        Vector<EdgeId> multiplesFromThis;
        for ( auto e : orgRing( tp_, multiple.first ) )
        {
            if ( tp_.dest( e ) == multiple.second )
                multiplesFromThis.push_back( e );
        }
        assert( multiplesFromThis.size() > 1 );

        auto& traversals = windingInfo_[multiplesFromThis.front().undirected()].windingModifier;
        traversals = mergedTraversals_( multiplesFromThis.front().undirected() );
        bool uniqueIsOdd = int( multiplesFromThis.front() ) & 1;
        for ( int i = 1; i < multiplesFromThis.size(); ++i )
        {
            auto e = multiplesFromThis[i];
            bool isMEOdd = int( e ) & 1;
            traversals += ( uniqueIsOdd == isMEOdd ) ? mergedTraversals_( e.undirected() ) : -mergedTraversals_( e.undirected() );
            tp_.splice( tp_.prev( e ), e );
            tp_.splice( tp_.prev( e.sym() ), e.sym() );
            assert( tp_.isLoneEdge( e ) );
        }
    }
}

void SweepLineQueue::calculateWinding_()
{
    int windingLast = 0;
    // recalculate winding number for active edges
    for ( const auto& e : activeSweepEdges_ )
    {
        auto& info = windingInfo_[e.edgeId.undirected()];
        info.rightGoing = e.edgeId.even();
        if ( info.windingModifier != INT_MAX )
            info.winding = windingLast + info.windingModifier;
        else
            info.winding = windingLast + ( e.edgeId.odd() ? -1 : 1 ); // even edges has same direction as original contour, but e.id always look to the right
        windingLast = info.winding;
    }
}

// find detailed explanation:
// https://www.cs.umd.edu/class/spring2020/cmsc754/Lects/lect05-triangulate.pdf
void SweepLineQueue::triangulateMonotoneBlock_( EdgeId holeEdgeId )
{
    auto& holeLoop = monotoneBlockLoop_;
    trackRightBoundaryLoop( tp_, holeEdgeId, holeLoop );
    auto lessPred = [&] ( EdgeId l, EdgeId r )
    {
        return predicates_.less( tp_.org( l ) , tp_.org( r ) );
    };
    auto minMaxIt = std::minmax_element( holeLoop.begin(), holeLoop.end(), lessPred );

    int loopSize = int( holeLoop.size() );
    int minIndex = int( std::distance( holeLoop.begin(), minMaxIt.first ) );
    int maxIndex = int( std::distance( holeLoop.begin(), minMaxIt.second ) );
    auto nextLowerLoopInd = [&] ( int curIdx ) { return ( curIdx + 1 ) % loopSize; };
    auto nextUpperLoopInd = [&] ( int curIdx ) { return ( curIdx - 1 + loopSize ) % loopSize; };

    auto isReflex = [&] ( int prev, int cur, int next, bool lowerChain )
    {
        return predicates_.ccw( tp_.org( holeLoop[prev] ), tp_.org( holeLoop[next] ), tp_.org( holeLoop[cur] ) ) == lowerChain;
    };

    auto addDiagonal = [&] ( int cur, int prev, bool lowerChain )->bool
    {
        auto& tp = tp_;
        if ( tp.prev( holeLoop[cur].sym() ) == holeLoop[prev] ||
            tp.next( holeLoop[cur] ).sym() == holeLoop[prev] )
        {
            tp.setLeft( holeLoop[cur], tp.addFaceId() );
            return true; // terminate
        }

        auto newE = tp.makeEdge();
        tp.splice( holeLoop[cur], newE );
        tp.splice( holeLoop[prev], newE.sym() );
        if ( lowerChain )
        {
            tp.setLeft( newE, tp.addFaceId() );
            holeLoop[prev] = newE.sym();
        }
        else
        {
            tp.setLeft( newE.sym(), tp.addFaceId() );
            holeLoop[cur] = newE;
        }
        return false;
    };

    int curIndex = minIndex;
    int curLower = minIndex;
    int curUpper = minIndex;

    auto& reflexChain = reflexChainCache_;
    reflexChain.resize( 0 );
    reflexChain.push_back( curIndex );
    bool reflexChainLower{ false };
    for ( ; ;)
    {
        assert( !reflexChain.empty() );
        // find current vertex on sweep line
        int nextLower = nextLowerLoopInd( curLower );
        int nextUpper = nextUpperLoopInd( curUpper );
        // assert that polygon is monotone
        //assert( lessPred( holeLoop[curLower], holeLoop[nextLower] ) );
        //assert( lessPred( holeLoop[curUpper], holeLoop[nextUpper] ) );
        bool currentOnLower = lessPred( holeLoop[nextLower], holeLoop[nextUpper] );
        if ( currentOnLower )
        {
            // shift by lower chain
            if ( curLower != maxIndex )
            {
                curIndex = nextLower;
                curLower = nextLower;
            }
        }
        else
        {
            // shift by upper chain
            if ( curUpper != maxIndex )
            {
                curIndex = nextUpper;
                curUpper = nextUpper;
            }
        }
        if ( curIndex == maxIndex )
        {
            currentOnLower = !reflexChainLower;
        }

        if ( reflexChain.size() == 1 ) // initial vertex
        {
            reflexChainLower = currentOnLower;
            reflexChain.push_back( curIndex );
            continue;
        }

        // process current vertex
        if ( currentOnLower == reflexChainLower ) // same chain Case 2
        {
            int prevChain = reflexChain[int( reflexChain.size() ) - 2];
            int curChain = reflexChain[int( reflexChain.size() ) - 1];
            while ( !isReflex( prevChain, curChain, curIndex, currentOnLower ) )
            {
                addDiagonal( curIndex, prevChain, currentOnLower );
                reflexChain.resize( int( reflexChain.size() ) - 1 );
                if ( reflexChain.size() < 2 )
                    break;
                prevChain = reflexChain[int( reflexChain.size() ) - 2];
                curChain = reflexChain[int( reflexChain.size() ) - 1];
            }
        }
        else // other chain Case 1
        {
            bool terminate = false;
            for ( int i = 1; i < reflexChain.size(); ++i )
            {
                assert( !terminate );
                terminate = addDiagonal( curIndex, reflexChain[i], currentOnLower );
            }
            if ( terminate )
                break;
            std::swap( reflexChain.front(), reflexChain.back() );
            reflexChain.resize( 1 );
            reflexChainLower = currentOnLower;
        }
        reflexChain.push_back( curIndex );
    }
}

Mesh getOutlineMesh( const Contours2f& conts, IntersectionsMap* interMap /*= nullptr */, const BaseOutlineParameters& params )
{
    SweepLineQueue::Cache cache;
    SweepLineQueue triangulator( cache, precisePredicates( conts, &cache.pts2Buffer ), getContourSizes( conts, cache.contourSizes ),
        { .windingMode = params.innerType, .needOutline = true, .allowMerge = params.allowMerge } );

    if ( interMap )
        interMap->shift = triangulator.vertSize();
    auto mesh = triangulator.run( interMap );
    if ( !mesh )
    {
        assert( false );
        return {};
    }
    return *mesh;
}

Mesh getOutlineMesh( const Contours2d& contours, IntersectionsMap* interMap /*= nullptr */, const BaseOutlineParameters& params )
{
    const auto contsf = convertContours<Contours2f>( contours );
    return getOutlineMesh( contsf, interMap, params );
}

Contours2f getOutline( const Contours2d& contours, const OutlineParameters& params )
{
    IntersectionsMap interMap;
    auto mesh = getOutlineMesh( contours, params.indicesMap ? &interMap : nullptr, params.baseParams );

    // `getValidFaces` important to exclude lone boundaries
    auto bourndaries = findRightBoundary( mesh.topology, &mesh.topology.getValidFaces() );
    Contours2f res;
    res.reserve( bourndaries.size() );
    for ( int i = 0; i < bourndaries.size(); ++i )
    {
        const auto& loop = bourndaries[i];
        res.push_back( {} );
        res.back().reserve( loop.size() + 1 );
        if ( params.indicesMap )
        {
            params.indicesMap->push_back( {} );
            params.indicesMap->back().reserve( loop.size() + 1 );
        }

        for ( auto e : loop )
        {
            VertId v = mesh.topology.org( e );
            res.back().push_back( to2dim( mesh.points[v] ) );
            if ( params.indicesMap )
            {
                if ( v < interMap.shift )
                    params.indicesMap->back().push_back( { .lOrg = v } );
                else
                {
                    const auto& inter = interMap.map[int( v ) - interMap.shift];
                    params.indicesMap->back().push_back( inter );
                }
            }
        }
        res.back().push_back( to2dim( mesh.destPnt( loop.back() ) ) );
        if ( params.indicesMap )
            params.indicesMap->back().push_back( params.indicesMap->back().front() );
    }
    return res;
}

Contours2f getOutline( const Contours2f& contours, const OutlineParameters& params )
{
    const auto contsd = convertContours<Contours2d>( contours );
    return getOutline( contsd, params );
}

Mesh triangulateContours( const Contours2f& contours, const TriangulationParameters& params /*= {}*/ )
{
    if ( contours.empty() )
        return {};
    SweepLineQueue::Cache cache;
    SweepLineQueue triangulator( cache, precisePredicates( contours, &cache.pts2Buffer ), getContourSizes( contours, cache.contourSizes ),
        { .outFaceWinding = params.outFaceWinding } );
    if ( params.outInterMap )
        params.outInterMap->shift = triangulator.vertSize();
    auto res = triangulator.run( params.outInterMap );
    assert( res );
    if ( res )
        return std::move( *res );
    else
        return Mesh();
}

Mesh triangulateContours( const Contours2d& contours, const TriangulationParameters& params /*= {}*/ )
{
    const auto contsf = convertContours<Contours2f>( contours );
    return triangulateContours( contsf, params );
}

std::optional<Mesh> triangulateDisjointContours( const Contours2f& contours, ISweepLineCache* cache /*= nullptr*/ )
{
    if ( contours.empty() )
        return Mesh();
    std::optional<SweepLineQueue::Cache> localCache;
    auto& cacheImpl = cache ? static_cast<SweepLineQueue::Cache&>( *cache ) : localCache.emplace();
    SweepLineQueue triangulator( cacheImpl, precisePredicates( contours, &cacheImpl.pts2Buffer ), getContourSizes( contours, cacheImpl.contourSizes ), { .abortWhenIntersect = true } );
    return triangulator.run();
}

std::optional<Mesh> triangulateDisjointContours( const Contours2d& contours, ISweepLineCache* cache /*= nullptr*/ )
{
    const auto contsf = convertContours<Contours2f>( contours );
    return triangulateDisjointContours( contsf, cache );
}

std::optional<Mesh> triangulateDisjointContours( const Mesh& mesh, const EdgeLoops& loops, const Vector3f& normal, WholeEdgeMap* outPatchMap /*= nullptr*/, ISweepLineCache* cache /*= nullptr*/ )
{
    if ( loops.empty() )
        return Mesh();
    std::optional<SweepLineQueue::Cache> localCache;
    auto& cacheImpl = cache ? static_cast<SweepLineQueue::Cache&>( *cache ) : localCache.emplace();
    // copy the boundary sub-topology from the mesh: shared vertices and slit edges arrive already shared
    WholeEdgeMap& patchToInEdges = outPatchMap ? *outPatchMap : cacheImpl.p2inCache;
    patchToInEdges.clear(); // initMeshByLoops_ reserves it from the loop sizes
    SweepLineQueue triangulator( cacheImpl, mesh.topology, meshSpacePredicates( mesh, loops, normal, patchToInEdges, &cacheImpl.pts2Buffer ), loops,
        { .abortWhenIntersect = true, .outPatchMap = &patchToInEdges } );
    return triangulator.run();
}

MeshTopology* triangulateDisjointContoursTopology( const Mesh& mesh, const EdgeLoops& loops, const Vector3f& normal, WholeEdgeMap& outPatchMap, ISweepLineCache& cache )
{
    auto& cacheImpl = static_cast<SweepLineQueue::Cache&>( cache );
    outPatchMap.clear(); // initMeshByLoops_ reserves it from the loop sizes
    if ( loops.empty() )
    {
        cacheImpl.tp.clear();
        return &cacheImpl.tp;
    }
    // copy the boundary sub-topology from the mesh: shared vertices and slit edges arrive already shared
    SweepLineQueue triangulator( cacheImpl, mesh.topology, meshSpacePredicates( mesh, loops, normal, outPatchMap, &cacheImpl.pts2Buffer ), loops,
        { .abortWhenIntersect = true, .sameRings = true, .outPatchMap = &outPatchMap } );
    return triangulator.runTopology();
}

// the monotone plan of the region bounded by loops, with the predicates that makePredicates builds for the given patch-to-input edge map
template <typename MakePredicates>
static std::optional<HoleFillPlan> getMonotonePlanImpl( const Mesh& mesh, const EdgeLoops& loops, MakePredicates&& makePredicates )
{
    HoleFillPlan res;
    if ( loops.empty() )
        return res;

    SweepLineQueue::Cache cache;
    WholeEdgeMap patchToInEdges; // initMeshByLoops_ reserves it from the loop sizes
    Vector<MonotoneChord> chords;
    SweepLineQueue triangulator( cache, mesh.topology, makePredicates( patchToInEdges, cache ), loops,
        { .abortWhenIntersect = true, .allowTwoEdgeLoops = true, .sameRings = true, .outPatchMap = &patchToInEdges, .outChords = &chords } );
    if ( !triangulator.findIntersections() )
        return {};
    // passing findIntersections here means there is nothing to inject, so monotonation can run at
    // once; and it is where to stop - monotone parts are what the caller fills
    if ( !triangulator.makeMonotone() )
        return {};

    // an anchor is a patch edge: either a loop edge copied from the mesh (patchToInEdges maps it back),
    // or, past those, a chord referenced by the item that will create it
    auto codeOf = [&] ( EdgeId patch )
    {
        if ( patch.undirected() < patchToInEdges.size() )
        {
            const EdgeId inE = mapEdge( patchToInEdges, patch );
            assert( inE );
            return int( inE );
        }
        // a chord: the item of the same index, reversed if directed against the recorded edge
        const int k = int( patch.undirected() ) - int( patchToInEdges.size() );
        return FillHoleItemEdge{ .item = k, .sym = patch.odd() != chords[k].edge.odd() }.encode();
    };

    res.items.resize( chords.size() );
    for ( int k = 0; k < int( chords.size() ); ++k )
    {
        // makeEdge() only appends and nothing was injected, so chord k is the k-th edge past the loops
        assert( chords[k].edge.undirected() == patchToInEdges.size() + k );
        const int code1 = codeOf( chords[k].anchor1 );
        const int code2 = codeOf( chords[k].anchor2 );
        // the chord is spliced right after each of its anchors, so it lands in the wedge left( anchor );
        // that wedge must be a hole of the mesh, otherwise the loops do not bound a region of this mesh
        for ( const int code : { code1, code2 } )
            if ( code >= 0 && mesh.topology.left( EdgeId( code ) ) )
                return {};
        res.items[k] = { code1, code2 };
    }
    return res;
}

std::optional<HoleFillPlan> getMonotonePlan( const Mesh& mesh, const EdgeLoops& loops, const Vector3f& normal )
{
    return getMonotonePlanImpl( mesh, loops, [&] ( const WholeEdgeMap& patchToInEdges, SweepLineQueue::Cache& cache )
    {
        return meshSpacePredicates( mesh, loops, normal, patchToInEdges, &cache.pts2Buffer );
    } );
}

std::optional<HoleFillPlan> getMonotonePlan( const Mesh& mesh, const EdgeLoops& loops, const Vector3f& normal,
    const ConvertToIntVector& toInt, const std::function<Vector3d( VertId )>& pointOf )
{
    return getMonotonePlanImpl( mesh, loops, [&] ( const WholeEdgeMap& patchToInEdges, SweepLineQueue::Cache& cache )
    {
        return meshSpacePredicates( mesh, loops, normal, patchToInEdges, &cache.pts2Buffer, &toInt, pointOf );
    } );
}

bool addMonotoneChordsWithCrossings( Mesh& mesh, const EdgeLoops& loops, const Vector3f& normal )
{
    SweepLineQueue::Cache cache;
    WholeEdgeMap patchToInEdges; // initMeshByLoops_ reserves it from the loop sizes
    Vector<MonotoneChord> chords;
    SweepLineQueue triangulator( cache, mesh.topology, meshSpacePredicates( mesh, loops, normal, patchToInEdges, &cache.pts2Buffer ), loops,
        { .windingMode = WindingMode::Positive, .allowTwoEdgeLoops = true, .outPatchMap = &patchToInEdges, .outChords = &chords } );
    auto& tp = cache.tp;
    const VertId firstCrossing( tp.vertSize() ); // findIntersections adds the crossings after the loop vertices
    if ( !triangulator.findIntersections() )
        return false;
    triangulator.injectIntersections( nullptr ); // the parts of the loop edges between the crossings join patchToInEdges
    if ( !triangulator.makeMonotone() )
        return false;

    // a patch edge is a loop edge copied from the mesh or its part (patchToInEdges maps it back), or, past those, the chord of this index
    auto chordOf = [&] ( EdgeId patch ) { return int( patch.undirected() ) - int( patchToInEdges.size() ); };
    // a chord lands in the wedge left of each of its anchors, which must be a hole of the mesh. So an anchor moves forward along its face to the
    // first earlier chord or loop edge leaving a mesh vertex along its loop (the even half, see initMeshByLoops_: both sides of a bridge are holes)
    auto meshAnchor = [&] ( EdgeId a )
    {
        for ( EdgeId g : leftRing( tp, a ) )
            if ( chordOf( g ) >= 0 || ( g.even() && tp.org( g ) < firstCrossing ) )
                return g;
        return EdgeId{};
    };
    // before the mesh changes, the chords are taken out from the last, so that the left ring of an anchor of chord k is the face that it splits
    for ( int k = int( chords.size() ) - 1; k >= 0; --k )
    {
        // makeEdge() only appends, and the parts of the loop edges come before the chords, so chord k is the k-th edge past them
        assert( chords[k].edge.undirected() == patchToInEdges.size() + k );
        for ( EdgeId c : { chords[k].edge, chords[k].edge.sym() } )
            tp.splice( tp.prev( c ), c );
        chords[k].anchor1 = meshAnchor( chords[k].anchor1 );
        chords[k].anchor2 = meshAnchor( chords[k].anchor2 );
        if ( !chords[k].anchor1 || !chords[k].anchor2 )
            return false;
    }

    // the mesh edges at both ends of every chord: its halves, or its anchors if makeBridgeEdge does not add it, as it would join a vertex
    // with itself or two vertices joined by an edge of the mesh or an earlier chord
    Vector<std::array<EdgeId, 2>> ends( chords.size() );
    auto meshEdge = [&] ( EdgeId patch )
    {
        const int k = chordOf( patch );
        return k < 0 ? mapEdge( patchToInEdges, patch ) : ends[k][patch.odd() != chords[k].edge.odd()];
    };
    for ( int k = 0; k < int( chords.size() ); ++k )
    {
        const EdgeId a1 = meshEdge( chords[k].anchor1 ), a2 = meshEdge( chords[k].anchor2 );
        const EdgeId e = makeBridgeEdge( mesh.topology, a1, a2 );
        ends[k] = e ? std::array{ e, e.sym() } : std::array{ a1, a2 };
    }
    return true;
}

// the exact predicates on the vertices of the loops of one cut triangle, for a sweep over them
struct LoopPoints
{
    // the distinct vertices of the loops, sorted; verts[i] is point i of the predicates, all added before the sweep (after a crossing that
    // findCrossings fails to add in it, the event only calls ccw on loop points, and the run stops before getNext_ compares a crossing)
    Vector<VertId> verts;
    CutTrianglePredicates preds;
    Vector<VertId, VertId> pointIds; // the point of every vertex of the sweep
};

// sets the points of all vertices of the loops, and the sweep predicates on them in p; false if the predicates fail on the points;
// sameX, lessY and point stay empty: the sweep on loops merges no points and triangulates nothing here, so it never calls them
static bool setLoopPredicates( SweepLinePredicates& p, LoopPoints& lp, const Mesh& mesh, const EdgeLoops& loops,
    const std::array<PreciseVertCoords, 3>& tri, const std::function<PreciseCutPoint( VertId )>& pointOf )
{
    auto& verts = lp.verts;
    for ( const auto& loop : loops )
        for ( auto e : loop )
            verts.push_back( mesh.topology.org( e ) );
    std::sort( verts.begin(), verts.end() );
    verts.erase( std::unique( verts.begin(), verts.end() ), verts.end() );
    auto& preds = lp.preds;
    preds.reset( tri );
    // two vertices defined alike make the predicates fail only if the sweep compares them, unless the shifts of their edges tell them apart
    // (as the crossings of the edges of a multiple edge of the other mesh with their wedges), so every two of them are compared before
    // the sweep, and the loops are rejected if that fails: a vertex point by its id, a crossing by the ids of its segment and triangle
    // in any order (of its two triangles for a crossing of two cuts), with the index of the point; a crossing of two cuts by triangles
    // with a common edge, defined alike with the crossings of that edge, is keyed by its triangles, so its comparisons with them come
    // in the sweep, where less stays a strict weak order and the failure is still found
    Vector<std::pair<std::array<int, 6>, int>> keys( verts.size() );
    for ( int i = 0; i < verts.size(); ++i )
    {
        const auto d = pointOf( verts[i] );
        preds.addPoint( VertId( i ), d );
        auto& [k, pos] = keys[i];
        pos = i;
        if ( d.isVertex() )
        {
            k = { d.seg[0].id, -1, -1, -1, -1, -1 };
            continue;
        }
        if ( d.isCrossing() )
        {
            std::array<int, 3> a{ d.tri[0].id, d.tri[1].id, d.tri[2].id }, b{ d.tri2[0].id, d.tri2[1].id, d.tri2[2].id };
            std::sort( a.begin(), a.end() );
            std::sort( b.begin(), b.end() );
            const auto [lo, hi] = std::minmax( a, b );
            k = { lo[0], lo[1], lo[2], hi[0], hi[1], hi[2] };
            continue;
        }
        k = { d.seg[0].id, d.seg[1].id, d.tri[0].id, d.tri[1].id, d.tri[2].id, -1 };
        std::sort( k.begin(), k.begin() + 2 );
        std::sort( k.begin() + 2, k.begin() + 5 );
    }
    if ( preds.failed() )
        return false;
    std::sort( keys.begin(), keys.end() );
    for ( size_t i = 0; i < keys.size(); ++i )
        for ( size_t j = i + 1; j < keys.size() && keys[j].first == keys[i].first; ++j )
            (void)preds.less( VertId( keys[i].second ), VertId( keys[j].second ) );

    p.less = [&lp] ( VertId l, VertId r ) { return lp.preds.less( lp.pointIds[l], lp.pointIds[r] ); };
    p.ccw = [&lp] ( VertId a, VertId b, VertId c ) { return lp.preds.ccw( lp.pointIds[a], lp.pointIds[b], lp.pointIds[c] ); };
    p.ccwFromBehind = [&lp] ( VertId b, VertId pivot ) { return lp.preds.ccwFromBehind( lp.pointIds[b], lp.pointIds[pivot] ); };
    p.addInputPoint = [&mesh, &loops, &lp] ( VertId v, int contourId, int pointId )
    {
        const auto it = std::lower_bound( lp.verts.begin(), lp.verts.end(), mesh.topology.org( loops[contourId][pointId] ) );
        lp.pointIds.autoResizeSet( v, VertId( int( it - lp.verts.begin() ) ) );
    };
    // the predicates can still fail on invalid points that the checks above miss, as three crossings of one cut on one line
    p.failed = [&lp] { return lp.preds.failed(); };
    return !preds.failed();
}

std::optional<HoleFillPlan> getMonotonePlan( const Mesh& mesh, const EdgeLoops& loops,
    const std::array<PreciseVertCoords, 3>& tri, const std::function<PreciseCutPoint( VertId )>& pointOf )
{
    LoopPoints lp;
    SweepLinePredicates p; // addIntersectionPoint stays empty too: the sweep stops at the first crossing
    if ( !setLoopPredicates( p, lp, mesh, loops, tri, pointOf ) )
        return {};
    return getMonotonePlanImpl( mesh, loops, [&] ( const WholeEdgeMap&, SweepLineQueue::Cache& ) { return std::move( p ); } );
}

// the crossings of the edges of the loops by the sweep, which does not stop at them, with the predicates that makePredicates builds
// for the given patch-to-input edge map
template <typename MakePredicates>
static std::optional<Vector<EdgePair>> findCrossingsImpl( const Mesh& mesh, const EdgeLoops& loops, MakePredicates&& makePredicates )
{
    SweepLineQueue::Cache cache;
    WholeEdgeMap patchToInEdges;
    // abortWhenIntersect is not set, so the sweep finds all crossings, in the order of the sweep; their points are not injected in its edges
    SweepLineQueue sweep( cache, mesh.topology, makePredicates( patchToInEdges, cache ), loops,
        { .allowTwoEdgeLoops = true, .sameRings = true, .outPatchMap = &patchToInEdges } );
    if ( !sweep.findIntersections() )
        return {};
    Vector<EdgePair> res;
    res.reserve( cache.intersections.size() );
    for ( const auto& x : cache.intersections )
        res.emplace_back( mapEdge( patchToInEdges, x.lower ), mapEdge( patchToInEdges, x.upper ) );
    return res;
}

std::optional<Vector<EdgePair>> findCrossings( const Mesh& mesh, const EdgeLoops& loops, const std::array<PreciseVertCoords, 3>& tri,
    const std::function<PreciseCutPoint( VertId )>& pointOf, const std::function<std::array<PreciseVertCoords, 3>( UndirectedEdgeId )>& cutOf )
{
    LoopPoints lp;
    SweepLinePredicates p;
    if ( !setLoopPredicates( p, lp, mesh, loops, tri, pointOf ) )
        return {};
    VertId nextPoint( lp.verts.size() );
    bool alongSide = false; // an edge without a cut crosses another one
    return findCrossingsImpl( mesh, loops, [&] ( const WholeEdgeMap& patchToInEdges, SweepLineQueue::Cache& cache )
    {
        p.addIntersectionPoint = [&] ( VertId v, VertId a, VertId b, VertId c, VertId d )
        {
            const PreciseCutPoint x{ .tri = cutOf( mapEdge( patchToInEdges, cache.tp.findEdge( a, b ) ).undirected() ),
                .tri2 = cutOf( mapEdge( patchToInEdges, cache.tp.findEdge( c, d ) ).undirected() ) };
            if ( !x.tri[0].id || !x.tri2[0].id )
                alongSide = true; // the run stops at the end of this event, and no predicate takes the point before that
            else
                lp.preds.addPoint( nextPoint, x );
            lp.pointIds.autoResizeSet( v, nextPoint++ );
        };
        p.failed = [&] { return alongSide || lp.preds.failed(); };
        return std::move( p );
    } );
}

std::optional<Vector<EdgePair>> findCrossings( const Mesh& mesh, const EdgeLoops& loops, const Vector3f& normal,
    const ConvertToIntVector& toInt, const std::function<Vector3d( VertId )>& pointOf )
{
    return findCrossingsImpl( mesh, loops, [&] ( const WholeEdgeMap& patchToInEdges, SweepLineQueue::Cache& cache )
    {
        return meshSpacePredicates( mesh, loops, normal, patchToInEdges, &cache.pts2Buffer, &toInt, pointOf );
    } );
}

// the predicates of the sweep of hasCrossing: the float ones moved in, or calls of the exact ones
static SweepLinePredicates sweepPredicates( SweepLinePredicates&& preds )
{
    return std::move( preds );
}

static SweepLinePredicates sweepPredicates( const CutTrianglePredicates& preds )
{
    return {
        .less = [&] ( VertId l, VertId r ) { return preds.less( l, r ); },
        .ccw = [&] ( VertId a, VertId b, VertId c ) { return preds.ccw( a, b, c ); },
        .ccwFromBehind = [&] ( VertId b, VertId pivot ) { return preds.ccwFromBehind( b, pivot ); },
        .failed = [&] { return preds.failed(); } };
}

// whether two of the segments between distinct points cross: up to cMaxSegmentsInPairs segments are tested in pairs by ccw, faster than
// setting up the sweep, as two segments without a common end cross if each one has the ends of the other on its two sides (a segment from
// a point to itself is skipped, as the sweep skips it); more segments by the sweep, which merges no points and stops at the first crossing
template <typename Preds>
static bool hasCrossingT( const Vector<TwoVertIds>& segments, Preds&& preds, ISweepLineCache* cache )
{
    if ( segments.size() > cMaxSegmentsInPairs )
    {
        std::optional<SweepLineQueue::Cache> localCache;
        return !SweepLineQueue( cache ? static_cast<SweepLineQueue::Cache&>( *cache ) : localCache.emplace(),
            sweepPredicates( std::forward<Preds>( preds ) ), segments, { .abortWhenIntersect = true, .allowMerge = false } ).findIntersections();
    }
    for ( size_t s = 0; s < segments.size(); ++s )
    {
        for ( size_t t = s + 1; t < segments.size(); ++t )
        {
            const auto [a, b] = segments[s];
            const auto [c, d] = segments[t];
            if ( a != b && c != d && a != c && a != d && b != c && b != d && doSegmentsCross( preds, a, b, c, d ) )
                return true;
        }
    }
    return preds.failed();
}

bool hasCrossing( const Vector<TwoVertIds>& segments, const CutTrianglePredicates& preds, ISweepLineCache* cache )
{
    return hasCrossingT( segments, preds, cache );
}

bool hasCrossing( const Vector<TwoVertIds>& segments, const VertCoords& points, const Vector3f& normal, ISweepLineCache* cache )
{
    Box3f box;
    for ( const auto& q : points )
        box.include( q );
    if ( box.size() == Vector3f() )
        return false; // all points in one position
    SweepPoints localPts; // without a cache, which the sweep alone makes for more segments
    auto& pts = cache ? static_cast<SweepLineQueue::Cache&>( *cache ).pts2Buffer : localPts;
    pts.clear();
    const auto toInt = getToIntConverter( Box3d( box ) );
    const auto axes = projectionAxes( normal );
    for ( const auto& q : points )
    {
        const auto i = toInt( q );
        pts.pts.push_back( { i[axes.x], i[axes.y] } );
    }
    SweepLinePredicates p;
    setPts2Predicates( p, &pts );
    p.failed = [] { return false; };
    return hasCrossingT( segments, std::move( p ), cache );
}

}

}
