#include "MRContoursCut.h"
#include "MRMesh.h"
#include "MRPolyline.h"
#include "MRTriangleIntersection.h"
#include "MRTriMath.h"
#include "MRMeshTopology.h"
#include "MRMeshDelone.h"
#include "MR2DContoursTriangulation.h"
#include "MRCutTrianglePredicates.h"
#include "MRPrecisePredicates2.h"
#include "MRInt64Mul128.h"
#include "MRRingIterator.h"
#include "MRMeshFillHole.h"
#include "MRTimer.h"
#include "MRMeshBuilder.h"
#include "MRBox.h"
#include "MRFillContour.h"
#include "MRMeshComponents.h"
#include "MRSurfaceDistance.h"
#include "MRExtractIsolines.h"
#include "MRParallelFor.h"
#include "MRMeshIntersect.h"
#include "MRSurfacePath.h"
#include "MRphmap.h"
#include "MRFillContourByGraphCut.h"
#include "MREdgeMetric.h"
#include "MRTwoLineSegmDist.h"
#include "MRPch/MRSpdlog.h"
#include "MRPch/MRTBB.h"
#include <atomic>
#include <bit>
#include <numeric>
#include <span>

namespace MR
{

namespace
{

class ContourTag;
class IntersectionTag;
using IntersectionId = Id<IntersectionTag>;
using ContourId = Id<ContourTag>;

struct IntersectionData
{
    ContourId contourId;
    IntersectionId intersectionId;
};

struct EdgeIntersectionData
{
    UndirectedEdgeId oldEdge; // the edge of the old mesh with this intersection
    IntersectionData interOnEdge;
    VertId newVert;
    EdgeId orgEdgeInLeftTri;
};

using EdgeData = std::span<EdgeIntersectionData>; // the intersections on one old edge

// the faces of the old mesh on both sides of a path edge: the same face for a path edge inside it,
// the faces of an edge of the old mesh for a path edge along it
struct PathsEdgeIndex
{
    FaceId left;
    FaceId right;
};

using PathsOldFaces = Vector<PathsEdgeIndex>; // path edge i of contour c at the index of its intersection i in the contours
struct PreCutResult
{
    Vector<EdgeIntersectionData> edgeInters; // sorted by old edge, then along it
    std::vector<EdgePath> paths;
    PathsOldFaces oldEdgesInfo;
    const Vector<int>* offsets = nullptr; // of the contours, or of pathOffsets once insertPieces makes paths longer
    Vector<int> pathOffsets;
    HashMap<FaceId, std::array<EdgeId, 3>> vertFaces; // the old faces of path edges at mesh vertices, removed by doPreCutMesh, and their edges
    bool orderedPathEdges = true; // every path edge is a new edge of doPreCutMesh with an old face, so their ids follow the paths

    // the old faces of the path edges of contour c
    const PathsEdgeIndex* oldFaces( int c ) const { return oldEdgesInfo.data() + ( *offsets )[c]; }
};

/// prepares precise-coordinates for a vertex of mesh A or B as the boolean's predicates take them:
/// the ids of B shifted by meshAVertsNum, its points moved by rigidB2A in float before the conversion
PreciseVertCoords preciseVert( VertId v, const Mesh& mesh, bool isA, const SortIntersectionsData& sortData )
{
    if ( isA )
        return { v, sortData.converter( mesh.points[v] ) };
    const auto& p = mesh.points[v];
    return { v + int( sortData.meshAVertsNum ), sortData.converter( sortData.rigidB2A ? ( *sortData.rigidB2A )( p ) : p ) };
}

/// prepares precise-coordinates for a vertex from the other mesh
PreciseVertCoords preciseOtherVert( VertId v, const SortIntersectionsData& sortData )
{
    return preciseVert( v, sortData.otherMesh, sortData.isOtherA, sortData );
}

/// prepares precise-coordinates for a vertex of the mesh being cut
PreciseVertCoords preciseOwnVert( VertId v, const Mesh& mesh, const SortIntersectionsData& sortData )
{
    return preciseVert( v, mesh, !sortData.isOtherA, sortData );
}

/// prepares precise-coordinates for the corners of a triangle of the mesh being cut
std::array<PreciseVertCoords, 3> preciseOwnTri( const ThreeVertIds& t, const Mesh& mesh, const SortIntersectionsData& sortData )
{
    return { preciseOwnVert( t[0], mesh, sortData ), preciseOwnVert( t[1], mesh, sortData ), preciseOwnVert( t[2], mesh, sortData ) };
}

/// prepares precise-coordinates for the corners of a triangle of the other mesh
std::array<PreciseVertCoords, 3> preciseOtherTri( FaceId t, const SortIntersectionsData& sortData )
{
    const auto vs = sortData.otherMesh.topology.getTriVerts( t );
    return { preciseOtherVert( vs[0], sortData ), preciseOtherVert( vs[1], sortData ), preciseOtherVert( vs[2], sortData ) };
}

/// the exact definition of intersection i of contour c inside a triangle of the mesh with given edges, counterclockwise,
/// and tri[k] the precise coordinates of org( edges[k] ) before the cut: a corner, a side of the triangle crossing a triangle of the other mesh,
/// or an edge of the other mesh crossing the triangle
PreciseCutPoint preciseCutPoint( const Mesh& mesh, const OneMeshContours& contours, int c, int i,
    const std::array<EdgeId, 3>& edges, const std::array<PreciseVertCoords, 3>& tri, const SortIntersectionsData& sortData )
{
    PreciseCutPoint res;
    const auto& prim = contours.intersection( c, i );
    const auto& et = sortData.contours[c][i];
    const auto& otherTopology = sortData.otherMesh.topology;
    if ( const auto pe = prim.edge() )
    {
        for ( int k = 0; k < 3; ++k )
            if ( edges[k].undirected() == pe.undirected() )
                res.seg = { tri[k], tri[( k + 1 ) % 3] };
        res.tri = preciseOtherTri( et.tri(), sortData );
    }
    else if ( prim.isFace() )
    {
        // the third vertices of the triangles of the edge tell apart the crossings of a multiple edge
        const EdgeId e = et.edge;
        res.seg = { preciseOtherVert( otherTopology.org( e ), sortData ), preciseOtherVert( otherTopology.dest( e ), sortData ) };
        res.tri = tri;
        if ( otherTopology.left( e ) && otherTopology.right( e ) )
            res.wedge = { preciseOtherVert( otherTopology.getLeftTriVerts( e )[2], sortData ),
                preciseOtherVert( otherTopology.getLeftTriVerts( e.sym() )[2], sortData ) };
    }
    else
        res.seg[0] = preciseOwnVert( prim.vert(), mesh, sortData );
    return res;
}

// whether path edge i of the contour (from intersection i to i + 1) is a new edge: neither an edge of the old mesh,
// nor the same edge as another path edge where the contour touches a point from a mesh vertex and goes back
bool isNewPathEdge( const OneMeshContourView& contour, int i )
{
    const auto& inters = contour.intersections;
    const auto vert = inters[i].vert();
    const auto nextVert = inters[i + 1].vert();
    if ( vert && nextVert )
        return false;
    if ( !vert && nextVert && i > 0 && inters[i - 1].vert() == nextVert )
        return false;
    return !( vert && contour.closed && i + 2 == inters.size() && inters[1].samePrimitive( inters[i] ) );
}

bool lessAlongEdge( const Mesh& mesh, const SortIntersectionsData* sortData, EdgeId e,
    const EdgeIntersectionData& l, const EdgeIntersectionData& r );

Vector3f cornersNormal( const Mesh& mesh, const ThreeVertIds& verts );

// projects the points of a face to the integer grid of all the float predicates on them, which then find the same crossings and sort the edges
// around a vertex in the same way; its box is larger than the face for the points outside: on the sides moved outward (see movedSidesPoints),
// or a few float ulps off a tiny face
auto faceToInt( const Mesh& mesh, const ThreeVertIds& verts )
{
    Box3d box;
    for ( auto v : verts )
        box.include( Vector3d( mesh.points[v] ) );
    return [toInt = getToIntConverter( box.expanded( box.size() ) ), axes = PlanarTriangulation::projectionAxes( cornersNormal( mesh, verts ) )] ( const auto& p )
    {
        const auto q = toInt( p );
        return Vector2i( q[axes.x], q[axes.y] );
    };
}

// in a cut with fewer intersections the tasks cost more than they save
constexpr int cMinParallelIntersections = 512;

bool isOneThread()
{
    return tbb::this_task_arena::max_concurrency() <= 1 || tbb::global_control::active_value( tbb::global_control::max_allowed_parallelism ) <= 1;
}

void forContourPieces( const Vector<int>& offsets, const std::function<void( int c, int k0, int k1 )>& f )
{
    if ( offsets.back() >= cMinParallelIntersections && !isOneThread() )
        return parallelForContourPieces( offsets, f );
    for ( int c = 0; c + 1 < offsets.size(); ++c )
        f( c, offsets[c], offsets[c + 1] );
}

// the intersections of the contours with the old edges of the mesh, sorted by edge, then along it;
// the path edges must have their vertices already
Vector<EdgeIntersectionData> findEdgeInters( const Mesh& mesh, const OneMeshContours& contours, const std::vector<EdgePath>& paths,
    int numOldEdges, const SortIntersectionsData* sortData )
{
    MR_TIMER;
    const auto& offsets = contours.offsets;
    // calls f( c, i, e ) for every intersection i of contour c on an old edge e
    auto forEachEdgeInter = [&] ( auto&& f )
    {
        forContourPieces( offsets, [&] ( int c, int k0, int k1 )
        {
            if ( paths[c].empty() )
                return; // a contour of one intersection cuts nothing
            k1 = std::min( k1, offsets[c + 1] - int( contours.closed.test( c ) ) ); // a closed contour ends with its first intersection again
            for ( int k = k0; k < k1; ++k )
                if ( const auto e = contours.intersections[k].edge() )
                    f( c, k - offsets[c], e );
        } );
    };

    // sorting many buckets of neighbor edges is faster than one big sort
    const int numInters = offsets.back();
    const int maxBuckets = numInters < cMinParallelIntersections ? 1 : numInters;
    const int bucketShift = std::bit_width( unsigned( numOldEdges / maxBuckets ) );
    const int numBuckets = ( numOldEdges >> bucketShift ) + 1;
    auto bucketOf = [bucketShift] ( EdgeId e ) { return int( e.undirected() ) >> bucketShift; };

    // bounds[b] is the size of bucket b, then its end, and after the bucket is filled from the end, its beginning
    Vector<std::atomic<int>> bounds( numBuckets + 1 );
    forEachEdgeInter( [&] ( int, int, EdgeId e ) { bounds[bucketOf( e )].fetch_add( 1, std::memory_order_relaxed ); } );
    int numEdgeInters = 0;
    for ( auto& bound : bounds )
    {
        numEdgeInters += bound.load( std::memory_order_relaxed );
        bound.store( numEdgeInters, std::memory_order_relaxed );
    }
    Vector<EdgeIntersectionData> res( numEdgeInters );
    forEachEdgeInter( [&] ( int c, int i, EdgeId e )
    {
        const auto& path = paths[c];
        const EdgeId out = getAt( path, i );
        res[bounds[bucketOf( e )].fetch_sub( 1, std::memory_order_relaxed ) - 1] = EdgeIntersectionData{
            .oldEdge = e.undirected(),
            .interOnEdge = IntersectionData{ContourId( c ),IntersectionId( i )},
            .newVert = out ? mesh.topology.org( out ) : mesh.topology.dest( path.back() ),
            .orgEdgeInLeftTri = out };
    } );

    ParallelFor( 0, numBuckets, [&] ( int bucket )
    {
        // in parallel too, since many contours can cross one edge; the order is total, so it does not depend on how the threads filled the bucket
        tbb::parallel_sort( res.begin() + bounds[bucket], res.begin() + bounds[bucket + 1], [&] ( const auto& a, const auto& b )
        {
            if ( a.oldEdge != b.oldEdge )
                return a.oldEdge < b.oldEdge;
            return lessAlongEdge( mesh, sortData, EdgeId( a.oldEdge ), a, b );
        } );
    } );
    return res;
}

PreCutResult doPreCutMesh( Mesh& mesh, const OneMeshContours& contours, const SortIntersectionsData* sortData )
{
    MR_TIMER;
    auto& topology = mesh.topology;

    reserveForCut( mesh, mesh, contours );

    PreCutResult res;
    res.paths.resize( contours.size() );
    res.oldEdgesInfo.resize( contours.intersections.size() );
    res.offsets = &contours.offsets;
    const auto oldEdgesSize = topology.edgeSize();
    const auto& offsets = contours.offsets;
    const auto& inters = contours.intersections;

    // find the old face of every path edge before the topology changes
    BitSet contoursThroughVerts( contours.size() );
    std::atomic<bool> allHaveOldFaces{ true };
    forContourPieces( offsets, [&] ( int c, int k0, int k1 )
    {
        k1 = std::min( k1, offsets[c + 1] - 1 ); // the last intersection of a contour starts no path edge
        for ( int k = k0; k < k1; ++k )
        {
            const auto& a = inters[k];
            const auto& b = inters[k + 1];
            auto& oldFaces = res.oldEdgesInfo[k];
            const auto va = a.vert();
            const auto vb = b.vert();
            if ( va || vb )
                contoursThroughVerts.atomicTestSetQuick( c );
            if ( va && vb )
            {
                // the path edge is an edge of the old mesh
                const auto e = topology.findEdge( va, vb );
                assert( e );
                if ( !e )
                    continue;
                oldFaces = { topology.left( e ), topology.right( e ) };
            }
            else if ( const auto pe = ( va ? b : a ).edge() )
            {
                // a path edge leaves an edge point into the left face of the edge and arrives at it from the right face
                const auto e = va ? pe.sym() : pe;
                const auto v = va ? va : vb;
                // precondition: a mesh vertex at the other end is the third vertex of that face, so the contour does not fold back
                // at the edge; a fold puts the path edge in the other face, where Release still gets a valid topology
                // (a mesh vertex that is no corner of these faces is not handled)
                const bool fold = v && ( !topology.left( e ) || topology.dest( topology.next( e ) ) != v );
                assert( !fold );
                oldFaces.left = oldFaces.right = topology.left( fold ? e.sym() : e );
            }
            else
                oldFaces.left = oldFaces.right = ( va ? b : a ).face();
            if ( !oldFaces.left )
                allHaveOldFaces.store( false, std::memory_order_relaxed );
        }
    } );
    res.orderedPathEdges = allHaveOldFaces;

    // the faces of path edges at mesh vertices are removed here (the others by cutOneEdge or connectLoneContours),
    // and their edges show where to splice the path edges around the vertices
    auto& vertFaces = res.vertFaces;
    for ( auto c : contoursThroughVerts )
        for ( int k = offsets[c]; k + 1 < offsets[c + 1]; ++k )
        {
            const bool atVert = inters[k].isVert() || inters[k + 1].isVert();
            const auto f = res.oldEdgesInfo[k].left;
            if ( atVert && topology.hasFace( f ) )
            {
                auto& edges = vertFaces[f];
                topology.getTriEdges( f, edges[0], edges[1], edges[2] );
                topology.setLeft( edges[0], {} );
            }
        }

    // the contour and intersection at the other end of every path edge spliced at a mesh vertex, by the path edge from the vertex
    HashMap<EdgeId, std::pair<int, int>> spliceEnds;
    std::optional<CutTrianglePredicates> preds; // made on the first exact comparison, which Boolean contours never need
    // splices path edge e from mesh vertex v to intersection i of contour c in the place of old face f around v,
    // after the path edges already there that go before it counterclockwise: by the exact predicates if sortData is given
    auto spliceAtVert = [&] ( VertId v, FaceId f, EdgeId e, int c, int i )
    {
        const auto it = vertFaces.find( f );
        assert( it != vertFaces.end() );
        if ( it == vertFaces.end() )
            return;
        const auto& fe = it->second;
        const ThreeVertIds fv{ topology.org( fe[0] ), topology.org( fe[1] ), topology.org( fe[2] ) };
        const auto k = fv[0] == v ? 0 : fv[1] == v ? 1 : 2;
        assert( fv[k] == v );
        spliceEnds[e] = { c, i };
        const auto x0 = fe[k];
        if ( topology.next( x0 ) < oldEdgesSize ) // no path edges there yet
        {
            topology.splice( x0, e );
            return;
        }

        // point 0 is v, point 1 is the end of e, points 2... are the ends of the path edges there
        bool exact = false;
        if ( sortData )
        {
            if ( !preds )
                preds.emplace();
            const auto tri = preciseOwnTri( fv, mesh, *sortData );
            preds->reset( tri );
            PreciseCutPoint corner;
            corner.seg[0] = tri[k];
            preds->addPoint( VertId( 0 ), corner );
            preds->addPoint( VertId( 1 ), preciseCutPoint( mesh, contours, c, i, fe, tri, *sortData ) );
            int n = 2;
            for ( auto y = topology.next( x0 ); y >= oldEdgesSize; y = topology.next( y ) )
            {
                const auto [yc, yi] = spliceEnds.at( y );
                preds->addPoint( VertId( n++ ), preciseCutPoint( mesh, contours, yc, yi, fe, tri, *sortData ) );
            }
            exact = !preds->failed();
        }
        // otherwise by the float predicates of the sweeps (getMonotonePlan, findCrossings), with ids after v in the order that the new vertices get theirs;
        // no path edge here ends at a mesh vertex, since an edge of the old mesh is already in place
        const auto toInt = faceToInt( mesh, fv );
        auto endOf = [&] ( int pc, int pi )
        {
            const bool isFirst = contours[pc].closed && pi + 1 == contours[pc].intersections.size();
            return PreciseVertCoords2{ v + 1 + contours.offsets[pc] + ( isFirst ? 0 : pi ), toInt( contours.intersection( pc, pi ).coordinate ) };
        };
        // the last path edge there that goes before e counterclockwise, or the old edge if none does
        auto findPlace = [&] ( bool byPreds )
        {
            auto x = x0;
            int n = 2;
            for ( auto y = topology.next( x ); y >= oldEdgesSize; y = topology.next( y ), ++n )
            {
                if ( byPreds )
                {
                    if ( !preds->ccw( VertId( 0 ), VertId( n ), VertId( 1 ) ) )
                        break;
                }
                else
                {
                    const auto [yc, yi] = spliceEnds.at( y );
                    if ( !ccw( { PreciseVertCoords2{ v, toInt( mesh.points[v] ) }, endOf( yc, yi ), endOf( c, i ) } ) )
                        break;
                }
                x = y;
            }
            return x;
        };
        auto x = findPlace( exact );
        // a predicate can fail too, and then all its answers are discarded
        if ( exact && preds->failed() )
            x = findPlace( false );
        topology.splice( x, e );
    };

    auto connectAtNewVert = [&] ( VertId v, EdgeId in, EdgeId out )
    {
        topology.setOrg( out ? out : in, v );
        if ( in && out )
            topology.splice( in, out );
    };

    // the new edges and vertices get their ids in the order of the contours; the contours through mesh vertices are also connected here,
    // one after another, since they share the edges around these vertices
    Vector<VertId> firstNewVerts( contours.size() ); // only of the contours connected in parallel below
    // for the threads below; stopped before the first new vertex, since resumeUpdatingValids() makes valid only those added later
    topology.stopUpdatingValids();
    for ( int contourId = 0; contourId < contours.size(); ++contourId )
    {
        const auto [inContour, closed] = contours[contourId];
        if ( inContour.size() < 2 )
            continue;
        auto& path = res.paths[contourId];
        resizeNoInit( path, inContour.size() - 1 );
        if ( !contoursThroughVerts.test( contourId ) )
        {
            const auto firstPathEdge = topology.makeEdges( int( path.size() ) );
            for ( int i = 0; i < path.size(); ++i )
                path[i] = firstPathEdge + 2 * i;
            firstNewVerts[contourId] = VertId( topology.vertSize() );
            topology.vertResize( topology.vertSize() + inContour.size() - int( closed ) );
            continue;
        }
        // the new path edges of the contour at once, taken in the order makeEdge() would make them
        int newPathEdges = 0;
        for ( int i = 0; i + 1 < inContour.size(); ++i )
            if ( isNewPathEdge( contours[contourId], i ) )
                ++newPathEdges;
        if ( size_t( newPathEdges ) + 1 < inContour.size() )
            res.orderedPathEdges = false;
        auto newEdge = topology.makeEdges( newPathEdges );
        const auto* faces = res.oldEdgesInfo.data() + contours.offsets[contourId];
        for ( int i = 0; i < inContour.size(); ++i )
        {
            const auto& inter = inContour[i];
            const auto vert = inter.vert();
            // the path edges to and from this intersection
            const EdgeId in = i > 0 ? path[i - 1].sym() : EdgeId{};
            EdgeId out;
            if ( i + 1 < inContour.size() )
            {
                const auto nextVert = inContour[i + 1].vert();
                if ( vert && nextVert )
                    out = topology.findEdge( vert, nextVert );
                else if ( isNewPathEdge( contours[contourId], i ) )
                {
                    out = newEdge;
                    newEdge += 2;
                }
                else if ( !vert )
                    out = in; // the contour touches this point from a mesh vertex and goes back along the same edge
                else
                    out = path.front().sym(); // the same at the first point of a closed contour (out == in for x, v, x)
                path[i] = out;
            }
            if ( vert )
            {
                // a path edge with an origin is already in place: an edge of the old mesh, or the edge back from a touched point
                if ( out && !topology.org( out ) )
                    spliceAtVert( vert, faces[i].left, out, contourId, i + 1 );
                if ( in && !topology.org( in ) )
                    spliceAtVert( vert, faces[i - 1].left, in, contourId, i - 1 );
                continue;
            }
            if ( closed && i + 1 == inContour.size() )
            {
                // the last intersection of a closed contour is the first one
                topology.splice( in, path.front() );
                continue;
            }
            const auto newVertId = topology.addVertId();
            mesh.points.autoResizeAt( newVertId ) = inter.coordinate;
            connectAtNewVert( newVertId, in, out );
        }
    }
    if ( mesh.points.size() < topology.vertSize() )
        mesh.points.resizeNoInit( topology.vertSize() );

    // the other contours share no vertices or edges, and a new vertex changes only the ends of its two path edges
    forContourPieces( offsets, [&] ( int c, int k0, int k1 )
    {
        if ( !firstNewVerts[c] )
            return;
        const auto& path = res.paths[c];
        const bool closed = contours.closed.test( c );
        k1 = std::min( k1, offsets[c + 1] - int( closed ) );
        for ( int k = k0; k < k1; ++k )
        {
            const int i = k - offsets[c];
            const VertId v = firstNewVerts[c] + i;
            const EdgeId in = i > 0 ? path[i - 1].sym() : closed ? path.back().sym() : EdgeId{};
            mesh.points[v] = inters[k].coordinate;
            connectAtNewVert( v, in, getAt( path, i ) );
        }
    } );
    topology.resumeUpdatingValids();

    res.edgeInters = findEdgeInters( mesh, contours, res.paths, int( oldEdgesSize / 2 ), sortData );
    return res;
}

// triangulates the hole or the face to the left of (e); a face stays as one of the triangles with its id (and its mapping),
// the other triangles and all new edges get new ids mapped to oldFace
void executeTriangulateContourPlan( Mesh& mesh, EdgeId e, HoleFillPlan& plan, FaceId oldFace, FaceMap* new2OldMap, NewEdgesMap* new2OldEdgeMap )
{
    const auto fsz0 = mesh.topology.faceSize();
    const auto uesz0 = mesh.topology.undirectedEdgeSize();
    executeHoleFillPlan( mesh, e, plan );
    if ( new2OldMap )
    {
        assert( oldFace.valid() );
        const auto fsz = mesh.topology.faceSize();
        new2OldMap->autoResizeSet( FaceId{ fsz0 }, fsz - fsz0, oldFace );
    }
    if ( new2OldEdgeMap )
    {
        assert( oldFace.valid() );
        for ( int ue = int( uesz0 ); ue < int( mesh.topology.undirectedEdgeSize() ); ++ue )
            new2OldEdgeMap->map[UndirectedEdgeId( ue )] = oldFace;
    }
}

void triangulateContour( Mesh& mesh, EdgeId e, FaceId oldFace, FaceMap* new2OldMap, NewEdgesMap* new2OldEdgeMap )
{
    auto plan = getPlanarHoleFillPlan( mesh, e );
    executeTriangulateContourPlan( mesh, e, plan, oldFace, new2OldMap, new2OldEdgeMap );
}

// a face of the mesh that contours go inside, with its sides before the cut
struct CutFace
{
    FaceId f;
    std::array<EdgeId, 3> edges; // counterclockwise, before the cut
    ThreeVertIds verts; // verts[i] = org( edges[i] )
};

// face f with its sides before the cut changes their topology (the faces that doPreCutMesh removed have their edges in vertFaces)
CutFace cutFace( const MeshTopology& topology, FaceId f, const HashMap<FaceId, std::array<EdgeId, 3>>* vertFaces = nullptr )
{
    CutFace res{ f, vertFaces ? getAt( *vertFaces, f ) : std::array<EdgeId, 3>{} };
    if ( !res.edges[0] )
        topology.getTriEdges( f, res.edges[0], res.edges[1], res.edges[2] );
    for ( int k = 0; k < 3; ++k )
        res.verts[k] = topology.org( res.edges[k] );
    return res;
}

// finds the faces of lone contours, sorted, before the cut changes their topology;
// a lone contour is inside one face crossing none of its edges (e.g. where a tip of the other mesh pokes through it),
// so it is an island in the hole of its face, or a slit if it is open
Vector<CutFace> findLoneFaces( const MeshTopology& topology, const OneMeshContours& contours )
{
    Vector<FaceId> faces;
    for ( const auto& c : contours )
    {
        if ( c.intersections.size() > 1 && std::all_of( c.intersections.begin(), c.intersections.end(),
            [] ( const OneMeshIntersection& i ) { return i.isFace(); } ) )
            faces.push_back( c.intersections.front().face() );
    }
    std::sort( faces.begin(), faces.end() );
    faces.erase( std::unique( faces.begin(), faces.end() ), faces.end() );
    Vector<CutFace> res( faces.size() );
    for ( int i = 0; i < faces.size(); ++i )
        res[i] = cutFace( topology, faces[i] );
    return res;
}

// the unit normal of a triangle of the mesh, or zero if its corners are on one line: the corners in doubles give a normal free of the rounding
// of the points inside the triangle, which a sum over them would add; normalized before the conversion to float, which could flush it
// to zero or overflow at extreme scales
Vector3f cornersNormal( const Mesh& mesh, const ThreeVertIds& verts )
{
    const auto& p = mesh.points;
    const auto normal = dirDblArea( Triangle3d{ Vector3d( p[verts[0]] ), Vector3d( p[verts[1]] ), Vector3d( p[verts[2]] ) } );
    return normal == Vector3d() ? Vector3f() : Vector3f( normal.normalized() );
}

// the exact definitions of the vertices on the hole loops of the faces that contours go inside, consistent with the boolean,
// if sortData is given
struct ExactCutPoints
{
    const Mesh& mesh;
    const OneMeshContours& contours;
    const SortIntersectionsData* sortData;
    // the first vertex at a crossing of the paths (see insertCrossings), after all the vertices of the cut
    VertId firstCrossing;
    // the contour point of every vertex of the paths inside the faces, as {contour, point}
    HashMap<VertId, std::pair<int, int>> vertInters;
    // the definition of every vertex at a crossing of the paths, from firstCrossing on
    Vector<PreciseCutPoint> crossings;

    // the definition of vertex v on the loops of face cf with precise corners tri
    PreciseCutPoint point( const CutFace& cf, const std::array<PreciseVertCoords, 3>& tri, VertId v ) const
    {
        if ( v >= firstCrossing )
            return crossings[v - firstCrossing];
        const auto it = vertInters.find( v );
        if ( it == vertInters.end() )
        {
            PreciseCutPoint res;
            res.seg[0] = preciseOwnVert( v, mesh, *sortData ); // a corner of the face
            return res;
        }
        return preciseCutPoint( mesh, contours, it->second.first, it->second.second, cf.edges, tri, *sortData );
    }

    // whether v can be a vertex on the loops of face cf: a corner of it, a point on its side, or a point inside it
    bool isPointOf( const CutFace& cf, VertId v ) const
    {
        const auto isCorner = [&] ( VertId u ) { return u == cf.verts[0] || u == cf.verts[1] || u == cf.verts[2]; };
        const auto it = vertInters.find( v );
        if ( it == vertInters.end() )
            return isCorner( v );
        const auto& in = contours.intersection( it->second.first, it->second.second );
        if ( in.isEdge() )
            return std::any_of( cf.edges.begin(), cf.edges.end(), [&] ( EdgeId s ) { return s.undirected() == in.edge().undirected(); } );
        if ( in.isFace() )
            return in.face() == cf.f;
        return isCorner( in.vert() );
    }

    // the triangle of the other mesh along whose plane contour c goes inside a face from its point j to point j + 1, invalid if unknown:
    // the one common to both points, of the triangle that a side of the face crosses at a point or the two of the edge crossing the face there
    FaceId cutTriangle( int c, int j ) const
    {
        const auto& otherTopology = sortData->otherMesh.topology;
        auto trianglesAt = [&] ( int k ) -> std::array<FaceId, 2>
        {
            const auto& in = contours.intersection( c, k );
            const auto& et = sortData->contours[c][k];
            if ( in.isEdge() )
                return { et.tri(), FaceId{} };
            if ( in.isFace() )
                return { otherTopology.left( et.edge ), otherTopology.right( et.edge ) };
            return {}; // a vertex of the face
        };
        const auto a = trianglesAt( j ), b = trianglesAt( j + 1 );
        for ( auto t : a )
            if ( t && ( t == b[0] || t == b[1] ) )
                return t;
        // a mesh vertex at one end that is a corner of a triangle at the other end too, for the predicates: as where selfBoolean
        // closes a contour through a fold vertex, which both sheets share, while the other mesh is the same one
        for ( auto [k, ts] : { std::pair{ j, b }, std::pair{ j + 1, a } } )
        {
            const auto v = contours.intersection( c, k ).vert();
            if ( !v )
                continue;
            const auto id = preciseOwnVert( v, mesh, *sortData ).id;
            for ( auto t : ts )
                if ( t )
                    for ( const auto& corner : preciseOtherTri( t, *sortData ) )
                        if ( corner.id == id )
                            return t;
        }
        return {};
    }
};

// the hole loops through the given edges, skipping the edges with a face on the left and those already in loops, which it marks in inLoops
EdgeLoops holeLoops( const MeshTopology& topology, const EdgePath& edges, EdgeBitSet& inLoops )
{
    EdgeLoops res;
    for ( auto e : edges )
    {
        if ( topology.left( e ) || inLoops.test( e ) )
            continue;
        auto& loop = res.emplace_back();
        for ( auto le : leftRing( topology, e ) )
        {
            inLoops.set( le );
            loop.push_back( le );
        }
    }
    return res;
}

// the holes of faces that contours go inside
struct FaceHoles
{
    Vector<EdgePath> edges; // the path edges inside every face, with the face on the left, and a side of it if it was removed here
    Vector<EdgeLoops> loops; // the boundaries of the hole of every face
    BitSet removedHere; // the faces that no other contour removed, to put back if their plans fail
};

// removes the faces that no other contour removed, and finds the holes of all of them; sets the contour points at the ends of the path edges
// in exact, and every path edge in edgeCuts if given, with its cut triangle (see ExactCutPoints::cutTriangle) if exact has sortData
FaceHoles makeFaceHoles( MeshTopology& topology, const Vector<CutFace>& faces, const PreCutResult& preRes, UndirectedEdgeId firstNewEdge,
    ExactCutPoints& exact, HashMap<UndirectedEdgeId, FaceId>* edgeCuts = nullptr )
{
    FaceHoles res{ Vector<EdgePath>( faces.size() ), Vector<EdgeLoops>( faces.size() ), BitSet( faces.size() ) };
    for ( int i = 0; i < preRes.paths.size(); ++i )
    {
        // pk is the contour point at the origin of path edge j: j until insertCrossings splits edges, whose pieces then share it;
        // a path edge is invalid where doPreCutMesh found no old edge, and is in no face then
        for ( int j = 0, k = 0; j < preRes.paths[i].size(); ++j )
        {
            const auto e = preRes.paths[i][j];
            const auto pk = k;
            if ( !e || topology.dest( e ) < exact.firstCrossing )
                ++k;
            const auto f = preRes.oldFaces( i )[j].left;
            const auto it = std::lower_bound( faces.begin(), faces.end(), f, [] ( const CutFace& cf, FaceId g ) { return cf.f < g; } );
            if ( it == faces.end() || it->f != f )
                continue;
            auto& edges = res.edges[it - faces.begin()];
            edges.push_back( e );
            if ( e.undirected() >= firstNewEdge ) // a new edge is inside the face, while an old one has it on the left only
                edges.push_back( e.sym() );
            exact.vertInters[topology.org( e )] = { i, pk };
            exact.vertInters[topology.dest( e )] = { i, pk + 1 };
            if ( edgeCuts )
                ( *edgeCuts )[e.undirected()] = exact.sortData ? exact.cutTriangle( i, pk ) : FaceId{};
        }
    }

    EdgeBitSet inLoops( topology.edgeSize() );
    for ( int i = 0; i < faces.size(); ++i )
    {
        const auto& cf = faces[i];
        if ( topology.hasFace( cf.f ) ) // no other contour removed it
        {
            topology.setLeft( cf.edges[0], {} );
            res.edges[i].push_back( cf.edges[0] );
            res.removedHere.set( i );
        }
        res.loops[i] = holeLoops( topology, res.edges[i], inLoops );
    }
    return res;
}

// the coordinates of the vertices on the loops of face cf for the float predicates with the sides moved outward: a face point on a side
// in floats can be outside the face for the sweep, whose exact predicates tell it from the side by the ids, and then its edge crosses the side;
// the corners and the contour points on the sides (the vertices of the loops but the face points and the crossings, see isPointOf) are scaled
// from the center of the corners, which moves every side out by at least 4 * FLT_EPSILON times the largest corner coordinate on the axes
// that the predicates keep, and by at least 1/sqrt(3) of that in their projection, so that a face point up to about 1.5 ulps of that coordinate
// off a side is strictly inside; every point moves by up to maxCenterToCorner / minCenterToSide times as much, also along the sides, which
// turns the inner edges, so a face where that ratio is above 8 gets none (an empty function), as does one where the scale is above 1/16
// (a few dozen float ulps across): with both bounds, no point moves by more than half the smallest center-to-side distance
std::function<Vector3d( VertId )> movedSidesPoints( const Mesh& mesh, const CutFace& cf, const Vector3f& normal, const ExactCutPoints& exact )
{
    const auto axes = PlanarTriangulation::projectionAxes( normal );
    const Triangle3d t{ Vector3d( mesh.points[cf.verts[0]] ), Vector3d( mesh.points[cf.verts[1]] ), Vector3d( mesh.points[cf.verts[2]] ) };
    const auto center = ( t[0] + t[1] + t[2] ) / 3.0;
    double maxSide = 0, maxAbs = 0, maxCenterToCorner = 0;
    for ( int i = 0; i < 3; ++i )
    {
        maxSide = std::max( maxSide, ( t[( i + 1 ) % 3] - t[i] ).length() );
        maxAbs = std::max( { maxAbs, std::abs( t[i][axes.x] ), std::abs( t[i][axes.y] ) } );
        maxCenterToCorner = std::max( maxCenterToCorner, ( t[i] - center ).length() );
    }
    const double minCenterToSide = dblArea( t ) / ( 3 * maxSide );
    const double scale = 4 * std::numeric_limits<float>::epsilon() * maxAbs / minCenterToSide;
    if ( maxCenterToCorner > 8 * minCenterToSide || scale > 1.0 / 16 )
        return {};
    return [&mesh, &exact, center, scale] ( VertId v )
    {
        const Vector3d p( mesh.points[v] );
        const auto it = exact.vertInters.find( v );
        const bool inside = v >= exact.firstCrossing
            || ( it != exact.vertInters.end() && exact.contours.intersection( it->second.first, it->second.second ).isFace() );
        return inside ? p : p + ( p - center ) * scale;
    };
}

// adds the chords that split the holes of the faces (bounded by all their loops together) in monotone parts, on the exact predicates
// consistent with the boolean if exact has sortData; the faces where that fails are added to badFaces, and put back if removed here
void addMonotoneChords( Mesh& mesh, const Vector<CutFace>& faces, const Vector<EdgeLoops>& faceLoops, const BitSet& removedHere,
    const ExactCutPoints& exact, NewEdgesMap* new2OldEdgeMap, FaceBitSet& badFaces )
{
    // the faces are independent, so plan them in parallel
    Vector<std::optional<HoleFillPlan>> plans( faces.size() );
    ParallelFor( plans, [&] ( size_t i )
    {
        const auto& cf = faces[i];
        const auto& loops = faceLoops[i];
        if ( exact.sortData )
        {
            const auto tri = preciseOwnTri( cf.verts, mesh, *exact.sortData );
            plans[i] = PlanarTriangulation::getMonotonePlan( mesh, loops, tri, [&] ( VertId v ) { return exact.point( cf, tri, v ); } );
            return;
        }
        // the loops go counterclockwise around the normal of the face, of which only the dominant component and its sign matter
        const auto normal = cornersNormal( mesh, cf.verts );
        // corners on one line give no normal, so no plane to connect the islands in: the plan stays empty, and the face is reported
        if ( normal == Vector3f() )
            return;
        const auto toInt = faceToInt( mesh, cf.verts );
        plans[i] = PlanarTriangulation::getMonotonePlan( mesh, loops, [&] ( VertId v ) { return toInt( mesh.points[v] ); } );
        // a face point on a side in floats can be outside the face for the sweep (see movedSidesPoints): once more with the sides moved outward
        if ( !plans[i] || plans[i]->items.empty() )
            if ( const auto pointOf = movedSidesPoints( mesh, cf, normal, exact ) )
                plans[i] = PlanarTriangulation::getMonotonePlan( mesh, loops, [&] ( VertId v ) { return toInt( pointOf( v ) ); } );
    } );

    for ( int i = 0; i < faces.size(); ++i )
    {
        auto& plan = plans[i];
        // every island or slit needs a chord to the rest of its face, so a plan without any leaves them unconnected
        // (as where the cut of a side has already filled the face again, ending an open contour on that side)
        if ( plan && !plan->items.empty() && isFillingMultipleEdgeFree( mesh.topology, *plan ) )
            executeTriangulateContourPlan( mesh, faceLoops[i].front().front(), *plan, faces[i].f, nullptr, new2OldEdgeMap );
        else
        {
            badFaces.autoResizeSet( faces[i].f );
            // the holes to fill are found by the cut paths, and the old sides of the face have none, so the face is put back;
            // no chord of it was added, so its old sides still make its ring
            if ( removedHere.test( i ) )
                mesh.topology.setLeft( faces[i].edges[0], faces[i].f );
        }
    }
}

// connects the islands of lone contours with the rest of the holes of their faces by the chords that split the holes in monotone parts,
// found on the exact predicates consistent with the boolean if exact has sortData (also the holes passing a crossing twice, see insertCrossings);
// the faces where that fails are added to badFaces and stay in the mesh unless another contour removed them
void connectLoneContours( Mesh& mesh, const Vector<CutFace>& loneFaces, const PreCutResult& preRes, UndirectedEdgeId firstNewEdge,
    ExactCutPoints& exact, NewEdgesMap* new2OldEdgeMap, FaceBitSet& badFaces )
{
    if ( loneFaces.empty() )
        return;
    MR_TIMER;

    const auto holes = makeFaceHoles( mesh.topology, loneFaces, preRes, firstNewEdge, exact );
    addMonotoneChords( mesh, loneFaces, holes.loops, holes.removedHere, exact, new2OldEdgeMap, badFaces );
}

// splits both edges (without faces) of every crossing at one new vertex shared by them, in the order that findCrossings gives (along every edge);
// adds the pieces of every split edge to `pieces` in the order along the edge, the last one keeping the id of the edge
void splitCrossings( Mesh& mesh, const Vector<EdgePair>& crossings, FaceId oldFace, HashMap<UndirectedEdgeId, EdgePath>& pieces,
    NewEdgesMap* new2OldEdgeMap )
{
    auto& tp = mesh.topology;
    // the points of the new vertices, which splitEdge adds in this order: in the middle of the closest points of the edges, before they change
    VertId v( tp.vertSize() );
    for ( const auto& [a, b] : crossings )
    {
        const auto cp = findTwoLineSegmClosestPoints( LineSegm3d( mesh.edgeSegment( a ) ), LineSegm3d( mesh.edgeSegment( b ) ) );
        mesh.points.autoResizeAt( v++ ) = Vector3f( 0.5 * ( cp.a + cp.b ) );
    }

    for ( const auto& [lower, upper] : crossings )
    {
        assert( !tp.isInnerOrBdEdge( lower ) && !tp.isInnerOrBdEdge( upper ) );
        // the lower edge leaves its origin to a new piece, and both go in between the pieces of the upper edge at the new vertex: counterclockwise,
        // the upper edge to its destination, the lower edge to its destination, the upper edge to its origin, the lower edge to its origin
        const EdgeId upperPiece = tp.splitEdge( upper );
        const EdgeId lowerPiece = tp.makeEdge();
        tp.splice( lower, lowerPiece );
        tp.splice( tp.prev( lower ), lower );
        tp.splice( upper, lower );
        tp.splice( upperPiece.sym(), lowerPiece.sym() );
        for ( auto [e, piece] : { EdgePair{ upper, upperPiece }, EdgePair{ lower, lowerPiece } } )
        {
            if ( new2OldEdgeMap )
                new2OldEdgeMap->map[piece.undirected()] = oldFace;
            auto& ps = pieces[e.undirected()];
            if ( ps.empty() )
                ps.push_back( e ); // the last piece
            ps.insert( ps.end() - 1, piece );
        }
    }
}

// replaces every split edge of the paths by its pieces, which take the old faces of the edge
void insertPieces( PreCutResult& preRes, const HashMap<UndirectedEdgeId, EdgePath>& pieces )
{
    if ( pieces.empty() )
        return;
    PathsOldFaces oldEdgesInfo;
    Vector<int> offsets( preRes.paths.size() + 1 );
    for ( int i = 0; i < preRes.paths.size(); ++i )
    {
        auto& path = preRes.paths[i];
        const auto* oldFaces = preRes.oldFaces( i );
        EdgePath newPath;
        for ( int j = 0; j < path.size(); ++j )
        {
            const auto e = path[j];
            const auto it = e ? pieces.find( e.undirected() ) : pieces.end();
            if ( it == pieces.end() )
                newPath.push_back( e );
            else if ( it->second.back() == e ) // the pieces go along the last one, which keeps the id of the edge
                newPath.insert( newPath.end(), it->second.begin(), it->second.end() );
            else
                for ( auto p = it->second.rbegin(); p != it->second.rend(); ++p )
                    newPath.push_back( p->sym() );
            oldEdgesInfo.resize( offsets[i] + newPath.size(), oldFaces[j] );
        }
        path = std::move( newPath );
        offsets[i + 1] = int( oldEdgesInfo.size() );
    }
    preRes.oldEdgesInfo = std::move( oldEdgesInfo );
    preRes.pathOffsets = std::move( offsets );
    preRes.offsets = &preRes.pathOffsets;
    preRes.orderedPathEdges = false;
}

// splits the path edges inside the given faces (where contours cross, see findCrossingFaces) at new vertices shared by the crossing paths,
// found on the exact predicates if exact has sortData, or on the float ones otherwise; puts the pieces in the paths and the definitions
// of the new vertices in exact, removes the split faces from badFaces, and adds a face where a hole passes a new vertex twice to the sorted
// loneFaces, for connectLoneContours to split its holes in monotone parts; a face where an edge of the paths crosses a side or the predicates
// fail stays as it is
void insertCrossings( Mesh& mesh, const Vector<CutFace>& faces, PreCutResult& preRes, UndirectedEdgeId firstNewEdge,
    ExactCutPoints& exact, NewEdgesMap* new2OldEdgeMap, Vector<CutFace>& loneFaces, FaceBitSet& badFaces )
{
    MR_TIMER;
    auto& tp = mesh.topology;
    const auto* sortData = exact.sortData;
    HashMap<UndirectedEdgeId, FaceId> edgeCuts;
    const auto holes = makeFaceHoles( tp, faces, preRes, firstNewEdge, exact, &edgeCuts );
    auto cutOf = [&] ( UndirectedEdgeId ue )
    {
        const auto t = getAt( edgeCuts, ue );
        return t ? preciseOtherTri( t, *sortData ) : std::array<PreciseVertCoords, 3>{}; // invalid ids for an edge along a side
    };

    // the faces are independent, so find their crossings in parallel
    Vector<std::optional<Vector<EdgePair>>> crossings( faces.size() );
    ParallelFor( crossings, [&] ( size_t k )
    {
        const auto& cf = faces[k];
        const auto& loops = holes.loops[k];
        for ( const auto& loop : loops )
            for ( auto e : loop )
                if ( !exact.isPointOf( cf, tp.org( e ) ) )
                    return;
        if ( sortData )
        {
            const auto tri = preciseOwnTri( cf.verts, mesh, *sortData );
            crossings[k] = PlanarTriangulation::findCrossings( mesh, loops, tri, [&] ( VertId v ) { return exact.point( cf, tri, v ); }, cutOf );
            return;
        }
        // as in addMonotoneChords; the float sweep takes the sides as other edges, so a crossing with a side (or a path along it) leaves the face as it is
        const auto normal = cornersNormal( mesh, cf.verts );
        if ( normal == Vector3f() )
            return;
        auto inside = [&] ( EdgeId e ) { return e.undirected() >= firstNewEdge && edgeCuts.contains( e.undirected() ); };
        auto insideOnly = [&] ( const std::optional<Vector<EdgePair>>& r )
        {
            return r && std::all_of( r->begin(), r->end(), [&] ( const EdgePair& p ) { return inside( p.first ) && inside( p.second ); } );
        };
        const auto toInt = faceToInt( mesh, cf.verts );
        auto res = PlanarTriangulation::findCrossings( mesh, loops, [&] ( VertId v ) { return toInt( mesh.points[v] ); } );
        // a face point on a side in floats can be outside the face for the sweep, so that its edge crosses the side (see movedSidesPoints)
        // or goes around a corner not as in the mesh: once more with the sides moved outward
        if ( !insideOnly( res ) )
            if ( const auto pointOf = movedSidesPoints( mesh, cf, normal, exact ) )
                res = PlanarTriangulation::findCrossings( mesh, loops, [&] ( VertId v ) { return toInt( pointOf( v ) ); } );
        if ( insideOnly( res ) )
            crossings[k] = std::move( res );
    } );

    HashMap<UndirectedEdgeId, EdgePath> pieces;
    const auto numLone = loneFaces.size();
    for ( int k = 0; k < faces.size(); ++k )
    {
        // a face of lone contours only stays until connectLoneContours, which removes it again
        if ( holes.removedHere.test( k ) )
            tp.setLeft( faces[k].edges[0], faces[k].f );
        if ( !crossings[k] || crossings[k]->empty() )
            continue;
        const VertId firstVert( tp.vertSize() );
        splitCrossings( mesh, *crossings[k], faces[k].f, pieces, new2OldEdgeMap );
        badFaces.reset( faces[k].f );
        if ( sortData )
            for ( const auto& [a, b] : *crossings[k] )
                exact.crossings.push_back( { .tri = cutOf( a.undirected() ), .tri2 = cutOf( b.undirected() ) } );
        // a hole passing a new vertex twice, as the part of a face around a loop of a contour crossing itself does at the crossing
        // (the faces of lone contours only are in loneFaces already)
        auto passesTwice = [&]
        {
            for ( auto v = firstVert; v < tp.vertSize(); ++v )
                for ( auto e : orgRing( tp, v ) )
                    for ( auto le : leftRing( tp, e ) )
                        if ( le != e && tp.org( le ) == v )
                            return true;
            return false;
        };
        if ( !holes.removedHere.test( k ) && passesTwice() )
            loneFaces.push_back( faces[k] );
    }
    insertPieces( preRes, pieces );

    // the planar fill of the holes cannot tell apart the two corners of a hole at a vertex that it passes twice (the float points can even
    // coincide there), unlike the monotone split; where that fails, the face falls back to the planar fill
    // of its split crossings, which can leave a face that is no triangle (as without the monotone split), and connectLoneContours reports it
    if ( loneFaces.size() == numLone )
        return;
    std::inplace_merge( loneFaces.begin(), loneFaces.begin() + numLone, loneFaces.end(), [] ( const CutFace& a, const CutFace& b ) { return a.f < b.f; } );
    loneFaces.erase( std::unique( loneFaces.begin(), loneFaces.end(), [] ( const CutFace& a, const CutFace& b ) { return a.f == b.f; } ), loneFaces.end() );
}

[[maybe_unused]] void debugSortingInfo( EdgeId baseE,
                       const EdgeData& edgeData,
                       const std::vector<int>& res,
                       const std::vector<float>& dotProds,
                       const SortIntersectionsData* sortData )
{
    if ( edgeData.size() > 1 )
    {
        bool edgeInfoPrinted{false};
        for ( int i = 0; i + 1 < res.size(); ++i )
            //if ( dotProds[res[i]] == dotProds[res[i + 1]] )
        {
            if ( !edgeInfoPrinted )
            {
                spdlog::info( "Edge {}", (int)baseE );
                edgeInfoPrinted = true;
            }
            if ( sortData )
            {
                FaceId f1 = sortData->contours[edgeData[res[i]].interOnEdge.contourId][edgeData[res[i]].interOnEdge.intersectionId].tri();
                FaceId f2 = sortData->contours[edgeData[res[i + 1]].interOnEdge.contourId][edgeData[res[i + 1]].interOnEdge.intersectionId].tri();

                auto sharedEdge = sortData->otherMesh.topology.sharedEdge( f1, f2 );
                spdlog::info( "  {}", dotProds[res[i + 1]] - dotProds[res[i]] );
                spdlog::info( "   shared: ", (int)sharedEdge );
            }
        }
    }
}

enum class CompareResult
{
    Less,
    Unknown,
    Greater
};

/// compare intersections of two triangles with one edge along that edge;
/// returns Unknown only if both triangles share the same 3 vertices
CompareResult compareEdgeTrisIntersections( EdgeId intersectedEdge, const Mesh& mesh, const SortIntersectionsData& sortData,
    FaceId fl, FaceId fr )
{
    assert( fl != fr );

    const auto& otherTopology = sortData.otherMesh.topology;
    auto vsl = otherTopology.getTriVerts( fl );
    std::sort( vsl.begin(), vsl.end() );
    auto vsr = otherTopology.getTriVerts( fr );
    std::sort( vsr.begin(), vsr.end() );
    if ( vsl == vsr )
        return CompareResult::Unknown;

    std::array<PreciseVertCoords, 8> preciseVerts
    {
        preciseOwnVert( mesh.topology.org( intersectedEdge ), mesh, sortData ),
        preciseOwnVert( mesh.topology.dest( intersectedEdge ), mesh, sortData ),
        preciseOtherVert( vsl[0], sortData ),
        preciseOtherVert( vsl[1], sortData ),
        preciseOtherVert( vsl[2], sortData ),
        preciseOtherVert( vsr[0], sortData ),
        preciseOtherVert( vsr[1], sortData ),
        preciseOtherVert( vsr[2], sortData )
    };
    return segmentIntersectionOrder( preciseVerts ) ? CompareResult::Less : CompareResult::Greater;
}

/// compare intersections of two triangles with one edge along that edge;
/// if both triangles share the same 3 vertices then goes along the contours to other intersection in hope to resolve the ambiguity
CompareResult comparePropagateEdgeTrisIntersections( EdgeId intersectedEdge, const Mesh& mesh, const SortIntersectionsData& sortData,
     const EdgeIntersectionData& l, const EdgeIntersectionData& r )
{
    const auto & il = l.interOnEdge;
    const auto & ir = r.interOnEdge;
    const auto& lContour = sortData.contours[il.contourId];
    const auto& rContour = sortData.contours[ir.contourId];

    FaceId fl = lContour[il.intersectionId].tri();
    FaceId fr = rContour[ir.intersectionId].tri();
    const EdgeId el = lContour[il.intersectionId].edge;
    const EdgeId er = rContour[ir.intersectionId].edge;
    assert( el.undirected() == intersectedEdge.undirected() );
    assert( er.undirected() == intersectedEdge.undirected() );
    auto res = compareEdgeTrisIntersections( intersectedEdge, mesh, sortData, fl, fr );
    if ( res != CompareResult::Unknown )
        return res;

    const auto& tp = mesh.topology;

    bool edgeATriB = lContour[il.intersectionId].isEdgeATriB();
    bool sameContour = il.contourId == ir.contourId;
    int stepRight = el == er ? 1 : -1;

    // finds next/prev intersection on edge in the contour
    auto getNextPrev = [&] ( IntersectionId interData, IntersectionId stopInter, bool left, bool next )->IntersectionId
    {
        const auto& contour = left ? lContour : rContour;
        bool closed = isClosed( contour );
        int step = left ? 1 : stepRight;
        if ( !next )
            step *= -1;
        IntersectionId nextL = interData;
        int size = int( contour.size() );
        for ( ;;)
        {
            int nextIndex = nextL + step;
            if ( !closed && ( nextIndex < 0 || nextIndex >= size ) )
                return {}; // reached end of non closed contour
            nextL = IntersectionId( ( nextIndex + size ) % size );
            if ( closed && nextL + 1 == size )
                continue;
            if ( nextL == stopInter )
                return {}; // reached stop intersection in the contour
            if ( contour[nextL].isEdgeATriB() == edgeATriB )
                return nextL; // return next/prev intersection (on edge)
        }
    };

    bool tryNext = true;
    bool tryPrev = true;

    IntersectionId lNext = il.intersectionId;
    IntersectionId rNext = ir.intersectionId;
    IntersectionId lPrev = il.intersectionId;
    IntersectionId rPrev = ir.intersectionId;
    EdgeId lastCommonEdgeNext = intersectedEdge;
    EdgeId lastCommonEdgePrev = intersectedEdge;
    // check if next/prev intersection can determine sort
    auto checkOther = [&] ( bool next )->CompareResult
    {
        auto& tryThis = next ? tryNext : tryPrev;
        assert( tryThis );

        const auto startL = next ? lNext : lPrev;
        const auto startR = next ? rNext : rPrev;

        auto& lOtherRef = next ? lNext : lPrev;
        auto& rOtherRef = next ? rNext : rPrev;
        auto& lastCommonEdgeRef = next ? lastCommonEdgeNext : lastCommonEdgePrev;
        auto otherL = getNextPrev( lOtherRef, sameContour ? rOtherRef : lOtherRef, true, next );
        if ( !otherL )
        {
            tryThis = false; // terminal (end of contour reached)
            return CompareResult::Unknown;
        }
        auto otherR = getNextPrev( rOtherRef, sameContour ? lOtherRef : rOtherRef, false, next );
        if ( !otherR )
        {
            tryThis = false; // terminal (end of contour reached)
            return CompareResult::Unknown;
        }
        lOtherRef = otherL;
        rOtherRef = otherR;
        auto otherEL = lContour[lOtherRef].edge.undirected();
        auto otherER = rContour[rOtherRef].edge.undirected();
        bool lReturned = otherEL == lastCommonEdgeRef.undirected();
        bool rReturned = otherER == lastCommonEdgeRef.undirected();
        if ( lReturned || rReturned )
        {
            // if one of candidates return - terminal, but still can be determined
            tryThis = false; // terminal
            // if both of candidates return to base edge sort cannot be determined
            if ( lReturned && rReturned )
                return CompareResult::Unknown;

            FaceId fl;
            FaceId fr;
            if ( lReturned )
            {
                fl = lContour[lOtherRef].tri();
                fr = rContour[startR].tri();
            }
            else
            {
                assert( rReturned );
                fl = lContour[startL].tri();
                fr = rContour[rOtherRef].tri();
            }
            return compareEdgeTrisIntersections( lastCommonEdgeRef, mesh, sortData, fl, fr );
        }

        if ( otherEL != otherER )
        {
            // following assert is valid for common two objects boolean case, while for self-boolean it might be violated
            // keeping it for better understanding whats going on here, also might be useful for debugging two objects boolean failures

            //assert(
            //    ( otherEL == tp.next( lastCommonEdgeRef ).undirected() && otherER == tp.prev( lastCommonEdgeRef.sym() ).undirected() ) ||
            //    ( otherER == tp.next( lastCommonEdgeRef ).undirected() && otherEL == tp.prev( lastCommonEdgeRef.sym() ).undirected() ) ||
            //    ( otherEL == tp.prev( lastCommonEdgeRef ).undirected() && otherER == tp.next( lastCommonEdgeRef.sym() ).undirected() ) ||
            //    ( otherER == tp.prev( lastCommonEdgeRef ).undirected() && otherEL == tp.next( lastCommonEdgeRef.sym() ).undirected() ) );

            // determined condition, intersections leave face in different edges (not returned)
            if ( otherEL == tp.next( lastCommonEdgeRef ).undirected() || otherEL == tp.prev( lastCommonEdgeRef ).undirected() )
                return sortData.isOtherA ? CompareResult::Less : CompareResult::Greater; // terminal
            else if ( otherER == tp.next( lastCommonEdgeRef ).undirected() || otherER == tp.prev( lastCommonEdgeRef ).undirected() )
                return sortData.isOtherA ? CompareResult::Greater : CompareResult::Less; // terminal
            else
            {
                // TODO: support this case
                // we can be here only if doing self-boolean of non-closed contour passing through vertex
                tryThis = false; // for now just terminate, for simplicity
                return CompareResult::Unknown;
            }
        }

        // undetermined condition, but not terminal (intersections leave face in same edge (not returned))
        assert( otherEL == otherER && !lReturned && !rReturned );
        if ( otherEL == tp.next( lastCommonEdgeRef ).undirected() )
            lastCommonEdgeRef = tp.next( lastCommonEdgeRef );
        else if ( otherEL == tp.prev( lastCommonEdgeRef ).undirected() )
            lastCommonEdgeRef = tp.prev( lastCommonEdgeRef );
        else if ( otherEL == tp.prev( lastCommonEdgeRef.sym() ).undirected() )
            lastCommonEdgeRef = tp.prev( lastCommonEdgeRef.sym() ).sym();
        else
            lastCommonEdgeRef = tp.next( lastCommonEdgeRef.sym() ).sym();

        FaceId fl = lContour[lOtherRef].tri();
        FaceId fr = rContour[rOtherRef].tri();

        if ( fl == fr )
            return CompareResult::Unknown; // go next if we came to same intersection 

        return compareEdgeTrisIntersections( lastCommonEdgeRef, mesh, sortData, fl, fr );

    };
    bool lPassedFullRing = false;
    bool rPassedFullRing = false;
    res = CompareResult::Unknown;
    for ( ; tryNext || tryPrev; )
    {
        if ( tryNext )
            res = checkOther( true );
        if ( res != CompareResult::Unknown )
            return res;
        if ( tryPrev )
            res = checkOther( false );
        if ( res != CompareResult::Unknown )
            return res;

        if ( !lPassedFullRing && ( lNext == il.intersectionId || lPrev == il.intersectionId ) )
            lPassedFullRing = true;
        if ( !rPassedFullRing && ( rNext == ir.intersectionId || rPrev == ir.intersectionId ) )
            rPassedFullRing = true;

        if ( lPassedFullRing && rPassedFullRing )
            return CompareResult::Unknown; // both contours passed a round, so break infinite loop
    }

    return res;
}

// whether intersection l is before intersection r along edge e (both on it)
bool lessAlongEdge( const Mesh& mesh, const SortIntersectionsData* sortData, EdgeId e,
    const EdgeIntersectionData& l, const EdgeIntersectionData& r )
{
    const auto& il = l.interOnEdge;
    const auto& ir = r.interOnEdge;
    if ( il.contourId == ir.contourId && il.intersectionId == ir.intersectionId )
        return false;
    if ( sortData )
    {
        const auto res = comparePropagateEdgeTrisIntersections( e, mesh, *sortData, l, r );
        if ( res != CompareResult::Unknown )
            return res == CompareResult::Less;
        assert( mesh.points[l.newVert] == mesh.points[r.newVert] );
        assert( !"cannot compare" );
    }
    else
    {
        // using floating-point coordinates of new vertices
        const Vector3d orgPoint{ mesh.orgPnt( e ) };
        const auto abVec = Vector3d{ mesh.destPnt( e ) } - orgPoint;
        const auto dl = dot( Vector3d{ mesh.points[l.newVert] } - orgPoint, abVec );
        const auto dr = dot( Vector3d{ mesh.points[r.newVert] } - orgPoint, abVec );
        if ( dl != dr )
            return dl < dr;
    }
    // the same order on any number of threads
    return std::tie( il.contourId, il.intersectionId ) < std::tie( ir.contourId, ir.intersectionId );
}

//            ^
//            | top edge
//            |
// <---------- ----------->
// left edge  ^  right edge
//            | bot edge
//            |
// left and right are already connected
void connectEdges( MeshTopology& topology, EdgeId botEdge, EdgeId topEdge, EdgeId leftEdge, EdgeId rightEdge )
{
    assert( botEdge.valid() && topEdge.valid() && ( leftEdge.valid() || rightEdge.valid() ) );

    if ( !leftEdge.valid() )
    {
        topology.splice( rightEdge, topEdge );
        topology.splice( topEdge, botEdge.sym() );
    }
    else if ( !rightEdge.valid() )
    {
        topology.splice( topEdge, leftEdge );
        topology.splice( leftEdge, botEdge.sym() );
    }
    else
    {
        topology.splice( rightEdge, topEdge );
        topology.splice( leftEdge, botEdge.sym() );
    }
}

// the edge to cut, in the direction doPreCutMesh sorted its intersections along
EdgeId baseEdgeOf( const EdgeData& edgeData )
{
    return EdgeId( edgeData.front().oldEdge );
}

// the path edges at the new vertex of i-th intersection on the left and on the right of baseEdge
std::pair<EdgeId, EdgeId> leftRightPathEdges( const MeshTopology& topology, EdgeId baseEdge,
    const EdgeData& edgeData, int i, const OneMeshContours& contours )
{
    const auto& interIndex = edgeData[i].interOnEdge;
    const bool isBaseSym = contours.intersection( interIndex.contourId, interIndex.intersectionId ).edge().sym() == baseEdge;
    EdgeId baseLeft = edgeData[i].orgEdgeInLeftTri;
    EdgeId baseRight = baseLeft.valid() ? topology.next( baseLeft ) : topology.edgePerVertex()[edgeData[i].newVert];
    if ( baseLeft == baseRight )
        baseRight = EdgeId{};
    return isBaseSym ? std::pair{ baseRight, baseLeft } : std::pair{ baseLeft, baseRight };
}

// maps the pieces of the edge to it
void mapEdgePieces( NewEdgesMap& new2OldEdgeMap, EdgeId baseEdge, EdgeId e0,
    const EdgeData& edgeData, const OneMeshContours& contours )
{
    new2OldEdgeMap.splitEdges.autoResizeSet( e0.undirected() );
    new2OldEdgeMap.map[e0.undirected()] = baseEdge;
    for ( int i = 0; i + 1 < edgeData.size(); ++i )
    {
        const auto& interIndex = edgeData[i].interOnEdge;
        const bool isBaseSym = contours.intersection( interIndex.contourId, interIndex.intersectionId ).edge().sym() == baseEdge;
        const EdgeId piece = e0 + 2 * ( i + 1 );
        new2OldEdgeMap.map[piece.undirected()] = isBaseSym ? baseEdge.sym() : baseEdge;
        new2OldEdgeMap.splitEdges.autoResizeSet( piece.undirected() );
    }
}

// removes the faces of the edge, detaches it from its origin and makes its other pieces,
// returns the first of them (at the origin), the next ones are the following edges from makeEdges
EdgeId startCutOneEdge( MeshTopology& topology, EdgeId baseEdge,
    const EdgeData& edgeData, const OneMeshContours& contours, NewEdgesMap* new2OldEdgeMap )
{
    topology.setLeft( baseEdge, FaceId{} );
    topology.setLeft( baseEdge.sym(), FaceId{} );

    EdgeId ePrev = topology.prev( baseEdge );
    if ( ePrev != baseEdge )
        topology.splice( ePrev, baseEdge );
    // baseEdge now becomes the last piece of split edge
    const EdgeId e0 = topology.makeEdges( int( edgeData.size() ) );
    if ( ePrev != baseEdge )
        topology.splice( ePrev, e0 );

    if ( new2OldEdgeMap )
        mapEdgePieces( *new2OldEdgeMap, baseEdge, e0, edgeData, contours );
    return e0;
}

// connects the pieces of the edge with the path edges at its new vertices;
// touches only the pieces and the rings of the new vertices, so different edges can be finished in parallel;
// returns whether all these path edges are on the left of the edge (first), on its right (second)
std::pair<bool, bool> finishCutOneEdge( MeshTopology& topology, EdgeId baseEdge, EdgeId e0,
    const EdgeData& edgeData, const OneMeshContours& contours )
{
    bool isAllLeftOnly = true;
    bool isAllRightOnly = true;
    for ( int i = 0; i < edgeData.size(); ++i )
    {
        auto [leftEdge, rightEdge] = leftRightPathEdges( topology, baseEdge, edgeData, i, contours );
        if ( rightEdge.valid() )
            isAllLeftOnly = false;
        if ( leftEdge.valid() )
            isAllRightOnly = false;
        const EdgeId bot = e0 + 2 * i;
        const EdgeId top = i + 1 < edgeData.size() ? bot + 2 : baseEdge;
        connectEdges( topology, bot, top, leftEdge, rightEdge );
    }
    return { isAllLeftOnly, isAllRightOnly };
}

// cuts one edge and connects all intersecting contours with pieces;
// adds the hole of a removed face that no contour enters, with that face, to toFill
void cutOneEdge( Mesh& mesh,
                 const EdgeData& edgeData, const OneMeshContours& contours,
                 NewEdgesMap* new2OldEdgeMap, Vector<std::pair<EdgeId, FaceId>>& toFill )
{
    assert( !edgeData.empty() );
    const EdgeId baseEdge = baseEdgeOf( edgeData );

    // will need this to restore lost face on first or last intersection (only for open contours)
    FaceId oldLeft = mesh.topology.left( baseEdge );
    FaceId oldRight = mesh.topology.left( baseEdge.sym() );

    const EdgeId e0 = startCutOneEdge( mesh.topology, baseEdge, edgeData, contours, new2OldEdgeMap );
    const auto [isAllLeftOnly, isAllRightOnly] = finishCutOneEdge( mesh.topology, baseEdge, e0, edgeData, contours );

    if ( isAllLeftOnly && oldRight.valid() )
        toFill.push_back( { baseEdge.sym(), oldRight } );
    if ( isAllRightOnly && oldLeft.valid() )
        toFill.push_back( { baseEdge, oldLeft } );
}

// this function cut mesh edge and connects it with result path,
// after it each path edge left and right faces are invalid (they are removed)
void cutEdgesIntoPieces( Mesh& mesh, PreCutResult& preRes, const OneMeshContours& contours,
                         FaceMap* new2OldMap, NewEdgesMap* new2OldEdgeMap )
{
    MR_TIMER;
    auto& inters = preRes.edgeInters;
    // the faces that no contour enters are filled after all edges are cut: if another side of such a face is cut too,
    // a fill at the cut of the first side would give the cut of the other one a new face as the old one
    Vector<std::pair<EdgeId, FaceId>> toFill;
    for ( size_t b = 0; b < inters.size(); )
    {
        auto e = b + 1;
        while ( e < inters.size() && inters[e].oldEdge == inters[b].oldEdge )
            ++e;
        cutOneEdge( mesh, EdgeData( inters.data() + b, e - b ), contours, new2OldEdgeMap, toFill );
        b = e;
    }
    for ( const auto& [e, f] : toFill )
        triangulateContour( mesh, e, f, new2OldMap, new2OldEdgeMap );
}

void prepareFacesMap( const MeshTopology& topology, FaceMap& new2OldMap )
{
    MR_TIMER;
    new2OldMap.resizeNoInit( topology.faceSize() );
    ParallelFor( new2OldMap, [&] ( FaceId f )
    {
        new2OldMap[f] = topology.hasFace( f ) ? f : FaceId{};
    } );
}

// whether a path edge has the same hole on both sides, once findCutHoles has given every hole its own face;
// if none has, getBadFacesAfterCut finds no bad faces
bool hasHoleOnBothSides( const MeshTopology& topology, const PreCutResult& preRes )
{
    MR_TIMER;
    std::atomic<bool> res{ false };
    parallelForContourPieces( *preRes.offsets, [&] ( int c, int k0, int k1 )
    {
        if ( res.load( std::memory_order_relaxed ) )
            return;
        const auto& path = preRes.paths[c];
        const int first = ( *preRes.offsets )[c];
        k1 = std::min( k1, first + int( path.size() ) ); // the last intersection of a contour starts no path edge
        for ( int k = k0; k < k1; ++k )
            if ( preRes.oldEdgesInfo[k].left && topology.left( path[k - first] ) == topology.right( path[k - first] ) )
                return res.store( true, std::memory_order_relaxed );
    } );
    return res;
}

// Checks if cut mesh has valid loops in intersections
// if error occurs returns bad faces bit set, otherwise returns empty one
FaceBitSet getBadFacesAfterCut( const MeshTopology& topology, const PreCutResult& preRes )
{
    MR_TIMER;
    FaceBitSet badFacesBS;
    EdgeBitSet visited( topology.edgeSize() );
    // whether the path from e on through the points of two edges ends at a point of one edge
    auto dangles = [&] ( EdgeId e )
    {
        for ( auto d = e.sym();; )
        {
            const auto n = topology.next( d );
            if ( n == d )
                return true;
            if ( n == e || topology.next( n ) != d )
                return false;
            d = n.sym();
        }
    };
    for ( int pathId = 0; pathId < preRes.paths.size(); ++pathId )
    {
        const auto& path = preRes.paths[pathId];
        for ( int edgeId = 0; edgeId < path.size(); ++edgeId )
        {
            const auto e0 = path[edgeId];
            const auto oldf = preRes.oldFaces( pathId )[edgeId].left;
            if ( !oldf )
                continue;
            if ( visited.test( e0 ) || visited.test( e0.sym() ) )
                continue;
            // the hole meets the sym of a path edge by itself where the path goes along the edge and back (to a touched point
            // or along an edge of the mesh, also around the start of the path: then it ends where it starts, closed or not),
            // and where the edge dangles in the hole (at the end of an open contour inside a face, or in a slit)
            const auto prev = edgeId > 0 ? path[edgeId - 1] : path.back();
            const auto next = edgeId + 1 < path.size() ? path[edgeId + 1] : path.front();
            if ( prev == e0.sym() || next == e0.sym() )
                continue;
            for ( auto e : leftRing( topology, e0 ) )
            {
                visited.set( e );
                if ( e == e0.sym() && !dangles( e0 ) && !dangles( e0.sym() ) )
                    badFacesBS.autoResizeSet( oldf );
            }
        }
    }
    return badFacesBS;
}

// segment i of contour c, from intersection i to i + 1: a new path edge in old face f
struct FaceSegment
{
    FaceId f;
    int c = -1;
    int i = -1;
};

// the buffers of the search in one face, kept for the next face of the thread
struct FaceCrossingsBuffers
{
    Vector<std::pair<VertId, int>> keys; // the vertex of every end of a segment and the end, 2 * segment + k
    Vector<int> defs; // an end at every point
    Vector<TwoVertIds> ends; // the points of every segment
    Vector<Vector2i, VertId> pts; // the integer points without sortData
    std::optional<CutTrianglePredicates> preds; // made on the first face with sortData
    Vector<std::pair<TwoVertIds, Box3f>> boxes; // the ends of every segment and its box
    std::unique_ptr<PlanarTriangulation::ISweepLineCache> cache; // made on the first face that needs it

    // the cache of the sweep, which only a face of more segments than are tested in pairs needs, or one without sortData,
    // whose projected points it keeps
    PlanarTriangulation::ISweepLineCache* sweepCache()
    {
        if ( !cache )
            cache = PlanarTriangulation::makeSweepLineCache();
        return cache.get();
    }
};

// finds the intersections of the contours of a mesh with itself whose points are not the exact ones, as the predicates have them, rounded
// to the integer grid and then to float: mesh vertices, and intersections of an edge in the plane of the triangle, where the perturbation
// of the predicates chooses the exact point on the edge, and the contours can have another one (see findTriangleSegmentIntersectionPreciseInt)
BitSet findNotRoundedIntersections( const OneMeshContours& contours, const SortIntersectionsData& sortData )
{
    MR_TIMER;
    BitSet res( contours.intersections.size() );
    const auto& topology = sortData.otherMesh.topology;
    auto pointOf = [&] ( VertId v ) { return Vector3i64( sortData.converter( sortData.otherMesh.points[v] ) ); };
    forContourPieces( contours.offsets, [&] ( int c, int k0, int k1 )
    {
        for ( int k = k0; k < k1; ++k )
        {
            const auto& et = sortData.contours[c][k - contours.offsets[c]];
            const auto vs = topology.getTriVerts( et.tri() );
            const auto normal = dirDblArea( pointOf( vs[0] ), pointOf( vs[1] ), pointOf( vs[2] ) );
            const auto edgeVec = pointOf( topology.dest( et.edge ) ) - pointOf( topology.org( et.edge ) );
            if ( contours.intersections[k].isVert() || dot( Vector3i64mul( normal ), Vector3i64mul( edgeVec ) ) == 0 )
                res.atomicTestSet( k );
        }
    } );
    return res;
}

// whether the segments of one face surely do not cross, because every two of them without a common end have boxes apart: rounding the exact
// points keeps their order along every axis, so the exact segments are apart too; the predicates would not fail on them either, as they fail only
// on points that coincide; false if the point of an end is not a rounded one (see findNotRoundedIntersections)
bool areSegmentsApart( FaceCrossingsBuffers& buf, const MeshTopology& topology, const OneMeshContours& contours, const PreCutResult& preRes,
    const BitSet& notRounded, std::span<const FaceSegment> segs )
{
    buf.boxes.clear();
    for ( const auto& s : segs )
    {
        const int k = contours.offsets[s.c] + s.i;
        if ( notRounded.test( k ) || notRounded.test( k + 1 ) )
            return false;
        const auto e = preRes.paths[s.c][s.i];
        const TwoVertIds ends{ topology.org( e ), topology.dest( e ) };
        Box3f box;
        box.include( contours.intersections[k].coordinate );
        box.include( contours.intersections[k + 1].coordinate );
        for ( const auto& [ends1, box1] : buf.boxes )
            if ( box.intersects( box1 ) && ends[0] != ends1[0] && ends[0] != ends1[1] && ends[1] != ends1[0] && ends[1] != ends1[1] )
                return false;
        buf.boxes.emplace_back( ends, box );
    }
    return true;
}

// whether two segments of one face cross: with sortData, by the exact predicates consistent with the boolean, a failure of which makes
// the face bad too (they fail only on the points they compare, so a degenerate face may be bad with many segments for the sweep and not
// with a few tested in pairs); without it, by the float coordinates projected along the axis most aligned with the normal of the face,
// and a face with its corners on one line is bad
bool crossesInFace( FaceCrossingsBuffers& buf, const Mesh& mesh, const OneMeshContours& contours, const PreCutResult& preRes,
    const SortIntersectionsData* sortData, std::span<const FaceSegment> segs )
{
    // one id per vertex, so that segments touching at a common end are never tested
    buf.keys.clear();
    for ( int s = 0; s < int( segs.size() ); ++s )
    {
        const auto e = preRes.paths[segs[s].c][segs[s].i];
        buf.keys.emplace_back( mesh.topology.org( e ), 2 * s );
        buf.keys.emplace_back( mesh.topology.dest( e ), 2 * s + 1 );
    }
    std::sort( buf.keys.begin(), buf.keys.end() );
    buf.defs.clear();
    buf.ends.resize( segs.size() );
    for ( size_t x = 0; x < buf.keys.size(); ++x )
    {
        if ( x == 0 || buf.keys[x].first != buf.keys[x - 1].first )
            buf.defs.push_back( buf.keys[x].second );
        buf.ends[buf.keys[x].second / 2][buf.keys[x].second % 2] = VertId( int( buf.defs.size() ) - 1 );
    }
    // every two segments among three points share an end, as two consecutive segments of a contour
    if ( buf.defs.size() <= 3 )
        return false;

    const auto [f, edges, verts] = cutFace( mesh.topology, segs[0].f, &preRes.vertFaces );
    if ( sortData )
    {
        auto& preds = buf.preds ? *buf.preds : buf.preds.emplace();
        const auto tri = preciseOwnTri( verts, mesh, *sortData );
        preds.reset( tri );
        for ( int p = 0; p < int( buf.defs.size() ); ++p )
        {
            const auto& s = segs[buf.defs[p] / 2];
            preds.addPoint( VertId( p ), preciseCutPoint( mesh, contours, s.c, s.i + buf.defs[p] % 2, edges, tri, *sortData ) );
        }
        return preds.failed() || PlanarTriangulation::hasCrossing( buf.ends, preds,
            buf.ends.size() > PlanarTriangulation::cMaxSegmentsInPairs ? buf.sweepCache() : nullptr );
    }

    if ( cornersNormal( mesh, verts ) == Vector3f() )
        return true; // corners on one line give no plane to find the crossings in, so the face is bad, as in addMonotoneChords
    const auto toInt = faceToInt( mesh, verts );
    buf.pts.resize( buf.defs.size() );
    for ( VertId p( 0 ); p < buf.pts.size(); ++p )
    {
        const auto& s = segs[buf.defs[p] / 2];
        buf.pts[p] = toInt( contours.intersection( s.c, s.i + buf.defs[p] % 2 ).coordinate );
    }
    return PlanarTriangulation::hasCrossing( buf.ends, buf.pts, buf.sweepCache() );
}

// finds the old faces of the mesh where two segments of the contours cross, right after doPreCutMesh; two segments with a common end,
// which follow each other along a contour or meet at a mesh vertex, do not cross
FaceBitSet findCrossingFaces( const Mesh& mesh, const OneMeshContours& contours, const PreCutResult& preRes, UndirectedEdgeId firstNewEdge,
    const SortIntersectionsData* sortData )
{
    MR_TIMER;
    // the new path edges (an edge of the old mesh is in no face)
    Vector<FaceSegment> segs;
    for ( int c = 0; c < preRes.paths.size(); ++c )
        for ( int i = 0; i < preRes.paths[c].size(); ++i )
            if ( const auto f = preRes.oldFaces( c )[i].left; f && preRes.paths[c][i].undirected() >= firstNewEdge )
                segs.push_back( { f, c, i } );
    tbb::parallel_sort( segs.begin(), segs.end(), [] ( const FaceSegment& a, const FaceSegment& b )
    {
        return std::tie( a.f, a.c, a.i ) < std::tie( b.f, b.c, b.i );
    } );

    FaceBitSet res( mesh.topology.faceSize() );
    tbb::enumerable_thread_specific<FaceCrossingsBuffers> buffers;
    // in a cut of a mesh along its self-intersections (the ids are not shifted then), the boxes of the segments clear most faces
    // much faster than the exact predicates
    const bool byBoxes = sortData && sortData->meshAVertsNum == 0;
    const auto notRounded = byBoxes ? findNotRoundedIntersections( contours, *sortData ) : BitSet{};
    ParallelFor( segs, buffers, [&] ( size_t i, FaceCrossingsBuffers& buf )
    {
        if ( i > 0 && segs[i - 1].f == segs[i].f )
            return; // not the first segment of its face
        size_t j = i + 1;
        while ( j < segs.size() && segs[j].f == segs[i].f )
            ++j;
        const std::span<const FaceSegment> faceSegs{ segs.data() + i, j - i };
        if ( faceSegs.size() < 2 )
            return;
        if ( byBoxes && faceSegs.size() <= PlanarTriangulation::cMaxSegmentsInPairs
            && areSegmentsApart( buf, mesh.topology, contours, preRes, notRounded, faceSegs ) )
            return;
        // isolate keeps the nested parallel loops of the sweep from stealing this thread onto another face with the same buffers
        if ( tbb::this_task_arena::isolate( [&] { return crossesInFace( buf, mesh, contours, preRes, sortData, faceSegs ); } ) )
            res.atomicTestSet( segs[i].f );
    } );
    return res;
}

/// fills the hole to the left of every holeRepresentativeEdges[i] by a planar triangulation, one after another with one thread; otherwise in parallel
/// with the same new edges, faces and vertices, except that a plan made again which needs more edges and faces (a trivial fill, or a pinched hole first
/// planned by lobes) gets its extra ones after all others; the holes' faces are made in their order; oldFaces[i] is the old face of hole i (empty without maps)
void fillCutHoles( Mesh& mesh, const Vector<EdgeId>& holeRepresentativeEdges, const Vector<FaceId>& oldFaces,
    FaceMap* new2OldMap, NewEdgesMap* new2oldEdgesMap )
{
    MR_TIMER;
    auto& tp = mesh.topology;
    if ( isOneThread() )
    {
        auto fillPlans = getPlanarHoleFillPlansWithCallback( mesh, holeRepresentativeEdges, [] ( size_t, HoleFillPlan& ) {} );
        int numTris = 0; // besides the face of each hole
        int numEdges = 0;
        for ( const auto& plan : fillPlans )
        {
            numTris += plan.numTris - 1;
            numEdges += 2 * int( plan.items.size() );
        }
        auto expectedTotalTris = tp.faceSize() + numTris;
        tp.faceReserve( expectedTotalTris );
        tp.edgeReserve( tp.edgeSize() + numEdges );
        if ( new2OldMap )
            new2OldMap->reserve( expectedTotalTris );
        for ( size_t i = 0; i < holeRepresentativeEdges.size(); ++i )
        {
            // regenerate fill plan, if the execution of the old one (prepared before filling of other holes)
            // leads to the appearance of multiple edges; the new plan can make another number of triangles (as a trivial fill)
            if ( !isFillingMultipleEdgeFree( tp, fillPlans[i] ) )
            {
                const auto oldNumTris = fillPlans[i].numTris;
                fillPlans[i] = getPlanarHoleFillPlan( mesh, holeRepresentativeEdges[i], false );
                expectedTotalTris += fillPlans[i].numTris - oldNumTris;
            }
            executeTriangulateContourPlan( mesh, holeRepresentativeEdges[i], fillPlans[i],
                oldFaces.empty() ? FaceId{} : oldFaces[i], new2OldMap, new2oldEdgesMap );
        }
        assert( tp.faceSize() == expectedTotalTris );
        return;
    }
    if ( holeRepresentativeEdges.empty() )
        return;

    const auto firstHoleFace = tp.left( holeRepresentativeEdges.front() );
    // negative numTris: execute in order (a trivial fill, or a plan that may add an edge of the mesh or between two vertices of an earlier hole)
    auto fillPlans = getPlanarHoleFillPlansWithCallback( mesh, holeRepresentativeEdges, [&] ( size_t i, HoleFillPlan& plan )
    {
        const auto holeFace = tp.left( holeRepresentativeEdges[i] );
        assert( i == 0 || tp.left( holeRepresentativeEdges[i - 1] ) < holeFace ); // the holes' faces are made in their order
        auto mayAddEarlierEdge = [&]
        {
            for ( const auto& item : plan.items )
            {
                const auto b = holeEdgeWithSameOrg( plan, item.edgeCode2 );
                const auto bOrg = tp.org( b );
                for ( auto x : orgRing( tp, holeEdgeWithSameOrg( plan, item.edgeCode1 ) ) )
                {
                    if ( tp.dest( x ) == bOrg )
                        return true;
                    const auto f = tp.left( x );
                    if ( f >= firstHoleFace && f < holeFace )
                        for ( auto y : orgRing( tp, b ) )
                            if ( tp.left( y ) == f )
                                return true;
                }
            }
            return false;
        };
        if ( plan.items.empty() ? plan.numTris > 1 : mayAddEarlierEdge() )
            plan.numTris = -plan.numTris;
    } );

    struct Ids { int edges = 0, faces = 0; Ids operator+( const Ids& b ) const { return { edges + b.edges, faces + b.faces }; } }; // new undirected edges and faces
    // a trivial fill makes numTris edges, another plan an edge per item
    auto planIds = [] ( const HoleFillPlan& plan )
    {
        const int numTris = std::abs( plan.numTris );
        return Ids{ plan.items.empty() && numTris > 1 ? numTris : int( plan.items.size() ), numTris - 1 };
    };
    const UndirectedEdgeId firstEdge( tp.undirectedEdgeSize() );
    Vector<Ids, size_t> firstIds( fillPlans.size() + 1 ); // of every plan, and the totals after them
    size_t endMarked = 0;
    for ( size_t i = 0; i < fillPlans.size(); ++i )
    {
        const auto end = firstIds[i + 1] = firstIds[i] + planIds( fillPlans[i] );
        if ( fillPlans[i].numTris < 0 )
            endMarked = i + 1;
        if ( new2oldEdgesMap )
            for ( auto ue = firstEdge + firstIds[i].edges; ue < firstEdge + end.edges; ++ue )
                new2oldEdgesMap->map[ue] = oldFaces[i];
    }
    const auto expectedTotalTris = tp.faceSize() + firstIds.back().faces;
    tp.faceReserve( expectedTotalTris );
    tp.edgeReserve( tp.edgeSize() + 2 * firstIds.back().edges );

    // the ids of all plans are made in their order, so the unmarked plans are executed in parallel; the valid faces are updated after the fill
    tp.stopUpdatingValids();
    [[maybe_unused]] const auto firstNewEdge = tp.makeEdges( firstIds.back().edges );
    assert( firstNewEdge == EdgeId( firstEdge ) );
    const FaceId firstFace( tp.faceSize() );
    tp.faceResize( expectedTotalTris );
    assert( !new2OldMap || new2OldMap->endId() == firstFace ); // the holes' faces are mapped, so the loop below sets every new element
    if ( new2OldMap )
        new2OldMap->resizeNoInit( expectedTotalTris );
    // executes plan i with the ids from (ids) to (end), and with new ones after them if it needs more
    auto execute = [&] ( size_t i, Ids ids, Ids end )
    {
        auto ue = firstEdge + ids.edges;
        auto f = firstFace + ids.faces;
        executeHoleFillPlanWithIds( mesh, holeRepresentativeEdges[i], fillPlans[i],
            [&] { return ue < firstEdge + end.edges ? EdgeId( ue++ ) : tp.makeEdge(); },
            [&] { return f < firstFace + end.faces ? f++ : tp.addFaceId(); } );
        assert( ue == firstEdge + end.edges && f == firstFace + end.faces );
    };
    ParallelFor( fillPlans, [&] ( size_t i )
    {
        const auto ids = firstIds[i], end = firstIds[i + 1];
        if ( fillPlans[i].numTris > 1 ) // an unmarked plan with items
            execute( i, ids, end );
        if ( new2OldMap )
            for ( auto f = firstFace + ids.faces; f < firstFace + end.faces; ++f )
                ( *new2OldMap )[f] = oldFaces[i];
    } );

    // in order till the last marked plan: remake a marked plan if it adds an existing edge, and execute it
    for ( size_t i = 0; i < endMarked; ++i )
    {
        auto& plan = fillPlans[i];
        if ( plan.numTris < 0 )
        {
            plan.numTris = -plan.numTris;
            if ( !isFillingMultipleEdgeFree( tp, plan ) )
                plan = getPlanarHoleFillPlan( mesh, holeRepresentativeEdges[i], false );
            const auto fsz = tp.faceSize();
            const auto uesz = tp.undirectedEdgeSize();
            execute( i, firstIds[i], firstIds[i + 1] );
            if ( new2OldMap )
                new2OldMap->autoResizeSet( FaceId( fsz ), tp.faceSize() - fsz, oldFaces[i] );
            if ( new2oldEdgesMap )
                for ( auto ue = uesz; ue < tp.undirectedEdgeSize(); ++ue )
                    new2oldEdgesMap->map[UndirectedEdgeId( ue )] = oldFaces[i];
        }
    }
    tp.resumeUpdatingValids();
    // the plans are many small arrays, freed faster in parallel
    ParallelFor( fillPlans, [&] ( size_t i )
    {
        fillPlans[i] = {};
    } );
}

/// gives every hole of the cut paths one new face, and finds the edges of the holes to fill with their old faces: one after another along the paths
/// with one thread or if not preRes.orderedPathEdges; otherwise in parallel, with the same faces, maps and hole order; oldFaces stays empty without maps
void findCutHoles( MeshTopology& tp, const PreCutResult& preRes, UndirectedEdgeId firstNewEdge, const CutMeshParameters& params,
    Vector<EdgeId>& holeRepresentativeEdges, Vector<FaceId>& oldFaces )
{
    MR_TIMER;
    const bool needOldFaces = params.new2OldMap || params.new2oldEdgesMap;
    // with one thread the loop is faster: the search in parallel walks every hole twice and makes the cut about 1% slower
    if ( isOneThread() || !preRes.orderedPathEdges )
    {
        auto addHoleDesc = [&] ( EdgeId e, FaceId oldf, bool pseudofill )
        {
            if ( tp.left( e ) )
                return;
            auto nf = tp.addFaceId();
            tp.setLeft( e, nf );
            if ( params.new2OldMap )
            {
                assert( oldf.valid() );
                params.new2OldMap->autoResizeSet( nf, oldf );
            }
            if ( !pseudofill )
            {
                holeRepresentativeEdges.push_back( e );
                if ( needOldFaces )
                    oldFaces.push_back( oldf );
            }
        };
        bool fillLeft = params.fillPart == CutMeshParameters::FillPart::Both || params.fillPart == CutMeshParameters::FillPart::Left;
        bool fillRight = params.fillPart == CutMeshParameters::FillPart::Both || params.fillPart == CutMeshParameters::FillPart::Right;
        for ( int pathId = 0; pathId < preRes.paths.size(); ++pathId )
        {
            const auto& path = preRes.paths[pathId];
            const auto* oldEdgesInfo = preRes.oldFaces( pathId );
            for ( int edgeId = 0; edgeId < path.size(); ++edgeId )
            {
                const FaceId oldf = oldEdgesInfo[edgeId].left;
                if ( !oldf.valid() )
                    continue;
                const FaceId oldRightF = oldEdgesInfo[edgeId].right;
                bool addLeftDesc = !tp.left( path[edgeId] ).valid();
                bool addRightDesc = oldRightF && !tp.right( path[edgeId] ).valid();
                // order does matter because bad holes have tunnels and passes through both left and right
                if ( !fillLeft )
                {
                    if ( addRightDesc ) addHoleDesc( path[edgeId].sym(), oldRightF, !fillRight );
                    if ( addLeftDesc ) addHoleDesc( path[edgeId], oldf, true ); // pseudo hole should always be second
                }
                else
                {
                    if ( addLeftDesc ) addHoleDesc( path[edgeId], oldf, false ); // real hole should alwauys be first
                    if ( addRightDesc ) addHoleDesc( path[edgeId].sym(), oldRightF, !fillRight );
                }
            }
        }
        return;
    }

    const auto& offsets = *preRes.offsets;
    const EdgeId firstPathEdge( firstNewEdge );
    // doPreCutMesh makes the path edges in the order of the paths, so the key sorts their sides in the order of the loop:
    // the side to the left of a path edge first, unless only the right part is filled
    const int flip = params.fillPart == CutMeshParameters::FillPart::Right;
    auto key = [flip] ( EdgeId e ) { return int( e ) ^ flip; };
    // calls f( n, x ) in parallel for both sides x of every path edge from intersection k, with n = 2 k + ( key( x ) & 1 ) in the order of the loop
    auto forEachSide = [&] ( auto&& f )
    {
        parallelForContourPieces( offsets, [&] ( int c, int k0, int k1 )
        {
            const auto& path = preRes.paths[c];
            k1 = std::min( k1, offsets[c] + int( path.size() ) ); // the last intersection of a contour starts no path edge
            for ( int k = k0; k < k1; ++k )
            {
                const auto e = path[k - offsets[c]];
                assert( e.even() && e >= firstPathEdge && ( k == offsets[c] || e == path[k - offsets[c] - 1] + 2 ) );
                for ( auto x : { e, e.sym() } )
                    f( 2 * size_t( k ) + ( key( x ) & 1 ), x );
            }
        } );
    };

    BitSet firstSides( 2 * size_t( offsets.back() ) ); // the first side of every hole
    forEachSide( [&] ( size_t n, EdgeId x )
    {
        if ( tp.left( x ) )
            return;
        // walk the hole both ways in turn, first toward the earlier sides, till an earlier side or till the walks meet: then x is the first side;
        // one way only would be quadratic in runs of lone contours joined by chords
        auto y = x, z = x; // y steps now, z next
        for ( bool back = x.even();; back = !back )
        {
            y = back ? tp.next( y ).sym() : tp.prev( y.sym() );
            if ( y == z )
                break;
            if ( y >= firstPathEdge && key( y ) < key( x ) )
                return;
            std::swap( y, z );
        }
        firstSides.atomicTestSet( n );
    } );

    // the numbers of all holes and of real ones before every block of 32 contour points; second sides are pseudo holes unless both parts are filled
    const bool fillBoth = params.fillPart == CutMeshParameters::FillPart::Both;
    const auto realMask = fillBoth ? ~BitSet::block_type{} : BitSet::block_type( 0x5555555555555555 );
    const auto& blocks = firstSides.bits();
    struct HoleCounts { int holes = 0, realHoles = 0; };
    Vector<HoleCounts> before( blocks.size() + 1 );
    for ( size_t i = 0; i < blocks.size(); ++i )
        before[i + 1] = { before[i].holes + std::popcount( blocks[i] ), before[i].realHoles + std::popcount( blocks[i] & realMask ) };

    const auto firstFace = tp.faceSize();
    const auto endFace = firstFace + before.back().holes;
    holeRepresentativeEdges.resize( before.back().realHoles );
    oldFaces.resize( needOldFaces ? before.back().realHoles : 0 );
    assert( !params.new2OldMap || params.new2OldMap->size() == firstFace ); // as in the loop over the paths, the new faces are appended
    if ( params.new2OldMap )
        params.new2OldMap->resize( endFace );
    // the face of a hole is the next one after the faces of the holes with earlier first sides
    tp.stopUpdatingValids();
    tp.faceResize( endFace );
    forEachSide( [&] ( size_t n, EdgeId x )
    {
        if ( !firstSides.test( n ) )
            return;
        const auto i = n / BitSet::bits_per_block;
        const auto earlier = blocks[i] & ( ( BitSet::block_type( 1 ) << n % BitSet::bits_per_block ) - 1 );
        const FaceId f( firstFace + before[i].holes + std::popcount( earlier ) );
        const auto oldf = preRes.oldEdgesInfo[n / 2].left;
        assert( oldf == preRes.oldEdgesInfo[n / 2].right );
        tp.setLeft( x, f );
        if ( params.new2OldMap )
            ( *params.new2OldMap )[f] = oldf;
        if ( fillBoth || n % 2 == 0 )
        {
            const auto r = before[i].realHoles + std::popcount( earlier & realMask );
            holeRepresentativeEdges[r] = x;
            if ( needOldFaces )
                oldFaces[r] = oldf;
        }
    } );
    tp.resumeUpdatingValids();
}

} //anonymous namespace

Expected<OneMeshContours> offsetSurfaceLineToMeshContours( const Mesh& mesh, const std::vector<MeshTriPoint>& meshTriPoints, float isoValue, SearchPathSettings searchSettings )
{
    return offsetSurfaceLineToMeshContours( mesh, meshTriPoints,
        [isoValue] ( int )
    {
        return isoValue;
    }, searchSettings );
}

Expected<OneMeshContours> offsetSurfaceLineToMeshContours( const Mesh& mesh, const std::vector<MeshTriPoint>& meshTriPoints,
    const std::function<float( int )>& offsetAtPoint, SearchPathSettings searchSettings )
{
    if ( !offsetAtPoint )
    {
        assert( false );
        return {};
    }
    MinMaxf mmOffset;
    for ( int i = 0; i < meshTriPoints.size(); ++i )
        mmOffset.include( std::abs( offsetAtPoint( i ) ) );

    std::vector<int> pivotIndices; // only used if offset is variable
    auto initCutContourRes = surfaceLineToMeshContour( mesh, meshTriPoints, searchSettings, mmOffset.min == mmOffset.max ? nullptr : &pivotIndices );
    if ( !initCutContourRes.has_value() )
        return unexpected( initCutContourRes.error() );

    OneMeshContours initCutContoursVec = OneMeshContours{ std::move( *initCutContourRes ) };

    if ( mmOffset.min == 0.0f && mmOffset.max == 0.0f )
        return initCutContoursVec;

    Mesh meshAfterCut = mesh;
    NewEdgesMap nEM;
    // force fill because we don't really care about intermediate mesh quality
    auto cutRes = cutMesh( meshAfterCut, initCutContoursVec, { .forceFillMode = CutMeshParameters::ForceFill::All, .new2oldEdgesMap = &nEM } );

    const auto& initCutContours = initCutContoursVec[0];

    // setup start vertices
    VertBitSet startVertices( meshAfterCut.topology.vertSize() );
    HashMap<VertId, float> startVerticesValues; // only used if offset is variable
    Vector<float> sumLength; // only used if offset is variable
    struct InterInfo
    {
        float length{ 0.0f };
        int startPivot{ -1 };
        int endPivot{ -1 };
    };
    Vector<InterInfo> singleSegmentInfo; // only used if offset is variable
    if ( !pivotIndices.empty() ) // if offset is variable
    {
        sumLength.resize( pivotIndices.size(), 0.0f );
        singleSegmentInfo.resize( initCutContours.intersections.size() );
        int startPivot = 0;
        int endPivot = 0;
        while ( pivotIndices[startPivot] == -1 )
            startPivot = ( startPivot + 1 ) % int( pivotIndices.size() );
        while ( pivotIndices[endPivot] == -1 )
            endPivot = ( endPivot + 1 ) % int( pivotIndices.size() );
        bool lastSegment = false;
        for ( int i = 0; i < initCutContours.intersections.size(); ++i )
        {
            if ( !lastSegment && pivotIndices[endPivot] <= i )
            {
                startPivot = endPivot;
                endPivot = ( startPivot + 1 ) % int( pivotIndices.size() );
                while ( pivotIndices[endPivot] == -1 )
                    endPivot = ( endPivot + 1 ) % int( pivotIndices.size() );
                if ( endPivot < startPivot )
                    lastSegment = true;
            }
            float length = 0.0f;
            if ( pivotIndices[startPivot] != i )
            {
                int prevI = ( i - 1 + int( singleSegmentInfo.size() ) ) % int( singleSegmentInfo.size() );
                length = ( initCutContours.intersections[i].coordinate - initCutContours.intersections[prevI].coordinate ).length();
            }
            singleSegmentInfo[i].length += length;
            singleSegmentInfo[i].startPivot = startPivot;
            singleSegmentInfo[i].endPivot = endPivot;
            sumLength[startPivot] += length;
        }
    }
    // cutMesh added a new vertex per intersection not in a vertex, except the closing duplicate of the first one
    VertId currentId( mesh.topology.vertSize() );
    const int numUniqueInters = int( initCutContours.intersections.size() ) - ( initCutContours.closed ? 1 : 0 );
    for ( int i = 0; i < numUniqueInters; ++i )
    {
        const auto inter = initCutContours.intersections[i];
        VertId interVertId;
        if ( inter.isVert() )
            interVertId = inter.vert();
        else
            interVertId = currentId++;
        startVertices.set( interVertId );
        if ( !pivotIndices.empty() ) // if offset is variable
        {
            auto curSumLength = sumLength[singleSegmentInfo[i].startPivot];
            float ratio = curSumLength > 0.0f ? singleSegmentInfo[i].length / curSumLength : 0.5f;
            float offsetValue = ( 1.0f - ratio ) * offsetAtPoint( singleSegmentInfo[i].startPivot ) + ratio * offsetAtPoint( singleSegmentInfo[i].endPivot );
            startVerticesValues[interVertId] = mmOffset.max - offsetValue;
        }
    }

    // calculate isolines
    VertScalars distances;
    if ( pivotIndices.empty() ) // if offset is static
        distances = computeSurfaceDistances( meshAfterCut, startVertices, FLT_MAX );
    else
        distances = computeSurfaceDistances( meshAfterCut, startVerticesValues, FLT_MAX );
    auto isoLines = extractIsolines( meshAfterCut.topology, distances, mmOffset.max );

    // the offsets are filled in a vector of their own: GCC sees resize() of the default { 0 } as out of its bounds
    Vector<int> offsets( isoLines.size() + 1 );
    OneMeshContours res;
    for ( int i = 0; i < isoLines.size(); ++i )
    {
        // an iso-line that reaches the mesh boundary is open: it starts and ends on boundary edges
        assert( isoLines[i].size() > 1 );
        offsets[i + 1] = offsets[i] + int( isoLines[i].size() );
        if ( isoLines[i].front() == isoLines[i].back() )
            res.closed.autoResizeSet( i );
    }
    res.offsets = std::move( offsets );
    res.intersections.resizeNoInit( res.offsets.back() );
    parallelForContourPieces( res.offsets, [&] ( int i, int k0, int k1 )
    {
        for ( int k = k0; k < k1; ++k )
        {
            const auto& mep = isoLines[i][k - res.offsets[i]];
            auto& inter = res.intersections[k];

                inter.coordinate = meshAfterCut.edgePoint( mep );

                auto newUE = mep.e.undirected();
                if ( newUE < mesh.topology.undirectedEdgeSize() )
                    inter.setPrimitive( mep.e );
                else
                {
                    if ( nEM.splitEdges.test( newUE ) )
                    {
                        auto oldE = EdgeId( nEM.map[newUE] );
                        if ( mep.e.odd() )
                            oldE = oldE.sym();
                        inter.setPrimitive( oldE );
                    }
                    else
                    {
                        inter.setPrimitive( FaceId( nEM.map[newUE] ) );
                    }
                }
        }
    } );
    return res;
}

void reserveForCut( Mesh& mesh, const Mesh& sizeOf, const OneMeshContours& contours )
{
    size_t intersectedEdges = 0;
    for ( const auto& in : contours.intersections )
        if ( in.isEdge() )
            ++intersectedEdges;
    const size_t numVerts = contours.intersections.size() - contours.closed.count();
    const size_t numEdges = 2 * ( contours.intersections.size() + intersectedEdges );
    const auto& topology = sizeOf.topology;
    const auto totalExpectedVerts = topology.vertSize() + numVerts;

    // the fill of the holes adds about 0.5 times as many edges and 0.6 times as many faces as the cut adds edges: reserving for both here,
    // as many as the cut adds for headroom, copies the topology of the whole mesh to the larger buffers once, not again before the fill
    mesh.topology.vertReserve( totalExpectedVerts );
    mesh.topology.edgeReserve( topology.edgeSize() + 2 * numEdges );
    mesh.topology.faceReserve( topology.faceSize() + numEdges );
    mesh.points.reserve( totalExpectedVerts );
}

CutMeshResult cutMesh( Mesh& mesh, const OneMeshContours& contours, const CutMeshParameters& params )
{
    MR_TIMER;
    mesh.invalidateCaches();
    CutMeshResult res;
    if ( params.new2OldMap )
        prepareFacesMap( mesh.topology, *params.new2OldMap );

    auto loneFaces = findLoneFaces( mesh.topology, contours );
    const auto firstNewEdge = UndirectedEdgeId( mesh.topology.undirectedEdgeSize() );
    auto preRes = doPreCutMesh( mesh, contours, params.sortData );
    // under force fill, the faces where the contours really cross (touching is fine) are bad too, found before the old edges are cut;
    // to split the contours where they cross in these faces, their sides are needed before the cut
    Vector<CutFace> crossingFaces;
    if ( params.forceFillMode != CutMeshParameters::ForceFill::None )
    {
        res.fbsWithContourIntersections = findCrossingFaces( mesh, contours, preRes, firstNewEdge, params.sortData );
        if ( params.forceFillMode == CutMeshParameters::ForceFill::SplitCrossings )
        {
            crossingFaces.reserve( res.fbsWithContourIntersections.count() );
            for ( auto f : res.fbsWithContourIntersections )
                crossingFaces.push_back( cutFace( mesh.topology, f, &preRes.vertFaces ) );
        }
    }

    if ( params.new2oldEdgesMap )
    {
        Timer t( "new2oldEdgesMap" );
        for ( int i = 0; i < preRes.paths.size(); ++i )
        {
            for ( int j = 0; j < preRes.paths[i].size(); ++j )
            {
                params.new2oldEdgesMap->map[preRes.paths[i][j].undirected()] = preRes.oldFaces( i )[j].left;
            }
        }
    }

    cutEdgesIntoPieces( mesh, preRes, contours, params.new2OldMap, params.new2oldEdgesMap );
    ExactCutPoints exact{ mesh, contours, params.sortData, VertId( mesh.topology.vertSize() ) };
    // the crossing contours are split at the crossings, so that the holes of their faces can be filled as usual, and the faces are not reported
    if ( !crossingFaces.empty() )
        insertCrossings( mesh, crossingFaces, preRes, firstNewEdge, exact, params.new2oldEdgesMap, loneFaces, res.fbsWithContourIntersections );
    auto& badFaces = res.fbsWithContourIntersections;
    connectLoneContours( mesh, loneFaces, preRes, firstNewEdge, exact, params.new2oldEdgesMap, badFaces );
    badFaces.resize( mesh.topology.getValidFaces().size() );

    // fill every hole with one face at once, so the hole is not met again; the faces of real holes are triangulated below
    Vector<EdgeId> holeRepresentativeEdges;
    Vector<FaceId> oldFaces; // of corresponding holeRepresentativeEdges
    const auto firstHoleFace = mesh.topology.faceSize();
    findCutHoles( mesh.topology, preRes, firstNewEdge, params, holeRepresentativeEdges, oldFaces );
    if ( hasHoleOnBothSides( mesh.topology, preRes ) )
        badFaces |= getBadFacesAfterCut( mesh.topology, preRes );
    if ( params.forceFillMode == CutMeshParameters::ForceFill::None && badFaces.any() )
    {
        // leave the holes without faces; the ids of their faces cannot be taken back
        for ( FaceId f( firstHoleFace ); f < mesh.topology.faceSize(); ++f )
            mesh.topology.setLeft( mesh.topology.edgeWithLeft( f ), {} );
        return res;
    }
    fillCutHoles( mesh, holeRepresentativeEdges, oldFaces, params.new2OldMap, params.new2oldEdgesMap );
    if ( params.new2OldMap )
        assert( params.new2OldMap->size() == mesh.topology.faceSize() );

    res.resultCut = std::move( preRes.paths );

    return res;
}

Expected<FaceBitSet> cutMeshByContour( Mesh& mesh, const Contour3f& contour, const AffineXf3f& xf )
{
    return cutMeshByContours( mesh, { contour }, xf );
}

Expected<FaceBitSet> cutMeshByContours( Mesh& mesh, const Contours3f& contours, const AffineXf3f& xf )
{
    MR_TIMER;
    if ( mesh.topology.faceSize() <= 0 )
        return unexpected( "Mesh is empty" );

    Vector<Expected<OneMeshContour>> maybeOneMeshContours( contours.size() );
    ParallelFor( contours, [&]( size_t ic )
    {
        const auto & contour = contours[ic];
        std::vector<MeshTriPoint> surfaceLine( contour.size() );
        ParallelFor( surfaceLine, [&] ( size_t i )
        {
            auto proj = findProjection( xf( contour[i] ), mesh );
            surfaceLine[i] = proj.mtp( mesh.topology );
        } );
        maybeOneMeshContours[ic] = surfaceLineToMeshContour( mesh, surfaceLine );
    } );

    OneMeshContours oneMeshContours;
    for ( auto& c : maybeOneMeshContours )
    {
        if ( !c )
            return unexpected( std::move( c.error() ) );
        oneMeshContours.push_back( *c );
    }

    auto cutRes = cutMesh( mesh, oneMeshContours, { .forceFillMode = CutMeshParameters::ForceFill::SplitCrossings } );
    if ( !cutRes.fbsWithContourIntersections.none() )
        return unexpected( "Cannot cut mesh: contours cross or touch where they cannot be split" );
    const auto metric = edgeLengthMetric( mesh );
    orientContoursEvenOdd( mesh.topology, cutRes.resultCut, metric );
    return fillContourLeftByGraphCut( mesh.topology, cutRes.resultCut, metric );
}

Expected<std::vector<MR::EdgePath>> cutMeshByProjection( Mesh& mesh, const Contours3f& contours, const CutByProjectionSettings& settings )
{
    if ( settings.direction == Vector3f() )
    {
        assert( false );
        return unexpected( "Invalid direction" );
    }

    Vector<OneMeshContour> projected( contours.size() ); // every contour is found in parallel, then appended to cutConts
    std::string error;
    auto rayPrecomp = IntersectionPrecomputes<float>( settings.direction );
    tbb::task_group_context ctx;
    ParallelFor( contours, [&] ( size_t i )
    {
        if ( ctx.is_group_execution_cancelled() )
            return; // fast exit before projecting
        auto mtps = std::vector<MeshTriPoint>( contours[i].size() );
        ParallelFor( mtps, [&] ( size_t j )
        {
            if ( ctx.is_group_execution_cancelled() )
                return; // stop projecting if failed
            auto intRes = rayMeshIntersect( mesh, Line3f( settings.cont2mesh ? ( *settings.cont2mesh )( contours[i][j] ) : contours[i][j], settings.direction ), 
                0, FLT_MAX, &rayPrecomp );
            if ( !intRes )
            {
                if ( ctx.cancel_group_execution() )
                    error = "Some contour points have missed the mesh";
                return;
            }
            mtps[j] = intRes.mtp( mesh.topology );
        } );
        if ( ctx.is_group_execution_cancelled() )
            return; // do not continue if projecting failed
        auto cutContRes = surfaceLineToMeshContour( mesh, mtps,
            [&] ( const MeshTriPoint& start, const MeshTriPoint& end, int, int )->Expected<SurfacePath>
        {
            auto plPoint = mesh.triPoint( start ) - settings.direction;
            auto ccwPath = trackSection( mesh, start, end, plPoint, true );
            auto cwPath = trackSection( mesh, start, end, plPoint, false );
            if ( ccwPath.has_value() && cwPath.has_value() )
            {
                auto ccwL = surfacePathLength( mesh, *ccwPath );
                auto cwL = surfacePathLength( mesh, *cwPath );
                if ( ccwL < cwL )
                    return ccwPath;
                else
                    return cwPath;
            }
            else if ( ccwPath.has_value() )
                return ccwPath;
            else if ( cwPath.has_value() )
                return cwPath;
            else
            {
                auto locRes = computeGeodesicPath( mesh, start, end );
                if ( !locRes.has_value() )
                    return unexpected( toString( locRes.error() ) );
                return *locRes;
            }
        } );
        if ( !cutContRes.has_value() )
        {
            if ( ctx.cancel_group_execution() )
                error = std::move( cutContRes.error() );
            return;
        }
        projected[i] = std::move( *cutContRes );
    } );
    if ( ctx.is_group_execution_cancelled() )
        return unexpected( std::move( error ) );
    OneMeshContours cutConts;
    for ( const auto& c : projected )
        cutConts.push_back( c );

    auto cutRes = cutMesh( mesh, cutConts, { .forceFillMode = CutMeshParameters::ForceFill::SplitCrossings } );
    if ( cutRes.fbsWithContourIntersections.any() )
        return unexpected( "Cannot cut mesh: projected contours cross or touch where they cannot be split" );
    return std::move( cutRes.resultCut );
}

} //namespace MR
