#include "MRMeshBoolean.h"
#include "MRBooleanOperation.h"
#include "MRMesh.h"
#include "MRMeshCollidePrecise.h"
#include "MRIntersectionContour.h"
#include "MRContoursCut.h"
#include "MRTimer.h"
#include "MRAffineXf3.h"
#include "MRLog.h"
#include "MRPrecisePredicates3.h"
#include "MRRingIterator.h"
#include "MRMeshComponents.h"
#include "MRUnionFindParallel.h"
#include "MRAABBTreeTraversal.hpp"
#include "MRMeshBuilder.h"
#include "MRParallelFor.h"
#include "MRBitSetParallelFor.h"
#include "MRBox.h"
#include "MRContoursStitch.h"
#include "MREdgePaths.h"
#include "MRPch/MRSpdlog.h"
#include "MRMeshFillHole.h"
#include "MRMeshFixer.h"
#include "MRAABBTree.h"
#include "MRMeshDecimate.h"
#include "MRphmap.h"
#include <limits>
#include <optional>

namespace MR
{

namespace
{

// removes the closed contours of two points, which have zero area, as their two segments coincide
void removeTwoPointLoops( ContinuousContours& contours )
{
    erase_if( contours, [] ( const ContinuousContour& c ) { return c.size() == 3 && isClosed( c ); } );
}

// splits the ring of the origin of h, which starts a hole: every other start of a hole there takes the part from the end of the previous hole
// to a new vertex, and h keeps the rest
template <typename StartsHole, typename AddPoint>
void splitVertexAtHoles( Mesh& mesh, EdgeId h, const StartsHole& startsHole, const AddPoint& addPoint )
{
    auto& tp = mesh.topology;
    for ( auto x = tp.next( h ); x != h; )
    {
        const auto next = tp.next( x );
        if ( startsHole( x ) )
        {
            const auto first = tp.next( h );
            tp.splice( h, x );
            tp.setOrg( first, addPoint( mesh.orgPnt( h ) ) );
        }
        x = next;
    }
}

// cuts the surface along the given edges as cutAlongEdgeLoop does along a loop: every edge loses its left face to a new edge next to it,
// returned at the same index (the lone edges from firstNewEdge on, in the same order); then every vertex of the edges is split in its parts between the holes that this and earlier cuts marked in holes,
// one vertex per part: also where several loops cross, or where earlier stitches have separated the edges of a loop at a crossing
EdgePath cutAlongEdges( Mesh& mesh, const EdgePath& edges, EdgeId firstNewEdge,
    FunctionRef<VertId( const Vector3f& )> addPoint, EdgeBitSet& holes )
{
    auto& tp = mesh.topology;
    EdgePath res;
    res.reserve( edges.size() );
    for ( auto e : edges )
    {
        const auto t = firstNewEdge + 2 * int( res.size() );
        tp.splice( e, t );
        tp.splice( tp.prev( e.sym() ), t.sym() );
        res.push_back( t );
        // the holes start from e and t.sym() counterclockwise
        holes.atomicTestSet( e );
        holes.atomicTestSet( t.sym() );
    }
    auto startsHole = [&] ( EdgeId x ) { return !tp.left( x ) && holes.atomicTest( x ); };
    for ( auto e : edges )
        splitVertexAtHoles( mesh, e, startsHole, addPoint );
    for ( auto t : res )
        splitVertexAtHoles( mesh, t.sym(), startsHole, addPoint );
    return res;
}

/// collapses the edges with both ends at the same point, e.g. the cut vertices rounded to one point of the integer grid; this moves no point
/// and deletes only triangles of zero area, but otherwise the next boolean with this mesh breaks the ties of these coincident vertices
/// by other vertex ids than this boolean did, and can find self-intersections there; updates the maps of the mapper and the cut edges;
/// if onlyCuts then only the edges with an end on cutEdges are checked, which is much faster than to check all edges of a large mesh
void collapseZeroLengthEdges( Mesh& mesh, bool onlyCuts, BooleanResultMapper* mapper, std::vector<EdgeLoop>& cutEdges )
{
    MR_TIMER;
    const auto& topology = mesh.topology;
    UndirectedEdgeBitSet zeroEdges( topology.undirectedEdgeSize() );
    if ( onlyCuts )
    {
        EdgePath starts; // edges with the origins in all vertices of the cuts; one list, since there can be thousands of very short cuts
        for ( const auto& loop : cutEdges )
        {
            starts.insert( starts.end(), loop.begin(), loop.end() );
            if ( !loop.empty() )
                starts.push_back( loop.back().sym() ); // the last vertex of not closed path
        }
        ParallelFor( starts, [&] ( size_t i )
        {
            const auto p = mesh.orgPnt( starts[i] );
            for ( auto e : orgRing( topology, starts[i] ) )
                if ( mesh.destPnt( e ) == p )
                    zeroEdges.atomicTestSetQuick( e.undirected() );
        } );
    }
    else
    {
        BitSetParallelForAll( zeroEdges, [&] ( UndirectedEdgeId ue )
        {
            if ( !topology.isLoneEdge( ue ) && mesh.orgPnt( ue ) == mesh.destPnt( ue ) )
                zeroEdges.set( ue );
        } );
    }
    if ( zeroEdges.none() )
        return;

    HashMap<UndirectedEdgeId, std::pair<EdgeId, EdgeId>> replacedEdges; // deleted edge -> ( it, the edge in its place or invalid )
    HashMap<VertId, VertId> replacedVerts; // deleted vertex -> the vertex in its place
    decimateMesh( mesh, {
        .strategy = DecimateStrategy::ShortestEdgeFirst,
        .maxCollapsibleEdgeLen = 0,
        .maxTriangleAspectRatio = FLT_MAX,
        .preventNormalFlips = false, // no point moves
        .optimizeVertexPos = false,
        .edgesToCollapse = &zeroEdges,
        .preCollapse = [&] ( EdgeId e, const Vector3f& )
        {
            replacedVerts[topology.dest( e )] = topology.org( e );
            return true;
        },
        .onEdgeDel = [&] ( EdgeId del, EdgeId rem ) { replacedEdges[del.undirected()] = { del, rem }; }
    } );
    if ( replacedVerts.empty() )
        return;

    const auto mapEdge = [&] ( EdgeId x )
    {
        while ( x )
        {
            const auto it = replacedEdges.find( x.undirected() );
            if ( it == replacedEdges.end() )
                break;
            const auto [del, rem] = it->second;
            x = !rem ? EdgeId{} : x == del ? rem : rem.sym();
        }
        return x;
    };
    const auto mapVert = [&] ( VertId v )
    {
        for ( auto it = replacedVerts.find( v ); it != replacedVerts.end(); it = replacedVerts.find( v ) )
            v = it->second;
        return topology.hasVert( v ) ? v : VertId{}; // a tetrahedron with all vertices at one point is deleted completely
    };
    if ( mapper )
    {
        for ( auto& m : mapper->maps )
        {
            ParallelFor( m.cut2newFaces, [&] ( FaceId f )
            {
                if ( auto& nf = m.cut2newFaces[f]; nf && !topology.hasFace( nf ) )
                    nf = {};
            } );
            ParallelFor( m.old2newEdges, [&] ( UndirectedEdgeId ue )
            {
                m.old2newEdges[ue] = mapEdge( m.old2newEdges[ue] );
            } );
            ParallelFor( m.old2newVerts, [&] ( VertId v )
            {
                if ( auto& nv = m.old2newVerts[v] )
                    nv = mapVert( nv );
            } );
        }
    }
    for ( auto& loop : cutEdges )
    {
        for ( auto& e : loop )
            e = mapEdge( e );
        std::erase( loop, EdgeId{} );
    }
    std::erase_if( cutEdges, []( const EdgeLoop& loop ) { return loop.empty(); } );
}

/// returns the winding number of the points next to v along x, by the exact crossings of a ray from the outside with the triangles that do not have v
int windingNumberNextTo( const Mesh& mesh, VertId v, const ConvertToIntVector& conv )
{
    const auto& tree = mesh.getAABBTree();
    auto precise = [&] ( VertId u ) { return PreciseVertCoords{ u, conv( mesh.points[u] ) }; };
    const auto from = precise( v );
    const PreciseVertCoords outside{ VertId( mesh.topology.vertSize() ), { conv( tree.getBoundingBox().max ).x + 1000, from.pt.y, from.pt.z } };
    const auto p = mesh.points[v];
    const double gap = 2 / conv.invRange; // for rounding to integers
    auto boxOk = [&] ( const Box3f& b )
        { return b.max.x + gap >= p.x && b.min.y - gap <= p.y && b.max.y + gap >= p.y && b.min.z - gap <= p.z && b.max.z + gap >= p.z; };
    auto boxesOk = [&] ( const AABBTree::SimdBoxes& b )
        { return int( boxOk( b.get( 0 ) ) ) | int( boxOk( b.get( 1 ) ) ) << 1 | int( boxOk( b.get( 2 ) ) ) << 2 | int( boxOk( b.get( 3 ) ) ) << 3; };
    int res = 0;
    forWideTris( tree, WideBoxTest{ boxOk, boxesOk }, [&] ( int i )
    {
        const auto& vs = tree.leafTris()[i].verts;
        if ( vs[0] != v && vs[1] != v && vs[2] != v )
            if ( const auto x = doTriangleSegmentIntersect( { precise( vs[0] ), precise( vs[1] ), precise( vs[2] ), from, outside } ) )
                res += x.dIsLeftFromABC ? 1 : -1;
        return Processing::Continue;
    } );
    return res;
}

/// finds the faces with winding number 0 in front of them in src cut along the paths, with one face in every hole; nullopt if the numbers contradict one another
std::optional<FaceBitSet> findWindingBoundary( const Mesh& src, const Mesh& cut, const std::vector<EdgePath>& paths, const VertBitSet& crossings,
    const FaceMap& new2Old, const ConvertToIntVector& conv )
{
    MR_TIMER;
    const auto& topology = cut.topology;
    // regions of faces not separated by the paths have one winding number in front of them each
    UndirectedEdgeBitSet pathEdges( topology.undirectedEdgeSize() );
    for ( const auto& path : paths )
        for ( auto e : path )
            pathEdges.set( e );
    auto regions = MeshComponents::getUnionFindStructureFaces( topology, nullptr, MeshComponents::PerEdge, &pathEdges );
    const auto& roots = updateRootsParallel( regions );
    Vector<RegionId, FaceId> rootRegion( topology.faceSize() );
    RegionId numRegions( 0 );
    for ( auto r : findRootsBitSet( regions, &topology.getValidFaces() ) )
        rootRegion[r] = numRegions++;
    auto regionOf = [&] ( FaceId f ) { return rootRegion[roots[f]]; };

    // the number is greater by one to the left of a path, which is behind the other sheet, and the same on the right sides of both sheets
    struct Link
    {
        RegionId to;
        int diff;
    };
    Vector<Vector<Link>, RegionId> links( numRegions );
    auto addLink = [&] ( RegionId from, RegionId to, int diff )
    {
        links[from].push_back( { to, diff } );
        links[to].push_back( { from, -diff } );
    };
    for ( const auto& path : paths )
        for ( size_t i = 0; i < path.size(); ++i )
            // at another vertex, not a crossing nor a fold vertex of src, the regions are the same as at the previous edge
            if ( const auto v = topology.org( path[i] ); i == 0 || crossings.test( v ) || v < src.topology.vertSize() )
                addLink( regionOf( topology.right( path[i] ) ), regionOf( topology.left( path[i] ) ), 1 );
    for ( size_t f = 0; f < paths.size(); f += 2 )
    {
        const auto& s = paths[f + 1];
        if ( s.empty() )
            continue; // dropped, or closed through fold vertices, which both sheets share
        size_t j = 0; // the edge from the point where the first path starts, the previous one goes back along the first edge of the first path
        while ( crossings.test( topology.org( s[j] ) ) )
            ++j;
        addLink( regionOf( topology.right( paths[f].front() ) ), regionOf( topology.right( s[( j + s.size() - 1 ) % s.size()] ) ), 0 );
    }

    // the numbers relative to one region in every group of linked ones
    Vector<int, RegionId> number( numRegions ), group( numRegions, -1 );
    int numGroups = 0;
    std::vector<RegionId> active;
    for ( RegionId start( 0 ); start < numRegions; ++start )
    {
        if ( group[start] >= 0 )
            continue;
        group[start] = numGroups;
        active.push_back( start );
        while ( !active.empty() )
        {
            const auto r = active.back();
            active.pop_back();
            for ( const auto& [to, diff] : links[r] )
            {
                if ( group[to] < 0 )
                {
                    group[to] = numGroups;
                    number[to] = number[r] + diff;
                    active.push_back( to );
                }
                else if ( number[to] != number[r] + diff )
                    return {};
            }
        }
        ++numGroups;
    }

    // the vertex of every group with the largest x, which the perturbation of the exact predicates makes the one with the smallest id among equal
    Vector<PreciseVertCoords> outermost( numGroups );
    for ( auto v : src.topology.getValidVerts() )
    {
        auto& o = outermost[group[regionOf( topology.left( topology.edgeWithOrg( v ) ) )]];
        if ( const auto pt = conv( src.points[v] ); !o.id || pt.x > o.pt.x )
            o = { v, pt };
    }

    Vector<int> shift( numGroups ); // to add to the relative numbers in every group
    ParallelFor( shift, [&] ( size_t g )
    {
        // the region at the outermost vertex next to the points outside of its group: at the edge that goes most along x, by its face most across x
        const auto v = outermost[g].id;
        EdgeId edge;
        double maxSlope = -2;
        for ( auto e : orgRing( topology, topology.edgeWithOrg( v ) ) )
        {
            const auto d = Vector3d( cut.destPnt( e ) ) - Vector3d( src.points[v] );
            if ( const auto len = d.length(); len > 0 && d.x > maxSlope * len )
            {
                maxSlope = d.x / len;
                edge = e;
            }
        }
        const auto l = topology.left( edge ), r = topology.right( edge );
        const auto lx = src.normal( new2Old[l] ).x, rx = src.normal( new2Old[r] ).x;
        const bool byLeft = std::abs( lx ) > std::abs( rx );
        // these points are in front of the region or behind it, where the number is greater by one
        shift[g] = windingNumberNextTo( src, v, conv ) - int( ( byLeft ? lx : rx ) <= 0 ) - number[regionOf( byLeft ? l : r )];
    } );

    FaceBitSet res( topology.faceSize() );
    BitSetParallelFor( topology.getValidFaces(), [&] ( FaceId f )
    {
        const auto r = regionOf( f );
        if ( number[r] + shift[group[r]] == 0 )
            res.set( f );
    } );
    return res;
}

bool isOneThread()
{
    return tbb::this_task_arena::max_concurrency() <= 1 || tbb::global_control::active_value( tbb::global_control::max_allowed_parallelism ) <= 1;
}

} //anonymous namespace

void convertIntFloatAllVerts( Mesh & mesh, const CoordinateConverters& conv )
{
    MR_TIMER;
    BitSetParallelFor( mesh.topology.getValidVerts(), [&]( VertId v )
    {
        mesh.points[v] = conv.toFloat( conv.toInt( mesh.points[v] ) );
    } );
}

/// a mesh given in intParams.originalMeshA (originalMeshB) is the caller's: it is only read, and meshA (meshB) must be empty to receive its copy;
/// otherwise meshA (meshB) is consumed
BooleanResult booleanImpl( Mesh&& meshA, Mesh&& meshB, BooleanOperation operation, const BooleanParameters& params, BooleanInternalParameters intParams );

BooleanResult boolean( const Mesh& meshA, const Mesh& meshB, BooleanOperation operation,
                       const AffineXf3f* rigidB2A /*= nullptr */, BooleanResultMapper* mapper /*= nullptr */, ProgressCallback cb )
{
    return boolean( meshA, meshB, operation, { .rigidB2A = rigidB2A, .mapper = mapper, .cb = cb } );
}

BooleanResult boolean( const Mesh& meshA, const Mesh& meshB, BooleanOperation operation, const BooleanParameters& params /*= {} */ )
{
    MR_TIMER;
    // the trees of the whole input meshes are constructed in booleanImpl and cached in them (never temporary trees of their parts),
    // which is important for many calls to Boolean for the same mesh to avoid tree construction on every call

    // the meshes are copied in booleanImpl only when their cuts are known, with the room the cuts need
    return booleanImpl( {}, {}, operation, params, { .originalMeshA = &meshA,.originalMeshB = &meshB } );
}

BooleanResult boolean( Mesh&& meshA, Mesh&& meshB, BooleanOperation operation, const BooleanParameters& params /*= {} */ )
{
    return booleanImpl( std::move( meshA ), std::move( meshB ), operation, params, {} );
}

BooleanResult boolean( const Mesh& meshA, Mesh&& meshB, BooleanOperation operation, const BooleanParameters& params /*= {} */ )
{
    return booleanImpl( {}, std::move( meshB ), operation, params, { .originalMeshA = &meshA } );
}

BooleanResult boolean( Mesh&& meshA, const Mesh& meshB, BooleanOperation operation, const BooleanParameters& params /*= {} */ )
{
    return booleanImpl( std::move( meshA ), {}, operation, params, { .originalMeshB = &meshB } );
}

BooleanResult forceBoolean( const Mesh& meshA, const Mesh& meshB, BooleanOperation operation, const BooleanParameters& inParams /*= {} */ )
{
    auto params = inParams;
    params.forceCut = true;
    auto res = boolean( meshA, meshB, operation, params );
    MeshBuilder::uniteCloseVertices( res.mesh, { .duplicateNonManifold = true } );
    FillHoleParams fhp;
    fhp.metric = getMinAreaMetric( res.mesh );
    fillHoles( res.mesh, res.mesh.topology.findHoleRepresentiveEdges(), fhp );
    return res;
}

Expected<MR::Mesh> selfBoolean( const Mesh& inMesh, FaceMap* outNew2Old )
{
    return doSelfBoolean( inMesh, outNew2Old, false );
}

Expected<MR::Mesh> doSelfBoolean( const Mesh& inMesh, FaceMap* outNew2Old, bool onlyWindingBoundary )
{
    assert( !onlyWindingBoundary || inMesh.topology.isClosed() );
    auto box = Box3d( inMesh.computeBoundingBox() );
    CoordinateConverters converters{ .toInt = getToIntConverter( box ),.toFloat = getToFloatConverter( box ) };
    std::optional<Mesh> fixedMesh;
    const Mesh* srcMesh = &inMesh; // or fixedMesh, if any fix is needed

    // two triangles with the same vertices glued along two edges (at a vertex of degree 2) or all three edges (a pillow) are a part without
    // volume, whose crossings with other parts are alike for both triangles, so that no cut tells them apart: all such parts are eliminated
    // before the search, also those that eliminating others makes at the ends of the merged edges (as in a stack of fins)
    if ( const auto tips = findInnerVertsOfDegree( inMesh.topology, 2 ); tips.any() )
    {
        srcMesh = &fixedMesh.emplace( inMesh );
        fixedMesh->invalidateCaches(); // the search tree copied with the input has the triangles eliminated below
        auto& topology = fixedMesh->topology;
        for ( auto v : tips )
            while ( topology.hasVert( v ) && topology.isVertInnerAndHasDegree( v, 2 ) )
            {
                const auto ep = eliminateDoubleTris( topology, topology.edgeWithOrg( v ).sym(), nullptr, true ); // a lone edge if nothing stays
                if ( !ep )
                    return unexpected( "Self-Boolean: the mesh has a face that is not a triangle" );
                v = topology.isOrgInnerAndHasDegree( ep, 2 ) ? topology.org( ep ) : topology.dest( ep );
            }
    }

    // the edges of a multiple edge cross a triangle at points defined alike, which the cut cannot tell apart where the contours cross there
    FaceHashMap split2Old;
    const auto multipleEdges = findMultipleEdges( srcMesh->topology ).value();
    if ( !multipleEdges.empty() )
    {
        if ( !fixedMesh )
            srcMesh = &fixedMesh.emplace( inMesh );
        fixMultipleEdges( *fixedMesh, multipleEdges, outNew2Old ? &split2Old : nullptr );
    }

    // find and order intersections
    auto intersections = findSelfCollidingEdgeTrisPrecise( *srcMesh, converters.toInt );
    auto contours = orderSelfIntersectionContours( srcMesh->topology, intersections );
    if ( contours.empty() && !intersections.empty() )
        return unexpected( "Self-Boolean cannot order the intersections: the mesh has a face that is not a triangle" );
    // contours 2i and 2i+1 are a pair: the same intersections seen from the two sheets, in opposite order (from the same one if closed)
    assert( contours.size() % 2 == 0 );
#ifndef NDEBUG
    for ( size_t f = 0; f < contours.size(); f += 2 )
    {
        const auto& x = contours[f].front();
        const auto& y = isClosed( contours[f] ) ? contours[f + 1].front() : contours[f + 1].back();
        assert( x.edge == y.edge.sym() && x.tri() == y.tri() && x.isEdgeATriB() != y.isEdgeATriB() );
        // a closed contour of two points runs along two faces that share both crossed edges, which only the eliminated pairs do
        assert( contours[f].size() != 3 || !isClosed( contours[f] ) );
    }
#endif

    auto intContours = getOneMeshSelfIntersectionContours( *srcMesh, contours, converters );
    // what the pairs below do with the contours: the first contour of a pair is closed through the vertices sv and fv and followed by
    // the second one, which is dropped then; or both contours of a pair are dropped
    struct PairChange
    {
        int second = -1; // set in the first contour of a merged pair
        VertId sv, fv;
        bool dropped = false;
    };
    Vector<PairChange> changes( contours.size() );

    // update non-closed
    ParallelFor( 0, int( contours.size() / 2 ), [&] ( int pair )
    {
        const int f = 2 * pair, s = f + 1;
        auto& cf = contours[f];
        if ( isClosed( cf ) )
            return;

        if ( cf.capacity() < 2 * cf.size() + 3 )
            cf.reserve( 2 * cf.size() + 3 );

        auto& cs = contours[s];
        auto clearPair = [&]
        {
            cs.clear();
            cf.clear();
            changes[f].dropped = changes[s].dropped = true;
        };

        // close the contour through the third vertices of the faces where it starts and ends (a fold at a vertex shared by both sheets);
        // a contour that runs out to the mesh boundary has no such face, TODO: support this case
        if ( !srcMesh->topology.right( cf.front().edge ) || !srcMesh->topology.left( cf.back().edge ) )
        {
            clearPair();
            return;
        }

        auto prev = srcMesh->topology.prev( cf.front().edge );
        auto next = srcMesh->topology.next( cf.back().edge );
        auto svId = srcMesh->topology.dest( prev );
        auto fvId = srcMesh->topology.dest( next );

        if ( !srcMesh->topology.isTriVert( cf.front().tri(), svId ) || !srcMesh->topology.isTriVert( cf.back().tri(), fvId ) )
        {
            // complex disjointed contour, TODO: support this case
            clearPair();
            return;
        }

        auto prevVET = cf.front();
        auto nextVET = cf.back();
        cf.insert( cf.begin(), prevVET );
        cf.insert( cf.end(), nextVET );
        cf.insert( cf.end(), std::make_move_iterator( cs.begin() ), std::make_move_iterator( cs.end() ) );
        cf.insert( cf.end(), prevVET );
        cs.clear();
        changes[f] = { .second = s, .sv = svId, .fv = fvId };
        changes[s].dropped = true;
    } );

    if ( !contours.empty() )
    {
        // the intersections of the changed contours in a new array; the contours keep their indices
        OneMeshContours changed;
        auto& out = changed.intersections;
        out.reserve( intContours.intersections.size() + 3 * contours.size() / 2 );
        auto append = [&] ( const OneMeshContourView& c ) { out.insert( out.end(), c.intersections.begin(), c.intersections.end() ); };
        Vector<int> offsets( contours.size() + 1 ); // not grown in place: GCC sees push_back() to the default { 0 } as out of its bounds
        for ( int j = 0; j < contours.size(); ++j )
        {
            const auto& ch = changes[j];
            if ( ch.second >= 0 )
            {
                out.emplace_back( ch.sv, srcMesh->points[ch.sv] );
                append( intContours[j] );
                out.emplace_back( ch.fv, srcMesh->points[ch.fv] );
                append( intContours[ch.second] );
                out.emplace_back( ch.sv, srcMesh->points[ch.sv] );
            }
            else if ( !ch.dropped )
                append( intContours[j] );
            if ( ch.second >= 0 || intContours.closed.test( j ) )
                changed.closed.autoResizeSet( j );
            offsets[j + 1] = int( out.size() );
        }
        changed.offsets = std::move( offsets );
        intContours = std::move( changed );
    }

    Mesh mesh;
    reserveForCut( mesh, *srcMesh, intContours );
    // also the room for cutAlongEdges below: an edge per intersection, and an eighth more for the edges split where contours cross
    const auto expectedCutEdges = intContours.intersections.size() * 9 / 8;
    mesh.topology.edgeReserve( mesh.topology.edgeCapacity() + 2 * expectedCutEdges );
    mesh.topology.vertReserve( mesh.topology.vertCapacity() + expectedCutEdges );
    mesh.points.reserve( mesh.points.capacity() + expectedCutEdges );
    mesh = *srcMesh;

    // meshAVertsNum = 0 because both meshes are actually the same and no need to change the IDs of any mesh vertices
    const SortIntersectionsData sortData{ *srcMesh, contours, converters.toInt, nullptr, 0, false };
    const VertId firstNewVert( mesh.topology.vertSize() );
    [[maybe_unused]] const FaceId firstNewFace( mesh.topology.faceSize() );
    FaceMap new2Old;
    VertBitSet leftOnce, crossings;
    // the vertices at the crossings: new vertices that two paths leave (or one path twice), unlike the vertices at the points of the contours
    auto findCrossings = [&] ( const std::vector<EdgePath>& paths )
    {
        leftOnce.resize( mesh.topology.vertSize() );
        crossings.resize( mesh.topology.vertSize() );
        for ( const auto& path : paths )
            for ( auto e : path )
                if ( const auto v = mesh.topology.org( e ); leftOnce.test_set( v ) && v >= firstNewVert )
                    crossings.set( v );
    };
    CutMeshParameters cutParams{ .sortData = &sortData, .new2OldMap = outNew2Old || onlyWindingBoundary ? &new2Old : nullptr,
        // where three sheets meet at a point, the contours cross on each of them: the cut splits them there, so the paths pass the crossings
        .forceFillMode = CutMeshParameters::ForceFill::SplitCrossings };
    std::optional<FaceBitSet> kept;
    FaceBitSet notKept; // with the holes that are not filled
    if ( onlyWindingBoundary )
        cutParams.facesToFill = [&] ( const std::vector<EdgePath>& paths )
        {
            findCrossings( paths );
            kept = findWindingBoundary( *srcMesh, mesh, paths, crossings, new2Old, converters.toInt );
            if ( !kept )
                return FaceBitSet{};
            notKept = mesh.topology.getValidFaces() - *kept;
            return *kept;
        };
    auto cutRes = cutMesh( mesh, intContours, cutParams );
    if ( !onlyWindingBoundary )
        findCrossings( cutRes.resultCut );
    // the cut reports the faces that it could not cut well, as those of the crossings that it could not split
    if ( cutRes.fbsWithContourIntersections.any() )
        return unexpected( fmt::format( "Self-Boolean has nested intersections on {} faces", cutRes.fbsWithContourIntersections.count() ) );
    if ( onlyWindingBoundary && !kept )
        return unexpected( "Self-Boolean has contradicting winding numbers" );
#ifndef NDEBUG
    // so every new face is a triangle: a failed monotone split, which can leave a polygon, is reported
    for ( auto f = firstNewFace; f < mesh.topology.faceSize(); ++f )
        assert( !mesh.topology.hasFace( f ) || notKept.test( f ) || mesh.topology.isLeftTri( mesh.topology.edgeWithLeft( f ) ) );
#endif
    convertIntFloatAllVerts( mesh, converters );

    // before any stitch changes the vertices: the second path of every closed pair goes along the first one from the same point
    // (where both contours start, while the path may pass crossings before it), and a loop closed through fold vertices
    // goes from sv to fv on one sheet and back on the other one; the crossings must come at the same edges on both sheets,
    // so that the stitches join crossings with crossings and the points of the contour with their own pairs
    auto isCrossing = [&] ( EdgeId e ) { return crossings.test( mesh.topology.org( e ) ); };
    for ( int f = 0, s = 1; s < contours.size(); f += 2, s += 2 )
    {
        if ( changes[f].dropped )
            continue;
        const auto& path = cutRes.resultCut[f];
        assert( isEdgeLoop( mesh.topology, path ) ); // until the cuts below split the crossings that it shares with other paths
        const auto n = path.size();
        bool aligned = false;
        if ( contours[s].empty() )
        {
            aligned = n % 2 == 0 && mesh.topology.org( path[n / 2] ) == changes[f].fv;
            for ( size_t i = 1; aligned && i < n / 2; ++i )
                aligned = isCrossing( path[i] ) == isCrossing( path[n - i] );
        }
        else
        {
            auto& leftLoopS = cutRes.resultCut[s];
            int j = 0;
            while ( isCrossing( leftLoopS[j] ) )
                ++j;
            std::rotate( leftLoopS.begin(), leftLoopS.begin() + j, leftLoopS.end() );
            reverse( leftLoopS );
            aligned = leftLoopS.size() == n;
            for ( size_t i = 1; aligned && i < n; ++i )
                aligned = isCrossing( path[i] ) == isCrossing( leftLoopS[i] );
        }
        if ( !aligned )
            return unexpected( "Self-Boolean has nested intersections split differently on the sheets" );
    }

    // the cuts below give every edge of the paths a new edge and about every vertex of them a new vertex
    Vector<int> numEdgesBefore( cutRes.resultCut.size() + 1 );
    for ( int c = 0; c < cutRes.resultCut.size(); ++c )
        numEdgesBefore[c + 1] = numEdgesBefore[c] + int( cutRes.resultCut[c].size() ); // empty for the dropped contours
    const size_t cutEdges = numEdgesBefore.back();
    if ( onlyWindingBoundary )
        mesh.deleteFaces( notKept ); // then every edge of the paths has at most one face, and they need no cut before the stitch
    const size_t newEdges = onlyWindingBoundary ? 0 : cutEdges;
    mesh.topology.edgeReserve( mesh.topology.edgeSize() + 2 * newEdges );
    mesh.topology.vertReserve( mesh.topology.vertSize() + newEdges );
    mesh.points.reserve( mesh.topology.vertSize() + newEdges );
    const auto firstCutEdge = mesh.topology.makeEdges( int( newEdges ) );
    const VertId firstCutVert( mesh.topology.vertSize() );
    EdgeBitSet holes( mesh.topology.edgeSize() ); // of the cuts below, until the stitches close them

    const int numPairs = int( contours.size() / 2 );
    const bool everyVertexLeftOnce = leftOnce.count() == cutEdges; // then no two pairs change the same half-edge, vertex or face
    const bool manyCutEdges = cutEdges >= 512; // otherwise the tasks cost more than they save
    const bool inParallel = everyVertexLeftOnce && manyCutEdges && numPairs > 1 && !isOneThread();
    auto cut = [&] ( int c )
    {
        const int n = numEdgesBefore[c];
        auto nextVert = firstCutVert + n;
        auto addPoint = [&] ( const Vector3f& p )
        {
            if ( !inParallel )
                return mesh.addPoint( p );
            mesh.points[nextVert] = p;
            return nextVert++;
        };
        auto newEdges = cutAlongEdges( mesh, cutRes.resultCut[c], firstCutEdge + 2 * n, addPoint, holes );
        assert( !inParallel || nextVert == firstCutVert + numEdgesBefore[c + 1] );
        return newEdges;
    };
    // joins the remaining sides of both sheets along a pair of contours
    auto stitchKept = [&] ( const EdgePath& pathF, const EdgePath& pathS )
    {
        auto& tp = mesh.topology;
        EdgePath c0, c1; // directed so that c0 has no left faces, and c1 no right ones
        for ( size_t i = 0; i < pathS.size(); ++i )
            if ( const auto a = pathF[i], b = pathS[i]; tp.right( a ) )
            {
                c0.push_back( a );
                c1.push_back( b );
            }
            else if ( tp.left( a ) )
            {
                c0.push_back( a.sym() );
                c1.push_back( b.sym() );
            }
        // where contours cross or meet at a fold vertex, separate parts with a common vertex can remain, and each needs its own one
        auto split = [&] ( EdgeId h )
        {
            splitVertexAtHoles( mesh, h, [&] ( EdgeId x ) { return !tp.left( x ); }, [&] ( const Vector3f& p ) { return mesh.addPoint( p ); } );
        };
        for ( size_t i = 0; !inParallel && i < c0.size(); ++i )
        {
            split( c0[i] );
            split( c1[i].sym() );
        }
        stitchContours( tp, c0, c1 );
    };
    auto cutAndStitch = [&] ( int pair )
    {
        const int f = 2 * pair, s = f + 1;
        if ( changes[f].dropped )
            return;
        if ( onlyWindingBoundary )
        {
            if ( contours[s].empty() ) // the second half of the path goes back along the first one
            {
                const auto& path = cutRes.resultCut[f];
                EdgePath back( path.begin() + path.size() / 2, path.end() );
                reverse( back );
                stitchKept( path, back );
            }
            else
                stitchKept( cutRes.resultCut[f], cutRes.resultCut[s] );
            return;
        }
        if ( !contours[s].empty() ) // isClosed( contours[f] )
        {
            const auto& leftLoopF = cutRes.resultCut[f];
            auto rightLoopF = cut( f );
            const auto& leftLoopS = cutRes.resultCut[s]; // rotated and reversed above to go along leftLoopF
            auto rightLoopS = cut( s );
            stitchContours( mesh.topology, leftLoopF, rightLoopS );
            stitchContours( mesh.topology, leftLoopS, rightLoopF );
        }
        else
        {
            auto& leftFirstLoop = cutRes.resultCut[f];
            auto rightFirstLoop = cut( f );
            EdgePath leftSecondPart( leftFirstLoop.begin() + leftFirstLoop.size() / 2, leftFirstLoop.end() );
            leftFirstLoop.resize( leftSecondPart.size() );
            reverse( leftSecondPart );
            
            EdgePath rightSecondPart( rightFirstLoop.begin() + rightFirstLoop.size() / 2, rightFirstLoop.end() );
            rightFirstLoop.resize( rightSecondPart.size() );
            reverse( rightSecondPart );

            stitchContours( mesh.topology, leftFirstLoop, leftSecondPart );
            stitchContours( mesh.topology, rightSecondPart, rightFirstLoop );
        }
    };
    if ( inParallel )
    {
        mesh.topology.stopUpdatingValids();
        mesh.topology.vertResize( mesh.topology.vertSize() + newEdges );
        if ( mesh.points.size() < mesh.topology.vertSize() )
            mesh.points.resizeNoInit( mesh.topology.vertSize() );
        ParallelFor( 0, numPairs, cutAndStitch );
        mesh.topology.computeValidsFromEdges(); // the stitches have deleted vertices
    }
    else
        for ( int pair = 0; pair < numPairs; ++pair )
            cutAndStitch( pair );

    if ( outNew2Old )
    {
        new2Old.resize( mesh.topology.faceSize() );
        if ( !split2Old.empty() )
            ParallelFor( new2Old, [&] ( FaceId f ) { new2Old[f] = getAt( split2Old, new2Old[f], new2Old[f] ); } );
        *outNew2Old = std::move( new2Old );
    }
    return mesh;
}

Contours3f findIntersectionContours( const Mesh& meshA, const Mesh& meshB, const AffineXf3f* rigidB2A /*= nullptr */ )
{
    auto converters = getVectorConverters( meshA, meshB, rigidB2A );
    auto intersections = findCollidingEdgeTrisPrecise( meshA, meshB, converters.toInt, rigidB2A );
    auto contours = orderIntersectionContours( meshA.topology, meshB.topology, intersections );
    Contours3f res;
    getOneMeshIntersectionContours( meshA, meshB, contours, nullptr, nullptr, converters, rigidB2A, &res );
    return res;
}

/// finds the intersections of two meshes as findCollidingEdgeTrisPrecise does.
/// The tree of a whole mesh takes more time than the rest of Boolean, and only the faces near the other mesh can intersect it.
/// So if a mesh has no cached tree, the common part of the bounding boxes of the meshes is a small part of the box of this mesh,
/// and few of its faces are there, then a temporary tree of only these faces is used;
/// otherwise the tree of the whole mesh is taken or constructed and cached as usual.
/// \param cacheTreeA, cacheTreeB true if the mesh belongs to the caller, who can call Boolean for it again:
/// then the tree of the whole mesh is constructed and cached in it, so the next calls do not construct it
static PreciseCollisionResult findIntersections( const Mesh& a, const Mesh& b, const ConvertToIntVector& conv, const AffineXf3f* rigidB2A,
    bool cacheTreeA, bool cacheTreeB )
{
    MR_TIMER;
    {
        tbb::task_group taskGroup;
        if ( cacheTreeA )
            taskGroup.run( [&] { a.getAABBTree(); } );
        if ( cacheTreeB )
            b.getAABBTree();
        taskGroup.wait();
    }
    const AABBTree* aTree = a.getAABBTreeNotCreate();
    const AABBTree* bTree = b.getAABBTreeNotCreate();
    if ( aTree && bTree )
        return findCollidingEdgeTrisPrecise( a, *aTree, b, *bTree, conv, rigidB2A );

    // where the meshes can intersect, in the space of A; widened much more than the conversion in integers can move a point
    const Box3f boxA = aTree ? aTree->getBoundingBox() : a.computeBoundingBox();
    const Box3f boxB = b.computeBoundingBox( nullptr, rigidB2A );
    if ( !boxA.valid() || !boxB.valid() )
        return {};
    Box3f common = boxA.intersection( boxB );
    Box3f both = boxA;
    both.include( boxB );
    float maxAbs = 0;
    for ( int i = 0; i < 3; ++i )
        maxAbs = std::max( { maxAbs, std::abs( both.min[i] ), std::abs( both.max[i] ) } );
    const Vector3f margin = Vector3f::diagonal( 1e-5f * maxAbs + std::numeric_limits<float>::min() );
    common.min -= margin;
    common.max += margin;
    if ( !common.valid() )
        return {}; // the boxes are apart

    FaceBitSet aNear, bNear;
    std::optional<AABBTree> aLocal, bLocal;
    const auto findTree = [&common]( const Mesh& m, const Box3f& meshBox, const AffineXf3f* xf, FaceBitSet& nearFaces, std::optional<AABBTree>& local ) -> const AABBTree*
    {
        // if the common part takes much of the box of the mesh, then many of its faces are expected there,
        // and looking for them would only add a pass over the mesh before the construction of the whole tree
        const Vector3f meshSize = meshBox.size(), partSize = meshBox.intersection( common ).size();
        float partOfBox = 1;
        for ( int i = 0; i < 3; ++i )
            if ( meshSize[i] > 0 )
                partOfBox *= std::clamp( partSize[i] / meshSize[i], 0.0f, 1.0f );
        if ( partOfBox > 0.25f )
            return &m.getAABBTree();

        const auto& validFaces = m.topology.getValidFaces();
        nearFaces.resize( validFaces.size() );
        BitSetParallelFor( validFaces, [&]( FaceId f )
        {
            Box3f box;
            for ( VertId v : m.topology.getTriVerts( f ) )
                box.include( xf ? ( *xf )( m.points[v] ) : m.points[v] );
            if ( box.intersects( common ) )
                nearFaces.set( f );
        } );
        if ( nearFaces.count() * 4 > size_t( m.topology.numValidFaces() ) )
            return &m.getAABBTree();
        local.emplace( MeshPart{ m, &nearFaces } );
        return &*local;
    };
    tbb::task_group taskGroup;
    if ( !aTree )
        taskGroup.run( [&] { aTree = findTree( a, boxA, nullptr, aNear, aLocal ); } );
    if ( !bTree )
        bTree = findTree( b, boxB, rigidB2A, bNear, bLocal );
    taskGroup.wait();
    // a temporary tree comes with its faces as the region: an edge is checked once, from the triangle with the smaller index,
    // unless the other triangle is outside the region, so without the region an edge would be missed
    // if only its triangle with the greater index were in the tree
    return findCollidingEdgeTrisPrecise( { a, aLocal ? &aNear : nullptr }, *aTree, { b, bLocal ? &bNear : nullptr }, *bTree, conv, rigidB2A );
}

BooleanResult booleanImpl( Mesh&& meshA, Mesh&& meshB, BooleanOperation operation, const BooleanParameters& params, BooleanInternalParameters intParams )
{
    MR_TIMER;
    // whether the mesh is the caller's original: then meshA (meshB) is empty and gets the copy of the original just before its cut
    const bool copyA = intParams.originalMeshA != nullptr;
    const bool copyB = intParams.originalMeshB != nullptr;
    // the meshes to read until they are cut
    const Mesh& srcA = copyA ? *intParams.originalMeshA : meshA;
    const Mesh& srcB = copyB ? *intParams.originalMeshB : meshB;
    // copies the original mesh with the capacity for its cut by these contours, so the cut does not reallocate the whole mesh
    // and if addContours, also with the room for all of the other mesh with its cut by them
    auto copyOriginal = [&intParams] ( Mesh& to, const Mesh* from, const OneMeshContours* cutContours,
        const OneMeshContours* addContours = nullptr )
    {
        MR_NAMED_TIMER( "copyOriginal" );
        if ( cutContours )
            reserveForCut( to, *from, *cutContours );
        if ( addContours )
        {
            const auto& add = intParams.originalMeshB->topology;
            const auto n = addContours->intersections.size();
            to.topology.vertReserve( to.topology.vertCapacity() + add.vertSize() + n );
            to.topology.edgeReserve( to.topology.edgeCapacity() + add.edgeSize() + 8 * n );
            to.topology.faceReserve( to.topology.faceCapacity() + add.faceSize() + 4 * n );
            to.points.reserve( to.points.capacity() + add.vertSize() + n );
        }
        to = *from;
    };
    BooleanResult result;
    CoordinateConverters converters;
    ContinuousContours contours;

    bool needCutMeshA = operation != BooleanOperation::InsideB && operation != BooleanOperation::OutsideB;
    bool needCutMeshB = operation != BooleanOperation::InsideA && operation != BooleanOperation::OutsideA;

    if ( params.converters )
    {
        Box3d bb( srcA.computeBoundingBox() );
        bb.include( Box3d( srcB.computeBoundingBox( params.rigidB2A ) ) );
        if ( !isInIntRange( params.converters->toInt, bb ) )
            return { .errorString = "Boolean: the meshes are out of the integer range of the given coordinate converters" };
        converters = *params.converters;
    }
    else
        converters = getVectorConverters( srcA, srcB, params.rigidB2A );
    const size_t meshAVertsNum = srcA.topology.vertSize(); // before any cut of A

    // find and order intersections
    {
        // the original meshes are the caller's, the others are consumed here and their trees could not be reused
        const auto intersections = findIntersections( srcA, srcB, converters.toInt, params.rigidB2A, copyA, copyB );
        contours = orderIntersectionContours( srcA.topology, srcB.topology, intersections );
        if ( contours.empty() && !intersections.empty() )
            return { .errorString = "Boolean cannot order the intersections: a mesh has a face that is not a triangle" };
    }
    removeTwoPointLoops( contours );

    if ( params.cb && !params.cb( 0.0f ) )
        return { .errorString = stringOperationCanceled() };

    std::vector<EdgePath> cutA, cutB;
    OneMeshContours meshAContours;
    OneMeshContours meshBContours;
    // the meshes cut here, which need the sorting data: a precut output takes its mesh uncut
    const bool doCutA = needCutMeshA && !params.outPreCutA;
    const bool doCutB = needCutMeshB && !params.outPreCutB;
    // original mesh is needed to properly sort edges intersections while cutting meshes
    // as far as meshes is going to be change in the same time we need to take copies before start cutting
    Mesh meshACopyBuffer; // (only used if meshes were not copied before, otherwise old copy will be used)
    Mesh meshBCopyBuffer;// (only used if meshes were not copied before, otherwise old copy will be used)
    std::optional<SortIntersectionsData> dataForA;
    std::optional<SortIntersectionsData> dataForB;

    tbb::task_group taskGroup;
    if ( doCutA )
    {
        taskGroup.run( [&] ()
        {
            if ( doCutB )
            {
                if ( !intParams.originalMeshB )
                {
                    Timer t( "meshBCopyBuffer" );
                    meshBCopyBuffer = meshB;
                    intParams.originalMeshB = &meshBCopyBuffer;
                }
                dataForA.emplace( SortIntersectionsData{ *intParams.originalMeshB, contours, converters.toInt, params.rigidB2A, meshAVertsNum, false } );
            }
            else
                // B is stable so no need copy
                dataForA.emplace( SortIntersectionsData{ srcB, contours, converters.toInt, params.rigidB2A, meshAVertsNum, false } );
        } );
    }

    if ( doCutB )
    {
        if ( doCutA )
        {
            if ( !intParams.originalMeshA )
            {
                Timer t( "meshACopyBuffer" );
                meshACopyBuffer = meshA;
                intParams.originalMeshA = &meshACopyBuffer;
            }
            dataForB.emplace( SortIntersectionsData{ *intParams.originalMeshA, contours, converters.toInt, params.rigidB2A, meshAVertsNum, true } );
        }
        else
            // A is stable so no need to copy
            dataForB.emplace( SortIntersectionsData{ srcA, contours, converters.toInt, params.rigidB2A, meshAVertsNum, true } );
    }
    taskGroup.wait();

    if ( needCutMeshA || needCutMeshB )
        getOneMeshIntersectionContours( srcA, srcB, contours,
            needCutMeshA ? &meshAContours : nullptr,
            needCutMeshB ? &meshBContours : nullptr,
            converters, params.rigidB2A );

    if ( params.cb && !params.cb( 0.33f ) )
        return { .errorString = stringOperationCanceled() };

    bool needInsideA = operation == BooleanOperation::InsideA || operation == BooleanOperation::Intersection || operation == BooleanOperation::DifferenceBA;
    bool needInsideB = operation == BooleanOperation::InsideB || operation == BooleanOperation::Intersection || operation == BooleanOperation::DifferenceAB;
    // doBooleanOperation adds the part of cut mesh B to cut mesh A: the room for all of it is reserved in the copy of A,
    // so that the addition does not reallocate and copy the whole of A
    const bool reserveBinA = copyA && doCutA && doCutB && !params.outPreCutA;
    if ( doCutA )
    {
        taskGroup.run( [&] ()
        {
            if ( copyA )
                copyOriginal( meshA, intParams.originalMeshA, &meshAContours, reserveBinA ? &meshBContours : nullptr );
            Timer t( "CutMeshA" );
            FaceMap* cut2oldAPtr = params.mapper ? &params.mapper->maps[int( BooleanResultMapper::MapObject::A )].cut2origin : nullptr;
            // cut meshes
            CutMeshParameters cmParams;
            cmParams.sortData = &*dataForA;
            cmParams.new2OldMap = cut2oldAPtr;
            if ( params.forceCut )
                cmParams.forceFillMode = CutMeshParameters::ForceFill::All;
            else
                cmParams.fillPart = needInsideA ? CutMeshParameters::FillPart::Left : CutMeshParameters::FillPart::Right;
            auto res = cutMesh( meshA, meshAContours, cmParams );
            meshAContours = {}; // free memory
            result.meshABadContourFaces = std::move( res.fbsWithContourIntersections );
            cutA = std::move( res.resultCut );
        } );
    }

    if ( doCutB )
    {
        if ( copyB )
            copyOriginal( meshB, intParams.originalMeshB, &meshBContours );
        Timer t( "CutMeshB" );
        FaceMap* cut2oldBPtr = params.mapper ? &params.mapper->maps[int( BooleanResultMapper::MapObject::B )].cut2origin : nullptr;
        // cut meshes
        CutMeshParameters cmParams;
        cmParams.sortData = &*dataForB;
        cmParams.new2OldMap = cut2oldBPtr;
        if ( params.forceCut )
            cmParams.forceFillMode = CutMeshParameters::ForceFill::All;
        else
            cmParams.fillPart = needInsideB ? CutMeshParameters::FillPart::Right : CutMeshParameters::FillPart::Left;
        auto res = cutMesh( meshB, meshBContours, cmParams );
        meshBContours = {}; // free memory
        result.meshBBadContourFaces = std::move( res.fbsWithContourIntersections );
        cutB = std::move( res.resultCut );
    }
    taskGroup.wait();
    if ( copyA && !doCutA )
        copyOriginal( meshA, intParams.originalMeshA, nullptr );
    if ( copyB && !doCutB )
        copyOriginal( meshB, intParams.originalMeshB, nullptr );

    // the precut outputs take the meshes only after the cuts: where one mesh is not cut (by the operation or for its precut output),
    // the cut of the other one sorts its intersections by that mesh itself, not by a copy;
    // nothing reads the intersections after that, so the last output takes them
    auto fillPreCut = [&] ( BooleanPreCutResult& out, Mesh& mesh, OneMeshContours& meshContours, bool isMeshA, bool last )
    {
        out.mesh = std::move( mesh );
        out.contours = std::move( meshContours );
        out.intersections = last ? std::move( contours ) : contours;
        out.toInt = converters.toInt;
        out.rigidB2A = params.rigidB2A ? std::optional<AffineXf3f>( *params.rigidB2A ) : std::nullopt;
        out.meshAVertsNum = meshAVertsNum;
        out.isMeshA = isMeshA;
    };
    if ( params.outPreCutA )
        fillPreCut( *params.outPreCutA, meshA, meshAContours, true, !params.outPreCutB );
    if ( params.outPreCutB )
        fillPreCut( *params.outPreCutB, meshB, meshBContours, false, true );

    if ( !params.forceCut && result.meshABadContourFaces.any() )
    {
        result.errorString = "Bad contour on " + std::to_string( result.meshABadContourFaces.count() ) + " mesh A faces, " +
            "probably mesh B has self-intersections on contours lying on these faces.";
        return result;
    }
    else if ( !params.forceCut && result.meshBBadContourFaces.any() )
    {
        result.errorString = "Bad contour on " + std::to_string( result.meshBBadContourFaces.count() ) + " mesh B faces, " +
            "probably mesh A has self-intersections on contours lying on these faces.";
        return result;
    }


    if ( params.cb && !params.cb( 0.66f ) )
        return { .errorString = stringOperationCanceled() };

    if ( params.outPreCutA || params.outPreCutB )
        return {};

    std::vector<EdgeLoop> myCutEdges;
    std::vector<EdgeLoop>& outCutEdges = params.outCutEdges ? *params.outCutEdges : myCutEdges;
    intParams.optionalOutCut = &outCutEdges;
    intParams.graphCutSeparation = params.forceCut;
    intParams.converters = &converters;
    // do operation
    auto res = doBooleanOperation( std::move( meshA ), std::move( meshB ), std::move( cutA ), std::move( cutB ), 
        operation, params.rigidB2A, params.mapper, params.mergeAllNonIntersectingComponents, intParams );

    if ( params.cb && !params.cb( 1.0f ) )
        return { .errorString = stringOperationCanceled() };

    if ( res.has_value() )
    {
        result.mesh = std::move( res.value() );
        convertIntFloatAllVerts( result.mesh, converters );
        if ( params.collapseZeroLengthEdges ) // with forceCut the cuts of two meshes are not stitched, and outCutEdges has only one of them
            collapseZeroLengthEdges( result.mesh, !params.forceCut, params.mapper, outCutEdges );
    }
    else
        result.errorString = res.error();
    return result;
}

Expected<BooleanResultPoints> getBooleanPoints( const Mesh& meshA, const Mesh& meshB,
    BooleanOperation operation, const AffineXf3f* rigidB2A )
{
    MR_TIMER;

    BooleanResultMapper mapper;
    const auto res = boolean( meshA, meshB, operation, rigidB2A, &mapper );
    if ( !res.valid() )
        return unexpected( res.errorString );

    BooleanResultPoints result;
    auto newVerts = res.mesh.topology.getValidVerts(); // all except for the vertices of the input meshes
    const auto findKeptVerts = [&]( const Mesh& mesh, BooleanResultMapper::MapObject obj )
    {
        VertBitSet kept( mesh.topology.vertSize() );
        const auto& old2new = mapper.maps[int( obj )].old2newVerts;
        for ( auto v : mesh.topology.getValidVerts() )
            if ( auto n = getAt( old2new, v ) )
            {
                kept.set( v );
                newVerts.reset( n );
            }
        return kept;
    };
    result.meshAVerts = findKeptVerts( meshA, BooleanResultMapper::MapObject::A );
    result.meshBVerts = findKeptVerts( meshB, BooleanResultMapper::MapObject::B );
    for ( auto v : newVerts )
        result.intersectionPoints.push_back( res.mesh.points[v] );
    return result;
}

} //namespace MR
