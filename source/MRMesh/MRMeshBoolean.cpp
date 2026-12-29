#include "MRMeshBoolean.h"
#include "MRBooleanOperation.h"
#include "MRMesh.h"
#include "MRMeshCollidePrecise.h"
#include "MRIntersectionContour.h"
#include "MRContoursCut.h"
#include "MRTimer.h"
#include "MRAffineXf3.h"
#include "MRLog.h"
#include "MRFillContour.h"
#include "MRPrecisePredicates3.h"
#include "MRRegionBoundary.h"
#include "MRRingIterator.h"
#include "MRMeshComponents.h"
#include "MRMeshCollide.h"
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
#include "MRConstants.h"
#include <cfloat>
#include <limits>
#include <optional>

namespace MR
{

namespace
{

enum class EdgeTriComponent
{
    Edge,
    Tri,
};

Vector3f findEdgeTriIntersectionPoint( const Mesh& edgeMesh, EdgeId edge, const Mesh& triMesh, FaceId tri,
                                       const CoordinateConverters& converters,
                                       const AffineXf3f* rigidB2A = nullptr,
                                       EdgeTriComponent meshBComponent = EdgeTriComponent::Edge )
{
    Vector3f ev0, ev1;
    ev0 = edgeMesh.orgPnt( edge );
    ev1 = edgeMesh.destPnt( edge );

    Vector3f fv0, fv1, fv2;
    triMesh.getTriPoints( tri, fv0, fv1, fv2 );

    if ( rigidB2A )
    {
        const auto& xf = *rigidB2A;
        switch ( meshBComponent )
        {
        case EdgeTriComponent::Edge:
            ev0 = xf( ev0 );
            ev1 = xf( ev1 );
            break;
        case EdgeTriComponent::Tri:
            fv0 = xf( fv0 );
            fv1 = xf( fv1 );
            fv2 = xf( fv2 );
            break;
        }
    }

    return findTriangleSegmentIntersectionPrecise( fv0, fv1, fv2, ev0, ev1, converters );
}

void gatherEdgeInfo( const MeshTopology& topology, EdgeId e, FaceBitSet& faces, VertBitSet& orgs, VertBitSet& dests )
{
    if ( auto l = topology.left( e ) )
        faces.set( l );
    if ( auto r = topology.right( e ) )
        faces.set( r );
    orgs.set( topology.org( e ) );
    dests.set( topology.dest( e ) );
}

// removes the closed contours of two points, which have zero area, as their two segments coincide
void removeTwoPointLoops( ContinuousContours& contours )
{
    erase_if( contours, [] ( const ContinuousContour& c ) { return c.size() == 3 && isClosed( c ); } );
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
    // splits the ring of the origin of h, which starts a hole: every other start of a hole there takes the part from the end of the previous hole
    // to a new vertex, and h keeps the rest
    auto split = [&] ( EdgeId h )
    {
        for ( auto x = tp.next( h ); x != h; )
        {
            const auto next = tp.next( x );
            if ( !tp.left( x ) && holes.atomicTest( x ) )
            {
                const auto first = tp.next( h );
                tp.splice( h, x );
                tp.setOrg( first, addPoint( mesh.orgPnt( h ) ) );
            }
            x = next;
        }
    };
    for ( auto e : edges )
        split( e );
    for ( auto t : res )
        split( t.sym() );
    return res;
}

/// eliminates the smallest degeneracies of the boolean's result, which appear when several cut vertices are (almost) in one point and are rounded:
/// collapses zero-length or tiny edges, and flips the longest edges of the needle triangles, as BooleanParameters require;
/// the remaining vertices do not move. Otherwise the next boolean with this mesh breaks the ties of coincident vertices by other vertex ids
/// than this boolean did, or finds the triangles folded onto each other; updates the maps of the mapper and the cut edges;
/// only the edges and triangles with a vertex on cutEdges are checked, which is much faster than to check the whole large mesh;
/// but with forceCut everything is checked, since the cuts of two meshes are not stitched, and cutEdges has only one of them
void fixDegeneracies( Mesh& mesh, const BooleanParameters& params, std::vector<EdgeLoop>& cutEdges )
{
    const bool collapseTiny = params.collapseTinyEdges;
    const bool flip = params.flipNeedles;
    if ( !params.collapseZeroLengthEdges && !collapseTiny && !flip )
        return;
    MR_TIMER;
    const bool onlyCuts = !params.forceCut;
    auto* const mapper = params.mapper;
    const auto& topology = mesh.topology;
    EdgePath starts; // edges with the origins in all vertices of the cuts; one list, since there can be thousands of very short cuts
    if ( onlyCuts )
    {
        for ( const auto& loop : cutEdges )
        {
            starts.insert( starts.end(), loop.begin(), loop.end() );
            if ( !loop.empty() )
                starts.push_back( loop.back().sym() ); // the last vertex of not closed path
        }
    }

    float maxLen = 0; // the limit on the length of tiny edges and on the height of needles
    if ( collapseTiny || flip )
    {
        Box3f box;
        if ( onlyCuts )
        {
            for ( auto e : starts )
                box.include( mesh.orgPnt( e ) );
        }
        else
            box = mesh.computeBoundingBox();
        if ( !box.valid() )
            return;
        float maxCoord = 0;
        for ( int i = 0; i < 3; ++i )
            maxCoord = std::max( { maxCoord, std::abs( box.min[i] ), std::abs( box.max[i] ) } );
        maxLen = 2 * FLT_EPSILON * maxCoord; // from 2 to 4 distances between neighbor float values near maxCoord
    }
    const float maxLenSq = sqr( maxLen );
    const auto mayCollapse = [&, maxCollapseLenSq = collapseTiny ? maxLenSq : params.collapseZeroLengthEdges ? 0.0f : -1.0f] ( EdgeId e )
    {
        return mesh.edgeLengthSq( e ) <= maxCollapseLenSq;
    };

    // returns the longest edge of the left triangle of given edge
    const auto longestEdge = [&] ( EdgeId e )
    {
        auto res = e;
        for ( auto x : leftRing( topology, e ) )
            if ( mesh.edgeLengthSq( x ) > mesh.edgeLengthSq( res ) )
                res = x;
        return res;
    };
    // whether the height of the left triangle on its longest edge is not more than maxLen;
    // large aspect ratio is not enough: an obtuse triangle can have it and be rather wide
    const auto isNeedle = [&] ( EdgeId longest )
    {
        return mesh.leftDirDblArea( longest ).lengthSq() <= maxLenSq * mesh.edgeLengthSq( longest );
    };
    // orients given edge to have its smaller triangle to the left
    const auto withSmallerLeft = [&] ( EdgeId e )
    {
        return mesh.dblArea( topology.left( e ) ) > mesh.dblArea( topology.right( e ) ) ? e.sym() : e;
    };

    UndirectedEdgeBitSet badEdges( topology.undirectedEdgeSize() ); // the edges to collapse and the longest edges of needles
    // checks given edge and its left triangle
    const auto check = [&] ( EdgeId e )
    {
        if ( mayCollapse( e ) )
            badEdges.atomicTestSetQuick( e.undirected() );
        if ( !flip || !topology.left( e ) )
            return;
        if ( const auto longest = longestEdge( e ); isNeedle( longest ) )
            badEdges.atomicTestSetQuick( longest.undirected() );
    };
    if ( onlyCuts )
    {
        ParallelFor( starts, [&] ( size_t i )
        {
            for ( auto e : orgRing( topology, starts[i] ) )
                check( e );
        } );
    }
    else
    {
        ParallelFor( 0_ue, UndirectedEdgeId( badEdges.size() ), [&] ( UndirectedEdgeId ue )
        {
            if ( topology.isLoneEdge( ue ) )
                return;
            check( EdgeId( ue ) );
            check( EdgeId( ue ).sym() );
        } );
    }
    if ( badEdges.none() )
        return;

    // the edges between the parts of two meshes keep their places
    UndirectedEdgeBitSet notFlippable;
    if ( flip )
    {
        notFlippable.resize( topology.undirectedEdgeSize() );
        for ( const auto& loop : cutEdges )
            for ( auto e : loop )
                notFlippable.set( e.undirected() );
    }

    // the order of changes is important: if (rem) takes the place of (del), then only the later flips of (rem) move the edge from that place
    struct DeletedEdge
    {
        EdgeId del, rem;
        int time = 0;
    };
    int time = 0;
    HashMap<UndirectedEdgeId, DeletedEdge> deletedEdges; // deleted edge -> ( it, the edge in its place or invalid )
    HashMap<UndirectedEdgeId, int> flippedEdges; // edge -> the time of its last flip
    HashMap<VertId, VertId> replacedVerts; // deleted vertex -> the vertex in its place
    HashMap<FaceId, FaceId> faceSources; // the triangle after a flip -> the triangle before all changes, which it is a part of
    decimateMesh( mesh, {
        .strategy = DecimateStrategy::ShortestEdgeFirst,
        .maxCollapsibleEdgeLen = maxLen, // it limits the deviation of flips as well
        .maxTriangleAspectRatio = FLT_MAX,
        .criticalTriAspectRatio = maxLen > 0 ? 1e4f : FLT_MAX, // to flip the longest edges of needles, and to collapse tiny edges near them
        .preventNormalFlips = false, // no point moves, or too short edges to spoil a good triangle
        .optimizeVertexPos = false,
        .selectBetterEnd = false,
        .notFlippable = flip ? &notFlippable : nullptr,
        .collapseNearNotFlippable = true,
        .edgesToCollapse = &badEdges,
        .maxAngleChange = flip ? PI_F / 3 : -1.0f,
        .preCollapse = [&] ( EdgeId e, const Vector3f& )
        {
            if ( !mayCollapse( e ) )
                return false; // maxCollapsibleEdgeLen is larger for the sake of flips
            replacedVerts[topology.dest( e )] = topology.org( e );
            return true;
        },
        .onEdgeDel = [&] ( EdgeId del, EdgeId rem ) { deletedEdges[del.undirected()] = { del, rem, ++time }; },
        .canFlip = [&] ( UndirectedEdgeId ue )
        {
            // only if one triangle is a needle and the edge is its longest one, both triangles after the flip are the parts of the other triangle;
            // otherwise they can be the parts of different original triangles
            const auto e = withSmallerLeft( ue );
            return mesh.edgeLengthSq( longestEdge( e ) ) <= mesh.edgeLengthSq( e ) && isNeedle( e );
        },
        .preFlip = [&] ( UndirectedEdgeId ue )
        {
            flippedEdges[ue] = ++time;
            const auto e = withSmallerLeft( ue );
            const auto needle = topology.left( e ), other = topology.right( e );
            const auto it = faceSources.find( other );
            const auto source = it != faceSources.end() ? it->second : other;
            faceSources[needle] = source;
        }
    } );
    if ( time == 0 )
        return;

    // returns the edge in the place of given edge before all changes, or invalid edge if there is no such edge any more
    const auto mapEdge = [&] ( EdgeId x )
    {
        for ( int t = 0; x; )
        {
            if ( const auto it = flippedEdges.find( x.undirected() ); it != flippedEdges.end() && it->second > t )
                return EdgeId{};
            const auto it = deletedEdges.find( x.undirected() );
            if ( it == deletedEdges.end() )
                break;
            const auto [del, rem, delTime] = it->second;
            x = !rem ? EdgeId{} : x == del ? rem : rem.sym();
            t = delTime;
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
        if ( !faceSources.empty() )
        {
            // the edges between the parts of two meshes are not flipped, so a triangle and its source are always from the same mesh
            HashMap<FaceId, FaceId> sourceOrigins;
            for ( const auto& [_, source] : faceSources )
                sourceOrigins[source] = {};
            for ( auto& m : mapper->maps )
            {
                for ( auto& [_, origin] : sourceOrigins )
                    origin = {};
                ParallelFor( m.cut2newFaces, [&] ( FaceId f )
                {
                    if ( auto nf = m.cut2newFaces[f]; nf && f < m.cut2origin.size() )
                        if ( auto it = sourceOrigins.find( nf ); it != sourceOrigins.end() )
                            it->second = m.cut2origin[f]; // no races: cut2newFaces is 1-1
                } );
                ParallelFor( m.cut2newFaces, [&] ( FaceId f )
                {
                    if ( auto nf = m.cut2newFaces[f]; nf && f < m.cut2origin.size() )
                        if ( auto it = faceSources.find( nf ); it != faceSources.end() )
                            if ( auto origin = sourceOrigins.find( it->second )->second )
                                m.cut2origin[f] = origin;
                } );
            }
        }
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
    // where three sheets meet at a point, the contours cross on each of them: the cut splits them there, so the paths pass the crossings
    auto cutRes = cutMesh( mesh, intContours, { .sortData = &sortData, .new2OldMap = outNew2Old ? &new2Old : nullptr,
        .forceFillMode = CutMeshParameters::ForceFill::SplitCrossings } );
    // the vertices at the crossings: new vertices that two paths leave (or one path twice), unlike the vertices at the points of the contours
    VertBitSet leftOnce( mesh.topology.vertSize() ), crossings( mesh.topology.vertSize() );
    for ( const auto& path : cutRes.resultCut )
        for ( auto e : path )
            if ( const auto v = mesh.topology.org( e ); leftOnce.test_set( v ) && v >= firstNewVert )
                crossings.set( v );
    // the cut reports the faces that it could not cut well, as those of the crossings that it could not split
    if ( cutRes.fbsWithContourIntersections.any() )
        return unexpected( fmt::format( "Self-Boolean has nested intersections on {} faces", cutRes.fbsWithContourIntersections.count() ) );
#ifndef NDEBUG
    // so every new face is a triangle: a failed monotone split, which can leave a polygon, is reported
    for ( auto f = firstNewFace; f < mesh.topology.faceSize(); ++f )
        assert( !mesh.topology.hasFace( f ) || mesh.topology.isLeftTri( mesh.topology.edgeWithLeft( f ) ) );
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
    mesh.topology.edgeReserve( mesh.topology.edgeSize() + 2 * cutEdges );
    mesh.topology.vertReserve( mesh.topology.vertSize() + cutEdges );
    mesh.points.reserve( mesh.topology.vertSize() + cutEdges );
    const auto firstCutEdge = mesh.topology.makeEdges( int( cutEdges ) );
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
    auto cutAndStitch = [&] ( int pair )
    {
        const int f = 2 * pair, s = f + 1;
        if ( changes[f].dropped )
            return;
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
        mesh.topology.vertResize( mesh.topology.vertSize() + cutEdges );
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
        fixDegeneracies( result.mesh, params, outCutEdges );
    }
    else
        result.errorString = res.error();
    return result;
}

Expected<BooleanResultPoints> getBooleanPoints( const Mesh& meshA, const Mesh& meshB,
    BooleanOperation operation, const AffineXf3f* rigidB2A )
{
    MR_TIMER;

    BooleanResultPoints result;
    result.meshAVerts.resize( meshA.topology.lastValidVert() + 1 );
    result.meshBVerts.resize( meshB.topology.lastValidVert() + 1 );

    const auto converters = getVectorConverters( meshA, meshB, rigidB2A );
    const auto intersections = findCollidingEdgeTrisPrecise( meshA, meshB, converters.toInt, rigidB2A );
    result.intersectionPoints.reserve( intersections.size() );

    FaceBitSet collFacesA, collFacesB;
    VertBitSet destVertsA, destVertsB, orgVertsA, orgVertsB;
    collFacesA.resize( meshA.topology.lastValidFace() + 1 );
    collFacesB.resize( meshB.topology.lastValidFace() + 1 );
    orgVertsA.resize( meshA.topology.lastValidVert() + 1 );
    orgVertsB.resize( meshB.topology.lastValidVert() + 1 );
    destVertsA.resize( meshA.topology.lastValidVert() + 1 );
    destVertsB.resize( meshB.topology.lastValidVert() + 1 );
    for ( const auto& et : intersections )
    {
        if ( et.isEdgeATriB() )
        {
            gatherEdgeInfo( meshA.topology, et.edge, collFacesA, orgVertsA, destVertsA );
            collFacesB.set( et.tri() );

            const auto isect = findEdgeTriIntersectionPoint( meshA, et.edge, meshB, et.tri(), converters, rigidB2A, EdgeTriComponent::Tri );
            result.intersectionPoints.emplace_back( isect );
        }
        else
        {
            gatherEdgeInfo( meshB.topology, et.edge, collFacesB, orgVertsB, destVertsB );
            collFacesA.set( et.tri() );

            const auto isect = findEdgeTriIntersectionPoint( meshB, et.edge, meshA, et.tri(), converters, rigidB2A, EdgeTriComponent::Edge );
            result.intersectionPoints.emplace_back( isect );
        }
    }

    if ( orgVertsA.intersects( destVertsA ) || orgVertsB.intersects( destVertsB ) )
    {
        // in this case we are not able to detect inside outside correctly
        BooleanResultMapper mapper;
        auto boolRes = MR::boolean( meshA, meshB, operation, rigidB2A, &mapper );
        if ( !boolRes.valid() )
            return unexpected( boolRes.errorString );

        if ( !mapper.maps[int( BooleanResultMapper::MapObject::A )].old2newVerts.empty() )
            for ( auto v : meshA.topology.getValidVerts() )
            {
                auto vn = mapper.maps[int( BooleanResultMapper::MapObject::A )].old2newVerts[v];
                if ( vn.valid() )
                    result.meshAVerts.set( v );
            }

        if ( !mapper.maps[int( BooleanResultMapper::MapObject::B )].old2newVerts.empty() )
            for ( auto v : meshB.topology.getValidVerts() )
            {
                auto vn = mapper.maps[int( BooleanResultMapper::MapObject::B )].old2newVerts[v];
                if ( vn.valid() )
                    result.meshBVerts.set( v );
            }

        return result;
    }

    auto collBordersA = findLeftBoundary( meshA.topology, collFacesA );
    auto collBordersB = findLeftBoundary( meshB.topology, collFacesB );

    const bool needInsidePartA = ( operation == BooleanOperation::Intersection || operation == BooleanOperation::InsideA || operation == BooleanOperation::DifferenceBA );
    const bool needInsidePartB = ( operation == BooleanOperation::Intersection || operation == BooleanOperation::InsideB || operation == BooleanOperation::DifferenceAB );

    if ( operation != BooleanOperation::InsideB && operation != BooleanOperation::OutsideB )
    {
        std::erase_if( collBordersA, [&] ( const EdgeLoop& edgeLoop )
        {
            return needInsidePartA != destVertsA.test( meshA.topology.dest( edgeLoop.front() ) );
        } );

        collFacesA = fillContourLeft( meshA.topology, collBordersA );
        result.meshAVerts = getInnerVerts( meshA.topology, collFacesA );

        // reset outer
        result.meshAVerts -= ( needInsidePartA ? destVertsA : orgVertsA );

        const auto aComponents = MeshComponents::getAllComponents(meshA);

        for ( const auto& aComponent : aComponents )
        {
            const auto aComponentVerts = getInnerVerts( meshA.topology, aComponent );
            if ( aComponentVerts.intersects( result.meshAVerts ) )
                continue;
            const bool inside = isInside( MeshPart( meshA, &aComponent ), MeshPart( meshB ), rigidB2A );
            if ( needInsidePartA == inside )
            {
                result.meshAVerts |= aComponentVerts;
            }
        }
    }

    if ( operation != BooleanOperation::InsideA && operation != BooleanOperation::OutsideA )
    {
        std::erase_if( collBordersB, [&] ( const EdgeLoop& edgeLoop )
        {
            return needInsidePartB != destVertsB.test( meshB.topology.dest( edgeLoop.front() ) );
        } );

        collFacesB = fillContourLeft(meshB.topology, collBordersB);
        result.meshBVerts = getInnerVerts( meshB.topology, collFacesB );

        // reset outer
        result.meshBVerts -= ( needInsidePartB ? destVertsB : orgVertsB );

        const auto bComponents = MeshComponents::getAllComponents(meshB);
        std::optional<AffineXf3f> rigidA2B;
        if ( rigidB2A )
            rigidA2B = rigidB2A->inverse();

        for ( const auto& bComponent : bComponents )
        {
            const auto bComponentVerts = getInnerVerts( meshB.topology, bComponent );
            if ( bComponentVerts.intersects( result.meshBVerts ) )
                continue;

            const bool inside = isInside( MeshPart( meshB, &bComponent ), MeshPart( meshA ), rigidA2B ? &*rigidA2B : nullptr );

            if ( needInsidePartB == inside  )
            {
                result.meshBVerts |= bComponentVerts;
            }
        }
    }

    return result;
}

} //namespace MR
