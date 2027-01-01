#include "MRMeshCollide.h"
#include "MRAABBTreeTraversal.hpp"
#include "MRMesh.h"
#include "MRParallelFor.h"
#include "MRTriangleIntersection.h"
#include "MREnums.h"
#include "MRTimer.h"
#include "MRTriMath.h"
#include "MRTriDist.h"
#include "MRExpected.h"
#include "MRMeshFixer.h"
#include "MRMeshProject.h"
#include "MRPrecisePredicates3.h"
#include "MRRingIterator.h"
#include "MRUnionFind.h"

#include <algorithm>
#include <atomic>
#include <optional>
#include <thread>

namespace MR
{

std::vector<FaceFace> findCollidingTriangles( const MeshPart & a, const MeshPart & b, const AffineXf3f * rigidB2A, bool firstIntersectionOnly )
{
    MR_TIMER;

    std::vector<FaceFace> res;
    const AABBTree & aTree = a.mesh.getAABBTree();
    const AABBTree & bTree = b.mesh.getAABBTree();
    if ( aTree.empty() || bTree.empty() )
        return res;

    NodeBitSet aNodes, bNodes;
    if ( a.region )
        aNodes = aTree.getNodesFromFaces( *a.region );
    if ( b.region )
        bNodes = bTree.getNodesFromFaces( *b.region );

    std::optional<LazyTransformedBoxes<NodeId>> bNodeBoxes;
    // the transformed boxes of the children of the internal nodes of b and of the triangles of its leaves, by four
    std::optional<LazyTransformedBoxes<size_t, AABBTree::SimdBoxes>> bChildBoxes, bLeafBoxes;
    if ( rigidB2A )
    {
        bNodeBoxes.emplace( bTree.numNodes(), *rigidB2A );
        bChildBoxes.emplace( bTree.simdNodes().size(), *rigidB2A );
        bLeafBoxes.emplace( bTree.numLeaves(), *rigidB2A );
    }
    auto bNodeBox = [&]( const WideNode & n ) { return bNodeBoxes ? bNodeBoxes->get( bTree.nodeId( n.ref ), n.box ) : n.box; };
    auto nodesIntersect = WideIntersect
    {
        [&]( const WideNode & an, const WideNode & bn )
        {
            return ( !a.region || aNodes.test( aTree.nodeId( an.ref ) ) ) && ( !b.region || bNodes.test( bTree.nodeId( bn.ref ) ) )
                && an.box.intersects( bNodeBox( bn ) );
        },
        // the same test of all children of a node at once
        [&]( bool aSide, const WideNode & parent, const WideNode & other )
        {
            const auto & tree = aSide ? aTree : bTree;
            const auto & regionNodes = aSide ? aNodes : bNodes;
            const bool parentRegion = ( aSide ? a.region : b.region ) != nullptr;
            const bool otherRegion = ( aSide ? b.region : a.region ) != nullptr;
            if ( otherRegion && !( aSide ? bNodes : aNodes ).test( ( aSide ? bTree : aTree ).nodeId( other.ref ) ) )
                return 0;
            const auto & sn = tree.simdNodes()[parent.ref];
            int m = !aSide && rigidB2A
                ? simdBoxesIntersect( bChildBoxes->get( size_t( parent.ref ), sn ), other.box ) // the transformed boxes of the children of b
                : simdBoxesIntersect( sn, aSide ? bNodeBox( other ) : other.box );
            if ( parentRegion )
                for ( int k = m; k; k &= k - 1 )
                    if ( const int i = Simd4::lowestBit( k ); !regionNodes.test( tree.nodeId( sn.child[i] ) ) )
                        m &= ~( 1 << i );
            return m;
        }
    };
    auto triNodeIntersect = [&]( int, const Box3f & aBox, const WideNode & bn ) { return aBox.intersects( bNodeBox( bn ) ); };
    // all triangles of leaf b at once
    auto trisIntersect = [&]( int, const Box3f & aBox, const WideNode & bn, const auto & bBoxes )
    {
        return simdBoxesIntersect( rigidB2A ? bLeafBoxes->get( size_t( ~bn.ref ), bBoxes ) : bBoxes(), aBox );
    };
    auto inRegions = [&]( int i, int j )
    {
        return ( !a.region || a.region->test( aTree.leafTris()[i].face ) ) && ( !b.region || b.region->test( bTree.leafTris()[j].face ) );
    };
    auto trianglesIntersect = [&]( int i, int j )
    {
        const auto & at = aTree.leafTris()[i];
        const auto & bt = bTree.leafTris()[j];
        Vector3f av[3], bv[3];
        for ( int k = 0; k < 3; ++k )
        {
            av[k] = a.mesh.points[at.verts[k]];
            bv[k] = b.mesh.points[bt.verts[k]];
            if ( rigidB2A )
                bv[k] = (*rigidB2A)( bv[k] );
        }
        return doTrianglesIntersect( Vector3d{ av[0] }, Vector3d{ av[1] }, Vector3d{ av[2] }, Vector3d{ bv[0] }, Vector3d{ bv[1] }, Vector3d{ bv[2] } );
    };
    const WideNodePair rootPair{ rootWideNode( aTree ), rootWideNode( bTree ) };
    if ( !nodesIntersect( rootPair.a, rootPair.b ) )
        return res;

    if ( firstIntersectionOnly )
    {
        // ordered subtasks for parallel traversals, each testing triangles as soon as it reaches them;
        // the intersection from the first subtask that has one is returned, the same in every run; 6 levels -> at most 4^6 = 2^12 subtasks
        auto split = [&]( const WideNodePair & s, auto && push ) { return splitWidePair( aTree, bTree, s, nodesIntersect, push ); };
        const auto subtasks = makeWideSubtasks( { rootPair }, 6, split );

        std::atomic<size_t> firstFound{ subtasks.size() };
        std::vector<std::pair<int, int>> found( subtasks.size() );
        tbb::enumerable_thread_specific<std::vector<WideNodePair>> stacks;
        ParallelFor( size_t( 0 ), subtasks.size(), stacks, [&]( size_t i, std::vector<WideNodePair> & stack )
        {
            stack.clear();
            stack.push_back( subtasks[i] );
            while ( !stack.empty() && i < firstFound.load( std::memory_order_relaxed ) )
            {
                const auto s = stack.back();
                stack.pop_back();
                if ( split( s, [&stack]( const WideNodePair & c ) { stack.push_back( c ); } ) )
                    continue;
                const bool none = forWideLeafTris( aTree, bTree, s, triNodeIntersect, trisIntersect, [&]( int ti, int tj )
                {
                    if ( !inRegions( ti, tj ) || !trianglesIntersect( ti, tj ) )
                        return true;
                    found[i] = { ti, tj };
                    return false;
                } );
                if ( none )
                    continue;
                auto known = firstFound.load( std::memory_order_relaxed );
                while ( i < known && !firstFound.compare_exchange_weak( known, i ) ) { }
                return;
            }
        } );

        if ( const auto i = firstFound.load(); i < subtasks.size() )
            res.push_back( FaceFace( aTree.leafTris()[found[i].first].face, bTree.leafTris()[found[i].second].face ) );
        return res;
    }

    // the pairs of triangles with intersecting boxes, as their indices in leafTris()
    std::vector<std::pair<int, int>> tris;
    Vector<WideNodePair> stack;
    stack.push_back( rootPair );
    while ( !stack.empty() )
    {
        const auto s = stack.back();
        stack.pop_back();
        if ( splitWidePair( aTree, bTree, s, nodesIntersect, [&stack]( const WideNodePair & c ) { stack.push_back( c ); } ) )
            continue;
        forWideLeafTris( aTree, bTree, s, triNodeIntersect, trisIntersect, [&]( int i, int j )
        {
            if ( inRegions( i, j ) )
                tris.emplace_back( i, j );
            return true;
        } );
    }

    res.resize( tris.size() );
    ParallelFor( res, [&] ( size_t i )
    {
        const auto [ti, tj] = tris[i];
        res[i] = trianglesIntersect( ti, tj ) ? FaceFace( aTree.leafTris()[ti].face, bTree.leafTris()[tj].face ) : FaceFace{};
    } );
    res.erase( std::remove_if( res.begin(), res.end(), []( const FaceFace & ff ) { return !ff.aFace.valid(); } ), res.end() );

    return res;
}

std::pair<FaceBitSet, FaceBitSet> findCollidingTriangleBitsets( const MeshPart& a, const MeshPart& b,
    const AffineXf3f* rigidB2A )
{
    const auto pairs = findCollidingTriangles( a, b, rigidB2A );
    FaceId aMax, bMax;
    for ( const auto & p : pairs )
    {
        aMax = std::max( aMax, p.aFace );
        bMax = std::max( bMax, p.bFace );
    }

    std::pair<FaceBitSet, FaceBitSet> res;
    res.first.resize( aMax + 1 );
    res.second.resize( bMax + 1 );
    for ( const auto & p : pairs )
    {
        res.first.set( p.aFace );
        res.second.set( p.bFace );
    }
    return res;
}

inline std::pair<int, int> sharedVertex( const VertId av[3], const VertId bv[3] )
{
    for ( int i = 0; i < 3; ++i )
    {
        for ( int j = 0; j < 3; ++j )
        {
            if ( av[i] == bv[j] )
                return { i, j };
        }
    }
    return { -1, -1 };
}

/// finds all pairs, or only their faces, or with both outputs null stops at the first collision
static Expected<bool> findSelfCollisions(
    const MeshPart& mp,
    std::vector<FaceFace> * outCollidingPairs,
    FaceBitSet * outCollidingFaces,
    ProgressCallback cb,
    const Face2RegionMap * regionMap,
    bool touchIsIntersection )
{
    MR_TIMER;
    const AABBTree & tree = mp.mesh.getAABBTree();
    if ( tree.empty() )
        return false;

    auto nodesIntersect = []( const WideNode & x, const WideNode & y ) { return x.box.intersects( y.box ); };
    auto split = [&]( const WideNodePair & s, auto && push ) { return splitSelfWidePair( tree, s, nodesIntersect, push ); };
    // 8 levels -> at most 4^8 subtasks
    const auto root = rootWideNode( tree );
    const auto subtasks = makeWideSubtasks( { WideNodePair{ root, root } }, 8, split );
    if ( !reportProgress( cb, 0.08f ) )
        return unexpectedOperationCanceled();

    auto sb = subprogress( cb, 0.08f, 0.92f );

    std::vector<std::vector<FaceFace>> subtaskRes( subtasks.size() );

    auto mainThreadId = std::this_thread::get_id();
    std::atomic<bool> keepGoing{ true };
    std::atomic<size_t> numDone;
    // checks subtasks in parallel
    tbb::parallel_for( tbb::blocked_range<size_t>( 0, subtasks.size() ),
        [&]( const tbb::blocked_range<size_t>& range )
    {
        Vector<WideNodePair> mySubtasks;
        for ( auto is = range.begin(); is < range.end(); ++is )
        {
            if ( sb && !keepGoing.load( std::memory_order_relaxed ) )
                break;

            std::vector<FaceFace> myRes;
            // returns false to stop the search
            auto onTris = [&tree, &mp, &myRes, regionMap, outCollidingPairs, outCollidingFaces, &keepGoing, touchIsIntersection]( int ia, int ib )
                {
                    const auto & aLt = tree.leafTris()[ia];
                    const auto aFace = aLt.face;
                    if ( mp.region && !mp.region->test( aFace ) )
                        return true;
                    const auto & bLt = tree.leafTris()[ib];
                    const auto bFace = bLt.face;
                    if ( mp.region && !mp.region->test( bFace ) )
                        return true;
                    if ( regionMap && ( *regionMap )[aFace] != ( *regionMap )[bFace] )
                        return true;
                    if ( outCollidingFaces && outCollidingFaces->atomicTest( aFace ) && outCollidingFaces->atomicTest( bFace ) )
                        return true;

                    VertId av[3], bv[3];
                    Triangle3d ap, bp;

                    // the triangles can share an edge only if they share two vertices (the tree has the vertices of its triangles)
                    int numSharedVerts = 0;
                    for ( auto va : aLt.verts )
                        for ( auto vb : bLt.verts )
                            numSharedVerts += va == vb;
                    const auto se = numSharedVerts >= 2 ? mp.mesh.topology.sharedEdge( aFace, bFace ) : EdgeId{};
                    if ( se )
                    {
                        mp.mesh.topology.getLeftTriVerts( se, av[0], av[1], av[2] );
                        mp.mesh.topology.getLeftTriVerts( se.sym(), bv[0], bv[1], bv[2] );
                    }
                    else
                    {
                        // the same as getTriVerts of the faces: the tree of the mesh keeps the vertices in this order
                        for ( int j = 0; j < 3; ++j )
                        {
                            av[j] = aLt.verts[j];
                            bv[j] = bLt.verts[j];
                        }
                    }
                    for ( int j = 0; j < 3; ++j )
                    {
                        ap[j] = Vector3d{ mp.mesh.points[av[j]] };
                        bp[j] = Vector3d{ mp.mesh.points[bv[j]] };
                    }
                    if ( se )
                    {
                        if ( !touchIsIntersection )
                            return true; // triangles sharing an edge may only touch one another

                        const auto na = normal( ap );
                        const auto nb = normal( bp );
                        constexpr auto epsSq = sqr( 1e-5 ); // angle must less than 5.73e-4 deg to consider two faces coplanar
                        if ( cross( na, nb ).lengthSq() > epsSq )
                            return true; // triangles are not coplanar

                        if ( dot( na, nb ) > 0 )
                            return true; // triangles are coplanar, but same-oriented, so they are separated by the shared edge

                        // triangles overlap in one plane
                    }
                    else if ( auto sv = sharedVertex( av, bv ); sv.first >= 0 )
                    {
                        // shared vertex
                        const int j = sv.first;
                        const int k = sv.second;
                        if ( !doTriangleSegmentIntersect( ap[0], ap[1], ap[2], bp[( k + 1 ) % 3], bp[( k + 2 ) % 3] ) &&
                             !doTriangleSegmentIntersect( bp[0], bp[1], bp[2], ap[( j + 1 ) % 3], ap[( j + 2 ) % 3] ) )
                        {
                            // check touching too
                            if ( !touchIsIntersection ||
                                  ( !isPointInTriangle( ap[( j + 1 ) % 3], bp[0], bp[1], bp[2] ) &&
                                    !isPointInTriangle( ap[( j + 2 ) % 3], bp[0], bp[1], bp[2] ) &&
                                    !isPointInTriangle( bp[( k + 1 ) % 3], ap[0], ap[1], ap[2] ) &&
                                    !isPointInTriangle( bp[( k + 2 ) % 3], ap[0], ap[1], ap[2] ) ) )
                                return true;
                            // else not touching
                        }
                    }
                    else if ( auto td = findTriTriDistance( { ap[0], ap[1], ap[2] }, { bp[0], bp[1], bp[2] }, { .upDistLimitSq = 0, .upLimitCheck = touchIsIntersection ? UpLimitCheck::Greater : UpLimitCheck::GreaterOrEqual } );
                        td.distSq > 0 || ( !touchIsIntersection && !td.overlap ) )
                    {
                        return true;
                    }
                    if ( outCollidingFaces )
                    {
                        outCollidingFaces->atomicTestSetQuick( aFace );
                        outCollidingFaces->atomicTestSetQuick( bFace );
                        return true;
                    }
                    myRes.emplace_back( aFace, bFace );
                    if ( !outCollidingPairs )
                    {
                        keepGoing.store( false, std::memory_order_relaxed );
                        return false;
                    }
                    return true;
                };

            mySubtasks.push_back( subtasks[is] );
            while ( !mySubtasks.empty() )
            {
                const auto s = mySubtasks.back();
                mySubtasks.pop_back();
                if ( split( s, [&mySubtasks]( const WideNodePair & c ) { mySubtasks.push_back( c ); } ) )
                    continue;
                if ( !forWideLeafTris<true>( tree, tree, s,
                    []( int, const Box3f & aBox, const WideNode & n ) { return aBox.intersects( n.box ); },
                    []( int, const Box3f & aBox, const WideNode &, const auto & bBoxes ) { return simdBoxesIntersect( bBoxes(), aBox ); },
                    onTris ) )
                {
                    mySubtasks.clear();
                    break;
                }
            }

            subtaskRes[is] = std::move( myRes );
        }

        if ( cb )
            numDone += range.size();

        if ( sb && std::this_thread::get_id() == mainThreadId )
        {
            if ( !reportProgress( sb, float( numDone ) / subtasks.size() ) )
                keepGoing.store( false, std::memory_order_relaxed );
        }
    } );

    // unite results from sub-trees into final vector
    size_t cols = 0;
    for ( const auto & s : subtaskRes )
        cols += s.size();

    if ( !outCollidingPairs && cols > 0 )
        return true; // even if keepGoing = false

    if ( !keepGoing.load( std::memory_order_relaxed ) || !reportProgress( sb, 1.0f ) )
        return unexpectedOperationCanceled();

    if ( outCollidingPairs )
    {
        outCollidingPairs->reserve( outCollidingPairs->size() + cols );
        for ( const auto & s : subtaskRes )
            outCollidingPairs->insert( outCollidingPairs->end(), s.begin(), s.end() );
    }

    if ( !reportProgress( cb, 1.0f ) )
        return unexpectedOperationCanceled();

    return outCollidingFaces ? outCollidingFaces->any() : cols > 0;
}

Expected<bool> findSelfCollidingTriangles( const MeshPart& mp, std::vector<FaceFace> * outCollidingPairs, ProgressCallback cb,
    const Face2RegionMap * regionMap, bool touchIsIntersection )
{
    return findSelfCollisions( mp, outCollidingPairs, nullptr, cb, regionMap, touchIsIntersection );
}

Expected<std::vector<FaceFace>> findSelfCollidingTriangles( const MeshPart& mp, ProgressCallback cb,
    const Face2RegionMap* regionMap,
    bool touchIsIntersection )
{
    std::vector<FaceFace> res;
    auto exp = findSelfCollidingTriangles( mp, &res, cb, regionMap, touchIsIntersection );
    if ( !exp )
        return unexpected( std::move( exp.error() ) );
    return res;
}

Expected<FaceBitSet> findSelfCollidingTrianglesBS( const MeshPart& mp, ProgressCallback cb, const Face2RegionMap* regionMap, bool touchIsIntersection )
{
    MR_TIMER;

    FaceBitSet res( mp.mesh.topology.faceSize() );
    auto exp = findSelfCollisions( mp, nullptr, &res, cb, regionMap, touchIsIntersection );
    if ( !exp )
        return unexpected( std::move( exp.error() ) );
    return res;
}

Expected<bool> hasSelfCollisionsOrTouches( const MeshPart& mp, const ProgressCallback& progress )
{
    MR_TIMER;
    const auto [touchesCb, degenerateCb, crossingsCb, pairsCb] = splitProgress( progress, 0.4f, 0.45f, 0.7f );
    auto colliding = findSelfCollidingTriangles( mp, nullptr, touchesCb, nullptr, true );
    if ( !colliding || !*colliding )
        return colliding;

    const auto degenerate = findDegenerateFaces( mp, 1e5f, degenerateCb );
    if ( !degenerate )
        return unexpected( std::move( degenerate.error() ) );
    if ( degenerate->none() )
        return true;

    colliding = findSelfCollidingTriangles( mp, nullptr, crossingsCb );
    if ( !colliding || *colliding )
        return colliding;

    const auto pairs = findSelfCollidingTriangles( mp, pairsCb, nullptr, true );
    if ( !pairs )
        return unexpected( std::move( pairs.error() ) );

    const auto& topology = mp.mesh.topology;
    UnionFind<VertId> clusters( topology.vertSize() ); // of the vertices of adjacent degenerate triangles
    VertBitSet clusterVerts( topology.vertSize() );
    for ( auto f : *degenerate )
    {
        const auto vs = topology.getTriVerts( f );
        clusters.unite( vs[0], vs[1] );
        clusters.unite( vs[0], vs[2] );
        for ( auto v : vs )
            clusterVerts.set( v );
    }
    // the triangles around a degenerate triangle lie on one another even if they do not share an edge
    const auto nearSameCluster = [&] ( const FaceFace& ff )
    {
        for ( auto a : topology.getTriVerts( ff.aFace ) )
            if ( clusterVerts.test( a ) )
                for ( auto b : topology.getTriVerts( ff.bFace ) )
                    if ( clusterVerts.test( b ) && clusters.united( a, b ) )
                        return true;
        return false;
    };
    // two normal triangles lying on one another with opposite orientations, e.g. in a fin of zero thickness
    const auto folded = [&] ( const FaceFace& ff )
    {
        if ( degenerate->test( ff.aFace ) || degenerate->test( ff.bFace ) )
            return false;
        const auto na = mp.mesh.normal( ff.aFace );
        const auto nb = mp.mesh.normal( ff.bFace );
        return dot( na, nb ) < 0 && cross( na, nb ).lengthSq() < sqr( 1e-5f ); // the same tolerance as in findSelfCollidingTriangles
    };
    for ( const auto& ff : *pairs )
        if ( folded( ff ) || !nearSameCluster( ff ) )
            return true;
    return false;
}

bool isInside( const MeshPart & a, const MeshPart & b, const AffineXf3f * rigidB2A )
{
    auto cols = findCollidingTriangles( a, b, rigidB2A, true );
    if ( !cols.empty() )
        return false; // meshes intersect

    return isNonIntersectingInside( a, b, rigidB2A );
}

bool isNonIntersectingInside( const MeshPart& a, const MeshPart& b, const AffineXf3f* rigidB2A )
{
    auto aFace = a.mesh.topology.getFaceIds( a.region ).find_first();
    return isNonIntersectingInside( a.mesh, aFace, b, rigidB2A );
}

bool isNonIntersectingInside( const Mesh& a, FaceId aFace, const MeshPart& b, const AffineXf3f* rigidB2A /*= nullptr */ )
{
    if ( !aFace )
        return true; //consider empty mesh always inside

    Vector3f aPoint = a.triCenter( aFace );
    if ( rigidB2A )
        aPoint = rigidB2A->inverse()( aPoint );

    auto sd = findSignedDistance( aPoint, b );
    // a point projecting on the boundary of b is beyond the edge of an open surface, so it is outside whatever side it is on
    return sd && sd->dist < 0 && !sd->mtp( b.mesh.topology ).isBd( b.mesh.topology, b.region );
}

namespace
{

// true if given point is on the side of the plane of given face that its outer normal points away from
bool isBehindFacePrecise( const Mesh& m, FaceId f, const PreciseVertCoords& p,
    const CoordinateConverters& conv, int vertShift, const AffineXf3f* xf )
{
    std::array<PreciseVertCoords, 4> vs;
    m.topology.getTriVerts( f, vs[0].id, vs[1].id, vs[2].id );
    for ( int i = 0; i < 3; ++i )
    {
        const auto& q = m.points[vs[i].id];
        vs[i].pt = conv.toInt( xf ? ( *xf )( q ) : q );
        vs[i].id = VertId( int( vs[i].id ) + vertShift );
    }
    vs[3] = p;
    return orient3d( vs );
}

// true if the material of the mesh near given edge is not wider than a half-space;
// both faces of the edge must be present;
// all four points here are from the same mesh, so no shift of their ids is necessary
bool isConvexEdgePrecise( const Mesh& m, EdgeId e, const CoordinateConverters& conv, const AffineXf3f* xf )
{
    std::array<PreciseVertCoords, 4> vs;
    vs[0].id = m.topology.org( e );
    vs[1].id = m.topology.dest( e );
    vs[2].id = m.topology.dest( m.topology.next( e ) );        // apex of the left face
    vs[3].id = m.topology.dest( m.topology.next( e.sym() ) );  // apex of the right face
    for ( auto& v : vs )
    {
        const auto& q = m.points[v.id];
        v.pt = conv.toInt( xf ? ( *xf )( q ) : q );
    }
    // the left face is oriented so that its right-hand normal looks outside, and orient3d is true
    // when the apex of the right face is behind it, which makes the edge convex
    return orient3d( vs );
}

} //anonymous namespace

bool isNonIntersectingInsidePrecise( const Mesh& a, FaceId aFace, const MeshPart& b,
    const CoordinateConverters& conv, int aVertShift, int bVertShift,
    const AffineXf3f* xfA, const AffineXf3f* xfB )
{
    if ( !aFace )
        return true; //consider empty mesh always inside

    // only mesh vertices have the exact integer coordinates and the ids that the precise predicates need,
    // so a vertex of aFace is taken as the probe point
    VertId aVerts[3];
    a.topology.getTriVerts( aFace, aVerts[0], aVerts[1], aVerts[2] );
    const VertId aVert = aVerts[0];
    auto aPoint = a.points[aVert];
    if ( xfA )
        aPoint = ( *xfA )( aPoint );
    const auto proj = findProjection( aPoint, b, FLT_MAX, xfB );
    if ( !proj )
        return false; //no projection on b at all
    const auto projMtp = proj.mtp( b.mesh.topology );
    if ( projMtp.isBd( b.mesh.topology, b.region ) )
        return false; //projection beyond the boundary of b

    PreciseVertCoords probe;
    probe.id = VertId( int( aVert ) + aVertShift );
    probe.pt = conv.toInt( aPoint );
    const auto& btopo = b.mesh.topology;

    // the plane of one triangle decides only if the projection is strictly inside that triangle;
    // otherwise the probe point is in the normal cone of the edge or the vertex it projects on,
    // where the planes of the incident faces can disagree about the side the probe point is on
    if ( auto bVert = projMtp.inVertex( btopo ) )
    {
        std::optional<bool> behind;
        for ( EdgeId e : orgRing( btopo, bVert ) )
        {
            const auto l = btopo.left( e );
            if ( !l )
                continue;
            const bool cur = isBehindFacePrecise( b.mesh, l, probe, conv, bVertShift, xfB );
            if ( !behind )
                behind = cur;
            else if ( *behind != cur )
            {
                // the vertex is supported by a plane, and its normal cone looks outside of b if from
                // outside and inside if from inside, which the planes of the faces cannot tell apart;
                // the pseudonormal behind the sign of the distance can, being unreliable at the zero distance only
                AffineXf3f b2a;
                if ( xfA )
                    b2a = xfA->inverse();
                if ( xfB )
                    b2a = b2a * ( *xfB );
                return isNonIntersectingInside( a, aFace, b, ( xfA || xfB ) ? &b2a : nullptr );
            }
        }
        if ( behind )
            return *behind;
    }
    else if ( auto bEdgePoint = projMtp.onEdge( btopo ) )
    {
        const auto l = btopo.left( bEdgePoint.e );
        const auto r = btopo.right( bEdgePoint.e );
        if ( l && r )
        {
            const bool lBehind = isBehindFacePrecise( b.mesh, l, probe, conv, bVertShift, xfB );
            if ( lBehind == isBehindFacePrecise( b.mesh, r, probe, conv, bVertShift, xfB ) )
                return lBehind;
            // the faces disagree, so the edge is not flat, and the both wedges of an edge
            // cannot be non-empty: the probe point is outside of a convex edge and inside of a concave one
            return !isConvexEdgePrecise( b.mesh, bEdgePoint.e, conv, xfB );
        }
    }

    return isBehindFacePrecise( b.mesh, proj.proj.face, probe, conv, bVertShift, xfB );
}

} //namespace MR
