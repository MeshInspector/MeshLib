#include <MRMesh/MRMeshTinyDegeneracies.h>
#include <MRMesh/MRBox.h>
#include <MRMesh/MRCube.h>
#include <MRMesh/MRMapEdge.h>
#include <MRMesh/MRMesh.h>
#include <gtest/gtest.h>
#include <cfloat>

namespace MR
{

TEST( MRMesh, TinyDegeneraciesLength )
{
    EXPECT_EQ( getTinyLength( Box3f( Vector3f( -4, 0, 0 ), Vector3f( 1, 2, 3 ) ) ), 8 * FLT_EPSILON );
    EXPECT_EQ( getTinyLength( Box3f() ), 0 );
}

TEST( MRMesh, TinyDegeneraciesCollapse )
{
    const auto cube = makeCube();
    const float tiny = getTinyLength( cube.computeBoundingBox() );

    // split an edge very close to its origin
    auto mesh0 = cube;
    const EdgeId e0( 0 );
    const auto v0 = mesh0.topology.org( e0 );
    const auto p = mesh0.orgPnt( e0 );
    const auto dir = mesh0.destPnt( e0 ) - p;
    const auto shortEdge = mesh0.splitEdge( e0, p + 0.8f * tiny * dir );
    ASSERT_GT( mesh0.edgeLength( shortEdge ), 0 );
    ASSERT_LE( mesh0.edgeLength( shortEdge ), tiny );
    const auto newVert = mesh0.topology.org( shortEdge ) == v0 ? mesh0.topology.dest( shortEdge ) : mesh0.topology.org( shortEdge );

    // the edge is short, but not of zero length
    auto mesh = mesh0;
    EXPECT_FALSE( eliminateTinyDegeneracies( mesh ).changed() );
    EXPECT_EQ( mesh, mesh0 );

    // the edge is out of the region
    VertBitSet region( mesh.topology.vertSize() );
    for ( auto v : cube.topology.getValidVerts() )
    {
        if ( v != v0 )
        {
            region.set( v );
        }
    }
    EXPECT_FALSE( eliminateTinyDegeneracies( mesh, { .maxEdgeLen = tiny, .region = &region } ).changed() );
    EXPECT_EQ( mesh, mesh0 );

    region.reset();
    region.set( v0 );
    const auto res = eliminateTinyDegeneracies( mesh, { .maxEdgeLen = tiny, .region = &region } );
    EXPECT_TRUE( res.changed() );
    EXPECT_TRUE( mesh.topology.checkValidity() );
    EXPECT_EQ( mesh.topology.numValidVerts(), 8 );
    EXPECT_EQ( mesh.topology.numValidFaces(), 12 );
    ASSERT_EQ( res.vertMap.size(), 1 );
    const auto [deleted, remaining] = *res.vertMap.begin();
    EXPECT_TRUE( ( deleted == newVert && remaining == v0 ) || ( deleted == v0 && remaining == newVert ) );
    EXPECT_TRUE( mesh.topology.hasVert( remaining ) );
    EXPECT_TRUE( res.faceMap.empty() );
    EXPECT_EQ( res.edgeMap.size(), 3 ); // the collapsed edge and one edge from each of two deleted triangles
    EXPECT_FALSE( mapEdge( res.edgeMap, shortEdge ) );
    EXPECT_FALSE( mapEdge( res.edgeMap, shortEdge.sym() ) );
    auto newVertId = [&, d = deleted, r = remaining] ( VertId v ) { return v == d ? r : v; };
    for ( const auto& [ue, e] : res.edgeMap )
    {
        EXPECT_TRUE( mesh.topology.isLoneEdge( ue ) );
        if ( e )
        {
            EXPECT_EQ( mesh.topology.org( e ), newVertId( mesh0.topology.org( ue ) ) );
            EXPECT_EQ( mesh.topology.dest( e ), newVertId( mesh0.topology.dest( ue ) ) );
        }
    }
}

TEST( MRMesh, TinyDegeneraciesFlip )
{
    const auto cube = makeCube();
    const float tiny = getTinyLength( cube.computeBoundingBox() );

    // split a face very close to the middle of its edge
    auto mesh0 = cube;
    const EdgeId e( 0 );
    const auto f = mesh0.topology.left( e );
    mesh0.splitFace( f, mesh0.edgeCenter( e ) + 0.8f * tiny * ( mesh0.triCenter( f ) - mesh0.edgeCenter( e ) ) );
    const auto needle = mesh0.topology.left( e );
    const auto other = mesh0.topology.right( e );

    // flips are off or prohibited
    auto mesh = mesh0;
    EXPECT_FALSE( eliminateTinyDegeneracies( mesh, { .maxEdgeLen = tiny } ).changed() );
    UndirectedEdgeBitSet notFlippable( mesh.topology.undirectedEdgeSize() );
    notFlippable.set( e.undirected() );
    EXPECT_FALSE( eliminateTinyDegeneracies( mesh, { .maxNeedleHeight = tiny, .notFlippable = &notFlippable } ).changed() );
    EXPECT_EQ( mesh, mesh0 );

    const auto res = eliminateTinyDegeneracies( mesh, { .maxEdgeLen = -1, .maxNeedleHeight = tiny } );
    EXPECT_TRUE( mesh.topology.checkValidity() );
    EXPECT_EQ( mesh.topology.numValidVerts(), 9 );
    EXPECT_EQ( mesh.topology.numValidFaces(), 14 );
    EXPECT_TRUE( res.vertMap.empty() );
    ASSERT_EQ( res.edgeMap.size(), 1 );
    EXPECT_EQ( res.edgeMap.begin()->first, e.undirected() );
    EXPECT_FALSE( res.edgeMap.begin()->second );
    ASSERT_EQ( res.faceMap.size(), 1 );
    EXPECT_EQ( res.faceMap.begin()->first, needle );
    EXPECT_EQ( res.faceMap.begin()->second, other );
    EXPECT_NEAR( mesh.area( needle ), 0.25, 1e-6 );
    EXPECT_NEAR( mesh.area( other ), 0.25, 1e-6 );
}

} // namespace MR
