#include <MRMesh/MRTunnelDetector.h>
#include <MRMesh/MRMakeSphereMesh.h>
#include <MRMesh/MRMesh.h>
#include <MRMesh/MRTorus.h>
#include <MRMesh/MRUnionFind.h>
#include <MRMesh/MRBitSet.h>
#include <MRMesh/MREdgeMetric.h>
#include <MRMesh/MRInTreePathBuilder.h>
#include <MRMesh/MREdgePaths.h>
#include <MRMesh/MRCube.h>
#include <gtest/gtest.h>

namespace MR
{

TEST( MRMesh, FindMultiBoundaryNeighborhoodVerts )
{
    // tube circumference is 2*pi*0.1, so a neighborhood of radius 0.5 wraps around it, and one of radius 0.2 does not
    const auto torus = makeTorus( 1.0f, 0.1f, 64, 16 );
    const auto all = findMultiBoundaryNeighborhoodVerts( torus, 0.5f );
    ASSERT_TRUE( all.has_value() );
    EXPECT_EQ( *all, torus.topology.getValidVerts() );

    const auto none = findMultiBoundaryNeighborhoodVerts( torus, 0.2f );
    ASSERT_TRUE( none.has_value() );
    EXPECT_TRUE( none->none() );

    const auto sphere = makeUVSphere( 1.0f, 32, 32 );
    const auto sphereRes = findMultiBoundaryNeighborhoodVerts( sphere, 0.5f );
    ASSERT_TRUE( sphereRes.has_value() );
    EXPECT_TRUE( sphereRes->none() );
}

TEST( MRMesh, FindMinimalSpanningTree )
{
    const auto torus = makeTorus( 1.0f, 0.1f, 64, 16 );
    const auto tree = findMinimalSpanningTree( torus, edgeLengthMetric( torus ) );
    ASSERT_TRUE( tree.has_value() );

    // spanning tree of a connected mesh has exactly (numVerts - 1) edges, and they form no cycle
    EXPECT_EQ( tree->count() + 1, torus.topology.numValidVerts() );
    UnionFind<VertId> uf( torus.topology.vertSize() );
    for ( UndirectedEdgeId ue : *tree )
        EXPECT_TRUE( uf.unite( torus.topology.org( ue ), torus.topology.dest( ue ) ).second );

    // closed genus-1 surface has exactly two basis tunnel loops
    const auto loops = detectBasisTunnels( torus );
    ASSERT_TRUE( loops.has_value() );
    EXPECT_EQ( loops->size(), 2 );
}

TEST( MRMesh, InTreePathBuilder )
{
    // two cubes: spanning forest consists of two trees
    auto mesh = makeCube();
    const auto numCubeVerts = mesh.topology.numValidVerts();
    mesh.addMesh( makeCube( Vector3f::diagonal( 1.0f ), Vector3f::diagonal( 2.0f ) ) );
    const auto tree = findMinimalSpanningTree( mesh, edgeLengthMetric( mesh ) );
    ASSERT_TRUE( tree.has_value() );
    EXPECT_EQ( tree->count() + 2, mesh.topology.numValidVerts() );

    const InTreePathBuilder builder( mesh.topology, *tree );
    const VertId a( 0 ), b( numCubeVerts - 1 ), c( numCubeVerts );

    const auto path = builder.build( a, b );
    ASSERT_FALSE( path.empty() );
    EXPECT_TRUE( isEdgePath( mesh.topology, path ) );
    EXPECT_EQ( mesh.topology.org( path.front() ), a );
    EXPECT_EQ( mesh.topology.dest( path.back() ), b );
    for ( auto e : path )
        EXPECT_TRUE( tree->test( e.undirected() ) );

    EXPECT_TRUE( builder.build( a, a ).empty() );
    EXPECT_TRUE( builder.build( a, c ).empty() ); // different trees
}

} //namespace MR
