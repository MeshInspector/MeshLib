#include <MRMesh/MRTopologyMetrics.h>
#include <MRMesh/MRMesh.h>
#include <MRMesh/MRCube.h>
#include <MRMesh/MRTorus.h>
#include <MRMesh/MRRingIterator.h>
#include <gtest/gtest.h>

namespace MR
{

TEST( MRMesh, computeTopologyMetrics )
{
    auto torus = makeTorus();
    auto m = computeTopologyMetrics( torus );
    EXPECT_EQ( m.numFaces, torus.topology.numValidFaces() );
    EXPECT_EQ( m.numVerts, torus.topology.numValidVerts() );
    EXPECT_EQ( m.numVertFans, m.numVerts );
    EXPECT_EQ( m.numNonManifoldVerts, 0 );
    EXPECT_EQ( m.numBdEdges, 0 );
    EXPECT_EQ( m.numHoles, 0 );
    EXPECT_EQ( m.numComponents, 1 );
    EXPECT_EQ( m.eulerCharacteristic, 0 );
    EXPECT_EQ( m.numHandles, 1 );

    // whole mesh with holes: the same result with null region and with all valid faces
    {
        auto holed = torus;
        FaceBitSet del( holed.topology.faceSize() );
        del.set( 0_f );
        del.set( 100_f );
        holed.topology.deleteFaces( del );
        const auto a = computeTopologyMetrics( holed );
        const auto b = computeTopologyMetrics( { holed, &holed.topology.getValidFaces() } );
        EXPECT_EQ( a.numFaces, b.numFaces );
        EXPECT_EQ( a.numUndirectedEdges, b.numUndirectedEdges );
        EXPECT_EQ( a.numBdEdges, b.numBdEdges );
        EXPECT_EQ( a.numVerts, b.numVerts );
        EXPECT_EQ( a.numVertFans, b.numVertFans );
        EXPECT_EQ( a.numHoles, 2 );
        EXPECT_EQ( b.numHoles, 2 );
        EXPECT_EQ( a.numHandles, 1 );
        EXPECT_EQ( b.numHandles, 1 );
    }

    // torus without one face
    FaceBitSet region = torus.topology.getValidFaces();
    region.reset( 0_f );
    m = computeTopologyMetrics( { torus, &region } );
    EXPECT_EQ( m.numBdEdges, 3 );
    EXPECT_EQ( m.numHoles, 1 );
    EXPECT_EQ( m.numComponents, 1 );
    EXPECT_EQ( m.numHandles, 1 );

    // the tube of torus is cut in one place: a cylinder
    region = torus.topology.getValidFaces();
    for ( auto f : torus.topology.getValidFaces() )
    {
        const auto c = torus.triCenter( f );
        if ( c.x > 0 && c.y > 0 && c.y < 0.36f * c.x ) // one segment of 16 along primary circle
            region.reset( f );
    }
    m = computeTopologyMetrics( { torus, &region } );
    EXPECT_EQ( m.numHoles, 2 );
    EXPECT_EQ( m.numComponents, 1 );
    EXPECT_EQ( m.numHandles, 0 );

    // two triangles of cube sharing only one vertex
    auto cube = makeCube();
    const auto& t = cube.topology;
    region.clear();
    region.resize( t.faceSize() );
    for ( auto f0 : t.getValidFaces() )
    {
        for ( auto e : orgRing( t, t.edgeWithLeft( f0 ) ) )
        {
            const auto f1 = t.left( e );
            if ( f1 == f0 || t.sharedEdge( f0, f1 ) )
                continue;
            region.set( f0 );
            region.set( f1 );
            break;
        }
        if ( region.any() )
            break;
    }
    ASSERT_EQ( region.count(), 2 );
    m = computeTopologyMetrics( { cube, &region } );
    EXPECT_EQ( m.numFaces, 2 );
    EXPECT_EQ( m.numUndirectedEdges, 6 );
    EXPECT_EQ( m.numBdEdges, 6 );
    EXPECT_EQ( m.numVerts, 5 );
    EXPECT_EQ( m.numVertFans, 6 );
    EXPECT_EQ( m.numNonManifoldVerts, 1 );
    EXPECT_EQ( m.numHoles, 2 );
    EXPECT_EQ( m.numComponents, 2 );
    EXPECT_EQ( m.eulerCharacteristic, 2 );
    EXPECT_EQ( m.numHandles, 0 );

    // empty region
    region.clear();
    m = computeTopologyMetrics( { cube, &region } );
    EXPECT_EQ( m.numFaces, 0 );
    EXPECT_EQ( m.numHandles, 0 );
}

} //namespace MR
