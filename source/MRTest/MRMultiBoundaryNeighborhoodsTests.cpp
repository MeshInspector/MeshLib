#include <MRMesh/MRMultiBoundaryNeighborhoods.h>
#include <MRMesh/MRMakeSphereMesh.h>
#include <MRMesh/MRMesh.h>
#include <MRMesh/MRTorus.h>
#include <MRMesh/MRBitSet.h>
#include <gtest/gtest.h>

namespace MR
{

TEST( MRMesh, FindMultiBoundaryNeighborhoods )
{
    // tube circumference is 2*pi*0.1, so a neighborhood of radius 0.5 wraps around it, and one of radius 0.2 does not
    const auto torus = makeTorus( 1.0f, 0.1f, 64, 16 );
    const auto all = findMultiBoundaryNeighborhoods( torus );
    ASSERT_TRUE( all.has_value() );
    EXPECT_EQ( *all, torus.topology.getValidFaces() );

    const auto none = findMultiBoundaryNeighborhoods( torus, { .radius = 0.2f } );
    ASSERT_TRUE( none.has_value() );
    EXPECT_TRUE( none->none() );

    const auto sphere = makeUVSphere( 1.0f, 32, 32 );
    const auto sphereRes = findMultiBoundaryNeighborhoods( sphere );
    ASSERT_TRUE( sphereRes.has_value() );
    EXPECT_TRUE( sphereRes->none() );

    // by default, the neighborhoods surrounding the hole have two boundaries
    auto holed = makeUVSphere( 1.0f, 32, 32 );
    FaceBitSet cap( holed.topology.faceSize() );
    for ( auto f : holed.topology.getValidFaces() )
        if ( holed.triCenter( f ).z > 0.99f )
            cap.set( f );
    holed.topology.deleteFaces( cap );
    ASSERT_EQ( holed.topology.findHoleRepresentiveEdges().size(), 1 );
    const auto holedRes = findMultiBoundaryNeighborhoods( holed, { .radius = 1.0f } );
    ASSERT_TRUE( holedRes.has_value() );
    EXPECT_TRUE( holedRes->any() );

    // if the hole is not a boundary, then the neighborhoods around it or touching it have only one boundary
    const auto holedIgnoreRes = findMultiBoundaryNeighborhoods( holed, { .radius = 1.0f, .ignoreHoleBoundaries = true } );
    ASSERT_TRUE( holedIgnoreRes.has_value() );
    EXPECT_TRUE( holedIgnoreRes->none() );

    // a strip of width 0.2: a neighborhood across it has two boundary paths between the holes on its sides,
    // but only one boundary loop if the holes are not ignored
    constexpr int nx = 100, ny = 2;
    VertCoords points;
    for ( int y = 0; y <= ny; ++y )
        for ( int x = 0; x <= nx; ++x )
            points.push_back( Vector3f( 0.1f * x, 0.1f * y, 0.0f ) );
    Triangulation t;
    const auto id = [&]( int x, int y ) { return VertId( y * ( nx + 1 ) + x ); };
    for ( int y = 0; y < ny; ++y )
        for ( int x = 0; x < nx; ++x )
        {
            t.push_back( { id( x, y ), id( x + 1, y ), id( x + 1, y + 1 ) } );
            t.push_back( { id( x, y ), id( x + 1, y + 1 ), id( x, y + 1 ) } );
        }
    const auto strip = Mesh::fromTriangles( points, t );
    const auto stripLoopsRes = findMultiBoundaryNeighborhoods( strip );
    ASSERT_TRUE( stripLoopsRes.has_value() );
    EXPECT_TRUE( stripLoopsRes->none() );
    const auto stripRes = findMultiBoundaryNeighborhoods( strip, { .ignoreHoleBoundaries = true } );
    ASSERT_TRUE( stripRes.has_value() );
    // near the ends of the strip, a neighborhood has a boundary only on one side
    for ( auto f : strip.topology.getValidFaces() )
    {
        if ( const auto x = strip.triCenter( f ).x; x > 0.5f && x < 0.1f * nx - 0.5f )
        {
            EXPECT_TRUE( stripRes->test( f ) );
        }
    }

    // with a smaller minimum, more triangles near the ends of the strip are selected; no triangle is in that many neighborhoods
    const auto stripRes1 = findMultiBoundaryNeighborhoods( strip, { .minNeighborhoods = 1, .ignoreHoleBoundaries = true } );
    ASSERT_TRUE( stripRes1.has_value() );
    EXPECT_TRUE( stripRes->is_subset_of( *stripRes1 ) );
    const auto stripResMany = findMultiBoundaryNeighborhoods( strip, { .minNeighborhoods = strip.topology.numValidVerts(), .ignoreHoleBoundaries = true } );
    ASSERT_TRUE( stripResMany.has_value() );
    EXPECT_TRUE( stripResMany->none() );
}

} //namespace MR
