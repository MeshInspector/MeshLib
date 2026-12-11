#include <MRMesh/MRNarrowConnections.h>
#include <MRMesh/MRMakeSphereMesh.h>
#include <MRMesh/MRMesh.h>
#include <MRMesh/MRTorus.h>
#include <MRMesh/MRBitSet.h>
#include <MRMesh/MRConstants.h>
#include <MRMesh/MRVector2.h>
#include <algorithm>
#include <cmath>
#include <gtest/gtest.h>

namespace MR
{

TEST( MRMesh, FindNarrowConnections )
{
    // tube circumference is 2*pi*0.1, so a neighborhood of radius 0.5 wraps around it, and one of radius 0.2 does not
    const auto torus = makeTorus( 1.0f, 0.1f, 64, 16 );
    const auto all = findNarrowConnections( torus );
    ASSERT_TRUE( all.has_value() );
    EXPECT_EQ( *all, torus.topology.getValidFaces() );

    const auto allCenters = findNarrowConnections( torus, { .sampleDistanceFactor = 0 } );
    ASSERT_TRUE( allCenters.has_value() );
    EXPECT_EQ( *allCenters, torus.topology.getValidFaces() );

    const auto none = findNarrowConnections( torus, { .radius = 0.2f } );
    ASSERT_TRUE( none.has_value() );
    EXPECT_TRUE( none->none() );

    // the torus area is about 3.95, and the area outside a neighborhood is about 3.3
    const auto enough = findNarrowConnections( torus, { .minAreaBehindFactor = 12 } );
    ASSERT_TRUE( enough.has_value() );
    EXPECT_EQ( *enough, torus.topology.getValidFaces() );
    const auto notEnough = findNarrowConnections( torus, { .minAreaBehindFactor = 14 } );
    ASSERT_TRUE( notEnough.has_value() );
    EXPECT_TRUE( notEnough->none() );

    const auto sphere = makeUVSphere( 1.0f, 32, 32 );
    const auto sphereRes = findNarrowConnections( sphere );
    ASSERT_TRUE( sphereRes.has_value() );
    EXPECT_TRUE( sphereRes->none() );

    // the neighborhoods surrounding the hole have two boundary loops, but there are no triangles behind the loop along the hole
    auto holed = makeUVSphere( 1.0f, 32, 32 );
    FaceBitSet cap( holed.topology.faceSize() );
    for ( auto f : holed.topology.getValidFaces() )
        if ( holed.triCenter( f ).z > 0.99f )
            cap.set( f );
    holed.topology.deleteFaces( cap );
    ASSERT_EQ( holed.topology.findHoleRepresentiveEdges().size(), 1 );
    const auto holedRes = findNarrowConnections( holed, { .radius = 1.0f, .findBetweenHoles = false } );
    ASSERT_TRUE( holedRes.has_value() );
    EXPECT_TRUE( holedRes->none() );

    const auto holedBetweenRes = findNarrowConnections( holed, { .radius = 1.0f } );
    ASSERT_TRUE( holedBetweenRes.has_value() );
    EXPECT_TRUE( holedBetweenRes->none() );

    // the upper and the lower parts of a sphere connected only by a bridge between the ends of one hole
    auto bridged = makeUVSphere( 1.0f, 32, 32 );
    FaceBitSet band( bridged.topology.faceSize() );
    for ( auto f : bridged.topology.getValidFaces() )
    {
        const auto c = bridged.triCenter( f );
        if ( std::abs( c.z ) < 0.2f && !( c.y > 0 && std::abs( c.x ) < 0.25f ) )
            band.set( f );
    }
    bridged.topology.deleteFaces( band );
    ASSERT_EQ( bridged.topology.findHoleRepresentiveEdges().size(), 1 );
    const auto bridgeLoopsRes = findNarrowConnections( bridged, { .findBetweenHoles = false } );
    ASSERT_TRUE( bridgeLoopsRes.has_value() );
    EXPECT_TRUE( bridgeLoopsRes->none() );
    const auto bridgeRes = findNarrowConnections( bridged );
    ASSERT_TRUE( bridgeRes.has_value() );
    for ( auto f : bridged.topology.getValidFaces() )
    {
        const auto c = bridged.triCenter( f );
        if ( std::abs( c.z ) < 0.2f )
        {
            EXPECT_TRUE( bridgeRes->test( f ) );
        }
        if ( std::abs( c.z ) > 0.9f )
        {
            EXPECT_FALSE( bridgeRes->test( f ) );
        }
    }

    // a thin spike on a sphere: the neighborhoods at its base don't reach its tip, which is too small to count
    auto spiked = makeUVSphere( 1.0f, 32, 32 );
    for ( auto & p : spiked.points )
    {
        const int ring = (int)std::lround( std::acos( std::clamp( p.z, -1.0f, 1.0f ) ) * 32 / PI_F );
        if ( ring > 4 )
            continue;
        const auto xy = Vector2f( p.x, p.y );
        const auto dir = xy.length() > 0 ? xy.normalized() : Vector2f();
        p = Vector3f( 0.05f * dir.x, 0.05f * dir.y, 1.0f + 0.1f * ( 4 - ring ) );
    }
    const auto spikedRes = findNarrowConnections( spiked, { .radius = 0.3f } );
    ASSERT_TRUE( spikedRes.has_value() );
    EXPECT_TRUE( spikedRes->none() );
    const auto spikedAnyRes = findNarrowConnections( spiked, { .radius = 0.3f, .minAreaBehindFactor = 0 } );
    ASSERT_TRUE( spikedAnyRes.has_value() );
    EXPECT_TRUE( spikedAnyRes->any() );
    for ( auto f : *spikedAnyRes )
    {
        EXPECT_GT( spiked.triCenter( f ).z, 0.9f );
    }

    // a strip of width 0.2: a neighborhood across it has two boundary paths between the holes on its sides,
    // but only one boundary loop without findBetweenHoles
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
    const auto stripLoopsRes = findNarrowConnections( strip, { .findBetweenHoles = false } );
    ASSERT_TRUE( stripLoopsRes.has_value() );
    EXPECT_TRUE( stripLoopsRes->none() );
    const auto stripRes = findNarrowConnections( strip );
    ASSERT_TRUE( stripRes.has_value() );
    // near the ends of the strip, a neighborhood has less than sqr( 0.5 ) area behind one of its boundaries
    for ( auto f : strip.topology.getValidFaces() )
    {
        const auto x = std::min( strip.triCenter( f ).x, 0.1f * nx - strip.triCenter( f ).x );
        if ( x > 2.5f )
        {
            EXPECT_TRUE( stripRes->test( f ) );
        }
        if ( x < 1.0f )
        {
            EXPECT_FALSE( stripRes->test( f ) );
        }
    }
}

TEST( MRMesh, FindNarrowConnectedArtifacts )
{
    const auto sphere = makeUVSphere( 1.0f, 32, 32 );
    const auto sphereRes = findNarrowConnectedArtifacts( sphere );
    ASSERT_TRUE( sphereRes.has_value() );
    EXPECT_TRUE( sphereRes->none() );

    // the upper cap of a sphere connected to the larger lower part only by a bridge between the ends of one hole
    auto bridged = makeUVSphere( 1.0f, 32, 32 );
    FaceBitSet band( bridged.topology.faceSize() );
    for ( auto f : bridged.topology.getValidFaces() )
    {
        const auto c = bridged.triCenter( f );
        if ( c.z > 0.3f && c.z < 0.7f && !( c.y > 0 && std::abs( c.x ) < 0.25f ) )
            band.set( f );
    }
    bridged.topology.deleteFaces( band );
    const auto res = findNarrowConnectedArtifacts( bridged );
    ASSERT_TRUE( res.has_value() );
    for ( auto f : bridged.topology.getValidFaces() )
    {
        const auto z = bridged.triCenter( f ).z;
        if ( z > 0.75f )
        {
            EXPECT_TRUE( res->test( f ) );
        }
        if ( z < 0.25f )
        {
            EXPECT_FALSE( res->test( f ) );
        }
    }
}

} //namespace MR
