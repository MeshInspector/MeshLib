#include <MRMesh/MRPolylineDistance.h>
#include <MRMesh/MRPolyline.h>
#include <MRMesh/MRPolylineProject.h>
#include <MRMesh/MRAffineXf3.h>
#include <MRMesh/MRMatrix3.h>
#include <gtest/gtest.h>
#include <limits>

namespace MR
{

namespace
{

// a rigid transformation with rotation, as in the tests of meshes
const AffineXf3f cXf = AffineXf3f::translation( Vector3f( 3, 2, 1 ) ) * AffineXf3f::linear( Matrix3f::rotation( Vector3f( 1, 2, 3 ), 1.0f ) );

Polyline3 transformed( Polyline3 p, const AffineXf3f& xf )
{
    p.transform( xf );
    return p;
}

} // anonymous namespace

TEST( MRMesh, PolylineMaxDistance )
{
    const Polyline3 a( Contour3f{ { 0, 0, 0 }, { 1, 0, 0 } } );
    const Polyline3 b( Contour3f{ { 0, 0.5f, 0 }, { 0.5f, 0.5f, 0 }, { 3, 0.5f, 0 } } );

    EXPECT_EQ( findMaxDistance( a, a ).distSq, 0.0f );

    // from the vertex (3, 0.5, 0) of b to the end (1, 0, 0) of a
    auto r = findMaxDistanceOneWay( a, b );
    EXPECT_FLOAT_EQ( r.distSq, 4.25f );
    EXPECT_EQ( a.edgePoint( r.a ), Vector3f( 1, 0, 0 ) );
    EXPECT_EQ( b.edgePoint( r.b ), Vector3f( 3, 0.5f, 0 ) );

    // both vertices of a are at the distance 0.5 from b, and the one with the smaller id is taken:
    // (0, 0, 0) projects to the end vertex (0, 0.5, 0) of b
    r = findMaxDistanceOneWay( b, a );
    EXPECT_FLOAT_EQ( r.distSq, 0.25f );
    EXPECT_EQ( b.edgePoint( r.a ), Vector3f( 0, 0.5f, 0 ) );
    EXPECT_EQ( a.edgePoint( r.b ), Vector3f( 0, 0, 0 ) );

    r = findMaxDistance( a, b );
    EXPECT_FLOAT_EQ( r.distSq, 4.25f );
    EXPECT_EQ( a.edgePoint( r.a ), Vector3f( 1, 0, 0 ) );
    EXPECT_EQ( b.edgePoint( r.b ), Vector3f( 3, 0.5f, 0 ) );

    // the same points, but a and b are swapped
    r = findMaxDistance( b, a );
    EXPECT_FLOAT_EQ( r.distSq, 4.25f );
    EXPECT_EQ( b.edgePoint( r.a ), Vector3f( 3, 0.5f, 0 ) );
    EXPECT_EQ( a.edgePoint( r.b ), Vector3f( 1, 0, 0 ) );

    // b moved away, and the transformation returning it back; each point is returned in the space of its own polyline
    const auto xfInv = cXf.inverse();
    const auto movedB = transformed( b, xfInv );
    for ( const auto& res : { findMaxDistanceOneWay( a, movedB, &cXf ), findMaxDistance( a, movedB, &cXf ) } )
    {
        EXPECT_NEAR( res.distSq, 4.25f, 1e-5f );
        EXPECT_LE( ( a.edgePoint( res.a ) - Vector3f( 1, 0, 0 ) ).length(), 1e-5f );
        EXPECT_LE( ( cXf( movedB.edgePoint( res.b ) ) - Vector3f( 3, 0.5f, 0 ) ).length(), 1e-5f );
    }
    EXPECT_NEAR( findMaxDistanceOneWay( movedB, a, &xfInv ).distSq, 0.25f, 1e-5f );
    // the farthest point is found in the second direction
    r = findMaxDistance( movedB, a, &xfInv );
    EXPECT_NEAR( r.distSq, 4.25f, 1e-5f );
    EXPECT_LE( ( cXf( movedB.edgePoint( r.a ) ) - Vector3f( 3, 0.5f, 0 ) ).length(), 1e-5f );
    EXPECT_LE( ( a.edgePoint( r.b ) - Vector3f( 1, 0, 0 ) ).length(), 1e-5f );

    // the search stops at the given limit
    r = findMaxDistance( a, b, nullptr, 1.0f );
    EXPECT_FLOAT_EQ( r.distSq, 1.0f );
    EXPECT_FALSE( r.a.valid() );
    EXPECT_TRUE( r.b.valid() );

    // the limit is reached in the second direction only
    r = findMaxDistance( b, a, nullptr, 1.0f );
    EXPECT_FLOAT_EQ( r.distSq, 1.0f );
    EXPECT_TRUE( r.a.valid() );
    EXPECT_FALSE( r.b.valid() );

    const Polyline3 empty;
    r = findMaxDistance( empty, empty );
    EXPECT_EQ( r.distSq, 0.0f );
    EXPECT_FALSE( r.a.valid() );
    EXPECT_FALSE( r.b.valid() );
    EXPECT_EQ( findMaxDistanceOneWay( a, empty ).distSq, 0.0f );

    r = findMaxDistanceOneWay( empty, a, nullptr, 9.0f );
    EXPECT_EQ( r.distSq, 9.0f );
    EXPECT_FALSE( r.a.valid() );
    EXPECT_EQ( a.edgePoint( r.b ), Vector3f( 0, 0, 0 ) );
}

TEST( MRMesh, PolylineHausdorffDistance )
{
    // two vertical segments at x=0 and x=3
    const Polyline3 a( Contours3f{ { { 0, 0, 0 }, { 0, 0, 1 } }, { { 3, 0, 0 }, { 3, 0, 1 } } } );
    const Polyline3 b( Contour3f{ { 0, 1, 0 }, { 4, 1, 0 } } );
    const Vector3f farthest( 1.5f, 1, 0 );
    const float dist = std::sqrt( 3.25f );

    // the most distant vertex of b is (4, 1, 0) at the distance sqrt(2) from (3, 0, 0)
    EXPECT_FLOAT_EQ( findMaxDistance( a, b ).distSq, 2.0f );

    // without positive tolerance only the vertices are considered
    for ( float badTol : { 0.f, -1.f, std::numeric_limits<float>::quiet_NaN() } )
    {
        EXPECT_FLOAT_EQ( findHausdorffDistanceOneWay( a, b, badTol ).distSq, 2.0f );
        EXPECT_FLOAT_EQ( findHausdorffDistance( a, b, badTol ).distSq, 2.0f );
    }

    // the most distant point of b is (1.5, 1, 0) inside its segment, equally close to both segments of a
    const float tol = 1e-3f;
    for ( const auto& r : { findHausdorffDistanceOneWay( a, b, tol ), findHausdorffDistance( a, b, tol ) } )
    {
        EXPECT_LE( std::sqrt( r.distSq ), dist );
        EXPECT_GE( std::sqrt( r.distSq ), dist - tol );
        const auto pa = a.edgePoint( r.a );
        const auto pb = b.edgePoint( r.b );
        EXPECT_LE( ( pb - farthest ).length(), 0.1f );
        EXPECT_NEAR( ( pa - pb ).lengthSq(), r.distSq, 1e-5f );
    }

    // every point of a is as close to b as one of its vertices
    EXPECT_FLOAT_EQ( findHausdorffDistanceOneWay( b, a, tol ).distSq, 2.0f );

    // b moved away, and the transformation returning it back; each point is returned in the space of its own polyline
    const auto xfInv = cXf.inverse();
    const auto movedB = transformed( b, xfInv );
    auto check = [&]( const EdgePoint& onB, const EdgePoint& onA, float distSq )
    {
        EXPECT_LE( std::sqrt( distSq ), dist + 1e-5f );
        EXPECT_GE( std::sqrt( distSq ), dist - tol );
        ASSERT_TRUE( onB.valid() && onA.valid() );
        EXPECT_LE( ( cXf( movedB.edgePoint( onB ) ) - farthest ).length(), 0.1f );
        EXPECT_NEAR( ( cXf( movedB.edgePoint( onB ) ) - a.edgePoint( onA ) ).length(), std::sqrt( distSq ), 1e-5f );
    };
    auto r = findHausdorffDistanceOneWay( a, movedB, tol, &cXf );
    check( r.b, r.a, r.distSq );
    r = findHausdorffDistance( a, movedB, tol, &cXf );
    check( r.b, r.a, r.distSq );
    // the farthest point is found in the second direction
    r = findHausdorffDistance( movedB, a, tol, &xfInv );
    check( r.a, r.b, r.distSq );

    // the search stops at the given limit
    r = findHausdorffDistance( a, b, tol, nullptr, 3.0f );
    EXPECT_FLOAT_EQ( r.distSq, 3.0f );
    EXPECT_FALSE( r.a.valid() );
    EXPECT_TRUE( r.b.valid() );

    // the limit is reached in the second direction only, inside the segment of b
    r = findHausdorffDistance( b, a, tol, nullptr, 3.0f );
    EXPECT_FLOAT_EQ( r.distSq, 3.0f );
    EXPECT_TRUE( r.a.valid() );
    EXPECT_FALSE( r.b.valid() );

    const Polyline3 empty;
    EXPECT_EQ( findHausdorffDistance( empty, empty, tol ).distSq, 0.0f );
    EXPECT_EQ( findHausdorffDistanceOneWay( a, empty, tol ).distSq, 0.0f );
    r = findHausdorffDistanceOneWay( empty, b, tol, nullptr, 9.0f );
    EXPECT_EQ( r.distSq, 9.0f );
    EXPECT_FALSE( r.a.valid() );
    EXPECT_TRUE( r.b.valid() );
}

TEST( MRMesh, PolylineHausdorffDistanceClosed )
{
    // the square around the triangle, all vertices of the triangle are on the square
    const Polyline3 square( Contour3f{ { 0, 0, 0 }, { 2, 0, 0 }, { 2, 2, 0 }, { 0, 2, 0 }, { 0, 0, 0 } } );
    // the closing segment of the triangle is its diagonal with the farthest point (1, 1, 0) in the middle
    const Polyline3 tri( Contour3f{ { 2, 0, 0 }, { 0, 0, 0 }, { 0, 2, 0 }, { 2, 0, 0 } } );
    ASSERT_TRUE( square.topology.isClosed() );
    ASSERT_TRUE( tri.topology.isClosed() );

    EXPECT_EQ( findMaxDistanceOneWay( square, tri ).distSq, 0.0f );
    const auto r = findHausdorffDistanceOneWay( square, tri, 1e-3f );
    EXPECT_FLOAT_EQ( r.distSq, 1.0f );
    EXPECT_EQ( tri.edgePoint( r.b ), Vector3f( 1, 1, 0 ) );
    EXPECT_NEAR( ( square.edgePoint( r.a ) - Vector3f( 1, 1, 0 ) ).lengthSq(), 1.0f, 1e-6f );

    // the vertex (2, 2, 0) of the square is the farthest from the triangle
    EXPECT_FLOAT_EQ( findHausdorffDistance( square, tri, 1e-3f ).distSq, 2.0f );
}

TEST( MRMesh, PolylineHausdorffDistanceDeleted )
{
    const Polyline3 a( Contours3f{ { { 0, 0, 0 }, { 0, 0, 1 } }, { { 3, 0, 0 }, { 3, 0, 1 } } } );
    // the first far component of b is deleted, leaving a gap in the ids of its edges and vertices
    Polyline3 b( Contours3f{ { { 10, 10, 10 }, { 11, 10, 10 } }, { { 0, 1, 0 }, { 4, 1, 0 } } } );
    b.topology.deleteEdge( 0_ue );
    ASSERT_FALSE( b.topology.getValidVerts().test( 0_v ) );
    ASSERT_TRUE( b.topology.isLoneEdge( 0_e ) );

    const float tol = 1e-3f;
    EXPECT_FLOAT_EQ( findMaxDistance( a, b ).distSq, 2.0f );
    for ( const auto& r : { findHausdorffDistanceOneWay( a, b, tol ), findHausdorffDistance( a, b, tol ), findHausdorffDistance( b, a, tol ) } )
    {
        EXPECT_LE( std::sqrt( r.distSq ), std::sqrt( 3.25f ) );
        EXPECT_GE( std::sqrt( r.distSq ), std::sqrt( 3.25f ) - tol );
    }
}

TEST( MRMesh, PolylineHausdorffDistanceRounding )
{
    // the same straight line far from the origin, once with a middle vertex, with the tolerance below the resolution of floats there
    const Vector3f c( 100, 100, 100 );
    const Vector3f u = 0.0005f / 3 * Vector3f( 1, 2, 2 );
    const Polyline3 a( Contour3f{ c - u, c, c + u } );
    const Polyline3 b( Contour3f{ c - u, c + u } );

    const float ulp = 7.63e-6f; // of 100
    for ( const auto& r : { findHausdorffDistanceOneWay( a, b, 1e-6f ), findHausdorffDistanceOneWay( b, a, 1e-6f ) } )
    {
        ASSERT_TRUE( r.a.valid() && r.b.valid() );
        EXPECT_LE( std::sqrt( r.distSq ), 3 * ulp );
    }
    // the returned distance is the one from the returned point, and rounding errors do not accumulate in that point
    const auto r = findHausdorffDistanceOneWay( a, b, 1e-6f );
    EXPECT_NEAR( std::sqrt( r.distSq ), std::sqrt( findProjectionOnPolyline( b.edgePoint( r.b ), a ).distSq ), ulp );
}

} //namespace MR
