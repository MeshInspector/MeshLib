#include <MRMesh/MRTriMath.h>
#include <MRMesh/MRPlane3.h>
#include <gtest/gtest.h>
#include <MRMesh/MRClosestPointInTriangle.h>

namespace MR
{

// the largest distance from a point of the triangle to the nearest vertex of it
TEST( MRMesh, CoveringRadius )
{
    // equilateral triangle with side 1: the circumcenter is inside, and the circumradius is 1/sqrt(3)
    EXPECT_NEAR( coveringRadiusSq( Vector3d{ 0, 0, 0 }, Vector3d{ 1, 0, 0 },
        Vector3d{ 0.5, std::sqrt( 0.75 ), 0 } ), 1 / 3., 1e-15 );

    // right triangle: the farthest point is the middle of the hypotenuse
    EXPECT_NEAR( coveringRadiusSq( Vector3d{ 0, 0, 0 }, Vector3d{ 1, 0, 0 }, Vector3d{ 0, 1, 0 } ),
        0.5, 1e-15 );

    // a sliver with the third vertex right above the middle of the long edge: the minimal enclosing
    // circle has radius 5, but the balls of radius ~2.5 around the vertices already cover it
    const Vector3d a{ 0, 0, 0 }, b{ 10, 0, 0 }, c{ 5, 0.1, 0 };
    EXPECT_NEAR( mincircleDiameterSq( a, b, c ) / 4, 25., 1e-12 );
    EXPECT_NEAR( std::sqrt( coveringRadiusSq( a, b, c ) ), 2.5010, 1e-3 );

    // ... and with the third vertex near an end of the long edge it does not help much
    EXPECT_GT( std::sqrt( coveringRadiusSq( a, b, Vector3d{ 1, 0.1, 0 } ) ), 4.4 );

    // degenerate triangles have infinite circumradius, but a finite covering one
    EXPECT_NEAR( std::sqrt( coveringRadiusSq( a, b, Vector3d{ 5, 0, 0 } ) ), 2.5, 1e-12 );
    EXPECT_EQ( coveringRadiusSq( a, a, a ), 0. );

    // the value does not depend on the order of the vertices, which the choice of the edge to
    // examine must respect
    for ( double x = -2; x <= 12; x += 0.7 )
        for ( double y = 0.01; y <= 8; y += 0.7 )
        {
            const Vector3d p{ x, y, 0 };
            const auto expected = coveringRadiusSq( a, b, p );
            EXPECT_NEAR( coveringRadiusSq( b, p, a ), expected, 1e-12 );
            EXPECT_NEAR( coveringRadiusSq( p, a, b ), expected, 1e-12 );
            EXPECT_NEAR( coveringRadiusSq( b, a, p ), expected, 1e-12 );
            EXPECT_NEAR( coveringRadiusSq( a, p, b ), expected, 1e-12 );
            EXPECT_NEAR( coveringRadiusSq( p, b, a ), expected, 1e-12 );
        }

    // the covering radius never exceeds the radius of the minimal enclosing circle
    for ( double x = -2; x <= 12; x += 0.7 )
        for ( double y = 0; y <= 8; y += 0.7 )
            EXPECT_LE( coveringRadiusSq( a, b, Vector3d{ x, y, 0 } ),
                mincircleDiameterSq( a, b, Vector3d{ x, y, 0 } ) / 4 + 1e-12 );
}

TEST( MRMesh, TriMath )
{
    EXPECT_EQ( circumcircleCenter( Vector3d{ 0, 0, 0 }, Vector3d{ 1, 0, 0 }, Vector3d{ 0, 1, 0 } ), Vector3d( 0.5, 0.5, 0 ) );
    EXPECT_EQ( circumcircleCenter( Vector3d{ 0, 0, 1 }, Vector3d{ 0, 0, 0 }, Vector3d{ 0, 0, 0 } ), Vector3d( 0, 0, 0.5 ) );
    EXPECT_EQ( circumcircleCenter( Vector3d{ 0, 0, 0 }, Vector3d{ 0, 0, 1 }, Vector3d{ 0, 0, 0 } ), Vector3d( 0, 0, 0.5 ) );
    EXPECT_EQ( circumcircleCenter( Vector3d{ 0, 0, 0 }, Vector3d{ 0, 0, 0 }, Vector3d{ 0, 0, 1 } ), Vector3d( 0, 0, 0.5 ) );

    Vector3d centerPos, centerNeg;
    EXPECT_FALSE( circumballCenters( Vector3d{ 0, 0, 0 }, Vector3d{ 1, 0, 0 }, Vector3d{ 0, 1, 0 }, 0.1, centerPos, centerNeg ) );
    EXPECT_TRUE(  circumballCenters( Vector3d{ 0, 0, 0 }, Vector3d{ 2, 0, 0 }, Vector3d{ 0, 2, 0 }, std::sqrt( 3.0 ), centerPos, centerNeg ) );
    EXPECT_NEAR( ( centerPos - Vector3d( 1, 1,  1 ) ).length(), 0.0, 1e-15 );
    EXPECT_NEAR( ( centerNeg - Vector3d( 1, 1, -1 ) ).length(), 0.0, 1e-15 );

    EXPECT_NEAR( circumcircleDiameterSq( Vector3d{ 0, 0, 0 }, Vector3d{ 1, 0, 0 }, Vector3d{ 0, 1, 0 } ), 2, 1e-15 );
    EXPECT_NEAR(    mincircleDiameterSq( Vector3d{ 0, 0, 0 }, Vector3d{ 1, 0, 0 }, Vector3d{ 0, 1, 0 } ), 2, 1e-15 );

    EXPECT_GT( circumcircleDiameterSq( Vector3d{ 0, 0, 0 }, Vector3d{ 1, 0, 0 }, Vector3d{ 2, 0, 0 } ), DBL_MAX );
    EXPECT_EQ(    mincircleDiameterSq( Vector3d{ 0, 0, 0 }, Vector3d{ 1, 0, 0 }, Vector3d{ 2, 0, 0 } ), 4 );

    EXPECT_EQ( posFromTriEdgeLengths( 4., 5., 3. ), Vector2d( 4., 0. ) );
    EXPECT_EQ( posFromTriEdgeLengths( 5., 4., 3. ), Vector2d( 4., 3. ) );
    EXPECT_EQ( posFromTriEdgeLengths( 5., 4., 10. ), std::nullopt );
    EXPECT_EQ( posFromTriEdgeLengths( 1., 1., 0. ), Vector2d( 1., 0. ) );
    EXPECT_EQ( posFromTriEdgeLengths( 1., 2., 0. ), std::nullopt );

    EXPECT_EQ( quadrangleOtherDiagonal( 1., 1., 1., 1., 1. ), std::sqrt( 3. ) );
    EXPECT_EQ( quadrangleOtherDiagonal( 4., 5., 3., 4., 5. ), 8. );
    EXPECT_EQ( quadrangleOtherDiagonal( 5., 4., 3., 5., 4. ), 8. );
    EXPECT_EQ( quadrangleOtherDiagonal( 6., 4., 3., 5., 4. ), std::nullopt );
    EXPECT_EQ( quadrangleOtherDiagonal( 5., 4., 3., 4., 5. ), std::sqrt( 73. ) );
}

TEST( MRMesh, gradientInTri )
{
    Vector3d a{ 1, 1, 1 };
    Vector3d b{ 1, 2, 1 };
    Vector3d c{ 1, 1, 2 };
    EXPECT_EQ( gradientInTri( a, b, c, 1., 1., 1. ), Vector3d( 0, 0, 0 ) );
    EXPECT_EQ( gradientInTri( a, b, c, 1., 3., 1. ), Vector3d( 0, 2, 0 ) );
    EXPECT_EQ( gradientInTri( a, b, c, 1., 1., 3. ), Vector3d( 0, 0, 2 ) );

    std::optional<Vector3f >g;
    g = gradientInTri( Vector3f{ 1, 0, 0 }, Vector3f{ 1, 0, 0 }, 0.f, 1.f );
    EXPECT_FALSE( g.has_value() );

    g = gradientInTri( Vector3f{ 1, 0, 0 }, Vector3f{ 0.5f, 1, 0 }, 0.f, 1.f );
    EXPECT_TRUE( g.has_value() );
    EXPECT_NEAR( ( *g - Vector3f{ 0, 1, 0 } ).length(), 0, 1e-5f );

    g = gradientInTri( Vector3f{ 1, 0, 0 }, Vector3f{ 0.1f, 1, 0 }, 0.f, 1.f );
    EXPECT_TRUE( g.has_value() );
    EXPECT_NEAR( ( *g - Vector3f{ 0, 1, 0 } ).length(), 0, 1e-5f );

    g = gradientInTri( Vector3f{ 1, 0, 0 }, Vector3f{ 0.9f, 1, 0 }, 0.f, 1.f );
    EXPECT_TRUE( g.has_value() );
    EXPECT_NEAR( ( *g - Vector3f{ 0, 1, 0 } ).length(), 0, 1e-5f );

    std::optional<float> e;
    g = gradientInTri( Vector3f{ 1, 0, 0 }, Vector3f{ 0, 1, 0 }, 1.f, 1.f );
    EXPECT_TRUE( g.has_value() );
    EXPECT_NEAR( ( *g - Vector3f{ 1, 1, 0 } ).length(), 0, 1e-5f );
    e = findTriExitPos( Vector3f{ 1, 0, 0 }, Vector3f{ 0, 1, 0 }, *g );
    EXPECT_FALSE( e.has_value() );
    e = findTriExitPos( Vector3f{ 1, 0, 0 }, Vector3f{ 0, 1, 0 }, -*g );
    EXPECT_NEAR( *e, 0.5f, 1e-5f );

    g = gradientInTri( Vector3f{ 1, -1, 0 }, Vector3f{ 1, 1, 0 }, -1.f, -1.f );
    EXPECT_TRUE( g.has_value() );
    EXPECT_NEAR( ( *g - Vector3f{ -1, 0, 0 } ).length(), 0, 1e-5f );
    e = findTriExitPos( Vector3f{ 1, -1, 0 }, Vector3f{ 1, 1, 0 }, *g );
    EXPECT_NEAR( *e, 0.5f, 1e-5f );
    e = findTriExitPos ( Vector3f{ 1, -1, 0 }, Vector3f{ 1, 1, 0 }, -*g );
    EXPECT_FALSE( e.has_value() );

    g = gradientInTri( Vector3f{ 1, -0.1f, 0 }, Vector3f{ 1, 0.9f, 0 }, -1.f, -1.f );
    EXPECT_TRUE( g.has_value() );
    EXPECT_NEAR( ( *g - Vector3f{ -1, 0, 0 } ).length(), 0, 1e-5f );
    e = findTriExitPos( Vector3f{ 1, -0.1f, 0 }, Vector3f{ 1, 0.9f, 0 }, *g );
    EXPECT_NEAR( *e, 0.1f, 1e-5f );

    g = gradientInTri( Vector3f{ 1, -0.9f, 0 }, Vector3f{ 1, 0.1f, 0 }, -1.f, -1.f );
    EXPECT_TRUE( g.has_value() );
    EXPECT_NEAR( ( *g - Vector3f{ -1, 0, 0 } ).length(), 0, 1e-5f );
    e = findTriExitPos( Vector3f{ 1, -0.9f, 0 }, Vector3f{ 1, 0.1f, 0 }, *g );
    EXPECT_NEAR( *e, 0.9f, 1e-5f );

    g = gradientInTri( Vector3f{ 1, 0.1f, 0 }, Vector3f{ 1, 0.9f, 0 }, -1.f, -1.f );
    EXPECT_TRUE( g.has_value() );
    EXPECT_NEAR( ( *g - Vector3f{ -1, 0, 0 } ).length(), 0, 1e-5f );
    e = findTriExitPos ( Vector3f{ 1, 0.1f, 0 }, Vector3f{ 1, 0.9f, 0 }, *g );
    EXPECT_FALSE( e.has_value() );
    e = findTriExitPos ( Vector3f{ 1, 0.1f, 0 }, Vector3f{ 1, 0.9f, 0 }, -*g );
    EXPECT_FALSE( e.has_value() );
}

TEST( MRMesh, tangentPlaneToSpheres )
{
    auto p0 = tangentPlaneToSpheres( Vector3d{ 0, 0, 0 }, Vector3d{ 0, 0, 0 }, Vector3d{ 0, 0, 0 }, 1., 2., 3. );
    EXPECT_FALSE( p0.has_value() );

    auto p1 = tangentPlaneToSpheres( Vector3d{ 0, 0, 0 }, Vector3d{ 0.1, 0, 0 }, Vector3d{ 0.2, 0, 0 }, 1., 2., 3. );
    EXPECT_FALSE( p1.has_value() );

    auto p2 = tangentPlaneToSpheres( Vector3d{ 0, 0, -1 }, Vector3d{ 5, 0, -1 }, Vector3d{ 0, 5, -1 }, 1., 1., 1. );
    EXPECT_TRUE( p2.has_value() );
    EXPECT_NEAR( distance( p2->n, Vector3d{ 0, 0, 1 } ), 0, 1e-15 );
    EXPECT_NEAR( p2->d, 0, 1e-15 );

    auto p3 = tangentPlaneToSpheres( Vector3d{ 0, 0, -1 }, Vector3d{ 5, 0, -2 }, Vector3d{ 0, 5, -3 }, 1., 2., 3. );
    EXPECT_TRUE( p3.has_value() );
    EXPECT_NEAR( distance( p3->n, Vector3d{ 0, 0, 1 } ), 0, 1e-15 );
    EXPECT_NEAR( p3->d, 0, 1e-15 );
}

TEST( MRMesh, quadrangleOtherDiagonal )
{
    const double exp1 = 3.5551215012835908;
    auto d1 = quadrangleOtherDiagonal( 3., 4., 6., 3., 4. );
    EXPECT_TRUE( d1.has_value() );
    EXPECT_NEAR( exp1, *d1, 1e-15 );
    auto d1f = quadrangleOtherDiagonal( 3.f, 4.f, 6.f, 3.f, 4.f );
    EXPECT_TRUE( d1f.has_value() );
    EXPECT_NEAR( float( exp1 ), *d1f, 1e-6f );

    auto d2 = quadrangleOtherDiagonal( 4., 6., 3., 4., 6. );
    EXPECT_FALSE( d2.has_value() );
    auto d2f = quadrangleOtherDiagonal( 4.f, 6.f, 3.f, 4.f, 6.f );
    EXPECT_FALSE( d2f.has_value() );

    const double exp3 = 4.3870982579476117;
    auto d3 = quadrangleOtherDiagonal( 3., 4., 6., 3.5, 4.5 );
    EXPECT_TRUE( d3.has_value() );
    EXPECT_NEAR( exp3, *d3, 1e-15 );
    auto d3f = quadrangleOtherDiagonal( 3.f, 4.f, 6.f, 3.5f, 4.5f );
    EXPECT_TRUE( d3f.has_value() );
    EXPECT_NEAR( float( exp3 ), *d3f, 1e-6f );
}

TEST( MRMesh, triangleAnglesFromEdgeLengths )
{
    EXPECT_NEAR(            cotan( 3., 4., 5. ), 4. / 3, 1e-15 );
    EXPECT_NEAR( tanSqOfHalfAngle( 3., 4., 5. ), 1. / 9, 1e-15 );

    EXPECT_NEAR(            cotan( 4., 5., 3. ), 3. / 4, 1e-15 );
    EXPECT_NEAR( tanSqOfHalfAngle( 4., 5., 3. ), 1. / 4, 1e-15 );

    EXPECT_NEAR(            cotan( 5., 3., 4. ), 0., 1e-15 );
    EXPECT_NEAR( tanSqOfHalfAngle( 5., 3., 4. ), 1., 1e-15 );

    EXPECT_NEAR(            cotan( 3.f, 4.f, 5.f ), 4.f / 3, 1e-6f );
    EXPECT_NEAR( tanSqOfHalfAngle( 3.f, 4.f, 5.f ), 1.f / 9, 1e-6f );

    EXPECT_NEAR(            cotan( 4.f, 5.f, 3.f ), 3.f / 4, 1e-6f );
    EXPECT_NEAR( tanSqOfHalfAngle( 4.f, 5.f, 3.f ), 1.f / 4, 1e-6f );

    EXPECT_NEAR(            cotan( 5.f, 3.f, 4.f ), 0.f, 1e-6f );
    EXPECT_NEAR( tanSqOfHalfAngle( 5.f, 3.f, 4.f ), 1.f, 1e-6f );
}

TEST( MRMesh, closestPointInTriangle )
{
    // this case previously failed assert in closestPointInTriangle#5 and produced negative barycentric coordinates
    Vector3d a( 0, 0, 0 );
    Vector3d b( 0, 0, 1.6487993830814958 );
    Vector3d c( 0, 0,-0.0025229454040527344 );
    Vector3d x( 0, 0, 0.29875588417053223 );
    Vector3d p = Vector3d(-0.17274856567382812, -0.092119634151458740, 0 ) + x;
    auto res = closestPointInTriangle( p, a, b, c );
    EXPECT_EQ( res.first, x );
    EXPECT_GE( res.second.a, 0 );
    EXPECT_GE( res.second.b, 0 );
    EXPECT_LE( res.second.a + res.second.b, 1 );
    EXPECT_NEAR( distance( res.second.interpolate( a, b, c ), x ), 0.0, 1e-15 );
}

// in thin triangles, rounding errors can make some barycentric coordinates of the inner region not positive,
// and the found point was outside of the triangle; the errors depend on whether the compiler uses fused multiply-add
TEST( MRMesh, closestPointInThinTriangle )
{
    auto check = []( const auto& p, const auto& b, const auto& c )
    {
        const std::remove_cvref_t<decltype( p )> a;
        const auto [pos, bary] = closestPointInTriangle( p, a, b, c );
        EXPECT_GE( bary.a, 0 );
        EXPECT_GE( bary.b, 0 );
        EXPECT_LE( bary.a + bary.b, 1 + 1e-6 );
        EXPECT_LT( distance( bary.interpolate( a, b, c ), pos ), 1e-6 );
    };

    check( Vector3f( -0.152099073f, -0.532349288f, -0.673583925f ),
           Vector3f( -0.21875f, -0.765625f, -0.96875f ),
           Vector3f( 0.177732348f, 0.622065306f, 0.78710109f ) );

    // fails without the fix only with fused multiply-add
    check( Vector3d( Vector3f( 0.217840359f, 0.185801968f, -0.0959647447f ) ),
           Vector3d( Vector3f( -0.760120511f, -0.64832747f, 0.334854245f ) ),
           Vector3d( Vector3f( 0.474852026f, 0.405014217f, -0.209185541f ) ) );

    // fails without the fix only without fused multiply-add
    check( Vector3d( Vector3f( -0.233640671f, -0.198004857f, -0.332533449f ) ),
           Vector3d( Vector3f( -0.652063608f, -0.552608252f, -0.928061724f ) ),
           Vector3d( Vector3f( 0.395285636f, 0.334995091f, 0.562597692f ) ) );
}

} //namespace MR
