#include <MRMesh/MRQuadraticForm.h>
#include <MRMesh/MRVector2.h>
#include <MRMesh/MRVector3.h>
#include <MRMesh/MRMatrix3.h>
#include <gtest/gtest.h>
#include <cmath>

namespace MR
{

// verifies that template can be instantiated with typical parameters
template struct QuadraticForm<Vector2<float>>;
template struct QuadraticForm<Vector2<double>>;
template struct QuadraticForm<Vector3<float>>;
template struct QuadraticForm<Vector3<double>>;

// two planes crossing at angle theta along a line via x1: the sum is singular along the line,
// and its minimum closest to the center of x0 and x1 is x1
template <typename T>
static void testSumTwoPlanes( T maxDist, T maxCost )
{
    using V = Vector3<T>;
    for ( int k = 0; k < 50; ++k )
    {
        const auto rot = Matrix3<T>::rotation( V( 1, 2, 3 + T( 0.1 ) * k ).normalized(), T( 0.37 ) * k );
        const V x0 = V( T( 12.3 ), T( -45.6 ), T( 78.9 ) ) + T( k ) * V( 1, 1, 1 );
        const V x1 = x0 + rot * V( 1, 0, 0 );
        for ( T theta : { T( 0.1 ), T( 0.01 ) } )
        {
            QuadraticForm<V> q0, q1;
            q0.addDistToPlane( rot * V( 0, 0, 1 ) );
            q1.addDistToPlane( ( rot * V( std::sin( theta ), 0, std::cos( theta ) ) ).normalized() );
            const auto [q2, x2] = sum( q0, x0, q1, x1 );
            EXPECT_LT( ( x2 - x1 ).length(), maxDist );
            EXPECT_LT( q2.c, maxCost );
            EXPECT_EQ( sumMinValue( q0, x0, q1, x1 ), q2.c );
            EXPECT_EQ( sumMinArg( q0, x0, q1, x1 ), x2 );
        }
    }
}

TEST( MRMesh, QuadraticFormSumTwoPlanes )
{
    testSumTwoPlanes<float>( 0.05f, 1e-6f );
    testSumTwoPlanes<double>( 1e-9, 1e-15 );
}

template <typename T>
static void testSumMinValue( T tolerance )
{
    using V = Vector3<T>;
    for ( int k = 0; k < 50; ++k )
    {
        const auto rot = Matrix3<T>::rotation( V( 1, 2, 3 + T( 0.1 ) * k ).normalized(), T( 0.37 ) * k );
        const V x0 = V( T( 12.3 ), T( -45.6 ), T( 78.9 ) ) + T( k ) * V( 1, 1, 1 );
        const V x1 = x0 + rot * V( 1, T( 0.5 ), T( 0.2 ) );

        QuadraticForm3<T> q0, q1;
        EXPECT_EQ( sumMinValue( q0, x0, q1, x1 ), 0 ); // zero forms

        // two parallel planes: the minimum is in the middle, 0.1 from each of them
        q0.addDistToPlane( rot * V( 0, 0, 1 ) );
        q1.addDistToPlane( rot * V( 0, 0, 1 ) );
        EXPECT_NEAR( sumMinValue( q0, x0, q1, x1 ), 0.02, tolerance );

        // not-degenerate forms
        q0.addDistToPlane( rot * V( T( 0.6 ), 0, T( 0.8 ) ) );
        q0.addDistToOrigin( T( 0.01 ) );
        q0.c = T( 0.5 );
        q1.addDistToLine( rot * V( 0, T( 0.6 ), T( 0.8 ) ) );
        q1.addDistToOrigin( T( 0.02 ) );
        q1.c = T( 0.25 );
        for ( bool minAmong01 : { false, true } )
        {
            const auto [q2, x2] = sum( q0, x0, q1, x1, minAmong01 );
            const auto c = q2.c;
            EXPECT_GT( c, T( 0.76 ) ); // the minimum is not only q0.c + q1.c
            EXPECT_NEAR( sumAt( q0, x0, q1, x1, x2 ).c, c, tolerance );
            // exactly the same numbers
            EXPECT_EQ( sumMinValue( q0, x0, q1, x1, minAmong01 ), c );
            EXPECT_EQ( sumMinArg( q0, x0, q1, x1, minAmong01 ), x2 );
        }
    }
}

// the same in 2D: two parallel lines, then not-degenerate forms
template <typename T>
static void testSumMinValue2( T tolerance )
{
    using V = Vector2<T>;
    for ( int k = 0; k < 50; ++k )
    {
        const T a = T( 0.37 ) * k;
        const V dir( std::cos( a ), std::sin( a ) ), norm( -dir.y, dir.x );
        const V x0 = V( T( 12.3 ), T( -45.6 ) ) + T( k ) * V( 1, 1 );
        const V x1 = x0 + dir + T( 0.2 ) * norm;

        QuadraticForm2<T> q0, q1;
        EXPECT_EQ( sumMinValue( q0, x0, q1, x1 ), 0 );

        q0.addDistToLine( dir );
        q1.addDistToLine( dir );
        EXPECT_NEAR( sumMinValue( q0, x0, q1, x1 ), 0.02, tolerance );

        q0.addDistToLine( T( 0.6 ) * dir + T( 0.8 ) * norm );
        q0.c = T( 0.5 );
        q1.addDistToOrigin( T( 0.3 ) );
        q1.c = T( 0.25 );
        for ( bool minAmong01 : { false, true } )
        {
            const auto [q2, x2] = sum( q0, x0, q1, x1, minAmong01 );
            const auto c = q2.c;
            EXPECT_GT( c, T( 0.76 ) );
            EXPECT_NEAR( sumAt( q0, x0, q1, x1, x2 ).c, c, tolerance );
            // exactly the same numbers
            EXPECT_EQ( sumMinValue( q0, x0, q1, x1, minAmong01 ), c );
            EXPECT_EQ( sumMinArg( q0, x0, q1, x1, minAmong01 ), x2 );
        }
    }
}

TEST( MRMesh, QuadraticFormSumMinValue )
{
    testSumMinValue<float>( 1e-5f );
    testSumMinValue<double>( 1e-12 );
    testSumMinValue2<float>( 1e-5f );
    testSumMinValue2<double>( 1e-12 );
}

// the sum of zero forms is zero with the minimum in the middle of the given points
TEST( MRMesh, QuadraticFormSumZeros )
{
    const auto [q3, x3] = sum( QuadraticForm3f{}, Vector3f( 1, 0, 0 ), QuadraticForm3f{}, Vector3f( 3, 0, 2 ) );
    EXPECT_EQ( x3, Vector3f( 2, 0, 1 ) );
    EXPECT_EQ( q3.c, 0 );

    const auto [q2, x2] = sum( QuadraticForm2f{}, Vector2f( 1, 0 ), QuadraticForm2f{}, Vector2f( 3, 2 ) );
    EXPECT_EQ( x2, Vector2f( 2, 1 ) );
    EXPECT_EQ( q2.c, 0 );
}

} //namespace MR
