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
        }
    }
}

TEST( MRMesh, QuadraticFormSumTwoPlanes )
{
    testSumTwoPlanes<float>( 0.05f, 1e-6f );
    testSumTwoPlanes<double>( 1e-9, 1e-15 );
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
