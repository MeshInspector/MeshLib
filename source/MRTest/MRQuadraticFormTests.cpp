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
TEST( MRMesh, QuadraticFormSumTwoPlanes )
{
    for ( int k = 0; k < 50; ++k )
    {
        const auto rot = Matrix3f::rotation( Vector3f( 1, 2, 3 + 0.1f * k ).normalized(), 0.37f * k );
        const Vector3f x0 = Vector3f( 12.3f, -45.6f, 78.9f ) + float( k ) * Vector3f( 1, 1, 1 );
        const Vector3f x1 = x0 + rot * Vector3f( 1, 0, 0 );
        for ( float theta : { 0.1f, 0.01f } )
        {
            QuadraticForm3f q0, q1;
            q0.addDistToPlane( rot * Vector3f( 0, 0, 1 ) );
            q1.addDistToPlane( ( rot * Vector3f( std::sin( theta ), 0, std::cos( theta ) ) ).normalized() );
            const auto [q2, x2] = sum( q0, x0, q1, x1 );
            EXPECT_LT( ( x2 - x1 ).length(), 0.05f );
            EXPECT_LT( q2.c, 1e-6f );
        }
    }
}

} //namespace MR
