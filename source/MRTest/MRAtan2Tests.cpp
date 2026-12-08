#include <MRMesh/MRAtan2.h>
#include <MRMesh/MRConstants.h>
#include <MRMesh/MRVector2.h>
#include <MRMesh/MRVector3.h>
#include <gtest/gtest.h>
#include <cmath>
#include <limits>
#include <random>

namespace MR
{

namespace
{

/// |v - ref| in units of the last place of ref in type T
template <typename T>
double ulpError( T v, long double ref )
{
    const T r = T( ref );
    const double ulp = double( std::nextafter( std::abs( r ), std::numeric_limits<T>::infinity() ) - std::abs( r ) );
    return double( std::abs( (long double)v - ref ) ) / ulp;
}

template <typename T>
void checkAtan2( double maxUlp )
{
    std::mt19937 rng( 7 );
    std::uniform_real_distribution<double> ang( -PI, PI ), lg( -20, 20 );
    double worst = 0;
    for ( int i = 0; i < 200000; ++i )
    {
        const double a = ang( rng ), m = std::pow( 10.0, lg( rng ) );
        const T y = T( m * std::sin( a ) ), x = T( m * std::cos( a ) );
        // a wider type than T makes the reference nearly exact
        const long double ref = sizeof( T ) < sizeof( double ) ? (long double)std::atan2( double( y ), double( x ) )
            : std::atan2( (long double)y, (long double)x );
        worst = std::max( worst, ulpError( MR::atan2( y, x ), ref ) );
    }
    EXPECT_LE( worst, maxUlp );
}

} // anonymous namespace

TEST( MRMesh, Atan2Float )
{
    checkAtan2<float>( 0.6 );
}

TEST( MRMesh, Atan2Double )
{
    if constexpr ( sizeof( long double ) > sizeof( double ) )
        checkAtan2<double>( 0.8 );
    else // the reference is std::atan2 itself, with its own error of up to about 1.4 ulp
        checkAtan2<double>( 2.5 );
}

TEST( MRMesh, Atan2Special )
{
    EXPECT_EQ( MR::atan2( 0.0, 1.0 ), 0.0 );
    EXPECT_TRUE( std::signbit( MR::atan2( -0.0, 1.0 ) ) );
    EXPECT_EQ( MR::atan2( 0.0, 0.0 ), 0.0 );
    EXPECT_EQ( MR::atan2( 0.0, -0.0 ), PI );
    EXPECT_EQ( MR::atan2( -0.0, -0.0 ), -PI );
    EXPECT_EQ( MR::atan2( 0.0, -1.0 ), PI );
    EXPECT_EQ( MR::atan2( -0.0, -1.0 ), -PI );
    EXPECT_EQ( MR::atan2( 1.0, 0.0 ), PI2 );
    EXPECT_EQ( MR::atan2( -1.0, 0.0 ), -PI2 );
    EXPECT_EQ( MR::atan2( 1.0f, 0.0f ), PI2_F );
    EXPECT_EQ( MR::atan2( 0.0f, -1.0f ), PI_F );
}

TEST( MRMesh, Atan2FloatInfinity )
{
    const float inf = std::numeric_limits<float>::infinity();
    for ( float y : { inf, -inf, 3e38f, 1.0f, -1.0f, 0.0f } )
        for ( float x : { inf, -inf, 3e38f, 1.0f, -1.0f, 0.0f } )
        {
            // the reference is double: float atan2 in Apple libm and musl rounds pi/2 and pi toward zero
            EXPECT_EQ( MR::atan2( y, x ), float( std::atan2( double( y ), double( x ) ) ) ) << y << ' ' << x;
        }
    // the cross product overflows to infinity in float
    EXPECT_EQ( angle( Vector3f( 1e20f, 0, 0 ), Vector3f( 0, 1e20f, 0 ) ), PI2_F );
}

TEST( MRMesh, Atan2Forwarding )
{
    // argument types other than two floats or two doubles go to std::atan2, keeping its result type
    static_assert( std::is_same_v<decltype( MR::atan2( 1, 2 ) ), decltype( std::atan2( 1, 2 ) )> );
    static_assert( std::is_same_v<decltype( MR::atan2( 1.0f, 2.0 ) ), decltype( std::atan2( 1.0f, 2.0 ) )> );
    static_assert( std::is_same_v<decltype( MR::atan2( 1.0L, 2.0L ) ), long double> );
    EXPECT_EQ( MR::atan2( 1, 2 ), std::atan2( 1, 2 ) );
    EXPECT_EQ( MR::atan2( 1.0f, -2.0 ), std::atan2( 1.0f, -2.0 ) );
    EXPECT_EQ( MR::atan2( -1.0L, 2.0L ), std::atan2( -1.0L, 2.0L ) );
}

TEST( MRMesh, AngleUsesAtan2 )
{
    EXPECT_NEAR( angle( Vector3f( 1, 0, 0 ), Vector3f( 0, 1, 0 ) ), PI2_F, 1e-7f );
    EXPECT_NEAR( angle( Vector3d( 1, 0, 0 ), Vector3d( -1, 1e-9, 0 ) ), PI - 1e-9, 1e-15 );
    EXPECT_NEAR( angle( Vector2d( 1, 0 ), Vector2d( 0, -1 ) ), PI2, 1e-15 );
}

} // namespace MR
