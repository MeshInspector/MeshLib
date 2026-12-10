#include <MRMesh/MRAtan2.h>
#include <MRMesh/MRConstants.h>
#include <MRMesh/MRVector2.h>
#include <MRMesh/MRVector3.h>
#include <gtest/gtest.h>
#include <cmath>
#include <limits>
#include <random>
#include <utility>
#include <vector>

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
    // mt19937 output and ldexp are the same everywhere, unlike the std distributions, pow and sin
    std::mt19937 rng( 7 );
    auto unit = [&] { return 2 * double( rng() ) * 0x1p-32 - 1; }; // [-1, 1)
    double worst = 0;
    for ( int i = 0; i < 200000; ++i )
    {
        const int ey = int( rng() % 121 ) - 60;
        const int ex = i % 2 ? ey + int( rng() % 9 ) - 4 : int( rng() % 121 ) - 60;
        const T y = T( std::ldexp( unit(), ey ) );
        const T x = T( std::ldexp( unit(), ex ) );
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
    else // the reference is std::atan2 itself (up to 0.74 ulp in Apple libm): with MR::atan2 up to 0.62 ulp they differ by 1 ulp at most
        checkAtan2<double>( 1.0 );
}

TEST( MRMesh, Atan2DoubleHardCases )
{
    struct Case
    {
        double y, x, hi, lo; // the exact atan2 is hi + lo
    };
    // the largest exponent, subnormal arguments, x == +-y, ratios near 1 and tan(pi/8)
    constexpr Case cases[] = {
        { 0x1.fffffffffffffp+1023, 0x1.fffffffffffffp+1023, 0x1.921fb54442d18p-1, 0x1.1a62633145c07p-55 },
        { 0x1.fffffffffffffp+1023, -0x1.fffffffffffffp+1023, 0x1.2d97c7f3321d2p+1, 0x1.a79394c9e8a0ap-54 },
        { -0x1.8p+1023, 0x1.fffffffffffffp+1023, -0x1.4978fa3269ee2p-1, 0x1.826e0d0818f1bp-55 },
        { 0x1p+1023, 0x1.6a09e667f3bcdp+1023, 0x1.3b2028082e8d3p-1, 0x1.c2f5a6909a3cfp-55 },
        { 0x1.1ccf385ebc8ap+1023, -0x1.55c576d815726p+1021, 0x1.dcbc9edcbd8dap+0, -0x1.56f0dcd3a1f72p-54 },
        { -0x1p+0, 0x1.1ccf385ebc8ap+1023, -0x0.730d67819e8d2p-1022, 0 },
        { 0x0.0000000000001p-1022, 0x0.0000000000002p-1022, 0x1.dac670561bb4fp-2, 0x1.a2b7f222f65e2p-56 },
        { -0x0.00000000017b8p-1022, 0x0.0000000000589p-1022, -0x1.576eb7891c9e8p+0, 0x1.f30acf4d439cbp-55 },
        { 0x1p-1022, -0x0.fffffffffffffp-1022, 0x1.2d97c7f3321d2p+1, -0x1.61b1acd85d7dbp-56 },
        { 0x1p+0, 0x1p+0, 0x1.921fb54442d18p-1, 0x1.1a62633145c07p-55 },
        { 0x1p+0, -0x1p+0, 0x1.2d97c7f3321d2p+1, 0x1.a79394c9e8a0ap-54 },
        { -0x1.cp+1, -0x1.cp+1, -0x1.2d97c7f3321d2p+1, -0x1.a79394c9e8a0ap-54 },
        { -0x1.56e1fc2f8f359p-997, 0x1.56e1fc2f8f359p-997, -0x1.921fb54442d18p-1, -0x1.1a62633145c07p-55 },
        { 0x1.7e43c8800759cp+996, 0x1.7e43c8800759cp+996, 0x1.921fb54442d18p-1, 0x1.1a62633145c07p-55 },
        { 0x1.fffffffffffffp-1, 0x1p+0, 0x1.921fb54442d18p-1, -0x1.cb3b399d747f3p-56 },
        { 0x1.0000000000001p+0, -0x1p+0, 0x1.2d97c7f3321d2p+1, -0x1.61b1acd85d7d3p-56 },
        { 0x1.a827999fcef3p-2, 0x1p+0, 0x1.921fb54442d16p-2, 0x1.645f43f3879dp-56 },
        { 0x1.a827999fcef3p-602, -0x1p-600, 0x1.5fdbbe9bba775p+1, 0x1.edd67ab2d4ccdp-53 },
        { 0x1.a827999fcef31p-2, 0x1p+0, 0x1.921fb54442d17p-2, 0x1.9cd254b6f6b3bp-57 },
        { 0x1.a827999fcef31p-602, -0x1p-600, 0x1.5fdbbe9bba775p+1, 0x1.80953de5d6553p-53 },
        { 0x1.a827999fcef32p-2, 0x1p+0, 0x1.921fb54442d18p-2, 0x1.c398861b78b55p-59 },
        { 0x1.a827999fcef32p-602, -0x1p-600, 0x1.5fdbbe9bba775p+1, 0x1.13540118d7ddap-53 },
        { 0x1.a827999fcef33p-2, 0x1p+0, 0x1.921fb54442d19p-2, -0x1.760c235274b24p-58 },
        { 0x1.a827999fcef33p-602, -0x1p-600, 0x1.5fdbbe9bba775p+1, 0x1.4c258897b2ccp-54 },
        { 0x1.a827999fcef34p-2, 0x1p+0, 0x1.921fb54442d1ap-2, -0x1.e6f244d952dfap-57 },
        { 0x1.a827999fcef34p-602, -0x1p-600, 0x1.5fdbbe9bba775p+1, 0x1.c68c3bf6d7734p-56 },
    };
    for ( const auto& c : cases )
    {
        const double v = MR::atan2( c.y, c.x );
        const double ulp = std::nextafter( std::abs( c.hi ), std::numeric_limits<double>::infinity() ) - std::abs( c.hi );
        EXPECT_LE( std::abs( ( v - c.hi ) - c.lo ) / ulp, 0.7 ) << std::hexfloat << c.y << ' ' << c.x;
    }

    // results below 2^-1018: the correction of the ratio underflows, up to 2.1 ulp without FMA
    EXPECT_LE( std::abs( MR::atan2( 0x1.771e59f77e69p-110, 0x1.03e1b4484279ep+912 ) - 0x1.718404a84d39ep-1022 ), 0x1p-1074 );
    EXPECT_LE( std::abs( MR::atan2( 0x1.016cc78c823f2p-843, 0x1.4b0f566e14c1p+181 ) - 0x0.31c3d6b54174p-1022 ), 0x1p-1073 );
}

TEST( MRMesh, Atan2FloatHardCases )
{
    const float m = std::numeric_limits<float>::max(), n = std::numeric_limits<float>::min(), d = std::numeric_limits<float>::denorm_min();
    std::vector<std::pair<float, float>> cases = { { m, m }, { m, -m }, { -m, 1.0f }, { d, 3 * d }, { -d, d }, { n, -n }, { 3 * d, n },
        { 1.0f, 1.0f }, { -2.0f, 2.0f }, { std::nextafter( 1.0f, 0.0f ), 1.0f }, { std::nextafter( 1.0f, 2.0f ), -1.0f } };
    float t = std::nextafter( std::nextafter( 0.41421356f, 0.0f ), 0.0f ); // ratios around tan(pi/8)
    for ( int i = 0; i < 5; ++i, t = std::nextafter( t, 1.0f ) )
    {
        cases.push_back( { t, 1.0f } );
        cases.push_back( { -t * 1e-20f, -1e-20f } );
    }
    for ( auto [y, x] : cases )
        EXPECT_LE( ulpError( MR::atan2( y, x ), (long double)std::atan2( double( y ), double( x ) ) ), 0.6 ) << y << ' ' << x;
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
    EXPECT_EQ( MR::atan2( 0.0f, -0.0f ), PI_F );
    EXPECT_TRUE( std::signbit( MR::atan2( -0.0f, 1.0f ) ) );
    EXPECT_TRUE( std::signbit( MR::atan2( -0.0f, 0.0f ) ) );
    EXPECT_EQ( MR::atan2( -0.0f, -0.0f ), -PI_F );
    EXPECT_EQ( MR::atan2( -0.0f, -1.0f ), -PI_F );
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
