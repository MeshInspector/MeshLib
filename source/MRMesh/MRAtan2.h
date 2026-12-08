#pragma once

#include "MRBitCast.h"
#include "MRMacros.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace MR
{

/// \addtogroup MathGroup
/// \{

namespace detail
{

// selections are written with 0/1 and +-1 factors from copysign instead of ?:, which can compile into mispredicted branches

/// float atan2 computed in double: nearly correct rounding at no extra cost in scalar code
template <typename T>
[[nodiscard]] MR_FORCE_INLINE T atan2Float( T yT, T xT )
{
    // infinities become FLT_MAX * 1e260, which gives the std::atan2 results for them (0, pi/2, pi/4, pi...);
    // all in int32 bit patterns: GCC turns std::min with a constant and bool->double into branches, which stop vectorizing
    static_assert( std::is_same_v<T, float> );
    const auto iy = MR::bit_cast<std::int32_t>( std::abs( yT ) ), ix = MR::bit_cast<std::int32_t>( std::abs( xT ) );
    const auto cy = std::min( iy, std::int32_t( 0x7F7FFFFF ) ), cx = std::min( ix, std::int32_t( 0x7F7FFFFF ) ); // FLT_MAX
    const double y = double( MR::bit_cast<float>( cy ) ) * ( 1 + 1e260 * double( iy - cy ) ), x = xT; // iy - cy is 1 only for infinity
    const double ax = double( MR::bit_cast<float>( cx ) ) * ( 1 + 1e260 * double( ix - cx ) );
    const double mx = std::max( ax, y ), mn = std::min( ax, y );
    const double big = 0.5 - std::copysign( 0.5, 0.41421356237309503 * mx - mn ); // atan(t) = pi/4 + atan((t-1)/(t+1)); 0 if x == y == 0
    const double num = mn - big * mx;
    double den = mx + big * mn;
    den += double( den == 0 ); // x == y == 0
    const double t = num / den, s = t * t;
    // atan(t) / t for |t| <= tan(pi/8)
    const double p = ( ( ( ( -0.06026305227658459 * s + 0.10569828806414448 ) * s - 0.14239532669648974 ) * s
        + 0.19998183041083206 ) * s - 0.33333306893048514 ) * s + 0.9999999993712282;
    double r = t * p;
    r = big * 0.7853981633974483 + r;
    const double s2 = std::copysign( 1.0, ax - y ), sw = 0.5 - 0.5 * s2; // sw = 1 if y > |x|: pi/2 - r
    r = sw * 1.5707963267948966 + s2 * r;
    const double s3 = std::copysign( 1.0, x ), ng = 0.5 - 0.5 * s3; // ng = 1 if x < 0: pi - r
    r = ng * 3.141592653589793 + s3 * r;
    return T( std::copysign( r, double( yT ) ) );
}

/// a * b = p + e exactly
template <typename T>
MR_FORCE_INLINE void twoProd( T a, T b, T& p, T& e )
{
    p = a * b;
#if defined( __FMA__ ) || defined( __aarch64__ ) || defined( _M_ARM64 )
    e = std::fma( a, b, -p );
#else
    // Dekker's product; the arguments are small here, so the split cannot overflow
    constexpr T c = 134217729.0; // 2^27 + 1
    const T ta = c * a, ah = ta - ( ta - a ), al = a - ah;
    const T tb = c * b, bh = tb - ( tb - b ), bl = b - bh;
    e = ( ( ah * bh - p ) + ah * bl + al * bh ) + al * bl;
#endif
}

/// a + b = s + e exactly if |a| >= |b| or a == 0
template <typename T>
MR_FORCE_INLINE void fastTwoSum( T a, T b, T& s, T& e )
{
    s = a + b;
    e = b - ( s - a );
}

/// double atan2 below 1 ulp: the ratio and the final pi/4 multiple are carried as double-double;
/// force-inlined because MSVC does not inline it into loops otherwise, which costs 10% there
template <typename T>
[[nodiscard]] MR_FORCE_INLINE T atan2Double( T yIn, T x )
{
    const double y = std::abs( yIn ), ax = std::abs( x );
    const double mx = std::max( ax, y ), mn = std::min( ax, y );
    // exact scaling by a power of 2 to mx in [1, 4), which keeps Dekker's split away from overflow;
    // the max with DBL_MIN is for the largest exponent: a 64-bit integer clamp would stop GCC from vectorizing (no such SSE2 compare)
    const auto ex = MR::bit_cast<std::uint64_t>( mx ) >> 52;
    const double scale = std::max( MR::bit_cast<double>( ( 2046 - ex ) << 52 ), 2.2250738585072014e-308 );
    const double mxs = mx * scale, mns = mn * scale;
    const double big = 0.5 - std::copysign( 0.5, 0.41421356237309503 * mxs - mns ); // atan(t) = pi/4 + atan((t-1)/(t+1)); 0 if x == y == 0
    double nh, nl, dh, dl;
    fastTwoSum( -big * mxs, mns, nh, nl ); // numerator mn - big*mx = nh + nl
    fastTwoSum( mxs, big * mns, dh, dl ); // denominator mx + big*mn = dh + dl
    dh += double( dh == 0 ); // x == y == 0
    // t from the reciprocal is off by up to 1 ulp; the exact remainder gives the correction tl
    const double inv = 1 / dh, t = nh * inv;
    double p, pe;
    twoProd( t, dh, p, pe );
    const double tl = ( ( ( nh - p ) - pe ) + nl - t * dl ) * inv;
    const double s = t * t;
    double q = -0.017805397205419446; // atan(t) = t + t * s * q(s) for |t| <= tan(pi/8), relative error 1.3e-18
    q = q * s + 0.03796525745386593;
    q = q * s - 0.05035102456601552;
    q = q * s + 0.05846878297330872;
    q = q * s - 0.06662951813629191;
    q = q * s + 0.07692045330902225;
    q = q * s - 0.09090896809064027;
    q = q * s + 0.11111110744919658;
    q = q * s - 0.14285714279250245;
    q = q * s + 0.19999999999940893;
    q = q * s - 0.3333333333333312;
    const double l = t * s * q + tl * ( 1 - s ); // atan'(t) = 1/(1+s) ~ 1-s for the small tl
    // ng*pi + s3*( sw*pi/2 + s2*( big*pi/4 + r ) ) = K*pi/4 + S*r with integer K in 0..4 and S = +-1;
    // double(pi/4) ends with three zero bits, so K * pi4hi is exact
    const double s2 = std::copysign( 1.0, ax - y ), sw = 0.5 - 0.5 * s2; // sw = 1 if y > |x|
    const double s3 = std::copysign( 1.0, x ), ng = 0.5 - 0.5 * s3; // ng = 1 if x < 0
    const double sgn = s2 * s3;
    const double k = 4 * ng + 2 * s3 * sw + sgn * big;
    double h, e;
    fastTwoSum( k * 0.7853981633974483, sgn * t, h, e ); // |t| <= tan(pi/8) < pi/4
    return T( std::copysign( h + ( ( sgn * l + e ) + k * 3.061616997868383e-17 ), yIn ) );
}

} // namespace detail

/// the angle of the point (x, y) in [-pi, pi], as std::atan2 including signed zeros;
/// for two float or two double arguments it has no branches, so clang and GCC vectorize it in loops,
/// with max error 0.51 ulp for float and below 0.7 ulp for double results above 2^-1018 (up to 2.1 ulp below it);
/// these two paths support infinities only for float and NaNs not at all: a NaN in either argument can give a finite result,
/// e.g. float angle() of vectors with dot product inf - inf is pi on x86 (negative NaN);
/// other argument types and MSVC arm64 builds call std::atan2
template <typename Y, typename X>
[[nodiscard]] MR_FORCE_INLINE auto atan2( Y y, X x )
{
#if defined( _MSC_VER ) && !defined( __clang__ ) && defined( _M_ARM64 )
    // MSVC does not vectorize the branchless code (it rejects std::copysign, std::min/max and bool->double);
    // on x64 its scalar build is usually still faster than the UCRT atan2, though for double that depends on the CPU model;
    // on arm64 it is slower
    constexpr bool ownFloat = false, ownDouble = false;
#else
    constexpr bool ownFloat = std::is_same_v<Y, float> && std::is_same_v<X, float>;
    constexpr bool ownDouble = std::is_same_v<Y, double> && std::is_same_v<X, double>;
#endif
    if constexpr ( ownFloat )
        return detail::atan2Float( y, x );
    else if constexpr ( ownDouble )
        return detail::atan2Double( y, x );
    else
        return std::atan2( y, x );
}

/// \}

} // namespace MR
