#pragma once

#include <algorithm>
#include <cmath>
#include <type_traits>

namespace MR
{

/// \addtogroup MathGroup
/// \{

namespace detail
{

template <typename T>
[[nodiscard]] inline T atan2Branchless( T yT, T xT )
{
    // float is computed in double: nearly correct rounding at no extra cost in scalar code
    const double y = std::abs( double( yT ) ), x = xT;
    const double ax = std::abs( x );
    const double mx = std::max( ax, y ), mn = std::min( ax, y );
    // 0/1 and +-1 factors from copysign instead of ?:, which can compile into mispredicted branches
    const double big = 0.5 - std::copysign( 0.5, 0.41421356237309503 * mx - mn ); // atan(t) = pi/4 + atan((t-1)/(t+1)); 0 if x == y == 0
    const double num = mn - big * mx;
    double den = mx + big * mn;
    den += double( den == 0 ); // x == y == 0
    const double t = num / den, s = t * t;
    double p; // atan(t) / t for |t| <= tan(pi/8)
    if constexpr ( std::is_same_v<T, float> )
    {
        p = ( ( ( ( -0.06026305227658459 * s + 0.10569828806414448 ) * s - 0.14239532669648974 ) * s
            + 0.19998183041083206 ) * s - 0.33333306893048514 ) * s + 0.9999999993712282;
    }
    else
    {
        p = -0.017805397205419446;
        p = p * s + 0.03796525745386593;
        p = p * s - 0.05035102456601552;
        p = p * s + 0.05846878297330872;
        p = p * s - 0.06662951813629191;
        p = p * s + 0.07692045330902225;
        p = p * s - 0.09090896809064027;
        p = p * s + 0.11111110744919658;
        p = p * s - 0.14285714279250245;
        p = p * s + 0.19999999999940893;
        p = p * s - 0.3333333333333312;
        p = p * s + 1.0;
    }
    double r = t * p;
    r = big * 0.7853981633974483 + ( r + big * 3.061616997868383e-17 );
    const double s2 = std::copysign( 1.0, ax - y ), sw = 0.5 - 0.5 * s2; // sw = 1 if y > |x|: pi/2 - r
    r = ( sw * 1.5707963267948966 + s2 * r ) + sw * 6.123233995736766e-17;
    const double s3 = std::copysign( 1.0, x ), ng = 0.5 - 0.5 * s3; // ng = 1 if x < 0: pi - r
    r = ( ng * 3.141592653589793 + s3 * r ) + ng * 1.2246467991473532e-16;
    return T( std::copysign( r, double( yT ) ) );
}

} // namespace detail

/// the angle of the point (x, y) in [-pi, pi], as std::atan2 for finite arguments including signed zeros;
/// for two float or two double arguments it has no branches and vectorizes, so in loops built by clang or GCC it is
/// 1.5-3x faster than std::atan2, with max error 0.51 ulp for float and 2.6 ulp for double, but no support of infinities and NaNs;
/// other argument types and MSVC builds call std::atan2
template <typename Y, typename X>
[[nodiscard]] inline auto atan2( Y y, X x )
{
#if defined( _MSC_VER ) && !defined( __clang__ )
    // MSVC does not vectorize the branchless code (it rejects std::copysign, std::min/max and bool->double),
    // and its scalar SSE2 build is up to 1.6x slower than the UCRT atan2, which has a runtime-dispatched FMA path
    constexpr bool branchless = false;
#else
    constexpr bool branchless = std::is_same_v<Y, X> && ( std::is_same_v<Y, float> || std::is_same_v<Y, double> );
#endif
    if constexpr ( branchless )
        return detail::atan2Branchless( y, x );
    else
        return std::atan2( y, x );
}

/// \}

} // namespace MR
