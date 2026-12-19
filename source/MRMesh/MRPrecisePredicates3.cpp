#include "MRPrecisePredicates3.h"
#include "MRPrecisePredicates3Poly.h"
#include "MRBitSetParallelFor.h"
#include "MRParallelFor.h"
#include "MRTimer.h"
#include "MRVector.h"
#include "MRFastInt.h"
#include "MRHighPrecision.h"
#include "MRVector2.h"
#include "MRVector4.h"
#include "MRBox.h"
#include "MRDivRound.h"
#include <bit>
#include <optional>

namespace MR
{

namespace
{
using detail::orient3dVolume;
using detail::PerturbationStages;
using detail::cMaxPolyDAll;
using detail::cMaxPolyDTriTri;
using detail::cMaxPolyDTriPlane;
using detail::VolumePoly;
using detail::orient3dPoly;

// INT_MAX in double for mapping in int range
constexpr double cRangeIntMax = 0.99 * std::numeric_limits<int>::max(); // 0.99 to be sure the no overflow will ever happen due to rounding errors

/// vertices of two triangles ta=234 and tb=567 split into shared and not-shared ones
struct SharedPoints
{
    int numShared = 0;           ///< number of vertices shared by ta and tb (0, 1 or 2)
    PreciseVertCoords otherA[3]; ///< first 3-numShared elements are the vertices of ta not in tb
    PreciseVertCoords otherB[3]; ///< first 3-numShared elements are the vertices of tb not in ta
};

SharedPoints findSharedPoints( const std::array<PreciseVertCoords, 8> & vs )
{
    SharedPoints res;
    int na = 0, nb = 0;
    for ( int i = 2; i < 5; ++i )
    {
        bool shared = false;
        for ( int j = 5; j < 8; ++j )
        {
            if ( vs[i].id != vs[j].id )
                continue;
            assert( vs[i].pt == vs[j].pt );
            shared = true;
        }
        if ( shared )
            ++res.numShared;
        else
            res.otherA[na++] = vs[i];
    }
    assert( res.numShared <= 2 ); // triangles sharing all three vertices are not allowed
    for ( int j = 5; j < 8; ++j )
    {
        bool shared = false;
        for ( int i = 2; i < 5; ++i )
            shared = shared || vs[i].id == vs[j].id;
        if ( !shared )
            res.otherB[nb++] = vs[j];
    }
    assert( na == nb && na + res.numShared == 3 );
    return res;
}

/// if all given points are on one side of the plane passing via vertices t0, t1, t2 then returns that side, otherwise returns nullopt
std::optional<bool> oneSideOfPlane( const std::array<PreciseVertCoords, 8> & vs, int t0, int t1, int t2, const PreciseVertCoords * pts, int numPts )
{
    assert( numPts > 0 );
    const bool side = orient3d( { vs[t0], vs[t1], vs[t2], pts[0] } );
    for ( int i = 1; i < numPts; ++i )
        if ( side != orient3d( { vs[t0], vs[t1], vs[t2], pts[i] } ) )
            return {};
    return side;
}

/// the volumes of the tetrahedra formed by two triangles ta, tb (or planes) and the ends of segment s
struct SegmentVolumes
{
    FastInt128 taOrg, taDest, tbOrg, tbDest;
};

/// the order of intersections of segment s=01 with the planes of ta=234 and tb=567 given by exact coordinates,
/// or nullopt if the intersection points coincide exactly
std::optional<bool> segmentIntersectionOrderExact( const SegmentVolumes & v )
{
    // res = ( orient3d(ta,s[0])*orient3d(tb,s[1])   -   orient3d(tb,s[0])*orient3d(ta,s[1]) ) /
    //       ( orient3d(ta,s[0])-orient3d(ta,s[1]) ) * ( orient3d(tb,s[0])-orient3d(tb,s[1]) )
    assert( ( v.taOrg <= 0 && v.taDest >= 0 ) || ( v.taOrg >= 0 && v.taDest <= 0 ) );
    assert( ( v.tbOrg <= 0 && v.tbDest >= 0 ) || ( v.tbOrg >= 0 && v.tbDest <= 0 ) );

    const auto nomSimple = Int128Mul256( v.taOrg ) * Int128Mul256( v.tbDest ) - Int128Mul256( v.tbOrg ) * Int128Mul256( v.taDest );
    if ( nomSimple == 0 )
        return {};

    bool res = nomSimple > 0;
    assert( v.taOrg || v.taDest );
    if ( v.taOrg < v.taDest )
        res = !res;
    assert( v.tbOrg || v.tbDest );
    if ( v.tbOrg < v.tbDest )
        res = !res;
    return res;
}

/// the stages of the perturbation of the eight points of segmentIntersectionOrder and segmentIntersectionTriPlaneOrder:
/// a product of two orient3d-polynomials takes every point at most twice, with the weight at most 9 + 3 + 1 each time;
/// inlined into the degenerate cases, which then stay out of line, keeping the exact paths of the callers lean
MR_FORCE_INLINE PerturbationStages perturbationStages( const std::array<PreciseVertCoords, 8> & vs )
{
    constexpr std::int64_t radices[8] = { 27, 27, 27, 27, 27, 27, 27, 27 };
    return PerturbationStages( vs.data(), radices, 8 );
}

/// the order of intersections of segment s=01 with the planes of ta=234 and tb=567 when the intersection points coincide exactly,
/// resolved by simulation-of-simplicity from the terms of degrees not above M, or nullopt if they do not decide it;
/// the caller must have checked that neither triangle is on one side of the other's plane
template <std::int64_t M>
std::optional<bool> segmentIntersectionOrderDegenerate( const PerturbationStages & ps )
{
    VolumePoly<M> polyTaOrg, polyTaDest, polyTbOrg, polyTbDest;
    return ps.firstStage( [&] ( int s ) -> std::optional<bool>
    {
        // a volume changes only at the stages of its points
        auto update = [&] ( VolumePoly<M> & poly, int a, int b, int c, int d )
        {
            if ( s == 1 || ps.startsAt( a, s ) || ps.startsAt( b, s ) || ps.startsAt( c, s ) || ps.startsAt( d, s ) )
                poly = orient3dPoly<M>( ps.at( a, s ), ps.at( b, s ), ps.at( c, s ), ps.at( d, s ) );
        };
        update( polyTaOrg,  2, 3, 4, 0 );
        update( polyTaDest, 2, 3, 4, 1 );
        update( polyTbOrg,  5, 6, 7, 0 );
        update( polyTbDest, 5, 6, 7, 1 );
        if ( ( polyTaOrg.empty() && polyTaDest.empty() ) || ( polyTbOrg.empty() && polyTbDest.empty() ) )
            return {};
        assert( polyTaOrg.empty() || polyTaDest.empty() || polyTaOrg.isPositive() != polyTaDest.isPositive() );
        const bool posTaOrg = polyTaOrg.empty() ? !polyTaDest.isPositive() : polyTaOrg.isPositive();
        assert( polyTbOrg.empty() || polyTbDest.empty() || polyTbOrg.isPositive() != polyTbDest.isPositive() );
        const bool posTbOrg = polyTbOrg.empty() ? !polyTbDest.isPositive() : polyTbOrg.isPositive();

        // the sign of the leading term of nom = polyTaOrg * polyTbDest - polyTbOrg * polyTaDest, whose terms of degrees below place( s )
        // are those of the previous stage, which are zero (at the first stage: the zero-degree coefficient nomSimple == 0)
        const int nomSign = lowestTermOfProductsDiff<Int128Mul256>( polyTaOrg, polyTbDest, polyTbOrg, polyTaDest, ps.place( s ) ).second;
        if ( nomSign == 0 )
            return {};
        bool res = nomSign > 0;
        if ( posTaOrg != posTbOrg ) // denominator is negative
            res = !res;
        return res;
    }, M );
}

/// the determinant of the matrix with the given rows, which is orient3dVolume( a, b, c, d ) for the rows ( point, 1 );
/// its 2x2 minors of two rows are exact in 64 bits for the points within the range of ConvertToIntVector and unit axes
FastInt128 det4( const Vector4i64 & a, const Vector4i64 & b, const Vector4i64 & c, const Vector4i64 & d )
{
    auto minor2 = []( const Vector4i64 & p, const Vector4i64 & q, int i, int j ) { return Int64Mul128( p[i] * q[j] - p[j] * q[i] ); };
    return minor2( a, b, 0, 1 ) * minor2( c, d, 2, 3 ) - minor2( a, b, 0, 2 ) * minor2( c, d, 1, 3 ) + minor2( a, b, 0, 3 ) * minor2( c, d, 1, 2 )
         + minor2( a, b, 1, 2 ) * minor2( c, d, 0, 3 ) - minor2( a, b, 1, 3 ) * minor2( c, d, 0, 2 ) + minor2( a, b, 2, 3 ) * minor2( c, d, 0, 1 );
}

/// the sign of the leading term of nom = taOrg * tbDest - tbOrg * taDest of the perturbed points (s=01, ta=234, tb=567), whose exact value is zero,
/// or 0 if it is not among the first maxTerms terms that are not zero by structure;
/// a volume is affine in every its point, so the coefficient of nom at a degree of eps is nom with some points replaced by the axes z, y, x
/// (see PointDegree), summed over the ways to get that degree from two copies of a vertex shared by ta and tb;
/// a volume without replaced points keeps its exact value from v, so a product with such a zero volume is zero by structure
int leadingNomSign( const std::array<PreciseVertCoords, 8> & vs, const SegmentVolumes & v, int maxTerms )
{
    // the replacements of a point: 0 - none, 1, 2, 3 - axes z, y, x with the weights 1, 3, 9;
    // the replacements of two copies of a shared vertex in the order of increasing sum of weights: 0, 1, 2, 3, 4, 6, 9, 10, 12, 18
    struct SharedOption
    {
        int num;
        int copies[2][2];
    };
    static constexpr SharedOption sharedOptions[10] =
    {
        { 1, { { 0, 0 } } }, { 2, { { 1, 0 }, { 0, 1 } } }, { 1, { { 1, 1 } } }, { 2, { { 2, 0 }, { 0, 2 } } }, { 2, { { 1, 2 }, { 2, 1 } } },
        { 1, { { 2, 2 } } }, { 2, { { 3, 0 }, { 0, 3 } } }, { 2, { { 1, 3 }, { 3, 1 } } }, { 2, { { 2, 3 }, { 3, 2 } } }, { 1, { { 3, 3 } } }
    };

    // distinct ids in the increasing order, that is of decreasing perturbation
    struct Rank
    {
        int pts[2];
        int numPts;
    };
    int order[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
    for ( int i = 1; i < 8; ++i )
        for ( int j = i; j > 0 && vs[order[j]].id < vs[order[j - 1]].id; --j )
            std::swap( order[j], order[j - 1] );
    Rank ranks[8];
    int numRanks = 0;
    int sharedRanks[2] = {}, numShared = 0;
    for ( int i = 0; i < 8; ++i )
    {
        if ( i > 0 && vs[order[i]].id == vs[order[i - 1]].id )
        {
            assert( numShared < 2 && ranks[numRanks - 1].numPts == 1 );
            ranks[numRanks - 1].pts[1] = order[i];
            ranks[numRanks - 1].numPts = 2;
            sharedRanks[numShared++] = numRanks - 1;
        }
        else
            ranks[numRanks++] = { { order[i], -1 }, 1 };
    }

    Vector4i64 h[8];
    int axes[8] = {}; // the replacement of every point
    unsigned replaced = 0; // bit n is set if point n is replaced by an axis
    auto replace = [&]( int n, int axis )
    {
        h[n] = axis == 0 ? Vector4i64( vs[n].pt.x, vs[n].pt.y, vs[n].pt.z, 1 ) : Vector4i64( axis == 3, axis == 2, axis == 1, 0 );
        axes[n] = axis;
        replaced = axis == 0 ? replaced & ~( 1u << n ) : replaced | ( 1u << n );
    };
    for ( int n = 0; n < 8; ++n )
        replace( n, 0 );

    // the volumes taOrg, taDest, tbOrg, tbDest: their points, the same as a bit mask, and their exact values
    static constexpr int cVolPts[4][4] = { { 2, 3, 4, 0 }, { 2, 3, 4, 1 }, { 5, 6, 7, 0 }, { 5, 6, 7, 1 } };
    static constexpr unsigned cVolMasks[4] = { 0b00011101, 0b00011110, 0b11100001, 0b11100010 };
    const FastInt128 exact[4] = { v.taOrg, v.taDest, v.tbOrg, v.tbDest };

    // the volume with one point replaced by an axis is a component of its gradient by that point, found on first use:
    // volume( a, b, c, d ) = ( a - d ) . ( ( b - d ) x ( c - d ) ) does not change if all points move together,
    // so its gradient by a is ( b - d ) x ( c - d ), cyclic in a, b, c, and by d is ( c - a ) x ( b - a )
    struct Gradient
    {
        FastInt128 c[3]; // by axes z, y, x
        bool found = false;
    };
    Gradient grads[4][4];
    auto gradient = [&]( int vol, int row ) -> const Gradient &
    {
        auto & g = grads[vol][row];
        if ( g.found )
            return g;
        const int * p = cVolPts[vol];
        auto diff = [&]( int i, int j ) { return Vector3i64( vs[p[i]].pt ) - Vector3i64( vs[p[j]].pt ); };
        const auto u = row < 3 ? diff( ( row + 1 ) % 3, 3 ) : diff( 2, 0 );
        const auto w = row < 3 ? diff( ( row + 2 ) % 3, 3 ) : diff( 1, 0 );
        g.c[2] = Int64Mul128( u.y ) * Int64Mul128( w.z ) - Int64Mul128( u.z ) * Int64Mul128( w.y );
        g.c[1] = Int64Mul128( u.z ) * Int64Mul128( w.x ) - Int64Mul128( u.x ) * Int64Mul128( w.z );
        g.c[0] = Int64Mul128( u.x ) * Int64Mul128( w.y ) - Int64Mul128( u.y ) * Int64Mul128( w.x );
        g.found = true;
        return g;
    };
    auto volume = [&]( int vol ) -> FastInt128
    {
        const unsigned r = replaced & cVolMasks[vol];
        if ( !r )
            return exact[vol];
        const int * p = cVolPts[vol];
        if ( r & ( r - 1 ) ) // more than one replaced point
            return det4( h[p[0]], h[p[1]], h[p[2]], h[p[3]] );
        const int n = std::countr_zero( r );
        const int row = p[0] == n ? 0 : p[1] == n ? 1 : p[2] == n ? 2 : 3;
        return gradient( vol, row ).c[axes[n] - 1];
    };
    auto product = [&]( int vol0, int vol1 )
    {
        const auto x = volume( vol0 );
        if ( x == 0 )
            return FastInt256( 0 );
        const auto y = volume( vol1 );
        if ( y == 0 )
            return FastInt256( 0 );
        return Int128Mul256( x ) * Int128Mul256( y );
    };
    auto nom = [&] { return product( 0, 3 ) - product( 2, 1 ); };

    // whether nom is zero by structure: each of its products has a volume without replaced points and with zero exact value
    auto zeroProduct = [&]( int vol0, int vol1 )
    {
        return ( !( replaced & cVolMasks[vol0] ) && exact[vol0] == 0 ) || ( !( replaced & cVolMasks[vol1] ) && exact[vol1] == 0 );
    };
    auto zeroNom = [&] { return zeroProduct( 0, 3 ) && zeroProduct( 2, 1 ); };

    // the options of all ranks are the digits of a number, which grows together with the degree;
    // the terms that are zero by structure are skipped without counting, but not more than cMaxSkips of them
    constexpr int cMaxSkips = 256;
    int digits[8] = {};
    for ( int t = 0, skips = 0; t < maxTerms && skips < cMaxSkips; )
    {
        int k = 0;
        for ( ; k < numRanks && digits[k] + 1 == ( ranks[k].numPts == 1 ? 4 : 10 ); ++k )
        {
            digits[k] = 0;
            for ( int i = 0; i < ranks[k].numPts; ++i )
                replace( ranks[k].pts[i], 0 );
        }
        if ( k == numRanks )
            break;
        ++digits[k];
        if ( ranks[k].numPts == 1 )
            replace( ranks[k].pts[0], digits[k] );

        FastInt256 coeff( 0 );
        bool zero = true; // whether all summands of the term are zero by structure
        auto add = [&]
        {
            if ( zeroNom() )
                return;
            zero = false;
            coeff += nom();
        };
        if ( numShared == 0 )
            add();
        else
        {
            const auto & r0 = ranks[sharedRanks[0]];
            const auto & o0 = sharedOptions[digits[sharedRanks[0]]];
            for ( int i0 = 0; i0 < o0.num; ++i0 )
            {
                replace( r0.pts[0], o0.copies[i0][0] );
                replace( r0.pts[1], o0.copies[i0][1] );
                if ( numShared == 1 )
                {
                    add();
                    continue;
                }
                const auto & r1 = ranks[sharedRanks[1]];
                const auto & o1 = sharedOptions[digits[sharedRanks[1]]];
                for ( int i1 = 0; i1 < o1.num; ++i1 )
                {
                    replace( r1.pts[0], o1.copies[i1][0] );
                    replace( r1.pts[1], o1.copies[i1][1] );
                    add();
                }
            }
        }
        if ( zero )
        {
            ++skips;
            continue;
        }
        ++t;
        if ( coeff != 0 )
            return coeff > 0 ? 1 : -1;
    }
    return 0;
}

/// the lowest term of a perturbed volume: its degree of eps and its coefficient
struct LowestTerm
{
    std::int64_t deg = 0;
    FastInt128 coeff;
};

/// whether replacements a[0..n-1] of points (0 - none, 1, 2, 3 - axes z, y, x) can give a nonzero determinant of a volume:
/// at most three points are replaced, by different axes
constexpr bool validReplacements( const int * a, int n )
{
    int num = 0, used = 0;
    for ( int i = 0; i < n; ++i )
    {
        if ( !a[i] )
            continue;
        if ( used & ( 1 << a[i] ) )
            return false;
        used |= 1 << a[i];
        ++num;
    }
    return num > 0 && num <= 3;
}

/// the weights of the replacements: 0 - none, 1, 2, 3 - axes z, y, x
constexpr int cReplacementWeight[4] = { 0, 1, 3, 9 };

template <int N>
constexpr int numReplacements()
{
    int n = 0;
    for ( int code = 1; code < ( 1 << ( 2 * N ) ); ++code )
    {
        int a[N] = {};
        for ( int i = 0; i < N; ++i )
            a[i] = ( code >> ( 2 * i ) ) & 3;
        n += validReplacements( a, N );
    }
    return n;
}

/// the replacements of N points sorted by increasing id that can give a nonzero term, in the order of increasing degree,
/// that is of the weights 0, 1, 3, 9 of the replacements from the point with the largest id down
template <int N>
constexpr auto cReplacements = []
{
    std::array<std::array<std::uint8_t, N>, numReplacements<N>()> res{};
    int n = 0;
    for ( int code = 1; code < ( 1 << ( 2 * N ) ); ++code )
    {
        int a[N] = {};
        for ( int i = 0; i < N; ++i )
            a[i] = ( code >> ( 2 * i ) ) & 3;
        if ( !validReplacements( a, N ) )
            continue;
        for ( int i = 0; i < N; ++i )
            res[n][i] = std::uint8_t( a[i] );
        ++n;
    }
    auto key = [] ( const std::array<std::uint8_t, N> & r )
    {
        int k = 0;
        for ( int i = N - 1; i >= 0; --i )
            k = k * 27 + cReplacementWeight[r[i]];
        return k;
    };
    for ( int i = 1; i < n; ++i )
        for ( int j = i; j > 0 && key( res[j] ) < key( res[j - 1] ); --j )
            std::swap( res[j], res[j - 1] );
    return res;
}();

/// the number of points with smaller ids for every point: the degrees 27^rank order the terms of a volume and of a product of two volumes
/// as the degrees of perturbationStages do, since the weights of a point in such a term stay below 27
void idRanks( const std::array<PreciseVertCoords, 8> & vs, int * rank )
{
    for ( int i = 0; i < 8; ++i )
    {
        int r = 0;
        for ( int j = 0; j < 8; ++j )
            r += vs[j].id < vs[i].id;
        rank[i] = r;
    }
}

/// the positions of points vs[p[0..N-1]] in the order of increasing id
template <int N>
std::array<int, N> sortedById( const std::array<PreciseVertCoords, 8> & vs, const int * p )
{
    std::array<int, N> sorted;
    for ( int i = 0; i < N; ++i )
        sorted[i] = i;
    for ( int i = 1; i < N; ++i )
        for ( int j = i; j > 0 && vs[p[sorted[j]]].id < vs[p[sorted[j - 1]]].id; --j )
            std::swap( sorted[j], sorted[j - 1] );
    return sorted;
}

constexpr std::int64_t cPow27[8] = { 1, 27, 729, 19683, 531441, 14348907, 387420489, 10460353203 };

#ifndef NDEBUG
/// the row of the determinant of a volume for a point, or for the axis that replaces it
Vector4i64 volumeRow( const Vector3i & pt, int axis )
{
    return axis == 0 ? Vector4i64( pt.x, pt.y, pt.z, 1 ) : Vector4i64( axis == 3, axis == 2, axis == 1, 0 );
}
#endif

/// the determinant of the rows of points pt[0..3] (see volumeRow) with the points of nonzero axis[i] replaced by those axes,
/// by the Laplace expansion along the replaced rows: a cofactor, a difference of two coordinates or 1, with a sign
FastInt128 replacedVolume( const Vector3i * const * pt, const int * axis )
{
    int parity = 0;
    unsigned usedCols = 0; // the columns x, y, z = 0, 1, 2 of the replaced rows
    int u[4] = {}, nu = 0; // the rows not replaced
    for ( int i = 0; i < 4; ++i )
    {
        if ( !axis[i] )
        {
            u[nu++] = i;
            continue;
        }
        const int c = 3 - axis[i];
        parity += i + c + std::popcount( usedCols >> ( c + 1 ) ); // the inversions with the columns of the rows above
        usedCols |= 1u << c;
    }
    assert( nu >= 1 && nu <= 3 );
    FastInt128 m( 1 );
    if ( nu == 2 )
    {
        const int g = std::countr_zero( ~usedCols & 7u );
        m = FastInt128( std::int64_t( ( *pt[u[0]] )[g] ) - ( *pt[u[1]] )[g] );
    }
    else if ( nu == 3 )
    {
        const int c = std::countr_zero( usedCols );
        const int g0 = c == 0 ? 1 : 0, g1 = c == 2 ? 1 : 2;
        const auto & p0 = *pt[u[0]];
        const auto & p1 = *pt[u[1]];
        const auto & p2 = *pt[u[2]];
        m = Int64Mul128( std::int64_t( p1[g0] ) - p0[g0] ) * Int64Mul128( std::int64_t( p2[g1] ) - p0[g1] )
          - Int64Mul128( std::int64_t( p2[g0] ) - p0[g0] ) * Int64Mul128( std::int64_t( p1[g1] ) - p0[g1] );
    }
    assert( ( parity & 1 ? -m : m ) == det4( volumeRow( *pt[0], axis[0] ), volumeRow( *pt[1], axis[1] ), volumeRow( *pt[2], axis[2] ), volumeRow( *pt[3], axis[3] ) ) );
    return parity & 1 ? -m : m;
}

/// the lowest term of the perturbed volume of points vs[p[0..3]] (the same as orient3dVolume of them, which is zero),
/// with the degrees of the points 27^rank[n] as in perturbationStages
LowestTerm lowestVolumeTerm( const std::array<PreciseVertCoords, 8> & vs, const int * p, const int * rank )
{
    const auto sorted = sortedById<4>( vs, p );
    // the pairs of sorted positions with coincident points: a determinant that keeps both of them is zero
    unsigned coincident = 0;
    for ( int i = 0; i < 4; ++i )
        for ( int j = i + 1; j < 4; ++j )
            if ( vs[p[sorted[i]]].pt == vs[p[sorted[j]]].pt )
                coincident |= 1u << ( 4 * i + j );
    for ( const auto & r : cReplacements<4> )
    {
        bool zero = false;
        for ( int i = 0; i < 4 && coincident && !zero; ++i )
            for ( int j = i + 1; j < 4 && !zero; ++j )
                zero = !r[i] && !r[j] && ( coincident & ( 1u << ( 4 * i + j ) ) );
        if ( zero )
            continue;
        int axis[4] = {};
        std::int64_t deg = 0;
        for ( int j = 0; j < 4; ++j )
        {
            axis[sorted[j]] = r[j];
            deg += cReplacementWeight[r[j]] * cPow27[rank[p[sorted[j]]]];
        }
        const Vector3i * pt[4] = { &vs[p[0]].pt, &vs[p[1]].pt, &vs[p[2]].pt, &vs[p[3]].pt };
        const auto d = replacedVolume( pt, axis );
        if ( d != 0 )
            return { deg, d };
    }
    assert( false ); // three points replaced by different axes give a nonzero determinant
    return {};
}

/// the coefficient of the lowest term of the difference of the perturbed volumes of plane pb=567 with s[0] and with s[1],
/// whose exact value is zero; its terms with both ends of s replaced are zero, since each volume has only one of them
FastInt128 lowestVolumeDiffCoeff( const std::array<PreciseVertCoords, 8> & vs )
{
    static constexpr int cPts[5] = { 5, 6, 7, 0, 1 };
    const auto sorted = sortedById<5>( vs, cPts );
    for ( const auto & r : cReplacements<5> )
    {
        int axis[5] = {};
        for ( int j = 0; j < 5; ++j )
            axis[sorted[j]] = r[j];
        if ( axis[3] && axis[4] )
            continue;
        FastInt128 d( 0 );
        if ( !axis[4] )
        {
            const Vector3i * pt[4] = { &vs[5].pt, &vs[6].pt, &vs[7].pt, &vs[0].pt };
            d += replacedVolume( pt, axis );
        }
        if ( !axis[3] )
        {
            const Vector3i * pt[4] = { &vs[5].pt, &vs[6].pt, &vs[7].pt, &vs[1].pt };
            const int a[4] = { axis[0], axis[1], axis[2], axis[4] };
            d -= replacedVolume( pt, a );
        }
        if ( d != 0 )
            return d;
    }
    return FastInt128( 0 ); // only for s[0] and s[1] with the same id
}

/// the sign of nom = taOrg * tbDest - tbOrg * taDest of the perturbed points when all four exact volumes are not zero, but nom is:
/// its first terms are the derivatives of nom by the point with the smallest id, which moves most, along axes z, y, x,
/// or 0 if they do not decide (with that point shared by ta and tb only its first term is taken, since the terms of its two copies interleave)
int nomSignFirstOrder( const std::array<PreciseVertCoords, 8> & vs, const FastInt128 * exact, bool & posTaOrg, bool & posTbOrg )
{
    posTaOrg = exact[0] > 0;
    posTbOrg = exact[2] > 0;
    int q = 0;
    for ( int i = 1; i < 8; ++i )
        if ( vs[i].id < vs[q].id )
            q = i;
    bool shared = false;
    for ( int i = 0; i < 8; ++i )
        shared = shared || ( i != q && vs[i].id == vs[q].id );
    static constexpr int cVolPts[4][4] = { { 2, 3, 4, 0 }, { 2, 3, 4, 1 }, { 5, 6, 7, 0 }, { 5, 6, 7, 1 } };
    for ( int axis = 1; axis <= ( shared ? 1 : 3 ); ++axis )
    {
        // the derivatives of the volumes by the point(s) with the smallest id along the axis
        FastInt128 d[4];
        for ( int k = 0; k < 4; ++k )
        {
            const int * p = cVolPts[k];
            const Vector3i * pt[4] = { &vs[p[0]].pt, &vs[p[1]].pt, &vs[p[2]].pt, &vs[p[3]].pt };
            int a[4];
            bool has = false;
            for ( int i = 0; i < 4; ++i )
            {
                a[i] = vs[p[i]].id == vs[q].id ? axis : 0;
                has = has || a[i];
            }
            d[k] = has ? replacedVolume( pt, a ) : FastInt128( 0 );
        }
        const auto c = Int128Mul256( d[0] ) * Int128Mul256( exact[3] ) + Int128Mul256( exact[0] ) * Int128Mul256( d[3] )
                     - Int128Mul256( d[2] ) * Int128Mul256( exact[1] ) - Int128Mul256( exact[2] ) * Int128Mul256( d[1] );
        if ( c != 0 )
            return c > 0 ? 1 : -1;
    }
    return 0;
}

/// the sign of nom = taOrg * tbDest - tbOrg * taDest of the perturbed points from the lowest terms of the four volumes,
/// whose products give the lowest terms of the two products, or 0 if those cancel; also returns the perturbed signs of taOrg and tbOrg
int nomSignByLowestTerms( const std::array<PreciseVertCoords, 8> & vs, const SegmentVolumes & v, bool & posTaOrg, bool & posTbOrg )
{
    static constexpr int cVolPts[4][4] = { { 2, 3, 4, 0 }, { 2, 3, 4, 1 }, { 5, 6, 7, 0 }, { 5, 6, 7, 1 } };
    const FastInt128 exact[4] = { v.taOrg, v.taDest, v.tbOrg, v.tbDest };
    if ( exact[0] != 0 && exact[1] != 0 && exact[2] != 0 && exact[3] != 0 )
        return nomSignFirstOrder( vs, exact, posTaOrg, posTbOrg );
    int rank[8];
    idRanks( vs, rank );
    LowestTerm t[4];
    for ( int k = 0; k < 4; ++k )
        t[k] = exact[k] != 0 ? LowestTerm{ 0, exact[k] } : lowestVolumeTerm( vs, cVolPts[k], rank );
    posTaOrg = t[0].coeff > 0;
    posTbOrg = t[2].coeff > 0;
    const std::int64_t degP = t[0].deg + t[3].deg, degQ = t[2].deg + t[1].deg;
    if ( degP != degQ )
    {
        const bool pos = degP < degQ ? ( t[0].coeff > 0 ) == ( t[3].coeff > 0 ) : ( t[2].coeff > 0 ) != ( t[1].coeff > 0 );
        return pos ? 1 : -1;
    }
    const auto diff = Int128Mul256( t[0].coeff ) * Int128Mul256( t[3].coeff ) - Int128Mul256( t[2].coeff ) * Int128Mul256( t[1].coeff );
    return diff > 0 ? 1 : diff < 0 ? -1 : 0;
}

/// the same from the first terms of nom found directly, which are enough for most inputs, or else from the polynomials:
/// first with the terms of degrees not above M, then with all terms; v are the exact volumes
template <std::int64_t M>
bool segmentIntersectionOrderDegenerate( const std::array<PreciseVertCoords, 8> & vs, const SegmentVolumes & v )
{
    // if all exact volumes are zero then the terms of nom with one replaced point are zero as well, and the leading term is rarely among the first ones
    constexpr int cMaxDirectTerms = 16;
    const bool tryDirect = v.taOrg != 0 || v.taDest != 0 || v.tbOrg != 0 || v.tbDest != 0;
    if ( const int nomSign = tryDirect ? leadingNomSign( vs, v, cMaxDirectTerms ) : 0 )
    {
        // the denominator is negative if s[0] is on different sides of ta and tb
        const bool sameSide = orient3d( { vs[2], vs[3], vs[4], vs[0] } ) == orient3d( { vs[5], vs[6], vs[7], vs[0] } );
        return ( nomSign > 0 ) == sameSide;
    }
    const auto ps = perturbationStages( vs );
    if ( const auto res = segmentIntersectionOrderDegenerate<M>( ps ) )
        return *res;
    const auto res = segmentIntersectionOrderDegenerate<cMaxPolyDAll>( ps );
    assert( res ); // only invalid input leaves the order undecided, e.g. triangles with three shared vertices
    return res.value_or( false );
}

/// segmentIntersectionTriPlaneOrder for segment s=01 parallel to plane pb=567, with the perturbed volumes of pb with both ends
/// of the sign o0: whether the line of s crosses pb after s[1], i.e. s[1] is closer to pb than s[0]
bool parallelSegmentOrder( const std::array<PreciseVertCoords, 8> & vs, bool o0 )
{
    const auto c = lowestVolumeDiffCoeff( vs );
    assert( c != 0 ); // only invalid input makes the perturbed volumes equal, e.g. s[0] and s[1] with the same id
    return c != 0 && ( c > 0 ) == o0;
}

} // anonymous namespace

namespace
{

/// orient3d( a, b, c ) for the points 0, a, b, c known to be on the same plane, resolved by simulation-of-simplicity
bool orient3dDegenerate( const Vector3i & a, const Vector3i& b, const Vector3i& c )
{
    assert( dot( Vector3i64mul{ a }, Vector3i64mul{ cross( Vector3i64{ b }, Vector3i64{ c } ) } ) == 0 );

    auto v = cross( Vector2i64{ b.x, b.y }, Vector2i64{ c.x, c.y } );
    if ( v ) return v > 0;

    v = -cross( Vector2i64{ b.x, b.z }, Vector2i64{ c.x, c.z } );
    if ( v ) return v > 0;

    v = cross( Vector2i64{ b.y, b.z }, Vector2i64{ c.y, c.z } );
    if ( v ) return v > 0;

    v = -cross( Vector2i64{ a.x, a.y }, Vector2i64{ c.x, c.y } );
    if ( v ) return v > 0;

    if ( c.x ) return c.x > 0;

    if ( c.y ) return c.y < 0;

    v = cross( Vector2i64{ a.x, a.z }, Vector2i64{ c.x, c.z } );
    if ( v ) return v > 0;

    if ( c.z ) return c.z > 0;

#ifndef NDEBUG
    v = -cross( Vector2i64{ a.y, a.z }, Vector2i64{ c.y, c.z } );
    assert( v == 0 );
    if ( v ) return v > 0;
#endif

    v = cross( Vector2i64{ a.x, a.y }, Vector2i64{ b.x, b.y } );
    if ( v ) return v > 0;

    if ( b.x ) return b.x < 0;

    if ( b.y ) return b.y > 0;

    if ( a.x ) return a.x > 0;

    return true;
}

/// orient3d( { a, b, c, d } ) for four points known to be exactly coplanar, resolved by simulation-of-simplicity
bool orient3dDegenerate( const PreciseVertCoords & a, const PreciseVertCoords & b, const PreciseVertCoords & c, const PreciseVertCoords & d )
{
    assert( orient3dVolume( a.pt, b.pt, c.pt, d.pt ) == 0 );

    const PreciseVertCoords * vs[4] = { &a, &b, &c, &d };
    bool odd = false;
    std::array<int, 4> order = { 0, 1, 2, 3 };

    for ( int i = 0; i < 3; ++i )
    {
        for ( int j = i + 1; j < 4; ++j )
        {
            assert( vs[order[i]]->id != vs[order[j]]->id );
            if ( vs[order[i]]->id > vs[order[j]]->id )
            {
                odd = !odd;
                std::swap( order[i], order[j] );
            }
        }
    }

    const auto & o = vs[order[3]]->pt;
    return odd != orient3dDegenerate( vs[order[0]]->pt - o, vs[order[1]]->pt - o, vs[order[2]]->pt - o );
}

/// orient3d( { a, b, c, d } ), inlined in the callers below; the degenerate case and its temporary arrays stay out of line
MR_FORCE_INLINE bool orient3dInl( const PreciseVertCoords & a, const PreciseVertCoords & b, const PreciseVertCoords & c, const PreciseVertCoords & d )
{
    // the exact answer first, the perturbation of the points is necessary only if all four points are exactly coplanar
    if ( const auto v = orient3dVolume( a.pt, b.pt, c.pt, d.pt ); v != 0 )
        return v > 0;
    return orient3dDegenerate( a, b, c, d );
}

} // anonymous namespace

bool orient3d( const Vector3i & a, const Vector3i& b, const Vector3i& c )
{
    auto vhp = dot( Vector3i64mul{ a }, Vector3i64mul{ cross( Vector3i64{ b }, Vector3i64{ c } ) } );
    if ( vhp ) return vhp > 0;
    return orient3dDegenerate( a, b, c );
}

bool orient3d( const PreciseVertCoords* vs )
{
    return orient3dInl( vs[0], vs[1], vs[2], vs[3] );
}

bool ccwAroundLine( const PreciseVertCoords* vs )
{
    // orient3d( vs[0], vs[1], x, y ) is true iff the rotation around the line from the half-plane
    // via x to the half-plane via y is clockwise, and the three half-planes are counter-clockwise
    // iff at least two of the pairs (2,3), (3,4), (4,2) are counter-clockwise
    const bool l3 = orient3d( { vs[0], vs[1], vs[2], vs[3] } );
    const bool l4 = orient3d( { vs[0], vs[1], vs[2], vs[4] } );
    if ( l3 != l4 )
        return l4; // the pairs (2,3) and (4,2) agree, and give the answer

    return orient3d( { vs[0], vs[1], vs[4], vs[3] } ); // they disagree, so the pair (3,4) decides
}

TriangleSegmentIntersectResult doTriangleSegmentIntersect( const std::array<PreciseVertCoords, 5> & vs )
{
    TriangleSegmentIntersectResult res;
    constexpr int a = 0;
    constexpr int b = 1;
    constexpr int c = 2;
    constexpr int d = 3;
    constexpr int e = 4;

    // orient3dInl directly and not via a lambda: MSVC does not inline the lambda then
    const auto abcd = orient3dInl( vs[a], vs[b], vs[c], vs[d] );
    res.dIsLeftFromABC = abcd;
    const auto abce = orient3dInl( vs[a], vs[b], vs[c], vs[e] );
    if ( abcd == abce )
        return res; // segment DE is located at one side of the plane ABC

    const auto dabe = orient3dInl( vs[a], vs[b], vs[d], vs[e] );
    const auto dbce = orient3dInl( vs[b], vs[c], vs[d], vs[e] );
    if ( dabe != dbce )
        return res; // segment AC is located at one side of the plane DEB

    const auto dcae = !orient3dInl( vs[a], vs[c], vs[d], vs[e] ); // '!' is due to inverted order of a and c
    if ( dbce != dcae )
        return res; // segment AB is located at one side of the plane DEC

    assert ( dcae == dabe ); // segment BC is crossed by the plane DEA

    res.doIntersect = true;
    return res;
}

bool segmentIntersectionOrder( const std::array<PreciseVertCoords, 8> & vs )
{
    // s=01, ta=234, tb=567
    assert( doTriangleSegmentIntersect( { vs[2], vs[3], vs[4], vs[0], vs[1] } ) );
    assert( doTriangleSegmentIntersect( { vs[5], vs[6], vs[7], vs[0], vs[1] } ) );

    const SegmentVolumes v
    {
        .taOrg  = orient3dVolume( vs[2].pt, vs[3].pt, vs[4].pt, vs[0].pt ),
        .taDest = orient3dVolume( vs[2].pt, vs[3].pt, vs[4].pt, vs[1].pt ),
        .tbOrg  = orient3dVolume( vs[5].pt, vs[6].pt, vs[7].pt, vs[0].pt ),
        .tbDest = orient3dVolume( vs[5].pt, vs[6].pt, vs[7].pt, vs[1].pt )
    };
    if ( auto res = segmentIntersectionOrderExact( v ) )
        return *res;

    // the intersection points coincide exactly, and the perturbation of the points decides: mostly the lowest terms of the volumes
    bool posTaOrg = false, posTbOrg = false;
    if ( const int nomSign = nomSignByLowestTerms( vs, v, posTaOrg, posTbOrg ) )
        return ( nomSign > 0 ) == ( posTaOrg == posTbOrg ); // the denominator is negative if s[0] is on different sides of ta and tb

    // shared vertices are on both planes, so only not-shared vertices define the side of a triangle
    const auto sp = findSharedPoints( vs );
    if ( auto sideA = oneSideOfPlane( vs, 5, 6, 7, sp.otherA, 3 - sp.numShared ) )
        return *sideA == ( v.tbOrg != 0 ? v.tbOrg > 0 : orient3dDegenerate( vs[5], vs[6], vs[7], vs[0] ) ); // ta is on one side of tb's plane
    if ( auto sideB = oneSideOfPlane( vs, 2, 3, 4, sp.otherB, 3 - sp.numShared ) )
        return *sideB == ( v.taDest != 0 ? v.taDest > 0 : orient3dDegenerate( vs[2], vs[3], vs[4], vs[1] ) ); // tb is on one side of ta's plane

    // triangles ta and tb intersect one another
    return segmentIntersectionOrderDegenerate<cMaxPolyDTriTri>( vs, v );
}

bool segmentIntersectionTriPlaneOrder( const std::array<PreciseVertCoords, 8> & vs )
{
    // s=01, ta=234, pb=567
    assert( doTriangleSegmentIntersect( { vs[2], vs[3], vs[4], vs[0], vs[1] } ) );

    const auto volumeOrg  = orient3dVolume( vs[5].pt, vs[6].pt, vs[7].pt, vs[0].pt );
    const auto volumeDest = orient3dVolume( vs[5].pt, vs[6].pt, vs[7].pt, vs[1].pt );
    const bool o0 = volumeOrg  != 0 ? volumeOrg  > 0 : orient3dDegenerate( vs[5], vs[6], vs[7], vs[0] );
    const bool o1 = volumeDest != 0 ? volumeDest > 0 : orient3dDegenerate( vs[5], vs[6], vs[7], vs[1] );
    if ( o0 == o1 )
    {
        // entire segment s is on one side of plane pb, so the line of s crosses pb either before s[0] or after s[1];
        // it is after s[1] iff s[1] is closer to pb than s[0]
        if ( volumeOrg != volumeDest )
            return ( volumeOrg > volumeDest ) == o0;

        // s is parallel to pb, and the perturbation of the points decides, which end of s is closer to pb
        return parallelSegmentOrder( vs, o0 );
    }

    // segment s crosses plane pb
    const SegmentVolumes v
    {
        .taOrg  = orient3dVolume( vs[2].pt, vs[3].pt, vs[4].pt, vs[0].pt ),
        .taDest = orient3dVolume( vs[2].pt, vs[3].pt, vs[4].pt, vs[1].pt ),
        .tbOrg  = volumeOrg,
        .tbDest = volumeDest
    };
    if ( auto res = segmentIntersectionOrderExact( v ) )
        return *res;

    // the intersection points coincide exactly, and the perturbation of the points decides: mostly the lowest terms of the volumes
    bool posTaOrg = false, posTbOrg = false;
    if ( const int nomSign = nomSignByLowestTerms( vs, v, posTaOrg, posTbOrg ) )
        return ( nomSign > 0 ) == ( posTaOrg == posTbOrg ); // the denominator is negative if s[0] is on different sides of ta and pb

    const auto sp = findSharedPoints( vs );
    if ( auto sideA = oneSideOfPlane( vs, 5, 6, 7, sp.otherA, 3 - sp.numShared ) )
        return *sideA == o0; // ta is on one side of pb

    // pb is infinite, so even if all its three points are on one side of ta, pb can cross s on either side of s^ta
    return segmentIntersectionOrderDegenerate<cMaxPolyDTriPlane>( vs, v );
}

ConvertToIntVector getToIntConverter( const Box3d& box )
{
    Vector3d center{ box.center() };
    auto bbSize = box.size();
    double maxDim = std::max( { bbSize[0],bbSize[1],bbSize[2] } );

    // range is selected so that after centering each integer point is within [-max/2; +max/2] range,
    // so the difference of any two points will be within [-max; +max] range
    // a box of one point (e.g. a hole loop of coincident points) maps it to zero instead of inf * 0 = NaN
    double invRange = maxDim > 0 ? cRangeIntMax / maxDim : 1;

    return ConvertToIntVector{ center, invRange };
}

ConvertToFloatVector getToFloatConverter( const Box3d& box )
{
    Vector3d center{ box.center() };
    auto bbSize = box.size();
    double maxDim = std::max( { bbSize[0],bbSize[1],bbSize[2] } );

    // range is selected so that after centering each integer point is within [-max/2; +max/2] range,
    // so the difference of any two points will be within [-max; +max] range
    double range = maxDim > 0 ? maxDim / cRangeIntMax : 1;

    return ConvertToFloatVector{ range, center };
}

CoordinateConverters getCoordinateConverters( const Box3d& box )
{
    return { getToIntConverter( box ), getToFloatConverter( box ) };
}

bool isInIntRange( const ConvertToIntVector& conv, const Box3d& box )
{
    if ( !box.valid() )
        return true;
    // the corners of the box of getToIntConverter itself are mapped to +-cRangeIntMax / 2 up to rounding errors
    constexpr double maxCoord = cRangeIntMax / 2 + 1;
    for ( int i = 0; i < 3; ++i )
    {
        const double lo = ( box.min[i] - conv.center[i] ) * conv.invRange;
        const double hi = ( box.max[i] - conv.center[i] ) * conv.invRange;
        if ( !( std::abs( lo ) <= maxCoord && std::abs( hi ) <= maxCoord ) )
            return false;
    }
    return true;
}

Vector<Vector3i, VertId> computeIntCoords( const ConvertToIntVector& conv,
    const VertCoords& points, const VertBitSet* valid )
{
    MR_TIMER;
    Vector<Vector3i, VertId> res;
    res.resizeNoInit( points.size() );
    if ( valid )
    {
        BitSetParallelFor( *valid, [&]( VertId v )
        {
            res[v] = conv( points[v] );
        } );
    }
    else
    {
        ParallelFor( res, [&]( VertId v )
        {
            res[v] = conv( points[v] );
        } );
    }
    return res;
}

VertCoords computeFloatCoords( const ConvertToFloatVector& conv,
    const Vector<Vector3i, VertId>& intCoords, const VertBitSet* valid )
{
    MR_TIMER;
    VertCoords res;
    res.resizeNoInit( intCoords.size() );
    if ( valid )
    {
        BitSetParallelFor( *valid, [&]( VertId v )
        {
            res[v] = conv( intCoords[v] );
        } );
    }
    else
    {
        ParallelFor( res, [&]( VertId v )
        {
            res[v] = conv( intCoords[v] );
        } );
    }
    return res;
}

std::optional<Vector3i> findTwoSegmentsIntersection( const Vector3i& ai, const Vector3i& bi, const Vector3i& ci, const Vector3i& di )
{
    const auto ab = Vector3i64{ bi - ai };
    const auto ac = Vector3i64{ ci - ai };
    const auto ad = Vector3i64{ di - ai };
    const auto abc = cross( ab, ac );
    const auto abd = cross( ab, ad );

    if ( dot( Vector3i64mul( abc ), Vector3i64mul( abd ) ) > 0 )
        return std::nullopt; // CD is on one side of AB

    const auto cd = Vector3i64{ di - ci };
    const auto cb = Vector3i64{ bi - ci };
    const auto cda = cross( cd, -ac );
    const auto cdb = cross( cd, cb );
    if ( dot( Vector3i64mul( cda ), Vector3i64mul( cdb ) ) > 0 )
        return std::nullopt; // AB is on one side of CD

    constexpr Vector3i64 zero;
    if ( ( abc == zero && abd == zero ) || ( cda == zero && cdb == zero ) ) // collinear
    {
        if ( ab == zero ) // AB is one point on the line of CD: the common point if it is on CD
            return dot( Vector3i64mul( ac ), Vector3i64mul( ad ) ) <= 0 ? std::optional( ai ) : std::nullopt;
        const auto dAC = dot( ab, ac );
        const auto dAD = dot( ab, ad );
        if ( dAC < 0 && dAD < 0 )
            return std::nullopt; // both C and D are lower than A (on the AB segment)

        const auto dBC = dot( -ab, -cb );
        const auto dBD = dot( -ab, Vector3i64{ di - bi } );
        if ( dBC < 0 && dBD < 0 )
            return std::nullopt; // both C and D are greater than B (on the AB segment)

        // have common points
        auto onePoint = dAC < 0 ? ai : ci; // find point that is closer to B
        auto otherPoint = dBD < 0 ? bi : di; // find point that is closer to A
        return ( onePoint + otherPoint ) / 2; // return middle point of overlapping segment
    }

    // common intersection - AB and CD are non-collinear
    const Vector3i64 n = abc - abd; // not unit
    FastInt128 ck = dot( Vector3i64mul( n ), Vector3i64mul( abc ) );
    FastInt128 dk = dot( Vector3i64mul( n ), Vector3i64mul( abd ) );
    assert( ck >=0 && dk <= 0 );

    // scale down ck and dk to make sure that below products can be computed in 128 bits
    // assume that abs( di ) <= 2^30 and abs( ci ) <= 2^30
    constexpr FastInt128 x = FastInt128( 1 ) << 96; //2^96
    if ( ck > x || -dk > x )
    {
        ck = ck >> 32;
        dk = -( (-dk) >> 32 );
    }
    return Vector3i( divRound( ck * Vector3i128fast{ di } - dk * Vector3i128fast{ ci }, ck - dk ) );
}

Vector3f findTriangleSegmentIntersectionPrecise(
    const Vector3f& a, const Vector3f& b, const Vector3f& c,
    const Vector3f& d, const Vector3f& e, 
    CoordinateConverters converters )
{
    if ( auto res = findTriangleSegmentIntersectionPreciseInt( converters.toInt( a ), converters.toInt( b ), converters.toInt( c ),
        converters.toInt( d ), converters.toInt( e ) ) )
        return converters.toFloat( *res );

    // rare case when `numSum == 0` - segment is fully inside face
    return Vector3f( ( Vector3d( d ) + Vector3d( e ) ) * 0.5 );
}

std::optional<Vector3i> findTriangleSegmentIntersectionPreciseInt(
    const Vector3i& ai, const Vector3i& bi, const Vector3i& ci,
    const Vector3i& di, const Vector3i& ei )
{
    auto abcd = dot( Vector3i64mul{ ai - di }, Vector3i64mul{ cross( Vector3i64{ bi - di }, Vector3i64{ ci - di } ) } );
    if ( abcd < 0 )
        abcd = -abcd;
    auto abce = dot( Vector3i64mul{ ai - ei }, Vector3i64mul{ cross( Vector3i64{ bi - ei }, Vector3i64{ ci - ei } ) } );
    if ( abce < 0 )
        abce = -abce;
    auto sum = abcd + abce;
    if ( sum != 0 )
        return Vector3i{ divRound( abcd * Vector3i128fast{ ei } + abce * Vector3i128fast{ di }, sum ) };
    // rare case when `sum == 0`: DE lies in the plane of the triangle, or the triangle is degenerate; the average of the points
    // where DE meets the sides at one point, or if there are none, of the middles of the sides that DE overlaps
    Vector3i64 sumVec[2];
    int numSum[2] = {};
    const Vector3i64 de{ ei - di };
    for ( const auto& [p, q] : { std::pair{ ai, bi }, std::pair{ bi, ci }, std::pair{ ci, ai } } )
    {
        const auto x = findTwoSegmentsIntersection( p, q, di, ei );
        if ( !x )
            continue;
        const bool overlap = p != q && cross( Vector3i64{ q - p }, de ) == Vector3i64{} && cross( Vector3i64{ di - p }, de ) == Vector3i64{};
        sumVec[overlap] += Vector3i64{ *x };
        ++numSum[overlap];
    }
    for ( int k = 0; k < 2; ++k )
        if ( numSum[k] > 0 )
            return Vector3i{ Vector3d( sumVec[k] ) / double( numSum[k] ) };

    // rare case when `numSum == 0` - segment is fully inside face
    return std::nullopt;
}

} //namespace MR
