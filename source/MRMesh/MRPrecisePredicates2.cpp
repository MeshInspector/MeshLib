#include "MRPrecisePredicates2.h"
#include "MRMacros.h"
#include "MRHighPrecision.h"
#include "MRFastInt.h"
#include "MRInt64Mul128.h"
#include "MRPrecisePredicates3.h"
#include "MRSparsePolynomial.h"
#include "MRVarBigInt.h"
#include "MRDivRound.h"
#include "MRBox.h"
#include <limits>
#include <optional>

namespace MR
{

namespace
{

struct PointDegree
{
    Vector2i pt;
    int d = 0; // degree of epsilon for pt.y
};

template<size_t N>
std::array<PointDegree, N> getPointDegrees( const std::array<PreciseVertCoords2, N> & vs )
{
    struct VertN
    {
        VertId v;
        int n = 0;
    };
    std::array<VertN, N> as;
    for ( int i = 0; i < N; ++i )
        as[i] = { vs[i].id, i };
    std::sort( begin( as ), end( as ), []( const auto & a, const auto & b ) { return a.v < b.v; } );

    std::array<PointDegree, N> res;
    int d = 1;
    for ( int i = 0; i < N; ++i )
    {
        assert( i == 0 || as[i-1].v < as[i].v ); // no duplicate vertices are permitted
        const auto n = as[i].n;
        res[n] = { vs[n].pt, d };
        d *= 9;
    }
    return res;
}

// 64 bits are enough to store all coefficients of one ccw-polynomial (products of two coordinate differences),
// while the products of two such polynomials are computed in 128 bits, see signOfProductsDiff<Int64Mul128> below
template<int M>
using Poly = SparsePolynomial<std::int64_t, int, M>;

template<int M>
Poly<M> ccwPoly( const PointDegree & a, const PointDegree & b, const PointDegree & c,
    int db ) // degree.x = degree.y * db
{
    // every element of the matrix with the rows (a-c), (b-c) is a polynomial: delta + eps^degP - eps^degC,
    // whose terms are stored below (skipping zero delta), the last term is always -eps^degC
    struct Element
    {
        typename Poly<M>::Term terms[3];
        int numTerms = 0;
    };
    Element m[2][2];
    const PointDegree * rows[2] = { &a, &b };
    const int w[2] = { db, 1 };
    for ( int r = 0; r < 2; ++r )
        for ( int col = 0; col < 2; ++col )
        {
            auto & e = m[r][col];
            if ( const std::int64_t delta = std::int64_t( rows[r]->pt[col] ) - c.pt[col] )
                e.terms[e.numTerms++] = { 0, delta };
            e.terms[e.numTerms++] = { w[col] * rows[r]->d, 1 };
            e.terms[e.numTerms++] = { w[col] * c.d, -1 };
        }

    // the determinant is m00*m11 - m01*m10, each product has up to 9 monomials;
    // the product of the last terms of two elements (eps^((db+1)*degC) with the sign of the permutation) is excluded, since the two of them cancel one another
    Vector<typename Poly<M>::Term> terms;
    terms.reserve( 2 * 8 );
    for ( int perm = 0; perm < 2; ++perm )
    {
        const Element & e0 = m[0][perm];
        const Element & e1 = m[1][1 - perm];
        const std::int64_t sign = perm ? -1 : 1;
        for ( int k0 = 0; k0 < e0.numTerms; ++k0 )
        {
            const int last1 = k0 + 1 == e0.numTerms ? e1.numTerms - 1 : e1.numTerms;
            for ( int k1 = 0; k1 < last1; ++k1 )
                if ( const auto deg = e0.terms[k0].first + e1.terms[k1].first; deg <= M )
                    terms.emplace_back( deg, sign * e0.terms[k0].second * e1.terms[k1].second ); // all coefficients are within 2^32 by absolute value, so the product fits in int64
        }
    }
    return Poly<M>::fromUnsortedTerms( std::move( terms ) );
}

std::int64_t area( const Vector2i & a, const Vector2i & b, const Vector2i & c )
{
    const std::int64_t xx( a.x - c.x );
    const std::int64_t xy( a.y - c.y );
    const std::int64_t yx( b.x - c.x );
    const std::int64_t yy( b.y - c.y );
    return xx * yy - xy * yx;
}

/// the order of intersections of segment s=01 with the lines of sa=23 and sb=45 given by exact coordinates,
/// or nullopt if the intersection points coincide exactly, then allAreasZero tells whether both ends of s are on the lines of sa and sb
std::optional<bool> segmentIntersectionOrderExact( const std::array<PreciseVertCoords2, 6> & vs, bool & allAreasZero )
{
    // res = ( ccw(sa,s[0])*ccw(sb,s[1])   -   ccw(sb,s[0])*ccw(sa,s[1]) ) /
    //       ( ccw(sa,s[0])-ccw(sa,s[1]) ) * ( ccw(sb,s[0])-ccw(sb,s[1]) )
    const auto areaSaOrg  = area( vs[2].pt, vs[3].pt, vs[0].pt );
    const auto areaSaDest = area( vs[2].pt, vs[3].pt, vs[1].pt );
    assert( ( areaSaOrg <= 0 && areaSaDest >= 0 ) || ( areaSaOrg >= 0 && areaSaDest <= 0 ) );

    const auto areaSbOrg  = area( vs[4].pt, vs[5].pt, vs[0].pt );
    const auto areaSbDest = area( vs[4].pt, vs[5].pt, vs[1].pt );
    assert( ( areaSbOrg <= 0 && areaSbDest >= 0 ) || ( areaSbOrg >= 0 && areaSbDest <= 0 ) );

    const auto nomSimple = Int64Mul128( areaSaOrg ) * Int64Mul128( areaSbDest ) - Int64Mul128( areaSbOrg ) * Int64Mul128( areaSaDest );
    if ( nomSimple == 0 )
    {
        allAreasZero = !areaSaOrg && !areaSaDest && !areaSbOrg && !areaSbDest;
        return {};
    }

    bool res = nomSimple > 0;
    assert( areaSaOrg || areaSaDest );
    if ( areaSaOrg < areaSaDest )
        res = !res;
    assert( areaSbOrg || areaSbDest );
    if ( areaSbOrg < areaSbDest )
        res = !res;
    return res;
}

/// the order of intersections of segment s=01 with the lines of sa=23 and sb=45 when the intersection points coincide exactly,
/// resolved by simulation-of-simplicity from the terms of nom found one by one, which is fast if the leading term is among the first ones;
/// all six points must have distinct ids; not inlined, because it would enlarge the stack frame of the calls without ties
MR_NO_INLINE bool segmentIntersectionOrderByTerms( const std::array<PreciseVertCoords2, 6> & vs )
{
    // points in the order of increasing id, that is of decreasing perturbation
    int order[6] = { 0, 1, 2, 3, 4, 5 };
    for ( int i = 1; i < 6; ++i )
        for ( int j = i; j > 0 && vs[order[j]].id < vs[order[j - 1]].id; --j )
            std::swap( order[j], order[j - 1] );

    // homogeneous coordinates, where area( a, b, c ) = mixed( a, b, c ), and its derivative by y or x of a point is the area with the point replaced by the axis
    auto point = [&]( int n ) { return Vector3i64( vs[n].pt.x, vs[n].pt.y, 1 ); };
    Vector3i64 h[6];
    for ( int n = 0; n < 6; ++n )
        h[n] = point( n );

    // nom = areaSaOrg * areaSbDest - areaSbOrg * areaSaDest is affine in every point, and the point of rank k gets eps^(9^k) in y and eps^(3*9^k) in x,
    // so the coefficient of nom at every degree of eps is nom with some points replaced by the axes: by y for digit 1 and by x for digit 2
    // of a ternary number, which grows together with the degree
    int digits[6] = {};
    for ( ;; )
    {
        int k = 0;
        for ( ; k < 6 && digits[k] == 2; ++k )
        {
            digits[k] = 0;
            h[order[k]] = point( order[k] );
        }
        if ( k == 6 )
        {
            assert( false );
            return false;
        }
        h[order[k]] = ++digits[k] == 1 ? Vector3i64( 0, 1, 0 ) : Vector3i64( 1, 0, 0 );

        const auto nom = Int64Mul128( mixed( h[2], h[3], h[0] ) ) * Int64Mul128( mixed( h[4], h[5], h[1] ) )
                       - Int64Mul128( mixed( h[4], h[5], h[0] ) ) * Int64Mul128( mixed( h[2], h[3], h[1] ) );
        if ( nom != 0 )
        {
            // the denominator is negative if s[0] is on different sides of sa and sb
            const bool sameSide = ccw( { vs[2], vs[3], vs[0] } ) == ccw( { vs[4], vs[5], vs[0] } );
            return ( nom > 0 ) == sameSide;
        }
    }
}

/// the weights of the replacements of a point in segmentIntersectionOrderByTerms: 0 - none, 1 - axis y, 2 - axis x
constexpr int cReplacementWeight[3] = { 0, 1, 3 };

/// the replacements of the three points of an area sorted by increasing id that can give a nonzero term, in the order of increasing degree,
/// that is of the weights of the replacements from the point with the largest id down: one or two points replaced by different axes
constexpr auto cAreaReplacements = []
{
    std::array<std::array<std::uint8_t, 3>, 12> res{};
    int n = 0;
    for ( int a0 = 0; a0 < 3; ++a0 )
        for ( int a1 = 0; a1 < 3; ++a1 )
            for ( int a2 = 0; a2 < 3; ++a2 )
            {
                const int num = ( a0 > 0 ) + ( a1 > 0 ) + ( a2 > 0 );
                const bool sameAxes = ( a0 && a0 == a1 ) || ( a0 && a0 == a2 ) || ( a1 && a1 == a2 );
                if ( num == 0 || num == 3 || sameAxes )
                    continue;
                res[n++] = { std::uint8_t( a0 ), std::uint8_t( a1 ), std::uint8_t( a2 ) };
            }
    auto key = [] ( const std::array<std::uint8_t, 3> & r )
    {
        return ( cReplacementWeight[r[2]] * 9 + cReplacementWeight[r[1]] ) * 9 + cReplacementWeight[r[0]];
    };
    for ( int i = 1; i < n; ++i )
        for ( int j = i; j > 0 && key( res[j] ) < key( res[j - 1] ); --j )
            std::swap( res[j], res[j - 1] );
    return res;
}();

/// the area of points pt[0..2] (the determinant of the rows ( x, y, 1 )) with the points of nonzero axis[i] replaced by those axes
/// (1 - y, 2 - x), by the Laplace expansion along the replaced rows: a difference of two coordinates or 1, with a sign
std::int64_t replacedArea( const Vector2i * const * pt, const int * axis )
{
    int parity = 0;
    int usedCol = -1; // the column x = 0 or y = 1 of a replaced row
    int u[3] = {}, nu = 0; // the rows not replaced
    for ( int i = 0; i < 3; ++i )
    {
        if ( !axis[i] )
        {
            u[nu++] = i;
            continue;
        }
        const int c = 2 - axis[i];
        parity += i + c + ( usedCol > c ); // with the inversion of the columns of two replaced rows
        usedCol = c;
    }
    assert( nu == 1 || nu == 2 );
    std::int64_t m = 1;
    if ( nu == 2 )
    {
        const int g = 1 - usedCol;
        m = std::int64_t( ( *pt[u[0]] )[g] ) - ( *pt[u[1]] )[g];
    }
#ifndef NDEBUG
    auto row = [&] ( int i ) { return axis[i] == 0 ? Vector3i64( pt[i]->x, pt[i]->y, 1 ) : Vector3i64( axis[i] == 2, axis[i] == 1, 0 ); };
    assert( ( parity & 1 ? -m : m ) == mixed( row( 0 ), row( 1 ), row( 2 ) ) );
#endif
    return parity & 1 ? -m : m;
}

/// the lowest term of a perturbed area: its degree of eps and its coefficient
struct LowestAreaTerm
{
    std::int64_t deg = 0;
    std::int64_t coeff = 0;
};

/// the lowest term of the perturbed area of points vs[p[0..2]], which is zero exactly, with the degrees of the points 9^rank[n]
LowestAreaTerm lowestAreaTerm( const std::array<PreciseVertCoords2, 6> & vs, const int * p, const int * rank )
{
    constexpr std::int64_t cPow9[6] = { 1, 9, 81, 729, 6561, 59049 };
    int sorted[3] = { 0, 1, 2 };
    for ( int i = 1; i < 3; ++i )
        for ( int j = i; j > 0 && vs[p[sorted[j]]].id < vs[p[sorted[j - 1]]].id; --j )
            std::swap( sorted[j], sorted[j - 1] );
    const Vector2i * pt[3] = { &vs[p[0]].pt, &vs[p[1]].pt, &vs[p[2]].pt };
    for ( const auto & r : cAreaReplacements )
    {
        int axis[3] = {};
        std::int64_t deg = 0;
        for ( int j = 0; j < 3; ++j )
        {
            axis[sorted[j]] = r[j];
            deg += cReplacementWeight[r[j]] * cPow9[rank[p[sorted[j]]]];
        }
        if ( const auto c = replacedArea( pt, axis ) )
            return { deg, c };
    }
    assert( false ); // two points replaced by different axes give a nonzero area
    return {};
}

/// the sign of nom = areaSaOrg * areaSbDest - areaSbOrg * areaSaDest of the perturbed points when all four exact areas are zero,
/// from the lowest terms of the areas, whose products give the lowest terms of the two products, or 0 if those cancel;
/// also returns the perturbed signs of areaSaOrg and areaSbOrg
MR_NO_INLINE int nomSignByLowestTerms( const std::array<PreciseVertCoords2, 6> & vs, bool & posSaOrg, bool & posSbOrg )
{
    // the number of points with smaller ids: the degrees 9^rank order the terms of an area and of a product of two areas
    // as in segmentIntersectionOrderByTerms, since the weights of a point in such a term stay below 9
    int rank[6];
    for ( int i = 0; i < 6; ++i )
    {
        int r = 0;
        for ( int j = 0; j < 6; ++j )
            r += vs[j].id < vs[i].id;
        rank[i] = r;
    }
    static constexpr int cAreaPts[4][3] = { { 2, 3, 0 }, { 2, 3, 1 }, { 4, 5, 0 }, { 4, 5, 1 } };
    LowestAreaTerm t[4];
    for ( int k = 0; k < 4; ++k )
        t[k] = lowestAreaTerm( vs, cAreaPts[k], rank );
    posSaOrg = t[0].coeff > 0;
    posSbOrg = t[2].coeff > 0;
    const std::int64_t degP = t[0].deg + t[3].deg, degQ = t[2].deg + t[1].deg;
    if ( degP != degQ )
    {
        const bool pos = degP < degQ ? ( t[0].coeff > 0 ) == ( t[3].coeff > 0 ) : ( t[2].coeff > 0 ) != ( t[1].coeff > 0 );
        return pos ? 1 : -1;
    }
    const auto diff = Int64Mul128( t[0].coeff ) * Int64Mul128( t[3].coeff ) - Int64Mul128( t[2].coeff ) * Int64Mul128( t[1].coeff );
    return diff > 0 ? 1 : diff < 0 ? -1 : 0;
}

/// the order of intersections of segment s=01 with the lines of sa=23 and sb=45 when the intersection points coincide exactly,
/// resolved by simulation-of-simplicity from the polynomials of the perturbed areas;
/// the caller must have checked that neither segment is on one side of the other's line, which is only needed if all four exact areas are zero
bool segmentIntersectionOrderByPolynomials( const std::array<PreciseVertCoords2, 6> & vs )
{
    const auto ds = getPointDegrees( vs );

    // 984 was found by an exhaustive search over all inputs with the points on 3x3 grid and all orders of ids;
    // if it is not enough then we will get assert violation on nomSign below, and increase the value
    constexpr int MaxD = 984;
    const auto polySaOrg  = ccwPoly<MaxD>( ds[2], ds[3], ds[0], 3 );
    const auto polySaDest = ccwPoly<MaxD>( ds[2], ds[3], ds[1], 3 );
    assert( !polySaOrg.empty() || !polySaDest.empty() );
    assert( polySaOrg.empty() || polySaDest.empty() || polySaOrg.isPositive() != polySaDest.isPositive() );
    const bool posSaOrg = polySaOrg.empty() ? !polySaDest.isPositive() : polySaOrg.isPositive();

    const auto polySbOrg  = ccwPoly<MaxD>( ds[4], ds[5], ds[0], 3 );
    const auto polySbDest = ccwPoly<MaxD>( ds[4], ds[5], ds[1], 3 );
    assert( !polySbOrg.empty() || !polySbDest.empty() );
    assert( polySbOrg.empty() || polySbDest.empty() || polySbOrg.isPositive() != polySbDest.isPositive() );
    const bool posSbOrg = polySbOrg.empty() ? !polySbDest.isPositive() : polySbOrg.isPositive();

    // the sign of the leading term of nom = polySaOrg * polySbDest - polySbOrg * polySaDest, whose zero-degree coefficient is nomSimple == 0
    const int nomSign = signOfProductsDiff<Int64Mul128>( polySaOrg, polySbDest, polySbOrg, polySaDest );
    assert( nomSign != 0 );
    bool res = nomSign > 0;
    if ( posSaOrg != posSbOrg ) // denominator is negative
        res = !res;
    return res;
}

} // anonymous namespace

// see https://arxiv.org/pdf/math/9410209 Table 4-i:
// a=(pi_i,1, pi_i,2)
// b=(pi_j,1, pi_j,2)
namespace
{

/// ccw( a, b ) for the points 0, a, b known to be on the same line, resolved by simulation-of-simplicity
bool ccwDegenerate( const Vector2i & a, const Vector2i & b )
{
    assert( cross( Vector2i64{ a }, Vector2i64{ b } ) == 0 );

    // permute points:
    // da.y >> da.x >> db.y >> db.x > 0

    // the dominant permutation da.y > 0
    if ( b.x )
        return b.x < 0;
    // permutation da.y cannot resolve the degeneration, because
    // 1) b = 0 or
    // 2) points 0, a, b are on the line x = 0

    // next permutation da.x > 0
    if ( b.y )
        return b.y > 0;
    // permutation da.x cannot resolve the degeneration, because b = 0

    // next permutation db.y > 0
    if ( a.x )
        return a.x > 0;
    // permutation db.y cannot resolve the degeneration, because b = 0 and a.x = 0

    // a = ( da.x, a.y + da.y ) ~ ( +0, a.y )
    // b = (    0,       db.y ) ~ (  0, 1 )
    // the smallest permutation db.x does not change anything here, and
    // the rotation from a to b is always ccw independently on a.y sign
    return true;
}

} // anonymous namespace

bool ccw( const Vector2i & a, const Vector2i & b )
{
    if ( auto v = cross( Vector2i64{ a }, Vector2i64{ b } ) )
        return v > 0; // points are in general position
    return ccwDegenerate( a, b );
}

bool smaller2( const std::array<PreciseVertCoords2, 4> & vs )
{
    if ( auto d = area( vs[0].pt, vs[1].pt, vs[2].pt ) - area( vs[0].pt, vs[1].pt, vs[3].pt ) )
        return d < 0;

    // areas are equal, apply simulation-of-simplicity
    const auto ds = getPointDegrees( vs );

    // 84 was found experimentally to be enough for all cases with 4 points having equal coordinates (but different ids);
    // if it is not enough then we will get assert violation inside poly.isPositive(), and increase the value
    constexpr int MaxD = 84;
    auto poly = ccwPoly<MaxD>( ds[0], ds[1], ds[2], 3 );
        poly -= ccwPoly<MaxD>( ds[0], ds[1], ds[3], 3 );

    return !poly.isPositive();
}

namespace
{

/// the point lifted on the paraboloid z = x^2 + y^2, where the in-circle predicate becomes the orientation of the lifted points
Vector3i64 lift( const Vector2i & p )
{
    return { p.x, p.y, sqr( std::int64_t( p.x ) ) + sqr( std::int64_t( p.y ) ) };
}

/// the exact orientation determinant of three lifted differences; with all differences within +-0.99*2^31 as getToIntConverter
/// guarantees, its magnitude is at most 8 * (0.99*2^31)^4 = 0.9606 * 2^127 < 2^127 (attained at the corners), so it fits in 128 bits only thanks to the 0.99;
/// it is computed on the transposed matrix, as the dot product of the lifted column with the cross product of the x- and y-columns:
/// every lifted coordinate and every component of that cross product is within 2 * (0.99*2^31)^2 = 0.9801 * 2^63 by magnitude, so it is exact in 64 bits,
/// each of the three terms is a single widening product within 0.9606 * 2^126, and the sum of the first two is within 0.9606 * 2^127
FastInt128 orientParaboloid3dExact( const Vector3i64 & a, const Vector3i64 & b, const Vector3i64 & c )
{
    const Vector3i64 x{ a.x, b.x, c.x }, y{ a.y, b.y, c.y }, z{ a.z, b.z, c.z };
    return dot( Vector3i64mul{ z }, Vector3i64mul{ cross( x, y ) } );
}

/// orientation of the lifted points 0, a, b, c known to be exactly coplanar (the original four points are cocircular), resolved by simulation-of-simplicity
bool orientParaboloid3dDegenerate( const Vector3i64 & a, const Vector3i64 & b, const Vector3i64 & c )
{
    assert( orientParaboloid3dExact( a, b, c ) == 0 );

    // e**1
    const auto bxy_cxy = cross( Vector2i64{ b.x, b.y }, Vector2i64{ c.x, c.y } );
    if ( auto v = -cross( Vector2i64mul{ b.x, b.z }, Vector2i64mul{ c.x, c.z } ) + Int64Mul128( 2 * a.y ) * Int64Mul128( bxy_cxy ) )
        return v > 0;

    // e**2
    if ( auto v = bxy_cxy )
        return v > 0;

    // e**3
    assert( bxy_cxy == 0 );
    if ( auto v = cross( Vector2i64mul{ b.y, b.z }, Vector2i64mul{ c.y, c.z } ) ) // + 2 * a.x * bxy_cxy;
        return v > 0;

    // e**6 same as e**2

    // e**9
    const auto axy_cxy = cross( Vector2i64{ a.x, a.y }, Vector2i64{ c.x, c.y } );
    if ( auto v = cross( Vector2i64mul{ a.x, a.z }, Vector2i64mul{ c.x, c.z } ) - Int64Mul128( 2 * b.y ) * Int64Mul128( axy_cxy ) )
        return v > 0;

    // e**10
    if ( auto v = c.x * ( b.y - a.y ) )
        return v > 0;

    // e**11
    if ( auto v = -c.x )
        return v > 0;

    // e**12: -2*a.x*c.x - 2*b.y*c.y + c.z
    assert( c.x == 0 );
    if ( auto v = - 2 * b.y * c.y + c.z )
        return v > 0;

    // e**18 and e**21 are zero, because the zeros above already give c = 0
    assert( c.x == 0 && c.y == 0 && c.z == 0 );

    // e**81
    if ( auto v = Int64Mul128( b.x ) * Int64Mul128( a.z ) - Int64Mul128( a.x ) * Int64Mul128( b.z ) )
        return v > 0;

    // e**82
    if ( auto v = a.y * b.x )
        return v > 0;

    // e**83
    if ( auto v = b.x )
        return v > 0;

    // e**84
    if ( auto v = -b.z )
        return v > 0; // can only be false, since b.z >= 0
    assert( b.x == 0 && b.y == 0 && b.z == 0 );

    // e**99
    if ( auto v = -a.x )
        return v > 0;

    // e**102
    return false;
}

} // anonymous namespace

bool orientParaboloid3d( const Vector2i & a0, const Vector2i & b0, const Vector2i & c0 )
{
    const auto a = lift( a0 ), b = lift( b0 ), c = lift( c0 );
    if ( auto v = orientParaboloid3dExact( a, b, c ) )
        return v > 0;
    return orientParaboloid3dDegenerate( a, b, c );
}

bool orientParaboloid3d( const PreciseVertCoords2* vs )
{
    // the exact answer first, the perturbation of the points is necessary only if all four points are exactly cocircular
    if ( auto v = orientParaboloid3dExact( lift( vs[0].pt - vs[3].pt ), lift( vs[1].pt - vs[3].pt ), lift( vs[2].pt - vs[3].pt ) ) )
        return v > 0;

    bool odd = false;
    std::array<int, 4> order = { 0, 1, 2, 3 };

    for ( int i = 0; i < 3; ++i )
    {
        for ( int j = i + 1; j < 4; ++j )
        {
            assert( vs[order[i]].id != vs[order[j]].id );
            if ( vs[order[i]].id > vs[order[j]].id )
            {
                odd = !odd;
                std::swap( order[i], order[j] );
            }
        }
    }

    const auto & d = vs[order[3]].pt;
    return odd != orientParaboloid3dDegenerate( lift( vs[order[0]].pt - d ), lift( vs[order[1]].pt - d ), lift( vs[order[2]].pt - d ) );
}

bool ccw( const std::array<PreciseVertCoords2, 3> & vs )
{
    return ccw( vs.data() );
}

bool ccw( const PreciseVertCoords2* vs )
{
    // the exact answer first, the perturbation of the points is necessary only if all three points are exactly collinear
    if ( const auto a = area( vs[0].pt, vs[1].pt, vs[2].pt ); a != 0 )
        return a > 0;

    bool odd = false;
    std::array<int, 3> order = {0, 1, 2};

    for ( int i = 0; i < 2; ++i )
    {
        for ( int j = i + 1; j < 3; ++j )
        {
            assert( vs[order[i]].id != vs[order[j]].id );
            if ( vs[order[i]].id > vs[order[j]].id )
            {
                odd = !odd;
                std::swap( order[i], order[j] );
            }
        }
    }

    return odd != ccwDegenerate( vs[order[0]].pt - vs[order[2]].pt, vs[order[1]].pt - vs[order[2]].pt );
}

bool inCircle( const std::array<PreciseVertCoords2, 4>& vs )
{
    return inCircle( vs.data() );
}

bool inCircle( const PreciseVertCoords2* vs )
{
    // orientParaboloid3d and not ordinary orient3d as in SoS article, since additional coordinate x*x+y*y is not independent from x and y
    return ccw( vs ) == orientParaboloid3d( vs );
}

SegmentSegmentIntersectResult doSegmentSegmentIntersect( const std::array<PreciseVertCoords2, 4> & vs )
{
    SegmentSegmentIntersectResult res;
    constexpr int a = 0;
    constexpr int b = 1;
    constexpr int c = 2;
    constexpr int d = 3;

    auto ccw = [&]( int p, int q, int r )
    {
        return MR::ccw( { vs[p], vs[q], vs[r] } );
    };

    const auto abc = ccw( a, b, c );
    res.cIsLeftFromAB = abc;
    const auto abd = ccw( a, b, d );
    if ( abc == abd )
        return res; // segment CD is located at one side of the line AB

    const auto cda = ccw( c, d, a );
    const auto cdb = ccw( c, d, b );
    if ( cda == cdb )
        return res; // segment AB is located at one side of the line CD

    res.doIntersect = true;
    return res;
}

bool segmentIntersectionOrder( const std::array<PreciseVertCoords2, 6> & vs )
{
    // s=01, sa=23, sb=45
    assert( doSegmentSegmentIntersect( { vs[0], vs[1], vs[2], vs[3] } ) );
    assert( doSegmentSegmentIntersect( { vs[0], vs[1], vs[4], vs[5] } ) );

    bool allAreasZero = false;
    if ( auto res = segmentIntersectionOrderExact( vs, allAreasZero ) )
        return *res;

    // the intersection points coincide exactly, and the perturbation of the points decides;
    // if sa and sb have a shared point
    PreciseVertCoords2 sharedPoint;
    for ( auto va : { vs[2], vs[3] } )
        for ( auto vb : { vs[4], vs[5] } )
            if ( va.id == vb.id )
            {
                assert( va.pt == vb.pt );
                sharedPoint = va;
                goto exitLoop;
            }
    exitLoop:

    if ( sharedPoint.id )
    {
        // segments sa and sb have one shared point
        auto secondPointB = ( sharedPoint.id == vs[4].id ) ? vs[5] : vs[4];
        assert( secondPointB.id != vs[2].id && secondPointB.id != vs[3].id ); // the case when both segments share all 2 points is not valid
        return ccw( { vs[2], vs[3], secondPointB } ) == ccw( { vs[2], vs[3], vs[1] } );
    }

    // every term of nom with one moved point has an exact area as a factor, so the first terms decide only if an area is not zero
    if ( !allAreasZero )
        return segmentIntersectionOrderByTerms( vs );

    // both ends of s are on the lines of sa and sb
    const bool a1 = ccw( { vs[4], vs[5], vs[2] } );
    if ( a1 == ccw( { vs[4], vs[5], vs[3] } ) )
    {
        // all a-points are on one side of sb
        return a1 == ccw( { vs[4], vs[5], vs[0] } );
    }

    const bool b1 = ccw( { vs[2], vs[3], vs[4] } );
    if ( b1 == ccw( { vs[2], vs[3], vs[5] } ) )
    {
        // all b-points are on one side of sa
        return b1 == ccw( { vs[2], vs[3], vs[1] } );
    }

    // segments sa and sb intersect one another: mostly the lowest terms of the areas decide
    bool posSaOrg = false, posSbOrg = false;
    if ( const int nomSign = nomSignByLowestTerms( vs, posSaOrg, posSbOrg ) )
        return ( nomSign > 0 ) == ( posSaOrg == posSbOrg ); // the denominator is negative if s[0] is on different sides of sa and sb
    return segmentIntersectionOrderByPolynomials( vs );
}

namespace
{

/// whether point p is on segment uv: a vertex at its end, or a crossing of it
bool isOnSegment( const PreciseSweepPoint2 & p, VertId u, VertId v )
{
    if ( !p.isCrossing() )
        return p.vs[0].id == u || p.vs[0].id == v;
    auto isSegment = [&] ( int i ) { return ( p.vs[i].id == u && p.vs[i + 1].id == v ) || ( p.vs[i].id == v && p.vs[i + 1].id == u ); };
    return isSegment( 0 ) || isSegment( 2 );
}

/// homogeneous coordinates ( x * w, y * w, w ) of a point: w = 1 for a vertex;
/// the crossing of segments ab and cd has ( abd * c - abc * d, abd - abc ) with the signed areas abc = area( a, b, c ) and abd = area( a, b, d )
template <typename T>
struct Homogeneous
{
    T x, y, w;
};

/// the exact coordinates; with all coordinates within +-0.99*2^30 as getToIntConverter guarantees, |area| < 2^63, so |x|, |y| < 2^94 and |w| < 2^64
Homogeneous<FastInt128> exactCoords( const PreciseSweepPoint2 & p )
{
    if ( !p.isCrossing() )
        return { FastInt128( p.vs[0].pt.x ), FastInt128( p.vs[0].pt.y ), FastInt128( 1 ) };
    const auto abc = area( p.vs[0].pt, p.vs[1].pt, p.vs[2].pt );
    const auto abd = area( p.vs[0].pt, p.vs[1].pt, p.vs[3].pt );
    return {
        Int64Mul128( abd ) * Int64Mul128( p.vs[2].pt.x ) - Int64Mul128( abc ) * Int64Mul128( p.vs[3].pt.x ),
        Int64Mul128( abd ) * Int64Mul128( p.vs[2].pt.y ) - Int64Mul128( abc ) * Int64Mul128( p.vs[3].pt.y ),
        FastInt128( abd ) - FastInt128( abc ) };
}

/// whether vertex a has smaller x than vertex b
bool vertSmallerX( const PreciseVertCoords2 & a, const PreciseVertCoords2 & b )
{
    return smaller( { a.id, a.pt.x }, { b.id, b.pt.x } );
}

/// if x is a crossing and q another point on one of its segments uv, whether x has smaller x than q, by input points as x is strictly inside uv:
/// than an end of uv iff the other end has; than a crossing on uv iff x comes first from u to v and u has smaller x than v, or neither
std::optional<bool> smallerXOnSegment( const PreciseSweepPoint2 & x, const PreciseSweepPoint2 & q )
{
    if ( !x.isCrossing() )
        return {};
    for ( int s : { 0, 2 } )
    {
        const auto & u = x.vs[s], & v = x.vs[s + 1];
        if ( !q.isCrossing() )
        {
            if ( q.vs[0].id == u.id || q.vs[0].id == v.id )
                return q.vs[0].id == u.id ? vertSmallerX( v, u ) : vertSmallerX( u, v );
            continue;
        }
        for ( int t : { 0, 2 } )
            if ( ( q.vs[t].id == u.id && q.vs[t + 1].id == v.id ) || ( q.vs[t].id == v.id && q.vs[t + 1].id == u.id ) )
                return segmentIntersectionOrder( { u, v, x.vs[2 - s], x.vs[3 - s], q.vs[2 - t], q.vs[3 - t] } ) == vertSmallerX( u, v );
    }
    return {};
}

/// the derivatives of x and w of exactCoords( p ) as the point with the given id moves along axis, zero if p does not have it
std::pair<FastInt128, std::int64_t> exactCoordsDerivative( const PreciseSweepPoint2 & p, VertId id, int axis )
{
    if ( !p.isCrossing() )
        return { FastInt128( p.vs[0].id == id && axis == 0 ? 1 : 0 ), 0 };
    // area( a, b, q ) changes by cross( e, next - prev ) in the cyclic order a, b, q as one of them moves by e
    auto dArea = [&] ( int q ) -> std::int64_t
    {
        const int i = p.vs[0].id == id ? 0 : p.vs[1].id == id ? 1 : p.vs[q].id == id ? 2 : -1;
        if ( i < 0 )
            return 0;
        const Vector2i64 a( p.vs[0].pt ), b( p.vs[1].pt ), c( p.vs[q].pt );
        const auto d = i == 0 ? b - c : i == 1 ? c - a : a - b;
        return axis == 0 ? d.y : -d.x;
    };
    const auto abc = area( p.vs[0].pt, p.vs[1].pt, p.vs[2].pt ), abd = area( p.vs[0].pt, p.vs[1].pt, p.vs[3].pt );
    const auto dAbc = dArea( 2 ), dAbd = dArea( 3 );
    // x = abd * c.x - abc * d.x
    auto dx = Int64Mul128( dAbd ) * Int64Mul128( p.vs[2].pt.x ) - Int64Mul128( dAbc ) * Int64Mul128( p.vs[3].pt.x );
    if ( axis == 0 && p.vs[2].id == id )
        dx += FastInt128( abd );
    if ( axis == 0 && p.vs[3].id == id )
        dx -= FastInt128( abc );
    return { dx, dAbd - dAbc };
}

/// the point with the k-th smallest id among the points of a predicate moves by eps^(4*16^k) along x and eps^(16^k) along y: this orders
/// monomials with a point in up to the third power, as here, lexicographically, as ccw's 3*9^k and 9^k do up to the second; degrees < 2^48
constexpr std::int64_t MaxPerturbationDeg = std::int64_t( 1 ) << 50;
using PerturbedPoly = SparsePolynomial<VarBigInt, std::int64_t, MaxPerturbationDeg>;

class PerturbedCoords
{
public:
    explicit PerturbedCoords( std::initializer_list<const PreciseSweepPoint2 *> ps )
    {
        ids_.fill( VertId( std::numeric_limits<int>::max() ) ); // after every id once sorted, and sorting all keeps GCC's bounds check quiet
        auto end = ids_.begin();
        for ( const auto * p : ps )
            for ( int i = 0; i < ( p->isCrossing() ? 4 : 1 ); ++i )
                if ( std::find( ids_.begin(), end, p->vs[i].id ) == end )
                    *end++ = p->vs[i].id;
        std::sort( ids_.begin(), ids_.end() );
    }

    /// y is left zero unless withY, since smallerX does not need it
    Homogeneous<PerturbedPoly> operator()( const PreciseSweepPoint2 & p, bool withY = true ) const
    {
        std::array<Vector2i64, 4> deg; // the degrees of the perturbation of the points along x and y
        for ( int i = 0; i < ( p.isCrossing() ? 4 : 1 ); ++i )
        {
            deg[i] = { 4, 1 };
            for ( int k = 0; ids_[k] != p.vs[i].id; ++k )
                deg[i] *= std::int64_t( 16 );
        }
        if ( !p.isCrossing() )
            return { PerturbedPoly( p.vs[0].pt.x, deg[0].x, 1 ), PerturbedPoly( p.vs[0].pt.y, deg[0].y, 1 ),
                PerturbedPoly( Vector<PerturbedPoly::Term>{ { 0, VarBigInt( std::int64_t( 1 ) ) } } ) };

        // the terms of area( a, b, q ) as all three points move by e: the exact area, the derivatives cross( e, next - prev ) in the cyclic order a, b, q,
        // and cross( e_m, e_n ) for every two points m, n in that order; built directly, since generic products of polynomials take most of the time
        constexpr int numAreaTerms = 13;
        auto area = [&] ( int q )
        {
            const int is[3] = { 0, 1, q };
            const Vector2i64 a( p.vs[0].pt ), b( p.vs[1].pt ), c( p.vs[q].pt );
            const Vector2i64 d[3] = { b - c, c - a, a - b };
            std::array<std::pair<std::int64_t, std::int64_t>, numAreaTerms> res;
            res[0] = { 0, cross( a - c, b - c ) };
            for ( int k = 0; k < 3; ++k )
            {
                const auto & m = deg[is[k]], & n = deg[is[( k + 1 ) % 3]];
                res[1 + 4 * k] = { m.x, d[k].y };
                res[2 + 4 * k] = { m.y, -d[k].x };
                res[3 + 4 * k] = { m.x + n.y, 1 };
                res[4 + 4 * k] = { m.y + n.x, -1 };
            }
            return res;
        };
        const auto abc = area( 2 ), abd = area( 3 );

        // the polynomial of the given terms, sorted and merged in fixed-width integers before they become big ones
        using RawTerm = std::pair<std::int64_t, FastInt128>;
        auto poly = [] ( RawTerm * begin, RawTerm * end )
        {
            std::sort( begin, end, [] ( const RawTerm & x, const RawTerm & y ) { return x.first < y.first; } );
            Vector<PerturbedPoly::Term> terms;
            terms.reserve( end - begin );
            for ( auto it = begin; it != end; )
            {
                const auto d = it->first;
                auto v = it->second;
                while ( ++it != end && it->first == d )
                    v += it->second;
                if ( v != 0 )
                    terms.emplace_back( d, VarBigInt( v ) );
            }
            return PerturbedPoly( std::move( terms ) );
        };
        // abd * ( c + e_c ) - abc * ( d + e_d ) along the axis
        auto coord = [&] ( int axis )
        {
            std::array<RawTerm, 4 * numAreaTerms> terms;
            int n = 0;
            for ( const auto & [s, i] : { std::pair{ 1, 2 }, std::pair{ -1, 3 } } )
                for ( const auto & [dg, v] : s > 0 ? abd : abc )
                {
                    terms[n++] = { dg, Int64Mul128( s * v ) * Int64Mul128( p.vs[i].pt[axis] ) };
                    terms[n++] = { dg + deg[i][axis], FastInt128( s * v ) };
                }
            return poly( terms.data(), terms.data() + n );
        };
        std::array<RawTerm, 2 * numAreaTerms> w;
        for ( int k = 0; k < numAreaTerms; ++k )
        {
            w[2 * k] = { abd[k].first, FastInt128( abd[k].second ) };
            w[2 * k + 1] = { abc[k].first, FastInt128( -abc[k].second ) };
        }
        return { coord( 0 ), withY ? coord( 1 ) : PerturbedPoly(), poly( w.data(), w.data() + w.size() ) };
    }

private:
    std::array<VertId, 12> ids_;
};

/// the sign of the lowest term of the sum of the given products, which must not be zero
int perturbedSign( std::initializer_list<SignedProduct<PerturbedPoly, PerturbedPoly>> products )
{
    const int s = lowestTermOfSumOfProducts<VarBigInt>( std::data( products ), int( products.size() ) ).second;
    assert( s != 0 );
    return s;
}

/// x of a point as the exact x0 plus the lowest term sign * eps^deg of its perturbation by PerturbedCoords
struct PerturbedX
{
    Homogeneous<FastInt128> x0;
    std::int64_t deg = 0;
    int sign = 0;
};

/// x of a vertex, or of a crossing of two segments on one line (w = 0), given the rank of every id among the ids of the predicate;
/// nullopt for other crossings, and for a line that is vertical or where the crossing is at an end of both segments
template <typename RankOf>
std::optional<PerturbedX> perturbedX( const PreciseSweepPoint2 & p, const Homogeneous<FastInt128> & e, const RankOf & rankOf )
{
    auto pow16 = [] ( int k ) { return std::int64_t( 1 ) << ( 4 * k ); };
    if ( !p.isCrossing() )
        return PerturbedX{ e, 4 * pow16( rankOf( p.vs[0].id ) ), 1 };
    if ( e.w != 0 )
        return {};
    // the crossing is next to the far end b of segment ab with the smallest id a (see findSegmentSegmentIntersectionPrecise), strictly inside the
    // other segment cd; x - b.x ~ t * ( a.x - b.x ), where t ~ -k * eps_n.y / eps_a.y with n the smallest id of b, c, d and k = 1 for b,
    // k = ( b - c ) / ( d - c ) - 1 < 0 for c and k = -( b - c ) / ( d - c ) < 0 for d along the line, as the y perturbations lead on a non-vertical line
    int m = 0;
    for ( int i = 1; i < 4; ++i )
        if ( p.vs[i].id < p.vs[m].id )
            m = i;
    const auto & a = p.vs[m], & b = p.vs[m ^ 1], & c = p.vs[m < 2 ? 2 : 0], & d = p.vs[m < 2 ? 3 : 1];
    if ( a.pt.x == b.pt.x || b.pt.x <= std::min( c.pt.x, d.pt.x ) || b.pt.x >= std::max( c.pt.x, d.pt.x ) )
        return {};
    const VertId n = std::min( { b.id, c.id, d.id } );
    return PerturbedX{ { FastInt128( b.pt.x ), FastInt128( b.pt.y ), FastInt128( 1 ) }, pow16( rankOf( n ) ) - pow16( rankOf( a.id ) ),
        ( n == b.id ) == ( a.pt.x < b.pt.x ) ? 1 : -1 };
}

} // anonymous namespace

bool smallerX( const PreciseSweepPoint2 & l, const PreciseSweepPoint2 & r )
{
    assert( !l.isCrossing() || doSegmentSegmentIntersect( l.vs ) );
    assert( !r.isCrossing() || doSegmentSegmentIntersect( r.vs ) );

    if ( !l.isCrossing() && !r.isCrossing() )
        return vertSmallerX( l.vs[0], r.vs[0] );

    // sign( l.x - r.x ) = sign( xl * wr - xr * wl ) * sign( wl ) * sign( wr ), where |xl * wr - xr * wl| < 2^159;
    // it is zero if the x-coordinates are equal or w = 0 (four points of a crossing on one line), then the perturbation decides
    const auto el = exactCoords( l ), er = exactCoords( r );
    auto mul = [] ( const FastInt128 & a, const FastInt128 & b ) { return Int128Mul256( a ) * Int128Mul256( b ); };
    if ( const int s = ( mul( el.x, er.w ) - mul( er.x, el.w ) ).sign() )
        return ( s < 0 ) == ( ( el.w < 0 ) == ( er.w < 0 ) );

    if ( const auto res = smallerXOnSegment( l, r ) )
        return *res;
    if ( const auto res = smallerXOnSegment( r, l ) )
        return !*res;

    // a crossing of two segments on one line (w = 0) next to a vertex or another such crossing: the lowest terms of their x decide
    if ( el.w == 0 || er.w == 0 )
    {
        std::array<VertId, 8> ids;
        ids.fill( VertId( std::numeric_limits<int>::max() ) ); // after every id once sorted, and sorting all keeps GCC's bounds check quiet
        int numIds = 0;
        for ( const auto * p : { &l, &r } )
            for ( int i = 0; i < ( p->isCrossing() ? 4 : 1 ); ++i )
                ids[numIds++] = p->vs[i].id;
        std::sort( ids.begin(), ids.end() );
        const auto idsEnd = std::unique( ids.begin(), ids.end() );
        auto rankOf = [&] ( VertId id ) { return int( std::lower_bound( ids.begin(), idsEnd, id ) - ids.begin() ); };
        const auto pl = perturbedX( l, el, rankOf ), pr = perturbedX( r, er, rankOf );
        if ( pl && pr )
        {
            if ( const int s = ( mul( pl->x0.x, pr->x0.w ) - mul( pr->x0.x, pl->x0.w ) ).sign() )
                return s < 0;
            if ( pl->deg != pr->deg ) // equal only for two crossings with the same two smallest ids
                return pl->deg < pr->deg ? pl->sign < 0 : pr->sign > 0;
        }
    }

    // the lowest terms of the perturbation are those of the point with the smallest id: in y, then in y^2 if it is in both l and r, then in x;
    // with w = 0 the perturbation decides the sign of w too
    if ( el.w != 0 && er.w != 0 )
    {
        auto has = [] ( const PreciseSweepPoint2 & p, VertId id ) { return p.vs[0].id == id || ( p.isCrossing() && ( p.vs[1].id == id || p.vs[2].id == id || p.vs[3].id == id ) ); };
        VertId first = l.vs[0].id;
        for ( const auto * p : { &l, &r } )
            for ( int i = 0; i < ( p->isCrossing() ? 4 : 1 ); ++i )
                first = std::min( first, p->vs[i].id );
        const bool inBoth = has( l, first ) && has( r, first );
        for ( int axis : { 1, 0 } )
        {
            const auto [dlx, dlw] = exactCoordsDerivative( l, first, axis );
            const auto [drx, drw] = exactCoordsDerivative( r, first, axis );
            if ( const int s = ( mul( dlx, er.w ) + mul( el.x, FastInt128( drw ) ) - mul( drx, el.w ) - mul( er.x, FastInt128( dlw ) ) ).sign() )
                return ( s < 0 ) == ( ( el.w < 0 ) == ( er.w < 0 ) );
            if ( inBoth ) // the term in y^2 comes before that in x
                break;
        }
    }

    const PerturbedCoords perturbed{ &l, &r };
    const auto pl = perturbed( l, false ), pr = perturbed( r, false );
    return ( perturbedSign( { { &pl.x, &pr.w, false }, { &pr.x, &pl.w, true } } ) < 0 ) == ( pl.w.isPositive() == pr.w.isPositive() );
}

bool ccwWithCrossings( const PreciseSweepPoint2 & a, const PreciseSweepPoint2 & b, const PreciseSweepPoint2 & c )
{
    if ( !a.isCrossing() && !b.isCrossing() && !c.isCrossing() )
        return ccw( { a.vs[0], b.vs[0], c.vs[0] } );

    // a crossing x and another point q on one of its segments uv decide by input points, as x is strictly inside uv
    const PreciseSweepPoint2 * ps[3] = { &a, &b, &c };
    for ( int r = 0; r < 3; ++r )
    {
        const auto & x = *ps[r], & y = *ps[( r + 1 ) % 3], & z = *ps[( r + 2 ) % 3]; // ccw( x, y, z ) = ccw( a, b, c )
        if ( !x.isCrossing() )
            continue;
        for ( int s : { 0, 2 } )
        {
            const PreciseSweepPoint2 u{ { x.vs[s] } }, v{ { x.vs[s + 1] } };
            const bool yOn = isOnSegment( y, u.vs[0].id, v.vs[0].id ), zOn = isOnSegment( z, u.vs[0].id, v.vs[0].id );
            if ( yOn && zOn ) // three points on one segment stay on one line after the perturbation, so they bulge to the left along the sweep
                return int( smallerX( x, y ) ) + int( smallerX( y, z ) ) + int( smallerX( z, x ) ) == 1;
            if ( !yOn && !zOn )
                continue;
            const auto & q = yOn ? y : z, & o = yOn ? z : y; // ccw( x, y, z ) = ( ccw( x, q, o ) == yOn )
            const bool res = q.isCrossing()
                // x and q on uv: line xq is uv, directed alike if x comes before q from u to v
                ? ccwWithCrossings( u, v, o ) == ( smallerX( x, q ) == smallerX( u, v ) )
                // q is an end of uv, and the other end is on the ray from q through x
                : ccwWithCrossings( q.vs[0].id == u.vs[0].id ? v : u, q, o );
            return res == yOn;
        }
    }

    // no two points on one segment: the sign of the determinant of the homogeneous coordinates times the signs of w,
    // a sum of three terms x * ( y * w - y * w ) below 2^94 * 2^159 each
    const auto ea = exactCoords( a ), eb = exactCoords( b ), ec = exactCoords( c );
    auto minor = [] ( const Homogeneous<FastInt128> & p, const Homogeneous<FastInt128> & q ) { return Int128Mul256( p.y ) * Int128Mul256( q.w ) - Int128Mul256( q.y ) * Int128Mul256( p.w ); };
    const auto det = minor( eb, ec ) * ea.x + minor( ec, ea ) * eb.x + minor( ea, eb ) * ec.x;
    const bool positiveW = ( ea.w < 0 ) != ( ( eb.w < 0 ) == ( ec.w < 0 ) );
    if ( const int s = det.sign() )
        return ( s > 0 ) == positiveW;

    const PerturbedCoords perturbed{ &a, &b, &c };
    const auto pa = perturbed( a ), pb = perturbed( b ), pc = perturbed( c );
    auto perturbedMinor = [] ( const Homogeneous<PerturbedPoly> & p, const Homogeneous<PerturbedPoly> & q ) { return p.y * q.w - q.y * p.w; };
    const auto mbc = perturbedMinor( pb, pc ), mca = perturbedMinor( pc, pa ), mab = perturbedMinor( pa, pb );
    const bool positivePerturbedW = pa.w.isPositive() == ( pb.w.isPositive() == pc.w.isPositive() );
    return ( perturbedSign( { { &pa.x, &mbc, false }, { &pb.x, &mca, false }, { &pc.x, &mab, false } } ) > 0 ) == positivePerturbedW;
}

// intersection of segments (a,b) and (c,d) from the doubled areas abc = |area(a,b,c)| and
// abd = |area(a,b,d)|, which must not be both zero
static Vector2i intersectionByAreas( const Vector2i& ci, const Vector2i& di, std::int64_t abc, std::int64_t abd )
{
    return Vector2i( divRound( FastInt128( abc ) * Vector2i128fast( di ) + FastInt128( abd ) * Vector2i128fast( ci ), FastInt128( abc + abd ) ) );
}

Vector2i findSegmentSegmentIntersectionPrecise(
    const Vector2i& ai, const Vector2i& bi, const Vector2i& ci, const Vector2i& di )
{
    auto abc = cross( Vector2i64( ai - ci ), Vector2i64( bi - ci ) );
    if ( abc < 0 )
        abc = -abc;
    auto abd = cross( Vector2i64( ai - di ), Vector2i64( bi - di ) );
    if ( abd < 0 )
        abd = -abd;
    if ( abc + abd != 0 )
        return intersectionByAreas( ci, di, abc, abd );

    Box2i ab, cd;
    ab.include( ai ); ab.include( bi );
    cd.include( ci ); cd.include( di );
    ab.intersect( cd );
    return Vector2i( divRound( Vector2i64( ab.min ) + Vector2i64( ab.max ), std::int64_t( 2 ) ) );
}

Vector2i findSegmentSegmentIntersectionPrecise( const std::array<PreciseVertCoords2, 4> & vs )
{
    const auto& ai = vs[0].pt;
    const auto& bi = vs[1].pt;
    const auto& ci = vs[2].pt;
    const auto& di = vs[3].pt;
    auto abc = cross( Vector2i64( ai - ci ), Vector2i64( bi - ci ) );
    if ( abc < 0 )
        abc = -abc;
    auto abd = cross( Vector2i64( ai - di ), Vector2i64( bi - di ) );
    if ( abd < 0 )
        abd = -abd;
    if ( abc + abd != 0 )
        return intersectionByAreas( ci, di, abc, abd );

    // all four points lie on one line: simulation-of-simplicity lifts every point off the line
    // by an amount steeply decreasing with the vertex id, so the two perturbed segments cross
    // right next to the far end of the segment holding the smallest id; returning that end keeps
    // the intersection on the same side of every other vertex as ccw reports
    int m = 0;
    for ( int i = 1; i < 4; ++i )
        if ( vs[i].id < vs[m].id )
            m = i;
    return vs[m ^ 1].pt; // the other end of the segment of vs[m]
}

Vector2f findSegmentSegmentIntersectionPrecise(
    const Vector2f& a, const Vector2f& b, const Vector2f& c, const Vector2f& d,
    CoordinateConverters2 converters )
{
    auto ai{ converters.toInt( a ) };
    auto bi{ converters.toInt( b ) };
    auto ci{ converters.toInt( c ) };
    auto di{ converters.toInt( d ) };
    return converters.toFloat( findSegmentSegmentIntersectionPrecise( ai, bi, ci, di ) );
}

} //namespace MR
