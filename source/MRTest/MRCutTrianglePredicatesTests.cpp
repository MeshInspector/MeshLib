#include <MRMesh/MRClosestPointInTriangle.h>
#include <MRMesh/MRCutTrianglePredicates.h>
#include <MRMesh/MRFastInt.h>
#include <MRMesh/MRPrecisePredicates3Poly.h>
#include <MRMesh/MRTriMath.h>
#include <MRPch/MRTBB.h>
#include <gtest/gtest.h>
#include <algorithm>
#include <bit>
#include <cstdint>
#include <map>
#include <numeric>
#include <optional>
#include <queue>
#include <random>
#include <tuple>

namespace MR
{

namespace
{

using Tri = std::array<PreciseVertCoords, 3>;

// the tests on many sets of points take a fifth of their trials in Debug, where the predicates and the exact checks are an order
// of magnitude slower, while Release keeps the full coverage
#ifdef NDEBUG
constexpr int cTrialDivisor = 1;
#else
constexpr int cTrialDivisor = 5;
#endif

// the least count of the cases of a kind that a test must meet, which differs in Debug with fewer trials
constexpr int atLeast( int inRelease, int inDebug )
{
    return cTrialDivisor == 1 ? inRelease : inDebug;
}

// random integer points in a cube, with ids in a random order, so that the perturbation orders the vertices variously;
// the ids are unique within one trial; the numbers come straight from mt19937, whose sequence the standard fixes,
// unlike the ones of std::uniform_int_distribution and std::shuffle, so every platform tests the same points
class RandomVerts
{
public:
    RandomVerts( unsigned seed, int halfSize, int numIds = 64 ) : gen_( seed ), halfSize_( halfSize )
    {
        ids_.resize( numIds );
        std::iota( ids_.begin(), ids_.end(), 0 );
    }
    void newTrial()
    {
        for ( size_t i = ids_.size() - 1; i > 0; --i )
            std::swap( ids_[i], ids_[gen_() % ( i + 1 )] );
        nextId_ = 0;
    }
    PreciseVertCoords vert()
    {
        assert( nextId_ < ids_.size() );
        const VertId id( ids_[nextId_++] );
        const int x = coord_();
        const int y = coord_();
        const int z = coord_();
        return { id, Vector3i( x, y, z ) };
    }
    Tri tri()
    {
        return { vert(), vert(), vert() };
    }
    // a random number from 0 to n-1
    int index( int n )
    {
        return int( gen_() % std::uint32_t( n ) );
    }

private:
    int coord_()
    {
        return int( gen_() % std::uint32_t( 2 * halfSize_ + 1 ) ) - halfSize_;
    }

    std::mt19937 gen_;
    int halfSize_ = 0;
    std::vector<int> ids_;
    size_t nextId_ = 0;
};

PreciseVertCoords vert( int id, int x, int y, int z )
{
    return { VertId( id ), Vector3i( x, y, z ) };
}

PreciseCutPoint vertexPoint( const PreciseVertCoords& v )
{
    PreciseCutPoint res;
    res.seg[0] = v;
    return res;
}

bool hasVert( const Tri& t, VertId v )
{
    return t[0].id == v || t[1].id == v || t[2].id == v;
}

Vector3i64 exactNormal( const Tri& t )
{
    return dirDblArea( Vector3i64( t[0].pt ), Vector3i64( t[1].pt ), Vector3i64( t[2].pt ) );
}

// the axes that the predicates project on, as the class documents them: the two least aligned with the normal
// (dropping the first one of equal largest components), ordered counterclockwise around it
std::pair<int, int> projectionAxes( const Tri& t )
{
    const auto n = exactNormal( t );
    int drop = 0;
    for ( int i = 1; i < 3; ++i )
        if ( std::abs( n[i] ) > std::abs( n[drop] ) )
            drop = i;
    int kx = ( drop + 1 ) % 3, ky = ( drop + 2 ) % 3;
    if ( n[drop] < 0 )
        std::swap( kx, ky );
    return { kx, ky };
}

// the points of triangle f cut by other triangles: its vertices, the crossings of its sides with the others, and the crossings
// of their edges with it; bit s of lines[i] is set if point i is on side s of f, from vertex s to vertex s+1,
// and bit 3+j if it is on the cut by others[j], as the construction of the points tells, independently of the predicates
struct CutPoints
{
    std::vector<PreciseCutPoint> defs;
    std::vector<int> lines;

    void add( const PreciseCutPoint& p, int l )
    {
        defs.push_back( p );
        lines.push_back( l );
    }

    // whether two of points p, q, r are on a common side or cut, which ccwByLines must know
    bool twoOnSideOrCut( int p, int q, int r ) const
    {
        return ( lines[p] & lines[q] ) || ( lines[q] & lines[r] ) || ( lines[r] & lines[p] );
    }
};

// bit 3+j of CutPoints::lines, for the cut by others[j]; the cuts after the first 28 are not tracked,
// as they do not fit in int, and only the tests that ignore lines take more
int cutBit( int j )
{
    return j < 28 ? 8 << j : 0;
}

// the points of f cut by others, which may share vertices and edges with f and with one another, as in a mesh: a segment and a triangle
// with a common vertex are never tested for a crossing, as doTriangleSegmentIntersect cannot take them, so a triangle sharing vertex v
// with f cuts it from v to one crossing; an edge of several triangles crosses f at one point, on the cuts by all of them
CutPoints cutPoints( const Tri& f, const std::vector<Tri>& others )
{
    CutPoints res;
    for ( int s = 0; s < 3; ++s )
    {
        int lines = ( 1 << s ) | ( 1 << ( ( s + 2 ) % 3 ) );
        for ( int j = 0; j < int( others.size() ); ++j )
            if ( hasVert( others[j], f[s].id ) )
                lines |= cutBit( j );
        res.add( vertexPoint( f[s] ), lines );
    }
    for ( int j = 0; j < int( others.size() ); ++j )
    {
        const Tri& t = others[j];
        for ( int s = 0; s < 3; ++s )
        {
            const auto& a = f[s];
            const auto& b = f[( s + 1 ) % 3];
            if ( !hasVert( t, a.id ) && !hasVert( t, b.id ) && doTriangleSegmentIntersect( { t[0], t[1], t[2], a, b } ) )
                res.add( { { a, b }, t }, ( 1 << s ) | cutBit( j ) );
        }
        for ( int e = 0; e < 3; ++e )
        {
            const auto& a = t[e];
            const auto& b = t[( e + 1 ) % 3];
            if ( hasVert( f, a.id ) || hasVert( f, b.id ) || !doTriangleSegmentIntersect( { f[0], f[1], f[2], a, b } ) )
                continue;
            auto sameEdge = [&] ( const PreciseCutPoint& p )
            {
                return !p.isVertex() && p.tri[0].id == f[0].id
                    && ( ( p.seg[0].id == a.id && p.seg[1].id == b.id ) || ( p.seg[0].id == b.id && p.seg[1].id == a.id ) );
            };
            const auto it = std::find_if( res.defs.begin(), res.defs.end(), sameEdge );
            if ( it != res.defs.end() )
                res.lines[it - res.defs.begin()] |= cutBit( j );
            else
                res.add( { { a, b }, f }, cutBit( j ) );
        }
    }
    return res;
}

// the exact rational coordinates of a point, n / d with d > 0, in integers wider than the predicates take: int64 for the small
// coordinates of the grids, where it is faster, and FastInt256 for coordinates up to 2^30
template <typename T>
struct Fraction
{
    T n[3] = {};
    T d = {};
};

// nullopt if the position is unknown before the perturbation: a segment in the plane of its triangle; and for a crossing of two cuts,
// whose position comes from the points of the cuts (see crossingFraction)
template <typename T>
std::optional<Fraction<T>> fractionOf( const PreciseCutPoint& p )
{
    Fraction<T> res;
    if ( p.isCrossing() )
        return {};
    if ( p.isVertex() )
    {
        for ( int k = 0; k < 3; ++k )
            res.n[k] = T( p.seg[0].pt[k] );
        res.d = T( 1 );
        return res;
    }
    const auto oa = detail::orient3dVolume( p.tri[0].pt, p.tri[1].pt, p.tri[2].pt, p.seg[0].pt );
    const auto ob = detail::orient3dVolume( p.tri[0].pt, p.tri[1].pt, p.tri[2].pt, p.seg[1].pt );
    if ( oa == ob )
        return {};
    for ( int k = 0; k < 3; ++k )
        res.n[k] = T( T( oa ) * T( p.seg[1].pt[k] ) - T( ob ) * T( p.seg[0].pt[k] ) );
    res.d = T( oa ) - T( ob );
    if ( res.d < T() )
    {
        for ( auto& x : res.n )
            x = -x;
        res.d = -res.d;
    }
    return res;
}

// -1, 0, 1 as coordinate k of a is less, equal, greater than that of b
template <typename T>
int compareFractions( const Fraction<T>& a, const Fraction<T>& b, int k )
{
    const auto l = a.n[k] * b.d, r = b.n[k] * a.d;
    return l < r ? -1 : ( r < l ? 1 : 0 );
}

// whether coordinates k of a and b differ, but by less than 1 / scale
template <typename T>
bool closeFractions( const Fraction<T>& a, const Fraction<T>& b, int k, int scale )
{
    const auto diff = a.n[k] * b.d - b.n[k] * a.d;
    const decltype( diff ) zero{};
    const auto scaled = ( diff < zero ? -diff : diff ) * scale;
    return diff != zero && scaled < decltype( scaled )( a.d * b.d );
}

// the sign of the area of triangle abc projected on axes kx, ky: the determinant of the rows ( n[kx], n[ky], d ), whose d are positive
template <typename T>
int orientFractions( const Fraction<T>& a, const Fraction<T>& b, const Fraction<T>& c, int kx, int ky )
{
    const auto det = a.n[kx] * ( b.n[ky] * c.d - b.d * c.n[ky] )
                   - a.n[ky] * ( b.n[kx] * c.d - b.d * c.n[kx] )
                   + a.d * ( b.n[kx] * c.n[ky] - b.n[ky] * c.n[kx] );
    const decltype( det ) zero{};
    return det < zero ? -1 : ( zero < det ? 1 : 0 );
}

// checks less and ccwFromBehind for points p and q by dir, the signs of the projected coordinates of q - p: the sweep goes along q - p
// iff its first coordinate is positive, or zero and the second one positive, and seen from far behind p against the sweep,
// q makes a counterclockwise turn iff it is below p, or level and ahead
void checkDirection( const CutTrianglePredicates& preds, VertId p, VertId q, const std::optional<Vector2i>& dir )
{
    ASSERT_TRUE( dir.has_value() );
    EXPECT_EQ( preds.less( p, q ), dir->x != 0 ? dir->x > 0 : dir->y > 0 );
    EXPECT_EQ( preds.ccwFromBehind( q, p ), dir->y != 0 ? dir->y < 0 : dir->x > 0 );
    EXPECT_EQ( preds.ccwFromBehind( p, q ), dir->y != 0 ? dir->y > 0 : dir->x < 0 );
}

// the cases that checkOrder met
struct OrderStats
{
    int perturbed = 0; // pairs that coincide before the perturbation, or with unknown exact positions
    int perturbedNoLine = 0; // such pairs on no common side or cut
    int perturbedOnCut = 0; // such pairs on a common cut, but on no common side
    int sidePairs = 0; // pairs of crossings of one side
    int sharedSidePairs = 0; // such pairs where the crossed triangles share vertices
};

// checks less and ccwFromBehind on all pairs of the points of f: they must be exact where the exact positions are known
// and differ, and consistent elsewhere: the order must be a strict total order that the expansion of the perturbation agrees with,
// and along a side it must be the order of the boolean's cut; compare( p, q, k ) gives -1, 0, 1 as exact coordinate k of p
// is less than, equal to, greater than that of q, or nullopt if unknown; flat is for f with a zero exact normal
template <typename Compare>
void checkOrder( const CutTrianglePredicates& preds, const Tri& f, const CutPoints& pts, int kx, int ky, bool flat,
    const Compare& compare, OrderStats& stats )
{
    const int n = int( pts.defs.size() );
    std::vector<char> less( n * n );
    for ( int p = 0; p < n; ++p )
        for ( int q = 0; q < n; ++q )
            less[p * n + q] = preds.less( VertId( p ), VertId( q ) );
    for ( int p = 0; p < n; ++p )
    {
        EXPECT_FALSE( less[p * n + p] );
        for ( int q = p + 1; q < n; ++q )
        {
            EXPECT_NE( less[p * n + q], less[q * n + p] );
            // exact where the exact positions are known and differ, otherwise from the expansion of the perturbation
            std::optional<Vector2i> dir;
            const auto cx = compare( p, q, kx ), cy = compare( p, q, ky );
            if ( cx && ( *cx != 0 || *cy != 0 ) )
                dir = Vector2i( -*cx, -*cy );
            else
            {
                const int common = pts.lines[p] & pts.lines[q];
                ++stats.perturbed;
                stats.perturbedNoLine += common == 0;
                stats.perturbedOnCut += common > 7 && ( common & 7 ) == 0;
                dir = preds.directionByPerturbation( VertId( p ), VertId( q ) );
            }
            ASSERT_NO_FATAL_FAILURE( checkDirection( preds, VertId( p ), VertId( q ), dir ) );
        }
    }
    int numIntransitive = 0;
    for ( int p = 0; p < n; ++p )
        for ( int q = 0; q < n; ++q )
            for ( int r = 0; r < n; ++r )
                numIntransitive += less[p * n + q] && less[q * n + r] && !less[p * n + r];
    EXPECT_EQ( numIntransitive, 0 );

    // along side s of f, from vertex s to vertex s+1 (points s and s+1): the crossings of the side come between them,
    // in the order of segmentIntersectionOrder, and the sweep goes along all of them either way
    for ( int s = 0; s < 3; ++s )
    {
        const int s1 = ( s + 1 ) % 3;
        const bool alongSweep = less[s * n + s1] != 0;
        if ( !flat )
        {
            const Vector3i u = f[s1].pt - f[s].pt;
            EXPECT_EQ( alongSweep, u[kx] != 0 ? u[kx] > 0 : u[ky] > 0 );
        }
        for ( int p = 3; p < n; ++p )
        {
            if ( !( pts.lines[p] & ( 1 << s ) ) )
                continue;
            EXPECT_EQ( bool( less[s * n + p] ), alongSweep );
            EXPECT_EQ( bool( less[p * n + s1] ), alongSweep );
            for ( int q = 3; q < n; ++q )
            {
                if ( q == p || !( pts.lines[q] & ( 1 << s ) ) )
                    continue;
                const auto& a = pts.defs[p];
                const auto& b = pts.defs[q];
                const bool aFirst = segmentIntersectionOrder( { a.seg[0], a.seg[1], a.tri[0], a.tri[1], a.tri[2], b.tri[0], b.tri[1], b.tri[2] } );
                EXPECT_EQ( bool( less[p * n + q] ) == alongSweep, aFirst );
                ++stats.sidePairs;
                stats.sharedSidePairs += hasVert( a.tri, b.tri[0].id ) || hasVert( a.tri, b.tri[1].id ) || hasVert( a.tri, b.tri[2].id );
            }
        }
    }
}

// the cases that checkCcw met
struct CcwStats
{
    int exact = 0; // triangles with a known exact orientation
    int exactNoLine = 0; // such triangles without two points on a known line
    int perturbed = 0; // triangles on one line before the perturbation or with unknown positions, without two points on a known line
    int sides = 0; // triangles of three points on one side
    int lines = 0; // such triangles off the sides that ccwByLines decides
    int byPerturbation = 0; // triangles checked against the expansion of the perturbation
};

// checks ccw on all triangles of the points: decided without a failure, exact where orient( p, q, r ) gives the sign of the exact
// doubled area (0 if it is zero or unknown), with three points of one side bulging inward, and satisfying the axioms of Knuth's
// CC systems as a perturbation of the points in the plane does: cyclic symmetry, antisymmetry, interiority and transitivity;
// ccwByLines must decide every triangle with two points on a common side or cut, the same as ccw in any order of the points;
// unless exactStride is 0, the expansion of the perturbation alone (ccwByPerturbation), which is slow, gives the same on every
// triangle off the sides that is degenerate or unknown, so also where ccwByLines decides, and on every exactStride-th triangle
// with a known exact orientation (the points of one side stay on one line after the perturbation, which the expansion finds
// only after all its stages, too slowly for all such triangles here, see CutTrianglePredicatesCollinear, and so do the points of a cut
// with a crossing of two cuts among them)
template <typename Orient>
void checkCcw( const CutTrianglePredicates& preds, const CutPoints& pts, const Orient& orient, int exactStride, CcwStats& stats )
{
    const int n = int( pts.defs.size() );
    std::vector<char> table( n * n * n );
    auto ccw = [&] ( int p, int q, int r ) { return table[( p * n + q ) * n + r] != 0; };
    for ( int p = 0; p < n; ++p )
        for ( int q = 0; q < n; ++q )
            for ( int r = 0; r < n; ++r )
                if ( p != q && q != r && r != p )
                    table[( p * n + q ) * n + r] = preds.ccw( VertId( p ), VertId( q ), VertId( r ) );
    EXPECT_FALSE( preds.failed() );

    int numAsymmetric = 0, numWrongSides = 0, numWrongLines = 0, numWrongPerturbation = 0, numNotInterior = 0, numIntransitive = 0, numExact = 0;
    for ( int p = 0; p < n; ++p )
        for ( int q = p + 1; q < n; ++q )
            for ( int r = q + 1; r < n; ++r )
            {
                // the rotations of the points keep the orientation, and the swaps flip it
                const bool c = ccw( p, q, r );
                numAsymmetric += ccw( q, r, p ) != c || ccw( r, p, q ) != c || ccw( q, p, r ) == c || ccw( p, r, q ) == c || ccw( r, q, p ) == c;
                const int o = orient( p, q, r );
                if ( o != 0 )
                {
                    EXPECT_EQ( c, o > 0 );
                    ++stats.exact;
                    stats.exactNoLine += !pts.twoOnSideOrCut( p, q, r );
                }
                const int side = pts.lines[p] & pts.lines[q] & pts.lines[r] & 7;
                if ( side )
                {
                    // counterclockwise iff the points go backward along the side, from vertex s+1 to vertex s, up to a cyclic shift
                    const int s = std::countr_zero( unsigned( side ) );
                    const bool alongSweep = preds.less( VertId( s ), VertId( ( s + 1 ) % 3 ) );
                    auto along = [&] ( int i, int j ) { return preds.less( VertId( i ), VertId( j ) ) == alongSweep; };
                    numWrongSides += c != ( int( along( p, q ) ) + int( along( q, r ) ) + int( along( r, p ) ) == 1 );
                    ++stats.sides;
                }
                const auto l = preds.ccwByLines( VertId( p ), VertId( q ), VertId( r ) );
                if ( l )
                    numWrongLines += *l != c || preds.ccwByLines( VertId( q ), VertId( r ), VertId( p ) ) != *l
                        || preds.ccwByLines( VertId( r ), VertId( p ), VertId( q ) ) != *l || preds.ccwByLines( VertId( q ), VertId( p ), VertId( r ) ) != !*l;
                else
                    numWrongLines += pts.twoOnSideOrCut( p, q, r );
                if ( o == 0 && !side )
                    ++( l ? stats.lines : stats.perturbed );
                // the points of a cut with a crossing of two cuts among them stay on one line after the perturbation, as those of a side do
                const bool withCrossing = pts.defs[p].isCrossing() || pts.defs[q].isCrossing() || pts.defs[r].isCrossing();
                const bool onCut = withCrossing && ( pts.lines[p] & pts.lines[q] & pts.lines[r] & ~7 ) != 0;
                if ( exactStride == 0 || side || onCut || ( o != 0 && ++numExact % exactStride != 0 ) )
                    continue;
                const auto byPerturbation = preds.ccwByPerturbation( VertId( p ), VertId( q ), VertId( r ) );
                numWrongPerturbation += byPerturbation != c;
                ++stats.byPerturbation;
            }
    // interiority: if t is inside triangle pqr, which is counterclockwise then; cyclic symmetry lets p be the first of p, q, r
    for ( int t = 0; t < n; ++t )
        for ( int p = 0; p < n; ++p )
            for ( int q = p + 1; q < n; ++q )
                for ( int r = p + 1; r < n; ++r )
                    if ( t != p && t != q && t != r && q != r )
                        numNotInterior += ccw( t, q, r ) && ccw( p, t, r ) && ccw( p, q, t ) && !ccw( p, q, r );
    // transitivity: the points on the left of ray ts are ordered counterclockwise around t
    std::vector<int> left;
    for ( int t = 0; t < n; ++t )
        for ( int s = 0; s < n; ++s )
        {
            if ( s == t )
                continue;
            left.clear();
            for ( int p = 0; p < n; ++p )
                if ( p != t && p != s && ccw( t, s, p ) )
                    left.push_back( p );
            for ( int p : left )
                for ( int q : left )
                    if ( q != p && ccw( t, p, q ) )
                        for ( int r : left )
                            if ( r != p && r != q && ccw( t, q, r ) )
                                numIntransitive += !ccw( t, p, r );
        }
    EXPECT_EQ( numAsymmetric, 0 );
    EXPECT_EQ( numWrongSides, 0 );
    EXPECT_EQ( numWrongLines, 0 );
    EXPECT_EQ( numWrongPerturbation, 0 );
    EXPECT_EQ( numNotInterior, 0 );
    EXPECT_EQ( numIntransitive, 0 );
    EXPECT_FALSE( preds.failed() );
}

// sets the points of f cut by other triangles (see cutPoints) and checks them by checkOrder and checkCcw (with exactStride)
// against their exact positions in integers T, which are unknown on a flat f and for a segment in the plane of its triangle,
// unless limits gives them; returns the number of such segments
template <typename T>
int checkSet( CutTrianglePredicates& preds, const Tri& f, const CutPoints& pts, OrderStats& orderStats, CcwStats& ccwStats,
    int exactStride = 10, const std::vector<std::optional<Fraction<T>>>& limits = {} )
{
    preds.reset( f );
    const bool flat = exactNormal( f ) == Vector3i64();
    const auto [kx, ky] = projectionAxes( f );
    const int n = int( pts.defs.size() );
    std::vector<std::optional<Fraction<T>>> pos;
    int numInPlane = 0;
    for ( int i = 0; i < n; ++i )
    {
        preds.addPoint( VertId( i ), pts.defs[i] );
        auto x = fractionOf<T>( pts.defs[i] );
        numInPlane += !x && !pts.defs[i].isCrossing();
        if ( !x && i < int( limits.size() ) )
            x = limits[i];
        pos.push_back( flat ? std::nullopt : x );
    }
    EXPECT_FALSE( preds.failed() );
    // the projection keeps the orientation of f around its normal, also around the perturbed one of a flat f, which ccw of its
    // vertices does not check, since side 0 decides it
    EXPECT_EQ( preds.ccwByPerturbation( 0_v, 1_v, 2_v ), true );
    if ( !flat )
    {
        EXPECT_GT( orientFractions( *pos[0], *pos[1], *pos[2], kx, ky ), 0 );
    }
    checkOrder( preds, f, pts, kx, ky, flat, [&] ( int p, int q, int k ) -> std::optional<int>
    {
        if ( !pos[p] || !pos[q] )
            return {};
        return compareFractions( *pos[p], *pos[q], k );
    }, orderStats );
    checkCcw( preds, pts, [&] ( int p, int q, int r )
    {
        return pos[p] && pos[q] && pos[r] ? orientFractions( *pos[p], *pos[q], *pos[r], kx, ky ) : 0;
    }, exactStride, ccwStats );
    return numInPlane;
}

// the exact crossing of line ab with the plane of triangle q: ( vb * a - va * b ) / ( vb - va ) for the values va, vb of dot( m, x - q0 )
// at a and b times their denominators, with the normal m of q, which is not the formula of the predicates; nullopt if the line
// is parallel to the plane
template <typename T>
std::optional<Fraction<T>> crossingFraction( const Fraction<T>& a, const Fraction<T>& b, const Tri& q )
{
    const auto m = exactNormal( q );
    const T mx( m.x ), my( m.y ), mz( m.z );
    const T c = T( T( mx * T( q[0].pt.x ) ) + T( my * T( q[0].pt.y ) ) + T( mz * T( q[0].pt.z ) ) );
    auto value = [&] ( const Fraction<T>& x )
    {
        return T( T( mx * x.n[0] ) + T( my * x.n[1] ) + T( mz * x.n[2] ) - T( c * x.d ) );
    };
    const T va = value( a ), vb = value( b );
    Fraction<T> res;
    for ( int k = 0; k < 3; ++k )
        res.n[k] = T( T( vb * a.n[k] ) - T( va * b.n[k] ) );
    res.d = T( T( vb * a.d ) - T( va * b.d ) );
    if ( res.d == T() )
        return {};
    if ( res.d < T() )
    {
        for ( auto& x : res.n )
            x = -x;
        res.d = -res.d;
    }
    return res;
}

// a crossing of two cuts that addCrossings added: its index, and the ends of the segments of both cuts
struct CrossingInfo
{
    int x = 0;
    std::array<int, 4> ends{}; // a, b of the first cut, c, d of the second one
};

// checks that the crossing point of three triangles is on all of them, and the same in any order of them and of their vertices
void checkCrossingPoint( const Tri& a, const Tri& b, const Tri& c )
{
    const auto p = findThreeTrianglesIntersection( a, b, c );
    EXPECT_EQ( p, findThreeTrianglesIntersection( b, a, c ) );
    EXPECT_EQ( p, findThreeTrianglesIntersection( c, { a[1], a[0], a[2] }, b ) );
    for ( const auto& t : { a, b, c } )
    {
        const Vector3d q[3] = { Vector3d( t[0].pt ), Vector3d( t[1].pt ), Vector3d( t[2].pt ) };
        EXPECT_LE( ( closestPointInTriangle( p, q[0], q[1], q[2] ).first - p ).length(), 1e-12 * ( q[0].length() + q[1].length() + q[2].length() ) );
    }
}

// adds to pts the crossings of the cuts of f by others where their segments in f cross as the predicates see them, with the other points
// set: the segment of the cut by others[j] goes between its two points (bit cutBit( j ) of lines), and a cut by a triangle with two vertices
// of f, along a side, is skipped; the planes of every crossing come in either order; writes in pos the exact positions of the crossings,
// the same from the segments of both cuts, and nullopt for the other points, for a segment in the plane of its triangle, and for parallel cuts
template <typename T>
std::vector<CrossingInfo> addCrossings( CutTrianglePredicates& preds, const Tri& f, const std::vector<Tri>& others, CutPoints& pts,
    std::vector<std::optional<Fraction<T>>>& pos )
{
    const int n = int( pts.defs.size() );
    preds.reset( f );
    for ( int i = 0; i < n; ++i )
        preds.addPoint( VertId( i ), pts.defs[i] );
    const int numCuts = std::min( int( others.size() ), 28 );
    std::vector<std::array<int, 2>> ends( numCuts, { -1, -1 } );
    for ( int j = 0; j < numCuts; ++j )
    {
        const auto& t = others[j];
        if ( int( hasVert( t, f[0].id ) ) + int( hasVert( t, f[1].id ) ) + int( hasVert( t, f[2].id ) ) >= 2 )
            continue;
        int num = 0;
        for ( int i = 0; i < n; ++i )
            if ( pts.lines[i] & cutBit( j ) )
                ends[j][std::min( num++, 1 )] = i;
        if ( num != 2 )
            ends[j] = { -1, -1 };
    }
    pos.assign( n, std::nullopt );
    std::vector<CrossingInfo> res;
    auto ccw = [&] ( int x, int y, int z ) { return preds.ccw( VertId( x ), VertId( y ), VertId( z ) ); };
    for ( int j = 0; j < numCuts; ++j )
        for ( int k = j + 1; k < numCuts; ++k )
        {
            if ( ends[j][0] < 0 || ends[k][0] < 0 )
                continue;
            const auto [a, b] = ends[j];
            const auto [c, d] = ends[k];
            if ( a == c || a == d || b == c || b == d )
                continue; // the cuts meet at a point of both
            if ( ccw( a, b, c ) == ccw( a, b, d ) || ccw( c, d, a ) == ccw( c, d, b ) )
                continue;
            PreciseCutPoint x;
            const bool swapped = ( j + k ) % 2 == 1;
            x.tri = others[swapped ? k : j];
            x.tri2 = others[swapped ? j : k];
            res.push_back( { int( pts.defs.size() ), { a, b, c, d } } );
            const auto fa = fractionOf<T>( pts.defs[a] ), fb = fractionOf<T>( pts.defs[b] );
            const auto fc = fractionOf<T>( pts.defs[c] ), fd = fractionOf<T>( pts.defs[d] );
            const auto onJ = fa && fb ? crossingFraction( *fa, *fb, others[k] ) : std::nullopt;
            const auto onK = fc && fd ? crossingFraction( *fc, *fd, others[j] ) : std::nullopt;
            if ( onJ && onK )
            {
                for ( int i = 0; i < 3; ++i )
                {
                    EXPECT_EQ( compareFractions( *onJ, *onK, i ), 0 );
                }
            }
            pos.push_back( onJ ? onJ : onK );
            pts.add( x, cutBit( j ) | cutBit( k ) );
            checkCrossingPoint( f, x.tri, x.tri2 );
        }
    EXPECT_FALSE( preds.failed() );
    return res;
}

// checks that every crossing of two cuts is on the segments of both cuts as the predicates see them: between the ends of each segment
// along the sweep, and on its line for every point off the line, which is on the same side of the pieces of the segment as of all of it;
// counts the wrong answers
void checkCrossings( const CutTrianglePredicates& preds, const CutPoints& pts, const std::vector<CrossingInfo>& crossings, int& numWrong )
{
    const int n = int( pts.defs.size() );
    for ( const auto& [x, e] : crossings )
        for ( int s = 0; s < 2; ++s )
        {
            const VertId a( e[2 * s] ), b( e[2 * s + 1] ), xv( x );
            numWrong += preds.less( a, xv ) != preds.less( xv, b );
            const int line = pts.lines[a] & pts.lines[b] & ~7;
            for ( int r = 0; r < n; ++r )
            {
                if ( pts.lines[r] & line )
                    continue;
                const bool c = preds.ccw( a, b, VertId( r ) );
                numWrong += preds.ccw( a, xv, VertId( r ) ) != c || preds.ccw( xv, b, VertId( r ) ) != c;
            }
        }
}

} // anonymous namespace

// Points on a small grid, where many of them coincide and many triangles are degenerate before the perturbation, including
// segments in the planes of their triangles and triangles with zero normals, which only the perturbation orients and projects,
// most of them with two vertices at one point, whose side only the perturbation directs: the predicates must be exact
// where the exact positions are known, and consistent elsewhere (see checkOrder and checkCcw);
// in every 14th set, f is a large triangle in plane z = 0 and the other triangles have their vertices in planes z = -1 and z = 1,
// so that their edges cross f at the halves of grid points, where many points coincide and many triples are on one line
// on no known one; the slow comparisons with the expansion of the perturbation (see checkCcw) take these sets and every 28th other one
TEST( MRMesh, CutTrianglePredicatesGrid )
{
    RandomVerts grid2( 1, 2 ), grid1( 2, 1 );
    CutTrianglePredicates preds;
    OrderStats orderStats;
    CcwStats ccwStats;
    int numTriangles = 0, numZeroSides = 0, numInPlane = 0;
    for ( int trial = 0; trial < 800 / cTrialDivisor; ++trial )
    {
        const bool layers = trial % 14 == 0;
        // the coarser grid gives more segments in the planes of triangles and more flat triangles
        auto& rv = trial % 2 ? grid1 : grid2;
        rv.newTrial();
        Tri f = rv.tri();
        std::vector<Tri> others;
        for ( int i = 0; i < 4; ++i )
            others.push_back( rv.tri() );
        if ( layers )
        {
            // f around the grid, in either orientation
            const Vector3i corners[3] = { { -5, -5, 0 }, { 11, -5, 0 }, { -5, 11, 0 } };
            const int step = rv.index( 2 ) + 1;
            for ( int i = 0; i < 3; ++i )
                f[i].pt = corners[i * step % 3];
            for ( auto& t : others )
                for ( auto& v : t )
                    v.pt.z = 2 * rv.index( 2 ) - 1;
        }
        numTriangles += exactNormal( f ) != Vector3i64();
        // a flat f with a side between two vertices at one point
        numZeroSides += f[0].pt == f[1].pt || f[1].pt == f[2].pt || f[2].pt == f[0].pt;
        numInPlane += checkSet<std::int64_t>( preds, f, cutPoints( f, others ), orderStats, ccwStats, layers || trial % 28 == 7 ? 10 : 0 );
    }
    EXPECT_GE( numTriangles, atLeast( 600, 120 ) );
    EXPECT_GE( numZeroSides, atLeast( 50, 10 ) );
    EXPECT_GE( numInPlane, atLeast( 90, 18 ) );
    EXPECT_GE( orderStats.perturbed, atLeast( 1300, 250 ) );
    EXPECT_GE( orderStats.perturbedNoLine, atLeast( 530, 100 ) );
    EXPECT_GE( orderStats.perturbedOnCut, atLeast( 240, 55 ) );
    EXPECT_GE( orderStats.sidePairs, atLeast( 300, 40 ) );
    EXPECT_GE( ccwStats.exact, atLeast( 13000, 2700 ) );
    EXPECT_GE( ccwStats.exactNoLine, atLeast( 4200, 950 ) );
    EXPECT_GE( ccwStats.perturbed, atLeast( 250, 50 ) );
    EXPECT_GE( ccwStats.sides, atLeast( 1000, 170 ) );
    EXPECT_GE( ccwStats.lines, atLeast( 4000, 800 ) );
    EXPECT_GE( ccwStats.byPerturbation, atLeast( 900, 200 ) );
}

// Triangles of a mesh: all vertices come from a small pool on a grid, so the triangles cutting f share vertices and edges with
// one another and with f, as in selfBoolean, which cuts f along folds from its vertices (see cutPoints); two crossings
// of a side with triangles sharing vertices take the shared-vertex path of segmentIntersectionOrder, and two crossings of edges
// with a common vertex are on the plane through the edges
TEST( MRMesh, CutTrianglePredicatesSharedVertices )
{
    RandomVerts rv( 5, 2 );
    CutTrianglePredicates preds;
    OrderStats orderStats;
    CcwStats ccwStats;
    int numFolds = 0, numSharedEdges = 0, numEdgePlanes = 0;
    for ( int trial = 0; trial < 300 / cTrialDivisor; ++trial )
    {
        rv.newTrial();
        constexpr int cPool = 8;
        std::vector<PreciseVertCoords> pool;
        for ( int i = 0; i < cPool; ++i )
            pool.push_back( rv.vert() );
        // f and seven other triangles, all different
        std::vector<Tri> tris;
        while ( tris.size() < 8 )
        {
            const Tri t{ pool[rv.index( cPool )], pool[rv.index( cPool )], pool[rv.index( cPool )] };
            if ( t[0].id == t[1].id || t[1].id == t[2].id || t[2].id == t[0].id )
                continue;
            if ( std::none_of( tris.begin(), tris.end(), [&] ( const Tri& u ) { return hasVert( u, t[0].id ) && hasVert( u, t[1].id ) && hasVert( u, t[2].id ); } ) )
                tris.push_back( t );
        }
        const Tri f = tris[0];
        const auto pts = cutPoints( f, std::vector<Tri>( tris.begin() + 1, tris.end() ) );
        const int n = int( pts.defs.size() );
        // a point on the cuts by two triangles: a crossing of their common edge, or a vertex of f shared by them
        for ( int i = 3; i < n; ++i )
            numSharedEdges += std::popcount( unsigned( pts.lines[i] >> 3 ) ) > 1;
        // a vertex of f and a crossing on one cut: the fold along a triangle of the vertex
        for ( int i = 0; i < 3; ++i )
            for ( int j = 3; j < n; ++j )
                numFolds += ( pts.lines[i] & pts.lines[j] & ~7 ) != 0;
        // crossings of two edges with a common vertex, on no common cut: on the plane through the edges
        for ( int i = 3; i < n; ++i )
            for ( int j = i + 1; j < n; ++j )
            {
                const auto& a = pts.defs[i].seg;
                const auto& b = pts.defs[j].seg;
                numEdgePlanes += ( pts.lines[i] & 7 ) == 0 && ( pts.lines[j] & 7 ) == 0 && ( pts.lines[i] & pts.lines[j] ) == 0
                    && ( a[0].id == b[0].id || a[0].id == b[1].id || a[1].id == b[0].id || a[1].id == b[1].id );
            }
        checkSet<std::int64_t>( preds, f, pts, orderStats, ccwStats );
    }
    EXPECT_GE( numFolds, atLeast( 200, 36 ) );
    EXPECT_GE( numSharedEdges, atLeast( 40, 11 ) );
    EXPECT_GE( numEdgePlanes, atLeast( 40, 12 ) );
    EXPECT_GE( orderStats.perturbed, atLeast( 85, 8 ) );
    EXPECT_GE( orderStats.perturbedOnCut, atLeast( 20, 2 ) );
    EXPECT_GE( orderStats.sharedSidePairs, atLeast( 110, 25 ) );
    EXPECT_GE( ccwStats.exact, atLeast( 1850, 450 ) );
    EXPECT_GE( ccwStats.lines, atLeast( 220, 36 ) );
    EXPECT_GE( ccwStats.byPerturbation, atLeast( 330, 65 ) );
}

// Coordinates near 2^30, the limit for which the error bounds of the rounded coordinates and the widths of the exact integers
// are derived: a coarse grid scaled by 2^30 - 2^24, with every fourth vertex moved by a few units, so that many points coincide
// or nearly coincide and many triangles are degenerate or nearly so; and random triangles in general position, with coordinates
// in the whole range and up to 2^20, where the rounded coordinates decide most comparisons, while the exact positions decide every pair
// and every triangle off the sides; the predicates must agree with the exact positions, found here in wider integers than the predicates take
TEST( MRMesh, CutTrianglePredicatesLargeCoords )
{
    constexpr int cScale = ( 1 << 30 ) - ( 1 << 24 );
    RandomVerts grid( 6, 1 ), wide( 7, ( 1 << 30 ) - 1 ), narrow( 0, 1 << 20 );
    std::mt19937 gen( 8 );
    auto scaled = [&] ( Tri t )
    {
        for ( auto& v : t )
        {
            const bool move = gen() % 4 == 0;
            for ( int i = 0; i < 3; ++i )
                v.pt[i] = v.pt[i] * cScale + ( move ? int( gen() % 9 ) - 4 : 0 );
        }
        return t;
    };
    CutTrianglePredicates preds;
    OrderStats orderStats[2]; // on the grid, and in general position
    CcwStats ccwStats[2];
    int numPoints[2] = {}, numNear = 0;
    for ( int trial = 0; trial < 250 / cTrialDivisor; ++trial )
    {
        // of every ten trials, three on the grid, three in the whole range, and four up to 2^20 with more triangles
        const bool onGrid = trial % 10 < 3, isNarrow = !onGrid && trial % 2 == 1;
        auto& rv = onGrid ? grid : ( isNarrow ? narrow : wide );
        rv.newTrial();
        const Tri f = onGrid ? scaled( rv.tri() ) : rv.tri();
        std::vector<Tri> others;
        for ( int i = 0; i < ( isNarrow ? 6 : 4 ); ++i )
            others.push_back( onGrid ? scaled( rv.tri() ) : rv.tri() );
        const auto pts = cutPoints( f, others );
        const int n = int( pts.defs.size() );
        numPoints[!onGrid] += n;
        // pairs of different points closer than a unit, of which the coordinates in doubles have rounding errors of about 2^-23
        const int kx = projectionAxes( f ).first;
        std::vector<std::optional<Fraction<FastInt256>>> pos;
        for ( const auto& d : pts.defs )
            pos.push_back( fractionOf<FastInt256>( d ) );
        for ( int p = 0; p < n; ++p )
            for ( int q = p + 1; q < n; ++q )
                numNear += pos[p] && pos[q] && closeFractions( *pos[p], *pos[q], kx, 1 );
        checkSet<FastInt256>( preds, f, pts, orderStats[!onGrid], ccwStats[!onGrid] );
    }
    EXPECT_GE( numNear, atLeast( 22, 3 ) );
    EXPECT_GE( numPoints[0], atLeast( 380, 85 ) );
    EXPECT_GE( orderStats[0].perturbed, atLeast( 125, 30 ) );
    EXPECT_GE( orderStats[0].perturbedOnCut, atLeast( 20, 3 ) );
    EXPECT_GE( orderStats[0].sidePairs, atLeast( 48, 15 ) );
    EXPECT_GE( ccwStats[0].exact, atLeast( 1300, 480 ) );
    EXPECT_GE( ccwStats[0].perturbed, atLeast( 9, 4 ) );
    EXPECT_GE( ccwStats[0].lines, atLeast( 300, 67 ) );
    EXPECT_EQ( orderStats[1].perturbed, 0 );
    EXPECT_EQ( ccwStats[1].perturbed + ccwStats[1].lines, 0 );
    EXPECT_GE( numPoints[1], atLeast( 960, 200 ) );
    EXPECT_GE( orderStats[1].sidePairs, atLeast( 135, 40 ) );
    EXPECT_GE( ccwStats[1].exact, atLeast( 5800, 1550 ) );
    EXPECT_GE( ccwStats[1].exactNoLine, atLeast( 1700, 520 ) );
    EXPECT_GE( ccwStats[1].sides, atLeast( 370, 95 ) );
    EXPECT_GE( ccwStats[1].byPerturbation, atLeast( 500, 140 ) );
}

// Points closer than the tolerance of their rounded coordinates (2^-17), but not level, near a corner of a triangle as large as the integer
// conversion allows: crossings of edges with f at ( X + 1 / m, Y + w / m ), which differ in x by a little more than the tolerance (m = 256, 257),
// a little less (362, 363) and much less (4096, 4097), only by less than it in y (the same m) or in x (the same w = 0), and a segment
// in the plane of f with an end b at ( X, Y ), where its crossing tends to, since its other end has the smallest id and moves most,
// so that only the leading terms of the perturbed volumes give the point; the predicates must agree with the exact positions, which decide
// the triangles of crossings too thin for the rounded coordinates, with no two points on a known line
TEST( MRMesh, CutTrianglePredicatesNearTolerance )
{
    constexpr int B = ( 1 << 30 ) - 1, X = B - ( 1 << 10 ), Y = ( 1 << 9 ) - B;
    const Tri f = { vert( 1, -B, -B, 0 ), vert( 2, B, -B, 0 ), vert( 3, -B, B, 0 ) };
    auto pts = cutPoints( f, {} );
    const auto b = vert( 4, X, Y, 0 );
    pts.add( { { vert( 0, X - 5, Y + 3, 0 ), b }, f }, 0 );
    constexpr std::pair<int, int> crossings[] = { { 256, 4 }, { 257, 1 }, { 362, 2 }, { 363, 3 }, { 512, 0 }, { 513, 0 },
        { 4096, 5 }, { 4097, 5 }, { 1 << 18, 1 }, { 1 << 18, 2 } };
    int id = 10;
    for ( const auto& [m, w] : crossings )
    {
        pts.add( { { vert( id, X, Y, -1 ), vert( id + 1, X + 1, Y + w, m - 1 ) }, f }, 0 );
        id += 2;
    }
    const int n = int( pts.defs.size() );
    int numBelowTol = 0; // coordinates of two crossings that differ by less than the tolerance, but not exactly
    for ( int p = 4; p < n; ++p )
        for ( int q = p + 1; q < n; ++q )
            for ( int k = 0; k < 2; ++k )
                numBelowTol += closeFractions( *fractionOf<FastInt256>( pts.defs[p] ), *fractionOf<FastInt256>( pts.defs[q] ), k, 1 << 17 );
    EXPECT_GE( numBelowTol, 6 );
    CutTrianglePredicates preds;
    OrderStats orderStats;
    CcwStats ccwStats;
    std::vector<std::optional<Fraction<FastInt256>>> limits( 4 );
    limits[3] = fractionOf<FastInt256>( vertexPoint( b ) );
    EXPECT_EQ( checkSet( preds, f, pts, orderStats, ccwStats, 10, limits ), 1 );
    EXPECT_FALSE( preds.failed() );
}

// the const members called concurrently, as the parallel sort of the sweep calls less, so the directions found by expanding the perturbation
// and the orientations found by the slower rules are cached from several threads: on a coarse grid, where many points coincide,
// with the crossings of the first cuts (see addCrossings), the parallel sort gives the order of a sequential sort, and ccw and ccwFromBehind
// give the answers of sequential calls
TEST( MRMesh, CutTrianglePredicatesParallelSort )
{
    RandomVerts rv( 9, 1, 1024 );
    rv.newTrial();
    const Tri f = rv.tri();
    std::vector<Tri> others;
    for ( int i = 0; i < 300; ++i )
        others.push_back( rv.tri() );
    auto pts = cutPoints( f, others );
    CutTrianglePredicates preds;
    std::vector<std::optional<Fraction<std::int64_t>>> pos;
    EXPECT_GE( addCrossings( preds, f, others, pts, pos ).size(), 5 );
    const int n = int( pts.defs.size() );
    EXPECT_GT( n, 100 );
    auto setup = [&]
    {
        preds.reset( f ); // with an empty cache
        for ( int i = 0; i < n; ++i )
            preds.addPoint( VertId( i ), pts.defs[i] );
    };
    auto less = [&] ( VertId a, VertId b ) { return preds.less( a, b ); };
    // every point several times, for a sequence long enough to be sorted in parallel
    std::vector<VertId> input;
    for ( int k = 0; k < 6; ++k )
        for ( int i = 0; i < n; ++i )
            input.push_back( VertId( i ) );
    setup();
    auto sorted = input;
    std::sort( sorted.begin(), sorted.end(), less );
    EXPECT_FALSE( preds.failed() );
    for ( int rep = 0; rep < 3; ++rep )
    {
        setup();
        auto v = input;
        std::rotate( v.begin(), v.begin() + rep * n / 3, v.end() );
        tbb::parallel_sort( v.begin(), v.end(), less );
        EXPECT_EQ( v, sorted );
        EXPECT_FALSE( preds.failed() );
    }

    // ccw on all triangles of m points spread over the set, in all orders, and ccwFromBehind on their pairs, from empty caches
    constexpr int m = 8;
    auto answer = [&] ( int i )
    {
        const VertId a( i / m / m * n / m ), b( i / m % m * n / m ), c( i % m * n / m );
        return a == b || b == c || c == a ? 0 : 1 + preds.ccw( a, b, c ) + 2 * preds.ccwFromBehind( b, c );
    };
    std::vector<int> par( m * m * m ), seq( m * m * m );
    setup();
    tbb::parallel_for( 0, m * m * m, [&] ( int i ) { par[i] = answer( i ); } );
    setup();
    for ( int i = 0; i < m * m * m; ++i )
        seq[i] = answer( i );
    EXPECT_EQ( par, seq );
    EXPECT_FALSE( preds.failed() );
}

// setting a point again: the answers follow its new definition, also for the pairs and the triangles of coincident points,
// whose orders and orientations the slower rules found and cached for the old definition; also with a crossing of two cuts
// (see addCrossings) set again as a crossing of an edge or of a side, and the other point the other way round
TEST( MRMesh, CutTrianglePredicatesSetAgain )
{
    RandomVerts rv( 10, 1 );
    CutTrianglePredicates preds, fresh;
    // swaps the definitions of points p and q, which coincide before the perturbation, on no known line, so that only the expansion
    // of the perturbation orders them, after the slower rules found their orders and orientations
    auto check = [&] ( const Tri& f, CutPoints pts, int p, int q )
    {
        const int n = int( pts.defs.size() );
        preds.reset( f );
        for ( int i = 0; i < n; ++i )
            preds.addPoint( VertId( i ), pts.defs[i] );
        const bool pqBefore = preds.less( VertId( p ), VertId( q ) );
        for ( int i = 0; i < n; ++i )
            for ( int j = 0; j < n; ++j )
                if ( i != j )
                    (void)preds.ccwFromBehind( VertId( i ), VertId( j ) );
        // the triangles of p, q and a vertex of f are degenerate before the perturbation, and they flip with the swap below
        for ( int i = 0; i < 3; ++i )
            (void)preds.ccw( VertId( p ), VertId( q ), VertId( i ) );
        // swap the definitions of p and q
        preds.addPoint( VertId( p ), pts.defs[q] );
        preds.addPoint( VertId( q ), pts.defs[p] );
        EXPECT_NE( preds.less( VertId( p ), VertId( q ) ), pqBefore );
        std::swap( pts.defs[p], pts.defs[q] );
        fresh.reset( f );
        for ( int i = 0; i < n; ++i )
            fresh.addPoint( VertId( i ), pts.defs[i] );
        for ( int i = 0; i < n; ++i )
            for ( int j = 0; j < n; ++j )
            {
                if ( i == j )
                    continue;
                EXPECT_EQ( preds.less( VertId( i ), VertId( j ) ), fresh.less( VertId( i ), VertId( j ) ) );
                EXPECT_EQ( preds.ccwFromBehind( VertId( i ), VertId( j ) ), fresh.ccwFromBehind( VertId( i ), VertId( j ) ) );
            }
        for ( int i = 0; i < 3; ++i )
        {
            EXPECT_EQ( preds.ccw( VertId( p ), VertId( q ), VertId( i ) ), fresh.ccw( VertId( p ), VertId( q ), VertId( i ) ) );
            EXPECT_EQ( preds.ccw( VertId( q ), VertId( i ), VertId( p ) ), fresh.ccw( VertId( q ), VertId( i ), VertId( p ) ) );
        }
        EXPECT_FALSE( preds.failed() );
        EXPECT_FALSE( fresh.failed() );
    };
    // the first two points of pos[3..] at one position, on no common side or cut, one of them a crossing of two cuts if withCrossing
    auto findPair = [] ( const CutPoints& pts, const std::vector<std::optional<Fraction<std::int64_t>>>& pos, bool withCrossing )
    {
        const int n = int( pts.defs.size() );
        for ( int i = 3; i < n; ++i )
            for ( int j = i + 1; j < n; ++j )
            {
                const auto& a = pos[i];
                const auto& b = pos[j];
                if ( a && b && compareFractions( *a, *b, 0 ) == 0 && compareFractions( *a, *b, 1 ) == 0 && compareFractions( *a, *b, 2 ) == 0
                    && !( pts.lines[i] & pts.lines[j] ) && withCrossing == ( pts.defs[i].isCrossing() || pts.defs[j].isCrossing() ) )
                    return std::pair( i, j );
            }
        return std::pair( -1, -1 );
    };
    int numSwapped = 0, numWithCrossing = 0;
    for ( int trial = 0; trial < 2000 && ( numSwapped < 30 || numWithCrossing < 10 ); ++trial )
    {
        rv.newTrial();
        const Tri f = rv.tri();
        if ( exactNormal( f ) == Vector3i64() )
            continue;
        std::vector<Tri> others;
        for ( int i = 0; i < 6; ++i )
            others.push_back( rv.tri() );
        auto pts = cutPoints( f, others );
        std::vector<std::optional<Fraction<std::int64_t>>> pos;
        for ( const auto& d : pts.defs )
            pos.push_back( fractionOf<std::int64_t>( d ) );
        if ( numSwapped < 30 )
        {
            if ( const auto [p, q] = findPair( pts, pos, false ); p >= 0 )
            {
                check( f, pts, p, q );
                ++numSwapped;
            }
        }
        if ( numWithCrossing < 10 )
        {
            const int n = int( pts.defs.size() );
            std::vector<std::optional<Fraction<std::int64_t>>> crossingPos;
            if ( addCrossings( preds, f, others, pts, crossingPos ).empty() )
                continue;
            for ( int i = n; i < int( pts.defs.size() ); ++i )
                pos.push_back( crossingPos[i] );
            if ( const auto [p, q] = findPair( pts, pos, true ); p >= 0 )
            {
                check( f, pts, p, q );
                ++numWithCrossing;
            }
        }
    }
    EXPECT_EQ( numSwapped, 30 );
    EXPECT_EQ( numWithCrossing, 10 );
}

// selfBoolean cuts f by a triangle sharing a vertex with it along a line from that vertex (a fold, see SharedVertices), so the sweep asks
// the orientation of that vertex, a crossing on the fold and a point of another cut; here triangle t of vertex 0 in the plane of f cuts f
// from vertex 0 to the crossing of side 1 with t, which tends to vertex 2, since vertex 1 has the smallest id and moves most; with
// the crossing of an edge with f a little off side 2, at ( 1 / ( 2^20 + 1 ), 4 ), they make a triangle too thin for the rounded coordinates,
// which the fold decides before the exact positions, and the direction of the fold only the perturbation gives, since t is parallel
// to f (sosCrossDirection)
TEST( MRMesh, CutTrianglePredicatesFoldLine )
{
    const Tri f = { vert( 1, 0, 0, 0 ), vert( 0, 8, 0, 0 ), vert( 2, 0, 8, 0 ) };
    const Tri t = { f[0], vert( 3, -4, 12, 0 ), vert( 4, 4, 12, 0 ) };
    ASSERT_TRUE( doTriangleSegmentIntersect( { t[0], t[1], t[2], f[1], f[2] } ) );
    CutTrianglePredicates preds;
    preds.reset( f );
    for ( int i = 0; i < 3; ++i )
        preds.addPoint( VertId( i ), vertexPoint( f[i] ) );
    preds.addPoint( 3_v, { { f[1], f[2] }, t } );
    preds.addPoint( 4_v, { { vert( 5, 1, 4, -( 1 << 20 ) ), vert( 6, 0, 4, 1 ) }, f } );
    // the exact positions decide ccw and the expansion of the perturbation, and the line through the vertex and the crossing ccwByLines
    auto check = [&] ( VertId a, VertId b, VertId c, bool expected )
    {
        EXPECT_EQ( preds.ccw( a, b, c ), expected );
        EXPECT_EQ( preds.ccwByLines( a, b, c ), expected );
        EXPECT_EQ( preds.ccwByPerturbation( a, b, c ), expected );
    };
    check( 0_v, 3_v, 4_v, false );
    check( 0_v, 4_v, 3_v, true );
    EXPECT_FALSE( preds.failed() );
}

// three crossings at ( 0, 0 ), ( 1, 1 ), ( 2, 2 ) on no known line, where the expansion of the perturbation decides:
// - with the smallest id at the lower end of the first segment, its perturbation decides: vertex 0 moves to ( eps^9, eps^3, -1 + eps ),
//   which moves the first crossing to ( eps^9, eps^3 ) / ( 2 - eps ), above the line y = x;
// - with the smallest ids at the vertices of f, perturbing them tilts the plane of f, which moves the crossings of the vertical segments
//   along the segments only, so the projected points stay on one line at the first three stages of the expansion, and the fourth one,
//   which perturbs the lower end of the first segment (as the smallest id did above), decides by the shortcut for a stage after a zero one,
//   which takes only the products with the vertex perturbed at that stage; the same holds for two crossings at ( 3, 2 ), which only
//   that vertex moves apart: the first crossing to ( eps^9, eps^3 ) / 2 from the second one, of which the sweep takes only the larger term
TEST( MRMesh, CutTrianglePredicatesCollinear )
{
    CutTrianglePredicates preds;
    // fId and segId are the first ids of the vertices of f and of the segments
    auto setup = [&] ( int fId, int segId )
    {
        const Tri f = { vert( fId, -1, -1, 0 ), vert( fId + 1, 8, -1, 0 ), vert( fId + 2, -1, 8, 0 ) };
        preds.reset( f );
        for ( int i = 0; i < 3; ++i )
            preds.addPoint( VertId( i ), { { vert( segId + 2 * i, i, i, -1 ), vert( segId + 2 * i + 1, i, i, 1 ) }, f } );
        EXPECT_FALSE( preds.ccwByLines( 0_v, 1_v, 2_v ).has_value() );
        EXPECT_TRUE( preds.ccw( 0_v, 1_v, 2_v ) );
        EXPECT_TRUE( preds.ccw( 1_v, 2_v, 0_v ) );
        EXPECT_TRUE( preds.ccw( 2_v, 0_v, 1_v ) );
        EXPECT_FALSE( preds.ccw( 0_v, 2_v, 1_v ) );
        EXPECT_FALSE( preds.ccw( 2_v, 1_v, 0_v ) );
        EXPECT_EQ( preds.ccwByPerturbation( 0_v, 1_v, 2_v ), true );
        EXPECT_EQ( preds.ccwByPerturbation( 1_v, 0_v, 2_v ), false );
        return f;
    };
    const Tri f = setup( 10, 0 );
    // two vertices of f and a crossing of the side between them with a triangle, which stay on one line after the perturbation,
    // where they bulge inward: the vertices of side 0 come in the order of the side, so the triangle is clockwise
    preds.addPoint( 3_v, vertexPoint( f[0] ) );
    preds.addPoint( 4_v, vertexPoint( f[1] ) );
    preds.addPoint( 5_v, { { f[0], f[1] }, { vert( 20, 3, -5, -5 ), vert( 21, 3, -5, 5 ), vert( 22, 3, 5, 0 ) } } );
    EXPECT_FALSE( preds.ccwByPerturbation( 3_v, 5_v, 4_v ).has_value() );
    EXPECT_FALSE( preds.ccw( 3_v, 5_v, 4_v ) );
    EXPECT_TRUE( preds.ccw( 4_v, 5_v, 3_v ) );
    EXPECT_FALSE( preds.failed() );

    const Tri g = setup( 0, 10 );
    preds.addPoint( 3_v, { { vert( 30, 3, 2, -1 ), vert( 31, 3, 2, 1 ) }, g } );
    preds.addPoint( 4_v, { { vert( 32, 3, 2, -2 ), vert( 33, 3, 2, 2 ) }, g } );
    EXPECT_EQ( preds.directionByPerturbation( 3_v, 4_v ), Vector2i( 0, -1 ) );
    EXPECT_EQ( preds.directionByPerturbation( 4_v, 3_v ), Vector2i( 0, 1 ) );
    EXPECT_TRUE( preds.less( 4_v, 3_v ) );
    EXPECT_FALSE( preds.less( 3_v, 4_v ) );
    EXPECT_FALSE( preds.failed() );
}

// the inputs that break the preconditions make reset or addPoint fail, and the caller then calls no predicate; points that the predicates
// cannot tell apart, which valid input never gives either, make the predicates fail, and they stay callable
TEST( MRMesh, CutTrianglePredicatesFailed )
{
    const Tri f = { vert( 0, 0, 0, 0 ), vert( 1, 8, 0, 0 ), vert( 2, 0, 8, 0 ) };
    CutTrianglePredicates preds;
    auto start = [&]
    {
        preds.reset( f );
        for ( int i = 0; i < 3; ++i )
            preds.addPoint( VertId( i ), vertexPoint( f[i] ) );
        EXPECT_FALSE( preds.failed() );
    };
    const PreciseCutPoint x{ { vert( 10, 2, 1, -1 ), vert( 11, 2, 1, 1 ) }, f };

    // repeated ids in the triangle
    preds.reset( { f[0], f[1], vert( 1, 0, 8, 0 ) } );
    EXPECT_TRUE( preds.failed() );
    const Tri t = { vert( 20, -4, -4, 1 ), vert( 21, 12, -4, 1 ), vert( 22, -4, 12, 1 ) };
    const PreciseCutPoint broken[] =
    {
        // a vertex point that is not a corner of the triangle
        vertexPoint( vert( 9, 1, 1, 0 ) ),
        // a segment that does not cross the plane of its triangle
        { { vert( 10, 1, 1, 1 ), vert( 11, 2, 2, 3 ) }, f },
        // a segment in the plane of its triangle that does not cross it after the perturbation either: the vertex of f with
        // the smallest id moves most, in z, and so it tilts the plane, which puts both ends of the segment on one side
        { { vert( 10, 1, 1, 0 ), vert( 11, 2, 1, 0 ) }, f },
        // repeated ids: in a segment, in the triangle of a crossing, and an end of a segment at a vertex of its triangle
        { { vert( 10, 1, 1, -1 ), vert( 10, 1, 1, 1 ) }, f },
        { { vert( 10, 1, 1, -1 ), vert( 11, 1, 1, 1 ) }, { f[0], f[1], vert( 1, 0, 8, 0 ) } },
        { { f[0], vert( 10, 1, 1, 1 ) }, f },
        // a segment off the sides of f with another triangle, which it crosses inside, also with a single end at a corner of f:
        // only a side of f can cross another triangle
        { { vert( 10, 1, 1, -1 ), vert( 11, 1, 1, 3 ) }, t },
        { { f[0], vert( 10, 1, 1, 2 ) }, t },
    };
    for ( const auto& p : broken )
    {
        start();
        preds.addPoint( 3_v, p );
        EXPECT_TRUE( preds.failed() );
        // the failure stays when the point is set again
        preds.addPoint( 3_v, x );
        EXPECT_TRUE( preds.failed() );
    }

    // the number of the pairs and triples of points 0 to n-1 that break a strict total order by less: irreflexive, asymmetric, total
    // and transitive, so a strict weak order too, whose incomparability (of a point with itself only) is transitive
    auto numNotOrdered = [&] ( int n )
    {
        std::vector<char> lt( n * n );
        for ( int p = 0; p < n; ++p )
            for ( int q = 0; q < n; ++q )
                lt[p * n + q] = preds.less( VertId( p ), VertId( q ) );
        int num = 0;
        for ( int p = 0; p < n; ++p )
            for ( int q = 0; q < n; ++q )
            {
                num += p == q ? lt[p * n + q] : lt[p * n + q] == lt[q * n + p];
                for ( int r = 0; r < n; ++r )
                    num += lt[p * n + q] && lt[q * n + r] && !lt[p * n + r];
            }
        return num;
    };

    // two points defined alike without wedges, the second one with the segment backward, which less cannot order: it orders them by their ids,
    // and alike with the other points, also with a third point at their position, so it stays a strict total order
    const PreciseCutPoint other{ { vert( 12, 1, 0, -1 ), vert( 13, 3, 2, 1 ) }, f };
    auto alike = [&]
    {
        start();
        preds.addPoint( 3_v, x );
        preds.addPoint( 4_v, { { x.seg[1], x.seg[0] }, x.tri } );
        preds.addPoint( 5_v, other );
        EXPECT_FALSE( preds.failed() );
    };
    alike();
    EXPECT_EQ( numNotOrdered( 6 ), 0 );
    EXPECT_TRUE( preds.failed() );
    // the crossings of the edges of a multiple edge with twin faces abo, from x toward o, o2 and o, w, which their shifts order, and between
    // them by id, the crossing of the cuts by abo and abw, which gets no shift, since both edges have the third vertex of abo: less puts it after
    // them, also where the shifts order them against their ids, and alike with the other points, so it stays a strict total order
    const auto o = vert( 14, 6, 1, 1 ), o2 = vert( 15, 2, 5, 1 ), w = vert( 16, 2, -3, 1 );
    const std::array<PreciseCutPoint, 2> edges = { PreciseCutPoint{ .seg = x.seg, .tri = f, .wedge = { o, o2 } },
        PreciseCutPoint{ .seg = { x.seg[1], x.seg[0] }, .tri = f, .wedge = { o, w } } };
    for ( int first = 0; first < 2; ++first )
    {
        start();
        preds.addPoint( 3_v, edges[first] );
        preds.addPoint( 4_v, { .tri = { x.seg[0], x.seg[1], o }, .tri2 = { x.seg[0], x.seg[1], w } } );
        preds.addPoint( 5_v, edges[1 - first] );
        preds.addPoint( 6_v, other );
        EXPECT_FALSE( preds.failed() );
        EXPECT_EQ( preds.less( 3_v, 5_v ), first == 1 ); // by the shifts, the second edge first
        EXPECT_FALSE( preds.failed() );
        EXPECT_EQ( numNotOrdered( 7 ), 0 );
        EXPECT_TRUE( preds.failed() );
    }
    // nor can ccw tell them apart: with a vertex of f, on the plane line through it and either of them, and with a third point defined
    // alike, on no known line with them, where the expansion of the perturbation finds the three on one line after all its stages
    // (with a third point of other vertices, about 50 times slower); nor can ccwFromBehind
    alike();
    (void)preds.ccw( 3_v, 4_v, 0_v );
    EXPECT_TRUE( preds.failed() );
    alike();
    preds.addPoint( 5_v, x );
    EXPECT_FALSE( preds.ccwByLines( 3_v, 4_v, 5_v ).has_value() );
    EXPECT_FALSE( preds.failed() );
    (void)preds.ccw( 3_v, 4_v, 5_v );
    EXPECT_TRUE( preds.failed() );
    alike();
    (void)preds.ccwFromBehind( 4_v, 3_v );
    EXPECT_TRUE( preds.failed() );
    // the same vertex twice
    start();
    preds.addPoint( 3_v, vertexPoint( f[1] ) );
    EXPECT_FALSE( preds.failed() );
    (void)preds.less( 1_v, 3_v );
    EXPECT_TRUE( preds.failed() );
}

namespace
{

// the direction in which the crossing of segment ab of p with the plane of f moves when the segment moves toward the wedge w0, w1 of p,
// by u = w0 + w1 - a - b: u - ( n.u ) / ( n.d ) * d for d = b - a and the normal n of f, times |n.d|, projected on axes kx, ky
Vector2i64 shiftOf( const Tri& f, const PreciseCutPoint& p, int kx, int ky )
{
    const auto n = exactNormal( f );
    const Vector3i64 a( p.seg[0].pt ), b( p.seg[1].pt );
    const auto d = b - a;
    const auto u = Vector3i64( p.wedge[0].pt ) + Vector3i64( p.wedge[1].pt ) - a - b;
    const auto nd = dot( n, d );
    const auto res = ( nd < 0 ? -nd : nd ) * u - ( nd < 0 ? -dot( n, u ) : dot( n, u ) ) * d;
    return { res[kx], res[ky] };
}

std::int64_t cross2( const Vector2i64& a, const Vector2i64& b )
{
    return a.x * b.y - a.y * b.x;
}

// whether direction y is strictly inside the angle below 180 degrees between directions x and z
bool insideAngle2( const Vector2i64& x, const Vector2i64& z, const Vector2i64& y )
{
    return ( cross2( x, y ) > 0 ) == ( cross2( x, z ) > 0 ) && ( cross2( z, y ) > 0 ) == ( cross2( z, x ) > 0 );
}

} // anonymous namespace

// Crossings of one segment ab with f defined alike, as of the edges of a multiple edge of another mesh, with different wedges (the third vertices
// of the triangles of the edges, which may share one of them): the predicates must agree with the exact model, where every such point is moved
// off their common position P by a tiny delta along the projection of its shift u (see shiftOf), reversed if the triangles of another of them
// are in the angle between its own ones, which this test finds from the directions of the cuts of f by the triangles; less must be a strict
// total order, and ccw must make a CC system, with the triangles where the first-order terms of the model vanish left to the expansion
// of the perturbation; also, two crossings of a contour from each point along the cuts by its triangles, as the boolean's contour
// goes there, must cross the ones from the other point exactly if the triangles of the two points interleave around ab (the sheets of
// the edges cross); with equal wedges, or without one, the predicates must fail
TEST( MRMesh, CutTrianglePredicatesDefinedAlike )
{
    RandomVerts rv( 11, 4 );
    CutTrianglePredicates preds;
    OrderStats orderStats;
    CcwStats ccwStats;
    int numSets = 0, numSideBySide = 0, numNested = 0, numInterleaved = 0, numSharedRay = 0, numThree = 0, numFirstOrderZero = 0;
    const FastInt256 scale( FastInt128( 1 ) << 100 ); // 1 / delta
    for ( int trial = 0; numSets < 400 / cTrialDivisor && trial < 20000; ++trial )
    {
        rv.newTrial();
        const Tri f = rv.tri();
        const auto n = exactNormal( f );
        const auto a = rv.vert(), b = rv.vert();
        if ( n == Vector3i64() || dot( n, Vector3i64( b.pt - a.pt ) ) == 0 || !doTriangleSegmentIntersect( { f[0], f[1], f[2], a, b } ) )
            continue;
        const auto [kx, ky] = projectionAxes( f );
        // two points defined alike, or three in every fourth set, the second one with a wedge vertex of the first one in every third set
        const int numAlike = numSets % 4 == 3 ? 3 : 2;
        std::vector<PreciseVertCoords> opp;
        for ( int i = 0; i < 2 * numAlike; ++i )
            opp.push_back( rv.vert() );
        const bool sharedRay = numSets % 3 == 1;
        if ( sharedRay )
            opp[2] = opp[0];
        // the direction of the cut of f by triangle abo from P; all of them must differ and not be opposite, so that no exact ties remain
        std::vector<Vector2i64> rays;
        for ( const auto& o : opp )
            rays.push_back( shiftOf( f, { .seg = { a, b }, .wedge = { o, o } }, kx, ky ) );
        bool generic = true;
        for ( int i = 0; i < int( opp.size() ); ++i )
            for ( int j = i + 1; j < int( opp.size() ); ++j )
                generic = generic && ( opp[i].id == opp[j].id || cross2( rays[i], rays[j] ) != 0 );
        for ( const auto& r : rays )
            generic = generic && r != Vector2i64();
        if ( !generic )
            continue;

        // the points defined alike, with the segment backward, the triangle rotated or reversed, or the wedge swapped in some of them
        std::vector<PreciseCutPoint> alike;
        for ( int k = 0; k < numAlike; ++k )
        {
            PreciseCutPoint p{ .seg = { a, b }, .tri = f, .wedge = { opp[2 * k], opp[2 * k + 1] } };
            if ( k % 2 == 1 )
                std::swap( p.seg[0], p.seg[1] );
            if ( k == 1 )
                std::rotate( p.tri.begin(), p.tri.begin() + 1, p.tri.end() );
            if ( k == 2 )
            {
                std::swap( p.tri[1], p.tri[2] );
                std::swap( p.wedge[0], p.wedge[1] );
            }
            alike.push_back( p );
        }
        // the shift of every point, reversed if the triangles of another one are in the angle between its own ones (shared or strictly inside)
        auto nestedIn = [&] ( int k, int j )
        {
            int numShared = 0;
            for ( int i : { 2 * j, 2 * j + 1 } )
            {
                if ( opp[i].id == opp[2 * k].id || opp[i].id == opp[2 * k + 1].id )
                    ++numShared;
                else if ( !insideAngle2( rays[2 * k], rays[2 * k + 1], rays[i] ) )
                    return false;
            }
            return numShared < 2;
        };
        std::vector<Vector2i64> shifts;
        for ( int k = 0; k < numAlike; ++k )
        {
            bool away = false;
            for ( int j = 0; j < numAlike; ++j )
                away = away || ( j != k && nestedIn( k, j ) );
            const auto s = shiftOf( f, alike[k], kx, ky );
            shifts.push_back( away ? -s : s );
        }
        bool distinct = true;
        for ( int k = 0; k < numAlike; ++k )
            for ( int j = k + 1; j < numAlike; ++j )
                distinct = distinct && shifts[k] != shifts[j];
        if ( !distinct || ( numAlike == 3 && cross2( shifts[1] - shifts[0], shifts[2] - shifts[0] ) == 0 ) )
            continue;
        if ( numAlike == 2 )
        {
            const bool in2 = insideAngle2( rays[0], rays[1], rays[2] ), in3 = insideAngle2( rays[0], rays[1], rays[3] );
            const bool interleaved = !sharedRay && in2 != in3;
            numInterleaved += interleaved;
            numNested += nestedIn( 0, 1 ) || nestedIn( 1, 0 );
            numSideBySide += !interleaved && !nestedIn( 0, 1 ) && !nestedIn( 1, 0 );
        }
        numSharedRay += sharedRay;
        numThree += numAlike == 3;
        ++numSets;

        // the cuts of f by the triangles abo and two other triangles; the crossing P of ab is replaced by the points defined alike,
        // marked on no cut, since the shifts move them off the cuts by the triangles of the others, which ccwByLines takes
        std::vector<Tri> tris;
        std::vector<int> rayTri; // the index in tris of the triangle of every wedge vertex
        for ( const auto& o : opp )
        {
            const auto it = std::find_if( tris.begin(), tris.end(), [&] ( const Tri& t ) { return t[2].id == o.id; } );
            rayTri.push_back( int( it - tris.begin() ) );
            if ( it == tris.end() )
                tris.push_back( { a, b, o } );
        }
        for ( int i = 0; i < 2; ++i )
            tris.push_back( rv.tri() );
        auto base = cutPoints( f, tris );
        const auto itP = std::find_if( base.defs.begin(), base.defs.end(), [&] ( const PreciseCutPoint& p )
        {
            return !p.isVertex() && ( ( p.seg[0].id == a.id && p.seg[1].id == b.id ) || ( p.seg[0].id == b.id && p.seg[1].id == a.id ) );
        } );
        ASSERT_TRUE( itP != base.defs.end() );
        const int iP = int( itP - base.defs.begin() );

        // the far end of the cut by the triangle of every wedge vertex
        std::vector<int> farEnd;
        for ( int i = 0; i < int( opp.size() ); ++i )
        {
            int end = -1;
            for ( int j = 0; j < int( base.defs.size() ); ++j )
                if ( j != iP && ( base.lines[j] & ( 8 << rayTri[i] ) ) )
                    end = j;
            EXPECT_GE( end, 0 );
            farEnd.push_back( end );
        }
        base.lines[iP] = 0;

        // the points with those defined alike at P and after the others, the first two of them in either order
        auto layout = [&] ( int order, std::vector<int>& ids )
        {
            auto res = base;
            ids = { iP };
            for ( int k = 1; k < numAlike; ++k )
            {
                ids.push_back( int( res.defs.size() ) );
                res.add( alike[k], 0 );
            }
            if ( order == 1 )
                std::swap( ids[0], ids[1] );
            for ( int k = 0; k < numAlike; ++k )
                res.defs[ids[k]] = alike[k];
            return res;
        };
        for ( int order = 0; order < 2; ++order )
        {
            std::vector<int> ids;
            const auto pts = layout( order, ids );
            const int num = int( pts.defs.size() );
            preds.reset( f );
            for ( int i = 0; i < num; ++i )
                preds.addPoint( VertId( i ), pts.defs[i] );
            ASSERT_FALSE( preds.failed() );

            // the exact positions, and the moved ones of the points defined alike: P + shift / ( |n.d| * scale )
            std::vector<std::optional<Fraction<FastInt256>>> pos;
            for ( const auto& d : pts.defs )
                pos.push_back( fractionOf<FastInt256>( d ) );
            const auto& common = *pos[iP];
            const auto nd = dot( n, Vector3i64( b.pt - a.pt ) );
            const FastInt256 den( common.d * FastInt256( nd < 0 ? -nd : nd ) * scale );
            std::vector<int> alikeOf( num, -1 );
            std::vector<Fraction<FastInt256>> moved( numAlike );
            for ( int k = 0; k < numAlike; ++k )
            {
                alikeOf[ids[k]] = k;
                auto& m = moved[k];
                m.d = den;
                for ( int c = 0; c < 3; ++c )
                    m.n[c] = FastInt256( common.n[c] * FastInt256( nd < 0 ? -nd : nd ) * scale );
                m.n[kx] = m.n[kx] + FastInt256( FastInt128( shifts[k].x ) * common.d );
                m.n[ky] = m.n[ky] + FastInt256( FastInt128( shifts[k].y ) * common.d );
            }
            auto compare = [&] ( int p, int q, int c ) -> std::optional<int>
            {
                if ( alikeOf[p] >= 0 && alikeOf[q] >= 0 )
                    return compareFractions( moved[alikeOf[p]], moved[alikeOf[q]], c );
                if ( !pos[p] || !pos[q] )
                    return {};
                return compareFractions( *pos[p], *pos[q], c );
            };
            auto orient = [&] ( int p, int q, int r )
            {
                const int numMoved = ( alikeOf[p] >= 0 ) + ( alikeOf[q] >= 0 ) + ( alikeOf[r] >= 0 );
                if ( numMoved < 2 )
                    return pos[p] && pos[q] && pos[r] ? orientFractions( *pos[p], *pos[q], *pos[r], kx, ky ) : 0;
                if ( numMoved == 2 )
                {
                    // the first-order term: cross( wy - wx, z - P ) for the points x, y defined alike and the other one z;
                    // zero if z - P is parallel to the difference of the shifts, where the expansion of the perturbation decides
                    const int z = alikeOf[p] < 0 ? p : ( alikeOf[q] < 0 ? q : r );
                    const int x = z == p ? q : p, y = z == r ? q : r;
                    if ( !pos[z] )
                        return 0;
                    auto toward = common;
                    toward.n[kx] = toward.n[kx] + FastInt256( FastInt128( shifts[alikeOf[y]].x - shifts[alikeOf[x]].x ) * common.d );
                    toward.n[ky] = toward.n[ky] + FastInt256( FastInt128( shifts[alikeOf[y]].y - shifts[alikeOf[x]].y ) * common.d );
                    if ( orientFractions( common, toward, *pos[z], kx, ky ) == 0 )
                    {
                        ++numFirstOrderZero;
                        return 0;
                    }
                }
                auto at = [&] ( int i ) { return alikeOf[i] >= 0 ? moved[alikeOf[i]] : *pos[i]; };
                return orientFractions( at( p ), at( q ), at( r ), kx, ky );
            };
            checkOrder( preds, f, pts, kx, ky, false, compare, orderStats );
            checkCcw( preds, pts, orient, 0, ccwStats );

            // the contour from the first two points along the cuts by their triangles, as the boolean's contour goes:
            // its pieces from one point cross those from the other one exactly if the triangles interleave
            if ( numAlike == 2 )
            {
                auto crosses = [&] ( int p, int pEnd, int q, int qEnd )
                {
                    auto ccw = [&] ( int x, int y, int z ) { return preds.ccw( VertId( x ), VertId( y ), VertId( z ) ); };
                    return ccw( p, pEnd, q ) != ccw( p, pEnd, qEnd ) && ccw( q, qEnd, p ) != ccw( q, qEnd, pEnd );
                };
                bool anyCross = false;
                for ( int i : { 0, 1 } )
                    for ( int j : { 2, 3 } )
                        if ( farEnd[i] >= 0 && farEnd[j] >= 0 && farEnd[i] != farEnd[j] )
                            anyCross = anyCross || crosses( ids[0], farEnd[i], ids[1], farEnd[j] );
                const bool in2 = insideAngle2( rays[0], rays[1], rays[2] ), in3 = insideAngle2( rays[0], rays[1], rays[3] );
                EXPECT_EQ( anyCross, !sharedRay && in2 != in3 ) << "trial " << trial;
                EXPECT_FALSE( preds.failed() );
            }
        }

        // with the same wedge, in either order, or without the wedge of one of the points, the predicates cannot tell them apart;
        // Debug takes one of the three cases in every third set, in turn, since each failure goes through all stages of the perturbation
        if ( numAlike == 2 )
        {
            std::vector<int> ids;
            const auto pts = layout( 0, ids );
            for ( int k = 0; k < 3; ++k )
            {
                if ( ( numSets + k ) % 9 != 0 && cTrialDivisor > 1 )
                    continue;
                auto p = alike[1];
                p.wedge = k == 0 ? alike[0].wedge : ( k == 1 ? std::array{ alike[0].wedge[1], alike[0].wedge[0] } : std::array<PreciseVertCoords, 2>{} );
                preds.reset( f );
                for ( int i = 0; i < int( pts.defs.size() ); ++i )
                    preds.addPoint( VertId( i ), i == ids[1] ? p : pts.defs[i] );
                EXPECT_FALSE( preds.failed() );
                (void)preds.less( VertId( ids[0] ), VertId( ids[1] ) );
                EXPECT_TRUE( preds.failed() );
            }
        }
    }
    EXPECT_EQ( numSets, 400 / cTrialDivisor );
    EXPECT_EQ( numThree, numSets / 4 );
    EXPECT_GE( numSideBySide, atLeast( 110, 17 ) );
    EXPECT_GE( numNested, atLeast( 85, 18 ) );
    EXPECT_GE( numInterleaved, atLeast( 55, 12 ) );
    EXPECT_GE( numSharedRay, atLeast( 110, 22 ) );
    EXPECT_GE( numFirstOrderZero, atLeast( 200, 45 ) );
    EXPECT_GE( orderStats.perturbed, atLeast( 320, 60 ) );
    EXPECT_GE( ccwStats.exact, atLeast( 110000, 21000 ) );
}

// an expansion of the perturbation of orient3d of its own, for the models of the tests: coordinate i of a vertex gets eps^( w_i * D ),
// w = 9, 3, 1 for x, y, z, with D growing so fast with the id that a term is keyed by the weights (the sums of w over its coordinates)
// of its vertices by rank, compared from the largest id down (see getPointDegrees), without the degrees themselves; at most 16 vertices,
// and a weight of a vertex in a term below 256
class SosModel
{
public:
    using Key = std::array<std::uint8_t, 16>;
    struct KeyLess
    {
        bool operator()( const Key& a, const Key& b ) const
        {
            for ( size_t i = a.size(); i-- > 0; )
                if ( a[i] != b[i] )
                    return a[i] < b[i];
            return false;
        }
    };
    using Poly = std::map<Key, std::int64_t, KeyLess>;
    using Vec = std::array<Poly, 3>;

    explicit SosModel( const std::vector<PreciseVertCoords>& verts )
    {
        for ( const auto& v : verts )
            ids_.push_back( v.id );
        std::sort( ids_.begin(), ids_.end() );
        ids_.erase( std::unique( ids_.begin(), ids_.end() ), ids_.end() );
        EXPECT_LE( ids_.size(), Key().size() );
    }

    Poly constant( std::int64_t c ) const
    {
        Poly res;
        if ( c != 0 )
            res[Key{}] = c;
        return res;
    }

    // the perturbed coordinates of v
    Vec coords( const PreciseVertCoords& v ) const
    {
        const auto rank = std::lower_bound( ids_.begin(), ids_.end(), v.id ) - ids_.begin();
        Vec res;
        for ( int i = 0; i < 3; ++i )
        {
            res[i] = constant( v.pt[i] );
            Key key{};
            key[rank] = std::uint8_t( i == 0 ? 9 : ( i == 1 ? 3 : 1 ) );
            res[i][key] = 1;
        }
        return res;
    }

    static Poly add( Poly a, const Poly& b, std::int64_t s = 1 )
    {
        for ( const auto& [k, c] : b )
            if ( ( a[k] += s * c ) == 0 )
                a.erase( k );
        return a;
    }
    static Poly mul( const Poly& a, const Poly& b )
    {
        Poly res;
        for ( const auto& [ka, ca] : a )
            for ( const auto& [kb, cb] : b )
            {
                auto k = ka;
                for ( size_t i = 0; i < k.size(); ++i )
                {
                    assert( k[i] + kb[i] < 256 );
                    k[i] = std::uint8_t( k[i] + kb[i] );
                }
                if ( ( res[k] += ca * cb ) == 0 )
                    res.erase( k );
            }
        return res;
    }
    static Vec add( const Vec& a, const Vec& b ) { return { add( a[0], b[0] ), add( a[1], b[1] ), add( a[2], b[2] ) }; }
    static Vec sub( const Vec& a, const Vec& b ) { return { add( a[0], b[0], -1 ), add( a[1], b[1], -1 ), add( a[2], b[2], -1 ) }; }
    static Vec scale( const Vec& a, const Poly& s ) { return { mul( a[0], s ), mul( a[1], s ), mul( a[2], s ) }; }
    static Poly dot( const Vec& a, const Vec& b ) { return add( add( mul( a[0], b[0] ), mul( a[1], b[1] ) ), mul( a[2], b[2] ) ); }
    static Vec cross( const Vec& a, const Vec& b )
    {
        return { add( mul( a[1], b[2] ), mul( a[2], b[1] ), -1 ), add( mul( a[2], b[0] ), mul( a[0], b[2] ), -1 ),
            add( mul( a[0], b[1] ), mul( a[1], b[0] ), -1 ) };
    }
    // the sign for infinitesimal eps: of the lowest term
    static int sign( const Poly& p ) { return p.empty() ? 0 : ( p.begin()->second < 0 ? -1 : 1 ); }

    // the sign of a * b - c * d, without the products: the products of their terms in the increasing order of the keys, which adding a key keeps,
    // up to the first key whose sum is not zero
    static int productsDiffSign( const Poly& a, const Poly& b, const Poly& c, const Poly& d )
    {
        struct Cursor
        {
            Key key;
            Poly::const_iterator x, y, yEnd;
            std::int64_t s = 1;
        };
        auto later = [] ( const Cursor& u, const Cursor& v ) { return KeyLess()( v.key, u.key ); };
        std::priority_queue<Cursor, std::vector<Cursor>, decltype( later )> heap( later );
        auto push = [&] ( Poly::const_iterator x, Poly::const_iterator y, Poly::const_iterator yEnd, std::int64_t s )
        {
            if ( y == yEnd )
                return;
            Key k = x->first;
            for ( size_t i = 0; i < k.size(); ++i )
            {
                assert( k[i] + y->first[i] < 256 );
                k[i] = std::uint8_t( k[i] + y->first[i] );
            }
            heap.push( { k, x, y, yEnd, s } );
        };
        for ( auto x = a.begin(); x != a.end(); ++x )
            push( x, b.begin(), b.end(), 1 );
        for ( auto x = c.begin(); x != c.end(); ++x )
            push( x, d.begin(), d.end(), -1 );
        while ( !heap.empty() )
        {
            const Key key = heap.top().key;
            std::int64_t sum = 0;
            while ( !heap.empty() && heap.top().key == key )
            {
                const auto u = heap.top();
                heap.pop();
                sum += u.s * u.x->second * u.y->second;
                push( u.x, std::next( u.y ), u.yEnd, u.s );
            }
            if ( sum != 0 )
                return sum < 0 ? -1 : 1;
        }
        return 0;
    }

private:
    std::vector<VertId> ids_;
};

// two crossings of one segment ab with f defined alike, as of the two edges of a multiple edge, with ab along a side of f
// (or of zero length on it) but with other vertex ids, so that n.d is zero before the perturbation and the shifts go along ab
// (see CutTrianglePredicates::shift_); wedges with other n.u, with the same n.u (where the perturbation of the wedge vertices decides),
// and sharing a vertex; also a segment off the sides with wedges whose difference is parallel to it, where the exact shifts are equal;
// for every segment that crosses f after the perturbation, less must be a strict total order without a failure, the same with the segment
// backward, the triangle rotated or reversed, or the wedge swapped in either point, and with f rotated; and less and ccw must agree
// with a model of the perturbed shifts of its own (see SosModel)
TEST( MRMesh, CutTrianglePredicatesDefinedAlikeAlongSide )
{
    const Tri f = { vert( 1, 0, 0, 0 ), vert( 3, 8, 0, 0 ), vert( 4, 0, 8, 0 ) };
    const auto [kx, ky] = projectionAxes( f );
    CutTrianglePredicates preds;
    OrderStats orderStats;
    CcwStats ccwStats;
    int numModel = 0, numChecks = 0;

    // the points defined alike, crossings of ab with wedges w0 and w1, with the vertices of f and another crossing
    auto check = [&] ( const PreciseVertCoords& a, const PreciseVertCoords& b, const std::array<PreciseVertCoords, 2>& w0,
        const std::array<PreciseVertCoords, 2>& w1 )
    {
        CutPoints pts;
        for ( int i = 0; i < 3; ++i )
            pts.add( vertexPoint( f[i] ), ( 1 << i ) | ( 1 << ( ( i + 2 ) % 3 ) ) );
        pts.add( { { vert( 20, 2, 1, -1 ), vert( 21, 2, 1, 1 ) }, f }, 0 );
        const int i0 = int( pts.defs.size() ), i1 = i0 + 1;
        pts.add( { .seg = { a, b }, .tri = f, .wedge = w0 }, 0 );
        pts.add( { .seg = { a, b }, .tri = f, .wedge = w1 }, 0 );
        const int num = int( pts.defs.size() );

        // the table of less with the points i0 and i1 in variants v0 and v1: bit 0 swaps the segment, bit 1 rotates the triangle,
        // bit 2 reverses it, bit 3 swaps the wedge; and with f rotated by r in reset
        auto variant = [] ( PreciseCutPoint p, int v )
        {
            if ( v & 1 )
                std::swap( p.seg[0], p.seg[1] );
            if ( v & 2 )
                std::rotate( p.tri.begin(), p.tri.begin() + 1, p.tri.end() );
            if ( v & 4 )
                std::swap( p.tri[1], p.tri[2] );
            if ( v & 8 )
                std::swap( p.wedge[0], p.wedge[1] );
            return p;
        };
        auto lessTable = [&] ( int v0, int v1, int r )
        {
            Tri g = f;
            std::rotate( g.begin(), g.begin() + r, g.end() );
            preds.reset( g );
            for ( int i = 0; i < num; ++i )
                preds.addPoint( VertId( i ), i == i0 ? variant( pts.defs[i], v0 ) : ( i == i1 ? variant( pts.defs[i], v1 ) : pts.defs[i] ) );
            EXPECT_FALSE( preds.failed() );
            std::vector<char> res( num * num );
            for ( int p = 0; p < num; ++p )
                for ( int q = 0; q < num; ++q )
                    res[p * num + q] = preds.less( VertId( p ), VertId( q ) );
            EXPECT_FALSE( preds.failed() ) << "seg " << a.id << " " << b.id << " wedges " << w0[0].id << w0[1].id << " " << w1[0].id << w1[1].id
                << " variants " << v0 << " " << v1 << " r " << r;
            return res;
        };
        const auto base = lessTable( 0, 0, 0 );
        for ( int v = 0; v < 16; ++v )
        {
            EXPECT_EQ( lessTable( v, 0, 0 ), base );
            EXPECT_EQ( lessTable( 0, v, 0 ), base );
            EXPECT_EQ( lessTable( v, v, 0 ), base );
        }
        for ( int r = 1; r < 3; ++r )
            EXPECT_EQ( lessTable( 0, 0, r ), base );

        // the model of the shifts by an expansion of the perturbation of its own (see SosModel): X1 - X0 = delta * F / ( n.d ) for the perturbed
        // normal n of f and d = b - a, with F = n x ( dU x d ), dU = u1 - u0 for the wedge vectors u = w0 + w1 - a - b, each reversed
        // if the triangles of the other point are in the angle of the point's ones (see CutTrianglePredicates::shift_); the sweep sees
        // the coordinate of the lower leading term, or both if they are equal (see sweepSigns); and the first-order term of the orientation
        // of X0, X1, z is cross( F, z - P ) / ( n.d ) for the perturbed position P of the points defined alike and z
        (void)lessTable( 0, 0, 0 );
        auto nestedIn = [&] ( const PreciseCutPoint& p, const PreciseCutPoint& q )
        {
            auto o = [&] ( const PreciseVertCoords& x, const PreciseVertCoords& y ) { return orient3d( { p.seg[0], p.seg[1], x, y } ); };
            int numShared = 0;
            for ( const auto& y : q.wedge )
            {
                if ( y.id == p.wedge[0].id || y.id == p.wedge[1].id )
                    ++numShared;
                else if ( o( p.wedge[0], y ) != o( p.wedge[0], p.wedge[1] ) || o( p.wedge[1], y ) != o( p.wedge[1], p.wedge[0] ) )
                    return false;
            }
            return numShared < 2;
        };
        const PreciseVertCoords s0 = vert( 20, 2, 1, -1 ), s1 = vert( 21, 2, 1, 1 );
        const SosModel m( { f[0], f[1], f[2], a, b, w0[0], w0[1], w1[0], w1[1], s0, s1 } );
        using M = SosModel;
        const auto f0 = m.coords( f[0] );
        const auto nf = M::cross( M::sub( m.coords( f[1] ), f0 ), M::sub( m.coords( f[2] ), f0 ) );
        const auto ca = m.coords( a ), cb = m.coords( b );
        const auto d = M::sub( cb, ca );
        auto wedgeVec = [&] ( int k )
        {
            const auto& p = pts.defs[k == 0 ? i0 : i1];
            const auto u = M::sub( M::sub( M::add( m.coords( p.wedge[0] ), m.coords( p.wedge[1] ) ), ca ), cb );
            return nestedIn( p, pts.defs[k == 0 ? i1 : i0] ) ? M::sub( {}, u ) : u;
        };
        const auto F = M::cross( nf, M::cross( M::sub( wedgeVec( 1 ), wedgeVec( 0 ) ), d ) );
        const int ndSign = M::sign( M::dot( nf, d ) );
        Vector2i dir( M::sign( F[kx] ), M::sign( F[ky] ) );
        if ( dir.x != 0 && dir.y != 0 )
        {
            if ( M::KeyLess()( F[kx].begin()->first, F[ky].begin()->first ) )
                dir.y = 0;
            else if ( M::KeyLess()( F[ky].begin()->first, F[kx].begin()->first ) )
                dir.x = 0;
        }
        if ( ndSign < 0 )
            dir = -dir;
        // the positions num / den: of a vertex, and of the crossing of segment st with f, ( vs * t - vt * s ) / ( vs - vt ) for v( x ) = n.( x - f0 )
        struct Pos
        {
            M::Vec num;
            M::Poly den;
        };
        auto vertexPos = [&] ( const PreciseVertCoords& v ) { return Pos{ m.coords( v ), m.constant( 1 ) }; };
        auto crossingPos = [&] ( const PreciseVertCoords& s, const PreciseVertCoords& t )
        {
            const auto cs = m.coords( s ), ct = m.coords( t );
            const auto vs = M::dot( nf, M::sub( cs, f0 ) ), vt = M::dot( nf, M::sub( ct, f0 ) );
            return Pos{ M::sub( M::scale( ct, vs ), M::scale( cs, vt ) ), M::add( vs, vt, -1 ) };
        };
        const auto P = crossingPos( a, b );
        const std::array<Pos, 4> known = { vertexPos( f[0] ), vertexPos( f[1] ), vertexPos( f[2] ), crossingPos( s0, s1 ) };
        // the sign of cross( X1 - X0, z - P ), with z - P = ( z.num * P.den - P.num * z.den ) / ( z.den * P.den ); Debug finds it
        // for the other crossing, whose polynomials are much longer, only in every fifth check, and leaves it unknown (zero) otherwise
        std::array<int, 4> crossSigns{};
        const int numKnownSigns = ++numChecks % cTrialDivisor == 0 ? 4 : 3;
        for ( int z = 0; z < numKnownSigns; ++z )
        {
            const auto& Z = known[z];
            const auto e = M::sub( M::scale( Z.num, P.den ), M::scale( P.num, Z.den ) );
            crossSigns[z] = ndSign * M::sign( Z.den ) * M::sign( P.den ) * M::productsDiffSign( F[kx], e[ky], F[ky], e[kx] );
        }

        std::vector<std::optional<Fraction<FastInt256>>> pos;
        for ( const auto& def : pts.defs )
            pos.push_back( fractionOf<FastInt256>( def ) );
        auto compare = [&] ( int p, int q, int c ) -> std::optional<int>
        {
            if ( p >= i0 && q >= i0 )
                return p == i0 ? -( c == kx ? dir.x : dir.y ) : ( c == kx ? dir.x : dir.y );
            if ( !pos[p] || !pos[q] )
                return {};
            return compareFractions( *pos[p], *pos[q], c );
        };
        auto orient = [&] ( int p, int q, int r )
        {
            const int numAlike = ( p >= i0 ) + ( q >= i0 ) + ( r >= i0 );
            if ( numAlike == 0 )
                return orientFractions( *pos[p], *pos[q], *pos[r], kx, ky );
            if ( numAlike == 1 )
                return 0;
            // rotate the triangle to z last, which keeps the orientation
            while ( r >= i0 )
                std::tie( p, q, r ) = std::tuple( q, r, p );
            const int s = crossSigns[r];
            numModel += s != 0;
            return p == i0 ? s : -s;
        };
        checkOrder( preds, f, pts, kx, ky, false, compare, orderStats );
        checkCcw( preds, pts, orient, 0, ccwStats );
        // the expansion of the perturbation on the triangles with at most one of the points defined alike, which it does not move
        for ( int p = 0; p < num; ++p )
            for ( int q = p + 1; q < num; ++q )
                for ( int r = q + 1; r < i1; ++r )
                    EXPECT_EQ( preds.ccwByPerturbation( VertId( p ), VertId( q ), VertId( r ) ), preds.ccw( VertId( p ), VertId( q ), VertId( r ) ) );
        EXPECT_FALSE( preds.failed() );
    };

    // segments along every side of f, f[s] + t / 4 * ( f[s+1] - f[s] ), which are integer since the coordinates of f are multiples of 8,
    // with ids below, between and above those of f, that cross f after the perturbation
    const PreciseVertCoords w[] = { vert( 10, 3, 5, 4 ), vert( 11, 5, -4, 3 ), vert( 12, 2, 3, -5 ), vert( 13, 6, -2, -2 ),
        vert( 14, 4, 6, 3 ), vert( 15, 1, -3, 12 ), vert( 16, -2, 5, 3 ) };
    const int wedges[][2][2] = { { { 0, 1 }, { 2, 3 } }, { { 0, 1 }, { 4, 3 } }, { { 0, 1 }, { 2, 5 } }, { { 0, 1 }, { 0, 3 } }, { { 0, 1 }, { 0, 6 } } };
    const int segIds[] = { 0, 2, 5, 6 };
    int numSegs = 0, numZeroLength = 0;
    for ( int s = 0; s < 3; ++s )
    {
        auto onSide = [&] ( int id, int t )
        {
            return PreciseVertCoords{ VertId( id ), ( f[s].pt * ( 4 - t ) + f[( s + 1 ) % 3].pt * t ) / 4 };
        };
        for ( int ia : segIds )
        for ( int ib : segIds )
        for ( int ta = -1; ta <= 5; ta += 2 )
        for ( int tb = -1; tb <= 5; tb += 2 )
        {
            const auto a = onSide( ia, ta ), b = onSide( ib, tb );
            if ( ia == ib || !doTriangleSegmentIntersect( { f[0], f[1], f[2], a, b } ) )
                continue;
            ++numSegs;
            numZeroLength += ta == tb;
            // Debug takes one of the five wedge sets with every segment, in turn
            for ( int k = 0; k < 5; ++k )
                if ( ( numSegs + k ) % cTrialDivisor == 0 )
                    check( a, b, { w[wedges[k][0][0]], w[wedges[k][0][1]] }, { w[wedges[k][1][0]], w[wedges[k][1][1]] } );
        }
    }
    EXPECT_GE( numSegs, 10 );
    EXPECT_GE( numZeroLength, 1 );

    // a segment off the sides, crossing f at ( 2, 2 ), with u1 - u0 parallel to d = ( 0, 2, 2 ), so that the exact shifts are equal
    // and only the perturbed ones differ; with the wedges in either order
    const PreciseVertCoords v0 = vert( 10, 5, 2, 3 ), v1 = vert( 11, -1, 2, 2 );
    const PreciseVertCoords v2 = vert( 12, 5, 3, 4 ), v3 = vert( 13, -1, 3, 3 );
    check( vert( 5, 2, 1, -1 ), vert( 6, 2, 3, 1 ), { v0, v1 }, { v2, v3 } );
    check( vert( 5, 2, 1, -1 ), vert( 6, 2, 3, 1 ), { v2, v3 }, { v0, v1 } );

    EXPECT_GT( numModel, 0 );
}

// Crossings of one segment ab with f defined alike, four with wedges and one without (as of a boundary edge), which has no shift: the second-order
// term of the triangle of two others with it takes it at their common position P, also by the perturbed shifts where the exact shifts of the two
// are parallel; with it last by index, as ccw takes the points of a triangle in that order and fails if one of the first two has no shift, all triangles
// of these points are decided, and ccw must agree with a model of the perturbed shifts of its own (see SosModel) and be consistent (see checkCcw)
TEST( MRMesh, CutTrianglePredicatesUnshiftedAlike )
{
    const Tri f = { vert( 0, 0, 0, 0 ), vert( 1, 8, 0, 0 ), vert( 2, 0, 8, 0 ) };
    const auto [kx, ky] = projectionAxes( f );
    // ab crosses f at P = ( 2, 1 ), and the wedges go from P along ( 4, 0 ) and ( 0, 4 ), ( 3, 1 ) and ( -1, 1 ), ( -3, -1 ) and ( 1, -3 ),
    // ( -3, 2 ) and ( -4, -2 ), none in the angle of another, so every point moves toward the sum of its two, the first two of them parallel
    const auto a = vert( 3, 2, 1, -1 ), b = vert( 4, 2, 1, 1 );
    const PreciseVertCoords w[] = { vert( 5, 6, 1, 1 ), vert( 6, 2, 5, 1 ), vert( 7, 5, 2, 1 ), vert( 8, 1, 2, 1 ),
        vert( 9, -1, 0, 1 ), vert( 10, 3, -2, 1 ), vert( 11, -1, 3, 1 ), vert( 12, -2, -1, 1 ) };
    CutPoints pts;
    for ( int k = 0; k < 4; ++k )
        pts.add( { .seg = { a, b }, .tri = f, .wedge = { w[2 * k], w[2 * k + 1] } }, 0 );
    pts.add( { .seg = { a, b }, .tri = f }, 0 );
    EXPECT_EQ( cross2( shiftOf( f, pts.defs[0], kx, ky ), shiftOf( f, pts.defs[1], kx, ky ) ), 0 );
    CutTrianglePredicates preds;
    preds.reset( f );
    for ( int i = 0; i < 5; ++i )
        preds.addPoint( VertId( i ), pts.defs[i] );
    EXPECT_FALSE( preds.failed() );

    // the model: every point with a wedge at P + delta * F / ( n.d ) for F = n x ( u x d ), with the perturbed normal n of f, d = b - a
    // and u = w0 + w1 - a - b (see shiftOf), and the last one at P, so the orientation is the sign of cross( Fq - Fp, Fr - Fp )
    const SosModel m( { f[0], f[1], f[2], a, b, w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7] } );
    using M = SosModel;
    const auto f0 = m.coords( f[0] );
    const auto nf = M::cross( M::sub( m.coords( f[1] ), f0 ), M::sub( m.coords( f[2] ), f0 ) );
    const auto ca = m.coords( a ), cb = m.coords( b );
    std::array<M::Vec, 5> shifts;
    for ( int k = 0; k < 4; ++k )
        shifts[k] = M::cross( nf, M::cross( M::sub( M::sub( M::add( m.coords( w[2 * k] ), m.coords( w[2 * k + 1] ) ), ca ), cb ), M::sub( cb, ca ) ) );
    CcwStats ccwStats;
    checkCcw( preds, pts, [&] ( int p, int q, int r )
    {
        const auto u = M::sub( shifts[q], shifts[p] ), v = M::sub( shifts[r], shifts[p] );
        return M::productsDiffSign( u[kx], v[ky], u[ky], v[kx] );
    }, 0, ccwStats );
    EXPECT_EQ( ccwStats.exact, 10 );
}

// The crossings of the cuts of f by other triangles in general position, which cross f in long segments, so that many of them cross:
// with coordinates in the whole range of 2^30, where the exact positions in 512-bit integers decide every pair and every triangle, and up
// to 2^20, where the rounded coordinates decide most of them; the predicates must agree with the exact positions, which the test finds
// as the crossings of the line of one segment with the plane of the other cut, the same from either segment, and every crossing must be
// on the segments of its cuts (see checkCrossings)
TEST( MRMesh, CutTrianglePredicatesCrossings )
{
    std::mt19937 gen( 11 );
    CutTrianglePredicates preds;
    OrderStats orderStats;
    CcwStats ccwStats;
    int numCrossings = 0, numWrong = 0;
    for ( int trial = 0; trial < 300 / cTrialDivisor; ++trial )
    {
        const int half = trial % 2 ? ( 1 << 30 ) - 1 : 1 << 20;
        const int tilt = half / 8;
        std::vector<int> ids( 15 );
        std::iota( ids.begin(), ids.end(), 0 );
        for ( size_t i = ids.size() - 1; i > 0; --i )
            std::swap( ids[i], ids[gen() % ( i + 1 )] );
        int nextId = 0;
        auto coord = [&] ( int from, int to ) { return from + int( gen() % std::uint32_t( to - from + 1 ) ); };
        auto vertex = [&] ( int x, int y, int z ) { return PreciseVertCoords{ VertId( ids[nextId++] ), Vector3i( x, y, z ) }; };
        // f over the half of the square below its diagonal, nearly in the plane z = 0, and the other triangles across it, with a vertex
        // on one side and two on the other over the part of the square inside f, so that their cuts cross f
        const Vector3i corners[3] = { { -half, -half, 0 }, { half, -half, 0 }, { -half, half, 0 } };
        Tri f;
        for ( int i = 0; i < 3; ++i )
        {
            const int z = coord( -tilt, tilt );
            f[i] = vertex( corners[i].x, corners[i].y, z );
        }
        std::vector<Tri> others;
        for ( int i = 0; i < 4; ++i )
        {
            Tri t;
            for ( int v = 0; v < 3; ++v )
            {
                const int x = coord( -half + tilt, -tilt );
                const int y = coord( -half + tilt, -tilt );
                const int z = coord( 2 * tilt, half );
                t[v] = vertex( x, y, ( v == 0 ) == ( i % 2 == 0 ) ? -z : z );
            }
            others.push_back( t );
        }
        auto pts = cutPoints( f, others );
        std::vector<std::optional<Fraction<FastInt512>>> pos;
        const auto crossings = addCrossings( preds, f, others, pts, pos );
        numCrossings += int( crossings.size() );
        checkSet<FastInt512>( preds, f, pts, orderStats, ccwStats, 10, pos );
        checkCrossings( preds, pts, crossings, numWrong );
    }
    EXPECT_EQ( numWrong, 0 );
    EXPECT_GE( numCrossings, atLeast( 120, 20 ) );
    EXPECT_EQ( orderStats.perturbed, 0 );
    EXPECT_EQ( ccwStats.perturbed, 0 );
    EXPECT_GE( ccwStats.exact, atLeast( 45000, 8000 ) );
    EXPECT_GE( ccwStats.exactNoLine, atLeast( 26000, 4500 ) );
    EXPECT_GE( ccwStats.byPerturbation, atLeast( 4500, 800 ) );
}

// The crossings of cuts on small grids (of 7 and 3 points per axis), where many points coincide before the perturbation: f is a large triangle
// in the plane z = 0 and the other triangles have their vertices in the planes z = -1 and z = 1, as in the layers of CutTrianglePredicatesGrid,
// so that the cuts go through the halves of grid points, many crossings coincide with one another (four planes through one point) and with
// the crossings of edges, many triangles of the points are on one line, and some cuts are on one line, so that only the perturbation
// tells where they cross; in every third set, two other triangles share an edge, whose cuts meet at its crossing; in the last sets,
// the vertices of f are on one line, with edges of three other triangles through one point of it; the predicates must be exact
// where the positions are known, consistent elsewhere (see checkSet), and every crossing must be on the segments of its cuts (see checkCrossings);
// no triangle is compared with the expansion of the perturbation, which takes seconds for some of the triangles with a crossing here
// (with a degenerate other triangle, whose two crossings of f coincide till the last stages), while CutTrianglePredicatesGrid compares the others
TEST( MRMesh, CutTrianglePredicatesCrossingsGrid )
{
    RandomVerts grid3( 12, 3 ), grid1( 13, 1 );
    CutTrianglePredicates preds;
    OrderStats orderStats;
    CcwStats ccwStats;
    int numCrossings = 0, numFlatCrossings = 0, numUnknown = 0, numWrong = 0;
    for ( int trial = 0; trial < 1000 / cTrialDivisor; ++trial )
    {
        const bool flat = trial >= 600 / cTrialDivisor;
        auto& rv = trial % 2 ? grid1 : grid3;
        rv.newTrial();
        Tri f = rv.tri();
        const Vector3i corners[3] = { { -5, -5, 0 }, { 11, -5, 0 }, { -5, 11, 0 } };
        const int step = rv.index( 2 ) + 1;
        for ( int i = 0; i < 3; ++i )
            f[i].pt = corners[i * step % 3];
        std::vector<Tri> others;
        for ( int i = 0; i < 4; ++i )
            others.push_back( rv.tri() );
        for ( auto& t : others )
            for ( auto& v : t )
                v.pt.z = 2 * rv.index( 2 ) - 1;
        if ( flat )
        {
            for ( auto& v : f )
                v.pt.y = v.pt.x;
            for ( int i = 0; i < 3; ++i )
                others[i][1].pt = Vector3i( 2, 2, 0 ) - others[i][0].pt;
        }
        if ( trial % 3 == 0 )
        {
            others[1][0] = others[0][1];
            others[1][1] = others[0][0];
        }
        auto pts = cutPoints( f, others );
        std::vector<std::optional<Fraction<FastInt512>>> pos;
        const auto crossings = addCrossings( preds, f, others, pts, pos );
        ( flat ? numFlatCrossings : numCrossings ) += int( crossings.size() );
        for ( const auto& c : crossings )
            numUnknown += !pos[c.x];
        checkSet<FastInt512>( preds, f, pts, orderStats, ccwStats, 0, pos );
        checkCrossings( preds, pts, crossings, numWrong );
    }
    EXPECT_EQ( numWrong, 0 );
    EXPECT_GE( numCrossings, atLeast( 160, 25 ) );
    EXPECT_GE( numFlatCrossings, atLeast( 40, 6 ) );
    EXPECT_GE( numUnknown, atLeast( 1, 0 ) );
    EXPECT_GE( orderStats.perturbed, atLeast( 430, 70 ) );
    EXPECT_GE( orderStats.perturbedOnCut, atLeast( 210, 35 ) );
    EXPECT_GE( ccwStats.perturbed, atLeast( 850, 140 ) );
    EXPECT_GE( ccwStats.lines, atLeast( 4000, 700 ) );
}

// Two boxes of another mesh that overlap, as in a self-intersecting mesh B of a boolean, cut a triangle f across them; the cuts come
// from the triangles of the faces of the boxes: the two triangles of one face meet at the crossing of their common diagonal, and the faces
// of the two boxes in one plane (y = 0 here) give cuts on one line, whose crossings only the perturbation gives, as the limits of the crossings
// of the perturbed cuts; f is in the plane z = 0 or tilted, and the ids come in random orders; the predicates must be consistent (see checkSet),
// and every crossing must be on the segments of its cuts (see checkCrossings)
TEST( MRMesh, CutTrianglePredicatesCrossingsBoxes )
{
    std::mt19937 gen( 14 );
    CutTrianglePredicates preds;
    OrderStats orderStats;
    CcwStats ccwStats;
    int numCrossings = 0, numUnknown = 0, numWrong = 0, numSets = 0;
    for ( int dx = 0; dx <= 4; ++dx )
        for ( int face = 0; face < 3; ++face )
            for ( int tilted = 0; tilted < 2; ++tilted )
                for ( int rep = 0; rep < 8 / cTrialDivisor + 1; ++rep )
                {
                    std::vector<int> ids( 16 );
                    std::iota( ids.begin(), ids.end(), 0 );
                    for ( size_t i = ids.size() - 1; i > 0; --i )
                        std::swap( ids[i], ids[gen() % ( i + 1 )] );
                    int nextId = 0;
                    auto vertex = [&] ( int x, int y, int z ) { return PreciseVertCoords{ VertId( ids[nextId++] ), Vector3i( x, y, z ) }; };
                    const Tri f = { vertex( -5, -5, -tilted ), vertex( 11, -5, 0 ), vertex( -5, 11, tilted ) };
                    // a face of box [x0, x0 + 4] x [0, 4] x [-2, 2] as two triangles with a common diagonal: the face y = 0,
                    // or x = x0 + 4 (face 1), or the face x = x0 (face 2) of the second box
                    auto boxFace = [&] ( int x0, bool alongX, int at )
                    {
                        std::array<PreciseVertCoords, 4> q;
                        for ( int i = 0; i < 4; ++i )
                        {
                            const int u = i == 1 || i == 2 ? 4 : 0, z = i >= 2 ? 2 : -2;
                            q[i] = alongX ? vertex( x0 + u, at, z ) : vertex( at, u, z );
                        }
                        return std::array<Tri, 2>{ Tri{ q[0], q[1], q[2] }, Tri{ q[0], q[2], q[3] } };
                    };
                    const auto a = boxFace( 0, true, 0 );
                    const auto b = face == 0 ? boxFace( dx, true, 0 ) : boxFace( 0, false, face == 1 ? dx : 4 - dx );
                    const std::vector<Tri> others = { a[0], a[1], b[0], b[1] };
                    auto pts = cutPoints( f, others );
                    std::vector<std::optional<Fraction<FastInt512>>> pos;
                    const auto crossings = addCrossings( preds, f, others, pts, pos );
                    numCrossings += int( crossings.size() );
                    for ( const auto& c : crossings )
                        numUnknown += !pos[c.x];
                    checkSet<FastInt512>( preds, f, pts, orderStats, ccwStats, 3, pos );
                    checkCrossings( preds, pts, crossings, numWrong );
                    ++numSets;
                }
    EXPECT_EQ( numWrong, 0 );
    EXPECT_GE( numSets, 60 );
    EXPECT_GE( numCrossings, numSets / 3 );
    EXPECT_GE( numUnknown, numSets / 10 );
    EXPECT_GE( orderStats.perturbed, 2 * numSets );
    EXPECT_GE( ccwStats.lines, 15 * numSets );
    EXPECT_GE( ccwStats.byPerturbation, 30 * numSets );
}

// The rules of the crossings of two cuts on hand-made sets: three cuts through one point, whose three crossings coincide, so that only
// the sides of the planes, perturbed, order them (the same as the expansion of the perturbation); the points of one cut, a crossing among them,
// bulging to the left of the cut; and the definitions that make addPoint fail
TEST( MRMesh, CutTrianglePredicatesCrossingRules )
{
    const Tri f = { vert( 0, -8, -8, 0 ), vert( 1, 16, -8, 0 ), vert( 2, -8, 16, 0 ) };
    // vertical planes through ( 1, 1, 0 ): x = 1 (with a triangle crossing two sides of f), y = 1 and x + y = 2
    const Tri p = { vert( 10, 1, -30, -1 ), vert( 11, 1, 30, -1 ), vert( 12, 1, 0, 1 ) };
    const Tri q = { vert( 13, -6, 1, -1 ), vert( 14, 6, 1, -1 ), vert( 15, 0, 1, 1 ) };
    const Tri r = { vert( 16, -4, 6, -1 ), vert( 17, 6, -4, -1 ), vert( 18, 1, 1, 1 ) };
    auto crossing = [] ( const Tri& a, const Tri& b )
    {
        PreciseCutPoint x;
        x.tri = a;
        x.tri2 = b;
        return x;
    };
    CutTrianglePredicates preds;
    preds.reset( f );
    for ( int i = 0; i < 3; ++i )
        preds.addPoint( VertId( i ), vertexPoint( f[i] ) );
    preds.addPoint( 3_v, crossing( p, q ) );
    preds.addPoint( 4_v, crossing( r, p ) );
    preds.addPoint( 5_v, crossing( q, r ) );
    // the crossings of the sides of f with p, at its ends
    preds.addPoint( 6_v, { { f[0], f[1] }, p } );
    preds.addPoint( 7_v, { { f[1], f[2] }, p } );
    EXPECT_FALSE( preds.failed() );
    for ( int a = 3; a < 6; ++a )
        for ( int b = 3; b < 6; ++b )
            if ( a != b )
            {
                ASSERT_NO_FATAL_FAILURE( checkDirection( preds, VertId( a ), VertId( b ), preds.directionByPerturbation( VertId( a ), VertId( b ) ) ) );
            }
    // the three crossings make a triangle by the perturbation, whose orientation the sides of the planes decide: two of them are on a cut
    const bool c = preds.ccw( 3_v, 4_v, 5_v );
    EXPECT_EQ( preds.ccwByLines( 3_v, 4_v, 5_v ), c );
    EXPECT_EQ( preds.ccwByPerturbation( 3_v, 4_v, 5_v ), c );
    EXPECT_EQ( preds.ccw( 4_v, 5_v, 3_v ), c );
    EXPECT_EQ( preds.ccw( 4_v, 3_v, 5_v ), !c );
    // the crossings on the cut by p between its ends 6 and 7, all bulging to the left of the cut in the direction of the sweep along it,
    // here +y from 6 to 7, as the points of a side bulge inward: so the triangles of three of them are counterclockwise if they come
    // against that direction
    EXPECT_TRUE( preds.less( 6_v, 3_v ) == preds.less( 3_v, 7_v ) );
    for ( VertId x : { 3_v, 4_v } )
    {
        EXPECT_EQ( preds.ccwByLines( 6_v, x, 7_v ), false );
        EXPECT_EQ( preds.ccw( 6_v, x, 7_v ), false );
        EXPECT_EQ( preds.ccw( 7_v, x, 6_v ), true );
        EXPECT_EQ( preds.ccw( x, 7_v, 6_v ), false );
    }
    const bool along = preds.less( 3_v, 4_v ) == preds.less( 6_v, 7_v ); // 3 before 4 from 6 to 7
    EXPECT_EQ( preds.ccw( 6_v, 3_v, 4_v ), !along );
    EXPECT_EQ( preds.ccw( 7_v, 3_v, 4_v ), !along );
    EXPECT_EQ( preds.ccw( 7_v, 4_v, 3_v ), along );
    EXPECT_FALSE( preds.failed() );

    // the definitions that make addPoint fail: a triangle twice (also with its vertices in another order), a triangle with two vertices of f
    // (whose cut is a side), f itself, repeated ids in a triangle, and two cuts by triangles through a vertex of f, as two folds from it,
    // whose crossing is that vertex also after the perturbation, also with a common edge from that vertex, at either end of the edge, whose
    // crossing with f is that vertex too (while the crossing of two cuts by triangles with a common edge is otherwise that of the edge moved
    // along them, see CutTrianglePredicatesDeltaCrossing)
    const auto e = vert( 24, 2, -2, 2 );
    const PreciseCutPoint broken[] =
    {
        crossing( p, p ),
        crossing( p, { p[1], p[2], p[0] } ),
        crossing( p, { f[0], f[1], vert( 19, 0, 0, 5 ) } ),
        crossing( f, p ),
        crossing( p, { q[0], q[1], q[0] } ),
        crossing( { f[0], vert( 20, -2, -4, 2 ), vert( 21, -4, -2, -2 ) }, { vert( 22, 2, -6, 1 ), f[0], vert( 23, -4, 2, -1 ) } ),
        crossing( { f[0], e, vert( 25, 4, -6, -1 ) }, { e, f[0], vert( 26, -6, 4, -1 ) } ),
        crossing( { e, f[1], vert( 25, 4, -6, -1 ) }, { f[1], vert( 26, -6, 4, -1 ), e } ),
    };
    for ( const auto& x : broken )
    {
        preds.reset( f );
        for ( int i = 0; i < 3; ++i )
            preds.addPoint( VertId( i ), vertexPoint( f[i] ) );
        EXPECT_FALSE( preds.failed() );
        preds.addPoint( 3_v, x );
        EXPECT_TRUE( preds.failed() );
    }

    // two cuts on one line before the perturbation, by the planes of pa and qa in x + z = 3, whose crossing goes to infinity as the perturbation
    // vanishes: vertex 30 of pa, of the smallest id, tilts pa about its other edge, which is parallel to g, so that the cuts stay parallel
    // at the first stage, while their crossing goes to infinity, and the next stage, which tilts qa by vertex 31, does not bring it back,
    // though it makes a finite crossing of pa and the tilted qa alone; so addPoint fails
    const Tri g = { vert( 40, -8, -8, 0 ), vert( 41, 40, -8, 0 ), vert( 42, -8, 40, 0 ) };
    const Tri pa = { vert( 30, 4, 0, -1 ), vert( 32, 2, -10, 1 ), vert( 33, 2, 30, 1 ) };
    const Tri qa = { vert( 31, 2, 20, 1 ), vert( 34, 4, 25, -1 ), vert( 35, 1, 12, 2 ) };
    preds.reset( g );
    for ( int i = 0; i < 3; ++i )
        preds.addPoint( VertId( i ), vertexPoint( g[i] ) );
    EXPECT_FALSE( preds.failed() );
    preds.addPoint( 3_v, crossing( pa, qa ) );
    EXPECT_TRUE( preds.failed() );
}

// Two crossings P1 and P2 of a multiple edge ab with f, defined alike (see CutTrianglePredicatesDefinedAlike), are on the cut by a triangle t
// of that edge with the other end R of the cut and its crossing X with another cut: the shifts of P1 and P2, by which only they differ, decide
// the triangles of them with a third point of the cut by their first-order term before the bulge of the points of a cut with a crossing among them,
// which the shifts are infinitely smaller than, so the triangle with X has the orientation of the one with R, which is on the same side of P;
// with the wedge of P2 interleaved with that of P1 (where the bulge would give the other orientation), side by side, nested in it (which reverses
// the shift of P1), and with a common vertex (which reverses the shift of P2, here along the cut, so that the perturbation of the cut decides);
// ccw must be consistent (see checkCcw)
TEST( MRMesh, CutTrianglePredicatesDefinedAlikeOnCut )
{
    const Tri f = { vert( 0, -16, -16, 0 ), vert( 1, 32, -16, 0 ), vert( 2, -16, 32, 0 ) };
    // ab crosses f at P = ( 1, 1 ), and t = abo cuts f along y = 1 from P to R = ( 5, 1 ), the crossing of edge ao, through X = ( 3, 1 ),
    // its crossing with the cut by u in the plane x = 3; the wedge of P1 is o and o2, whose triangles with ab go from P along +x and +y
    const auto a = vert( 3, 1, 1, -1 ), b = vert( 4, 1, 1, 1 ), o = vert( 5, 9, 1, 1 ), o2 = vert( 6, 1, 9, 1 );
    const Tri t = { a, b, o };
    const Tri u = { vert( 7, 3, -4, -1 ), vert( 8, 3, 6, -1 ), vert( 9, 3, 1, 1 ) };
    struct Case
    {
        std::array<PreciseVertCoords, 2> wedge; // of P2
        int ccw = 0; // of P1, P2 and a point of the cut ahead of P, from the first-order term: 1 or -1, or 0 if the perturbation decides
    };
    const Case cases[] =
    {
        { { vert( 10, 17, -15, 2 ), vert( 11, 9, 9, -2 ) }, 1 }, // interleaved
        { { vert( 10, 5, 17, 2 ), vert( 11, -15, -3, -2 ) }, -1 }, // interleaved
        { { vert( 10, -15, 9, 2 ), vert( 11, -7, -15, -2 ) }, 1 }, // side by side
        { { vert( 10, 9, 3, 2 ), vert( 11, 3, 9, -2 ) }, -1 }, // nested
        { { vert( 10, 17, -15, 2 ), o2 }, 0 }, // with a common vertex
    };
    CutTrianglePredicates preds;
    CcwStats ccwStats;
    for ( const auto& c : cases )
    {
        auto pts = cutPoints( f, {} );
        // P1 and P2, marked on no cut, since their shifts move them off the cut by t (see CutTrianglePredicatesDefinedAlike), R, the ends
        // of the cut by u and X
        pts.add( { .seg = { a, b }, .tri = f, .wedge = { o, o2 } }, 0 );
        pts.add( { .seg = { b, a }, .tri = f, .wedge = c.wedge }, 0 );
        pts.add( { .seg = { a, o }, .tri = f }, cutBit( 0 ) );
        pts.add( { .seg = { u[0], u[2] }, .tri = f }, cutBit( 1 ) );
        pts.add( { .seg = { u[1], u[2] }, .tri = f }, cutBit( 1 ) );
        pts.add( { .tri = t, .tri2 = u }, cutBit( 0 ) | cutBit( 1 ) );
        const int n = int( pts.defs.size() );
        std::vector<std::optional<Fraction<std::int64_t>>> pos;
        for ( const auto& d : pts.defs )
            pos.push_back( fractionOf<std::int64_t>( d ) );
        pos[8] = Fraction<std::int64_t>{ { 3, 1, 0 }, 1 };
        preds.reset( f );
        for ( int i = 0; i < n; ++i )
            preds.addPoint( VertId( i ), pts.defs[i] );
        ASSERT_FALSE( preds.failed() );
        // the exact orientations of the triangles with at most one of P1 and P2, at P
        checkCcw( preds, pts, [&] ( int p, int q, int r )
        {
            const int numAlike = ( p == 3 || p == 4 ) + ( q == 3 || q == 4 ) + ( r == 3 || r == 4 );
            return numAlike < 2 ? orientFractions( *pos[p], *pos[q], *pos[r], 0, 1 ) : 0;
        }, 0, ccwStats );
        const bool withR = preds.ccw( 3_v, 4_v, 5_v );
        if ( c.ccw != 0 )
        {
            EXPECT_EQ( withR, c.ccw > 0 );
        }
        EXPECT_EQ( preds.ccw( 3_v, 4_v, 8_v ), withR );
        EXPECT_EQ( preds.ccwByLines( 3_v, 4_v, 8_v ), withR );
        EXPECT_EQ( preds.ccwByLines( 8_v, 4_v, 3_v ), !withR );
        EXPECT_FALSE( preds.failed() );
    }
}

namespace
{

// whether the cuts from XP to R and from XQ to RQ cross as ccw sees them; if so, their crossing Y at the common edge of the cuts
// must be between XP and R and between XQ and RQ along the sweep, as the boolean's sweep needs it
bool crossesAtY( const CutTrianglePredicates& preds, int xp, int r, int xq, int rq, int y )
{
    auto ccw = [&] ( int i, int j, int k ) { return preds.ccw( VertId( i ), VertId( j ), VertId( k ) ); };
    auto less = [&] ( int i, int j ) { return preds.less( VertId( i ), VertId( j ) ); };
    const bool res = ccw( xp, r, xq ) != ccw( xp, r, rq ) && ccw( xq, rq, xp ) != ccw( xq, rq, r );
    if ( res )
    {
        EXPECT_EQ( less( xp, y ), less( y, r ) );
        EXPECT_EQ( less( xq, y ), less( y, rq ) );
    }
    EXPECT_FALSE( preds.failed() );
    return res;
}

} // anonymous namespace

// The crossing Y of the cuts by triangles P = abo and Q = abw of a multiple edge ab with f, defined alike with the crossings XP and XQ
// of its edges with the wedges o, o2 and w, w2 (see CutTrianglePredicates::shift_), with the end R of the cut by P, its crossing X
// with the cut by u, the ends of that cut and the end RQ of the cut by Q: Y moves from XP along the cut by P, and from XQ along the cut by Q,
// so the side of a point off the line of that cut decides the triangle of the two with it, and with a point of the line, the bulge
// of the line with X on it; ccw must be consistent (see checkCcw), the same for Y with its cuts swapped or rotated, and with all coordinates
// scaled to near 2^30; less must order XP, XQ and Y as the model of the shifts (see shiftOf) where Y is the crossing of the lines of the cuts
// through the shifted XP and XQ: with interleaved wedges, whose shifted cuts from XP and XQ cross at Y, between XP and R and between XQ and RQ,
// and with the wedge of XQ in the angle of that of XP, which reverses the shift of XP; also with P and Q in one plane, where only
// the perturbation turns the cuts apart; and the multiple edge in the plane of f, also of zero length, and f with a zero normal,
// where only the perturbation gives the shifts and the cuts, with the ids that make ab cross f after it, with ccw consistent;
// without the model (P and Q in one plane, on both sides of ab or overlapping, and the degenerate edges), Y must be between the ends
// of the cuts where ccw finds them crossing, as with the model, which some of them, as the overlapping P and Q, must give
TEST( MRMesh, CutTrianglePredicatesDeltaCrossing )
{
    struct Case
    {
        Vector3i o2, w, w2;
        bool crossing = false; // whether the shifted cuts cross, from XP to R and from XQ to RQ
        bool parallel = false; // whether P and Q are in one plane, where the model of the shifts has no crossing of the cuts
    };
    const Case cases[] =
    {
        { { -11, 8, 2 }, { 1, 9, 1 }, { 7, -10, -2 }, true }, // interleaved
        { { -11, 8, 2 }, { 1, 9, 1 }, { 6, 8, -2 } }, // nested
        { { -11, 8, 2 }, { -7, 1, 1 }, { 7, -10, -2 }, false, true }, // in one plane
        { { -11, 8, 2 }, { 7, 1, 1 }, { 2, 9, -2 }, false, true }, // in one plane, overlapping
    };
    int numInOnePlane = 0; // tables with P and Q in one plane where the cuts cross
    // the table of ccw for the points with the coordinates x and y times m and z times mz, and with Y by the cuts in the order of variant
    auto table = [&] ( const Case& c, int m, int mz, int variant, CcwStats& ccwStats )
    {
        auto v = [&] ( int id, const Vector3i& p ) { return vert( id, p.x * m, p.y * m, p.z * mz ); };
        const Tri f = { v( 0, { -16, -16, 0 } ), v( 1, { 32, -16, 0 } ), v( 2, { -16, 32, 0 } ) };
        // ab crosses f at ( 1, 1 ); P cuts f along y = 1 to R = ( 5, 1 ) through X = ( 3, 1 ), and Q along x = 1 to RQ = ( 1, 5 ),
        // or in the plane of P along y = 1 to RQ = ( -3, 1 ), or to RQ = ( 4, 1 ) overlapping P
        const auto a = v( 3, { 1, 1, -1 } ), b = v( 4, { 1, 1, 1 } ), o = v( 5, { 9, 1, 1 } ), o2 = v( 6, c.o2 );
        const auto w = v( 7, c.w ), w2 = v( 8, c.w2 );
        const Tri p = { a, b, o }, q = { a, b, w };
        const Tri u = { v( 9, { 3, -4, -1 } ), v( 10, { 3, 6, -1 } ), v( 11, { 3, 1, 1 } ) };
        auto pts = cutPoints( f, {} );
        // XP, XQ and Y, marked on no cut, since their shifts move them off the cuts
        pts.add( { .seg = { a, b }, .tri = f, .wedge = { o, o2 } }, 0 );
        pts.add( { .seg = { b, a }, .tri = f, .wedge = { w, w2 } }, 0 );
        const PreciseCutPoint ys[] = { { .tri = p, .tri2 = q }, { .tri = q, .tri2 = p }, { .tri = { b, o, a }, .tri2 = { w, a, b } } };
        pts.add( ys[variant], 0 );
        pts.add( { .seg = { a, o }, .tri = f }, cutBit( 0 ) );
        pts.add( { .tri = p, .tri2 = u }, cutBit( 0 ) | cutBit( 2 ) );
        pts.add( { .seg = { u[0], u[2] }, .tri = f }, cutBit( 2 ) );
        pts.add( { .seg = { u[1], u[2] }, .tri = f }, cutBit( 2 ) );
        pts.add( { .seg = { a, w }, .tri = f }, cutBit( 1 ) );
        const int n = int( pts.defs.size() );
        std::vector<std::optional<Fraction<FastInt256>>> pos;
        for ( const auto& def : pts.defs )
            pos.push_back( fractionOf<FastInt256>( def ) );
        pos[5] = pos[3]; // Y is at ( 1, 1 ) before the shifts
        pos[7] = Fraction<FastInt256>{ { FastInt256( 3 * m ), FastInt256( m ), FastInt256( 0 ) }, FastInt256( 1 ) };
        CutTrianglePredicates preds;
        preds.reset( f );
        for ( int i = 0; i < n; ++i )
            preds.addPoint( VertId( i ), pts.defs[i] );
        EXPECT_FALSE( preds.failed() );
        // the exact orientations of the triangles with at most one of XP, XQ and Y, at ( 1, 1 )
        checkCcw( preds, pts, [&] ( int i, int j, int k )
        {
            const int numAlike = ( i >= 3 && i <= 5 ) + ( j >= 3 && j <= 5 ) + ( k >= 3 && k <= 5 );
            return numAlike < 2 ? orientFractions( *pos[i], *pos[j], *pos[k], 0, 1 ) : 0;
        }, 0, ccwStats );
        // the side of the line of the cut decides, the same for all points on one side of it: of y = 1 for P, and of x = 1 for Q
        // (or y = 1 in the plane of P)
        for ( int k = 0; k < 2; ++k )
        {
            const int axis = k == 0 || c.parallel ? 1 : 0;
            int numOff = 0, numAgree = 0;
            for ( int z = 0; z < n; ++z )
            {
                const int side = z < 3 || z > 5 ? compareFractions( *pos[z], *pos[3], axis ) : 0;
                numOff += side != 0;
                numAgree += side != 0 && preds.ccw( VertId( 3 + k ), 5_v, VertId( z ) ) == ( side > 0 );
            }
            EXPECT_GE( numOff, 5 );
            EXPECT_TRUE( numAgree == 0 || numAgree == numOff );
        }
        // on the line, the bulge
        EXPECT_EQ( preds.ccw( 3_v, 5_v, 6_v ), preds.ccw( 3_v, 5_v, 7_v ) );
        // Y between the ends of the cuts where they cross, which the model below must give where it applies
        const bool crosses = crossesAtY( preds, 3, 6, 4, 10, 5 );
        numInOnePlane += c.parallel && crosses;
        if ( m == 1 && !c.parallel )
        {
            // the model: the shifts sP and sQ of XP and XQ, the first one reversed if the triangles of XQ are in its angle, and the other way round,
            // and Y = XP + alpha * tP = XQ + beta * tQ for the directions tP and tQ of the cuts by P and Q from ( 1, 1 ) toward o and w
            const auto [kx, ky] = projectionAxes( f );
            auto ray = [&] ( const PreciseVertCoords& x ) { return shiftOf( f, { .seg = { a, b }, .wedge = { x, x } }, kx, ky ); };
            const Vector2i64 rays[] = { ray( o ), ray( o2 ), ray( w ), ray( w2 ) };
            auto shift = [&] ( int k )
            {
                const bool nested = insideAngle2( rays[2 * k], rays[2 * k + 1], rays[2 - 2 * k] ) && insideAngle2( rays[2 * k], rays[2 * k + 1], rays[3 - 2 * k] );
                const auto s = shiftOf( f, pts.defs[3 + k], kx, ky );
                return nested ? -s : s;
            };
            const auto tP = rays[0], tQ = rays[2], ds = shift( 1 ) - shift( 0 );
            const int alpha = sgn( cross2( ds, tQ ) ) * sgn( cross2( tP, tQ ) ), beta = sgn( cross2( ds, tP ) ) * sgn( cross2( tP, tQ ) );
            EXPECT_TRUE( alpha != 0 && beta != 0 );
            auto forward = [] ( const Vector2i64& d ) { return d.x != 0 ? d.x > 0 : d.y > 0; };
            EXPECT_EQ( preds.less( 3_v, 4_v ), forward( ds ) );
            EXPECT_EQ( preds.less( 3_v, 5_v ), forward( alpha > 0 ? tP : -tP ) );
            EXPECT_EQ( preds.less( 4_v, 5_v ), forward( beta > 0 ? tQ : -tQ ) );
            EXPECT_EQ( c.crossing, alpha > 0 && beta > 0 );
            EXPECT_EQ( crosses, c.crossing );
        }
        std::vector<char> res;
        for ( int i = 0; i < n; ++i )
            for ( int j = 0; j < n; ++j )
                for ( int k = 0; k < n; ++k )
                    res.push_back( i != j && j != k && k != i && preds.ccw( VertId( i ), VertId( j ), VertId( k ) ) );
        EXPECT_FALSE( preds.failed() );
        return res;
    };
    CcwStats ccwStats;
    for ( const auto& c : cases )
    {
        const auto base = table( c, 1, 1, 0, ccwStats );
        if ( &c == &cases[3] && cTrialDivisor > 1 )
            continue; // Debug takes the overlapping P and Q only as they are, since their tables are slow there
        for ( int variant = 1; variant < 3; ++variant )
            EXPECT_EQ( table( c, 1, 1, variant, ccwStats ), base );
        EXPECT_EQ( table( c, ( 1 << 25 ) - 1, ( 1 << 29 ) - 1, 0, ccwStats ), base );
    }

    // the wedges o, o2, w, w2 of DefinedAlikeAlongSide, and two sets that interleave around ab with other projections of their wedge vectors
    // along ab, so that the shifted cuts cross, made for ab of zero length at ( 2, 0, 0 ) and for ab from ( 12, -1, -1 ) to ( 12, 1, 1 ) across
    // the flat f; every segment takes all of them, and the cuts must cross with some
    const std::array<Vector3i, 4> wedgeSets[] = { { Vector3i( 3, 5, 4 ), Vector3i( 5, -4, 3 ), Vector3i( 2, 3, -5 ), Vector3i( 6, -2, -2 ) },
        { Vector3i( 3, 5, 4 ), Vector3i( -2, -2, 3 ), Vector3i( -1, 4, -5 ), Vector3i( 6, -5, -2 ) },
        { Vector3i( 13, 3, 4 ), Vector3i( 10, -3, -5 ), Vector3i( 11, 3, 4 ), Vector3i( 14, -3, -5 ) } };
    // the multiple edge in the plane of f along a side, of zero length or not, and f with a zero normal, with the vertices of f, XP, XQ, Y
    // and the other points of the cuts by P and Q, where only the perturbation gives the shifts and the cuts and no model the order:
    // ccw must be consistent (see checkCcw), and Y between the ends of the cuts where they cross (see crossesAtY), counted in numCrossing
    auto degenerate = [&] ( const Tri& f, const PreciseVertCoords& a, const PreciseVertCoords& b, const std::array<Vector3i, 4>& wedges, int& numCrossing )
    {
        auto v = [&] ( int k ) { return PreciseVertCoords{ VertId( 10 + k ), wedges[k] }; };
        const auto o = v( 0 ), o2 = v( 1 ), w = v( 2 ), w2 = v( 3 );
        auto pts = cutPoints( f, { { a, b, o }, { a, b, w } } );
        // the crossing of ab with f, on both cuts, becomes XP, and the other end of each cut is its only other point
        const auto it = std::find_if( pts.defs.begin(), pts.defs.end(), [&] ( const PreciseCutPoint& p ) { return p.seg[0].id == a.id && p.seg[1].id == b.id; } );
        ASSERT_TRUE( it != pts.defs.end() );
        const int xp = int( it - pts.defs.begin() ), xq = int( pts.defs.size() ), y = xq + 1;
        pts.defs[xp].wedge = { o, o2 };
        pts.lines[xp] = 0;
        std::array<int, 2> ends{};
        for ( int j = 0; j < 2; ++j )
        {
            int num = 0;
            for ( int i = 0; i < xq; ++i )
                if ( pts.lines[i] & cutBit( j ) )
                    ends[j] = i, ++num;
            ASSERT_EQ( num, 1 );
        }
        pts.add( { .seg = { b, a }, .tri = f, .wedge = { w, w2 } }, 0 );
        pts.add( { .tri = { a, b, o }, .tri2 = { a, b, w } }, 0 );
        CutTrianglePredicates preds;
        preds.reset( f );
        for ( int i = 0; i < int( pts.defs.size() ); ++i )
            preds.addPoint( VertId( i ), pts.defs[i] );
        EXPECT_FALSE( preds.failed() );
        // Debug checks the consistency with the first wedges only, since the flat f with the last ones takes seconds there
        if ( wedges == wedgeSets[0] || cTrialDivisor == 1 )
            checkCcw( preds, pts, [] ( int, int, int ) { return 0; }, 0, ccwStats );
        numCrossing += crossesAtY( preds, xp, ends[0], xq, ends[1], y );
    };
    const Tri g = { vert( 1, 0, 0, 0 ), vert( 3, 8, 0, 0 ), vert( 4, 0, 8, 0 ) }, flat = { vert( 1, 0, 0, 0 ), vert( 3, 8, 0, 0 ), vert( 4, 16, 0, 0 ) };
    const int ids[] = { 0, 2, 5, 6 };
    int numInPlane = 0, numZeroLength = 0, numFlat = 0;
    std::array<int, 3> numCrossing{}; // in the plane, of zero length, flat
    for ( int ia : ids )
        for ( int ib : ids )
        {
            if ( ia == ib )
                continue;
            for ( int ta = -2; ta <= 10; ta += 4 )
                for ( int tb = -2; tb <= 10; tb += 4 )
                {
                    const auto a = vert( ia, ta, 0, 0 ), b = vert( ib, tb, 0, 0 );
                    int& num = ta == tb ? numZeroLength : numInPlane;
                    if ( num == 0 && doTriangleSegmentIntersect( { g[0], g[1], g[2], a, b } ) )
                    {
                        for ( const auto& ws : wedgeSets )
                            degenerate( g, a, b, ws, numCrossing[ta == tb] );
                        ++num;
                    }
                }
            for ( const Vector3i d : { Vector3i( 0, 1, 1 ), Vector3i( 0, 1, -1 ), Vector3i( 0, 1, 0 ), Vector3i( 0, 0, 1 ), Vector3i( 1, 1, 1 ) } )
                for ( int x : { 4, 12 } )
                {
                    const PreciseVertCoords a{ VertId( ia ), Vector3i( x, 0, 0 ) - d }, b{ VertId( ib ), Vector3i( x, 0, 0 ) + d };
                    if ( numFlat == 0 && doTriangleSegmentIntersect( { flat[0], flat[1], flat[2], a, b } ) )
                    {
                        for ( const auto& ws : wedgeSets )
                            degenerate( flat, a, b, ws, numCrossing[2] );
                        ++numFlat;
                    }
                }
        }
    EXPECT_EQ( numInPlane, 1 );
    EXPECT_EQ( numZeroLength, 1 );
    EXPECT_EQ( numFlat, 1 );
    for ( int num : numCrossing )
    {
        EXPECT_GE( num, 1 );
    }
    EXPECT_GE( numInOnePlane, 1 );
}

// The points of DeltaCrossing with nested wedges and with the crossing X of the cut by P with the cut by u added last, as findCrossings
// adds the crossings it finds, after ccw is asked about XP, Y and R: without a crossing of two cuts on the line of P, the second-order term
// of the shifts decides that triangle, and with X the bulge, which differ here (see CutTrianglePredicates::ccwByShifts_); also with a wedge
// on R, as an edge of another mesh with two triangles has (see MRContoursCut.cpp); after X is added, ccw must answer as with X added
// before any ccw, and be consistent (see checkCcw)
TEST( MRMesh, CutTrianglePredicatesLateCrossing )
{
    CcwStats ccwStats;
    for ( bool wedgeR : { false, true } )
    {
        const Tri f = { vert( 0, -16, -16, 0 ), vert( 1, 32, -16, 0 ), vert( 2, -16, 32, 0 ) };
        const auto a = vert( 3, 1, 1, -1 ), b = vert( 4, 1, 1, 1 ), o = vert( 5, 9, 1, 1 ), o2 = vert( 6, -11, 8, 2 );
        const auto w = vert( 7, 1, 9, 1 ), w2 = vert( 8, 6, 8, -2 );
        const Tri p = { a, b, o }, q = { a, b, w };
        const Tri u = { vert( 9, 3, -4, -1 ), vert( 10, 3, 6, -1 ), vert( 11, 3, 1, 1 ) };
        auto pts = cutPoints( f, {} );
        // XP = 3, XQ = 4, Y = 5, R = 6, the ends of the cut by u, RQ = 9, and X = 10
        pts.add( { .seg = { a, b }, .tri = f, .wedge = { o, o2 } }, 0 );
        pts.add( { .seg = { b, a }, .tri = f, .wedge = { w, w2 } }, 0 );
        pts.add( { .tri = p, .tri2 = q }, 0 );
        PreciseCutPoint r{ .seg = { a, o }, .tri = f };
        if ( wedgeR )
            r.wedge = { b, vert( 12, 5, 3, 3 ) };
        pts.add( r, cutBit( 0 ) );
        pts.add( { .seg = { u[0], u[2] }, .tri = f }, cutBit( 2 ) );
        pts.add( { .seg = { u[1], u[2] }, .tri = f }, cutBit( 2 ) );
        pts.add( { .seg = { a, w }, .tri = f }, cutBit( 1 ) );
        pts.add( { .tri = p, .tri2 = u }, cutBit( 0 ) | cutBit( 2 ) );
        const int n = int( pts.defs.size() );
        const VertId x( n - 1 );
        std::vector<std::optional<Fraction<FastInt256>>> pos;
        for ( const auto& def : pts.defs )
            pos.push_back( fractionOf<FastInt256>( def ) );
        pos[5] = pos[3]; // Y is at ( 1, 1 ) before the shifts
        pos[x] = Fraction<FastInt256>{ { FastInt256( 3 ), FastInt256( 1 ), FastInt256( 0 ) }, FastInt256( 1 ) };
        // the exact orientations of the triangles with at most one of XP, XQ and Y, at ( 1, 1 )
        auto orient = [&] ( int i, int j, int k )
        {
            const int numAlike = ( i >= 3 && i <= 5 ) + ( j >= 3 && j <= 5 ) + ( k >= 3 && k <= 5 );
            return numAlike < 2 ? orientFractions( *pos[i], *pos[j], *pos[k], 0, 1 ) : 0;
        };
        CutTrianglePredicates fresh, late;
        fresh.reset( f );
        late.reset( f );
        for ( int i = 0; i < n; ++i )
            fresh.addPoint( VertId( i ), pts.defs[i] );
        for ( int i = 0; i + 1 < n; ++i )
            late.addPoint( VertId( i ), pts.defs[i] );
        const bool before = late.ccw( 3_v, 5_v, 6_v );
        EXPECT_FALSE( late.failed() );
        late.addPoint( x, pts.defs[x] );
        EXPECT_NE( before, fresh.ccw( 3_v, 5_v, 6_v ) ); // the second-order term and the bulge differ, or this test checks nothing
        const std::array<VertId, 3> tris[] = { { 3_v, 5_v, 6_v }, { 3_v, 5_v, x }, { 5_v, 6_v, x }, { 3_v, 6_v, x } };
        for ( const auto& [i, j, k] : tris )
            EXPECT_EQ( late.ccw( i, j, k ), fresh.ccw( i, j, k ) );
        checkCcw( fresh, pts, orient, 0, ccwStats );
        checkCcw( late, pts, orient, 0, ccwStats );
    }
}

// The points of CutTrianglePredicatesDeltaCrossing without the cut by u, with the wedges b, e of R and b, eQ of RQ (the third vertices of the triangles
// of ao and aw), as the cut of a mesh gives every crossing of an edge of two triangles: XP and Y are on the line of the cut by P with R at every stage
// of the perturbation, so only the shifts tell the triangle of the three, by the side of the shift of R from that of XP, the second-order term,
// also with P and Q in one plane, where Y has no exact shift, and with the shift of R on the line of the cut through that of XP, where the perturbation
// of the shifts decides; the same for XQ, Y and RQ; also with the segment of R reversed, with o below f, so that the cut by P ends at R on bo
// with the wedge a, e, and with the shift of R reversed by another crossing R2 of its edge with the wedge turned from e toward the plane of P;
// ccw must be consistent (see checkCcw), the same for Y with its cuts swapped or rotated, and with all coordinates scaled to near 2^30
TEST( MRMesh, CutTrianglePredicatesDeltaCrossingWedgedEnds )
{
    struct Case
    {
        Vector3i o2, w, w2;
        std::array<Vector3i, 2> tie; // e and eQ with the shifts of R and RQ on the lines of their cuts through those of XP and XQ
        // the sides of their cuts that the perturbed shifts of R on ao, RQ and R on bo are on then (see the model below), as found
        // by expanding the perturbation apart from the predicates
        std::array<int, 3> tieSides;
        bool nested = false; // whether the triangles of XQ are in the angle of those of XP, which reverses the shift of XP
    };
    const Case cases[] =
    {
        { { -11, 8, 2 }, { 1, 9, 1 }, { 7, -10, -2 }, { Vector3i( 5, 8, 2 ), Vector3i( 7, 6, 2 ) }, { 1, -1, 1 } }, // interleaved
        { { -11, 8, 2 }, { 1, 9, 1 }, { 6, 8, -2 }, { Vector3i( 5, -6, 2 ), Vector3i( 6, 6, 2 ) }, { 1, -1, -1 }, true }, // nested
        { { -11, 8, 2 }, { -7, 1, 1 }, { 7, -10, -2 }, { Vector3i( 5, 8, 2 ), Vector3i( 3, -10, 2 ) }, { 1, -1, 1 } }, // in one plane
        // in one plane, overlapping, as in selfBoolean of a mesh with these wedges
        { { -11, 8, 2 }, { 7, 1, 2 }, { 5, -8, -2 }, { Vector3i( 5, 8, 2 ), Vector3i( 3, -8, 2 ) }, { 1, 1, 1 } },
    };
    // e and eQ, none of them with the shift of R or RQ on the line of its cut through the shift of XP or XQ, and on both sides of it in every case
    const std::array<Vector3i, 2> ends[] = { { Vector3i( 5, 10, 2 ), Vector3i( 9, 4, 2 ) }, { Vector3i( 4, 2, 2 ), Vector3i( -6, -12, 2 ) },
        { Vector3i( 3, -9, 2 ), Vector3i( 3, 6, 1 ) } };
    // for the model: bit 0 if the shift of R (k = 0) or RQ (k = 1) is on the left of its cut through the shift of XP or XQ, bit 1 if on the right
    std::array<int, 2> sides{};
    // R is on ao, oa, or with o below f on bo, ob for rSeg 0, 1, 2, 3, and R2 after RQ if away
    auto table = [&] ( const Case& c, const std::array<Vector3i, 2>& es, bool tie, int rSeg, bool away, int m, int mz, int variant, CcwStats& ccwStats )
    {
        auto v = [&] ( int id, const Vector3i& p ) { return vert( id, p.x * m, p.y * m, p.z * mz ); };
        const Tri f = { v( 0, { -16, -16, 0 } ), v( 1, { 32, -16, 0 } ), v( 2, { -16, 32, 0 } ) };
        const bool onB = rSeg >= 2;
        const auto a = v( 3, { 1, 1, -1 } ), b = v( 4, { 1, 1, 1 } ), o = v( 5, { 9, 1, onB ? -1 : 1 } ), o2 = v( 6, c.o2 );
        const auto w = v( 7, c.w ), w2 = v( 8, c.w2 ), e = v( 9, es[0] ), eQ = v( 10, es[1] );
        const Tri p = { a, b, o }, q = { a, b, w };
        auto pts = cutPoints( f, {} );
        // XP, XQ and Y, marked on no cut, since their shifts move them off the cuts, and R and RQ
        pts.add( { .seg = { a, b }, .tri = f, .wedge = { o, o2 } }, 0 );
        pts.add( { .seg = { b, a }, .tri = f, .wedge = { w, w2 } }, 0 );
        const PreciseCutPoint ys[] = { { .tri = p, .tri2 = q }, { .tri = q, .tri2 = p }, { .tri = { b, o, a }, .tri2 = { w, a, b } } };
        pts.add( ys[variant], 0 );
        const std::array<PreciseVertCoords, 2> rEnds{ onB ? b : a, o };
        const PreciseCutPoint r{ .seg = { rEnds[rSeg % 2], rEnds[1 - rSeg % 2] }, .tri = f, .wedge = { onB ? a : b, e } };
        pts.add( r, cutBit( 0 ) );
        pts.add( { .seg = { a, w }, .tri = f, .wedge = { b, eQ } }, cutBit( 1 ) );
        // the wedge of R2 is turned from e toward the plane of P by b - o, or a - o on bo (both ( -8, 0, 0 )), so it is in the angle of that of R;
        // R2 is marked on no cut, since no known line has R and R2, two crossings of one segment
        if ( away )
            pts.add( { .seg = r.seg, .tri = f, .wedge = { r.wedge[0], v( 11, es[0] - Vector3i( 8, 0, 0 ) ) } }, 0 );
        const int n = int( pts.defs.size() );
        std::vector<std::optional<Fraction<FastInt256>>> pos;
        for ( const auto& def : pts.defs )
            pos.push_back( fractionOf<FastInt256>( def ) );
        pos[5] = pos[3]; // Y is at ( 1, 1 ) before the shifts
        CutTrianglePredicates preds;
        preds.reset( f );
        for ( int i = 0; i < n; ++i )
            preds.addPoint( VertId( i ), pts.defs[i] );
        EXPECT_FALSE( preds.failed() );
        // the exact orientations of the triangles with at most one of XP, XQ and Y, at ( 1, 1 )
        checkCcw( preds, pts, [&] ( int i, int j, int k )
        {
            const int numAlike = ( i >= 3 && i <= 5 ) + ( j >= 3 && j <= 5 ) + ( k >= 3 && k <= 5 );
            return numAlike < 2 ? orientFractions( *pos[i], *pos[j], *pos[k], 0, 1 ) : 0;
        }, 0, ccwStats );
        if ( m == 1 )
        {
            // the model: Y moves from X along the direction t of its cut (toward o or w), so with the shifts sX of X and sR of the end R of the cut,
            // each over the |n.d| of its segment, the triangle of X, Y and R is counterclockwise iff Y is ahead of X along t
            // and sR - sX is on the left of t; with sR - sX along t, the perturbed shifts tell the side (tieSides)
            const auto [kx, ky] = projectionAxes( f );
            auto scale = [&] ( const PreciseCutPoint& x )
            {
                const auto nd = dot( exactNormal( f ), Vector3i64( x.seg[1].pt ) - Vector3i64( x.seg[0].pt ) );
                return nd < 0 ? -nd : nd;
            };
            auto forward = [] ( const Vector2i64& d ) { return d.x != 0 ? d.x > 0 : d.y > 0; };
            for ( int i = 6; i < n; ++i )
            {
                const int k = i == 7; // RQ on the cut by Q, R and R2 on the cut by P
                const auto& x = pts.defs[3 + k];
                const auto& z = pts.defs[i];
                const auto t = shiftOf( f, { .seg = { a, b }, .wedge = { k == 0 ? o : w, k == 0 ? o : w } }, kx, ky );
                const auto s = shiftOf( f, x, kx, ky ), sx = k == 0 && c.nested ? -s : s;
                const auto u = shiftOf( f, z, kx, ky ), sz = i == 6 && away ? -u : u; // R moves away from its wedge, with that of R2 in its angle
                const auto exactSide = cross2( t, sz * scale( x ) - sx * scale( z ) );
                EXPECT_EQ( exactSide == 0, tie );
                const auto side = tie ? c.tieSides[k == 0 && onB ? 2 : k] : exactSide;
                if ( !tie )
                    sides[k] |= side > 0 ? 1 : 2;
                const bool ahead = preds.less( VertId( 3 + k ), 5_v ) == forward( t );
                EXPECT_EQ( preds.ccw( VertId( 3 + k ), 5_v, VertId( i ) ), ahead == ( side > 0 ) );
                EXPECT_EQ( preds.ccw( 5_v, VertId( i ), VertId( 3 + k ) ), ahead == ( side > 0 ) );
            }
        }
        std::vector<char> res;
        for ( int i = 0; i < n; ++i )
            for ( int j = 0; j < n; ++j )
                for ( int k = 0; k < n; ++k )
                    res.push_back( i != j && j != k && k != i && preds.ccw( VertId( i ), VertId( j ), VertId( k ) ) );
        EXPECT_FALSE( preds.failed() );
        return res;
    };
    CcwStats ccwStats;
    // the tables with Y by its cuts in every order and with the coordinates scaled must agree
    auto tables = [&] ( const Case& c, const std::array<Vector3i, 2>& es, bool tie, int rSeg, bool away )
    {
        const auto base = table( c, es, tie, rSeg, away, 1, 1, 0, ccwStats );
        for ( int variant = 1; variant < 3; ++variant )
            EXPECT_EQ( table( c, es, tie, rSeg, away, 1, 1, variant, ccwStats ), base );
        EXPECT_EQ( table( c, es, tie, rSeg, away, ( 1 << 25 ) - 1, ( 1 << 29 ) - 1, 0, ccwStats ), base );
    };
    for ( int ci = 0; ci < std::ssize( cases ); ++ci )
    {
        const auto& c = cases[ci];
        sides = {};
        // R on the four segments in turn, with R2 on each of them once over the cases, and at the tie on ao and on bo, in either direction in turn
        for ( int i = 0; i < std::ssize( ends ); ++i )
            tables( c, ends[i], false, ( i + 4 - ci ) % 4, ( i + ci ) % 3 == 1 );
        tables( c, c.tie, true, ci % 2, false );
        tables( c, c.tie, true, 3 - ci % 2, false );
        // the shifts of R and RQ decide both ways
        EXPECT_EQ( sides[0], 3 );
        EXPECT_EQ( sides[1], 3 );
    }
}

// The crossings of the cuts by the triangles P = abo, Q = abw and S = abv of a triple edge ab with f, defined alike with the crossings XP, XQ
// and XS of its edges with distinct wedges (see CutTrianglePredicates::shift_): Y1 of P and Q and Y2 of P and S, which are on the line
// of the cut by P with XP at every stage, and Y3 of Q and S, with the ends R, RQ and RS of the cuts, and with the crossing X of the cut by P
// with the cut by u or without it: the side of a point off the line of a cut decides the triangles of two points of the line with it,
// the bulge (the order along the sweep) the triangles of three points of the line defined alike, and with X, of any three points of the line
// of P; ccw must be consistent (see checkCcw), the same with the cuts of every crossing swapped and with the points in another order
TEST( MRMesh, CutTrianglePredicatesTripleEdge )
{
    const Tri f = { vert( 0, -16, -16, 0 ), vert( 1, 32, -16, 0 ), vert( 2, -16, 32, 0 ) };
    // ab crosses f at ( 1, 1 ), and P, Q and S cut f from there toward o, w and v to the crossings R = ( 5, 1 ), RQ = ( 1, 5 ) and RS = ( -3, -2 )
    // of ao, aw and av, and the cut by u crosses that by P at X = ( 3, 1 ); the wedges of XP, XQ and XS interleave, none in the angle of another
    const auto a = vert( 3, 1, 1, -1 ), b = vert( 4, 1, 1, 1 );
    const auto o = vert( 5, 9, 1, 1 ), o2 = vert( 6, -11, 8, 2 ), w = vert( 7, 1, 9, 1 ), w2 = vert( 8, 7, -10, -2 );
    const auto v = vert( 9, -7, -5, 1 ), v2 = vert( 10, 10, 5, -2 );
    const Tri p = { a, b, o }, q = { a, b, w }, s = { a, b, v };
    const Tri u = { vert( 11, 3, -4, -1 ), vert( 12, 3, 6, -1 ), vert( 13, 3, 1, 1 ) };
    CcwStats ccwStats;
    // the table of ccw for the points 0 to 11 (and 12 to 14 with X), with the cuts of the crossings swapped or not, set in reverse order
    // after the vertices of f or not
    auto table = [&] ( bool withX, bool swapped, bool reversed )
    {
        auto pts = cutPoints( f, {} );
        // XP, XQ, XS, Y1, Y2 and Y3, marked on no cut, since their shifts move them off the cuts
        pts.add( { .seg = { a, b }, .tri = f, .wedge = { o, o2 } }, 0 );
        pts.add( { .seg = { b, a }, .tri = f, .wedge = { w, w2 } }, 0 );
        pts.add( { .seg = { a, b }, .tri = f, .wedge = { v2, v } }, 0 );
        auto crossing = [&] ( const Tri& x, const Tri& y ) { return swapped ? PreciseCutPoint{ .tri = y, .tri2 = x } : PreciseCutPoint{ .tri = x, .tri2 = y }; };
        pts.add( crossing( p, q ), 0 );
        pts.add( crossing( p, s ), 0 );
        pts.add( crossing( q, s ), 0 );
        pts.add( { .seg = { a, o }, .tri = f }, cutBit( 0 ) );
        pts.add( { .seg = { a, w }, .tri = f }, cutBit( 1 ) );
        pts.add( { .seg = { a, v }, .tri = f }, cutBit( 2 ) );
        if ( withX )
        {
            pts.add( { .tri = p, .tri2 = u }, cutBit( 0 ) | cutBit( 3 ) );
            pts.add( { .seg = { u[0], u[2] }, .tri = f }, cutBit( 3 ) );
            pts.add( { .seg = { u[1], u[2] }, .tri = f }, cutBit( 3 ) );
        }
        const int n = int( pts.defs.size() );
        std::vector<std::optional<Fraction<std::int64_t>>> pos;
        for ( const auto& def : pts.defs )
            pos.push_back( fractionOf<std::int64_t>( def ) );
        for ( int i = 6; i < 9; ++i )
            pos[i] = pos[3]; // Y1, Y2 and Y3 are at ( 1, 1 ) before the shifts
        if ( withX )
            pos[12] = Fraction<std::int64_t>{ { 3, 1, 0 }, 1 };
        // point i is set as id[i]
        std::vector<int> id( n );
        auto set = pts;
        for ( int i = 0; i < n; ++i )
        {
            id[i] = reversed && i >= 3 ? n + 2 - i : i;
            set.defs[id[i]] = pts.defs[i];
            set.lines[id[i]] = pts.lines[i];
        }
        CutTrianglePredicates preds;
        preds.reset( f );
        for ( int i = 0; i < n; ++i )
            preds.addPoint( VertId( i ), set.defs[i] );
        EXPECT_FALSE( preds.failed() );
        // the exact orientations of the triangles with at most one point defined alike, at ( 1, 1 )
        std::vector<int> layout( n );
        for ( int i = 0; i < n; ++i )
            layout[id[i]] = i;
        checkCcw( preds, set, [&] ( int i, int j, int k )
        {
            auto alike = [&] ( int x ) { return layout[x] >= 3 && layout[x] <= 8; };
            return int( alike( i ) ) + int( alike( j ) ) + int( alike( k ) ) < 2
                ? orientFractions( *pos[layout[i]], *pos[layout[j]], *pos[layout[k]], 0, 1 ) : 0;
        }, 0, ccwStats );
        auto ccw = [&] ( int i, int j, int k ) { return preds.ccw( VertId( id[i] ), VertId( id[j] ), VertId( id[k] ) ); };
        auto less = [&] ( int i, int j ) { return preds.less( VertId( id[i] ), VertId( id[j] ) ); };
        auto bulge = [&] ( int i, int j, int k ) { return int( less( i, j ) ) + int( less( j, k ) ) + int( less( k, i ) ) == 1; };
        // the lines of the cuts by P, Q and S with their points defined alike, and their ends
        const int lines[3][4] = { { 3, 6, 7, 9 }, { 4, 6, 8, 10 }, { 5, 7, 8, 11 } };
        for ( const auto& l : lines )
        {
            // the side of a point off the line decides, the same for all points on one side of it
            for ( const auto& [x, y] : { std::pair{ l[0], l[1] }, std::pair{ l[0], l[2] }, std::pair{ l[1], l[2] } } )
            {
                int numOff = 0, numAgree = 0;
                for ( int z = 0; z < n; ++z )
                {
                    const int side = z < 3 || z > 8 ? orientFractions( *pos[3], *pos[l[3]], *pos[z], 0, 1 ) : 0;
                    numOff += side != 0;
                    numAgree += side != 0 && ccw( x, y, z ) == ( side > 0 );
                }
                EXPECT_GE( numOff, 5 );
                EXPECT_TRUE( numAgree == 0 || numAgree == numOff );
            }
            EXPECT_EQ( ccw( l[0], l[1], l[2] ), bulge( l[0], l[1], l[2] ) );
        }
        // with X, the bulge of all points of the line of P
        if ( withX )
        {
            const int onP[] = { 3, 6, 7, 9, 12 };
            for ( int i : onP )
                for ( int j : onP )
                    for ( int k : onP )
                        if ( i < j && j < k )
                        {
                            EXPECT_EQ( ccw( i, j, k ), bulge( i, j, k ) );
                        }
        }
        std::vector<char> res;
        for ( int i = 0; i < n; ++i )
            for ( int j = 0; j < n; ++j )
                for ( int k = 0; k < n; ++k )
                    res.push_back( i != j && j != k && k != i && ccw( i, j, k ) );
        EXPECT_FALSE( preds.failed() );
        return res;
    };
    for ( bool withX : { false, true } )
    {
        const auto base = table( withX, false, false );
        EXPECT_EQ( table( withX, true, false ), base );
        EXPECT_EQ( table( withX, false, true ), base );
    }
}

// The crossings Y1 of the cuts by P = abo and Q = abw, which overlap in one plane, and Y2 of the cuts by S = abs and T = abt of a quadruple edge ab
// with f, defined alike with the crossings XP, XQ, XS and XT of its edges (see CutTrianglePredicates::shift_), on no common cut, where the cuts
// cross as ccw sees them, between their ends (see crossesAtY), and the crossing r of two other cuts: only the perturbation of a, b, o or w
// turns P and Q apart and gives Y1 its shift, which decides the triangle Y1, Y2, r by the first-order term; the expansion of that term takes
// 19 vertices, whose degrees do not fit in int64, so it ends before the stages of the largest ids: with a, b, o and w of the smallest ids,
// it decides, the same in every order of the points, and ccw must be consistent (see checkCcw), and with them of the largest
// ids, it ends before their stages, and ccw must fail instead of leaving the triangle to the second-order term
TEST( MRMesh, CutTrianglePredicatesQuadrupleEdge )
{
    CcwStats ccwStats;
    for ( bool last : { false, true } )
    {
        // a, b, o and w take the ids from first, and the other vertices those from next
        const int first = last ? 15 : 0;
        int next = last ? 0 : 4;
        auto v = [&] ( int x, int y, int z ) { return vert( next++, x, y, z ); };
        const Tri f = { v( -16, -16, 0 ), v( 32, -16, 0 ), v( -16, 32, 0 ) };
        // ab crosses f at ( 1, 1 ), P and Q cut it along y = 1 to ( 5, 1 ) and ( 4, 1 ), S along x = 1 to ( 1, 5 ) and T along y = x
        // to ( -0.5, -0.5 ), and u and u2 along x = -5 and y = -7
        const auto a = vert( first, 1, 1, -1 ), b = vert( first + 1, 1, 1, 1 ), o = vert( first + 2, 9, 1, 1 ), w = vert( first + 3, 7, 1, 1 );
        const auto o2 = v( -11, 8, 2 ), w2 = v( 2, 9, -2 ), s = v( 1, 9, 1 ), s2 = v( -7, 0, -2 ), t = v( -2, -2, 1 ), t2 = v( -3, 13, -2 );
        const Tri u = { v( -5, -12, -1 ), v( -5, 6, -1 ), v( -5, -3, 2 ) }, u2 = { v( -12, -7, -1 ), v( 8, -7, -1 ), v( -2, -7, 2 ) };
        auto pts = cutPoints( f, {} );
        pts.add( { .seg = { a, b }, .tri = f, .wedge = { o, o2 } }, 0 );
        pts.add( { .seg = { b, a }, .tri = f, .wedge = { w, w2 } }, 0 );
        pts.add( { .seg = { a, b }, .tri = f, .wedge = { s, s2 } }, 0 );
        pts.add( { .seg = { b, a }, .tri = f, .wedge = { t2, t } }, 0 );
        pts.add( { .tri = { a, b, o }, .tri2 = { a, b, w } }, 0 );
        pts.add( { .tri = { b, a, s }, .tri2 = { a, b, t } }, 0 );
        pts.add( { .tri = u, .tri2 = u2 }, 0 );
        CutTrianglePredicates preds;
        auto start = [&] ( const CutPoints& set )
        {
            preds.reset( f );
            for ( int i = 0; i < int( set.defs.size() ); ++i )
                preds.addPoint( VertId( i ), set.defs[i] );
            EXPECT_FALSE( preds.failed() );
        };
        // with the other ends of the cuts by P, Q, S and T, the crossings of ao, aw, as and at (points 10 to 13)
        auto withEnds = pts;
        for ( const auto& e : { o, w, s, t } )
            withEnds.add( { .seg = { a, e }, .tri = f }, 0 );
        start( withEnds );
        EXPECT_TRUE( crossesAtY( preds, 3, 10, 4, 11, 7 ) );
        EXPECT_TRUE( crossesAtY( preds, 5, 12, 6, 13, 8 ) );
        // Y1, Y2 and r (points 7, 8, 9), and if it decides, in every other order, each from the start, so that no cached orientation decides it:
        // the rotations of 7, 8, 9 keep the orientation, and the other orders flip it
        start( pts );
        const bool c = preds.ccw( 7_v, 8_v, 9_v );
        EXPECT_EQ( preds.failed(), last );
        if ( last )
            continue;
        std::array<int, 3> order = { 7, 8, 9 };
        while ( std::next_permutation( order.begin(), order.end() ) )
        {
            start( pts );
            EXPECT_EQ( preds.ccw( VertId( order[0] ), VertId( order[1] ), VertId( order[2] ) ), c == ( ( order[1] - order[0] + 3 ) % 3 == 1 ) );
            EXPECT_FALSE( preds.failed() );
        }
        std::vector<std::optional<Fraction<std::int64_t>>> pos;
        for ( const auto& def : pts.defs )
            pos.push_back( fractionOf<std::int64_t>( def ) );
        pos[7] = pos[8] = pos[3]; // Y1 and Y2 are at ( 1, 1 ) before the shifts
        pos[9] = Fraction<std::int64_t>{ { -5, -7, 0 }, 1 };
        start( pts );
        checkCcw( preds, pts, [&] ( int i, int j, int k )
        {
            const int numAlike = ( i >= 3 && i <= 8 ) + ( j >= 3 && j <= 8 ) + ( k >= 3 && k <= 8 );
            return numAlike < 2 ? orientFractions( *pos[i], *pos[j], *pos[k], 0, 1 ) : 0;
        }, 0, ccwStats );
    }
}

namespace
{

// the triangles of CutTrianglePredicatesCrossingsCollinear: f in the plane z = 0, and vertical triangles whose cuts cross at ( 0, 0 ) (the planes x = 0
// and x = y), at ( 4, 0 ) (x = 4 and x + y = 4) and, with three crossings, at ( 8, 0 ) (x = 8 and x - y = 8), or else a vertical edge crossing f
// at ( 8, 0 ); the ids in a random order
std::pair<Tri, std::vector<Tri>> collinearCrossings( bool threeCrossings, std::mt19937& gen )
{
    std::vector<int> ids( 21 );
    std::iota( ids.begin(), ids.end(), 0 );
    for ( size_t i = ids.size() - 1; i > 0; --i )
        std::swap( ids[i], ids[gen() % ( i + 1 )] );
    int nextId = 0;
    auto vertex = [&] ( int x, int y, int z ) { return PreciseVertCoords{ VertId( ids[nextId++] ), Vector3i( x, y, z ) }; };
    const Tri f = { vertex( -40, -40, 0 ), vertex( 80, -40, 0 ), vertex( -40, 80, 0 ) };
    std::vector<Tri> others =
    {
        { vertex( 0, -4, -1 ), vertex( 0, 4, -1 ), vertex( 0, 0, 1 ) },
        { vertex( -4, -4, -1 ), vertex( 4, 4, -1 ), vertex( 1, 1, 1 ) },
        { vertex( 4, -4, -1 ), vertex( 4, 6, -1 ), vertex( 4, 0, 1 ) },
        { vertex( 8, -4, -1 ), vertex( 0, 4, -1 ), vertex( 3, 1, 1 ) },
    };
    if ( threeCrossings )
    {
        others.push_back( { vertex( 8, -6, -1 ), vertex( 8, 6, -1 ), vertex( 8, 0, 1 ) } );
        others.push_back( { vertex( 13, 5, -1 ), vertex( 5, -3, -1 ), vertex( 9, 1, 1 ) } );
    }
    else
        others.push_back( { vertex( 8, 0, -1 ), vertex( 8, 0, 1 ), vertex( 12, 6, 1 ) } );
    return { f, others };
}

// the layouts of the triangles of CutTrianglePredicatesFlatFaceCrossings: f and Pi in general position; as the faces of CAD meshes are, f in z = 0,
// Pi in x = 3 and p[k] in y = const; and f in z = 0 with Pi in x + y = 3, whose normal has a zero z and a nonzero y
enum class FlatFaceLayout
{
    General,
    Cad,
    Diagonal
};

// the frame of a layout: the point a and the direction e of the line L where f crosses the plane Pi, and the directions g of f and h of Pi off it
struct FlatFrame
{
    Vector3i a, e, g, h;
};

FlatFrame flatFrame( FlatFaceLayout layout )
{
    const int l = int( layout );
    const Vector3i as[3] = { { 2, -3, 1 }, { 3, 0, 0 }, { 3, 0, 0 } };
    const Vector3i es[3] = { { 4, 1, -1 }, { 0, 2, 0 }, { 2, -2, 0 } };
    const Vector3i gs[3] = { { 1, -5, 2 }, { 5, 1, 0 }, { 5, 1, 0 } };
    const Vector3i hs[3] = { { 2, 3, 5 }, { 0, 1, 3 }, { 1, -1, 3 } };
    return { as[l], es[l], gs[l], hs[l] };
}

// the vertices of f in the frame of a layout, with L across f from a - 22 * e to beyond a + 17 * e, with the ids from id on
Tri flatFrameFace( const FlatFrame& fr, int id )
{
    const int fe[3] = { -30, 30, -10 }, fg[3] = { -6, -4, 9 };
    Tri res;
    for ( int i = 0; i < 3; ++i )
        res[i] = { VertId( id + i ), fr.a + fe[i] * fr.e + fg[i] * fr.g };
    return res;
}

// the triangle with the centroid x and the vertices x + u, x + w, x - u - w for the k-th pair of vectors u, w, across L at x if x is on it,
// in the plane y = const in the layout of CAD meshes; with the ids from nextId on
Tri acrossLine( FlatFaceLayout layout, const Vector3i& x, int k, int& nextId )
{
    const Vector3i pa[3] = { { 300, -500, 410 }, { -200, 600, 350 }, { 380, 420, -520 } };
    const Vector3i pb[3] = { { -450, 120, -380 }, { 520, -260, -300 }, { -560, -150, 260 } };
    Vector3i u = pa[k], w = pb[k];
    if ( layout == FlatFaceLayout::Cad )
        u.y = w.y = 0;
    auto vertex = [&] ( const Vector3i& v ) { return PreciseVertCoords{ VertId( nextId++ ), v }; };
    return { vertex( x + u ), vertex( x + w ), vertex( x - u - w ) };
}

// the triangles of CutTrianglePredicatesFlatFaceCrossings: f and three triangles p[k] with the smaller ids, and three distinct triangles q[k] in one
// plane Pi with the larger ids, as a boolean gives them for a face of mesh A and the triangles of a flat face of mesh B, or with the ids of the q[k]
// between those of f and of the p[k] if qFirst; the cuts by p[k] and q[k] cross at X_k = a + 8 * ( k - 1 ) * e, the centroid of both triangles,
// on the line of f and Pi through a along e; or, if onEdge, X_0 is on the edge uv of q[0] = ( g, u, v ) opposite its vertex g, which has
// the smallest id of the q[k], so that g perturbed alone turns q[0] about uv and leaves X_0 in place, as the other crossings
struct FlatFaceCrossings
{
    Tri f;
    std::array<Tri, 3> p, q;
    std::array<Vector3i, 3> x;
};

FlatFaceCrossings flatFaceCrossings( FlatFaceLayout layout, bool qFirst, bool onEdge = false )
{
    int nextP = qFirst ? 12 : 3, nextQ = qFirst ? 3 : 12;
    auto inPi = [&] ( const Vector3i& v ) { return PreciseVertCoords{ VertId( nextQ++ ), v }; };
    const auto fr = flatFrame( layout );
    const Vector3i e = fr.e, h = fr.h;
    FlatFaceCrossings res;
    res.f = flatFrameFace( fr, 0 );
    for ( int k = 0; k < 3; ++k )
    {
        const Vector3i x = res.x[k] = fr.a + 8 * ( k - 1 ) * e;
        res.p[k] = acrossLine( layout, x, k, nextP );
        res.q[k] = onEdge && k == 0 ? Tri{ inPi( x + 4 * e + h ), inPi( x + e - 2 * h ), inPi( x - e + 2 * h ) }
            : Tri{ inPi( x - 3 * e - h ), inPi( x + 3 * e - h ), inPi( x + 2 * h ) };
    }
    return res;
}

// the triangles of CutTrianglePredicatesBoxFacesCrossings in the frame of a layout (see FlatFrame): f, triangles R and S across L at a - 8 * e
// and a + 8 * e, and in Pi, as the coplanar faces of two overlapping boxes of a self-intersecting mesh, the faces A over a + s * e + t * h
// for s in [-12, 4] and t in [-2, 2], and B over s in [-6, 12], each split into two triangles by a diagonal, A1 and A2, B1 and B2, whose cuts
// go along L over s in [-4, 4], [-12, -4], [-6, 3] and [3, 12]; X2, X1 and X3 are the crossings of the cuts by A2 and R, by A1 and B1,
// parallel ones, and by B2 and S, with no known line through two of them; the ids of f, of R and S, and of A and B begin at first[0..2],
// and the vertex of A1 opposite its diagonal has the smallest id of A and B, so that the perturbation turns A1 first, about that diagonal,
// and X1 is the limit at the crossing of the diagonal with L, a - 4 * e
struct BoxFacesCrossings
{
    Tri f;
    std::vector<Tri> others; // R, S, A1, A2, B1, B2
    std::array<PreciseCutPoint, 3> x; // X2, X1, X3
    std::array<Vector3i, 3> at; // their positions, before the perturbation or in its limit
};

BoxFacesCrossings boxFacesCrossings( FlatFaceLayout layout, const std::array<int, 3>& first )
{
    const auto fr = flatFrame( layout );
    BoxFacesCrossings res;
    res.f = flatFrameFace( fr, first[0] );
    int nextRS = first[1], nextBox = first[2];
    const Tri r = acrossLine( layout, fr.a - 8 * fr.e, 0, nextRS ), s = acrossLine( layout, fr.a + 8 * fr.e, 2, nextRS );
    // the corners from ( s0, -2 ) counterclockwise in s, t
    auto face = [&] ( int s0, int s1, int firstCorner )
    {
        const int cs[4][2] = { { s0, -2 }, { s1, -2 }, { s1, 2 }, { s0, 2 } };
        std::array<PreciseVertCoords, 4> q;
        for ( int i = 0; i < 4; ++i )
        {
            const int c = ( firstCorner + i ) % 4;
            q[c] = { VertId( nextBox++ ), fr.a + cs[c][0] * fr.e + cs[c][1] * fr.h };
        }
        return q;
    };
    const auto qa = face( -12, 4, 1 ), qb = face( -6, 12, 0 );
    const Tri a1 = { qa[0], qa[1], qa[2] }, a2 = { qa[0], qa[2], qa[3] }, b1 = { qb[1], qb[3], qb[0] }, b2 = { qb[1], qb[2], qb[3] };
    res.others = { r, s, a1, a2, b1, b2 };
    res.x[0] = { .tri = r, .tri2 = a2 };
    res.x[1] = { .tri = a1, .tri2 = b1 };
    res.x[2] = { .tri = b2, .tri2 = s };
    res.at = { fr.a - 8 * fr.e, fr.a - 4 * fr.e, fr.a + 8 * fr.e };
    return res;
}

// the index of the crossing of the cuts by a and b in pts, or -1
int crossingIndex( const CutPoints& pts, const Tri& a, const Tri& b )
{
    for ( int i = 0; i < int( pts.defs.size() ); ++i )
    {
        const auto& d = pts.defs[i];
        if ( d.isCrossing() && ( ( d.tri[0].id == a[0].id && d.tri2[0].id == b[0].id ) || ( d.tri[0].id == b[0].id && d.tri2[0].id == a[0].id ) ) )
            return i;
    }
    return -1;
}

// checks the points of f with three crossings xs on one line with no known line through two of them by checkSet, with every triangle against
// the expansion of the perturbation and the exact positions of the crossings in limits, and that the expansion alone gives the orientation
// of the crossings in any order, and ccw the same
void checkLineCrossings( CutTrianglePredicates& preds, const Tri& f, const CutPoints& pts, const std::array<VertId, 3>& xs,
    const std::vector<std::optional<Fraction<FastInt512>>>& limits, OrderStats& orderStats, CcwStats& ccwStats )
{
    checkSet<FastInt512>( preds, f, pts, orderStats, ccwStats, 1, limits );
    const auto [x, y, z] = xs;
    EXPECT_FALSE( preds.ccwByLines( x, y, z ).has_value() );
    const auto c = preds.ccwByPerturbation( x, y, z );
    ASSERT_TRUE( c.has_value() );
    EXPECT_EQ( preds.ccw( x, y, z ), *c );
    EXPECT_EQ( preds.ccwByPerturbation( y, z, x ), *c );
    EXPECT_EQ( preds.ccwByPerturbation( z, y, x ), !*c );
    EXPECT_FALSE( preds.failed() );
}

} // anonymous namespace

// Three points on one line before the perturbation with no known line through two of them, which only the expansion of the perturbation orients:
// two crossings of two cuts with no common cut and a crossing of an edge with f, whose perturbation takes 18 vertices, and three crossings of two cuts
// with no common cut, which take 21, more than their degrees fit in int64, so that the expansion takes only the stages before the first one
// whose degrees do not fit; with the ids in several orders, so that different stages decide; the predicates must be consistent (see checkSet)
// and every crossing must be on the segments of its cuts (see checkCrossings)
TEST( MRMesh, CutTrianglePredicatesCrossingsCollinear )
{
    std::mt19937 gen( 16 );
    CutTrianglePredicates preds;
    OrderStats orderStats;
    CcwStats ccwStats;
    int numWrong = 0;
    for ( int rep = 0; rep < 6; ++rep )
    {
        const bool three = rep % 2 == 1;
        const auto [f, others] = collinearCrossings( three, gen );
        auto pts = cutPoints( f, others );
        std::vector<std::optional<Fraction<FastInt512>>> pos;
        const auto crossings = addCrossings( preds, f, others, pts, pos );
        checkSet<FastInt512>( preds, f, pts, orderStats, ccwStats, 1000, pos );
        checkCrossings( preds, pts, crossings, numWrong );
        // the three points on the line y = 0
        const VertId x( crossingIndex( pts, others[0], others[1] ) ), y( crossingIndex( pts, others[2], others[3] ) );
        int z = three ? crossingIndex( pts, others[4], others[5] ) : -1;
        for ( int i = 0; i < int( pts.defs.size() ) && !three; ++i )
            if ( !pts.defs[i].isVertex() && !pts.defs[i].isCrossing() && pts.defs[i].seg[0].id == others[4][0].id && pts.defs[i].seg[1].id == others[4][1].id )
                z = i;
        ASSERT_TRUE( x.valid() && y.valid() && z >= 0 );
        EXPECT_FALSE( preds.ccwByLines( x, y, VertId( z ) ).has_value() );
        const auto c = preds.ccwByPerturbation( x, y, VertId( z ) );
        ASSERT_TRUE( c.has_value() );
        EXPECT_EQ( preds.ccw( x, y, VertId( z ) ), *c );
        EXPECT_EQ( preds.ccw( y, VertId( z ), x ), *c );
        EXPECT_EQ( preds.ccw( y, x, VertId( z ) ), !*c );
        EXPECT_FALSE( preds.failed() );
    }
    EXPECT_EQ( numWrong, 0 );
    EXPECT_GE( ccwStats.byPerturbation, 50 );
}

// The crossings of the cuts by triangles that share vertices with f and with one another, as in selfBoolean (see CutTrianglePredicatesSharedVertices):
// a triangle with a vertex of f cuts f along a fold from that vertex, whose plane has the vertex and the crossings of the fold; and a fold from vertex 0
// of f along x = y crossed at that vertex by a cut in the plane y = 2 x, which enters f there, with the ids in several orders: the crossing coincides
// with the vertex and with the crossing of a side of f with the other cut before the perturbation, and the side of the plane of that cut orders it
// along the fold; the predicates must be consistent (see checkSet), and every crossing must be on the segments of its cuts (see checkCrossings)
TEST( MRMesh, CutTrianglePredicatesCrossingsFolds )
{
    CutTrianglePredicates preds;
    OrderStats orderStats;
    CcwStats ccwStats;
    int numOnFolds = 0, numAtVertex = 0, numWrong = 0;
    auto check = [&] ( const Tri& f, const std::vector<Tri>& others )
    {
        auto pts = cutPoints( f, others );
        std::vector<std::optional<Fraction<std::int64_t>>> pos;
        const auto crossings = addCrossings( preds, f, others, pts, pos );
        // the crossings on a fold, and those at its vertex
        for ( const auto& c : crossings )
            for ( int i = 0; i < 3; ++i )
            {
                const auto& x = pts.defs[c.x];
                if ( !hasVert( x.tri, f[i].id ) && !hasVert( x.tri2, f[i].id ) )
                    continue;
                ++numOnFolds;
                const auto v = fractionOf<std::int64_t>( vertexPoint( f[i] ) );
                numAtVertex += pos[c.x] && compareFractions( *pos[c.x], *v, 0 ) == 0 && compareFractions( *pos[c.x], *v, 1 ) == 0
                    && compareFractions( *pos[c.x], *v, 2 ) == 0;
            }
        checkSet<std::int64_t>( preds, f, pts, orderStats, ccwStats, 10, pos );
        checkCrossings( preds, pts, crossings, numWrong );
    };

    RandomVerts rv( 15, 2 );
    for ( int trial = 0; trial < 600 / cTrialDivisor; ++trial )
    {
        rv.newTrial();
        constexpr int cPool = 8;
        std::vector<PreciseVertCoords> pool;
        for ( int i = 0; i < cPool; ++i )
            pool.push_back( rv.vert() );
        // f and seven other triangles, all different
        std::vector<Tri> tris;
        while ( tris.size() < 8 )
        {
            const Tri t{ pool[rv.index( cPool )], pool[rv.index( cPool )], pool[rv.index( cPool )] };
            if ( t[0].id == t[1].id || t[1].id == t[2].id || t[2].id == t[0].id )
                continue;
            if ( std::none_of( tris.begin(), tris.end(), [&] ( const Tri& u ) { return hasVert( u, t[0].id ) && hasVert( u, t[1].id ) && hasVert( u, t[2].id ); } ) )
                tris.push_back( t );
        }
        check( tris[0], std::vector<Tri>( tris.begin() + 1, tris.end() ) );
    }
    EXPECT_GE( numOnFolds, atLeast( 60, 12 ) );
    numAtVertex = 0;

    std::mt19937 gen( 17 );
    for ( int rep = 0; rep < 16; ++rep )
    {
        std::vector<int> ids( 8 );
        std::iota( ids.begin(), ids.end(), 0 );
        for ( size_t i = ids.size() - 1; i > 0; --i )
            std::swap( ids[i], ids[gen() % ( i + 1 )] );
        int nextId = 0;
        auto vertex = [&] ( int x, int y, int z ) { return PreciseVertCoords{ VertId( ids[nextId++] ), Vector3i( x, y, z ) }; };
        const Tri f = { vertex( 0, 0, 0 ), vertex( 16, 0, 0 ), vertex( 0, 16, 0 ) };
        const Tri t = { f[0], vertex( 2, 6, 1 ), vertex( 6, 2, -1 ) };
        const Tri u = { vertex( -2, -4, -1 ), vertex( 4, 8, -1 ), vertex( 1, 2, 2 ) };
        // the fold by the first or the second plane of the crossing
        check( f, rep % 2 == 0 ? std::vector<Tri>{ t, u } : std::vector<Tri>{ u, t } );
    }
    EXPECT_EQ( numWrong, 0 );
    EXPECT_GE( numAtVertex, 4 );
}

// Triangles with corners of their own at the position of f[0], as where several parts of a mesh touch at a vertex: the crossings of their cuts
// and of their edges with f coincide there, and skipping the first stages of their perturbation (see moverGuards) must not change the answers
TEST( MRMesh, CutTrianglePredicatesCommonCorner )
{
    CutTrianglePredicates preds;
    int numCrossings = 0;
    constexpr int cOthers = 5;
    RandomVerts rv( 9, 2, 3 + 2 * cOthers );
    for ( int trial = 0; trial < 100 / cTrialDivisor; ++trial )
    {
        rv.newTrial();
        const Tri f = rv.tri();
        std::array<PreciseVertCoords, cOthers> ring;
        for ( auto& v : ring )
            v = rv.vert();
        std::vector<Tri> others;
        for ( int i = 0; i < cOthers; ++i )
            others.push_back( { PreciseVertCoords{ rv.vert().id, f[0].pt }, ring[i], ring[( i + 1 ) % cOthers] } );
        auto pts = cutPoints( f, others );
        std::vector<std::optional<Fraction<std::int64_t>>> pos;
        const auto crossings = addCrossings( preds, f, others, pts, pos );
        for ( const auto& c : crossings )
            preds.addPoint( VertId( c.x ), pts.defs[c.x] );
        numCrossings += int( crossings.size() );
        for ( int b = 0; b < int( pts.defs.size() ); ++b )
            for ( int a = 0; a < b; ++a )
                ASSERT_NO_FATAL_FAILURE( checkDirection( preds, VertId( a ), VertId( b ), preds.directionByPerturbation( VertId( a ), VertId( b ) ) ) );
        EXPECT_FALSE( preds.failed() );
    }
    EXPECT_GE( numCrossings, atLeast( 40, 8 ) );
}

// Three crossings of two cuts on one line of a flat face: a face f of mesh A of a boolean cut by three triangles p[k] of mesh B and by three
// triangles q[k] of a flat face of mesh B, whose vertices have larger ids (see flatFaceCrossings); the crossing X_k of the cuts by p[k] and q[k]
// is on the line where f crosses the plane of the q[k], with no known line through two of them, so that only the expansion of the perturbation
// orients them, and the perturbation of the vertices of f and of the p[k] only slides the crossings along that line: the expansion skips
// all their stages (see planeGuards), which took 80 seconds before, since only the vertices of the q[k] move the crossings off the line;
// in general position, as the faces of CAD meshes are (f in z = 0, the q[k] in x = 3 and the p[k] in y = const), with the ids of the q[k]
// before or after those of the p[k], and with the q[k] in x + y = 3 (see FlatFaceLayout): the first vertex of a q[k] moves the crossings
// off the line only by its x coordinate, or by its x and y ones, whose term with the lowest weight decides at its stage, above the place
// of the stage, which took seconds with the ids of the q[k] last, expanded with all the vertices before it; and in each layout with X_0
// on the edge of q[0] opposite its vertex of the smallest id of the q[k], which perturbed alone leaves the crossings in place, so that
// its stage is expanded with all the vertices before it, which takes 0.2 to 5 seconds in Release with the ids of the q[k] last, so they come
// first there; with the corners of f and the ends of the cuts by the p[k] (see cutPoints), the predicates must be consistent (see checkSet),
// and the expansion alone must give the same orientation of the crossings in any order
TEST( MRMesh, CutTrianglePredicatesFlatFaceCrossings )
{
    CutTrianglePredicates preds;
    OrderStats orderStats;
    CcwStats ccwStats;
    // the layout, whether the ids of the q[k] come first, and whether X_0 is on an edge of q[0] (see flatFaceCrossings)
    const std::tuple<FlatFaceLayout, bool, bool> sets[] =
    {
        { FlatFaceLayout::General, false, false }, { FlatFaceLayout::Cad, true, false }, { FlatFaceLayout::Cad, false, false },
        { FlatFaceLayout::Diagonal, false, false }, { FlatFaceLayout::General, true, true }, { FlatFaceLayout::Cad, true, true },
        { FlatFaceLayout::Diagonal, true, true }
    };
    for ( const auto& [layout, qFirst, onEdge] : sets )
    {
        const auto s = flatFaceCrossings( layout, qFirst, onEdge );
        auto pts = cutPoints( s.f, { s.p[0], s.p[1], s.p[2] } );
        std::vector<std::optional<Fraction<FastInt512>>> limits( pts.defs.size() );
        std::array<VertId, 3> xs;
        for ( int k = 0; k < 3; ++k )
        {
            xs[k] = VertId( int( pts.defs.size() ) );
            // the planes of a crossing in either order
            PreciseCutPoint x;
            x.tri = k == 1 ? s.q[k] : s.p[k];
            x.tri2 = k == 1 ? s.p[k] : s.q[k];
            pts.add( x, cutBit( k ) );
            limits.push_back( fractionOf<FastInt512>( vertexPoint( { VertId( 0 ), s.x[k] } ) ) );
        }
        EXPECT_EQ( int( pts.defs.size() ), 12 );
        checkLineCrossings( preds, s.f, pts, xs, limits, orderStats, ccwStats );
    }
    EXPECT_EQ( ccwStats.perturbed, 7 );
}

// Three crossings on the line L where a face f crosses the plane Pi of the coplanar faces of two overlapping boxes of a self-intersecting mesh,
// each face split into two triangles (see boxFacesCrossings): X1 of the cuts by A1 and B1 of the two faces, parallel ones, at the limit of their
// perturbed crossing, and X2 and X3 of the cuts by the other triangles A2 and B2 with the cuts by the triangles R and S across L, with no known
// line through two of them, so that only the expansion of the perturbation orients them; X1 is undefined with the vertex of a stage perturbed
// alone, so every stage from the first one of a vertex of the faces (see planeGuards) is expanded with all the vertices before it, which takes
// seconds in Release with the ids of the faces after those of f, R and S, so they come first here; with Pi in general position, and with f
// in z = 0 and Pi in x = 3, as in CAD meshes; with the corners of f, the ends of all the cuts and the crossings of the edges of the faces with f
// (see cutPoints), the predicates must be consistent (see checkSet), with X1 at the crossing of the diagonal of A with L, and the expansion alone
// must give the same orientation of the crossings in any order
TEST( MRMesh, CutTrianglePredicatesBoxFacesCrossings )
{
    CutTrianglePredicates preds;
    OrderStats orderStats;
    CcwStats ccwStats;
    for ( auto layout : { FlatFaceLayout::General, FlatFaceLayout::Cad } )
    {
        const auto s = boxFacesCrossings( layout, { 8, 11, 0 } );
        for ( int k = 0; k < 3; ++k )
            EXPECT_EQ( findThreeTrianglesIntersection( s.f, s.x[k].tri, s.x[k].tri2 ), Vector3d( s.at[k] ) );
        auto pts = cutPoints( s.f, s.others );
        std::vector<std::optional<Fraction<FastInt512>>> limits( pts.defs.size() );
        // the cuts of X2, X1, X3 by others: R, S, A1, A2, B1, B2
        const int cuts[3] = { cutBit( 0 ) | cutBit( 3 ), cutBit( 2 ) | cutBit( 4 ), cutBit( 1 ) | cutBit( 5 ) };
        std::array<VertId, 3> xs;
        for ( int k = 0; k < 3; ++k )
        {
            xs[k] = VertId( int( pts.defs.size() ) );
            pts.add( s.x[k], cuts[k] );
            limits.push_back( fractionOf<FastInt512>( vertexPoint( { VertId( 0 ), s.at[k] } ) ) );
        }
        EXPECT_EQ( int( pts.defs.size() ), 16 );
        checkLineCrossings( preds, s.f, pts, xs, limits, orderStats, ccwStats );
    }
    EXPECT_GE( orderStats.perturbed, 2 );
    EXPECT_GE( ccwStats.perturbed, 40 );
    EXPECT_GE( ccwStats.lines, 140 );
}

namespace
{

// the triangles of CutTrianglePredicatesSelfIntersectingFace with the ids in the order of gen: f, and the others cutting it: the four triangles
// of the multiple edge ab, ab o[0] and ab o[1] of one sheet and ab o[2] and ab o[3] of the other one, three long cuts, the last one across the flat
// face in x = 35, the fold from f[0], and the flat face: a strip of three triangles in the plane through ( 10, -20, 0 ) along ( 5, 2, 0 )
// and ( 1, -1, 9 ), with the vertices above and below f in turn, so that their cuts follow one another along one line
struct SelfIntersectingFace
{
    Tri f;
    std::vector<Tri> others;
    PreciseVertCoords a, b;
    std::array<PreciseVertCoords, 4> o;
    int firstStrip = 0; // the index of the first triangle of the flat face in others
};

SelfIntersectingFace selfIntersectingFace( std::mt19937& gen )
{
    std::vector<int> ids( 25 );
    std::iota( ids.begin(), ids.end(), 0 );
    for ( size_t i = ids.size() - 1; i > 0; --i )
        std::swap( ids[i], ids[gen() % ( i + 1 )] );
    int nextId = 0;
    auto vertex = [&] ( int x, int y, int z ) { return PreciseVertCoords{ VertId( ids[nextId++] ), Vector3i( x, y, z ) }; };
    SelfIntersectingFace res;
    auto& f = res.f;
    f = { vertex( -100, -90, 3 ), vertex( 130, -80, -4 ), vertex( -90, 120, 5 ) };
    res.a = vertex( 10, 5, -40 );
    res.b = vertex( 15, 8, 40 );
    res.o = { vertex( 91, 20, 20 ), vertex( -63, -21, -20 ), vertex( 12, 86, 25 ), vertex( 10, -70, -25 ) };
    for ( const auto& w : res.o )
        res.others.push_back( { res.a, res.b, w } );
    res.others.push_back( { vertex( -150, -20, -60 ), vertex( 160, 10, -50 ), vertex( 0, 30, 90 ) } );
    res.others.push_back( { vertex( -60, -120, 70 ), vertex( -20, 140, 60 ), vertex( 40, -10, -80 ) } );
    res.others.push_back( { vertex( 30, -100, -50 ), vertex( 40, 100, -50 ), vertex( 35, 0, 80 ) } );
    res.others.push_back( { f[0], vertex( -20, -60, 50 ), vertex( -40, -10, -45 ) } );
    std::array<PreciseVertCoords, 5> strip;
    const int along[5] = { -12, -8, -2, 4, 10 };
    for ( int i = 0; i < 5; ++i )
    {
        const int up = i % 2 ? -5 : 5;
        strip[i] = vertex( 10 + 5 * along[i] + up, -20 + 2 * along[i] - up, 9 * up );
    }
    res.firstStrip = int( res.others.size() );
    for ( int i = 0; i < 3; ++i )
        res.others.push_back( { strip[i], strip[i + 1], strip[i + 2] } );
    return res;
}

} // anonymous namespace

// The points that the force fill of cutMesh gives the predicates in a face f of a self-intersecting mesh, of all kinds together: long cuts split
// at their crossings, a multiple edge ab of four triangles crossing f at P, two sheets crossing along ab, whose cuts go from P, a fold from a vertex
// of f (a triangle with that vertex), and a flat face of three triangles in one plane (as CAD meshes have), whose cuts are on one line, crossed there
// by three other cuts with no known line through two of the crossings (see CutTrianglePredicatesFlatFaceCrossings); with the ids in several orders,
// with P as one point on the four cuts, checked by checkSet, also against the expansion of the perturbation, and with P as two points defined alike
// with their wedges (see CutTrianglePredicatesDefinedAlike), whose order and triangles the shifts of their edges decide; every crossing must be
// on the segments of its cuts (see checkCrossings)
TEST( MRMesh, CutTrianglePredicatesSelfIntersectingFace )
{
    std::mt19937 gen( 18 );
    CutTrianglePredicates preds;
    OrderStats orderStats;
    CcwStats ccwStats, alikeStats;
    int numCrossings = 0, numWrong = 0, numFlatLine = 0, numFlatTriangles = 0;
    const int numReps = cTrialDivisor == 1 ? 4 : 1;
    for ( int rep = 0; rep < numReps; ++rep )
    {
        const auto face = selfIntersectingFace( gen );
        const Tri& f = face.f;
        const auto& others = face.others;
        const auto& a = face.a;
        const auto& b = face.b;
        const auto& o = face.o;
        auto pts = cutPoints( f, others );
        std::vector<std::optional<Fraction<FastInt512>>> pos;
        auto crossings = addCrossings( preds, f, others, pts, pos );
        numCrossings += int( crossings.size() );
        // the crossings on the line of the flat face
        std::vector<VertId> flat;
        for ( const auto& c : crossings )
            if ( pts.lines[c.x] & ~( cutBit( face.firstStrip ) - 1 ) )
                flat.push_back( VertId( c.x ) );
        numFlatLine += int( flat.size() );
        checkSet<FastInt512>( preds, f, pts, orderStats, ccwStats, 1000, pos );
        checkCrossings( preds, pts, crossings, numWrong );
        // the triangles of the crossings on that line with no known line through two of them, which only the expansion of the perturbation orients
        for ( int i = 0; i < int( flat.size() ); ++i )
            for ( int j = i + 1; j < int( flat.size() ); ++j )
                for ( int k = j + 1; k < int( flat.size() ); ++k )
                    numFlatTriangles += !preds.ccwByLines( flat[i], flat[j], flat[k] ).has_value();

        // P as two points defined alike: P1 with the wedge of the first sheet on its cuts, and P2 with the other one on the cuts of the second sheet,
        // which the crossings on these cuts take as their ends; the sheets cross along ab, so the shifts of P1 and P2 point into the angles
        // of their own sheets (see shiftOf)
        const auto [kx, ky] = projectionAxes( f );
        std::vector<Vector2i64> rays;
        for ( const auto& w : o )
            rays.push_back( shiftOf( f, { .seg = { a, b }, .wedge = { w, w } }, kx, ky ) );
        EXPECT_NE( insideAngle2( rays[0], rays[1], rays[2] ), insideAngle2( rays[0], rays[1], rays[3] ) );
        const int n = int( pts.defs.size() );
        int iP = -1;
        for ( int i = 0; i < n; ++i )
            if ( !pts.defs[i].isVertex() && !pts.defs[i].isCrossing() && pts.defs[i].seg[0].id == a.id && pts.defs[i].seg[1].id == b.id )
                iP = i;
        ASSERT_GE( iP, 0 );
        const int iP2 = n, secondSheet = cutBit( 2 ) | cutBit( 3 );
        for ( auto& c : crossings )
            for ( int s = 0; s < 2; ++s )
                if ( pts.lines[c.ends[2 * s]] & pts.lines[c.ends[2 * s + 1]] & secondSheet )
                    for ( int k : { 2 * s, 2 * s + 1 } )
                        if ( c.ends[k] == iP )
                            c.ends[k] = iP2;
        pts.defs[iP].wedge = { o[0], o[1] };
        pts.lines[iP] = cutBit( 0 ) | cutBit( 1 );
        pts.add( { .seg = { b, a }, .tri = f, .wedge = { o[2], o[3] } }, secondSheet );
        pos.resize( n + 1 );
        for ( int i = 0; i <= n; ++i )
            if ( !pts.defs[i].isCrossing() )
                pos[i] = fractionOf<FastInt512>( pts.defs[i] );
        const Vector2i64 shifts[2] = { shiftOf( f, pts.defs[iP], kx, ky ), shiftOf( f, pts.defs[iP2], kx, ky ) };
        auto alikeOf = [&] ( int i ) { return i == iP ? 0 : ( i == iP2 ? 1 : -1 ); };
        // the order of P1 and P2 by their shifts, the others by their exact positions
        auto compare = [&] ( int p, int q, int k ) -> std::optional<int>
        {
            if ( alikeOf( p ) >= 0 && alikeOf( q ) >= 0 )
            {
                const auto d = shifts[alikeOf( p )] - shifts[alikeOf( q )];
                return sgn( k == kx ? d.x : d.y );
            }
            if ( !pos[p] || !pos[q] )
                return {};
            return compareFractions( *pos[p], *pos[q], k );
        };
        // a triangle of P1, P2 and another point z by the first-order term of the shifts, cross( wy - wx, z - P ) for the rotation x, y, z
        // of its vertices, or 0 if it is zero, where the expansion of the perturbation decides; the others by their exact positions
        auto orient = [&] ( int p, int q, int r )
        {
            const int v[3] = { p, q, r };
            for ( int i = 0; i < 3; ++i )
            {
                const int x = v[i], y = v[( i + 1 ) % 3], z = v[( i + 2 ) % 3];
                if ( alikeOf( x ) < 0 || alikeOf( y ) < 0 )
                    continue;
                if ( !pos[z] )
                    return 0;
                const auto w = shifts[alikeOf( y )] - shifts[alikeOf( x )];
                const auto& c = *pos[iP];
                const auto& t = *pos[z];
                const auto dx = t.n[kx] * c.d - c.n[kx] * t.d, dy = t.n[ky] * c.d - c.n[ky] * t.d;
                return ( dy * w.x - dx * w.y ).sign();
            }
            return pos[p] && pos[q] && pos[r] ? orientFractions( *pos[p], *pos[q], *pos[r], kx, ky ) : 0;
        };
        preds.reset( f );
        for ( int i = 0; i <= n; ++i )
            preds.addPoint( VertId( i ), pts.defs[i] );
        ASSERT_FALSE( preds.failed() );
        checkOrder( preds, f, pts, kx, ky, false, compare, orderStats );
        checkCcw( preds, pts, orient, 0, alikeStats );
        // P1 and P2 are on the planes of all four triangles of ab, so on all four cuts as the predicates see them, since the shifts
        // are infinitely smaller than the bulge of the points of a cut with a crossing
        auto onCuts = pts;
        onCuts.lines[iP] = onCuts.lines[iP2] = cutBit( 0 ) | cutBit( 1 ) | secondSheet;
        checkCrossings( preds, onCuts, crossings, numWrong );
    }
    EXPECT_EQ( numWrong, 0 );
    EXPECT_EQ( numCrossings, 7 * numReps );
    EXPECT_EQ( numFlatLine, 4 * numReps );
    EXPECT_EQ( numFlatTriangles, 2 * numReps );
    EXPECT_GE( ccwStats.perturbed, 8 * numReps );
    EXPECT_GE( ccwStats.lines, 60 * numReps );
    EXPECT_GE( ccwStats.byPerturbation, 50 * numReps );
    EXPECT_GE( alikeStats.exact, 2800 * numReps );
}

} // namespace MR
