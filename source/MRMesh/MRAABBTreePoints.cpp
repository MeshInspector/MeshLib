#include "MRAABBTreePoints.h"
#include "MRPointCloud.h"
#include "MRTimer.h"
#include "MRMesh.h"
#include "MRBuffer.h"
#include "MRParallelFor.h"
#include "MRSelectByKey.hpp"
#include "MRSimd4.hpp"
#include "MRPch/MRTBB.h"
#include <algorithm>
#include <bit>
#include <cfloat>
#include <cmath>
#include <random>
#include <unordered_map>
#include <utility>

namespace MR
{

namespace
{

using Point = AABBTreePoints::Point;
using SimdNode = AABBTreePoints::SimdNode;
constexpr int cLeaf = AABBTreePoints::MaxNumPointsInLeaf;

/// the box of n points as Box3f::include( coord ) of each one, but with whole points in SIMD registers (their ids are in the unused lanes);
/// otherwise clang vectorizes the six float bounds with a long chain of shuffles from point to point
Box3f boxOfPoints( const Point * p, int n )
{
    using namespace Simd4;
    static_assert( sizeof( Point ) == 4 * sizeof( float ) );
    F lo = set1( FLT_MAX ), hi = set1( -FLT_MAX );
    for ( int i = 0; i < n; ++i )
    {
        const F v = loadu( &p[i].coord.x );
        lo = min( v, lo ); // as in Box3f::include, a NaN coordinate is skipped
        hi = max( v, hi );
    }
    alignas( 16 ) float l[4], h[4];
    store( l, lo );
    store( h, hi );
    return Box3f( Vector3f( l[0], l[1], l[2] ), Vector3f( h[0], h[1], h[2] ) );
}

/// not p = { coord, id }, which MSVC assembles on the stack and copies by one wider load, waiting for the stores
inline void setPoint( Point & p, const Vector3f & coord, VertId id )
{
    p.coord = coord;
    p.id = id;
}

/// the nodes of at least this many points are made in parallel
constexpr int cParallelPoints = 8192;
/// the box of at least this many points is computed in parallel
constexpr int cParallelBox = 1 << 17;
/// a cloud of at least this many points is first sorted by the cells of a grid
constexpr int cMinPointsToSortByCells = 1 << 21;
/// then its nodes of at least this many points are split by moving whole cells (also their halves), and the points of the smaller ones are first copied to their places
constexpr int cMinPointsToSplitByCells = 1 << 16;

/// the number of points in the first half of a binary node of n > cLeaf points: the middle rounded up to whole leaves
inline int firstHalf( int n )
{
    const int m = n / 2;
    return m + ( cLeaf - m % cLeaf ) % cLeaf;
}

/// the shape of the tree, which depends only on the number of points: the tree is the binary tree of halves
/// (each split at firstHalf), with the binary levels grouped by two from the leaves up;
/// so a binary node of an odd height is not a node of this tree, and its children are in the slots of its parent
class Shape
{
public:
    /// fills the cache for all nodes of the tree of n points; afterwards it is only read, so the parallel build can share it
    explicit Shape( int n ) { height( n ); count( n ); }

    /// the sizes of the children of a node of n > cLeaf points
    int slots( int n, int ( &s )[4] ) const
    {
        int ns = 0;
        const int a = firstHalf( n );
        for ( int h : { a, n - a } )
        {
            if ( expand( h ) )
            {
                const int q = firstHalf( h );
                s[ns++] = q;
                s[ns++] = h - q;
            }
            else
                s[ns++] = h;
        }
        return ns;
    }

    /// whether the binary node of n points is skipped, and its children are put in the slots of its parent
    bool expand( int n ) const { return n > cLeaf && info_.at( n ).height % 2 != 0; }

    /// the number of nodes in the subtree of the node of n > cLeaf points, including itself
    int count( int n ) const { return info_.at( n ).count; }

private:
    struct Info { int height = 0; int count = 0; };
    std::unordered_map<int, Info> info_;

    int height( int n )
    {
        if ( n <= cLeaf )
            return 0;
        if ( auto it = info_.find( n ); it != info_.end() )
            return it->second.height;
        const int a = firstHalf( n );
        const int h = 1 + std::max( height( a ), height( n - a ) );
        info_[n].height = h;
        return h;
    }

    int count( int n )
    {
        int s[4];
        const int ns = slots( n, s );
        int c = 1;
        for ( int i = 0; i < ns; ++i )
            if ( s[i] > cLeaf )
                c += count( s[i] );
        info_[n].count = c;
        return c;
    }
};

/// some points of one grid cell with their box
struct CellPiece
{
    Point * first = nullptr;
    int n = 0;
    Box3f box;
};

/// n points of a binary node with their box: in the pieces if there are any, otherwise already in their places [first, first + n) in the tree
struct NodePoints
{
    int first = 0;
    int n = 0;
    Box3f box;
    Vector<CellPiece> pieces;
};

inline bool hasNan( const Vector3f & p ) { return p != p; }

/// sorts the valid points by the cells of a grid in the buffer, and returns the cells with points;
/// returns nothing if too many points are in one cell, or some have NaN coordinates
template<typename F>
Vector<CellPiece> sortByCells( const VertCoords & points, const VertBitSet & validPoints, int numPoints, size_t numChunks, F && forValidInChunk, Buffer<Point> & pointsByCells )
{
    MR_TIMER;
    // about 4096 points with random steps between them: with equal steps they can be in a few columns of an organized cloud
    std::mt19937 rng;
    const unsigned maxStep = unsigned( validPoints.size() / 2048 );
    Vector<Vector3f> sample;
    Box3f gridBox;
    for ( auto v = validPoints.find_first(); v; v = validPoints.find_next( v + int( rng() % maxStep ) ) )
    {
        const auto & p = points[v];
        if ( hasNan( p ) )
            return {};
        sample.push_back( p );
        gridBox.include( p );
    }

    const auto size = gridBox.size();
    const auto sortedDims = findSortedBoxDims( gridBox );
    const float length = size[sortedDims[2]], width = size[sortedDims[1]];
    // at most 64 cells in a row, and about 12000 points in a cell if they are on a surface
    const int gridSize = int( std::min( 64.0f, std::sqrt( numPoints / 12000.0f * length / width ) ) );
    const float scale = gridSize / length;
    if ( !std::isnormal( scale ) ) // the sampled points are all equal, or some are infinite
        return {};
    Vector3i dims;
    for ( int i = 0; i < 3; ++i )
        dims[i] = std::min( gridSize, 1 + int( size[i] * scale ) );
    const int numCells = dims.x * dims.y * dims.z;
    const Vector3f maxCell( dims - Vector3i::diagonal( 1 ) );
    auto cellOf = [&] ( const Vector3f & p )
    {
        Vector3i c;
        for ( int i = 0; i < 3; ++i )
            c[i] = int( std::clamp( ( p[i] - gridBox.min[i] ) * scale, 0.0f, maxCell[i] ) );
        return c.x + dims.x * ( c.y + dims.y * c.z );
    };

    Vector<int> numSampled( numCells );
    for ( const auto & p : sample )
        if ( ++numSampled[cellOf( p )] > std::ssize( sample ) / 16 )
            return {};

    Vector<Vector<int>> countsThenPos( numChunks ); // of the cells in each chunk
    ParallelFor( countsThenPos, [&] ( size_t c )
    {
        auto & counts = countsThenPos[c];
        counts.resize( numCells );
        forValidInChunk( c, [&] ( VertId v )
        {
            if ( const auto & p = points[v]; !hasNan( p ) )
                ++counts[cellOf( p )];
        } );
    } );
    pointsByCells.resize( numPoints );
    Vector<CellPiece> res;
    int sum = 0;
    for ( int cell = 0; cell < numCells; ++cell )
    {
        const int first = sum;
        for ( auto & chunk : countsThenPos )
            sum += std::exchange( chunk[cell], sum );
        if ( sum > first )
            res.push_back( { pointsByCells.data() + first, sum - first } );
    }
    if ( sum < numPoints ) // the points with NaN are not counted
        return {};

    // touch the pages in order, otherwise pinning this memory for CUDA is slow when it is allocated again
    constexpr int cPointsInPage = 4096 / sizeof( Point );
    ParallelFor( 0, ( numPoints - 1 ) / cPointsInPage + 1, [&] ( int page ) { pointsByCells[page * cPointsInPage].id = VertId(); } );
    ParallelFor( countsThenPos, [&] ( size_t c )
    {
        auto & pos = countsThenPos[c];
        forValidInChunk( c, [&] ( VertId v ) { setPoint( pointsByCells[pos[cellOf( points[v] )]++], points[v], v ); } );
    } );
    ParallelFor( res, [&] ( size_t i ) { res[i].box = boxOfPoints( res[i].first, res[i].n ); } );
    return res;
}

/// splits the pieces at the median of their points along given dimension between the halves, which have only the numbers of points yet;
/// only the pieces that can have the median inside are read and partitioned
void splitPieces( const Vector<CellPiece> & pieces, int splitDim, NodePoints ( &halves )[2] )
{
    int nth = halves[0].n;
    // the median is between its values for the points moved to the min and to the max corners of the boxes of their pieces
    Vector<std::pair<float, int>> corners( pieces.size() );
    auto medianOfCorners = [&] ( Vector3f Box3f::* corner )
    {
        for ( size_t i = 0; i < pieces.size(); ++i )
            corners[i] = { ( pieces[i].box.*corner )[splitDim], pieces[i].n };
        std::sort( corners.begin(), corners.end() );
        auto it = corners.begin();
        for ( int numBefore = nth; numBefore >= it->second; ++it )
            numBefore -= it->second;
        return it->first;
    };
    const float lo = medianOfCorners( &Box3f::min ), hi = medianOfCorners( &Box3f::max );

    auto add = [&] ( int k, const CellPiece & p )
    {
        halves[k].pieces.push_back( p );
        halves[k].box.include( p.box );
    };
    Vector<CellPiece> toSplit;
    int numToSplit = 0;
    for ( const auto & p : pieces )
    {
        if ( p.box.max[splitDim] < lo )
        {
            add( 0, p );
            nth -= p.n;
        }
        else if ( p.box.min[splitDim] > hi )
            add( 1, p );
        else
        {
            toSplit.push_back( p );
            numToSplit += p.n;
        }
    }

    Buffer<float> coords( numToSplit );
    auto * coordsEnd = coords.data();
    for ( const auto & p : toSplit )
        coordsEnd = std::transform( p.first, p.first + p.n, coordsEnd, [splitDim] ( const Point & x ) { return x.coord[splitDim]; } );
    selectByKey( coords.data(), coords.data() + nth, coordsEnd, [] ( float x ) { return x; } );
    const float median = coords[nth];
    auto numEqualInFirst = std::count( coords.data(), coords.data() + nth, median );
    for ( const auto & p : toSplit )
    {
        auto * const last = p.first + p.n;
        auto * mid = SelectByKey::partition( p.first, last, [=] ( const Point & x ) { return x.coord[splitDim] < median; } );
        if ( numEqualInFirst > 0 )
        {
            auto * const equalEnd = SelectByKey::partition( mid, last, [=] ( const Point & x ) { return x.coord[splitDim] == median; } );
            const auto numEqual = std::min( numEqualInFirst, equalEnd - mid );
            mid += numEqual;
            numEqualInFirst -= numEqual;
        }
        if ( const int n = int( mid - p.first ); n > 0 )
            add( 0, { p.first, n, boxOfPoints( p.first, n ) } );
        if ( const int n = int( last - mid ); n > 0 )
            add( 1, { mid, n, boxOfPoints( mid, n ) } );
    }
}

/// calls f( i ) for all i in [0, num), in parallel if they have many points together
template<typename F>
void forParts( int num, int numPoints, const F & f )
{
    if ( numPoints >= cParallelPoints )
        tbb::parallel_for( 0, num, f );
    else
        for ( int i = 0; i < num; ++i )
            f( i );
}

/// splits each node in two (or four) at the median of the points along the largest dimension of their box
class Maker
{
public:
    Maker( Vector<Point> & points, Vector<SimdNode> & nodes, const Shape & shape ) : points_( points ), nodes_( nodes ), shape_( shape ) {}

    Box3f boxOf( int first, int n ) const
    {
        if ( n < cParallelBox )
            return boxOfPoints( points_.data() + first, n );
        return tbb::parallel_reduce( tbb::blocked_range<int>( first, first + n, cParallelBox / 8 ), Box3f(),
            [&] ( const tbb::blocked_range<int> & range, Box3f curr )
            {
                curr.include( boxOfPoints( points_.data() + range.begin(), int( range.size() ) ) );
                return curr;
            },
            [] ( Box3f a, const Box3f & b ) { a.include( b ); return a; } );
    }

    /// restores the original order of the points of a leaf
    void sortLeaf( int first, int n )
    {
        std::sort( points_.data() + first, points_.data() + first + n, [] ( const Point & a, const Point & b ) { return a.id < b.id; } );
    }

    /// makes the node with given index of given points, and all its subtree
    void make( int idx, NodePoints pts )
    {
        const int n = pts.n;
        if ( n < cMinPointsToSplitByCells )
        {
            auto * place = points_.data() + pts.first;
            for ( const auto & p : pts.pieces )
                place = std::copy_n( p.first, p.n, place );
            pts.pieces.clear();
        }
        NodePoints halves[2], halfSlots[2][2];
        split_( pts, halves );
        auto makeHalf = [&] ( int k )
        {
            if ( shape_.expand( halves[k].n ) )
                split_( halves[k], halfSlots[k] );
            else
                halfSlots[k][0] = std::move( halves[k] );
        };
        forParts( 2, n, makeHalf );
        NodePoints * slots[4];
        int ns = 0;
        for ( auto & hs : halfSlots )
            for ( auto & sl : hs )
                if ( sl.n > 0 )
                    slots[ns++] = &sl;

        int childIdx[4];
        SimdNode & node = nodes_[idx];
        int next = idx + 1;
        for ( int i = 0; i < 4; ++i )
        {
            if ( i >= ns )
            {
                node.setEmpty( i );
                node.child[i] = 0;
                continue;
            }
            const auto & s = *slots[i];
            node.set( i, s.box );
            if ( s.n > cLeaf )
            {
                node.child[i] = childIdx[i] = next;
                next += shape_.count( s.n );
            }
            else
            {
                node.child[i] = ~( s.first / cLeaf );
                childIdx[i] = -1;
            }
        }
        assert( next == idx + shape_.count( n ) );

        auto makeSlot = [&] ( int i )
        {
            auto & s = *slots[i];
            if ( childIdx[i] >= 0 )
                make( childIdx[i], std::move( s ) );
            else
                sortLeaf( s.first, s.n );
        };
        forParts( ns, n, makeSlot );
    }

private:
    Vector<Point> & points_;
    Vector<SimdNode> & nodes_;
    const Shape & shape_;

    /// splits the points at firstHalf( n ) along the largest dimension of their box
    void split_( const NodePoints & pts, NodePoints ( &halves )[2] )
    {
        assert( pts.n > cLeaf && pts.first % cLeaf == 0 );
        const int splitDim = findSortedBoxDims( pts.box )[Vector3i::elements - 1];
        const int a = firstHalf( pts.n );
        halves[0].first = pts.first;
        halves[0].n = a;
        halves[1].first = pts.first + a;
        halves[1].n = pts.n - a;
        if ( !pts.pieces.empty() )
            return splitPieces( pts.pieces, splitDim, halves );
        // the points with equal coordinates are not ordered, selectByKey places them the same with any standard library
        auto * const p = points_.data() + pts.first;
        selectByKey( p, p + a, p + pts.n, [splitDim]( const Point & x ) { return x.coord[splitDim]; } );
        forParts( 2, pts.n, [&] ( int k ) { halves[k].box = boxOf( halves[k].first, halves[k].n ); } );
    }
};

} // anonymous namespace

static void makeTree( const VertCoords & points, const VertBitSet & validPoints,
    Vector<Point> & orderedPoints, Vector<SimdNode> & nodes, Box3f & box )
{
    MR_TIMER;

    const auto & blocks = validPoints.bits();
    const size_t chunkBlocks = std::max( size_t( 1024 ), blocks.size() / 64 + 1 ); // at most 64 chunks: sortByCells has a counter for each chunk and cell
    const size_t numChunks = ( blocks.size() + chunkBlocks - 1 ) / chunkBlocks;
    Vector<int> numValidBefore( numChunks + 1 );
    for ( size_t c = 0; c < numChunks; ++c )
        numValidBefore[c + 1] = numValidBefore[c] + int( countSetBits( blocks.data() + c * chunkBlocks, std::min( chunkBlocks, blocks.size() - c * chunkBlocks ) ) );
    const int numPoints = numValidBefore.back();
    if ( numPoints <= 0 )
        return;

    auto forValidInChunk = [&] ( size_t c, auto && f )
    {
        for ( size_t b = c * chunkBlocks, bEnd = std::min( b + chunkBlocks, blocks.size() ); b < bEnd; ++b )
            for ( auto bits = blocks[b]; bits; bits &= bits - 1 )
                f( VertId( b * BitSet::bits_per_block + std::countr_zero( bits ) ) );
    };

    orderedPoints.resizeNoInit( numPoints );
    const Shape shape( numPoints );
    Maker maker( orderedPoints, nodes, shape );
    Buffer<Point> pointsByCells;
    NodePoints root{ .n = numPoints };
    if ( numPoints >= cMinPointsToSortByCells )
        root.pieces = sortByCells( points, validPoints, numPoints, numChunks, forValidInChunk, pointsByCells );
    for ( const auto & p : root.pieces )
        root.box.include( p.box );
    if ( root.pieces.empty() )
    {
        ParallelFor( size_t( 0 ), numChunks, [&] ( size_t c )
        {
            int rank = numValidBefore[c];
            forValidInChunk( c, [&] ( VertId v ) { setPoint( orderedPoints[rank++], points[v], v ); } );
        } );
        root.box = maker.boxOf( 0, numPoints );
    }
    box = root.box;
    if ( numPoints <= cLeaf )
    {
        maker.sortLeaf( 0, numPoints );
        return;
    }
    nodes.resizeNoInit( size_t( shape.count( numPoints ) ) );
    maker.make( 0, std::move( root ) );
}

AABBTreePoints::AABBTreePoints( const PointCloud& pointCloud )
{
    makeTree( pointCloud.points, pointCloud.validPoints, orderedPoints_, simdNodes_, box_ );
}

AABBTreePoints::AABBTreePoints( const Mesh& mesh )
{
    makeTree( mesh.points, mesh.topology.getValidVerts(), orderedPoints_, simdNodes_, box_ );
}

AABBTreePoints::AABBTreePoints( const VertCoords & points, const VertBitSet * validPoints )
{
    if ( validPoints )
        makeTree( points, *validPoints, orderedPoints_, simdNodes_, box_ );
    else
        makeTree( points, VertBitSet( points.size(), true ), orderedPoints_, simdNodes_, box_ );
}

void AABBTreePoints::getLeafOrder( VertBMap & vertMap ) const
{
    MR_TIMER;
    VertId newId = 0_v;
    for ( const auto & p : orderedPoints_ )
        vertMap.b[p.id] = newId++;
    vertMap.tsize = int( newId );
}

void AABBTreePoints::getLeafOrderAndReset( VertBMap& vertMap )
{
    MR_TIMER;
    VertId newId = 0_v;
    for ( auto & p : orderedPoints_ )
    {
        vertMap.b[p.id] = newId;
        p.id = newId++;
    }
    vertMap.tsize = int( newId );
}

size_t AABBTreePoints::heapBytes() const
{
    return simdNodes_.heapBytes() + orderedPoints_.heapBytes();
}

void AABBTreePoints::refit( const VertCoords & newCoords, const VertBitSet * changedVerts )
{
    MR_TIMER;
    if ( orderedPoints_.empty() )
        return;

    // updates the changed points of the leaf, and returns its new box if any point has changed
    auto refitLeaf = [&] ( int leaf, Box3f & box )
    {
        const auto [first, last] = leafPointRange( leaf );
        bool changed = false;
        for ( int i = first; i < last; ++i )
        {
            auto & p = orderedPoints_[i];
            if ( !changedVerts || changedVerts->test( p.id ) )
            {
                p.coord = newCoords[p.id];
                changed = true;
            }
            else
                assert( p.coord == newCoords[p.id] );
        }
        if ( !changed )
            return false;
        box = boxOfPoints( orderedPoints_.data() + first, last - first );
        return true;
    };

    if ( simdNodes_.empty() )
    {
        Box3f box;
        if ( refitLeaf( 0, box ) )
            box_ = box;
        return;
    }

    // updates the subtree of the node, and returns true if its box has changed; the top levels are updated in parallel
    auto refitNode = [&] ( int n, int depth, auto && self ) -> bool
    {
        auto & node = simdNodes_[n];
        bool changed[MaxChildren] = {};
        auto refitChild = [&] ( int i )
        {
            const int c = node.child[i];
            if ( c < 0 )
            {
                Box3f box;
                if ( ( changed[i] = refitLeaf( ~c, box ) ) )
                    node.set( i, box );
            }
            else if ( ( changed[i] = self( c, depth + 1, self ) ) )
                node.set( i, simdNodes_[c].getUnion() );
        };
        const int numCh = 1 + ( node.child[1] != 0 ) + ( node.child[2] != 0 ) + ( node.child[3] != 0 );
        if ( depth < 4 )
            tbb::parallel_for( 0, numCh, refitChild );
        else
            for ( int i = 0; i < numCh; ++i )
                refitChild( i );
        return changed[0] || changed[1] || changed[2] || changed[3];
    };
    if ( refitNode( 0, 0, refitNode ) )
        box_ = simdNodes_[0].getUnion();
}

} // namespace MR
