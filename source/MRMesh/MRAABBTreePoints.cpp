#include "MRAABBTreePoints.h"
#include "MRPointCloud.h"
#include "MRTimer.h"
#include "MRMesh.h"
#include "MRBuffer.h"
#include "MRParallelFor.h"
#include "MRSelectByKey.hpp"
#include "MRSimd4.hpp"
#include "MRPch/MRTBB.h"
#include <tbb/parallel_invoke.h>
#include <algorithm>
#include <bit>
#include <cfloat>
#include <cmath>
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
/// a cloud of at least this many points is sorted by the cells of a grid before the splits
constexpr int cMinPointsToSortByCells = 1 << 21;
/// then the nodes of at least this many points are split by moving whole cells, and the smaller ones are copied to their places first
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

/// some points of one grid cell, which are together in the buffer
struct Piece
{
    int first = 0;
    int n = 0;
    Box3f box;
};

/// n points of a binary node with their box: in the pieces of the buffer, or already in their places [first, first + n) if there are no pieces
struct Part
{
    int first = 0;
    int n = 0;
    Box3f box;
    Vector<Piece> pieces;
};

/// copies the points in the buffer (cells) sorted by the cells of a grid, and returns the cells with points;
/// the grid covers the box of the sample, the points outside of it are in the cells on its border; forChunk( c, f ) calls f( v ) for all points of c-th chunk;
/// returns nothing if some cell has too many points of the sample, or some point has a NaN coordinate
template<typename F>
Vector<Piece> sortByCells( const VertCoords & points, const Vector<Vector3f> & sample, int numPoints, size_t numChunks, F && forChunk, Buffer<Point> & cells )
{
    MR_TIMER;
    Box3f gridBox;
    for ( const auto & p : sample )
    {
        if ( p != p )
            return {};
        gridBox.include( p );
    }
    if ( !gridBox.valid() )
        return {};
    const auto size = gridBox.size();
    const auto sortedDims = findSortedBoxDims( gridBox );
    const float length = size[sortedDims[2]], width = size[sortedDims[1]];
    // if the points are on a surface, then a cell has about 12000 of them
    const int gridSize = int( std::min( 64.0f, std::sqrt( numPoints / 12000.0f * length / width ) ) ); // 64 if length / width is NaN
    const float scale = gridSize / length;
    if ( !( scale > 0 && scale < FLT_MAX ) )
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

    // for each chunk and cell: the number of points, then the place of the next one; the last cell is for the points with NaN
    Vector<Vector<int>> next( numChunks );
    ParallelFor( next, [&] ( size_t c )
    {
        auto & n = next[c];
        n.resize( numCells + 1 );
        forChunk( c, [&] ( VertId v )
        {
            const auto & p = points[v];
            ++n[p == p ? cellOf( p ) : numCells];
        } );
    } );
    Vector<Piece> res;
    int sum = 0;
    for ( int i = 0; i <= numCells; ++i )
    {
        const int first = sum;
        for ( auto & n : next )
            sum += std::exchange( n[i], sum );
        const int num = sum - first;
        if ( i == numCells && num > 0 )
            return {};
        if ( num > 0 )
            res.push_back( { first, num, {} } );
    }
    cells.resize( numPoints );
    // touch the pages in order: if they are touched in random order, pinning this memory for CUDA is slow when it is allocated again
    constexpr int cPointsInPage = 4096 / sizeof( Point );
    ParallelFor( 0, ( numPoints - 1 ) / cPointsInPage + 1, [&] ( int page ) { cells[page * cPointsInPage].id = VertId(); } );
    ParallelFor( next, [&] ( size_t c )
    {
        auto & n = next[c];
        forChunk( c, [&] ( VertId v ) { setPoint( cells[n[cellOf( points[v] )]++], points[v], v ); } );
    } );
    ParallelFor( res, [&] ( size_t i ) { res[i].box = boxOfPoints( cells.data() + res[i].first, res[i].n ); } );
    return res;
}

/// splits each node in two (or four) at the median of the points along the largest dimension of their box
class Maker
{
public:
    Maker( Vector<Point> & points, Buffer<Point> & cells, Vector<SimdNode> & nodes, const Shape & shape )
        : points_( points ), cells_( cells ), nodes_( nodes ), shape_( shape ) {}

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

    /// makes the node with given index of the points of the part, and all its subtree
    void make( int idx, Part part )
    {
        const int n = part.n;
        if ( n < cMinPointsToSplitByCells && !part.pieces.empty() )
        {
            auto * to = points_.data() + part.first;
            for ( const auto & p : part.pieces )
                to = std::copy_n( cells_.data() + p.first, p.n, to );
            part.pieces.clear();
        }
        Part halves[2], halfSlots[2][2];
        split_( part, halves );
        // splits the expanded halves
        auto makeHalf = [&] ( int k )
        {
            if ( shape_.expand( halves[k].n ) )
                split_( halves[k], halfSlots[k] );
            else
                halfSlots[k][0] = std::move( halves[k] );
        };
        if ( n >= cParallelPoints )
            tbb::parallel_invoke( [&] { makeHalf( 0 ); }, [&] { makeHalf( 1 ); } );
        else
        {
            makeHalf( 0 );
            makeHalf( 1 );
        }
        Part * slots[4];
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
        if ( n >= cParallelPoints )
            tbb::parallel_for( 0, ns, makeSlot );
        else
            for ( int i = 0; i < ns; ++i )
                makeSlot( i );
    }

private:
    Vector<Point> & points_;
    Buffer<Point> & cells_;
    Vector<SimdNode> & nodes_;
    const Shape & shape_;

    /// splits the part at firstHalf( n ) of its points along the largest dimension of its box
    void split_( Part & part, Part ( &halves )[2] )
    {
        assert( part.n > cLeaf && part.first % cLeaf == 0 );
        const int splitDim = findSortedBoxDims( part.box )[Vector3i::elements - 1];
        const int a = firstHalf( part.n );
        halves[0].first = part.first;
        halves[0].n = a;
        halves[1].first = part.first + a;
        halves[1].n = part.n - a;
        if ( !part.pieces.empty() )
            return splitPieces_( part.pieces, splitDim, halves );
        // the points with equal coordinates are not ordered, selectByKey places them the same with any standard library
        auto * const p = points_.data() + part.first;
        selectByKey( p, p + a, p + part.n, [splitDim]( const Point & x ) { return x.coord[splitDim]; } );
        auto setBox = [&] ( Part & h ) { h.box = boxOf( h.first, h.n ); };
        if ( part.n >= cParallelPoints )
            tbb::parallel_invoke( [&] { setBox( halves[0] ); }, [&] { setBox( halves[1] ); } );
        else
        {
            setBox( halves[0] );
            setBox( halves[1] );
        }
    }

    /// puts the pieces in the halves; only the pieces that can have the median inside are read and partitioned
    void splitPieces_( const Vector<Piece> & pieces, int splitDim, Part ( &halves )[2] )
    {
        // the median is not greater than the maximum of the first pieces having together more than numLess points
        Vector<std::pair<float, int>> ends( pieces.size() );
        auto bound = [&] ( auto && maxOf, int numLess )
        {
            for ( size_t i = 0; i < pieces.size(); ++i )
                ends[i] = { maxOf( pieces[i].box ), pieces[i].n };
            std::sort( ends.begin(), ends.end() );
            size_t i = 0;
            while ( ( numLess -= ends[i].second ) >= 0 )
                ++i;
            return ends[i].first;
        };
        const float hi = bound( [&] ( const Box3f & b ) { return b.max[splitDim]; }, halves[0].n );
        const float lo = -bound( [&] ( const Box3f & b ) { return -b.min[splitDim]; }, halves[1].n - 1 );

        auto add = [&] ( int k, const Piece & p )
        {
            halves[k].pieces.push_back( p );
            halves[k].box.include( p.box );
        };
        Vector<Piece> mid;
        int numMid = 0, nth = halves[0].n;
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
                mid.push_back( p );
                numMid += p.n;
            }
        }
        Buffer<float> keys( numMid );
        auto * key = keys.data();
        for ( const auto & p : mid )
            for ( int i = 0; i < p.n; ++i )
                *key++ = cells_[p.first + i].coord[splitDim];
        selectByKey( keys.data(), keys.data() + nth, keys.data() + numMid, [] ( float x ) { return x; } );
        const float median = keys[nth];
        auto numEqual = std::count( keys.data(), keys.data() + nth, median ); // the points equal to the median in the first half
        for ( const auto & p : mid )
        {
            auto * const first = cells_.data() + p.first, * const last = first + p.n;
            auto * m = SelectByKey::partition( first, last, [=] ( const Point & x ) { return x.coord[splitDim] < median; } );
            if ( numEqual > 0 )
            {
                const auto k = std::min( numEqual, SelectByKey::partition( m, last, [=] ( const Point & x ) { return x.coord[splitDim] == median; } ) - m );
                m += k;
                numEqual -= k;
            }
            const int n0 = int( m - first );
            if ( n0 > 0 )
                add( 0, { p.first, n0, boxOfPoints( first, n0 ) } );
            if ( n0 < p.n )
                add( 1, { p.first + n0, p.n - n0, boxOfPoints( m, p.n - n0 ) } );
        }
    }
};

} // anonymous namespace

static void makeTree( const VertCoords & points, const VertBitSet & validPoints,
    Vector<Point> & orderedPoints, Vector<SimdNode> & nodes, Box3f & box )
{
    MR_TIMER;

    const auto & blocks = validPoints.bits();
    const size_t chunkBlocks = std::max( size_t( 1024 ), blocks.size() / 64 + 1 ); // at most 64 chunks: sortByCells counts the points of each one in all cells
    const size_t numChunks = ( blocks.size() + chunkBlocks - 1 ) / chunkBlocks;
    Vector<int> numValidBefore( numChunks + 1 );
    for ( size_t c = 0; c < numChunks; ++c )
        numValidBefore[c + 1] = numValidBefore[c] + int( countSetBits( blocks.data() + c * chunkBlocks, std::min( chunkBlocks, blocks.size() - c * chunkBlocks ) ) );
    const int numPoints = numValidBefore.back();
    if ( numPoints <= 0 )
        return;

    // calls f( v ) for all valid points of the chunk
    auto forChunk = [&] ( size_t c, auto && f )
    {
        for ( size_t b = c * chunkBlocks, bEnd = std::min( b + chunkBlocks, blocks.size() ); b < bEnd; ++b )
            for ( auto bits = blocks[b]; bits; bits &= bits - 1 )
                f( VertId( b * BitSet::bits_per_block + std::countr_zero( bits ) ) );
    };

    orderedPoints.resizeNoInit( numPoints );
    Buffer<Point> cells;
    Part root{ .n = numPoints };
    if ( numPoints >= cMinPointsToSortByCells )
    {
        // the step is odd: an organized cloud often has 2^k points in a row, and all points of the sample must not be in a few columns
        const size_t step = validPoints.size() / 4096 | 1;
        Vector<Vector3f> sample;
        for ( size_t i = 0; i < validPoints.size(); i += step )
            if ( const auto bits = blocks[i / BitSet::bits_per_block] >> ( i % BitSet::bits_per_block ) )
                sample.push_back( points[VertId( i + std::countr_zero( bits ) )] );
        root.pieces = sortByCells( points, sample, numPoints, numChunks, forChunk, cells );
    }
    if ( root.pieces.empty() )
        ParallelFor( size_t( 0 ), numChunks, [&] ( size_t c )
        {
            int rank = numValidBefore[c];
            forChunk( c, [&] ( VertId v ) { setPoint( orderedPoints[rank++], points[v], v ); } );
        } );

    const Shape shape( numPoints );
    Maker maker( orderedPoints, cells, nodes, shape );
    if ( root.pieces.empty() )
        box = maker.boxOf( 0, numPoints );
    for ( const auto & p : root.pieces )
        box.include( p.box );
    root.box = box;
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
