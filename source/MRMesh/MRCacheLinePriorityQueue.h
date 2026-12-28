#pragma once

#include "MRMacros.h"
#include "MRAllocator.h"
#include "MRVector.h"
#include "MRParallelFor.h"
#include "MRTimer.h"
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <functional>
#include <span>
#include <type_traits>

#if defined( __aarch64__ ) && defined( __ARM_NEON )
#define MR_CACHE_LINE_QUEUE_NEON
#include <arm_neon.h>
#endif

namespace MR
{

/// whether T declares static member cUint64Key = true
template <typename T, typename = void>
inline constexpr bool cDeclaresUint64Key = false;
template <typename T>
inline constexpr bool cDeclaresUint64Key<T, std::void_t<decltype( T::cUint64Key )>> = T::cUint64Key;

/// similar to std::priority_queue, but the heap is d-ary, where the children of each node occupy exactly one cache line:
/// faster for large queues, where each level of a binary heap costs a cache miss;
/// T must have static member cAllocAlignment = 64 for Allocator<T>, and 64 must be divisible by sizeof( T );
/// T can declare static member cUint64Key = true, if it is one std::uint64_t, and operator < compares it:
/// then with std::less<T> the greatest children are found by SIMD where available
template <typename T, typename P = std::less<T>>
class CacheLinePriorityQueue
{
public:
    static constexpr size_t cLineSize = 64;
    static_assert( cLineSize % sizeof( T ) == 0 );
    static_assert( cAllocatorAlignment<T> >= cLineSize );

    /// the number of children of each node
    static constexpr size_t cArity = cLineSize / sizeof( T );

    /// whether the elements are compared as std::uint64_t keys
    static constexpr bool cUint64Keys = cDeclaresUint64Key<T> && sizeof( T ) == 8 && std::is_same_v<P, std::less<T>>;
    static_assert( !cUint64Keys || cArity == 8 );

    /// the number of unused elements before the top in the storage of a not-empty queue,
    /// so that the children of each node start at a cache line
    static constexpr size_t cPad = cArity - 1;

    /// constructs empty queue
    CacheLinePriorityQueue() {}
    explicit CacheLinePriorityQueue( const P& pred ) : pred_( pred ) {}

    /// initializes queue elements from given vector, taking its storage;
    /// if v.capacity() >= v.size() + cPad then no reallocation happens
    explicit CacheLinePriorityQueue( const P& pred, Vector<T>&& v );

    /// checks if the queue has no elements
    bool empty() const { return c_.size() <= cPad; }

    /// returns the number of elements
    size_t size() const { return empty() ? 0 : c_.size() - cPad; }

    /// accesses the top element
    const T & top() const MR_LIFETIMEBOUND { assert( !empty() ); return c_[cPad]; }

    /// accesses i-th element in the heap order: top() is the 0th, and its children are from 1 to cArity
    const T & operator[]( size_t i ) const MR_LIFETIMEBOUND { assert( i < size() ); return c_[cPad + i]; }

    /// inserts element in the queue
    void push( T value );

    /// the indices (as in operator[]) of the elements found on the way down from the top
    struct TopPath
    {
        size_t child = 0;      ///< the greatest child of the top, which becomes the top after pop(); or size() if there are no children
        size_t grandChild = 0; ///< the greatest child of the element (child), or size() if there are no children
    };

    /// finds the elements that will move up after removal of the top
    TopPath topPath() const;

    /// removes the top element from the priority queue
    void pop();

    /// the same, but reuses the result of topPath(), after which the queue was not modified
    void pop( const TopPath & path );

    /// replaces the top element with given value, reusing the result of topPath(), after which the queue was not modified;
    /// the same as pop() and push( value ), but with only one pass over the heap, which is short if the value remains close to the top
    void replaceTop( T value, const TopPath & path );
    void replaceTop( T value ) { replaceTop( std::move( value ), topPath() ); }

    /// all elements in the heap order; after their modification, the user must call restoreHeap() before calling of any other method except keepFirst()
    std::span<T> elements() MR_LIFETIMEBOUND { return empty() ? std::span<T>{} : std::span<T>{ c_.data() + cPad, size() }; }

    /// removes all elements satisfying given predicate; then the user must call restoreHeap() before calling of any other method
    template <typename F>
    void eraseIf( F && f ) { if ( !empty() ) c_.erase( std::remove_if( c_.begin() + cPad, c_.end(), f ), c_.end() ); }

    /// leaves only the first n elements of elements(), n <= size(); if they were modified, the user must call restoreHeap() after that
    void keepFirst( size_t n ) { assert( n <= size() ); if ( !empty() ) c_.resize( cPad + n ); }

    /// restores the heap property of all elements; in parallel if there are at least cMinParallelRestoreSize of them
    void restoreHeap();

    /// the minimal number of elements, with which restoreHeap() works in parallel
    static constexpr size_t cMinParallelRestoreSize = size_t( 1 ) << 22;

private:
    T & at_( size_t i ) { return c_[cPad + i]; }
    void siftDown_( size_t i, T x );

    /// siftDown_( 0, x ) without searching for the greatest children already known from the path
    void siftDownFromTop_( T x, const TopPath & path );

    /// the index of the greatest child of i-th element, or size() if it has no children
    size_t bestChild_( size_t i ) const;

    /// the index of the greatest among cArity elements starting from given one, found by a tournament without data-dependent branches
    size_t bestOfFullLine_( size_t first ) const;

#ifdef MR_CACHE_LINE_QUEUE_NEON
    /// the same for cUint64Keys, by NEON
    size_t bestOfFullKeyLine_( size_t first ) const;
#endif

    /// empty (e.g. default-constructed or moved-from) or cPad unused elements followed by the heap
    Vector<T> c_;
    MR_NO_UNIQUE_ADDRESS P pred_;
};

template <typename T, typename P>
CacheLinePriorityQueue<T, P>::CacheLinePriorityQueue( const P& pred, Vector<T>&& v ) : c_( std::move( v ) ), pred_( pred )
{
    MR_TIMER;
    const auto n = c_.size();
    if ( n == 0 )
        return;
    if ( n >= cPad )
    {
        // the first cPad elements become unused, and their copies are appended
        for ( size_t i = 0; i < cPad; ++i )
        {
            T x = c_[i];
            c_.push_back( std::move( x ) );
        }
    }
    else
        c_.insert( c_.begin(), cPad, T{} );
    restoreHeap();
}

template <typename T, typename P>
void CacheLinePriorityQueue<T, P>::push( T value )
{
    if ( c_.empty() )
        c_.resize( cPad );
    size_t i = size();
    c_.push_back( value );
    while ( i > 0 )
    {
        const size_t p = ( i - 1 ) / cArity;
        if ( !pred_( at_( p ), value ) )
            break;
        at_( i ) = std::move( at_( p ) );
        i = p;
    }
    at_( i ) = std::move( value );
}

template <typename T, typename P>
void CacheLinePriorityQueue<T, P>::pop()
{
    assert( !empty() );
    T x = std::move( c_.back() );
    c_.pop_back();
    if ( !empty() )
        siftDown_( 0, std::move( x ) );
}

template <typename T, typename P>
void CacheLinePriorityQueue<T, P>::pop( const TopPath & path )
{
    assert( !empty() );
    T x = std::move( c_.back() );
    c_.pop_back();
    if ( !empty() )
        siftDownFromTop_( std::move( x ), path );
}

template <typename T, typename P>
void CacheLinePriorityQueue<T, P>::replaceTop( T value, const TopPath & path )
{
    assert( !empty() );
    siftDownFromTop_( std::move( value ), path );
}

template <typename T, typename P>
auto CacheLinePriorityQueue<T, P>::topPath() const -> TopPath
{
    const auto child = bestChild_( 0 );
    return { child, child < size() ? bestChild_( child ) : child };
}

template <typename T, typename P>
void CacheLinePriorityQueue<T, P>::siftDownFromTop_( T x, const TopPath & path )
{
    // the elements of the path can be beyond the end only if they do not exist or were just removed from the end by pop(),
    // then the search is repeated
    const size_t n = size();
    size_t i = 0;
    for ( size_t best : { path.child, path.grandChild } )
    {
        if ( best >= n )
            break;
        assert( best == bestChild_( i ) );
        if ( !pred_( x, at_( best ) ) )
        {
            at_( i ) = std::move( x );
            return;
        }
        at_( i ) = std::move( at_( best ) );
        i = best;
    }
    siftDown_( i, std::move( x ) );
}

template <typename T, typename P>
void CacheLinePriorityQueue<T, P>::restoreHeap()
{
    const auto n = size();
    if ( n < 2 )
        return;
    const size_t numParents = ( n - 2 ) / cArity + 1; // the nodes having at least one child
    if ( n < cMinParallelRestoreSize )
    {
        for ( size_t i = numParents; i-- > 0; )
            siftDown_( i, std::move( at_( i ) ) );
        return;
    }
    // the same order as above, except inside one level of the heap,
    // where the nodes have not-intersecting subtrees and are sifted down independently, so the result is the same
    size_t levelBegin = 0;
    while ( levelBegin * cArity + 1 < numParents )
        levelBegin = levelBegin * cArity + 1;
    for ( size_t levelEnd = numParents;; levelEnd = levelBegin, levelBegin = ( levelBegin - 1 ) / cArity )
    {
        ParallelFor( levelBegin, levelEnd, [&]( size_t i )
        {
            siftDown_( i, std::move( at_( i ) ) );
        } );
        if ( levelBegin == 0 )
            break;
    }
}

template <typename T, typename P>
size_t CacheLinePriorityQueue<T, P>::bestOfFullLine_( size_t first ) const
{
    static_assert( ( cArity & ( cArity - 1 ) ) == 0 );
    size_t idx[cArity];
    for ( size_t k = 0; k < cArity; ++k )
        idx[k] = first + k;
    // on ties the left one wins, as in a sequential search
    for ( size_t w = cArity / 2; w > 0; w /= 2 )
        for ( size_t k = 0; k < w; ++k )
            idx[k] = pred_( (*this)[idx[2 * k]], (*this)[idx[2 * k + 1]] ) ? idx[2 * k + 1] : idx[2 * k];
    return idx[0];
}

#ifdef MR_CACHE_LINE_QUEUE_NEON
template <typename T, typename P>
size_t CacheLinePriorityQueue<T, P>::bestOfFullKeyLine_( size_t first ) const
{
    const auto * p = reinterpret_cast<const std::uint64_t *>( &(*this)[first] );
    const uint64x2_t a0 = vld1q_u64( p ), a1 = vld1q_u64( p + 2 ), a2 = vld1q_u64( p + 4 ), a3 = vld1q_u64( p + 6 );
    // the lanes hold even and odd elements; on ties the left one wins, as in a sequential search
    const uint64x2_t g01 = vcgtq_u64( a1, a0 ), g23 = vcgtq_u64( a3, a2 );
    const uint64x2_t v01 = vbslq_u64( g01, a1, a0 ), v23 = vbslq_u64( g23, a3, a2 );
    const uint64x2_t g = vcgtq_u64( v23, v01 );
    const uint64x2_t v = vbslq_u64( g, v23, v01 );
    // the index is assembled from the comparison masks, since Clang compiles a selection of constant indices into a longer dependency chain
    const std::uint64_t lanes[2] = { 0, 1 };
    const uint64x2_t j = vorrq_u64( vorrq_u64( vandq_u64( vbslq_u64( g, g23, g01 ), vdupq_n_u64( 2 ) ), vandq_u64( g, vdupq_n_u64( 4 ) ) ), vld1q_u64( lanes ) );
    const std::uint64_t va = vgetq_lane_u64( v, 0 ), vb = vgetq_lane_u64( v, 1 );
    const std::uint64_t ja = vgetq_lane_u64( j, 0 ), jb = vgetq_lane_u64( j, 1 );
    return first + size_t( ( vb > va || ( vb == va && jb < ja ) ) ? jb : ja );
}
#endif

template <typename T, typename P>
inline size_t CacheLinePriorityQueue<T, P>::bestChild_( size_t i ) const
{
    const size_t n = size();
    const size_t first = cArity * i + 1;
    if ( first >= n )
        return n;
#ifdef MR_CACHE_LINE_QUEUE_NEON
    if constexpr ( cUint64Keys )
        if ( first + cArity <= n )
            return bestOfFullKeyLine_( first );
#endif
#ifdef __clang__
    // Clang compiles the tournament without branches, but MSVC and GCC are faster with the sequential search
    if ( first + cArity <= n )
        return bestOfFullLine_( first );
#endif
    size_t best = first;
    const size_t last = std::min( first + cArity, n );
#if defined( _MSC_VER ) && !defined( __clang__ )
    // MSVC is faster if the greatest child found so far is kept by value, not read again by its index
    T bestVal = (*this)[first];
    for ( size_t k = first + 1; k < last; ++k )
    {
        const T v = (*this)[k];
        const bool greater = pred_( bestVal, v );
        bestVal = greater ? v : bestVal;
        best = greater ? k : best;
    }
#else
    for ( size_t k = first + 1; k < last; ++k )
        if ( pred_( (*this)[best], (*this)[k] ) )
            best = k;
#endif
    return best;
}

template <typename T, typename P>
void CacheLinePriorityQueue<T, P>::siftDown_( size_t i, T x )
{
    const size_t n = size();
    for (;;)
    {
        const size_t best = bestChild_( i );
        if ( best >= n || !pred_( x, at_( best ) ) )
            break;
        at_( i ) = std::move( at_( best ) );
        i = best;
    }
    at_( i ) = std::move( x );
}

} // namespace MR
