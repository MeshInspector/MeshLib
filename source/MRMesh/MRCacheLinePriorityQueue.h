#pragma once

#include "MRMacros.h"
#include "MRAllocator.h"
#include "MRVector.h"
#include "MRTimer.h"
#include <algorithm>
#include <cassert>
#include <span>

namespace MR
{

/// similar to std::priority_queue, but the heap is d-ary, where the children of each node occupy exactly one cache line:
/// faster for large queues, where each level of a binary heap costs a cache miss;
/// T must have static member cAllocAlignment = 64 for Allocator<T>, and 64 must be divisible by sizeof( T )
template <typename T, typename P = std::less<T>>
class CacheLinePriorityQueue
{
public:
    static constexpr size_t cLineSize = 64;
    static_assert( cLineSize % sizeof( T ) == 0 );
    static_assert( cAllocatorAlignment<T> >= cLineSize );

    /// the number of children of each node
    static constexpr size_t cArity = cLineSize / sizeof( T );

    /// constructs empty queue
    CacheLinePriorityQueue() {}
    explicit CacheLinePriorityQueue( const P& pred ) : pred_( pred ) {}

    /// initializes queue elements from given vector
    explicit CacheLinePriorityQueue( const P& pred, Vector<T>&& v );

    /// checks if the queue has no elements
    bool empty() const { return c_.size() == cPad_; }

    /// returns the number of elements
    size_t size() const { return c_.size() - cPad_; }

    /// accesses the top element
    const T & top() const MR_LIFETIMEBOUND { return c_[cPad_]; }

    /// accesses i-th element in the heap order: top() is the 0th, and its children are from 1 to cArity
    const T & operator[]( size_t i ) const MR_LIFETIMEBOUND { return c_[cPad_ + i]; }

    /// inserts element in the queue
    void push( const T& value );

    /// removes the top element from the priority queue
    void pop();

    /// all elements in the heap order; after their modification, the user must call restoreHeap() before calling of any other method
    std::span<T> elements() MR_LIFETIMEBOUND { return { c_.data() + cPad_, size() }; }

    /// removes all elements satisfying given predicate; then the user must call restoreHeap() before calling of any other method
    template <typename F>
    void eraseIf( F && f ) { c_.erase( std::remove_if( c_.begin() + cPad_, c_.end(), f ), c_.end() ); }

    /// restores the heap property of all elements
    void restoreHeap();

private:
    /// unused elements before the top, so that the children of each node start at a cache line
    static constexpr size_t cPad_ = cArity - 1;

    T & at_( size_t i ) { return c_[cPad_ + i]; }
    void siftDown_( size_t i, T x );

    Vector<T> c_ = Vector<T>( cPad_ );
    MR_NO_UNIQUE_ADDRESS P pred_;
};

template <typename T, typename P>
CacheLinePriorityQueue<T, P>::CacheLinePriorityQueue( const P& pred, Vector<T>&& v ) : pred_( pred )
{
    MR_TIMER;
    c_.reserve( cPad_ + v.size() );
    c_.insert( c_.end(), v.begin(), v.end() );
    v = {};
    restoreHeap();
}

template <typename T, typename P>
void CacheLinePriorityQueue<T, P>::push( const T& value )
{
    size_t i = size();
    c_.push_back( value );
    while ( i > 0 )
    {
        const size_t p = ( i - 1 ) / cArity;
        if ( !pred_( at_( p ), value ) )
            break;
        at_( i ) = at_( p );
        i = p;
    }
    at_( i ) = value;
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
void CacheLinePriorityQueue<T, P>::restoreHeap()
{
    const auto n = size();
    if ( n < 2 )
        return;
    for ( size_t i = ( n - 2 ) / cArity + 1; i-- > 0; )
        siftDown_( i, std::move( at_( i ) ) );
}

template <typename T, typename P>
void CacheLinePriorityQueue<T, P>::siftDown_( size_t i, T x )
{
    const size_t n = size();
    for (;;)
    {
        const size_t first = cArity * i + 1;
        if ( first >= n )
            break;
        size_t best = first;
        const size_t last = std::min( first + cArity, n );
        for ( size_t k = first + 1; k < last; ++k )
            if ( pred_( at_( best ), at_( k ) ) )
                best = k;
        if ( !pred_( x, at_( best ) ) )
            break;
        at_( i ) = std::move( at_( best ) );
        i = best;
    }
    at_( i ) = std::move( x );
}

} // namespace MR
