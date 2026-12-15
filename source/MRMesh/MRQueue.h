#pragma once

#include "MRMeshFwd.h"
#include "MRMacros.h"
#include "MRAllocator.h"
#include "MRPch/MRBindingMacros.h"
#include <cassert>
#include <cstddef>
#include <memory>
#include <type_traits>
#include <utility>

namespace MR
{

/// similar to std::queue, but the elements are stored in one ring buffer, which grows twice when it is full,
/// so after the maximal size is reached, no more allocations are made;
/// unlike std::queue, insertion of an element can move all others, invalidating the references to them
/// \ingroup BasicGroup
template <typename T>
class MR_BIND_IGNORE Queue
{
public:
    using value_type = T;

    /// creates empty queue without memory allocation
    Queue() noexcept = default;

    Queue( Queue && b ) noexcept { swap( b ); }
    Queue & operator =( Queue && b ) noexcept { Queue( std::move( b ) ).swap( *this ); return *this; }

    ~Queue()
    {
        clear();
        if ( data_ )
            Allocator<T>().deallocate( data_, capacity_ );
    }

    [[nodiscard]] bool empty() const { return size_ == 0; }

    [[nodiscard]] size_t size() const { return size_; }

    /// the number of elements that the queue can hold without reallocation, zero or a power of two
    [[nodiscard]] size_t capacity() const { return capacity_; }

    /// accesses i-th element starting from the front
    [[nodiscard]] const T & operator []( size_t i ) const MR_LIFETIMEBOUND { assert( i < size_ ); return data_[pos_( i )]; }
    [[nodiscard]]       T & operator []( size_t i )       MR_LIFETIMEBOUND { assert( i < size_ ); return data_[pos_( i )]; }

    /// accesses the element to be removed by the next pop()
    [[nodiscard]] const T & front() const MR_LIFETIMEBOUND { return (*this)[0]; }
    [[nodiscard]]       T & front()       MR_LIFETIMEBOUND { return (*this)[0]; }

    /// accesses the last element
    [[nodiscard]] const T & back() const MR_LIFETIMEBOUND { return (*this)[size_ - 1]; }
    [[nodiscard]]       T & back()       MR_LIFETIMEBOUND { return (*this)[size_ - 1]; }

    /// inserts an element at the end; it is allowed to pass a reference to an element of this queue
    void push( const T & t ) { emplace( t ); }
    void push( T && t ) { emplace( std::move( t ) ); }

    /// constructs an element in-place at the end
    template <typename... Args>
    T & emplace( Args&&... args )
    {
        if ( size_ == capacity_ )
            return growAndEmplace_( false, std::forward<Args>( args )... );
        T * p = std::construct_at( data_ + pos_( size_ ), std::forward<Args>( args )... );
        ++size_;
        return *p;
    }

    /// inserts an element before all others, so it will be removed by the next pop()
    void pushFront( const T & t ) { emplaceFront_( t ); }
    void pushFront( T && t ) { emplaceFront_( std::move( t ) ); }

    /// removes the first element
    void pop()
    {
        assert( !empty() );
        std::destroy_at( data_ + head_ );
        head_ = pos_( 1 );
        --size_;
    }

    /// removes all elements, keeping the memory for future use
    void clear()
    {
        if constexpr ( !std::is_trivially_destructible_v<T> )
            for ( size_t i = 0; i < size_; ++i )
                std::destroy_at( data_ + pos_( i ) );
        head_ = size_ = 0;
    }

    void swap( Queue & b ) noexcept
    {
        std::swap( data_, b.data_ );
        std::swap( capacity_, b.capacity_ );
        std::swap( head_, b.head_ );
        std::swap( size_, b.size_ );
    }

    /// returns the amount of memory this object occupies on heap
    [[nodiscard]] size_t heapBytes() const { return capacity_ * sizeof( T ); }

private:
    static constexpr size_t cMinCapacity = 8;

    /// the position in data_ of i-th element starting from the front
    [[nodiscard]] size_t pos_( size_t i ) const { return ( head_ + i ) & ( capacity_ - 1 ); }

    template <typename U>
    void emplaceFront_( U && u )
    {
        if ( size_ == capacity_ )
        {
            growAndEmplace_( true, std::forward<U>( u ) );
            return;
        }
        const size_t newHead = pos_( capacity_ - 1 );
        std::construct_at( data_ + newHead, std::forward<U>( u ) );
        head_ = newHead;
        ++size_;
    }

    /// not inlined to keep the callers' loops small
    template <typename... Args>
    MR_NO_INLINE T & growAndEmplace_( bool atFront, Args&&... args );

    T * data_ = nullptr;
    size_t capacity_ = 0;
    size_t head_ = 0; ///< the position in data_ of the front element
    size_t size_ = 0;
};

template <typename T>
template <typename... Args>
T & Queue<T>::growAndEmplace_( bool atFront, Args&&... args )
{
    static_assert( std::is_nothrow_move_constructible_v<T> );
    const size_t newCapacity = capacity_ ? 2 * capacity_ : cMinCapacity;
    T * newData = Allocator<T>().allocate( newCapacity );
    // the new element is constructed first, because args can refer to an old one
    T * res = newData + ( atFront ? newCapacity - 1 : size_ );
    try
    {
        std::construct_at( res, std::forward<Args>( args )... );
    }
    catch ( ... )
    {
        Allocator<T>().deallocate( newData, newCapacity );
        throw;
    }
    for ( size_t i = 0; i < size_; ++i )
    {
        T & old = data_[pos_( i )];
        std::construct_at( newData + i, std::move( old ) );
        std::destroy_at( &old );
    }
    if ( data_ )
        Allocator<T>().deallocate( data_, capacity_ );
    data_ = newData;
    capacity_ = newCapacity;
    head_ = atFront ? newCapacity - 1 : 0;
    ++size_;
    return *res;
}

} // namespace MR
