#pragma once

#include "MRMeshFwd.h"
#include "MRAllocator.h"
#include "MRId.h"
#include "MRphmap.h"
#include "MRVector.h"
#include "MRPch/MRBindingMacros.h"
#include <atomic>
#include <bit>
#include <functional>
#include <iosfwd>
#include <iterator>

namespace MR
{

/**
 * \defgroup BasicGroup Basic elements overview
 * \brief This chapter represents documentation about basic elements
 * \{
 */

/// iterator to enumerate all indices with set bits in BitSet class or its derivatives
template <typename T>
class MR_BIND_IGNORE_PY SetBitIteratorT
{
public:
    using IndexType = typename T::IndexType;

    using iterator_category = std::forward_iterator_tag;
    using value_type        = IndexType;
    using difference_type   = std::ptrdiff_t;
    using reference         = IndexType; ///< intentionally not a reference
    using pointer           = const IndexType *;

    /// constructs end iterator
    SetBitIteratorT() = default;

    /// constructs begin iterator
    SetBitIteratorT( const T & bitset )
        : bitset_( &bitset ), index_( bitset.find_first() )
    {
    }

    SetBitIteratorT & operator++()
    {
        index_ = bitset_->find_next( index_ );
        return * this;
    }

    [[nodiscard]] SetBitIteratorT operator++( int )
    {
        SetBitIteratorT ret = *this;
        operator++();
        return ret;
    }

    [[nodiscard]] const T * bitset() const { return bitset_; }
    [[nodiscard]] reference operator *() const { return index_; }

    [[nodiscard]] friend bool operator ==( const SetBitIteratorT<T> & a, const SetBitIteratorT<T> & b ) { return *a == *b; }

private:
    const T * bitset_ = nullptr;
    IndexType index_ = IndexType( ~size_t( 0 ) );
};

/// std::vector<bool> like container (random-access, size_t - index type, bool - value type)
/// with all bits after size() considered off during testing
class BitSet
{
public:
    using block_type = std::uint64_t;
    using Blocks = std::vector<block_type, Allocator<block_type>>;
    inline static constexpr size_t bits_per_block = sizeof( block_type ) * 8;
    inline static constexpr size_t npos = (size_t)-1;

    using size_type = size_t;
    using IndexType = size_t;

    /// creates empty bitset
    BitSet() noexcept = default;

    /// creates bitset of given size filled with given value
    explicit BitSet( size_t numBits, bool fillValue = false ) { resize( numBits, fillValue ); }

    /// creates bitset from the given blocks of bits
    static BitSet fromBlocks( Blocks && blocks )
    {
        BitSet res;
        res.blocks_ = std::move( blocks );
        res.numBits_ = res.blocks_.size() * bits_per_block;
        return res;
    }

    void reserve( size_type numBits ) { blocks_.reserve( calcNumBlocks_( numBits ) ); }
    MRMESH_API void resize( size_type numBits, bool fillValue = false );
    void clear() { numBits_ = 0; blocks_.clear(); }
    void shrink_to_fit() { blocks_.shrink_to_fit(); }

    [[nodiscard]] bool empty() const noexcept { return numBits_ == 0; }
    [[nodiscard]] size_type size() const noexcept { return numBits_; }
    [[nodiscard]] size_type num_blocks() const noexcept { return blocks_.size(); }
    [[nodiscard]] size_type capacity() const noexcept { return blocks_.capacity() * bits_per_block; }

    [[nodiscard]] bool uncheckedTest( IndexType n ) const { assert( n < size() ); return blocks_[blockIndex_( n )] & bitMask_( n ); }
    [[nodiscard]] bool uncheckedTestSet( IndexType n, bool val = true ) { assert( n < size() ); bool b = uncheckedTest( n ); if ( b != val ) set( n, val ); return b; }

    // all bits after size() we silently consider as not-set
    [[nodiscard]] bool test( IndexType n ) const { return n < size() ? uncheckedTest( n ) : false; } // return n < size() && uncheckedTest( n ); was compiled with extra conditional jump inside uncheckedTest() by MSVC
    [[nodiscard]] bool test_set( IndexType n, bool val = true ) { return ( val || n < size() ) ? uncheckedTestSet( n, val ) : false; }

    MR_BIND_OVERLOAD_SUFFIX(range) MRMESH_API BitSet & set( IndexType n, size_type len, bool val );
    MR_BIND_OVERLOAD_SUFFIX() BitSet & set( IndexType n, bool val ) { return val ? set( n ) : reset( n ); } // Not using a default argument for `val` to get better C bindings.
    MR_BIND_OVERLOAD_SUFFIX(bit) BitSet & set( IndexType n ) { assert( n < size() ); blocks_[blockIndex_( n )] |= bitMask_( n ); return * this; }
    MR_BIND_OVERLOAD_SUFFIX(all) MRMESH_API BitSet & set();

    /// sets several bits located in one block by one operation: bit (n+i) is set if i-th bit of \p bits is set;
    /// all set bits of \p bits must correspond to the bits of the same block as n-th bit, and be within the size of the bitset
    BitSet & setBits( IndexType n, block_type bits )
    {
        assert( n < size() );
        const auto shift = bitIndex_( n );
        const auto mask = bits << shift;
        assert( ( mask >> shift ) == bits ); // all bits are in one block
        assert( !bits || n + ( std::bit_width( bits ) - 1 ) < size() );
        blocks_[blockIndex_( n )] |= mask;
        return * this;
    }

    /// returns n-th bit (false if n is beyond the size, as in test); unlike test, it is safe to call simultaneously with atomic modifications
    /// of any bits of the same bitset from other threads, provided no other modification of the bitset (including resizing) is performed in parallel
    [[nodiscard]] bool atomicTest( IndexType n ) const
    {
        if ( n >= size() )
            return false;
#ifdef __cpp_lib_atomic_ref
        // before C++26 std::atomic_ref does not support const objects
        return std::atomic_ref<block_type>( const_cast<block_type &>( blocks_[blockIndex_( n )] ) ).load( std::memory_order_relaxed ) & bitMask_( n );
#else
        return __atomic_load_n( &blocks_[blockIndex_( n )], __ATOMIC_RELAXED ) & bitMask_( n );
#endif
    }

    /// sets n-th bit and returns its previous value; it is safe to call simultaneously from several threads for any bits of the same bitset,
    /// provided no other modification of the bitset (including resizing) is performed in parallel
    bool atomicTestSet( IndexType n )
    {
        assert( n < size() );
        const auto mask = bitMask_( n );
#ifdef __cpp_lib_atomic_ref
        return std::atomic_ref<block_type>( blocks_[blockIndex_( n )] ).fetch_or( mask, std::memory_order_relaxed ) & mask;
#else
        return __atomic_fetch_or( &blocks_[blockIndex_( n )], mask, __ATOMIC_RELAXED ) & mask;
#endif
    }

    /// resets n-th bit and returns its previous value (false if n is beyond the size, as in reset);
    /// it is safe to call simultaneously from several threads for any bits of the same bitset, also together with atomicTestSet,
    /// provided no other modification of the bitset (including resizing) is performed in parallel
    bool atomicTestReset( IndexType n )
    {
        if ( n >= size() )
            return false;
        const auto mask = bitMask_( n );
#ifdef __cpp_lib_atomic_ref
        return std::atomic_ref<block_type>( blocks_[blockIndex_( n )] ).fetch_and( ~mask, std::memory_order_relaxed ) & mask;
#else
        return __atomic_fetch_and( &blocks_[blockIndex_( n )], ~mask, __ATOMIC_RELAXED ) & mask;
#endif
    }

    /// same as atomicTestSet, but first reads the bit and does not write if it is already set;
    /// faster if the bit is often set already, and slightly slower otherwise
    bool atomicTestSetQuick( IndexType n ) { assert( n < size() ); return atomicTest( n ) || atomicTestSet( n ); }

    /// same as atomicTestReset, but first reads the bit and does not write if it is not set;
    /// faster if the bit is often not set, and slightly slower otherwise
    bool atomicTestResetQuick( IndexType n ) { return atomicTest( n ) && atomicTestReset( n ); }

    /// sets several bits located in one block by one atomic operation: bit (n+i) is set if i-th bit of \p bits is set;
    /// returns the previous values of these bits in the same form (i-th bit of the result is the previous value of bit (n+i));
    /// all set bits of \p bits must correspond to the bits of the same block as n-th bit, and be within the size of the bitset;
    /// it is safe to call simultaneously from several threads for any bits of the same bitset,
    /// provided no other modification of the bitset (including resizing) is performed in parallel
    block_type atomicTestSetBits( IndexType n, block_type bits )
    {
        assert( n < size() );
        const auto shift = bitIndex_( n );
        const auto mask = bits << shift;
        assert( ( mask >> shift ) == bits ); // all bits are in one block
        assert( !bits || n + ( std::bit_width( bits ) - 1 ) < size() );
#ifdef __cpp_lib_atomic_ref
        const auto old = std::atomic_ref<block_type>( blocks_[blockIndex_( n )] ).fetch_or( mask, std::memory_order_relaxed );
#else
        const auto old = __atomic_fetch_or( &blocks_[blockIndex_( n )], mask, __ATOMIC_RELAXED );
#endif
        return ( old & mask ) >> shift;
    }

    MRMESH_API BitSet & reset( IndexType n, size_type len );
    BitSet & reset( IndexType n ) { if ( n < size() ) blocks_[blockIndex_( n )] &= ~bitMask_( n ); return * this; }
    MRMESH_API BitSet & reset();

    MRMESH_API BitSet & flip( IndexType n, size_type len );
    BitSet & flip( IndexType n ) { assert( n < size() ); blocks_[blockIndex_( n )] ^= bitMask_( n ); return * this; }
    MRMESH_API BitSet & flip();

    /// changes the order of bits on the opposite
    MRMESH_API void reverse();

    /// adds one more bit with the given value in the container, increasing its size on 1
    void push_back( bool val ) { auto n = numBits_++; if ( bitIndex_( n ) == 0 ) blocks_.push_back( block_type{} ); set( n, val ); }

    /// removes last bit from the container, decreasing its size on 1
    void pop_back() { assert( numBits_ > 0 ); { if ( bitIndex_( numBits_ ) == 1 ) blocks_.pop_back(); else reset( numBits_ - 1 ); } --numBits_; }

    /// read-only access to all bits stored as a vector of uint64 blocks
    [[nodiscard]] const auto & bits() const { return blocks_; }

    MRMESH_API BitSet & operator &= ( const BitSet & b );
    MRMESH_API BitSet & operator |= ( const BitSet & b );
    MRMESH_API BitSet & operator ^= ( const BitSet & b );

    MRMESH_API BitSet & operator -= ( const BitSet & b );
    /// subtracts b from this, considering that bits in b are shifted right on bShiftInBlocks*bits_per_block
    MRMESH_API BitSet & subtract( const BitSet & b, int bShiftInBlocks );

    /// compare that two bit sets have the same set bits (they can be equal even if sizes are distinct but last bits are off)
    MRMESH_API friend bool operator ==( const BitSet & a, const BitSet & b );

    /// returns true if all bits in this container are set
    [[nodiscard]] MRMESH_API bool all() const;

    /// returns true if at least one bits in this container is set
    [[nodiscard]] MRMESH_API bool any() const;

    /// returns true if all bits in this container are reset
    [[nodiscard]] bool none() const { return !any(); }

    /// computes the number of set bits in the whole set
    [[nodiscard]] MRMESH_API size_type count() const noexcept;

    /// computes the number of set bits in the range [n, n + len); all bits after size() are considered as not-set
    [[nodiscard]] MRMESH_API size_type countInRange( IndexType n, size_type len ) const noexcept;

    /// the numbers of set bits and of non-empty blocks
    struct Counts { size_type bits = 0; size_type blocks = 0; };

    /// computes the numbers of set bits and of non-empty blocks, stopping as soon as the set bits exceed maxBits;
    /// both numbers are then partial, which makes a size test of a large set cheap
    [[nodiscard]] MRMESH_API Counts countBitsAndBlocks( size_type maxBits = ~size_type{} ) const noexcept;

    /// return the smallest index i such that bit i is set, or npos if *this has no on bits.
    [[nodiscard]] IndexType find_first() const { return findSetBitAfter_( 0 ); }

    /// return the smallest index i>n such that bit i is set, or npos if *this has no on bits.
    [[nodiscard]] IndexType find_next( IndexType n ) const { return findSetBitAfter_( n + 1 ); }

    /// return the highest index i such that bit i is set, or npos if *this has no on bits.
    [[nodiscard]] MRMESH_API IndexType find_last() const;

    /// return the smallest index i such that bit i is NOT set, or npos if *this has no off bits.
    [[nodiscard]] IndexType find_first_not_set() const { return findNonSetBitAfter_( 0 ); }

    /// return the smallest index i>n such that bit i is NOT set, or npos if *this has no off bits.
    [[nodiscard]] IndexType find_next_not_set( IndexType n ) const { return findNonSetBitAfter_( n + 1 ); }

    /// return the highest index i such that bit i is NOT set, or npos if *this has no off bits.
    [[nodiscard]] MRMESH_API IndexType find_last_not_set() const;

    /// returns the location of nth set bit (where the first bit corresponds to n=0) or npos if there are less bit set
    [[nodiscard]] MRMESH_API size_t nthSetBit( size_t n ) const;

    /// returns true if, for every bit that is set in this bitset, the corresponding bit in bitset a is also set. Otherwise this function returns false.
    [[nodiscard]] MRMESH_API bool is_subset_of( const BitSet& a ) const;

    /// returns true if, there is a bit which is set in this bitset, such that the corresponding bit in bitset a is also set. Otherwise this function returns false.
    [[nodiscard]] MRMESH_API bool intersects( const BitSet & a ) const;

    /// same as resize(newSize), which already grows the capacity geometrically
    [[deprecated( "use resize() instead" )]]
    void resizeWithReserve( size_t newSize ) { resize( newSize ); }

    /// sets elements [pos, pos+len) to given value, adjusting the size of the set to include new elements
    MR_BIND_OVERLOAD_SUFFIX(range) void autoResizeSet( size_t pos, size_type len, bool val = true )
    {
        if ( pos + len > size() )
            resize( pos + len );
        set( pos, len, val );
    }
    MR_BIND_OVERLOAD_SUFFIX() void autoResizeSet( size_t pos, bool val = true ) { autoResizeSet( pos, 1, val ); }

    /// same as \ref autoResizeSet and returns previous value of pos-bit
    [[nodiscard]] bool autoResizeTestSet( size_t pos, bool val = true )
    {
        bool const b = test( pos );
        if ( b != val )
            autoResizeSet( pos, val );
        return b;
    }

    /// returns the amount of memory this object occupies on heap
    [[nodiscard]] size_t heapBytes() const { return capacity() / 8; }

    /// returns the identifier of the back() element
    [[nodiscard]] IndexType backId() const { assert( !empty() ); return IndexType{ size() - 1 }; }

    /// [beginId(), endId()) is the range of all bits in the set
    [[nodiscard]] static IndexType beginId() { return IndexType{ 0 }; }
    [[nodiscard]] IndexType endId() const { return IndexType{ size() }; }

private:
    /// minimal number of blocks to store the given number of bits
    [[nodiscard]] static size_type calcNumBlocks_( size_type numBits ) noexcept { return ( numBits + bits_per_block - 1 ) / bits_per_block; }

    /// the block containing the given bit
    [[nodiscard]] static size_type blockIndex_( IndexType n ) noexcept { return n / bits_per_block; }

    /// the bit's shift within its block
    [[nodiscard]] static size_type bitIndex_( IndexType n ) noexcept { return n % bits_per_block; }

    /// block's mask with 1 at given bit's position and 0 at all other positions
    [[nodiscard]] static block_type bitMask_( IndexType n ) noexcept { return block_type( 1 ) << bitIndex_( n ); }

    /// block's mask with 1 at [firstBit, lastBit) positions and 0 at all other positions
    [[nodiscard]] static block_type bitMask_( IndexType firstBit, IndexType lastBit ) noexcept
    {
        return ( ( block_type( 1 ) << firstBit ) - 1 ) // set all bits in [0, firstBit)
            ^ //xor
            ( lastBit == bits_per_block ? ~block_type{} : ( ( block_type( 1 ) << lastBit ) - 1 ) ); // set all bits in [0, lastBit)
    }

    /// set all unused bits in the last block to one
    MRMESH_API void setUnusedBits_();

    /// set all unused bits in the last block to zero
    MRMESH_API void resetUnusedBits_();

    /// performes some operation on [n, n+len) bits;
    /// calls block = FullBlock( block ) for every block fully in range;
    /// calls block = PartialBlock( block, firstBit, lastBit ) function for all blocks with only [firstBit, lastBit) in range;
    template<class FullBlock, class PartialBlock>
    BitSet & rangeOp_( IndexType n, size_type len, FullBlock&&, PartialBlock&& );

    /// return the smallest index i>=n such that bit i is set, or npos if *this has no on bits.
    MRMESH_API IndexType findSetBitAfter_( IndexType n ) const;

    /// return the smallest index i>=n such that bit i is not set, or npos if *this has no off bits.
    MRMESH_API IndexType findNonSetBitAfter_( IndexType n ) const;

    MRMESH_API friend std::ostream& operator<<( std::ostream& s, const BitSet & bs );
    MRMESH_API friend std::istream& operator>>( std::istream& s, BitSet & bs );

    [[nodiscard]] MR_BIND_IGNORE_PY friend auto begin( const BitSet & a ) { return SetBitIteratorT<BitSet>(a); }
    [[nodiscard]] MR_BIND_IGNORE_PY friend auto end( const BitSet & ) { return SetBitIteratorT<BitSet>(); }

private:
    Blocks blocks_;
    size_type numBits_ = 0;
};

/// returns the number of set bits in given blocks; uses the popcnt instruction on x86-64 CPUs having it
[[nodiscard]] MR_BIND_IGNORE MRMESH_API size_t countSetBits( const BitSet::block_type* blocks, size_t numBlocks ) noexcept;

/// Vector<bool, I> like container (random-access, I - index type, bool - value type)
/// with all bits after size() considered off during testing
template <typename I>
class TypedBitSet : public BitSet
{
    using base = BitSet;
public:
    using base::base;
    using IndexType = I;

    /// copies all bits from another BitSet (or a descending class, e.g. `TypedBitSet<U>`)
    explicit TypedBitSet( const BitSet & src ) : BitSet( src ) {}

    /// moves all bits from another BitSet (or a descending class, e.g. `TypedBitSet<U>`)
    explicit TypedBitSet( BitSet && src ) : BitSet( std::move( src ) ) {}

    MR_BIND_OVERLOAD_SUFFIX(range) TypedBitSet & set( IndexType n, size_type len, bool val ) { base::set( n, len, val ); return * this; }
    MR_BIND_OVERLOAD_SUFFIX() TypedBitSet & set( IndexType n, bool val ) { base::set( n, val ); return * this; } // Not using a default argument for `val` to get better C bindings.
    MR_BIND_OVERLOAD_SUFFIX(bit) TypedBitSet & set( IndexType n ) { base::set( n ); return * this; }
    MR_BIND_OVERLOAD_SUFFIX(all) TypedBitSet & set() { base::set(); return * this; }
    TypedBitSet & setBits( IndexType n, block_type bits ) { base::setBits( n, bits ); return * this; }
    [[nodiscard]] bool atomicTest( IndexType n ) const { return base::atomicTest( n ); }
    bool atomicTestSet( IndexType n ) { return base::atomicTestSet( n ); }
    bool atomicTestReset( IndexType n ) { return base::atomicTestReset( n ); }
    bool atomicTestSetQuick( IndexType n ) { return base::atomicTestSetQuick( n ); }
    bool atomicTestResetQuick( IndexType n ) { return base::atomicTestResetQuick( n ); }
    block_type atomicTestSetBits( IndexType n, block_type bits ) { return base::atomicTestSetBits( n, bits ); }
    TypedBitSet & reset( IndexType n, size_type len ) { base::reset( n, len ); return * this; }
    TypedBitSet & reset( IndexType n ) { base::reset( n ); return * this; }
    TypedBitSet & reset() { base::reset(); return * this; }
    TypedBitSet & flip( IndexType n, size_type len ) { base::flip( n, len ); return * this; }
    TypedBitSet & flip( IndexType n ) { base::flip( n ); return * this; }
    TypedBitSet & flip() { base::flip(); return * this; }
    [[nodiscard]] bool test( IndexType n ) const { return base::test( n ); }
    [[nodiscard]] bool test_set( IndexType n, bool val = true ) { return base::test_set( n, val ); }

    [[nodiscard]] size_type countInRange( IndexType n, size_type len ) const noexcept { return base::countInRange( n, len ); }

    [[nodiscard]] IndexType find_first() const { return IndexType( base::find_first() ); }
    [[nodiscard]] IndexType find_next( IndexType pos ) const { return IndexType( base::find_next( pos ) ); }
    [[nodiscard]] IndexType find_last() const { return IndexType( base::find_last() ); }
    [[nodiscard]] IndexType find_first_not_set() const { return IndexType( base::find_first_not_set() ); }
    [[nodiscard]] IndexType find_next_not_set( IndexType pos ) const { return IndexType( base::find_next_not_set( pos ) ); }
    [[nodiscard]] IndexType find_last_not_set() const { return IndexType( base::find_last_not_set() ); }
    /// returns the location of nth set bit (where the first bit corresponds to n=0) or IndexType(npos) if there are less bit set
    [[nodiscard]] IndexType nthSetBit( size_t n ) const { return IndexType( base::nthSetBit( n ) ); }

    TypedBitSet & operator &= ( const TypedBitSet & b ) { base::operator &= ( b ); return * this; }
    TypedBitSet & operator |= ( const TypedBitSet & b ) { base::operator |= ( b ); return * this; }
    TypedBitSet & operator ^= ( const TypedBitSet & b ) { base::operator ^= ( b ); return * this; }
    TypedBitSet & operator -= ( const TypedBitSet & b ) { base::operator -= ( b ); return * this; }

    [[nodiscard]] friend TypedBitSet operator & ( const TypedBitSet & a, const TypedBitSet & b ) { auto res{ a }; res &= b; return res; }
    [[nodiscard]] friend TypedBitSet operator | ( const TypedBitSet & a, const TypedBitSet & b ) { auto res{ a }; res |= b; return res; }
    [[nodiscard]] friend TypedBitSet operator ^ ( const TypedBitSet & a, const TypedBitSet & b ) { auto res{ a }; res ^= b; return res; }
    [[nodiscard]] friend TypedBitSet operator - ( const TypedBitSet & a, const TypedBitSet & b ) { auto res{ a }; res -= b; return res; }

    [[nodiscard]] MR_BIND_IGNORE friend TypedBitSet operator & ( TypedBitSet && a, const TypedBitSet & b ) { return std::move( a &= b ); }
    [[nodiscard]] MR_BIND_IGNORE friend TypedBitSet operator | ( TypedBitSet && a, const TypedBitSet & b ) { return std::move( a |= b ); }
    [[nodiscard]] MR_BIND_IGNORE friend TypedBitSet operator ^ ( TypedBitSet && a, const TypedBitSet & b ) { return std::move( a ^= b ); }
    [[nodiscard]] MR_BIND_IGNORE friend TypedBitSet operator - ( TypedBitSet && a, const TypedBitSet & b ) { return std::move( a -= b ); }

    [[nodiscard]] MR_BIND_IGNORE friend TypedBitSet operator & ( const TypedBitSet & a, TypedBitSet && b ) { return std::move( b &= a ); }
    [[nodiscard]] MR_BIND_IGNORE friend TypedBitSet operator | ( const TypedBitSet & a, TypedBitSet && b ) { return std::move( b |= a ); }
    [[nodiscard]] MR_BIND_IGNORE friend TypedBitSet operator ^ ( const TypedBitSet & a, TypedBitSet && b ) { return std::move( b ^= a ); }

    [[nodiscard]] MR_BIND_IGNORE friend TypedBitSet operator & ( TypedBitSet && a, TypedBitSet && b ) { return std::move( a &= b ); }
    [[nodiscard]] MR_BIND_IGNORE friend TypedBitSet operator | ( TypedBitSet && a, TypedBitSet && b ) { return std::move( a |= b ); }
    [[nodiscard]] MR_BIND_IGNORE friend TypedBitSet operator ^ ( TypedBitSet && a, TypedBitSet && b ) { return std::move( a ^= b ); }

    /// subtracts b from this, considering that bits in b are shifted right on bShiftInBlocks*bits_per_block
    TypedBitSet & subtract( const TypedBitSet & b, int bShiftInBlocks ) { base::subtract( b, bShiftInBlocks ); return * this; }

    /// returns true if, for every bit that is set in this bitset, the corresponding bit in bitset a is also set. Otherwise this function returns false.
    [[nodiscard]] bool is_subset_of( const TypedBitSet& a ) const { return base::is_subset_of( a ); }

    /// returns true if, there is a bit which is set in this bitset, such that the corresponding bit in bitset a is also set. Otherwise this function returns false.
    [[nodiscard]] bool intersects( const TypedBitSet & a ) const { return base::intersects( a ); }

    MR_BIND_OVERLOAD_SUFFIX(range) void autoResizeSet( IndexType pos, size_type len, bool val = true ) { base::autoResizeSet( pos, len, val ); }
    MR_BIND_OVERLOAD_SUFFIX() void autoResizeSet( IndexType pos, bool val = true ) { base::autoResizeSet( pos, val ); }
    [[nodiscard]] bool autoResizeTestSet( IndexType pos, bool val = true ) { return base::autoResizeTestSet( pos, val ); }

    /// constructs another bit set from this where every set bit index is transformed using given map
    template <typename M>
    [[nodiscard]] TypedBitSet getMapping( const M & map ) const;
    [[nodiscard]] TypedBitSet getMapping( const Vector<IndexType, IndexType> & map ) const
        { return getMapping( [&map]( IndexType i ) { return map[i]; } ); }
    [[nodiscard]] TypedBitSet getMapping( const BMap<IndexType, IndexType> & map ) const
        { return getMapping( [&map]( IndexType i ) { return map.b[i]; }, map.tsize ); }
    [[nodiscard]] TypedBitSet getMapping( const HashMap<IndexType, IndexType> & map ) const
        { return getMapping( [&map]( IndexType i ) { return getAt( map, i ); } ); }
    /// this is a faster version if the result size is known beforehand
    template <typename M>
    [[nodiscard]] TypedBitSet getMapping( const M & map, size_t resSize ) const;
    [[nodiscard]] TypedBitSet getMapping( const Vector<IndexType, IndexType> & map, size_t resSize ) const
        { return getMapping( [&map]( IndexType i ) { return map[i]; }, resSize ); }
    [[nodiscard]] TypedBitSet getMapping( const HashMap<IndexType, IndexType> & map, size_t resSize ) const
        { return getMapping( [&map]( IndexType i ) { return getAt( map, i ); }, resSize ); }

    /// returns the identifier of the back() element
    [[nodiscard]] IndexType backId() const { assert( !empty() ); return IndexType{ size() - 1 }; }

    /// [beginId(), endId()) is the range of all bits in the set
    [[nodiscard]] static IndexType beginId() { return IndexType{ size_t( 0 ) }; }
    [[nodiscard]] IndexType endId() const { return IndexType{ size() }; }

    /// compare that two bit sets have the same set bits (they can be equal even if sizes are distinct but last bits are off)
    [[nodiscard]] friend bool operator ==( const TypedBitSet & a, const TypedBitSet & b ) { return static_cast<const BitSet &>( a ) == static_cast<const BitSet &>( b ); }
    /// prohibit comparison of unrelated sets
    template <typename U>
    friend void operator ==( const TypedBitSet & a, const TypedBitSet<U> & b ) = delete;

    [[nodiscard]] MR_BIND_IGNORE_PY friend auto begin( const TypedBitSet & a ) { return SetBitIteratorT<TypedBitSet>(a); }
    [[nodiscard]] MR_BIND_IGNORE_PY friend auto end( const TypedBitSet & ) { return SetBitIteratorT<TypedBitSet>(); }
};


/// returns the amount of memory given BitSet occupies on heap
[[nodiscard]] inline size_t heapBytes( const BitSet& bs )
{
    return bs.heapBytes();
}

template <typename I>
[[nodiscard]] inline std::function<bool( I )> makePredicate( const TypedBitSet<I> * bitset )
{
    std::function<bool( I )> res;
    if ( bitset )
        res = [bitset]( I id ) { return bitset->test( id ); };
    return res;
}

template <typename I>
[[nodiscard]] inline std::function<bool( I )> makePredicate( const TypedBitSet<I> & bitset )
    { return makePredicate( &bitset ); }

template <typename I>
[[nodiscard]] inline bool contains( const TypedBitSet<I> * bitset, I id )
{
    return id.valid() && ( !bitset || bitset->test( id ) );
}

template <typename I>
[[nodiscard]] inline bool contains( const TypedBitSet<I> & bitset, I id )
{
    return id.valid() && bitset.test( id );
}


/// for each set bit of input bitset, writes its sequential number starting from 0 in the given vector that shall have appropriate size
template <typename I>
void fillVectorWithSeqNums( const TypedBitSet<I> & bs, Vector<int, I> & vec )
{
    int n = 0;
    for ( auto v : bs )
        vec[v] = n++;
}

/// creates a Vector where for each set bit of input bitset its sequential number starting from 0 is returned; and -1 for reset bits
template <typename I>
[[nodiscard]] Vector<int, I> makeVectorWithSeqNums( const TypedBitSet<I> & bs )
{
    Vector<int, I> res( bs.size(), -1 );
    fillVectorWithSeqNums( bs, res );
    return res;
}

/// returns the ids of all set bits in increasing order, i.e. the inverse of makeVectorWithSeqNums(...)
template <typename I>
[[nodiscard]] Vector<I> listSetBits( const TypedBitSet<I> & bs )
{
    Vector<I> res;
    res.resizeNoInit( bs.count() );
    size_t n = 0;
    for ( auto v : bs )
        res[n++] = v;
    return res;
}

/// creates a HashMap where for each set bit of input bitset its sequential number starting from 0 is returned
[[nodiscard]] MRMESH_API HashMap<size_t, size_t> makeHashMapWithSeqNums( const BitSet & bs );

/// creates a HashMap where for each set bit of input bitset its sequential number starting from 0 is returned
template <typename I>
[[nodiscard]] HashMap<I, int> makeHashMapWithSeqNums( const TypedBitSet<I> & bs )
{
    HashMap<I, int> res;
    int n = 0;
    for ( auto v : bs )
        res[v] = n++;
    return res;
}

template <typename I>
template <typename M>
[[nodiscard]] TypedBitSet<I> TypedBitSet<I>::getMapping( const M & map ) const
{
    TypedBitSet<I> res;
    for ( auto b : *this )
        if ( auto mapped = map( b ) )
            res.autoResizeSet( mapped );
    return res;
}

template <typename I>
template <typename M>
[[nodiscard]] TypedBitSet<I> TypedBitSet<I>::getMapping( const M & map, size_t resSize ) const
{
    TypedBitSet<I> res;
    if ( !any() )
        return res;
    res.resize( resSize );
    for ( auto b : *this )
        if ( auto mapped = map( b ) )
            res.set( mapped );
    return res;
}

[[nodiscard]] inline BitSet operator & ( const BitSet & a, const BitSet & b ) { BitSet res{ a }; res &= b; return res; }
[[nodiscard]] inline BitSet operator | ( const BitSet & a, const BitSet & b ) { BitSet res{ a }; res |= b; return res; }
[[nodiscard]] inline BitSet operator ^ ( const BitSet & a, const BitSet & b ) { BitSet res{ a }; res ^= b; return res; }
[[nodiscard]] inline BitSet operator - ( const BitSet & a, const BitSet & b ) { BitSet res{ a }; res -= b; return res; }

[[nodiscard]] MR_BIND_IGNORE inline BitSet operator & ( BitSet && a, const BitSet & b ) { return std::move( a &= b ); }
[[nodiscard]] MR_BIND_IGNORE inline BitSet operator | ( BitSet && a, const BitSet & b ) { return std::move( a |= b ); }
[[nodiscard]] MR_BIND_IGNORE inline BitSet operator ^ ( BitSet && a, const BitSet & b ) { return std::move( a ^= b ); }
[[nodiscard]] MR_BIND_IGNORE inline BitSet operator - ( BitSet && a, const BitSet & b ) { return std::move( a -= b ); }

[[nodiscard]] MR_BIND_IGNORE inline BitSet operator & ( const BitSet & a, BitSet && b ) { return std::move( b &= a ); }
[[nodiscard]] MR_BIND_IGNORE inline BitSet operator | ( const BitSet & a, BitSet && b ) { return std::move( b |= a ); }
[[nodiscard]] MR_BIND_IGNORE inline BitSet operator ^ ( const BitSet & a, BitSet && b ) { return std::move( b ^= a ); }

[[nodiscard]] MR_BIND_IGNORE inline BitSet operator & ( BitSet && a, BitSet && b ) { return std::move( a &= b ); }
[[nodiscard]] MR_BIND_IGNORE inline BitSet operator | ( BitSet && a, BitSet && b ) { return std::move( a |= b ); }
[[nodiscard]] MR_BIND_IGNORE inline BitSet operator ^ ( BitSet && a, BitSet && b ) { return std::move( a ^= b ); }

/// \}

} // namespace MR
