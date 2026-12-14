#include <MRMesh/MRParallelCompact.h>
#include <gtest/gtest.h>
#include <cstdint>
#include <memory>
#include <vector>

namespace MR
{

namespace
{

/// compacts the indices [0, n) with given kept ones, and checks the result
void checkParallelCompact( const BitSet & keep )
{
    const size_t n = keep.size();
    std::vector<size_t> v( n );
    for ( size_t i = 0; i < n; ++i )
        v[i] = i;
    const size_t numKeep = parallelCompact( std::span<size_t>( v ), keep );
    ASSERT_EQ( numKeep, keep.count() );

    // movers are kept elements at or after numKeep
    std::vector<size_t> moversList;
    for ( size_t i = numKeep; i < n; ++i )
        if ( keep.test( i ) )
            moversList.push_back( i );
    size_t numMoved = 0;
    for ( size_t i = 0; i < numKeep; ++i )
    {
        if ( keep.test( i ) )
            ASSERT_EQ( v[i], i ); // not touched
        else
        {
            ASSERT_LT( numMoved, moversList.size() );
            ASSERT_EQ( v[i], moversList[numMoved++] ); // the movers fill the holes in their order
        }
    }
    ASSERT_EQ( numMoved, moversList.size() );
    // trivially copyable elements after numKeep are not changed
    for ( size_t i = numKeep; i < n; ++i )
        ASSERT_EQ( v[i], i );
}

} //anonymous namespace

TEST( MRMesh, ParallelCompact )
{
    checkParallelCompact( BitSet() );
    checkParallelCompact( BitSet( 1, false ) );
    checkParallelCompact( BitSet( 1, true ) );
    checkParallelCompact( BitSet( 1000, false ) );
    checkParallelCompact( BitSet( 1000, true ) );

    // several chunks of 2^16 elements, the last block is not full
    for ( size_t n : { size_t( 100 ), size_t( 65536 ), size_t( 65537 ), size_t( 300000 + 21 ) } )
    {
        // different shares of kept elements
        for ( size_t mod : { 2, 3, 10, 1000 } )
        {
            for ( bool invert : { false, true } )
            {
                BitSet keep( n );
                std::uint64_t x = n + mod;
                for ( size_t i = 0; i < n; ++i )
                {
                    x = x * 6364136223846793005ull + 1442695040888963407ull;
                    if ( ( ( x >> 40 ) % mod == 0 ) != invert )
                        keep.set( i );
                }
                checkParallelCompact( keep );
            }
        }
        // kept elements are concentrated in the end or in the beginning
        BitSet keep( n );
        keep.set( n - n / 3, n / 3, true );
        checkParallelCompact( keep );
        keep.flip();
        checkParallelCompact( keep );
        // all movers are far from their holes
        keep.reset();
        keep.set( n / 2, n - n / 2, true );
        keep.reset( n - 5, 5 );
        keep.set( 0, 2, true );
        checkParallelCompact( keep );
    }

    // move-only elements
    constexpr size_t n = 200000;
    std::vector<std::unique_ptr<size_t>> v( n );
    BitSet keep( n );
    for ( size_t i = 0; i < n; ++i )
    {
        v[i] = std::make_unique<size_t>( i );
        if ( i % 3 == 1 )
            keep.set( i );
    }
    const size_t numKeep = parallelCompact( std::span<std::unique_ptr<size_t>>( v ), keep );
    ASSERT_EQ( numKeep, keep.count() );
    size_t sum = 0, expectedSum = 0;
    for ( size_t i = 0; i < numKeep; ++i )
    {
        ASSERT_TRUE( v[i] );
        ASSERT_TRUE( keep.test( *v[i] ) );
        sum += *v[i];
    }
    for ( auto i : keep )
        expectedSum += i;
    EXPECT_EQ( sum, expectedSum );
}

} //namespace MR
