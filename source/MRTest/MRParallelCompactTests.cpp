#include <MRMesh/MRParallelCompact.h>
#include <gtest/gtest.h>
#include <algorithm>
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
    const size_t numKeep = parallelCompact( v.data(), keep );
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

/// checks the bitset where the first numKeep bits are set except for given holes, and given movers are set after them
void checkLayout( size_t n, size_t numKeep, std::vector<size_t> holes, std::vector<size_t> movers )
{
    // remove repeating positions, and leave equal number of holes and movers
    for ( auto * v : { &holes, &movers } )
    {
        std::sort( v->begin(), v->end() );
        v->erase( std::unique( v->begin(), v->end() ), v->end() );
    }
    const auto num = std::min( holes.size(), movers.size() );
    ASSERT_GT( num, size_t( 0 ) );
    holes.resize( num );
    movers.resize( num );
    BitSet keep( n );
    keep.set( 0, numKeep, true );
    for ( auto h : holes )
    {
        ASSERT_TRUE( h < numKeep && keep.test( h ) );
        keep.reset( h );
    }
    for ( auto m : movers )
    {
        ASSERT_TRUE( m >= numKeep && m < n && !keep.test( m ) );
        keep.set( m );
    }
    ASSERT_EQ( keep.count(), numKeep );
    checkParallelCompact( keep );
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
            if ( mod >= n )
                continue; // it would be all-kept or none-kept case again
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
        keep.reset( 1 );
        keep.reset( n / 2 );
        keep.set( n - 1 );
        keep.set( n - 2 );
        checkParallelCompact( keep );
        // all movers are far from their holes
        keep.reset();
        keep.set( n / 2, n - n / 2, true );
        keep.reset( n - 5, 5 );
        keep.set( 0, 2, true );
        checkParallelCompact( keep );
    }

    // the number of kept elements is on the boundary of a block or of a chunk, with holes before and movers after it
    constexpr size_t B = BitSet::bits_per_block;
    constexpr size_t C = 65536; // chunk size
    for ( size_t numKeep : { B, 2 * B, 1000 * B, C, C + B, 2 * C, 3 * C } )
    {
        // the movers end in the last block of the bitset, or far from it
        for ( size_t n : { numKeep + 3 * B, numKeep + 3 * B + 17, numKeep + C + 5, numKeep + 2 * C } )
        {
            // holes and movers next to all boundaries
            checkLayout( n, numKeep, { 0, 1, B / 2, B - 1, numKeep - B, numKeep - 1 },
                { numKeep, numKeep + B - 1, numKeep + B, numKeep + 2 * B - 1, n - 2, n - 1 } );
            checkLayout( n, numKeep, { numKeep - 1 }, { numKeep } );
            checkLayout( n, numKeep, { 0 }, { n - 1 } );
            // the first block is all holes, and whole blocks of movers
            std::vector<size_t> holes, movers;
            for ( size_t i = 0; i < B; ++i )
            {
                holes.push_back( i );
                movers.push_back( numKeep + B + i );
            }
            checkLayout( n, numKeep, holes, movers );
        }
    }

    // the second chunk has to skip exactly the whole first block of movers taken by the first chunk,
    // and then one more whole block and a part of the next one
    for ( size_t numFirst : { B, 2 * B + 5 } )
    {
        std::vector<size_t> holes, movers;
        for ( size_t i = 0; i < numFirst; ++i )
        {
            holes.push_back( 7 + i );
            movers.push_back( 2 * C + i );
        }
        for ( size_t h : { C, C + 5, C + B, 2 * C - 1 } )
            holes.push_back( h );
        for ( size_t m : { 2 * C + 3 * B, 2 * C + 3 * B + 1, 3 * C + 9, 4 * C - B - 12 } )
            movers.push_back( m );
        checkLayout( 4 * C, 2 * C, holes, movers );
        // the same when the kept elements end inside a chunk and inside a block
        for ( auto & m : movers )
            m += B + 11;
        checkLayout( 4 * C, 2 * C + B + 11, holes, movers );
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
    const size_t numKeep = parallelCompact( v.data(), keep );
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
