#include <MRMesh/MRBitSet.h>
#include <MRMesh/MRBitSetParallelFor.h>
#include <MRMesh/MRParallelFor.h>
#include <atomic>
#include <bit>
#include <cstdint>
#include <functional>
#include <vector>
#include <gtest/gtest.h>

namespace MR
{

TEST(MRMesh, BitSet)
{
    BitSet bs0(4);
    bs0.set(0);
    bs0.set(2);

    EXPECT_EQ( bs0.nthSetBit( 0 ), 0 );
    EXPECT_EQ( bs0.nthSetBit( 1 ), 2 );
    EXPECT_EQ( bs0.nthSetBit( 2 ), BitSet::npos );

    BitSet bs1(3);
    bs1.set(1);
    bs1.set(2);

    EXPECT_TRUE(  end( bs1 ) == std::find_if( begin( bs1 ), end( bs1 ), []( size_t i ) { return i == 0; } ) );
    EXPECT_FALSE( end( bs1 ) == std::find_if( begin( bs1 ), end( bs1 ), []( size_t i ) { return i == 1; } ) );

    EXPECT_EQ( BitSet( bs0 & bs1 ).count(), 1 );
    EXPECT_EQ( BitSet( bs0 | bs1 ).count(), 3 );
    EXPECT_EQ( BitSet( bs0 - bs1 ).count(), 1 );
    EXPECT_EQ( BitSet( bs1 - bs0 ).count(), 1 );
    EXPECT_EQ( BitSet( bs0 ^ bs1 ).count(), 2 );

    EXPECT_EQ( BitSet( BitSet( bs0 ) &= bs1 ).count(), 1 );
    EXPECT_EQ( BitSet( BitSet( bs0 ) |= bs1 ).count(), 3 );
    EXPECT_EQ( BitSet( BitSet( bs0 ) -= bs1 ).count(), 1 );
    EXPECT_EQ( BitSet( BitSet( bs1 ) -= bs0 ).count(), 1 );
    EXPECT_EQ( BitSet( BitSet( bs0 ) ^= bs1 ).count(), 2 );

    EXPECT_EQ( bs0.find_last(), size_t( 2 ) );
    BitSet bs2( 5 );
    EXPECT_EQ( bs2.find_last(), size_t( -1 ) );

    EXPECT_FALSE( bs1.is_subset_of( bs0 ) );
    EXPECT_FALSE( bs0.is_subset_of( bs1 ) );
    BitSet bs3 = bs0;
    EXPECT_TRUE( bs3.is_subset_of( bs0 ) );
    bs3.resize( 5 );
    EXPECT_TRUE( bs3.is_subset_of( bs0 ) );
    EXPECT_TRUE( bs0.is_subset_of( bs3 ) );
    bs3.set( 4 );
    EXPECT_FALSE( bs3.is_subset_of( bs0 ) );
    EXPECT_TRUE( bs0.is_subset_of( bs3 ) );

    BitSet bs4( 270 );
    bs4.set( 160 );
    bs4.set( 161 );
    EXPECT_EQ( bs4.find_first(), 160 );
    EXPECT_EQ( bs4.find_next( 160 ), 161 );
    EXPECT_EQ( bs4.find_first_not_set(), 0 );
    EXPECT_EQ( bs4.find_next_not_set( 0 ), 1 );
    EXPECT_EQ( bs4.find_last(), 161 );
    EXPECT_EQ( bs4.find_last_not_set(), 269 );
    bs4.flip();
    EXPECT_EQ( bs4.find_first(), 0 );
    EXPECT_EQ( bs4.find_next( 0 ), 1 );
    EXPECT_EQ( bs4.find_first_not_set(), 160 );
    EXPECT_EQ( bs4.find_next_not_set( 160 ), 161 );
    EXPECT_EQ( bs4.find_last(), 269 );
    EXPECT_EQ( bs4.find_last_not_set(), 161 );
}

TEST(MRMesh, TaggedBitSet)
{
    VertBitSet bs0( 3 );
    bs0.set( VertId( 0 ) );
    bs0.set( VertId( 2 ) );

    VertBitSet bs1( 4 );
    bs1.set( VertId( 1 ) );
    bs1.set( VertId( 2 ) );

    EXPECT_EQ( bs1.nthSetBit( 0 ), 1_v );
    EXPECT_EQ( bs1.nthSetBit( 1 ), 2_v );
    EXPECT_EQ( bs1.nthSetBit( 2 ), VertId{} );

    EXPECT_EQ( VertBitSet( bs0 & bs1 ).count(), 1 );
    EXPECT_EQ( VertBitSet( bs0 | bs1 ).count(), 3 );
    EXPECT_EQ( VertBitSet( bs0 - bs1 ).count(), 1 );
    EXPECT_EQ( VertBitSet( bs1 - bs0 ).count(), 1 );
    EXPECT_EQ( VertBitSet( bs0 ^ bs1 ).count(), 2 );

    EXPECT_EQ( VertBitSet( VertBitSet( bs0 ) &= bs1 ).count(), 1 );
    EXPECT_EQ( VertBitSet( VertBitSet( bs0 ) |= bs1 ).count(), 3 );
    EXPECT_EQ( VertBitSet( VertBitSet( bs0 ) -= bs1 ).count(), 1 );
    EXPECT_EQ( VertBitSet( VertBitSet( bs1 ) -= bs0 ).count(), 1 );
    EXPECT_EQ( VertBitSet( VertBitSet( bs0 ) ^= bs1 ).count(), 2 );

    const auto ids = listSetBits( bs0 );
    ASSERT_EQ( ids.size(), 2 );
    EXPECT_EQ( ids[0], 0_v );
    EXPECT_EQ( ids[1], 2_v );
    EXPECT_TRUE( listSetBits( FaceBitSet( 5 ) ).empty() );
}

TEST( MRMesh, BitSetParallelForCancel )
{
    VertBitSet bs( 1 << 20 );
    for ( size_t i = 0; i < bs.size(); i += 3 )
        bs.set( VertId( i ) );

    // without cancellation every set bit is visited
    std::atomic<size_t> visited{ 0 };
    tbb::task_group_context ctx;
    BitSetParallelFor( bs, [&] ( VertId ) { ++visited; }, ctx );
    EXPECT_FALSE( ctx.is_group_execution_cancelled() );
    EXPECT_EQ( visited, bs.count() );

    // cancellation in the first visited bit stops processing
    visited = 0;
    tbb::task_group_context ctx1;
    BitSetParallelFor( bs, [&] ( VertId )
    {
        ++visited;
        ctx1.cancel_group_execution();
    }, ctx1 );
    EXPECT_TRUE( ctx1.is_group_execution_cancelled() );
    EXPECT_LT( visited, bs.count() );

    // the same in a bit set of one block, processed in the calling thread
    VertBitSet small( 10 );
    small.set();
    visited = 0;
    tbb::task_group_context ctx2;
    BitSetParallelFor( small, [&] ( VertId )
    {
        ++visited;
        ctx2.cancel_group_execution();
    }, ctx2 );
    EXPECT_TRUE( ctx2.is_group_execution_cancelled() );
    EXPECT_EQ( visited, 1 );
}

// zero and one element are processed in the calling thread
TEST( MRMesh, ParallelForOneElement )
{
    for ( size_t n = 0; n <= 1; ++n )
    {
        const size_t begin = 5, end = begin + n;
        size_t calls = 0;
        auto f = [&]( size_t i )
        {
            EXPECT_EQ( i, begin );
            ++calls;
        };

        ParallelFor( begin, end, f );
        EXPECT_EQ( calls, n );

        tbb::task_group_context ctx;
        ParallelFor( begin, end, f, ctx );
        EXPECT_EQ( calls, 2 * n );
        EXPECT_FALSE( ctx.is_group_execution_cancelled() );

        ctx.cancel_group_execution();
        ParallelFor( begin, end, f, ctx );
        EXPECT_EQ( calls, 2 * n );

        tbb::enumerable_thread_specific<size_t> tls;
        ParallelFor( begin, end, tls, [&]( size_t i, size_t & local )
        {
            f( i );
            ++local;
        } );
        EXPECT_EQ( calls, 3 * n );
        EXPECT_EQ( tls.combine( std::plus<size_t>() ), n );

        size_t reports = 0;
        float lastProgress = 0;
        auto cb = [&]( float p )
        {
            ++reports;
            lastProgress = p;
            return true;
        };
        EXPECT_TRUE( ParallelFor( begin, end, f, cb ) );
        EXPECT_EQ( calls, 4 * n );
        if ( n > 0 )
        {
            EXPECT_GE( reports, 1 );
            EXPECT_EQ( lastProgress, 1.0f );
        }
        EXPECT_EQ( ParallelFor( begin, end, f, []( float ) { return false; } ), n == 0 );
        EXPECT_EQ( calls, 5 * n );
    }
}

TEST( MRMesh, BitSetCountBitsAndBlocks )
{
    BitSet bs( 1000 );
    EXPECT_EQ( bs.countBitsAndBlocks().bits, 0 );
    EXPECT_EQ( bs.countBitsAndBlocks().blocks, 0 );
    for ( size_t i : { 1, 63, 64, 700, 701 } )
        bs.set( i );
    auto c = bs.countBitsAndBlocks();
    EXPECT_EQ( c.bits, 5 );
    EXPECT_EQ( c.blocks, 3 );
    // counting stops after the block where the limit is exceeded
    c = bs.countBitsAndBlocks( 1 );
    EXPECT_EQ( c.bits, 2 );
    EXPECT_EQ( c.blocks, 1 );
    c = bs.countBitsAndBlocks( 2 );
    EXPECT_EQ( c.bits, 3 );
    EXPECT_EQ( c.blocks, 2 );
    c = bs.countBitsAndBlocks( 4 );
    EXPECT_EQ( c.bits, 5 );
    EXPECT_EQ( c.blocks, 3 );
}

TEST( MRMesh, BitSetCount )
{
    // sizes around the unrolled and the chunked loops of the SIMD and popcnt versions; all-set blocks give the largest partial sums
    for ( size_t numBlocks : { 0, 1, 2, 3, 4, 5, 7, 8, 9, 8191, 8192, 8193, 8197, 3 * 8192 + 3 } )
    {
        for ( bool all : { true, false } )
        {
            BitSet bs( numBlocks * BitSet::bits_per_block );
            size_t expected = 0;
            for ( size_t i = 0; i < bs.size(); ++i )
            {
                if ( all || ( ( i * 2654435761u ) >> 7 ) % 3 == 0 )
                {
                    bs.set( i );
                    ++expected;
                }
            }
            EXPECT_EQ( bs.count(), expected );
            EXPECT_EQ( bs.countBitsAndBlocks().bits, expected );
            if ( numBlocks > 1 )
            {
                // unaligned start
                size_t expectedTail = 0;
                for ( size_t i = BitSet::bits_per_block; i < bs.size(); ++i )
                    expectedTail += bs.test( i );
                EXPECT_EQ( countSetBits( bs.bits().data() + 1, numBlocks - 1 ), expectedTail );
            }
        }
    }
}

TEST( MRMesh, BitSetAtomicTestSet )
{
    // odd multiplier scatters consecutive indices, so different threads hit bits of the same blocks
    constexpr size_t n = 1 << 20;
    auto bitOf = [] ( size_t i ) { return VertId( ( i * 7919 ) % n ); };

    VertBitSet expected( n );
    for ( size_t i = 0; i < n; i += 3 )
        expected.set( bitOf( i ) );

    // every bit is set twice (by i and i + n), and exactly one of the two calls must find it unset
    for ( bool quick : { false, true } )
    {
        VertBitSet bs( n );
        std::atomic<size_t> firstSets{ 0 };
        ParallelFor( size_t( 0 ), 2 * n, [&] ( size_t i )
        {
            if ( i % n % 3 != 0 )
                return;
            const auto v = bitOf( i % n );
            if ( !( quick ? bs.atomicTestSetQuick( v ) : bs.atomicTestSet( v ) ) )
                ++firstSets;
        } );
        EXPECT_EQ( bs, expected );
        EXPECT_EQ( firstSets, expected.count() );
    }
}

TEST( MRMesh, BitSetAtomicTestReset )
{
    for ( bool quick : { false, true } )
    {
        VertBitSet bs( 70 );
        auto testReset = [&] ( VertId v ) { return quick ? bs.atomicTestResetQuick( v ) : bs.atomicTestReset( v ); };

        bs.set( 65_v );
        EXPECT_TRUE( bs.atomicTest( 65_v ) );
        EXPECT_FALSE( bs.atomicTest( 64_v ) );
        EXPECT_FALSE( bs.atomicTest( 70_v ) );
        EXPECT_FALSE( bs.atomicTest( 1000_v ) );
        EXPECT_TRUE( testReset( 65_v ) );
        EXPECT_FALSE( bs.atomicTest( 65_v ) );
        EXPECT_FALSE( testReset( 65_v ) );
        // beyond the size, but within the last block
        EXPECT_FALSE( testReset( 70_v ) );
        EXPECT_FALSE( testReset( 1000_v ) );
        EXPECT_EQ( bs, VertBitSet( 70 ) );

        // every bit is reset twice (by i and i + n), and exactly one of the two calls must find it set
        constexpr size_t n = 1 << 20;
        bs = VertBitSet( n );
        bs.set();
        std::atomic<size_t> firstResets{ 0 };
        ParallelFor( size_t( 0 ), 2 * n, [&] ( size_t i )
        {
            if ( testReset( VertId( ( i % n * 7919 ) % n ) ) )
                ++firstResets;
        } );
        EXPECT_TRUE( bs.none() );
        EXPECT_EQ( firstResets, n );
    }
}

TEST( MRMesh, BitSetCountRangeAndNthSetBit )
{
    // several blocks, the last one is not full
    constexpr size_t n = 5 * BitSet::bits_per_block + 17;
    BitSet bs( n );
    std::vector<size_t> setBits;
    std::uint64_t x = 12345;
    for ( size_t i = 0; i < n; ++i )
    {
        x = x * 6364136223846793005ull + 1442695040888963407ull;
        // the block #2 is empty, the block #3 is full
        const auto block = i / BitSet::bits_per_block;
        if ( block != 2 && ( block == 3 || ( x >> 40 ) % 3 == 0 ) )
        {
            bs.set( i );
            setBits.push_back( i );
        }
    }
    EXPECT_EQ( bs.count(), setBits.size() );

    // prefix[i] is the number of set bits before i
    std::vector<size_t> prefix( n + 1, 0 );
    for ( size_t i = 0; i < n; ++i )
        prefix[i + 1] = prefix[i] + bs.test( i );
    for ( size_t from = 0; from <= n; from += ( from % 64 < 3 || from % 64 > 60 ) ? 1 : 7 )
        for ( size_t to = from; to <= n; to += ( to % 64 < 3 || to % 64 > 60 ) ? 1 : 5 )
            ASSERT_EQ( bs.countInRange( from, to - from ), prefix[to] - prefix[from] ) << from << ' ' << to;

    // the range is cut by the size of the bitset
    EXPECT_EQ( bs.countInRange( 0, n + 1000 ), setBits.size() );
    EXPECT_EQ( bs.countInRange( 0, ~size_t( 0 ) ), setBits.size() );
    EXPECT_EQ( bs.countInRange( n - 1, ~size_t( 0 ) ), size_t( bs.test( n - 1 ) ) );
    EXPECT_EQ( bs.countInRange( n, 10 ), size_t( 0 ) );
    EXPECT_EQ( bs.countInRange( n + 1000, 10 ), size_t( 0 ) );
    EXPECT_EQ( BitSet().countInRange( 0, 10 ), size_t( 0 ) );

    for ( size_t i = 0; i < setBits.size(); ++i )
        ASSERT_EQ( bs.nthSetBit( i ), setBits[i] );
    EXPECT_EQ( bs.nthSetBit( setBits.size() ), BitSet::npos );
    EXPECT_EQ( bs.nthSetBit( ~size_t( 0 ) ), BitSet::npos );
    EXPECT_EQ( BitSet().nthSetBit( 0 ), BitSet::npos );

    VertBitSet vs( 100 );
    vs.set( 10_v, 30, true );
    EXPECT_EQ( vs.count(), size_t( 30 ) );
    EXPECT_EQ( vs.countInRange( 5_v, 10 ), size_t( 5 ) );
    EXPECT_EQ( vs.countInRange( 35_v, 100 ), size_t( 5 ) );
    EXPECT_EQ( vs.nthSetBit( 29 ), 39_v );
}

TEST( MRMesh, BitSetSetBits )
{
    BitSet b( 130 );
    b.setBits( 60, 0b1010 ).setBits( 61, 0b111 ).setBits( 62, 0 );
    EXPECT_EQ( b.count(), size_t( 3 ) );
    EXPECT_FALSE( b.test( 60 ) );
    EXPECT_TRUE( b.test( 61 ) && b.test( 62 ) && b.test( 63 ) );
    b.setBits( 64, ~BitSet::block_type( 0 ) );
    b.setBits( 128, 0b10 );
    EXPECT_EQ( b.count(), size_t( 3 + 64 + 1 ) );
    EXPECT_TRUE( b.test( 64 ) && b.test( 127 ) && !b.test( 128 ) && b.test( 129 ) );

    VertBitSet vs( 10 );
    vs.setBits( 3_v, 0b101 );
    EXPECT_EQ( vs.count(), size_t( 2 ) );
    EXPECT_TRUE( vs.test( 3_v ) && !vs.test( 4_v ) && vs.test( 5_v ) );
}

TEST( MRMesh, BitSetAtomicTestSetBits )
{
    BitSet b( 130 );
    EXPECT_EQ( b.atomicTestSetBits( 60, 0b1010 ), BitSet::block_type( 0 ) );
    EXPECT_EQ( b.atomicTestSetBits( 61, 0b111 ), BitSet::block_type( 0b101 ) );
    EXPECT_EQ( b.atomicTestSetBits( 62, 0 ), BitSet::block_type( 0 ) );
    EXPECT_EQ( b.atomicTestSetBits( 64, ~BitSet::block_type( 0 ) ), BitSet::block_type( 0 ) );
    EXPECT_EQ( b.atomicTestSetBits( 128, 0b11 ), BitSet::block_type( 0 ) );
    EXPECT_EQ( b.atomicTestSetBits( 129, 0b1 ), BitSet::block_type( 0b1 ) );
    EXPECT_EQ( b.count(), size_t( 3 + 64 + 2 ) );
    EXPECT_FALSE( b.test( 60 ) );
    EXPECT_TRUE( b.test( 61 ) && b.test( 62 ) && b.test( 63 ) && b.test( 64 ) && b.test( 127 ) && b.test( 128 ) && b.test( 129 ) );

    // every element owns two neighbor bits, which are always in one block;
    // odd multiplier scatters consecutive indices, so different threads hit bits of the same blocks
    constexpr size_t n = 1 << 20;
    auto elemOf = [] ( size_t i ) { return ( i * 7919 ) % n; };
    auto bitsOf = [] ( size_t i ) { return BitSet::block_type( ( i * 2654435761u ) >> 13 ) & 3; };

    constexpr size_t numRounds = 3;
    BitSet expected( 2 * n );
    for ( size_t i = 0; i < numRounds * n; ++i )
        for ( int k = 0; k < 2; ++k )
            if ( bitsOf( i ) & ( BitSet::block_type( 1 ) << k ) )
                expected.set( 2 * elemOf( i ) + k );

    // every element is updated numRounds times, and every bit must be found unset by exactly one of the calls setting it
    BitSet bs( 2 * n );
    std::atomic<size_t> firstSets{ 0 };
    ParallelFor( size_t( 0 ), numRounds * n, [&] ( size_t i )
    {
        const auto bits = bitsOf( i );
        const auto old = bs.atomicTestSetBits( 2 * elemOf( i ), bits );
        EXPECT_EQ( old & ~BitSet::block_type( 3 ), BitSet::block_type( 0 ) );
        firstSets += (size_t)std::popcount( bits & ~old );
    } );
    EXPECT_EQ( bs, expected );
    EXPECT_EQ( firstSets, expected.count() );
}

} //namespace MR
