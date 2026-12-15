#include <MRMesh/MRQueue.h>
#include <gtest/gtest.h>
#include <cstdint>
#include <deque>
#include <memory>
#include <string>

namespace MR
{

TEST( MRMesh, Queue )
{
    Queue<std::string> q;
    EXPECT_TRUE( q.empty() );
    EXPECT_EQ( q.capacity(), 0 );

    // long enough strings to have their own memory
    auto str = []( int i ) { return "a string number " + std::to_string( i ) + " with many symbols"; };
    std::deque<std::string> ref;
    std::uint64_t seed = 1;
    for ( int i = 0; i < 10000; ++i )
    {
        seed = seed * 6364136223846793005ull + 1442695040888963407ull;
        const auto op = ( seed >> 40 ) % 8;
        // the queue mostly grows in the first half of the test and mostly shrinks in the second half
        if ( op < ( i < 5000 ? 3u : 2u ) )
        {
            q.push( str( i ) );
            ref.push_back( str( i ) );
        }
        else if ( op < ( i < 5000 ? 5u : 3u ) )
        {
            q.pushFront( str( i ) );
            ref.push_front( str( i ) );
        }
        else if ( !ref.empty() )
        {
            q.pop();
            ref.pop_front();
        }
        ASSERT_EQ( q.size(), ref.size() );
        ASSERT_EQ( q.empty(), ref.empty() );
        if ( !ref.empty() )
        {
            ASSERT_EQ( q.front(), ref.front() );
            ASSERT_EQ( q.back(), ref.back() );
        }
        if ( i % 500 == 0 )
        {
            for ( size_t j = 0; j < ref.size(); ++j )
                ASSERT_EQ( q[j], ref[j] );
        }
    }
}

TEST( MRMesh, QueueReusesMemory )
{
    Queue<int> q;
    for ( int i = 0; i < 5; ++i )
        q.push( i );
    const auto capacity = q.capacity();
    for ( int i = 5; i < 1000; ++i )
    {
        q.push( i );
        EXPECT_EQ( q.front(), i - 5 );
        q.pop();
    }
    EXPECT_EQ( q.capacity(), capacity );
    q.clear();
    EXPECT_TRUE( q.empty() );
    EXPECT_EQ( q.capacity(), capacity );
}

TEST( MRMesh, QueuePushOwnElement )
{
    // the elements are copied correctly even if the memory is reallocated during the insertion
    Queue<std::string> q;
    q.push( std::string( 100, 'a' ) );
    for ( int i = 0; i < 100; ++i )
    {
        if ( i % 2 )
            q.push( q.front() );
        else
            q.pushFront( q.back() );
    }
    EXPECT_EQ( q.size(), 101 );
    for ( size_t i = 0; i < q.size(); ++i )
        EXPECT_EQ( q[i], std::string( 100, 'a' ) );
}

TEST( MRMesh, QueueMoveOnly )
{
    auto counter = std::make_shared<int>( 0 );
    {
        Queue<std::unique_ptr<std::shared_ptr<int>>> q;
        for ( int i = 0; i < 20; ++i )
            q.push( std::make_unique<std::shared_ptr<int>>( counter ) );
        EXPECT_EQ( counter.use_count(), 21 );
        q.pop();
        EXPECT_EQ( counter.use_count(), 20 );

        auto q2 = std::move( q );
        EXPECT_TRUE( q.empty() );
        EXPECT_EQ( q2.size(), 19 );
        q = std::move( q2 );
        EXPECT_EQ( q.size(), 19 );
        EXPECT_EQ( counter.use_count(), 20 );
        q = {};
        EXPECT_EQ( counter.use_count(), 1 );
        q.push( std::make_unique<std::shared_ptr<int>>( counter ) );
    }
    EXPECT_EQ( counter.use_count(), 1 );
}

} // namespace MR
