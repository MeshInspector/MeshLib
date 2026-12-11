#include <MRMesh/MRCacheLinePriorityQueue.h>
#include <gtest/gtest.h>
#include <cstdint>
#include <queue>

namespace MR
{

namespace
{

struct Elem
{
    std::uint64_t v = 0;
    bool operator <( const Elem & r ) const { return v < r.v; }
    static constexpr std::size_t cAllocAlignment = 64;
};

} // anonymous namespace

TEST( MRMesh, CacheLinePriorityQueue )
{
    static_assert( CacheLinePriorityQueue<Elem>::cArity == 8 );
    std::uint64_t seed = 1;
    auto rnd = [&] { seed = seed * 6364136223846793005ull + 1442695040888963407ull; return Elem{ seed >> 44 }; };

    Vector<Elem> init;
    for ( int i = 0; i < 1000; ++i )
        init.push_back( rnd() );
    std::priority_queue<Elem> ref( init.begin(), init.end() );
    CacheLinePriorityQueue<Elem> q( {}, std::move( init ) );
    EXPECT_EQ( ( reinterpret_cast<std::uintptr_t>( &q[1] ) % 64 ), 0 );

    for ( int i = 0; i < 5000; ++i )
    {
        if ( i % 3 != 2 )
        {
            const auto x = rnd();
            q.push( x );
            ref.push( x );
        }
        else
        {
            ASSERT_EQ( q.top().v, ref.top().v );
            q.pop();
            ref.pop();
        }
        ASSERT_EQ( q.size(), ref.size() );
    }

    // drop odd elements, double the even ones
    q.eraseIf( []( const Elem & e ) { return e.v % 2 != 0; } );
    for ( auto & e : q.elements() )
        e.v *= 2;
    q.restoreHeap();
    std::priority_queue<Elem> ref2;
    for ( ; !ref.empty(); ref.pop() )
        if ( ref.top().v % 2 == 0 )
            ref2.push( { ref.top().v * 2 } );

    ASSERT_EQ( q.size(), ref2.size() );
    for ( ; !ref2.empty(); ref2.pop(), q.pop() )
        ASSERT_EQ( q.top().v, ref2.top().v );
    EXPECT_TRUE( q.empty() );
}

} // namespace MR
