#include <MRMesh/MRCacheLinePriorityQueue.h>
#include <gtest/gtest.h>
#include <algorithm>
#include <cstdint>
#include <functional>
#include <queue>
#include <vector>

namespace MR
{

namespace
{

struct Elem
{
    std::uint64_t v = 0;
    friend bool operator <( const Elem & a, const Elem & b ) { return a.v < b.v; }
    static constexpr std::size_t cAllocAlignment = 64;
};

/// the same, but compared as std::uint64_t keys, by SIMD where available
struct KeyElem
{
    std::uint64_t v = 0;
    friend bool operator <( const KeyElem & a, const KeyElem & b ) { return a.v < b.v; }
    static constexpr std::size_t cAllocAlignment = 64;
    static constexpr bool cUint64Key = true;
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

TEST( MRMesh, CacheLinePriorityQueueSmall )
{
    // sizes around the boundaries of the first cache lines
    const std::uint64_t sizes[] = { 0, 1, 2, 7, 8, 9, 10, 16, 17, 72, 73 };
    for ( auto n : sizes )
    {
        Vector<Elem> v;
        for ( std::uint64_t i = 0; i < n; ++i )
            v.push_back( { ( i * 37 ) % 101 } );
        std::vector<std::uint64_t> sorted;
        for ( const auto & e : v )
            sorted.push_back( e.v );
        std::sort( sorted.begin(), sorted.end(), std::greater{} );

        CacheLinePriorityQueue<Elem> q( {}, std::move( v ) );
        ASSERT_EQ( q.size(), n );
        for ( auto x : sorted )
        {
            ASSERT_EQ( q.top().v, x );
            q.pop();
        }
        EXPECT_TRUE( q.empty() );

        // restoreHeap after reversing the order of all elements
        for ( std::uint64_t i = 0; i < n; ++i )
            q.push( { i } );
        for ( auto & e : q.elements() )
            e.v = 1000 - e.v;
        q.restoreHeap();
        for ( std::uint64_t i = 0; i < n; ++i, q.pop() )
            ASSERT_EQ( q.top().v, 1000 - i );
        EXPECT_TRUE( q.empty() );
    }
}

TEST( MRMesh, CacheLinePriorityQueueStorage )
{
    // the vector's storage is taken if it has room for the unused elements
    Vector<Elem> v;
    v.reserve( 100 + CacheLinePriorityQueue<Elem>::cPad );
    for ( std::uint64_t i = 0; i < 100; ++i )
        v.push_back( { i } );
    const auto * data = v.data();
    CacheLinePriorityQueue<Elem> q( {}, std::move( v ) );
    EXPECT_EQ( &q[0], data + CacheLinePriorityQueue<Elem>::cPad );
    EXPECT_EQ( q.top().v, 99 );

    // pushing an element of the queue itself, with reallocation
    for ( int i = 0; i < 1000; ++i )
        q.push( q.top() );
    EXPECT_EQ( q.size(), 1100 );
    EXPECT_EQ( q.top().v, 99 );

    // a moved-from queue is empty and usable
    CacheLinePriorityQueue<Elem> q2 = std::move( q );
    EXPECT_EQ( q2.size(), 1100 );
    EXPECT_TRUE( q.empty() );
    EXPECT_EQ( q.size(), 0 );
    EXPECT_TRUE( q.elements().empty() );
    q.push( { 5 } );
    EXPECT_EQ( q.size(), 1 );
    EXPECT_EQ( q.top().v, 5 );
}

TEST( MRMesh, CacheLinePriorityQueueKeepFirst )
{
    CacheLinePriorityQueue<Elem> q;
    q.keepFirst( 0 );
    EXPECT_TRUE( q.empty() );
    for ( std::uint64_t i = 0; i < 100; ++i )
        q.push( { i } );
    // new values in the first 40 elements, the others are dropped
    const auto elems = q.elements();
    for ( std::uint64_t i = 0; i < 40; ++i )
        elems[i].v = ( i * 7 ) % 40;
    q.keepFirst( 40 );
    q.restoreHeap();
    EXPECT_EQ( q.size(), 40 );
    for ( std::uint64_t i = 0; i < 40; ++i, q.pop() )
        ASSERT_EQ( q.top().v, 39 - i );
    EXPECT_TRUE( q.empty() );
    q.push( { 1 } );
    q.keepFirst( 0 );
    EXPECT_TRUE( q.empty() );
    q.push( { 2 } );
    EXPECT_EQ( q.top().v, 2 );
}

TEST( MRMesh, CacheLinePriorityQueueReplaceTop )
{
    std::uint64_t seed = 1;
    auto rnd = [&] { seed = seed * 6364136223846793005ull + 1442695040888963407ull; return seed >> 44; };

    // all sizes with incomplete last lines, including the queue with the top only
    for ( size_t size : { 1, 2, 5, 9, 10, 73, 1000 } )
    {
        CacheLinePriorityQueue<Elem> q;
        std::priority_queue<Elem> ref;
        for ( size_t i = 0; i < size; ++i )
        {
            const Elem x{ rnd() };
            q.push( x );
            ref.push( x );
        }
        for ( int i = 0; i < 1000; ++i )
        {
            const auto top = q.top().v;
            // the same value, small and large decreases, and an increase
            const Elem x{ i % 4 == 0 ? top : i % 4 == 1 ? top - top / 64 : i % 4 == 2 ? rnd() % ( top + 1 ) : top + rnd() % 1000 };
            if ( i % 8 < 4 )
                q.replaceTop( x );
            else
            {
                // the path is found beforehand, and used after reading the elements on it
                const auto path = q.topPath();
                ASSERT_EQ( path.child < q.size(), size > 1 );
                if ( path.child < q.size() )
                {
                    ASSERT_LE( q[path.child].v, top );
                }
                q.replaceTop( x, path );
            }
            ref.pop();
            ref.push( x );
            ASSERT_EQ( q.size(), size );
            ASSERT_EQ( q.top().v, ref.top().v );
        }
        for ( ; !ref.empty(); ref.pop() )
        {
            ASSERT_EQ( q.top().v, ref.top().v );
            const auto path = q.topPath();
            const auto next = path.child;
            ASSERT_EQ( next < q.size(), q.size() > 1 );
            const auto nextVal = next < q.size() ? q[next].v : 0;
            q.pop( path );
            if ( !q.empty() )
            {
                ASSERT_EQ( q.top().v, nextVal );
            }
        }
        EXPECT_TRUE( q.empty() );
    }
}

TEST( MRMesh, CacheLinePriorityQueueParallelRestore )
{
    // enough elements for restoreHeap() to work in parallel, and the last line of children is not full
    using Q = CacheLinePriorityQueue<Elem>;
    static constexpr size_t n = Q::cMinParallelRestoreSize + 12345;
    auto make = []
    {
        Vector<Elem> v;
        v.reserve( n + Q::cPad );
        std::uint64_t x = 1;
        for ( size_t i = 0; i < n; ++i )
        {
            x = x * 6364136223846793005ull + 1442695040888963407ull;
            v.push_back( { x >> 20 } );
        }
        return v;
    };
    Q q( {}, make() );
    ASSERT_EQ( q.size(), n );
    for ( size_t i = 1; i < n; ++i )
        ASSERT_FALSE( q[( i - 1 ) / Q::cArity].v < q[i].v );

    // the same multiset of elements, and the greatest ones go first
    auto v = make();
    std::sort( v.begin(), v.end(), []( const Elem & a, const Elem & b ) { return a.v > b.v; } );
    std::uint64_t sum = 0, sumV = 0;
    for ( size_t i = 0; i < n; ++i )
    {
        sum += q[i].v;
        sumV += v[i].v;
    }
    EXPECT_EQ( sum, sumV );
    for ( size_t i = 0; i < 1000; ++i, q.pop() )
        ASSERT_EQ( q.top().v, v[i].v );
}

TEST( MRMesh, CacheLinePriorityQueueUint64Keys )
{
    static_assert( !CacheLinePriorityQueue<Elem>::cUint64Keys );
    static_assert( CacheLinePriorityQueue<KeyElem>::cUint64Keys );
    std::uint64_t seed = 1;
    auto rnd = [&] { seed = seed * 6364136223846793005ull + 1442695040888963407ull; return seed; };

    // many ties, and keys with the highest bit set, must give the same heap as the generic search
    CacheLinePriorityQueue<Elem> q;
    CacheLinePriorityQueue<KeyElem> k;
    for ( int i = 0; i < 20000; ++i )
    {
        const auto r = rnd();
        const std::uint64_t x = ( r >> 63 ) << 63 | ( ( r >> 40 ) % 16 );
        if ( i % 3 != 2 || q.empty() )
        {
            q.push( { x } );
            k.push( { x } );
        }
        else if ( i % 2 == 0 )
        {
            q.pop();
            k.pop();
        }
        else
        {
            const auto path = k.topPath();
            ASSERT_EQ( path.child, q.topPath().child );
            ASSERT_EQ( path.grandChild, q.topPath().grandChild );
            q.replaceTop( { x } );
            k.replaceTop( { x }, path );
        }
        ASSERT_EQ( q.size(), k.size() );
        if ( i % 100 == 0 )
        {
            for ( size_t j = 0; j < q.size(); ++j )
            {
                ASSERT_EQ( q[j].v, k[j].v );
            }
        }
    }
}

} // namespace MR
