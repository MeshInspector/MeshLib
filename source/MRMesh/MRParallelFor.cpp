#include "MRParallelFor.h"

#include <algorithm>
#include <chrono>
#include <thread>

namespace MR
{

// every parallelFor calls f for at most one element in this thread, which a parallel loop would do as well, only slower
// (unlike tbb::parallel_for, such a call neither binds to an enclosing task group nor cancels tgc on an exception)

void parallelFor( size_t begin, size_t end, FunctionRef<void ( size_t )> f )
{
    if ( begin + 1 >= end )
    {
        if ( begin < end )
            f( begin );
        return;
    }
    tbb::parallel_for( tbb::blocked_range( begin, end ), [&f] ( const tbb::blocked_range<size_t>& range )
    {
        for ( auto i = range.begin(); i != range.end(); ++i )
            f( i );
    } );
}

void parallelFor( size_t begin, size_t end, FunctionRef<void ( size_t )> f, tbb::task_group_context& tgc )
{
    if ( begin + 1 >= end )
    {
        if ( begin < end && !tgc.is_group_execution_cancelled() )
            f( begin );
        return;
    }
    tbb::parallel_for( tbb::blocked_range( begin, end ), [&f, &tgc] ( const tbb::blocked_range<size_t>& range )
    {
        for ( auto i = range.begin(); i != range.end(); ++i )
        {
            if ( tgc.is_group_execution_cancelled() )
                break;
            f( i );
        }
    }, tgc );
}

void parallelFor( size_t begin, size_t end, FunctionRef<void ( size_t, void* )> f, FunctionRef<void* ()> ctx )
{
    if ( begin + 1 >= end )
    {
        if ( begin < end )
            f( begin, ctx() );
        return;
    }
    tbb::parallel_for( tbb::blocked_range( begin, end ), [&f, &ctx] ( const tbb::blocked_range<size_t>& range )
    {
        void* ctx_ = ctx();
        for ( auto i = range.begin(); i != range.end(); ++i )
            f( i, ctx_ );
    } );
}

bool parallelFor( size_t begin, size_t end, FunctionRef<void ( size_t, void* )> f, FunctionRef<void* ()> ctx,
    const ProgressCallback& cb, size_t reportProgressEvery )
{
    if ( !cb )
    {
        parallelFor( begin, end, f, ctx );
        return true;
    }

    if ( begin >= end )
        return true;
    const auto size = end - begin;
    if ( size == 1 )
    {
        f( begin, ctx() );
        return cb( 1.0f );
    }

    TbbThreadMutex callingThreadMutex;
    std::atomic<bool> keepGoing{ true };

    // avoid false sharing with other local variables
    // by putting processedBits in its own cache line
    constexpr int hardware_destructive_interference_size = 64;
    struct alignas(hardware_destructive_interference_size) S
    {
        std::atomic<size_t> processed{ 0 };
    } s;
    static_assert( alignof(S) == hardware_destructive_interference_size );
    static_assert( sizeof(S) == hardware_destructive_interference_size );

    tbb::parallel_for( tbb::blocked_range( begin, end ), [&] ( const tbb::blocked_range<size_t>& range )
    {
        const auto callingThreadLock = callingThreadMutex.tryLock();
        const bool report = cb && callingThreadLock;
        size_t myProcessed = 0;

        void* ctx_ = ctx();
        for ( auto i = range.begin(); i < range.end(); ++i )
        {
            if ( !keepGoing.load( std::memory_order_relaxed ) )
                break;

            f( i, ctx_ );

            if ( ( ++myProcessed % reportProgressEvery ) == 0 )
            {
                if ( report )
                {
                    if ( !cb( float( myProcessed + s.processed.load( std::memory_order_relaxed ) ) / float( size ) ) )
                        keepGoing.store( false, std::memory_order_relaxed );
                }
                else
                {
                    s.processed.fetch_add( myProcessed, std::memory_order_relaxed );
                    myProcessed = 0;
                }
            }
        }
        const auto total = myProcessed + s.processed.fetch_add( myProcessed, std::memory_order_relaxed );
        if ( report && !cb( float( total ) / float( size ) ) )
            keepGoing.store( false, std::memory_order_relaxed );
    } );
    return keepGoing.load( std::memory_order_relaxed );
}

void startTbbWorkers()
{
    const int n = std::min( (int)tbb::global_control::active_value( tbb::global_control::max_allowed_parallelism ),
        tbb::this_task_arena::max_concurrency() );
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds( 1 );
    std::atomic<int> arrived{ 0 };
    tbb::parallel_for( tbb::blocked_range( 0, n, 1 ), [&] ( const tbb::blocked_range<int>& )
    {
        ++arrived;
        // sleeping lets the Emscripten main thread start the workers that the arrived ones request
        while ( arrived < n && std::chrono::steady_clock::now() < deadline )
            std::this_thread::sleep_for( std::chrono::milliseconds( 1 ) );
    }, tbb::static_partitioner() );
}

} // namespace MR
