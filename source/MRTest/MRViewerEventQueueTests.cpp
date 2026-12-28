#include <MRViewer/MRViewerEventQueue.h>
#include <gtest/gtest.h>
#include <string>
#include <vector>

namespace MR
{

TEST( MRViewer, EventQueueAddSkipableFromCallback )
{
    ViewerEventQueue q;
    std::vector<std::string> log;
    q.emplace( "first", [&]
    {
        // the running event is also the last skipable one, and it must not be replaced
        q.emplace( "second", [&] { log.push_back( "second" ); }, true );
        log.push_back( "first" );
    }, true );
    q.execute();
    EXPECT_EQ( log, ( std::vector<std::string>{ "first", "second" } ) );
    EXPECT_TRUE( q.empty() );
}

TEST( MRViewer, EventQueuePopByNameFromCallback )
{
    ViewerEventQueue q;
    std::vector<std::string> log;
    q.emplace( "a", [&]
    {
        q.popByName( "a" );
        log.push_back( "a1" );
    } );
    q.emplace( "a", [&] { log.push_back( "a2" ); } );
    q.emplace( "b", [&] { log.push_back( "b" ); } );
    q.emplace( "a", [&] { log.push_back( "a3" ); } );
    q.execute();
    // only the events with the given name at the beginning of the queue are removed
    EXPECT_EQ( log, ( std::vector<std::string>{ "a1", "b", "a3" } ) );
    EXPECT_TRUE( q.empty() );
}

TEST( MRViewer, EventQueueAddManyFromCallback )
{
    ViewerEventQueue q;
    std::vector<int> log;
    q.emplace( "first", [&q, &log, tag = std::string( 100, 'a' )]
    {
        // enough events to reallocate the memory of the queue several times
        for ( int i = 1; i <= 100; ++i )
            q.emplace( "added", [&log, i] { log.push_back( i ); } );
        // the captured data of the running event are still valid
        EXPECT_EQ( tag, std::string( 100, 'a' ) );
        log.push_back( 0 );
    } );
    q.emplace( "last", [&] { log.push_back( -1 ); } );
    q.execute();

    std::vector<int> expected{ 0, -1 };
    for ( int i = 1; i <= 100; ++i )
        expected.push_back( i );
    EXPECT_EQ( log, expected );
    EXPECT_TRUE( q.empty() );
}

} // namespace MR
