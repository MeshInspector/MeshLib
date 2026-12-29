#ifndef __EMSCRIPTEN__ // needs threads
#include <MRViewer/MRCommandLoop.h>
#include <gtest/gtest.h>
#include <chrono>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>

namespace MR
{

TEST( MRViewer, CommandLoopThrowingCommand )
{
    // become the thread that the caller below waits for
    const auto mainThreadId = CommandLoop::getMainThreadId();
    CommandLoop::setMainThreadId( std::this_thread::get_id() );
    CommandLoop::setState( CommandLoop::StartPosition::BeforeWindowAppear );

    // the command of a waiting caller is executed, and then another one throws
    bool executed = false;
    std::thread waiting( [&executed] { CommandLoop::runCommandFromGUIThread( [&executed] { executed = true; } ); } );
    while ( CommandLoop::empty() )
        std::this_thread::yield();
    CommandLoop::appendCommand( [] { throw std::runtime_error( "test" ); } );
    EXPECT_THROW( CommandLoop::processCommands(), std::runtime_error );
    waiting.join(); // hangs if the caller was not notified
    EXPECT_TRUE( executed );

    CommandLoop::setMainThreadId( mainThreadId );
}

TEST( MRViewer, CommandLoopCloseReason )
{
    // become the thread that the callers below wait for
    const auto mainThreadId = CommandLoop::getMainThreadId();
    CommandLoop::setMainThreadId( std::this_thread::get_id() );

    auto call = [] ( std::string& error )
    {
        try
        {
            CommandLoop::runCommandFromGUIThread( [] {} );
        }
        catch ( const std::runtime_error& e )
        {
            error = e.what();
        }
    };

    std::string waitingError;
    std::thread waiting( call, std::ref( waitingError ) );
    while ( CommandLoop::empty() )
        std::this_thread::yield();
    CommandLoop::removeCommands( true, "test reason" );
    waiting.join();
    EXPECT_NE( waitingError.find( "stopped before the command was executed: test reason" ), std::string::npos ) << waitingError;

    // the shutdown closes the loop once more and gives no reason
    CommandLoop::removeCommands( true );
    std::string lateError;
    std::thread( call, std::ref( lateError ) ).join();
    EXPECT_NE( lateError.find( "is stopped, cannot run the command: test reason" ), std::string::npos ) << lateError;

    // a reopened loop forgets the reason
    CommandLoop::removeCommands( false );
    CommandLoop::removeCommands( true );
    lateError.clear();
    std::thread( call, std::ref( lateError ) ).join();
    EXPECT_EQ( lateError, "Viewer command loop is stopped, cannot run the command" );

    CommandLoop::removeCommands( false );
    CommandLoop::setMainThreadId( mainThreadId );
}

TEST( MRViewer, CommandLoopTryRun )
{
    // become the thread that the callers below wait for
    const auto mainThreadId = CommandLoop::getMainThreadId();
    CommandLoop::setMainThreadId( std::this_thread::get_id() );

    bool executed = false;
    Expected<bool> res;
    auto call = [&] ( std::optional<std::chrono::milliseconds> startTimeout )
    {
        res = CommandLoop::tryRunCommandFromGUIThread( [&] { executed = true; }, startTimeout );
    };

    // this thread does not process commands in time
    std::thread( call, std::chrono::milliseconds( 10 ) ).join();
    ASSERT_TRUE( res ) << res.error();
    EXPECT_FALSE( *res );
    EXPECT_FALSE( executed );

    CommandLoop::removeCommands( false ); // the timed out command is still in the queue

    // the loop is closed while the caller waits, and before it calls
    std::thread waiting( call, std::nullopt );
    while ( CommandLoop::empty() )
        std::this_thread::yield();
    CommandLoop::removeCommands( true );
    waiting.join();
    ASSERT_FALSE( res );
    EXPECT_EQ( res.error(), "Viewer command loop stopped before the command was executed" );
    res = true;
    std::thread( call, std::nullopt ).join();
    ASSERT_FALSE( res );
    EXPECT_EQ( res.error(), "Viewer command loop is stopped, cannot run the command" );
    EXPECT_FALSE( executed );

    CommandLoop::removeCommands( false );
    CommandLoop::setMainThreadId( mainThreadId );
}

} // namespace MR
#endif
