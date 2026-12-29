#include "MRCommandLoop.h"
#include "MRViewer.h"
#include "MRMesh/MRFinally.h"
#include "MRPch/MRSpdlog.h"
#include <GLFW/glfw3.h>
#include <assert.h>
#include <algorithm>
#include <chrono>
#include <stdexcept>

namespace MR
{

CommandLoop::~CommandLoop()
{
    spdlog::debug( "CommandLoop::~CommandLoop(): queue size={}", commands_.size() );
    assert( commands_.empty() );
}

void CommandLoop::setMainThreadId( const std::thread::id& id )
{
    instance_().mainThreadId_ = id;
}

std::thread::id CommandLoop::getMainThreadId()
{
    return instance_().mainThreadId_;
}

void CommandLoop::setState( StartPosition state )
{
    auto& inst = instance_();
    std::unique_lock<std::mutex> lock( inst.mutex_ );
    if ( state < inst.state_ )
    {
        spdlog::warn( "Downgrade CommandLoop state is not possible" );
        return;
    }
    inst.state_ = state;
}

void CommandLoop::appendCommand( CommandFunc func, StartPosition pos )
{
    // a non-blocking command has no error channel: it is dropped silently on a closed queue, as before
    (void)addCommand_( func, false, pos );
}

void CommandLoop::runCommandFromGUIThread( CommandFunc func, std::optional<std::chrono::milliseconds> startTimeout )
{
    auto res = tryRunCommandFromGUIThread( std::move( func ), startTimeout );
    if ( !res )
        throw std::runtime_error( std::move( res.error() ) );
    if ( !*res )
        throw StartTimeout( fmt::format( "The main thread is busy: it did not start the command within {} seconds",
            std::chrono::duration_cast<std::chrono::duration<double>>( *startTimeout ).count() ) );
}

Expected<bool> CommandLoop::tryRunCommandFromGUIThread( CommandFunc func, std::optional<std::chrono::milliseconds> startTimeout )
{
    bool blockThread = instance_().mainThreadId_ != std::this_thread::get_id();
    if ( !blockThread )
    {
        func();
        return true;
    }

    // store an exception thrown by the command and rethrow it below: addCommand_ does not throw,
    // and this frame outlives the command, because the wait inside addCommand_ ends only once the
    // command was executed or dropped
    std::exception_ptr exception;
    auto res = addCommand_( [&func, &exception]
    {
        try
        {
            func();
        }
        catch ( ... )
        {
            exception = std::current_exception();
        }
    }, true, StartPosition::BeforeWindowAppear, startTimeout );
    if ( exception )
        std::rethrow_exception( exception );
    return res;
}

void CommandLoop::processCommands()
{
    auto& inst = instance_();
    using CmdPtr = std::shared_ptr<Command>;
    CmdPtr refCommand; // the first postponed command: once it comes round again, the whole queue was seen
    bool ranSinceRef = false; // a command run since then may have appended ready ones behind it
    std::vector<CmdPtr> commandsToNotifyAtTheEnd; // notify out of loop to be sure that next blocking cmd will be executed in the next frame
    MR_FINALLY // also if a command throws, otherwise these callers wait forever
    {
        if ( commandsToNotifyAtTheEnd.empty() )
            return;
        {
            std::unique_lock<std::mutex> lock( inst.mutex_ );
            for ( auto& cmdToNotify : commandsToNotifyAtTheEnd )
                cmdToNotify->done = true;
        }
        // notify with the mutex released, otherwise every woken caller at once blocks on re-acquiring it;
        // the shared_ptr-s here keep the commands, and so the condition variables, alive
        for ( auto& cmdToNotify : commandsToNotifyAtTheEnd )
            cmdToNotify->callerThreadCV.notify_one();
    };
    for ( ; ;)
    {
        std::unique_lock<std::mutex> lock( inst.mutex_ );
        inst.lastProcessTime_ = std::chrono::steady_clock::now();
        if ( inst.commands_.empty() )
            break;
        auto cmd = inst.commands_.front();
        if ( inst.state_ < cmd->state )
        {
            if ( refCommand == cmd )
            {
                if ( !ranSinceRef )
                    break;
                ranSinceRef = false; // go round once more
            }
            if ( !refCommand )
            {
                refCommand = cmd;
                ranSinceRef = false;
            }
            inst.commands_.push( cmd );
            inst.commands_.pop();
            continue;
        }
        inst.commands_.pop();
        if ( cmd->dropped ) // its caller gave up waiting for the start
            continue;
        cmd->started = true;
        lock.unlock();

        cmd->func();
        ranSinceRef = true;
        assert( inst.mainThreadId_ == std::this_thread::get_id() );
        if ( cmd->threadId != inst.mainThreadId_ )
            commandsToNotifyAtTheEnd.emplace_back( std::move( cmd ) );
    }
}

std::chrono::steady_clock::time_point CommandLoop::lastProcessTime()
{
    auto& inst = instance_();
    std::unique_lock<std::mutex> lock( inst.mutex_ );
    return inst.lastProcessTime_;
}

bool CommandLoop::empty()
{
    auto& inst = instance_();
    std::unique_lock<std::mutex> lock( inst.mutex_ );
    return inst.commands_.empty();
}

void CommandLoop::removeCommands( bool closeLoop, std::string closeReason )
{
    auto& inst = instance_();
    std::vector<std::shared_ptr<Command>> droppedCommands;
    {
        std::unique_lock<std::mutex> lock( inst.mutex_ );
        // a given reason stays until the loop is reopened: the shutdown that follows the cause gives none
        if ( !closeLoop )
            inst.closeReason_.clear();
        else if ( inst.closeReason_.empty() )
            inst.closeReason_ = std::move( closeReason );
        inst.queueClosed_ = closeLoop;
        while ( !inst.commands_.empty() )
        {
            auto cmd = std::move( inst.commands_.front() );
            inst.commands_.pop();
            cmd->done = true;
            cmd->dropped = true; // woken, but the command will never be executed
            droppedCommands.emplace_back( std::move( cmd ) );
        }
    }
    // notify and log with the mutex released, see processCommands
    for ( auto& cmd : droppedCommands )
        cmd->callerThreadCV.notify_one();
    spdlog::debug( "CommandLoop::removeCommands(): dropped {} command(s)", droppedCommands.size() );
}

CommandLoop& CommandLoop::instance_()
{
    static CommandLoop commadLoop_;
    return commadLoop_;
}

std::string CommandLoop::withCloseReason_( std::string error ) const
{
    if ( !closeReason_.empty() )
        error += ": " + closeReason_;
    return error;
}

Expected<bool> CommandLoop::addCommand_( CommandFunc func, bool blockThread, StartPosition state,
    std::optional<std::chrono::milliseconds> startTimeout )
{
    auto& inst = instance_();
    std::shared_ptr<Command> cmd = std::make_shared<Command>();
    cmd->state = state;
    cmd->func = func;
    cmd->threadId = std::this_thread::get_id();
    std::unique_lock<std::mutex> lock( inst.mutex_ );
    if ( inst.queueClosed_ )
    {
        spdlog::debug( "CommandLoop::addCommand_: cannot accept new command because it is closed" );
        // a non-blocking command is dropped as before; a blocking caller must not be told it ran
        if ( blockThread )
            return unexpected( inst.withCloseReason_( "Viewer command loop is stopped, cannot run the command" ) );
        return true;
    }
    // no `setMainThreadId` yet: nobody will ever call `processCommands`, so the wait below cannot end
    if ( blockThread && inst.mainThreadId_ == std::thread::id{} )
    {
        spdlog::debug( "CommandLoop::addCommand_: cannot block on a command loop that was never started" );
        return unexpected( std::string( "Viewer command loop is not running, cannot run the command" ) );
    }
    inst.commands_.push( cmd );

    // post with the mutex released: on Emscripten `postEmptyEvent` locks the viewer event queue,
    // which runs its callbacks under that lock, and a callback may call into CommandLoop
    lock.unlock();
    getViewerInstance().postEmptyEvent();
    if ( blockThread )
    {
        lock.lock();
        // wait on `done`, not on a bare notification: a spurious wakeup would otherwise return while
        // `exception` above - a local of this frame - is still captured by the not yet executed command
        // wait with a timeout: the event posted above can be lost or never woken on, and an untimed wait
        // turns that into an indefinite block with nothing in the log to attribute it to
        using namespace std::chrono;
        constexpr auto cMaxWarnStep = seconds( 300 );
        const auto startTime = steady_clock::now();
        auto warnStep = seconds( 5 );  // doubles up to cMaxWarnStep, not to flood the log
        auto nextWarn = startTime + warnStep;
        const auto startDeadline = startTimeout ? startTime + *startTimeout : steady_clock::time_point::max();
#ifdef __linux__
        // Re-post the wakeup only on Linux: there the event posted above can be genuinely lost, and
        // re-posting it is what gets the main thread out of glfwWaitEvents(). Elsewhere the event is
        // delivered reliably, so the main thread is busy or blocked for another reason and one more
        // event would change nothing.
        // Unlike the warning it is cheap and silent, so it runs at a flat and much shorter period,
        // making a lost event cost about a second instead of the first warning step.
        constexpr auto cRepostPeriod = seconds( 1 );
        auto nextRepost = startTime + cRepostPeriod;
#endif
        for ( ;; )
        {
            auto nextWake = nextWarn;
            if ( !cmd->started )
                nextWake = std::min( nextWake, startDeadline );
#ifdef __linux__
            if ( !cmd->started ) // no re-posts can help once the command is executing
                nextWake = std::min( nextWake, nextRepost );
#endif
            if ( cmd->callerThreadCV.wait_until( lock, nextWake, [&cmd] { return cmd->done; } ) )
                break;

            const auto now = steady_clock::now();
            const bool started = cmd->started; // read under the lock
            if ( !started && now >= startDeadline )
            {
                // still under the lock, so processCommands skips the command instead of starting it
                cmd->done = cmd->dropped = true;
                return false;
            }
            const bool warn = now >= nextWarn;
            if ( warn )
            {
                warnStep = std::min( warnStep * 2, cMaxWarnStep );
                nextWarn = now + warnStep;
            }
#ifdef __linux__
            // a command already inside func() is not waiting for an event, so re-posting cannot help it
            const bool repost = now >= nextRepost && !started;
            if ( now >= nextRepost )
                nextRepost = now + cRepostPeriod;
#endif
            // release the mutex for the body: neither sink I/O nor posting an event must hold up processCommands
            lock.unlock();
            if ( warn )
            {
                // separate calls, spdlog needs the format string to be a compile-time constant
                const auto waited = duration_cast<seconds>( now - startTime ).count();
                if ( started )
                    spdlog::warn( "CommandLoop::addCommand_: the main thread is still executing a queued command, {} seconds so far", waited );
                else
                    spdlog::warn( "CommandLoop::addCommand_: the main thread has not started a queued command in {} seconds", waited );
            }
#ifdef __linux__
            if ( repost )
                getViewerInstance().postEmptyEvent();
#endif
            lock.lock();
        }

        // `done` covers both outcomes, so tell them apart: a caller woken by `removeCommands`
        // must not return as if its command had run
        if ( cmd->dropped )
            return unexpected( inst.withCloseReason_( "Viewer command loop stopped before the command was executed" ) );
    }
    return true;
}

void skipFramesAfterInput()
{
    for ( int i = 0; i < getViewerInstance().forceRedrawMinimumIncrementAfterEvents; ++i )
        CommandLoop::runCommandFromGUIThread( [] {} );
}

}
