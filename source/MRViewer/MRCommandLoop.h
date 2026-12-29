#pragma once
#include "exports.h"
#include "MRMesh/MRExpected.h"
#include "MRMesh/MRQueue.h"
#include <atomic>
#include <chrono>
#include <functional>
#include <memory>
#include <optional>
#include <condition_variable>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>

namespace MR
{

// Additional command loop for external app control
class CommandLoop
{
public:
    using CommandFunc = std::function<void()>;

    // Specify execution in specific time of application start
    enum class StartPosition
    {
        AfterWindowInit,    // executes right after window is initialized
        AfterSplashAppear,  // executes after splash appeared
        AfterPluginInit,    // executes during splash, after plugins init)
        BeforeWindowAppear, // executes after splash is going to close, and just before main window is shown and have valid main window context
        AfterWindowAppear   // executes after window appeared to have valid opengl context
    };

    // This function setups main thread id, it should be called before any command
    MRVIEWER_API static void setMainThreadId( const std::thread::id& id );
    MRVIEWER_API static std::thread::id getMainThreadId();
    // Update state of command loop, only can rise
    MRVIEWER_API static void setState( StartPosition state );

    // Adds command to the end of command loop, can be performed from any thread
    // do not block, so be careful with lambda captures
    // note: state - specify execution in specific time of application start
    MRVIEWER_API static void appendCommand( CommandFunc func, StartPosition state = StartPosition::BeforeWindowAppear );

    // If caller thread is main - instantly run command, otherwise add command to the end of loop with
    // StartPosition state = StartPosition::AfterSplash and blocks caller thread until command is done
    // throws std::runtime_error if no loop can ever run the command: the queue is closed, it was never
    // started, or removeCommands dropped the command while the caller was waiting;
    // an exception thrown by func itself propagates to the caller as well;
    // call it only where an exception is already the error channel - python bindings - and not from other C++ code,
    // which must be exception-free: use appendCommand or tryRunCommandFromGUIThread there
    // if `startTimeout` is given and the main thread does not start the command within it (e.g. it is busy
    // with a long computation), the command is dropped without being executed and StartTimeout is thrown;
    // a command that has started is always waited for
    MRVIEWER_API static void runCommandFromGUIThread( CommandFunc func, std::optional<std::chrono::milliseconds> startTimeout = {} );

    // thrown by runCommandFromGUIThread if the main thread did not start the command within `startTimeout`
    struct StartTimeout : std::runtime_error
    {
        using std::runtime_error::runtime_error;
    };

    // same as runCommandFromGUIThread, but returns an error if no loop can ever run the command,
    // and false if the command was dropped because of `startTimeout`, otherwise true;
    // only an exception thrown by func itself propagates to the caller
    MRVIEWER_API static Expected<bool> tryRunCommandFromGUIThread( CommandFunc func, std::optional<std::chrono::milliseconds> startTimeout = {} );

    // Executes all commands whose start position is reached, including the ones appended meanwhile
    MRVIEWER_API static void processCommands();

    // when the main thread last looked for commands to execute in `processCommands`;
    // while a command waits, the main thread has been busy since then
    MRVIEWER_API static std::chrono::steady_clock::time_point lastProcessTime();

    // Return true if loop is empty
    MRVIEWER_API static bool empty();

    // Clears the queue without executing the commands
    // if closeLoop is true, does not accept any new commands;
    // closeReason, if given, is added to the error that the blocked and the later callers of runCommandFromGUIThread get,
    // until the loop is reopened with closeLoop = false
    MRVIEWER_API static void removeCommands( bool closeLoop, std::string closeReason = {} );

private:
    CommandLoop() = default;
    ~CommandLoop();

    static CommandLoop& instance_();

    // returns an error, rather than throwing or blocking forever, if no loop can ever run a blocking
    // command: the queue is closed, it was never started, or removeCommands dropped the command;
    // returns false if the command did not start within `startTimeout` and was dropped, otherwise true
    static Expected<bool> addCommand_( CommandFunc func, bool blockThread, StartPosition state,
        std::optional<std::chrono::milliseconds> startTimeout = {} );

    // appends `closeReason_`, if any, to the error; call it with `mutex_` locked
    std::string withCloseReason_( std::string error ) const;

    struct Command
    {
        CommandFunc func;
        StartPosition state{ StartPosition::BeforeWindowAppear };
        std::condition_variable callerThreadCV;
        std::thread::id threadId;
        // set under CommandLoop::mutex_ just before func() is invoked; tells a blocked caller
        // that the main thread is executing its command rather than not having reached it yet
        bool started{ false };
        // set under CommandLoop::mutex_ once the command was executed or dropped;
        // the predicate a blocked caller waits on, see addCommand_
        bool done{ false };
        // set under CommandLoop::mutex_ in `removeCommands` or on a start timeout: `done`, but never executed
        bool dropped{ false };
    };

    StartPosition state_{ StartPosition::AfterWindowInit };

    // if set then cannot accept new commands
    bool queueClosed_{ false }; // marked true in `removeCommands`
    std::string closeReason_; // why the queue was closed, if known
    std::atomic<std::thread::id> mainThreadId_; // not guarded by `mutex_`: read inside viewer event callbacks
    Queue<std::shared_ptr<Command>> commands_;
    std::chrono::steady_clock::time_point lastProcessTime_;
    std::mutex mutex_;
};

// Push a handful of empty commands onto the main thread so the Viewer advances a few frames,
// ensuring any UI state touched by a recent input (click, write, transform) is reflected before
// the caller's next observation.
// throws like runCommandFromGUIThread, so it has the same callers-only-from-python restriction
MRVIEWER_API void skipFramesAfterInput();

}