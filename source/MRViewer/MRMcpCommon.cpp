#ifndef MESHLIB_NO_MCP

#include "MRMcpCommon.h"

#include "MRMesh/MRColor.h"
#include "MRMesh/MRObject.h"
#include "MRMesh/MRObjectsAccess.h"
#include "MRMesh/MRSceneRoot.h"
#include "MRPch/MRFmt.h"
#include "MRViewer/MRCommandLoop.h"
#include "MRViewer/MRViewer.h"

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#endif

#include <algorithm>
#include <thread>

namespace MR::Mcp
{

uint64_t idOf( const Object* obj )
{
    return static_cast<uint64_t>( reinterpret_cast<uintptr_t>( obj ) );
}

Expected<std::shared_ptr<Object>> resolveId( uint64_t id )
{
    auto* asPtr = reinterpret_cast<Object*>( static_cast<uintptr_t>( id ) );
    if ( !asPtr )
        return unexpected( "Object id 0 is not valid here." );

    for ( const auto& obj : getAllObjectsInTree<Object>( &SceneRoot::get(), ObjectSelectivityType::Selectable ) )
    {
        if ( obj.get() == asPtr )
            return obj;
    }
    return unexpected( fmt::format( "No object with id {}. Call scene_listObjectTree to enumerate.", id ) );
}

Schema::Array colorSchema()
{
    return { Schema::Number{}, 3, 4 };
}

Color parseColor( const nlohmann::json& j )
{
    const float r = j[0].get<float>();
    const float g = j[1].get<float>();
    const float b = j[2].get<float>();
    const float a = j.size() == 4 ? j[3].get<float>() : 1.0f;
    return Color{ r, g, b, a }; // the float ctor clamps to [0, 1]
}

std::string busyError( std::string_view what )
{
    return fmt::format( "{}. If MeshInspector is still running an action started by an earlier call, "
        "wait with `ui_progressStatus {{waitSeconds: 20}}` until `busy` is false, then retry.", what );
}

Expected<void> runOnMainThread( const std::function<void()>& func )
{
    MR_TRY_ASSIGN( started, CommandLoop::tryRunCommandFromGUIThread( func, cMainThreadTimeout ) );
    if ( !started )
        return unexpected( busyError( fmt::format( "The main thread is busy: it did not start the command within {} seconds", cMainThreadTimeout.count() ) ) );
    return {};
}

void callRepeatedly( std::function<bool()> step, std::chrono::microseconds period )
{
#ifdef __EMSCRIPTEN__
    if ( !step() )
        return;
    struct Pending
    {
        std::function<bool()> step;
        std::chrono::microseconds period;
    };
    const int periodMs = int( std::chrono::ceil<std::chrono::milliseconds>( period ).count() );
    emscripten_async_call( [] ( void* arg )
    {
        std::unique_ptr<Pending> pending( static_cast<Pending*>( arg ) );
        callRepeatedly( std::move( pending->step ), pending->period );
    }, new Pending{ std::move( step ), period }, periodMs );
#else
    while ( step() )
        std::this_thread::sleep_for( period );
#endif
}

static std::string busyAfterInput()
{
    return fmt::format( "The input was delivered, but MeshInspector's main thread is still busy after {} seconds, "
        "probably with the action the input started. Wait with `ui_progressStatus {{waitSeconds: 20}}` until `busy` is false "
        "before the next call.",
        cMainThreadTimeout.count() );
}

void waitFramesAfterInput( std::function<void( Expected<std::string> busy )> next, std::function<void()> after )
{
    const int iterations = getViewerInstance().forceRedrawMinimumIncrementAfterEvents;
    const auto deadline = std::chrono::steady_clock::now() + cMainThreadTimeout;
#ifdef __EMSCRIPTEN__
    // each iteration of the main loop runs only after the tool returns to the browser
    callRepeatedly( [=, left = iterations, done = std::shared_ptr<bool>{}] () mutable
    {
        if ( done && !*done )
        {
            if ( std::chrono::steady_clock::now() <= deadline )
                return true;
            next( busyAfterInput() );
            return false;
        }
        if ( left-- > 0 )
        {
            done = std::make_shared<bool>( false );
            CommandLoop::appendCommand( [done] { *done = true; } );
            return true;
        }
        if ( after )
            after();
        next( std::string{} );
        return false;
    }, std::chrono::milliseconds( 5 ) );
#else
    auto run = [&] ( const std::function<void()>& func )
    {
        const auto left = std::chrono::duration_cast<std::chrono::milliseconds>( deadline - std::chrono::steady_clock::now() );
        return CommandLoop::tryRunCommandFromGUIThread( func, std::max( left, std::chrono::milliseconds( 0 ) ) );
    };
    Expected<bool> started = true;
    for ( int i = 0; started && *started && i < iterations; ++i )
        started = run( [] {} );
    if ( after && started && *started )
        started = run( after );
    if ( started )
        next( *started ? std::string{} : busyAfterInput() );
    else
        next( unexpected( std::move( started.error() ) ) );
#endif
}

Expected<nlohmann::json> inputResult( Expected<std::string> busy )
{
    MR_RETURN_IF_UNEXPECTED( busy )
    if ( busy->empty() )
        return nlohmann::json::object();
    return nlohmann::json::object( { { "busy", std::move( *busy ) } } );
}

Expected<void> finishAfterInput( std::function<Expected<nlohmann::json>()> after, OnToolDone onDone )
{
    auto res = std::make_shared<Expected<nlohmann::json>>();
    waitFramesAfterInput( [res, onDone = std::move( onDone )] ( Expected<std::string> busy )
    {
        onDone( busy && busy->empty() ? std::move( *res ) : inputResult( std::move( busy ) ) );
    }, [res, after = std::move( after )] { *res = after(); } );
    return {};
}

Expected<void> finishAfterFrames( nlohmann::json res, OnToolDone onDone )
{
    waitFramesAfterInput( [res = std::move( res ), onDone = std::move( onDone )] ( const Expected<std::string>& busy )
    {
        if ( busy )
            onDone( res );
        else
            onDone( unexpected( busy.error() ) );
    } );
    return {};
}

Expected<void> finishByPolling( std::function<Expected<std::optional<nlohmann::json>>()> poll, OnToolDone onDone, std::chrono::microseconds period )
{
    callRepeatedly( [poll = std::move( poll ), onDone = std::move( onDone )]
    {
        auto res = poll();
        if ( !res )
            onDone( unexpected( std::move( res.error() ) ) );
        else if ( *res )
            onDone( std::move( **res ) );
        else
            return true;
        return false;
    }, period );
    return {};
}

} // namespace MR::Mcp

#endif
