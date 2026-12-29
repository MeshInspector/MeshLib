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
#include <atomic>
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

#ifdef __EMSCRIPTEN__
void callLater( std::function<void()> func, std::chrono::microseconds delay )
{
    const int delayMs = int( std::chrono::ceil<std::chrono::milliseconds>( delay ).count() );
    emscripten_async_call( [] ( void* arg )
    {
        std::unique_ptr<std::function<void()>> func( static_cast<std::function<void()>*>( arg ) );
        ( *func )();
    }, new std::function<void()>( std::move( func ) ), delayMs );
}

// Calls `func` after `frames` iterations of the main loop
static void callAfterFrames( int frames, std::function<void()> func )
{
    if ( frames <= 0 )
        return func();
    // a command runs at the end of an iteration, and an event queued there runs in the next one, after its frame is drawn;
    // a command appended there would run in the same iteration
    CommandLoop::appendCommand( [frames, func = std::move( func )]
    {
        getViewerInstance().emplaceEvent( "mcp next frame", [frames, func] { callAfterFrames( frames - 1, func ); } );
    } );
}
#endif

static nlohmann::json emptyResult()
{
    return nlohmann::json::object();
}

Expected<void> callAfterInput( OnToolDone onDone, std::function<Expected<nlohmann::json>()> getResult )
{
    if ( !getResult )
        getResult = emptyResult;
    const int iterations = getViewerInstance().forceRedrawMinimumIncrementAfterEvents;
#ifdef __EMSCRIPTEN__
    callAfterFrames( iterations, [onDone = std::move( onDone ), getResult = std::move( getResult )] { onDone( getResult() ); } );
#else
    const auto deadline = std::chrono::steady_clock::now() + cMainThreadTimeout;
    Expected<nlohmann::json> res;
    Expected<bool> started = true;
    for ( int i = 0; started && *started && i <= iterations; ++i )
    {
        const auto left = std::chrono::duration_cast<std::chrono::milliseconds>( deadline - std::chrono::steady_clock::now() );
        started = CommandLoop::tryRunCommandFromGUIThread( [&, last = i == iterations] { if ( last ) res = getResult(); },
            std::max( left, std::chrono::milliseconds( 0 ) ) );
    }
    if ( !started )
        res = unexpected( std::move( started.error() ) );
    else if ( !*started )
        res = nlohmann::json::object( { { "busy", fmt::format( "The input was delivered, but MeshInspector's main thread is still busy after {} seconds, "
            "probably with the action the input started. Wait with `ui_progressStatus {{waitSeconds: 20}}` until `busy` is false "
            "before the next call.",
            cMainThreadTimeout.count() ) } } );
    onDone( std::move( res ) );
#endif
    return {};
}

Expected<void> finishAfterFrames( nlohmann::json res, OnToolDone onDone )
{
    return callAfterInput( [res = std::move( res ), onDone = std::move( onDone )] ( Expected<nlohmann::json> ready )
    {
        if ( ready )
            onDone( res );
        else
            onDone( std::move( ready ) );
    } );
}

Expected<void> finishByCallback( const std::function<Expected<void>( std::function<void()> done )>& start, OnToolDone onDone,
    std::function<Expected<nlohmann::json>()> getResult )
{
    if ( !getResult )
        getResult = emptyResult;
#ifdef __EMSCRIPTEN__
    return start( [onDone = std::move( onDone ), getResult = std::move( getResult )] { onDone( getResult() ); } );
#else
    auto done = std::make_shared<std::atomic<bool>>( false ); // outlives this call if the main thread is busy
    MR_RETURN_IF_UNEXPECTED( runOnMainThread( [&] { return start( [done] { *done = true; } ); } ) )
    const auto deadline = std::chrono::steady_clock::now() + cMainThreadTimeout;
    while ( !*done )
    {
        if ( std::chrono::steady_clock::now() > deadline )
            return unexpected( busyError( fmt::format( "The main thread did not finish the action within {} seconds", cMainThreadTimeout.count() ) ) );
        std::this_thread::sleep_for( std::chrono::milliseconds( 10 ) );
        MR_RETURN_IF_UNEXPECTED( runOnMainThread( [] {} ) ) // an error if the application quits
    }
    onDone( getResult() );
    return {};
#endif
}

} // namespace MR::Mcp

#endif
