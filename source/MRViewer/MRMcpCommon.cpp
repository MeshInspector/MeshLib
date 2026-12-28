#ifndef MESHLIB_NO_MCP

#include "MRMcpCommon.h"

#include "MRMesh/MRColor.h"
#include "MRMesh/MRObject.h"
#include "MRMesh/MRObjectsAccess.h"
#include "MRMesh/MRSceneRoot.h"
#include "MRPch/MRFmt.h"
#include "MRViewer/MRCommandLoop.h"
#include "MRViewer/MRViewer.h"

#include <algorithm>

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

ToolResult waitUntil( std::function<Expected<bool>()> ready, std::function<ToolResult()> next, std::chrono::microseconds period )
{
    auto res = ready();
    if ( !res )
        return unexpected( std::move( res.error() ) );
    if ( *res )
        return next();
    return { period, [ready = std::move( ready ), next = std::move( next ), period] { return waitUntil( ready, next, period ); } };
}

static std::string busyAfterInput()
{
    return fmt::format( "The input was delivered, but MeshInspector's main thread is still busy after {} seconds, "
        "probably with the action the input started. Wait with `ui_progressStatus {{waitSeconds: 20}}` until `busy` is false "
        "before the next call.",
        cMainThreadTimeout.count() );
}

#ifdef __EMSCRIPTEN__
// This is the main thread: each iteration of the main loop runs only after the tool returns to the browser.
static ToolResult waitMainLoop( int iterations, std::chrono::steady_clock::time_point deadline,
    std::function<ToolResult( std::string busy )> next, std::function<Expected<void>()> after )
{
    if ( iterations <= 0 )
    {
        if ( after )
            MR_RETURN_IF_UNEXPECTED( after() )
        return next( {} );
    }
    auto done = std::make_shared<bool>( false );
    CommandLoop::appendCommand( [done] { *done = true; } );
    return waitUntil( [done, deadline] { return *done || std::chrono::steady_clock::now() > deadline; }, [=]
    {
        return *done ? waitMainLoop( iterations - 1, deadline, next, after ) : next( busyAfterInput() );
    } );
}
#endif

ToolResult waitFramesAfterInput( std::function<ToolResult( std::string busy )> next, std::function<Expected<void>()> after )
{
    const int iterations = getViewerInstance().forceRedrawMinimumIncrementAfterEvents;
    const auto deadline = std::chrono::steady_clock::now() + cMainThreadTimeout;
#ifdef __EMSCRIPTEN__
    return waitMainLoop( iterations, deadline, std::move( next ), std::move( after ) );
#else
    auto run = [&] ( const std::function<void()>& func )
    {
        const auto left = std::chrono::duration_cast<std::chrono::milliseconds>( deadline - std::chrono::steady_clock::now() );
        return CommandLoop::tryRunCommandFromGUIThread( func, std::max( left, std::chrono::milliseconds( 0 ) ) );
    };
    Expected<bool> started = true;
    for ( int i = 0; started && *started && i < iterations; ++i )
        started = run( [] {} );
    Expected<void> afterRes;
    if ( after && started && *started )
        started = run( [&] { afterRes = after(); } );
    MR_RETURN_IF_UNEXPECTED( started )
    if ( !*started )
        return next( busyAfterInput() );
    MR_RETURN_IF_UNEXPECTED( afterRes )
    return next( {} );
#endif
}

nlohmann::json inputResult( std::string busy, nlohmann::json res )
{
    if ( !busy.empty() )
        return nlohmann::json::object( { { "busy", std::move( busy ) } } );
    return res;
}

} // namespace MR::Mcp

#endif
