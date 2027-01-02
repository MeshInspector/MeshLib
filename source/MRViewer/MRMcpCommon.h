#pragma once
#ifndef MESHLIB_NO_MCP

#include "exports.h"
#include "MRMcp/MRMcp.h"
#include "MRMesh/MRExpected.h"

#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <type_traits>

namespace MR
{

class Object;
struct Color;

namespace Mcp
{

// Pointer -> id (as a JSON number). Matches the `##<id>` suffix in ImGui labels for the same object.
uint64_t idOf( const Object* obj );

// Resolve a raw-pointer id (as returned by scene_listObjectTree) to a shared_ptr<Object>, verifying
// the object is still reachable from SceneRoot. Defends against stale ids into freed memory.
Expected<std::shared_ptr<Object>> resolveId( uint64_t id );

// The schema of a color argument for `parseColor`
Schema::Array colorSchema();

// Color from `[r, g, b]` or `[r, g, b, a]` floats in [0, 1], already checked against `colorSchema`
Color parseColor( const nlohmann::json& j );

// How long a tool waits for the main thread, e.g. while it runs a long action,
// so that the agent gets an explanation instead of a timeout in its MCP client
inline constexpr std::chrono::seconds cMainThreadTimeout{ 20 };

// The error message for a main thread that did not respond within `cMainThreadTimeout`
MRVIEWER_API std::string busyError( std::string_view what );

// Runs `func` on the main thread and waits for it; returns `busyError` if the main thread does not start `func` in time, or an error if it never will
[[nodiscard]] MRVIEWER_API Expected<void> runOnMainThread( const std::function<void()>& func );

// Same for a function returning `Expected<T>`: returns its result
template <typename F>
    requires ( !std::is_void_v<std::invoke_result_t<F&>> )
[[nodiscard]] std::invoke_result_t<F&> runOnMainThread( F&& func )
{
    std::invoke_result_t<F&> out;
    MR_RETURN_IF_UNEXPECTED( runOnMainThread( [&] { out = func(); } ) )
    return out;
}

#ifdef __EMSCRIPTEN__
void callLater( std::function<void()> func, std::chrono::microseconds delay );
#endif

// The functions below end a tool that has to wait. They block until `onDone` is called, except in the browser: there tools run on the main thread,
// which must not be blocked, so they return at once, and the main thread calls `onDone` later

// Once the UI has processed the input, passes to `onDone` what `getResult` returns on the main thread (`{}` without `getResult`),
// or `{busy: <message for the agent>}` if the main thread is busy longer than `cMainThreadTimeout`, likely with the action the input started.
// Always calls `onDone`, also with an error, and returns no error
Expected<void> callAfterInput( OnToolDone onDone, std::function<Expected<nlohmann::json>()> getResult = {} );

// Passes `res` to `onDone` once the UI has processed the changes; for a tool that cannot start a long action: if the main thread is busy, the next call reports it
Expected<void> finishAfterFrames( nlohmann::json res, OnToolDone onDone );

// Calls `start` on the main thread, which returns an error or makes sure that `done` is called there once, now or later;
// passes to `onDone` what `getResult` returns after that (`{}` without `getResult`), called on the thread of the tool, not on the main thread as in `callAfterInput`
Expected<void> finishByCallback( const std::function<Expected<void>( std::function<void()> done )>& start, OnToolDone onDone,
    std::function<Expected<nlohmann::json>()> getResult = {} );

} // namespace Mcp

} // namespace MR

#endif
