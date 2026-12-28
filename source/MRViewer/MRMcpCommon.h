#pragma once
#ifndef MESHLIB_NO_MCP

#include "exports.h"
#include "MRMcp/MRMcp.h"
#include "MRMesh/MRExpected.h"

#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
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

// Calls `step` now, and then every `period` until it returns false. Blocks until then, except in the browser:
// there tools run on the main thread, which must not be blocked, so this returns after the first call, and the others happen later
void callRepeatedly( std::function<bool()> step, std::chrono::microseconds period );

// Waits as `skipFramesAfterInput`, then calls `after` on the main thread, limited to `cMainThreadTimeout` in total; `next` is called at the end in any case.
// `busy` is a message for the agent if the main thread is still busy, likely with the action the input started, otherwise empty;
// or the error of a closed command loop. If it is an error or not empty, `after` did not run. Blocks as `callRepeatedly`
void waitFramesAfterInput( std::function<void( Expected<std::string> busy )> next, std::function<void()> after = {} );

// The result of a tool that sends an input: `{}`, or `{busy: <message>}` from `waitFramesAfterInput`
Expected<nlohmann::json> inputResult( Expected<std::string> busy );

// The functions below end a tool that has to wait, they return no errors but pass them to `onDone`:

// Passes to `onDone` what `after` returns once the UI has processed the input, or `{busy: <message>}`, see `waitFramesAfterInput`
Expected<void> finishAfterInput( std::function<Expected<nlohmann::json>()> after, OnToolDone onDone );

// Passes `res` to `onDone` once the UI has processed the changes; for a tool that cannot start a long action: if the main thread is busy, the next call reports it
Expected<void> finishAfterFrames( nlohmann::json res, OnToolDone onDone );

// Calls `poll` every `period` until it returns a result or an error for `onDone`, and not `nullopt`
Expected<void> finishByPolling( std::function<Expected<std::optional<nlohmann::json>>()> poll, OnToolDone onDone,
    std::chrono::microseconds period = std::chrono::milliseconds( 5 ) );

} // namespace Mcp

} // namespace MR

#endif
