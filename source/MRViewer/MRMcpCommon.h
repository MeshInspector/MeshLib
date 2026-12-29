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

// `skipFramesAfterInput`, then `after` on the main thread, limited to `cMainThreadTimeout` in total;
// returns the error of `after` or of a closed command loop, or a message for the agent if the main thread is still busy, likely with the action the input started
// (then `after` did not run); a tool whose input cannot start a long action may ignore this message, the next call reports it
[[nodiscard]] Expected<std::string> waitFramesAfterInput( const std::function<Expected<void>()>& after = {} );

// The result of a tool that sends an input: `{}`, or `{busy: <message>}` from `waitFramesAfterInput`
Expected<nlohmann::json> inputResult( Expected<std::string> busy );

} // namespace Mcp

} // namespace MR

#endif
