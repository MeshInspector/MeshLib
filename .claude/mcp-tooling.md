# MCP tooling

Adding new MCP tools to MeshLib + the convention for what their outputs should look like.

## Handler shape

Adding a new MCP tool to MeshLib follows a fixed shape — see `MRSceneMcp.cpp` / `MRViewerMcp.cpp` as templates.

```cpp
#ifndef MESHLIB_NO_MCP
#include "MRMcp/MRMcp.h"
#include "MRMesh/MROnInit.h"
#include "MRViewer/MRCommandLoop.h"

namespace MR::Mcp
{

static nlohmann::json mcpFooBar( const nlohmann::json& args )
{
    MR::CommandLoop::runCommandFromGUIThread( [&]
    {
        // resolve ids, do work, populate result
        if ( bad ) throw std::runtime_error( "human-readable error" );
    } );
    skipFramesAfterInput();              // only after mutations
    return nlohmann::json::object( { /* ... */ } );
}

MR_ON_INIT{
    getDefaultServer().addTool( "foo.bar", "Foo bar", "desc...",
        Schema::Object{}.addMember( "id", Schema::Number{} ),
        Schema::Empty{}, mcpFooBar );
}

} // namespace MR::Mcp
#endif
```

## Rules

- Namespace `MR::Mcp` (not bare `MR`). Pulls in `Schema` / `Server` unqualified.
- Wrap **every** handler — read or write — in `CommandLoop::runCommandFromGUIThread` for ordering against UI mutations.
- Errors are thrown as `std::runtime_error` — that's how MCP reports failure (per `MRMcp.h`). Don't return `Expected<json>`.
- After mutations, call `skipFramesAfterInput()` so the next tool call sees post-render state.
- Domain-object IDs = raw `Object*` cast to `uint64_t`. Same integer appears as the `##<id>` suffix in ImGui labels, so it works across `scene_*` and `ui_*`. For `scene_*`, validate via a file-local `resolveId(uint64_t) -> Expected<shared_ptr<Object>>` that walks `SceneRoot::get()` with `getAllObjectsInTree<Object>(root, ObjectSelectivityType::Selectable)` and confirms reachability.
- Mutations push `AppendHistory<T>(_t("desc"), obj, ...)` *before* the mutation. Multi-field calls wrap in `SCOPED_HISTORY(_t("outer desc"))` for atomic Ctrl+Z. **History descriptions always use `_t(...)`** — see [i18n](i18n.md). Action types: `ChangeNameAction`, `ChangeObjectVisibilityAction`, `ChangeObjectSelectedAction`, `ChangeXfAction`, `ChangeSceneAction(Type::AddObject | Type::RemoveObject)`.
- Listings filter to `ObjectSelectivityType::Selectable`, not `Any` (`Any` includes ancillary labels/gizmos).
- Schema field names use `lowerCamelCase` (`parentId`, `rootId`, `filePath`, `bytes`).
- Place new `*Mcp.cpp` under the `MCP` filter in `MRViewer.vcxproj.filters` — see [hand-maintained vcxproj rule](meshlib-conventions.md#build-files).
- A tool that fires a plugin action outside `UI::TestEngine::createButton` calls `UI::TestEngine::markFrameTriggered()` first (as `tools.action` does). Without it, test-engine hooks such as staged file-dialog paths don't fire.
- Output schemas: fastmcpp wraps a non-object schema as `{"result": …}`, so such a tool returns `{"result": data}`. An `Object` schema passes through unchanged, so return the bare object; a manual wrap breaks strict clients.
- Tools registered from a DLL that can be unloaded (`-unloadPluginsAtEnd` in CI smoke tests) need `Server::shutdown()` before the unload; otherwise the server's destructor calls into unmapped code.
- Input and screenshot tools need a window with OpenGL and throw under `-noWindow`; check with `requireOpenGL` like the existing ones.

## Server

- HTTP+SSE on loopback, no auth. Settings `mcp.enableByDefault` and `mcp.port` (default 7887, `source/MRViewer/MRMcpSettings.cpp`); `-mcpPort <N>` forces a start on port N.
- `MRMCPGateway` is a stdio MCP entry that proxies to a running viewer (launching one with `-mcpPort` when needed) and primes a tool-schema cache.

## LLM-facing output

Collapse structured state into one human-readable status string when the consumer is an LLM/agent. Prefer

```json
{ "name": "...", "type": "button", "status": "available" }
{ "name": "...", "type": "button", "status": "disabled: Select exactly one Object" }
{ "name": "...", "type": "button", "status": "disabled: blocked by modal 'New scene'" }
```

over `{ disabled: bool, blocked: bool, disabledReason: "...", blockingModal: "..." }`. Internal C++ types stay rich; collapse happens at the MCP boundary. Same shape for typed errors: `"pressButton <path>: <status>"`.

## See also

- [i18n](i18n.md) — `_t(...)` history-description rule and the full set of localization conventions
- [meshlib-conventions](meshlib-conventions.md) — hand-maintained `.vcxproj` filter
- [cpp-style](cpp-style.md) — the cleaner-route / fold-into-existing-channel preference that this output convention applies
