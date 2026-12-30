# MCP tooling

Adding new MCP tools to MeshLib + the convention for what their outputs should look like.

## Handler shape

Copy the handler shape from a current tool in `MRSceneMcp.cpp` or `MRToolsMcp.cpp`. [docs/testing_mcp.md](../docs/testing_mcp.md) covers testing a tool with MCP Inspector.

## Rules

- Tool ids are `<area>_<lowerCamelCase>`: `scene_addObject`, `tools_action`, `viewer_shutdown`.
- Namespace `MR::Mcp` (not bare `MR`). Pulls in `Schema` / `Server` unqualified.
- Run the handler body through `runOnMainThread` (`MRViewer/MRMcpCommon.h`); do not call `CommandLoop` directly.
- Pass `ToolEffect::ReadOnly` or `ToolEffect::NonDestructive` to `addTool` if that holds for all arguments of the tool. The default is `Destructive`: clients may ask the user before each call.
- A handler returns `Expected<nlohmann::json>`; it reports an error by `return unexpected( "message" )`. Do not throw: there are no exceptions in the browser, any of them kills the page. `MR_TRY_ASSIGN` and `MR_RETURN_IF_UNEXPECTED` work in handlers. `runOnMainThread` returns what its function does if that is an `Expected<T>`; check the result in any case, it also reports a busy main thread.
- The arguments are checked against the input schema before the handler is called, so make the schema strict: `String( allowedValues )`, `Array( elem, minSize, maxSize )`. Then `args.at( "x" ).get<T>()` cannot fail for a required member. An optional member needs `args.contains( "x" )` or `args.value( "x", default )` first, also if the description says that it is required with some values of the others. The schema does not express ranges of numbers, check them in the handler.
- Never block in a handler: in the browser it runs on the only thread that draws frames. A tool that has to wait takes `onDone` as its second argument and returns `Expected<void>`: an error, or nothing if it has called `onDone` or will call it later. If the work itself reports that it is done (`onEnd` of `Viewport::animateCamera`, `ProgressBar::callWhenIdle`), the tool ends with `return finishByCallback( start, std::move( onDone ), getResult )`; otherwise with a function from the next point. Do not poll in the browser. On desktop these functions block, in the browser they return at once, and the main loop finishes the tool later: capture by value everything that it needs then.
- A tool that sends input ends with `return callAfterInput( std::move( onDone ), getResult )`, where `getResult` reads the state and makes the result once the UI has processed the input. A scene mutation that cannot start a long action ends with `return finishAfterFrames( result, std::move( onDone ) )`. Do not call `skipFramesAfterInput` directly.
- Domain-object IDs = raw `Object*` cast to `uint64_t`. Same integer appears as the `##<id>` suffix in ImGui labels, so it works across `scene_*` and `ui_*`. Resolve and print them with `resolveId` and `idOf` from `MRMcpCommon.h`; do not write a file-local copy.
- Mutations push `AppendHistory<T>(_t("desc"), obj, ...)` *before* the mutation. Multi-field calls wrap in `SCOPED_HISTORY(_t("outer desc"))` for atomic Ctrl+Z. **History descriptions always use `_t(...)`** — see [i18n](i18n.md). Action types: `ChangeNameAction`, `ChangeObjectVisibilityAction`, `ChangeObjectSelectedAction`, `ChangeXfAction`, `ChangeSceneAction(Type::AddObject | Type::RemoveObject)`.
- Listings filter to `ObjectSelectivityType::Selectable`, not `Any` (`Any` includes ancillary labels/gizmos).
- Schema field names use `lowerCamelCase` (`parentId`, `rootId`, `filePath`, `bytes`).
- Place new `*Mcp.cpp` under the `MCP` filter in `MRViewer.vcxproj.filters` — see [hand-maintained vcxproj rule](meshlib-conventions.md#build-files).
- A tool that fires a plugin action outside `UI::TestEngine::createButton` calls `UI::TestEngine::markFrameTriggered()` first (as `tools_action` does). Without it, test-engine hooks such as staged file-dialog paths don't fire.
- Output schemas: fastmcpp wraps a non-object schema as `{"result": …}`, so such a tool returns `{"result": data}`. An `Object` schema passes through unchanged, so return the bare object; a manual wrap breaks strict clients.
- Tools registered from a DLL that can be unloaded (`-unloadPluginsAtEnd` in CI smoke tests) need `Server::shutdown()` before the unload; otherwise the server's destructor calls into unmapped code.
- Input and screenshot tools need a window with OpenGL and fail under `-noWindow`; check with `requireOpenGL` like the existing ones.

## Server

- HTTP+SSE on loopback, no auth. Settings `mcp.enableByDefault` and `mcp.port` (default 7887, `source/MRViewer/MRMcpSettings.cpp`); `-mcpPort <N>` forces a start on port N.
- `MRMCPGateway` is a stdio MCP entry that proxies to a running viewer (launching one with `-mcpPort` when needed) and primes a tool-schema cache.

## Emscripten

The tools exist there too, without the server: the application calls them by `Server::startTool`. So a new tool is available to all of them with no extra code.

- A tool that makes no sense in a browser page (e.g. `viewer_shutdown`) is excluded by `#ifndef __EMSCRIPTEN__`.
- `test_ui_wasm/embed.spec.ts` of the application calls every tool with arguments generated from its schema, which finds a handler that can still throw.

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
