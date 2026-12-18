# MeshLib conventions

Code conventions specific to MeshLib — build files, CI-only failures, API shape, UI, i18n, scene graph, MRMesh concurrency, tests.

## Build files

- `.vcxproj` and `.vcxproj.filters` are **hand-maintained** (no `file(GLOB)`). For every source add/move/delete in `source/<Subproject>/`, update CMakeLists.txt **and** the matching `<Subproject>.vcxproj` (`<ClCompile>` / `<ClInclude>`) **and** the matching `.filters` (`<Filter>Source Files\…</Filter>`). Some subprojects don't have a `.filters` file (e.g. `MRIOExtras`) — verify with `Glob **/<Subproject>.vcxproj*`.
- A file missing from its `.vcxproj` fails the `vcxproj-missing-files` pre-commit hook (`scripts/check_vcxproj.py`) inside the CI `config` job, so every platform build is skipped. It reads like a generic config failure; check this first when `config` fails right after adding files.
- Organize a subproject's sources with `.vcxproj.filters` **virtual folders**, not physical subfolders on disk. MSBuild parallelizes compilation per directory, so spreading one subproject's `.cpp`s across physical folders serializes their builds — keep the files in the flat source dir and group them via `<Filter>` entries instead.
- libzip features added after ~1.7 must be `#if (defined(LIBZIP_VERSION_MINOR) && LIBZIP_VERSION_MINOR >= N)` gated. Ubuntu CI links system libzip (≈1.7), not the bundled 1.11. Existing template lives in `source/MRMesh/MRZip.cpp`. When the feature is genuinely optional, drop it instead of gating.
- A new direct third-party dependency gets an entry in `doxygen/general_pages/ThirdpartyList.md`. Transitive dependencies aren't listed.

## CI-only failures

A local MSVC build through the `.vcxproj` files doesn't catch these:

- The CMake Windows build (`/Wall /WX`) silences only the warnings listed in `cmake/Modules/CompilerOptions.cmake`. A `.vcxproj` that silences more (`MRMcp` and `MRMCPGateway` add C4100) builds locally and fails in CI, e.g. on a parameter that one `#ifdef` branch leaves unused; cast it to `void` there.
- clang: a nested struct with default member initializers, stored in an `MR::Vector` member of its enclosing class, fails `resize` (`is_constructible` is false until the enclosing class is complete). Drop the initializers or define the struct outside the class.
- No `std::atomic_ref`: the macOS Homebrew (SDK libc++) and emscripten C-bindings jobs lack it. Own `std::atomic<T>` storage instead, e.g. `std::make_unique<std::atomic<T>[]>( n )`.
- GCC `-Werror=dangling-else`: brace `if` / `else` bodies that are gtest macros (`if ( x ) { EXPECT_EQ( a, b ); }`).
- A hand-written `extern "C"` declaration must keep a `bool` return as `bool`. MSVC Release leaves garbage in the upper bits when it is read as `int`.

## API shape

- No new overloads of public functions. The C bindings disambiguate overloads with type suffixes, so adding one renames the existing C function. Give the variant its own name (`decimateMesh` / `decimateObjectMeshData`).
- A defaulted trailing parameter still changes the C signature (C has no defaults). Grep `examples/c-examples` and `source/MRTestC2` for callers and mention it in the PR.
- Prefer an optional output (e.g. `FaceHashMap* new2Old`) over a whole new overload taking more data.
- New options are opt-in: the default path keeps its behavior.
- Algorithms don't log through `spdlog`; make the function behave correctly or report through its result.
- Keep one source of truth for an error: rewrap an existing `Expected`'s error instead of mirroring it in a string.
- Serialize enums by name: a switch over every enumerator with no `default` on write (a new value then fails to compile), string comparison on read.
- Use `MR::Vector<T>` (or `MR::Vector<T, Id>`) instead of `std::vector` in new code, including locals and scratch buffers. `Vector<double> v( 2 * n, -1 )` picks the iterator-pair constructor; write `Vector<double> v( size_t( 2 * n ), -1.0 )`.
- `HashMap` (phmap) iterates in a deterministic order for the same insertion sequence; don't sort just to make results reproducible.

## UI (ImGui)

- Use `MR::UI::button(label, active, size)`, `UI::inputTextCenteredReadOnly`, `UI::readOnlyValue<E>(...)` for non-interactive states. **Don't** wrap stock widgets in `ImGui::BeginDisabled / EndDisabled` — that diverges visually from the codebase's standard greyed-out style (`MRUIStyle.h`).
- Inside a plugin's `drawDialog`, derive widget widths from `ImGui::GetContentRegionAvail().x`, not the `menuWidth` passed to `ImGuiBeginWindow_`. `menuWidth` ignores window padding, so widths derived from it overrun the content area.
- Open **modal** popups with `ImGui::EnqueuePopup` (`MRViewer/ImGuiHelpers.h`), not `ImGui::OpenPopup`: opening a popup closes the one open at the same level, so modals requested together used to close each other (the progress bar included). A modal requested while another one is open waits for it; inside an open popup it opens nested at once. The progress bar is the exception (`ImGui::OpenTopPriorityPopup`): it opens as soon as an operation is ordered, and the modal it closes opens again first after it. Don't treat `!IsPopupOpen` after the request as "closed by the user", the modal may be waiting or interrupted: keep requesting it every frame while needed instead. Context menus, combos and dropdowns keep `OpenPopup`.
- Ribbon tools (`StatePlugin`s) can't self-register inside MRViewer: constructing one builds the Viewer singleton during MRViewer's static init. Put tools in MRCommonPlugins and keep only exported infrastructure (registries, helpers) in MRViewer.

## Localization

See [i18n](i18n.md) — markers (`_t` / `_tr` / `f_tr`), history scoping, ImGui safety, and discipline for editing `.po` / `.pot` catalogs.

## Strings and paths

- On Windows, `std::filesystem::path::string()` and `path( std::string )` convert through the system codepage and mangle non-ASCII names. Use `pathFromUtf8` and `utf8string` from `MRMesh/MRStringConvert.h`.
- The CRT's `argv` is in the system codepage too; mirror `MR::ConvertArgv` (`MRViewer/MRConsoleWindows.cpp`) at a new process entry point.

## Scene graph

- Edits to **inheritable** properties (xf, visibility, anything with `worldXf()` / `get*Cascaded`) iterate `SceneCache::getAllTopmostObjects<T, S>()`, **not** `getAllObjectsInTree`. On a parent+child selection, the full set cascades the change twice through the parent.
- Leaf-only / non-cascading properties (color, name, per-object flags) — `getAllObjects` is fine.
- New scene-graph queries belong in `SceneCache` (`source/MRViewer/MRSceneCache.h`) as a sibling `Holder<T, S>` + static template, **not** local helpers. The cache keys on `typeid(Holder<...>)`, clears at frame start, and is reusable across panels.
- Use the non-`const` `ObjectType` template parameter when the caller writes back; reserve `const Object` for read paths like ribbon `isAvailable` checks.

## Parallelism (MRMesh)

- For "stop on first error" without a `ProgressCallback`, prefer `tbb::task_group_context::cancel_group_execution()`. (`task_group_context` and `ParallelFor`'s `ProgressCallback` are mutually exclusive in this codebase.)
- When a `ProgressCallback` is needed, fall back to `atomic<bool> hadError` + `string firstError` + `compare_exchange_strong`. Write entries directly into `vector<T>`, **not** `vector<Expected<T>>` — avoids the per-slot `Expected` header and the post-loop extraction pass. Unwritten slots stay default-constructed and are never read because the `hadError` check before hand-off guarantees that.
- When an outer `ParallelFor` hands each thread an `enumerable_thread_specific` state and its body calls something that runs another `ParallelFor`, wrap the body in `tbb::this_task_arena::isolate( [&]{ … } )`. Otherwise the waiting thread can steal a sibling outer iteration and clobber its own state (see `MRMeshFillHole.cpp`).

## Tests and mesh edits

- `Mesh::splitEdge` / `splitFace` / `topology.flipEdge` don't invalidate caches. Call `mesh.invalidateCaches()` right before such edits, after the early returns that change nothing and the queries that use the caches, so the old trees are freed before the edit allocates. `MR_WRITER` invalidates only at scope exit and is deprecated. A stale AABB tree asserts in Debug and is silently used in Release.
- `for ( auto x : f().value() )` iterates a destroyed temporary before C++23; store the result first.
- A NaN cost makes decimation nondeterministic (heap order then depends on thread scheduling). Guard divisions in geometric helpers and repeat tests (`--gtest_repeat`) to catch it.

## Docs (Doxygen)

- Doxygen strips the `%` before an identifier even inside inline code spans. Write `` `%%TEMP%\MeshLib` `` (`\%` keeps the backslash). Fenced code blocks are unaffected.

## See also

- [i18n](i18n.md) — the `_t` / `_tr` rule referenced above, with the full set of localization conventions
- [mcp-tooling](mcp-tooling.md) — handlers store history descriptions via `_t(...)` per the localization rule
- [cpp-style](cpp-style.md) — the C++ aesthetic these conventions reflect
