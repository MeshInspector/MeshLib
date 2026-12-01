# C++ code style

Review-time and design-time conventions for C++ across MeshLib and MeshInspector.

## Trim the noise

- Reuse existing library constants instead of redefining (`MAX_WBITS`, `MAX_MEM_LEVEL`, etc.).
- An `enum` whose values *are* the integer argument to a C API beats a switch + helper.
- Don't `reinterpret_cast` / `const_cast` when an already-typed value is at hand.
- Inline one-shot null/bool checks: `if (params.stats)` beats `const bool collectStats = params.stats != nullptr;`.
- Express a condition once — code or doc, not both. Comments paraphrasing the next statement go.
- `size_t` for in-memory byte counts (matches `std::istream::gcount`, string sizes, stream positions).
- Two or more trailing optional parameters → collapse into a `Params` / `Attributes` struct with designated-init call sites.

## Naming and docs

- Name types for their semantic role. `Stats` beats `Properties` beats `Result` for `{ crc32, uncompressedSize, compressedSize }`. Avoid `Data` / `Info` / `Output` unless they truly cover all instances.
- A type's doc-comment must describe *that* type — no cross-references like *"see OtherStruct::field"*.

## Design-time choices

- Prefer the cleaner / less-code / fewer-conditions route. When two viable approaches differ only in mass, recommend the lighter one — don't force a choice when the answer is obvious.
- When extending a system with a new signal, fold it into a channel that already flows to the consumer (e.g. enrich an existing `disabledReason` string) before introducing parallel state. Especially true for LLM-facing outputs.
- Unify single-case and multi-case in one path. Reach for the general case (e.g. union-of-one combined transform) before writing `if (count == 1) … else …`.
- Don't pre-extract a helper to `MRMesh/` or a shared header until a second caller exists. `static` in a `.cpp` is the default home for new helpers.

## Cross-TU state and once-computed values

For state shared across translation units, prefer a function-static getter over `extern T g_x;`:

```cpp
// header
std::atomic<bool>& getBackendAlive();

// cpp
std::atomic<bool>& getBackendAlive()
{
    static std::atomic<bool> instance{ false };
    return instance;
}
```

The getter avoids static-init-order issues (the static is constructed on first call, after `main()` is reachable), encapsulates initialization in the .cpp, and reads like a function call at call sites. **Declare the return type explicitly** — don't use `auto&`; that forces readers into the .cpp to know the type.

For a value computed *once* and then read many times — platform-conditional, config-derived, argv-derived — use a lambda-initialized `static const`:

```cpp
const char* getSuperModName()
{
    static const char* superName = []() -> const char*
    {
#ifdef _WIN32
        return "Win";
#elif defined(__APPLE__)
        return "Command";
#else
        return "Super";
#endif
    }();
    return superName;
}
```

Same Meyers-singleton mechanism as the getter; the difference is intent — the getter exposes mutable shared state, the lambda-static caches an immutable derivation. Reach for the lambda form whenever you find yourself thinking *"I need a value computed once at startup and queried many times."*

## See also

- [output-style](output-style.md) — same trim-the-noise aesthetic, applied to commits / PR descriptions / code comments
- [mcp-tooling](mcp-tooling.md) — LLM-facing output is a specific case of the "fold into existing channel" preference
- [meshlib-conventions](meshlib-conventions.md) — API shape and MeshLib-specific rules
