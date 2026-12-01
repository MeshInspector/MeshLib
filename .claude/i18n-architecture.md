# Localization (i18n) in MeshLib

MeshLib uses a [gettext](https://www.gnu.org/software/gettext/)-compatible localization system backed by **Boost.Locale**. Translatable strings are marked in C++ source, extracted to `.pot` template files, translated in `.po` files, compiled to binary `.mo` files, and loaded at runtime by `MRViewer`.

---

## Table of Contents

1. [Architecture overview](#architecture-overview)
2. [C++ API reference](#c-api-reference)
3. [Marking strings for translation](#marking-strings-for-translation)
4. [Domains](#domains)
5. [Translation workflow](#translation-workflow)
6. [CMake integration](#cmake-integration)
7. [Locale management at runtime](#locale-management-at-runtime)
8. [Language selector UI](#language-selector-ui)
9. [Persistence](#persistence)
10. [Disabling i18n](#disabling-i18n)
11. [Adding a new language](#adding-a-new-language)
12. [Adding a new translatable module](#adding-a-new-translatable-module)

---

## Architecture overview

```
C++ source files
      │
      │  (xgettext, update_translations.py)
      ▼
locale/<domain>.pot    ← template, tracked in git
      │
      │  (msgmerge, update_translations.py)
      ▼
locale/<lang>/<domain>.po  ← per-language translations (not in this repository)
      │
      │  (msgfmt, compile_translations.py  OR  mr_add_translations() in CMake)
      ▼
<build>/assets/locale/<lang>/LC_MESSAGES/<domain>.mo  ← binary, not in git
      │
      │  (Boost.Locale at startup)
      ▼
MR::Locale::translate(...)    ← runtime API used in UI code
```

**Key source files:**

| File | Purpose |
|---|---|
| `source/MRViewer/MRLocale.h/.cpp` | Runtime locale management |
| `source/MRViewer/MRI18n.h/.cpp` | `translate()` functions and `_tr`/`f_tr` macros |
| `source/MRMesh/MRMeshFwd.h` | `translate_noop()` and `_t` macro (no MRViewer dependency) |
| `cmake/Modules/I18nHelpers.cmake` | `mr_add_translations()` CMake function |
| `scripts/gettext/` | Python helper scripts |
| `locale/` | `.pot` templates |

---

## C++ API reference

### Translation functions — `MR::Locale` (`MRViewer/MRI18n.h`)

These live in `namespace MR::Locale` and require linking to `MRViewer`.

```cpp
// Simple message
std::string translate( const char* msg, int domainId = 0 );

// Context-disambiguated message (two strings with the same text but different meaning)
std::string translate( const char* context, const char* msg, int domainId = 0 );

// Plural form
std::string translate( const char* single, const char* plural, Int64 n, int domainId = 0 );

// Plural form with context
std::string translate( const char* context, const char* single, const char* plural, Int64 n, int domainId = 0 );
```

`domainId` is an integer obtained from `Locale::addDomain()` or `Locale::findDomain()`. Pass `0` for the default `"MeshLib"` domain, or `-1` to bypass translation entirely (returns the source string as-is).

### No-op functions — `MR::Locale` (`MRMesh/MRMeshFwd.h`)

These are `constexpr` and have no runtime cost. Use them where `MRViewer` is not available.

```cpp
constexpr auto translate_noop( const char* str ) noexcept;
constexpr auto translate_noop( const char* ctx, const char* str ) noexcept;
constexpr auto translate_noop( const char* single, const char* plural, Int64 n ) noexcept;
constexpr auto translate_noop( const char* ctx, const char* single, const char* plural, Int64 n ) noexcept;
```

The plural overloads apply simple English plurality rules (`n == 1` → singular) at compile time. They exist so that string extraction tools can still find these strings in non-viewer code.

### Locale management — `MR::Locale` (`MRViewer/MRLocale.h`)

```cpp
// Read state
const std::locale& get();
const std::string& getName();       // e.g. "eo", "en"

// Switch locale (triggers onChanged signal)
const std::locale& set( std::string localeName );

// React to locale changes
boost::signals2::connection onChanged( const std::function<void(const std::string&)>& cb );

// Discover what is installed
std::vector<std::string> getAvailableLocales();  // always includes "en"

// Register catalog paths and domains (call before the first translate())
void addCatalogPath( const std::filesystem::path& path );
int  addDomain( const char* domainName );         // preferred for literals (cached)
int  addDomain( const std::string& domainName );
int  findDomain( const char* domainName );
int  findDomain( const std::string& domainName );

// Human-readable locale names
std::string getDisplayName( const std::string& localeName );  // falls back to locale code
void        setDisplayName( const std::string& localeName, const std::string& displayName );
```

---

## Marking strings for translation

### Macros

| Macro | Where to use | What it returns |
|---|---|---|
| `_tr("...")` | Inside `MRViewer` code | `const char*` (translated, UTF-8) |
| `f_tr("...")` | With `fmt::format()` format strings | `fmt::runtime(translated)` |
| `_t("...")` | Anywhere (including `MRMesh`) | `const char*` (original string, no translation) |

`_t` and `translate_noop` are for strings that cannot be translated at the point of their declaration (e.g., static arrays, global tables) but must still be extracted so translators can work on them. Translate them lazily when rendering:

```cpp
// Declaration — use _t so xgettext finds it
static const char* const kModeNames[] = {
    _t("Append"),
    _t("Replace"),
};

// Use — translate at display time
ImGui::Text( "%s", _tr( kModeNames[mode] ) );
```

### Context disambiguation

When the same English string has different meanings depending on context, use the context overload to give translators a hint:

```cpp
// "View" as a noun (a saved camera view) vs. "View" as a verb (to view something)
ImGui::Text( "%s", _tr( "Camera", "View" ) );
ImGui::Text( "%s", _tr( "Action", "View" ) );
```

### Plural forms

```cpp
// Simple plural
label = Locale::translate( "%d item", "%d items", count );

// With context
label = Locale::translate( "Cart", "%d item", "%d items", count );
```

### TRANSLATORS comments

Precede a translatable string with a `// TRANSLATORS:` comment (on the line immediately before) to give translators context. `xgettext` picks these up and includes them in the `.pot` file:

```cpp
// TRANSLATORS: Displayed when the mesh has no faces after repair
ImGui::Text( "%s", _tr( "Empty result" ) );
```

---

## Domains

A **domain** corresponds to one `.po`/`.mo` file pair per language. Multiple domains are useful when a plugin or module ships its own translation catalog separately from the core.

The default domain is `"MeshLib"` — it is registered automatically at startup via `MR_ON_INIT` in `MRLocale.cpp`. The ribbon menu JSON schema loader registers a domain automatically from the JSON filename stem (e.g. `MRRibbonCommonMenuStructure.items.json` → domain `"MRRibbonCommonMenuStructure"`).

### Registering a custom domain

Call `addDomain` once, before any translations from that domain are needed. Store the returned `int` and pass it to `translate()`:

```cpp
static const int kMyDomainId = MR::Locale::addDomain( "MyPlugin" );

// Later:
label = MR::Locale::translate( "Open", kMyDomainId );
```

The returned `domainId` is stable for the lifetime of the process. `addDomain` is idempotent for the `const char*` overload (it caches by pointer address).

When storing `domainId` in a data structure (e.g. `MenuItemInfo::localeDomainId`), initialise it to `-1` to signal "no translation". The translate functions treat a negative `domainId` as pass-through.

---

## Translation workflow

### Prerequisites

- **gettext tools**: `xgettext`, `msgmerge`, `msgfmt` (install via your OS package manager, or set `GETTEXT_ROOT` to the install prefix).
- **Python 3** for the helper scripts.
- `pyicu` is required only for `fetch_language_names.py`.

### Step 1 — Extract or update the `.pot` template

Run `update_translations.py` against the source directory for each domain:

```bash
# Core MeshLib strings (MRViewer, etc.)
python3 scripts/gettext/update_translations.py \
    --package-name=MeshLib \
    locale/MeshLib.pot \
    source/

# Ribbon menu strings from JSON
python3 scripts/gettext/update_json_translations.py \
    --package-name=MeshLib \
    locale/MRRibbonCommonMenuStructure.pot \
    source/MRCommonPlugins/MRRibbonCommonMenuStructure.items.json
```

Pass `--package-name=MeshInspector` (or whichever project owns the `.pot`) when running the scripts on MeshInspector-side catalogs. Without `--package-name`, the generated `.pot` carries the gettext placeholder `Project-Id-Version: PACKAGE VERSION`, which `msgfmt --check` then warns about during the build.

`update_translations.py` does two things:
1. Runs `xgettext` over all `.cpp`, `.h`, and `.hpp` files in the source tree using the keyword configuration in `scripts/gettext/xgettext_options.txt`.
2. Runs `msgmerge --update` on every existing `.po` file under `locale/<lang>/<domain>.po` to bring it in sync with the new `.pot`.

`update_json_translations.py` extracts `"Caption"` and `"Tooltip"` values from the JSON `"Items"` array and writes them directly as a `.pot`, then merges existing `.po` files.

### Step 2 — Translate

Open each `locale/<lang>/<domain>.po` file in a gettext editor (e.g. Poedit, Lokalize) and fill in `msgstr` for each `msgid`.

To start a new language, create `locale/<lang>/` and copy an existing `.po` file as a template, then translate it.

### Step 3 — Compile to `.mo`

Either use the Python script (for manual/CI workflows):

```bash
python3 scripts/gettext/compile_translations.py \
    locale/ \
    <output_dir>/locale/
```

This produces `<output_dir>/locale/<lang>/LC_MESSAGES/<domain>.mo` for every `.po` file found under `locale/<lang>/`.

Or rely on CMake (see next section) which calls `msgfmt` automatically as part of the build.

### xgettext keyword configuration

`scripts/gettext/xgettext_options.txt` tells `xgettext` which functions/macros carry translatable strings:

```
-ktranslate:1,1t          # translate(msg)
-ktranslate:1c,2,2t       # translate(context, msg)
-ktranslate:1,2,3t        # translate(single, plural, n)
-ktranslate:1c,2,3,4t     # translate(context, single, plural, n)
-ktranslate_noop:1,1t     # same four forms for translate_noop
-k_t:1,1t                 # same four forms for _t
-k_tr:1,1t                # same four forms for _tr
-kf_tr:1,1t               # same four forms for f_tr
--language=C++
--from-code=UTF-8
--add-comments=TRANSLATORS:
```

---

## CMake integration

`cmake/Modules/I18nHelpers.cmake` provides `mr_add_translations()`.

```cmake
include(I18nHelpers)

mr_add_translations(<target_name>
  DOMAINS <domain1> [<domain2> ...]
  PATHS   <path_to_locale_root> [...]
)
```

The function:
1. Finds `msgfmt` (respects `GETTEXT_ROOT` / `$ENV{GETTEXT_ROOT}`).
2. For each `DOMAIN` × `PATHS` combination, locates every `<path>/<lang>/<domain>.po` file.
3. Adds a `add_custom_command` that compiles each `.po` to `.mo` at build time into `<CMAKE_RUNTIME_OUTPUT_DIRECTORY>/locale/<lang>/LC_MESSAGES/<domain>.mo` (or `.../assets/locale/...` under Emscripten).
4. Creates a custom target `<target_name>` that depends on all generated `.mo` files.
5. Installs `.pot` templates and compiled `.mo` files to `${MR_RESOURCES_DIR}/locale/`.

**MeshViewer example** (`source/MRViewerApp/CMakeLists.txt`):

```cmake
include(I18nHelpers)
mr_add_translations(meshlib_translations
  DOMAINS
    MeshLib
    MRRibbonCommonMenuStructure
  PATHS
    "${CMAKE_CURRENT_LIST_DIR}/../../locale"
)
if(TARGET meshlib_translations)
  add_dependencies(MeshViewer meshlib_translations)
endif()
```

If `msgfmt` is not found the function silently does nothing and no target is created, which is why the guard `if(TARGET ...)` is needed before `add_dependencies`.

---

## Locale management at runtime

### Initialization (automatic)

`MRLocale.cpp` contains an `MR_ON_INIT` block that runs before `main()`:

1. Configures Boost.Locale generator to produce only `message` facets using `char` (not `wchar_t`). This is required for WebAssembly support.
2. Adds the default domain `"MeshLib"`.
3. Adds the default catalog path `SystemPath::getResourcesDirectory() / "locale"`.

The initial locale is `"en"` (no translations applied).

### Adding catalog paths

If your application stores `.mo` files outside the standard resources directory, register the path before any UI is shown:

```cpp
MR::Locale::addCatalogPath( myPlugin.resourceDir() / "locale" );
```

Paths are deduplicated. Every call to `addCatalogPath` or `addDomain` regenerates the active locale object so existing facets are updated immediately.

### Switching locale

```cpp
MR::Locale::set( "eo" );   // Esperanto
MR::Locale::set( "en" );   // back to English
```

`set()` automatically appends `.UTF-8` to the locale name if not already present. It fires the `onChanged` signal synchronously before returning.

### Reacting to locale changes

```cpp
auto connection = MR::Locale::onChanged( [&]( const std::string& localeName )
{
    // Rebuild any cached translated strings
    rebuildTooltips();
} );
// connection is a boost::signals2::scoped_connection; keep it alive.
```

### Available locales

`getAvailableLocales()` returns a sorted list of locale codes for which `.mo` files exist in any registered catalog path. `"en"` is always present as the first entry.

### Display names

`getDisplayName( "eo" )` returns the human-readable name (e.g. `"Esperanto"`). The compiled-in table is generated from CLDR data via `scripts/gettext/fetch_language_names.py` and stored in `source/MRViewer/MRLocaleNames.inl`. Custom overrides can be set at runtime:

```cpp
MR::Locale::setDisplayName( "my_variant", "My Language (Special)" );
```

---

## Language selector UI

`MRViewerSettingsPlugin` provides the built-in language selector (currently gated behind `viewer->experimentalFeatures`). The relevant code is in `drawLanguageSelector_()`:

```cpp
static const auto sLanguages = Locale::getAvailableLocales();
static const auto sLanguageNames = /* map each code to getDisplayName() */ ...;

ImGui::SetNextItemWidth( 200.0f * UI::scale() );
if ( UI::combo( _tr( "Language" ), &selectedLanguage_, sLanguageNames ) )
    Locale::set( sLanguages[selectedLanguage_] );
```

`sLanguages` and `sLanguageNames` are `static` — they are populated once when the settings panel is first opened. Adding new `.mo` files requires a restart to be picked up.

---

## Persistence

`ViewerSettingsManager` saves and restores the selected language in the user configuration file (JSON key `"language"`):

- **Load** (`loadSettings`): calls `Locale::set( lang )` if the key is present.
- **Save** (`saveSettings`): calls `cfg.setJsonValue( "language", Locale::getName() )`.

No special handling is needed in application code.

---

## Disabling i18n

CMake option `MRVIEWER_NO_LOCALE` (default `OFF`) removes all i18n support from `MRViewer`:

```cmake
cmake -DMRVIEWER_NO_LOCALE=ON ...
```

When set:
- `Boost::locale` is not linked.
- `MRVIEWER_NO_LOCALE` is defined in `config.h`.
- `_tr(...)` and `f_tr(...)` fall back to the `translate_noop` versions (no-op).
- `MRLocale.h` and `MRLocale.cpp` are compiled out entirely.

To suppress the `_tr`/`f_tr`/`_t` macros globally without disabling the runtime, define `MR_NO_I18N_MACROS` before including `MRI18n.h`.

---

## Adding a new language

1. Create directory `locale/<lang>/` (use a BCP-47 locale code, e.g. `fr`, `de`, `zh_CN`).
2. For each domain you want to translate, copy `locale/<domain>.pot` to `locale/<lang>/<domain>.po`.
3. Edit the `.po` file header: set `Language:`, `PO-Revision-Date:`, and `Plural-Forms:` correctly.
4. Fill in `msgstr` values.
5. Rebuild — CMake will compile the `.po` to `.mo` automatically. Or run `compile_translations.py` manually.

The new locale will appear in `getAvailableLocales()` once the `.mo` is installed.

To provide a display name for the new locale that is not already in the CLDR table, either:

- Add a runtime call: `MR::Locale::setDisplayName( "fr", "Français" )`.
- Regenerate `MRLocaleNames.inl` using `fetch_language_names.py` and rebuild.

---

## Adding a new translatable module

If your module ships its own translation catalog (separate from `MeshLib`):

### 1. Mark strings

Use `_tr( "...", myDomainId )` or `Locale::translate( "...", myDomainId )` throughout your module. Keep `myDomainId` as a module-level static:

```cpp
static const int kDomainId = MR::Locale::addDomain( "MyModule" );
```

### 2. Create `.pot` and `.po` files

```
locale/
  MyModule.pot
  fr/
    MyModule.po
  de/
    MyModule.po
```

Run `update_translations.py` to populate the `.pot`:

```bash
python3 scripts/gettext/update_translations.py --package-name=MyModule locale/MyModule.pot source/MyModule/
```

### 3. Add CMake compilation

In your module's `CMakeLists.txt`:

```cmake
include(I18nHelpers)
mr_add_translations(mymodule_translations
  DOMAINS MyModule
  PATHS   "${CMAKE_CURRENT_LIST_DIR}/../../locale"
)
if(TARGET mymodule_translations)
  add_dependencies(MyApp mymodule_translations)
endif()
```

### 4. Register the catalog path at startup

If your module's resources are installed somewhere other than `SystemPath::getResourcesDirectory() / "locale"`, register the path early:

```cpp
MR::Locale::addCatalogPath( myResourcesDir / "locale" );
```

This call also reloads the active locale, so strings are available immediately.
