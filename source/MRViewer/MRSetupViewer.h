#pragma once

#include "MRViewerFwd.h"
#include <string>
#include <filesystem>

#include "MRPch/MRWinapi.h"

namespace MR
{

class MRVIEWER_CLASS ViewerSetup
{
public:
    /// explicitly define ctors to avoid warning C5267: definition of implicit copy constructor is deprecated because it has a user-provided destructor
    ViewerSetup() = default;
    ViewerSetup( const ViewerSetup & ) = default;
    ViewerSetup( ViewerSetup && ) noexcept = default;

    virtual ~ViewerSetup() = default;

    /// Setups Menu Save and Open plugins
    MRVIEWER_API virtual void setupBasePlugins( Viewer* /*viewer*/ ) const;

    /// Setups modifiers to Menu plugin if it is present in viewer
    virtual void setupCommonModifiers( Viewer* /*viewer*/ ) const {}

    /// Setups custom plugins to viewer
    virtual void setupCommonPlugins( Viewer* /*viewer*/ ) const {}

    /// Sets custom viewer settings manager to viewer
    /// \param reset - flag indicates that user launched application with request for reseting config file
    MRVIEWER_API virtual void setupSettingsManager( Viewer* viewer, const std::string& appName, bool reset = false ) const;

    /// Sets start configuration for viewer
    /// use to override default configuration of viewer
    MRVIEWER_API virtual void setupConfiguration( Viewer* viewer ) const;

    /// use to load additional libraries with plugins.
    /// all libraries are taken from GetResourcesDirectory() *.ui.json files
    MRVIEWER_API virtual void setupExtendedLibraries() const;

    /// free all libraries loaded in setupExtendedLibraries()
    MRVIEWER_API virtual void unloadExtendedLibraries() const;

    /// Launch the MCP server. Append this to the `CommandLoop` instead of calling immediately.
    /// Returns false if the MCP support is not compiled in, or there can be no server on this platform (Emscripten).
    MRVIEWER_API virtual bool setupMcp() const;

    /// Stop the MCP server and clear tool registrations. Called from `MRViewer.cpp` after
    /// `viewer.launch()` returns, before `unloadExtendedLibraries()` — captured tool
    /// callbacks live in plugin DLLs and dangle once those DLLs are unloaded.
    /// Returns false if the MCP support is not compiled in.
    MRVIEWER_API virtual bool shutdownMcp() const;

    // functor to setup custom log sink, i.e. sending logs to web
    std::function<void()> setupCustomLogSink;

    // functor to shutdown custom log sink, i.e. send all remaining logs to web before exit
    std::function<void()> shutdownCustomLogSink;

private:
#ifndef __EMSCRIPTEN__
    struct LoadedModule
    {
        std::filesystem::path filename;
#if _WIN32
        HMODULE module = nullptr;
#else
        void * module = nullptr;
#endif
    };
    mutable std::vector<LoadedModule> loadedModules_;
#endif // ifndef __EMSCRIPTEN__
};

} // namespace MR
