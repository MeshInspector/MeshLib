#include "MRSetupViewer.h"
#include "MRRibbonMenu.h"
#include "MRViewer.h"
#include "MRViewer/MRMcpSettings.h"
#include "MRViewerSettingsManager.h"
#include "MRMouseController.h"
#include "MRHistoryStore.h"
#include "MRGladGlfw.h"
#include "MRMesh/MRConfig.h"
#include "MRMesh/MRStringConvert.h"
#include "MRMesh/MRSystemPath.h"
#include "MRMesh/MRTimer.h"
#include "MRMesh/MRDirectory.h"
#include "MRMesh/MRSystem.h"
#include "MRPch/MRSpdlog.h"
#include "MRPch/MRWasm.h"
#if _WIN32
#include <Windows.h>
#else
#include <dlfcn.h>
#endif

#ifndef MESHLIB_NO_MCP
#include "MRMcp/MRMcp.h"
#endif

namespace MR
{

void ViewerSetup::setupBasePlugins( Viewer* viewer ) const
{
    assert( viewer );
    auto menu = std::make_shared<RibbonMenu>();
    viewer->setMenuPlugin( menu );
}

void ViewerSetup::setupSettingsManager( Viewer* viewer, const std::string& appName, bool reset ) const
{
    assert( viewer );

    auto& cfg = MR::Config::instance();
    // set filename
    // reads config from it
    //(needed even if `reset` flag is set because it is only way to set filename)
    cfg.reset( appName );
    if ( reset )
    {
        // clears content
        cfg.fromJson( Json::Value() );
        // save existing config(cleared) to old filename(set on first call of cfg.reset(appName))
        // set new filename(same as old)
        // reads config(cleared) from it
        cfg.reset( appName );
    }

    std::unique_ptr<ViewerSettingsManager> mng = std::make_unique<ViewerSettingsManager>();
    viewer->setViewportSettingsManager( std::move( mng ) );
}

static void resetSettings( Viewer* viewer );

void ViewerSetup::setupConfiguration( Viewer* viewer ) const
{
    assert( viewer );

    viewer->enableGlobalHistory( true );

    viewer->resetSettingsFunction = [oldFunction = viewer->resetSettingsFunction] ( Viewer* viewer )
    {
        oldFunction( viewer );
        resetSettings( viewer );
    };
    viewer->resetSettingsFunction( viewer );
}

void resetSettings( Viewer * viewer )
{
    viewer->glPickRadius = 3;

    viewer->mouseController().setMouseControl( { MouseButton::Right,0 }, MouseMode::Translation );
    MouseController::MouseControlKey rotKey = { MouseButton::Middle,0 };
#ifdef __APPLE__
    rotKey = { MouseButton::Left,0 };
#endif
#ifdef __EMSCRIPTEN__
    const size_t memLimit = size_t( 1024 ) * 1024 * 1024;
    bool hasMouse = bool( EM_ASM_INT( return hasMouse() ) );
    bool isMac = bool( EM_ASM_INT( return is_mac() ) );
    if ( !hasMouse || isMac )
        rotKey = { MouseButton::Left,0 };
#else
    // History store can occupy from 2Gb to half of system physical memory
    const size_t memLimit = std::max( size_t( 2 ) * 1024 * 1024 * 1024, getSystemMemory().physicalTotal / 2 );
#endif
    viewer->mouseController().setMouseControl( rotKey, MouseMode::Rotation );
    rotKey.mod = getGlfwModPrimaryCtrl();
    viewer->mouseController().setMouseControl( rotKey, MouseMode::Roll );
    spdlog::info( "History memory limit: {}", bytesString( memLimit ) );
    viewer->getGlobalHistoryStore()->setMemoryLimit( memLimit );
    viewer->setSortDroppedFiles( true );
}

void ViewerSetup::setupExtendedLibraries() const
{
#ifndef __EMSCRIPTEN__
    MR_TIMER;
    // get library names and their loading priority from *.ui.json files
    std::vector<std::pair<std::string, int>> lib2priority;
    std::error_code ec;
    for ( auto entry : Directory{ SystemPath::getResourcesDirectory(), ec } )
    {
        if ( entry.path().u8string().ends_with( asU8String( ".ui.json" ) ) )
        {
            auto fileJson = deserializeJsonValue( entry.path() );
            if ( !fileJson  )
            {
                spdlog::error( "{} deserialize error: {}", utf8string( entry.path().filename() ), fileJson.error() );
                assert( false );
                continue;
            }
            if ( !fileJson.value()["LibName"].isString() || !fileJson.value()["Order"].isInt())
            {
                spdlog::error( "{} format error. Please, check the values of 'LibName' and/or 'Order' fields.", utf8string( entry.path().filename() ), fileJson.error() );
                assert( false );
                continue;
            }
            spdlog::info( "{} points to the library {} with priority {}", utf8string( entry.path().filename() ), fileJson.value()["LibName"].asString(), fileJson.value()["Order"].asInt() );
            lib2priority.emplace_back( fileJson.value()["LibName"].asString(), fileJson.value()["Order"].asInt() );
        }
    }
    // sort by ascending priority
    std::sort( lib2priority.begin(), lib2priority.end(), []( auto& lhv, auto& rhv) { return lhv.second < rhv.second; } );

    for (const auto& [libName, priority] : lib2priority)
    {
        Timer t( "load " + libName );
        std::filesystem::path pluginPath = SystemPath::getPluginsDirectory();
#if _WIN32
        pluginPath /= libName + ".dll" ;
#elif defined __APPLE__
        pluginPath /= "lib" + libName + ".dylib" ;
#else
        pluginPath /= "lib" + libName + ".so";
#endif
        if ( exists( pluginPath, ec ) )
        {
            spdlog::info( "Loading library {} with priority {}", libName, priority );
            bool success = true;
            LoadedModule lm{ libName };
#if _WIN32
            lm.module = LoadLibraryW( pluginPath.wstring().c_str() );
            if ( !lm.module )
            {
                success = false;
                spdlog::error( "Load library {} error: {}", utf8string( pluginPath ), GetLastError() );
                assert( false );
            }
#else
            lm.module = dlopen( utf8string( pluginPath ).c_str(), RTLD_NOW | RTLD_GLOBAL );
            if ( !lm.module )
            {
                success = false;
                spdlog::error( "Load library {} error: {}", utf8string( pluginPath ), dlerror() );
                assert( false );
            }
#endif
            if ( success )
            {
                spdlog::info( "Load library {} was successful", libName );
                loadedModules_.push_back( lm );
            }
        }
        else
            spdlog::error( "The library {} with priority {} does not exist", libName, priority );
    }
#endif // ifndef __EMSCRIPTEN__
}

void ViewerSetup::unloadExtendedLibraries() const
{
#ifndef __EMSCRIPTEN__
    MR_TIMER;
    // unload in reverse order
    while ( !loadedModules_.empty() )
    {
        Timer t( "unload " + utf8string( loadedModules_.back().filename.stem() ) );
        spdlog::info( "Unloading library {}", utf8string( loadedModules_.back().filename ) );
#if _WIN32
        FreeLibrary( loadedModules_.back().module );
#else
        dlclose( loadedModules_.back().module );
#endif //_WIN32
        spdlog::info( "Unload finished {}", utf8string( loadedModules_.back().filename ) );
        loadedModules_.pop_back();
    }
#endif // ifndef __EMSCRIPTEN__
}

bool ViewerSetup::setupMcp() const
{
    #if !defined( MESHLIB_NO_MCP ) && !defined( __EMSCRIPTEN__ )
    auto& server = Mcp::getDefaultServer();
    const auto overrides = McpSettings::parseCmdLineOverrides( getViewerInstance().commandArgs );

    // Push the effective port (CLI override beats config).
    Mcp::Server::Params params = server.getParams();
    params.port = overrides.port > 0 ? overrides.port : McpSettings::getPort();
    server.setParams( std::move( params ) );

    if ( !overrides.dumpFilePath.empty() )
    {
        // Dump-and-exit: write the tool cache and skip server start so a prime spawn
        // does not collide with a real backend on the same port.
        if ( auto res = server.saveToolsCache( overrides.dumpFilePath ); !res )
            spdlog::error( "MRMcp: {}", res.error() );
        return true;
    }

    // `-mcpPort N` forces auto-start (gateway's launch path needs MCP up regardless of
    // the user's `mcp.enableByDefault` config). Without the flag, honor the config.
    if ( overrides.port > 0 || McpSettings::getEnableByDefault() )
        server.setRunning( true );
    return true;
    #else
    return false;
    #endif
}

bool ViewerSetup::shutdownMcp() const
{
    #ifndef MESHLIB_NO_MCP
    Mcp::getDefaultServer().shutdown();
    return true;
    #else
    return false;
    #endif
}

} //namespace MR
