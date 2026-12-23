#include "MRGladGlfw.h"
#include "MRPch/MRWasm.h"

#ifdef __linux__
#include <dlfcn.h>
#define GLFW_EXPOSE_NATIVE_X11
#include <GLFW/glfw3native.h>
#endif

// Modifier for shortcuts
// Some shortcuts still use GLFW_MOD_CONTROL on Mac to avoid conflict with system shortcuts
#if !defined( __APPLE__ )
#define MR_CONTROL_OR_SUPER GLFW_MOD_CONTROL
#else
#define MR_CONTROL_OR_SUPER GLFW_MOD_SUPER
#endif

namespace MR
{

int getGlfwModPrimaryCtrl()
{
#ifndef __EMSCRIPTEN__
    return MR_CONTROL_OR_SUPER;
#else
    static const auto isMac = bool( EM_ASM_INT( return is_mac() ) );
    if ( isMac )
        return GLFW_MOD_SUPER;
    else
        return GLFW_MOD_CONTROL;
#endif
}

int getGlfwModPrimarySuper()
{
    return getGlfwModPrimaryCtrl() == GLFW_MOD_CONTROL ? GLFW_MOD_SUPER : GLFW_MOD_CONTROL;
}

int getGlfwKeyDelete()
{
#ifndef __EMSCRIPTEN__
#ifdef __APPLE__
    return GLFW_KEY_BACKSPACE;
#else
    return GLFW_KEY_DELETE;
#endif
#else
    static const auto isMac = bool( EM_ASM_INT( return is_mac() ) );
    if ( isMac )
        return GLFW_KEY_BACKSPACE;
    else
        return GLFW_KEY_DELETE;
#endif
}

const char* getSuperModName()
{
    static const char* superName = [] ()->const char*
    {
#ifdef _WIN32
        return "Win";
#elif defined(__APPLE__)
        return "Command";
#elif defined(__EMSCRIPTEN__)
        if ( bool( EM_ASM_INT( return is_mac() ) ) )
            return "Command";
        else
            return "Super"; // we cannot distinguish windows and linux now
#else
        return "Super";
#endif
    }( );
    return superName;
}

const char* getAltModName()
{
    static const char* altName = [] ()->const char*
    {
#ifdef __EMSCRIPTEN__
        if ( bool( EM_ASM_INT( return is_mac() ) ) )
            return "Option";
        else
            return "Alt";
#elif defined(__APPLE__)
        return "Option";
#else
        return "Alt";
#endif
    }( );
    return altName;
}

WindowSystem getWindowSystem()
{
#if GLFW_VERSION_MAJOR > 3 || ( GLFW_VERSION_MAJOR == 3 && GLFW_VERSION_MINOR >= 4 )
    switch ( glfwGetPlatform() )
    {
    case GLFW_PLATFORM_WIN32:
    case GLFW_PLATFORM_COCOA:
        return WindowSystem::OsNative;
    case GLFW_PLATFORM_WAYLAND:
        return WindowSystem::Wayland;
    case GLFW_PLATFORM_X11:
        return WindowSystem::X11;
    default:
        return WindowSystem::Unknown;
    }
#elif defined( _WIN32 ) || defined( __APPLE__ )
    return WindowSystem::OsNative;
#elif !defined( __EMSCRIPTEN__ )
    return WindowSystem::X11;
#else
    return WindowSystem::Unknown;
#endif
}

#ifdef __linux__
// GLFW has already loaded this library; dlsym avoids linking with it
static void* getX11Symbol( const char* name )
{
    static void* const lib = dlopen( "libX11.so.6", RTLD_LAZY | RTLD_LOCAL );
    return lib ? dlsym( lib, name ) : nullptr;
}
// returns typed pointer to the given function of libX11, or nullptr
#define MR_GET_X11_FUNCTION( func ) ( (decltype( &func ))getX11Symbol( #func ) )
#endif

void setX11ParentWindow( [[maybe_unused]] GLFWwindow* window, [[maybe_unused]] GLFWwindow* parent )
{
#ifdef __linux__
    if ( !window || !parent || getWindowSystem() != WindowSystem::X11 )
        return;
    static const auto setTransientForHint = MR_GET_X11_FUNCTION( XSetTransientForHint );
    if ( setTransientForHint )
        setTransientForHint( glfwGetX11Display(), glfwGetX11Window( window ), glfwGetX11Window( parent ) );
#endif
}

void setX11UnmanagedWindow( [[maybe_unused]] GLFWwindow* window )
{
#ifdef __linux__
    if ( !window || getWindowSystem() != WindowSystem::X11 )
        return;
    static const auto changeWindowAttributes = MR_GET_X11_FUNCTION( XChangeWindowAttributes );
    if ( !changeWindowAttributes )
        return;
    XSetWindowAttributes attributes{};
    attributes.override_redirect = True;
    changeWindowAttributes( glfwGetX11Display(), glfwGetX11Window( window ), CWOverrideRedirect, &attributes );
#endif
}

} // namespace MR
