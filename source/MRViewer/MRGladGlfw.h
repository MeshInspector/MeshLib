#pragma once
#include "MRViewerFwd.h"

#ifdef __EMSCRIPTEN__
#include <GLES3/gl3.h>
#else
#include <glad/glad.h>
#endif
#include <GLFW/glfw3.h>
#ifdef _WIN32
#undef APIENTRY
#endif

#ifndef __EMSCRIPTEN__
#define MR_GLSL_VERSION_LINE R"(#version 150)"
#else
#define MR_GLSL_VERSION_LINE R"(#version 300 es)"
#endif

namespace MR {

// Returns modifier id of SUPER on mac or wasm on macos, or CTRL otherwise
MRVIEWER_API int getGlfwModPrimaryCtrl();

// Returns the other one of CTRL and SUPER than getGlfwModPrimaryCtrl()
MRVIEWER_API int getGlfwModPrimarySuper();

// Returns GLFW key id for the "delete selection" shortcut:
// macos / wasm-on-mac - GLFW_KEY_BACKSPACE (Mac keyboards lack a dedicated forward-Delete key)
// otherwise           - GLFW_KEY_DELETE
MRVIEWER_API int getGlfwKeyDelete();

// Returns name of the SUPER modifier depending on current environment:
// windows - Win
// macos    - Command
// wasm/mac - Command
// otherwise - Super
MRVIEWER_API const char* getSuperModName();

// Returns name of the ALT modifier depending on current environment:
// macos    - Option
// wasm/mac - Option
// otherwise - Alt
MRVIEWER_API const char* getAltModName();

// Load OpenGL and its extensions
inline int loadGL()
{
#ifndef __EMSCRIPTEN__
#pragma warning(push)
#pragma warning(disable: 4191) //'type cast': unsafe conversion from 'GLFWglproc (__cdecl *)(const char *)' to 'GLADloadproc'
    // thread_local here - because we have two windows in two different threads (main window and splash)
    // so we need to be sure that each thread loaded gl (it can be called from GUI threads only)
    //
    // function is inline to be sure that each dll/so has its own instance of `loadRes`
    static thread_local auto loadRes = gladLoadGLLoader( ( GLADloadproc )glfwGetProcAddress );
    return loadRes;
#pragma warning(pop)
#else
return 1;
#endif
}

// finds power of 2 that represents given msaa number
// ==log2(msaa)
inline int getMSAAPow( int msaa )
{
    if ( msaa <= 1 )
        return 0;
    int i = 1;
    for ( ; i < 4; ++i )
    {
        if ( ( msaa & ( 1 << i ) ) != 0 )
            return i;
    }
    return i;
}

/// Type of window system
enum class WindowSystem
{
    OsNative,
    X11,
    Wayland,
    Unknown,
};

/// Returns the current type of window system.
/// On Windows and macOS usually returns WindowSystem::OsNative.
MRVIEWER_API WindowSystem getWindowSystem();

/// (Linux only) On X11, makes window managers keep \p window above \p parent (and usually minimize them together).
/// Call it before \p window is shown. Does nothing on other platforms and window systems.
MRVIEWER_API void setX11ParentWindow( GLFWwindow* window, GLFWwindow* parent );

/// (Linux only) On X11, makes window managers ignore \p window: they will not give it the focus, move or decorate it. Intended for tooltips and menus.
/// Call it before \p window is shown. Does nothing on other platforms and window systems.
MRVIEWER_API void setX11UnmanagedWindow( GLFWwindow* window );

} //namespace MR
