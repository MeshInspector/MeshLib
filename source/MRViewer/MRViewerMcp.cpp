#ifndef MESHLIB_NO_MCP

#include "MRMcp/MRMcp.h"
#include "MRMesh/MRAffineXf3.h"
#include "MRMesh/MRBase64.h"
#include "MRMesh/MRBox.h"
#include "MRMesh/MRIOParsing.h"
#include "MRMesh/MRImage.h"
#include "MRMesh/MRImageLoad.h"
#include "MRMesh/MRImageSave.h"
#include "MRMesh/MRObject.h"
#include "MRMesh/MRObjectSave.h"
#include "MRMesh/MROnInit.h"
#include "MRMesh/MRSceneRoot.h"
#include "MRMesh/MRStringConvert.h"
#include "MRMesh/MRUniqueTemporaryFolder.h"
#include "MRMesh/MRVector2.h"
#include "MRMesh/MRVector3.h"
#include "MRPch/MRFmt.h"
#include "MRViewer/MRCommandLoop.h"
#include "MRViewer/MRFitData.h"
#include "MRViewer/MRMcpCommon.h"
#include "MRViewer/MRMouse.h"
#include "MRViewer/MRMouseController.h"
#include "MRViewer/MRProgressBar.h"
#include "MRViewer/MRShortcutManager.h"
#include "MRViewer/MRUITestEngineControl.h"
#include "MRViewer/MRUnitSettings.h"
#include "MRViewer/MRViewer.h"
#include "MRViewer/MRViewerSignals.h"
#include "MRViewer/MRViewport.h"

#include <GLFW/glfw3.h>
#include <backends/imgui_impl_glfw.h>

#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <vector>

namespace MR::Mcp
{

namespace
{

template <typename V>
Schema::Array vecSchema()
{
    return { Schema::Number{}, V::elements, V::elements };
}

// reads an argument already checked against `vecSchema`
template <typename V>
Expected<V> readVec( const nlohmann::json& j, std::string_view field )
{
    V v;
    for ( int i = 0; i < V::elements; ++i )
        if ( !std::isfinite( v[i] = j[i].get<float>() ) )
            return unexpected( fmt::format( "`{}` contains non-finite value", field ) );
    return v;
}

Expected<float> readAnimationSeconds( const nlohmann::json& args )
{
    const float seconds = args.value( "animationSeconds", 0.f );
    if ( !( seconds >= 0 && seconds <= 10 ) )
        return unexpected( "`animationSeconds` must be in [0, 10]." );
    return seconds;
}

// ends a tool once the camera of the viewport is not animated: the animation has ended, was stopped or was never started (no GL);
// after at most seconds + 1 s, in case others keep starting new animations
Expected<void> finishAfterCameraAnimation( ViewportId vid, float seconds, OnToolDone onDone )
{
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds( int( ( seconds + 1 ) * 1000 ) );
    return finishByPolling( [vid, deadline]() -> Expected<std::optional<nlohmann::json>>
    {
        bool animated = false;
        MR_RETURN_IF_UNEXPECTED( runOnMainThread( [&] { animated = getViewerInstance().viewport( vid ).getCameraAnimationTarget() != nullptr; } ) )
        if ( animated && std::chrono::steady_clock::now() <= deadline )
            return std::nullopt;
        return nlohmann::json::object();
    }, std::move( onDone ), std::chrono::milliseconds( 10 ) );
}

Expected<int> parseModifiers( const nlohmann::json& args )
{
    int mods = 0;
    if ( !args.contains( "modifiers" ) )
        return mods;
    for ( const auto& j : args["modifiers"] )
    {
        const std::string m = j.get<std::string>();
        if ( auto mod = ShortcutManager::parseModifier( m ) )
            mods |= *mod;
        else
            return unexpected( fmt::format( "Unknown modifier `{}` (expected `ctrl`/`shift`/`alt`/`super`/`primary`/`secondary`)", m ) );
    }
    return mods;
}

MouseButton parseMouseButton( const std::string& b )
{
    return b == "left" ? MouseButton::Left : b == "right" ? MouseButton::Right : MouseButton::Middle;
}

Expected<int> parseKey( const std::string& s )
{
    if ( auto key = ShortcutManager::parseKey( s ) )
        return *key;
    if ( auto mod = ShortcutManager::parseModifier( s ) ) // the left key of a modifier
        return *mod == GLFW_MOD_CONTROL ? GLFW_KEY_LEFT_CONTROL : *mod == GLFW_MOD_SHIFT ? GLFW_KEY_LEFT_SHIFT
            : *mod == GLFW_MOD_ALT ? GLFW_KEY_LEFT_ALT : GLFW_KEY_LEFT_SUPER;
    return unexpected( fmt::format( "Unknown key `{}` (use a single printable char or a name like `Escape`, `Enter`, `ArrowUp`, `F5`, `Num7`, `Delete`, `ForwardDelete`, `Ctrl`, `Shift`)", s ) );
}

// modifier keys (GLFW_MOD_* bits) held down by `viewer_sendKeyboardEvent`; main thread only
int gKeyboardMods = 0;

// makes ImGui see `mods` held in addition to the real keyboard, since it reads the real keyboard, not the injected key events;
// only writes the test-engine value, whose read-back lags by up to two frames; call on the main thread
void setImGuiModifiers( int mods )
{
    (void)UI::TestEngine::Control::writeValue<std::int64_t>( { "##key_modifiers" }, mods ); // ImGuiMenu::testKeyModifiers_
}

// the UI gets mouse and keyboard input, and screenshots are rendered, only with OpenGL, which -noWindow mode lacks
Expected<void> requireOpenGL( const char* toolId )
{
    if ( !getViewerInstance().isGLInitialized() )
        return unexpected( fmt::format( "`{}` needs a window with OpenGL, it is not available in -noWindow mode.", toolId ) );
    return {};
}

} // namespace

static Expected<void> mcpViewerFit( const nlohmann::json& args, OnToolDone onDone )
{
    const float factor = args.value( "factor", 1.0f );
    MR_TRY_ASSIGN( seconds, readAnimationSeconds( args ) );

    // Collect ids / points outside the GUI thread so parse errors are found before the main loop blocks.
    std::vector<uint64_t> ids;
    if ( args.contains( "objectIds" ) )
        for ( const auto& j : args["objectIds"] )
            ids.push_back( j.get<uint64_t>() );

    std::vector<Vector3f> points;
    if ( args.contains( "points" ) )
        for ( const auto& p : args["points"] )
        {
            MR_TRY_ASSIGN( point, readVec<Vector3f>( p, "points[i]" ) );
            points.push_back( point );
        }

    ViewportId vid;
    auto done = runOnMainThread( [&]() -> Expected<void>
    {
        auto& vp = getViewerInstance().viewport();
        vid = vp.id;
        Box3f box;
        for ( uint64_t id : ids )
        {
            MR_TRY_ASSIGN( obj, resolveId( id ) );
            box.include( obj->getWorldBox() );
        }
        for ( const Vector3f& pt : points )
            box.include( pt );
        if ( ( !ids.empty() || !points.empty() ) && !box.valid() )
            return unexpected( "viewer_fit: the given objects and points contribute no bounding volume." );
        // preciseFit...ToScreenBorder, animated unless seconds = 0; during an animation, from its target
        const auto camera = vp.getCameraAnimationTarget() ? *vp.getCameraAnimationTarget() : vp.getParameters();
        Box3f sceneBox;
        vp.animateCamera( box.valid() ? vp.calcPreciseFitBoxParameters( camera, { box, factor }, &sceneBox )
            : vp.calcPreciseFitDataParameters( camera, { factor }, &sceneBox ), seconds, sceneBox );
        return {};
    } );
    MR_RETURN_IF_UNEXPECTED( done )
    return finishAfterCameraAnimation( vid, seconds, std::move( onDone ) );
}

static Expected<void> mcpViewerSetupCamera( const nlohmann::json& args, OnToolDone onDone )
{
    MR_TRY_ASSIGN( forward, readVec<Vector3f>( args.at( "forwardDir" ), "forwardDir" ) );
    MR_TRY_ASSIGN( upRaw, readVec<Vector3f>( args.at( "upDir" ), "upDir" ) );

    if ( forward.lengthSq() < 1e-12f )
        return unexpected( "`forwardDir` must be non-zero." );
    const Vector3f fwdN = forward.normalized();

    // Orthogonalize upDir against forwardDir (Gram-Schmidt). cameraLookAlong asserts they are
    // perpendicular, so callers shouldn't have to compute it exactly.
    Vector3f up = upRaw - fwdN * dot( fwdN, upRaw );
    if ( up.lengthSq() < 1e-12f )
        return unexpected( "`upDir` is parallel to `forwardDir`; provide a non-parallel up vector." );
    up = up.normalized();

    const std::string fit = args.value( "fit", std::string( "visible" ) );
    std::optional<FitMode> fitMode;
    if ( fit == "visible" )
        fitMode = FitMode::Visible;
    else if ( fit == "selected" )
        fitMode = FitMode::SelectedObjects;
    const float factor = args.value( "factor", 1.0f );
    MR_TRY_ASSIGN( seconds, readAnimationSeconds( args ) );

    ViewportId vid;
    auto done = runOnMainThread( [&]
    {
        auto& vp = getViewerInstance().viewport();
        vid = vp.id;
        // cameraLookAlong and preciseFitDataToScreenBorder, animated unless seconds = 0; during an animation, from its target
        auto camera = vp.getCameraAnimationTarget() ? *vp.getCameraAnimationTarget() : vp.getParameters();
        camera.cameraTrackballAngle = Quaternionf( lookAt( fwdN, Vector3f{}, up ).A );
        Box3f sceneBox;
        // snapView=false keeps the user's direction.
        if ( fitMode )
            camera = vp.calcPreciseFitDataParameters( camera, { factor, false, *fitMode }, &sceneBox );
        vp.animateCamera( camera, seconds, sceneBox );
    } );
    MR_RETURN_IF_UNEXPECTED( done )
    return finishAfterCameraAnimation( vid, seconds, std::move( onDone ) );
}

static Expected<nlohmann::json> mcpViewerSetBackground( const nlohmann::json& args )
{
    std::optional<Color> color;
    if ( args.contains( "color" ) )
        color = parseColor( args["color"] );

    // the image is loaded outside the GUI thread; empty optional removes it
    std::optional<std::optional<Viewport::BackgroundTexture>> texture;
    if ( const auto path = args.value( "imagePath", std::string() ); !path.empty() )
    {
        auto& bg = texture.emplace().emplace();
        const auto mode = args.value( "stretchMode", std::string( "fill" ) );
        constexpr std::array<std::string_view, 4> modes{ "none", "stretch", "fit", "fill" }; // StretchMode order
        bg.stretchMode = Viewport::BackgroundTexture::StretchMode( std::find( modes.begin(), modes.end(), mode ) - modes.begin() );
        if ( args.contains( "startPos" ) )
        {
            MR_TRY_ASSIGN( startPos, readVec<Vector2f>( args["startPos"], "startPos" ) );
            bg.startPos = startPos;
        }
        if ( args.contains( "scaling" ) )
        {
            MR_TRY_ASSIGN( scaling, readVec<Vector2f>( args["scaling"], "scaling" ) );
            bg.scaling = scaling;
        }
        if ( !( bg.scaling.x > 0 && bg.scaling.y > 0 ) )
            return unexpected( "`scaling` must be positive." );
        MR_TRY_ASSIGN( image, ImageLoad::fromAnySupportedFormat( pathFromUtf8( path ) ) );
        static_cast<Image&>( bg.texture ) = std::move( image );
        bg.texture.filter = FilterType::Linear;
    }
    else if ( args.contains( "stretchMode" ) || args.contains( "startPos" ) || args.contains( "scaling" ) )
        return unexpected( "`stretchMode`, `startPos` and `scaling` need a non-empty `imagePath`." );
    else if ( args.contains( "imagePath" ) )
        texture.emplace();

    auto done = runOnMainThread( [&]
    {
        auto& viewer = getViewerInstance();
        auto rest = viewer.getPresentViewports();
        for ( ViewportId vid : viewer.getPresentViewports() )
        {
            rest.set( vid, false );
            if ( color )
                viewer.viewport( vid ).setBackgroundColor( *color );
            if ( texture ) // the image is moved into the last viewport, not copied
                viewer.viewport( vid ).setBackgroundTexture( rest.empty() ? std::move( *texture ) : *texture );
        }
    } );
    MR_RETURN_IF_UNEXPECTED( done )
    return nlohmann::json::object();
}

static Expected<nlohmann::json> mcpViewerGetCamera( const nlohmann::json& )
{
    return runOnMainThread( [&]() -> Expected<nlohmann::json>
    {
        const auto& vp = getViewerInstance().viewport();
        const auto vec = []( const Vector3f& v ) { return nlohmann::json::array( { v.x, v.y, v.z } ); };
        const auto& params = vp.getParameters();
        return nlohmann::json::object( {
            { "forwardDir",   vec( -vp.getBackwardDirection() ) },
            { "upDir",        vec( vp.getUpDirection() ) },
            { "position",     vec( vp.getCameraPoint() ) },
            { "target",       vec( -params.cameraTranslation ) },
            { "orthographic", params.orthographic },
            { "zoom",         params.cameraZoom },
            { "viewAngle",    params.cameraViewAngle },
        } );
    } );
}

// the common part of `viewer_captureScreenshot` and `viewer_saveScreenshot`, whose result `toJson` makes from the image
static Expected<void> takeScreenshot( const char* toolId, const nlohmann::json& args, std::function<Expected<nlohmann::json>( const Image& )> toJson, OnToolDone onDone )
{
    MR_RETURN_IF_UNEXPECTED( requireOpenGL( toolId ) )
    const bool includeUi = args.value( "includeUi", true );
    const int width = args.value( "width", 0 );
    const int height = args.value( "height", 0 );
    if ( width < 0 || height < 0 )
        return unexpected( "`width` and `height` must be non-negative." );
    const bool transparentBg = args.value( "transparentBg", false );

    if ( includeUi )
    {
        // captureUIScreenShot is async — it queues onto the GUI thread and fires the callback after the next frame
        struct Capture
        {
            Image img;
            std::atomic<bool> done{ false };
        };
        auto capture = std::make_shared<Capture>(); // outlives this call if the main thread is busy
        // queued from the main thread, so it runs in the same pass; a closed command loop drops it silently otherwise
        MR_RETURN_IF_UNEXPECTED( runOnMainThread( [&] { getViewerInstance().captureUIScreenShot( [capture]( const Image& i ) { capture->img = i; capture->done = true; } ); } ) )
        return finishByPolling( [capture, toJson = std::move( toJson ), deadline = std::chrono::steady_clock::now() + cMainThreadTimeout]()
            -> Expected<std::optional<nlohmann::json>>
        {
            if ( capture->done )
            {
                MR_TRY_ASSIGN( res, toJson( capture->img ) );
                return res;
            }
            if ( std::chrono::steady_clock::now() > deadline )
                return unexpected( busyError( fmt::format( "The main thread is busy: it did not capture the screenshot within {} seconds", cMainThreadTimeout.count() ) ) );
            return std::nullopt;
        }, std::move( onDone ) );
    }

    MR_TRY_ASSIGN( img, runOnMainThread( [&]() -> Expected<Image> { return getViewerInstance().captureSceneScreenShot( { width, height }, transparentBg ); } ) );
    MR_TRY_ASSIGN( res, toJson( img ) );
    onDone( std::move( res ) );
    return {};
}

static Expected<void> mcpViewerSaveScreenshot( const nlohmann::json& args, OnToolDone onDone )
{
    const auto path = pathFromUtf8( args.at( "filePath" ).get<std::string>() );
    return takeScreenshot( "viewer_saveScreenshot", args, [path] ( const Image& img ) -> Expected<nlohmann::json>
    {
        MR_RETURN_IF_UNEXPECTED( ImageSave::toAnySupportedFormat( img, path ) )
        return nlohmann::json::object( {
            { "path",   utf8string( path ) },
            { "width",  img.resolution.x },
            { "height", img.resolution.y },
        } );
    }, std::move( onDone ) );
}

static Expected<nlohmann::json> screenshotToJson( const Image& img )
{
    UniqueTemporaryFolder tmp{};
    if ( !tmp )
        return unexpected( "Cannot create temporary folder" );
    const std::filesystem::path path = tmp / "screenshot.png";
    MR_RETURN_IF_UNEXPECTED( ImageSave::toAnySupportedFormat( img, path ) )
    std::ifstream in( path, std::ios::binary );
    const auto bytes = readCharBuffer( in );
    if ( !bytes )
        return unexpected( fmt::format( "Could not read back temp file {}", utf8string( path ) ) );

    // MCP image content block + structured {width, height}.
    return nlohmann::json{
        { "content", nlohmann::json::array( {
            {
                { "type", "image" },
                { "data", encode64( ( const std::uint8_t* )bytes->data(), bytes->size() ) },
                { "mimeType", "image/png" },
            },
        } ) },
        { "structuredContent", { { "width", img.resolution.x }, { "height", img.resolution.y } } },
    };
}

static Expected<void> mcpViewerCaptureScreenshot( const nlohmann::json& args, OnToolDone onDone )
{
    if ( args.contains( "filePath" ) ) // this tool accepted it before
        return unexpected( "`viewer_captureScreenshot` does not write files, pass `filePath` to `viewer_saveScreenshot`." );
    return takeScreenshot( "viewer_captureScreenshot", args, screenshotToJson, std::move( onDone ) );
}

// viewer events with pauses and waits for the UI between them
class InputSequence
{
public:
    InputSequence( float intervalSeconds, OnToolDone onDone )
        : interval_( std::lround( intervalSeconds * 1e6f ) ), onDone_( std::move( onDone ) ) {}

    void event( std::string name, ViewerEventCallback cb ) { steps_.push_back( { StepType::Event, std::move( name ), std::move( cb ) } ); }

    void pause()
    {
        if ( interval_.count() > 0 )
            steps_.push_back( { StepType::Pause } );
    }

    void waitFrames() { steps_.push_back( { StepType::WaitFrames } ); }

    // the events are queued in order even if the main thread gets busy, then only waiting for it stops
    static void send( const std::shared_ptr<InputSequence>& self )
    {
        callRepeatedly( [self]
        {
            while ( self->nextStep_ < self->steps_.size() )
            {
                auto& step = self->steps_[self->nextStep_++];
                if ( step.type == StepType::Event )
                    getViewerInstance().emplaceEvent( std::move( step.name ), std::move( step.cb ) );
                else if ( step.type == StepType::Pause )
                    return true;
                else if ( self->busy_ && self->busy_->empty() )
                {
                    waitFramesAfterInput( [self] ( Expected<std::string> busy )
                    {
                        self->busy_ = std::move( busy );
                        send( self );
                    } );
                    return false;
                }
            }
            self->onDone_( inputResult( std::move( self->busy_ ) ) );
            return false;
        }, self->interval_ );
    }

private:
    enum class StepType { Event, Pause, WaitFrames };
    struct Step
    {
        StepType type;
        std::string name = {};
        ViewerEventCallback cb = {};
    };
    std::vector<Step> steps_;
    size_t nextStep_ = 0;
    std::chrono::microseconds interval_;
    Expected<std::string> busy_;
    OnToolDone onDone_;
};

static Expected<void> mcpViewerSendMouseEvent( const nlohmann::json& args, OnToolDone onDone )
{
    MR_RETURN_IF_UNEXPECTED( requireOpenGL( "viewer_sendMouseEvent" ) )
    const std::string type = args.at( "type" ).get<std::string>();
    MR_TRY_ASSIGN( mods, parseModifiers( args ) );
    auto& v = getViewerInstance();

    // the events of `path` and of scroll `steps` are sent `interval` seconds apart, so a drag or a zoom looks smooth
    std::vector<Vector2i> path;
    if ( args.contains( "path" ) )
        for ( const auto& p : args["path"] )
        {
            MR_TRY_ASSIGN( f, readVec<Vector2f>( p, "path[i]" ) );
            path.emplace_back( int( std::lround( f.x ) ), int( std::lround( f.y ) ) );
        }
    const int steps = args.value( "steps", 1 );
    if ( steps < 1 )
        return unexpected( "`steps` must be at least 1." );
    const float interval = args.value( "interval", 1 / 60.f );
    if ( !( interval >= 0 && interval <= 1 ) )
        return unexpected( "`interval` must be in [0, 1] seconds." );
    if ( float( path.size() + steps - 1 ) * interval > 30 )
        return unexpected( "The events would take more than 30 seconds: send fewer `path` points or `steps`, or a shorter `interval`." );
    if ( !path.empty() && type != "move" && type != "drag" )
        return unexpected( "`path` is accepted only with `move` and `drag`." );
    if ( steps > 1 && type != "scroll" )
        return unexpected( "`steps` is accepted only with `scroll`." );
    if ( type != "move" && type != "scroll" && !args.contains( "button" ) )
        return unexpected( fmt::format( "`{}` requires `button` (`left`/`right`/`middle`).", type ) );

    // mouseMove between hover-resolve and click matters for many plugins; follow the pattern used
    // by Python UI tests in test_ui/scenarios/scenario_helpers.py.
    const bool hasXY = args.contains( "x" ) && args.contains( "y" );
    InputSequence seq( interval, std::move( onDone ) );
    // ImGui widgets see the modifiers during this call's events too, e.g. Ctrl+click in the scene list
    if ( mods )
        seq.event( "mcp hold modifiers", [mods] { setImGuiModifiers( gKeyboardMods | mods ); } );
    auto addMove = [&] ( Vector2i p )
    {
        seq.event( "mcp mouseMove", [&v, p]
        {
            // otherwise a focused window ignores this position in the UI, if the real cursor is outside of it:
            // ImGui takes the position of the real cursor in each frame, and in the browser it takes no mouse input at all
            if ( !v.mouseController().isCursorInside() )
                v.signals().cursorEntranceSignal( true );
            ImGui_ImplGlfw_CursorEnterCallback( v.window, GLFW_TRUE );
            v.mouseMove( p.x, p.y );
        } );
    };
    auto addMoves = [&] ( size_t first ) // through the points of `path` from `first`, then waits for the UI
    {
        for ( size_t i = first; i < path.size(); ++i )
        {
            if ( i > 0 )
                seq.pause();
            addMove( path[i] );
        }
        seq.waitFrames();
    };
    auto addMoveToXY = [&]
    {
        addMove( { args.at( "x" ).get<int>(), args.at( "y" ).get<int>() } );
        seq.waitFrames();
    };
    auto addButton = [&] ( bool down, MouseButton btn )
    {
        if ( down )
            seq.event( "mcp mouseDown", [&v, btn, mods]{ v.mouseDown( btn, mods | gKeyboardMods ); } );
        else
            seq.event( "mcp mouseUp", [&v, btn, mods]{ v.mouseUp( btn, mods | gKeyboardMods ); } );
        seq.waitFrames();
    };

    if ( type == "move" )
    {
        if ( !path.empty() )
            addMoves( 0 );
        else if ( hasXY )
            addMoveToXY();
        else
            return unexpected( "`move` requires `x` and `y`, or `path`." );
    }
    else if ( type == "scroll" )
    {
        if ( !args.contains( "scrollDelta" ) )
            return unexpected( "`scroll` requires `scrollDelta` (positive = scroll up)." );
        const float delta = args["scrollDelta"].get<float>();
        for ( int i = 0; i < steps; ++i )
        {
            if ( i > 0 )
                seq.pause();
            seq.event( "mcp mouseScroll", [&v, delta]{ v.mouseScroll( delta ); } );
        }
        seq.waitFrames();
    }
    else if ( type == "drag" )
    {
        if ( path.size() < 2 )
            return unexpected( "`drag` requires `path` with at least 2 points." );
        const auto btn = parseMouseButton( args["button"].get<std::string>() );
        addMove( path.front() );
        seq.waitFrames();
        addButton( true, btn );
        addMoves( 1 );
        addButton( false, btn );
    }
    else // `down`, `up` or `click`
    {
        const auto btn = parseMouseButton( args["button"].get<std::string>() );
        if ( hasXY )
            addMoveToXY();
        if ( type == "down" || type == "click" )
            addButton( true, btn );
        if ( type == "up" || type == "click" )
            addButton( false, btn );
    }
    if ( mods )
        seq.event( "mcp release modifiers", [] { setImGuiModifiers( gKeyboardMods ); } );
    InputSequence::send( std::make_shared<InputSequence>( std::move( seq ) ) );
    return {};
}

static Expected<void> mcpViewerSendKeyboardEvent( const nlohmann::json& args, OnToolDone onDone )
{
    MR_RETURN_IF_UNEXPECTED( requireOpenGL( "viewer_sendKeyboardEvent" ) )
    const std::string type = args.at( "type" ).get<std::string>();
    const std::string keyStr = args.at( "key" ).get<std::string>();
    MR_TRY_ASSIGN( mods, parseModifiers( args ) );
    auto& v = getViewerInstance();

    if ( type == "press" )
    {
        // keyPressed takes a unicode codepoint (text-input semantics). Require a single-char string;
        // decoding full UTF-8 is out of scope for v1.
        if ( keyStr.size() != 1 || !std::isprint( static_cast<unsigned char>( keyStr[0] ) ) )
            return unexpected( "`press` requires a single printable ASCII character as `key` (for text input)." );
        const unsigned int unicode = static_cast<unsigned char>( keyStr[0] );
        v.emplaceEvent( "mcp keyPressed", [&v, unicode, mods]{ v.keyPressed( unicode, mods | gKeyboardMods ); } );
    }
    else // `down`, `up` or `repeat`
    {
        MR_TRY_ASSIGN( glfwKey, parseKey( keyStr ) );
        // a modifier key stays held, also for ImGui widgets and later mouse and key events, until its `up`
        if ( const auto mod = ShortcutManager::parseModifier( keyStr ); mod && type != "repeat" )
            v.emplaceEvent( "mcp key modifiers", [mod = *mod, down = type == "down"]
                { setImGuiModifiers( gKeyboardMods = down ? gKeyboardMods | mod : gKeyboardMods & ~mod ); } );
        if ( type == "down" )
            v.emplaceEvent( "mcp keyDown", [&v, glfwKey, mods]{ v.keyDown( glfwKey, mods | gKeyboardMods ); } );
        else if ( type == "up" )
            v.emplaceEvent( "mcp keyUp", [&v, glfwKey, mods]{ v.keyUp( glfwKey, mods | gKeyboardMods ); } );
        else
            v.emplaceEvent( "mcp keyRepeat", [&v, glfwKey, mods]{ v.keyRepeat( glfwKey, mods | gKeyboardMods ); } );
    }
    return finishAfterInput( [] { return nlohmann::json::object(); }, std::move( onDone ) );
}

static Expected<void> mcpViewerSendDragDropEvent( const nlohmann::json& args, OnToolDone onDone )
{
    MR_RETURN_IF_UNEXPECTED( requireOpenGL( "viewer_sendDragDropEvent" ) )
    const std::string type = args.at( "type" ).get<std::string>();
    const bool hasXY = args.contains( "x" ) && args.contains( "y" );
    if ( type == "over" && !hasXY )
        return unexpected( "`over` requires `x` and `y`." );
    if ( type == "drop" && !args.contains( "paths" ) )
        return unexpected( "`drop` requires `paths`." );
    std::vector<std::filesystem::path> paths;
    if ( type == "drop" )
        for ( const auto& p : args.at( "paths" ) )
            paths.push_back( pathFromUtf8( p.get<std::string>() ) );

    auto& v = getViewerInstance();
    // an entrance resets the drag position, so `enter` sends it before the `over`
    auto entrance = [&] { v.emplaceEvent( "mcp drag entrance", [&v, entered = type == "enter"] { v.signals().dragEntranceSignal( entered ); } ); };
    if ( type == "enter" )
        entrance();
    if ( hasXY ) // the drop lands at the last drag-over position, see MouseController::preDragDrop_
        v.emplaceEvent( "mcp drag over", [&v, x = args["x"].get<int>(), y = args["y"].get<int>()] { v.signals().dragOverSignal( x, y ); } );
    if ( type == "drop" )
        v.emplaceEvent( "mcp drop", [&v, paths = std::move( paths )] { v.dragDrop( paths ); } );
    else if ( type == "leave" )
        entrance();
    return finishAfterInput( [] { return nlohmann::json::object(); }, std::move( onDone ) );
}

static Expected<void> mcpViewerSendTouchpadEvent( const nlohmann::json& args, OnToolDone onDone )
{
    MR_RETURN_IF_UNEXPECTED( requireOpenGL( "viewer_sendTouchpadEvent" ) )
    const std::string gesture = args.at( "gesture" ).get<std::string>();
    const std::string phase = args.at( "phase" ).get<std::string>();
    const int i = phase == "begin" ? 0 : phase == "update" ? 1 : 2;
    const float angle = args.value( "angle", 0.f ), dx = args.value( "dx", 0.f ), dy = args.value( "dy", 0.f ), scale = args.value( "scale", 1.f );
    const bool kinetic = args.value( "kinetic", false );

    auto& v = getViewerInstance();
    std::array<ViewerEventCallback, 3> events;
    if ( gesture == "rotate" )
        events = { [&v] { v.touchpadRotateGestureBegin(); }, [&v, angle] { v.touchpadRotateGestureUpdate( angle ); }, [&v] { v.touchpadRotateGestureEnd(); } };
    else if ( gesture == "swipe" )
        events = { [&v] { v.touchpadSwipeGestureBegin(); }, [&v, dx, dy, kinetic] { v.touchpadSwipeGestureUpdate( dx, dy, kinetic ); }, [&v] { v.touchpadSwipeGestureEnd(); } };
    else // `zoom`
        events = { [&v] { v.touchpadZoomGestureBegin(); }, [&v, scale, kinetic] { v.touchpadZoomGestureUpdate( scale, kinetic ); }, [&v] { v.touchpadZoomGestureEnd(); } };
    v.emplaceEvent( "mcp touchpad " + gesture + " " + phase, std::move( events[i] ) );
    return finishAfterInput( [] { return nlohmann::json::object(); }, std::move( onDone ) );
}

#ifndef __EMSCRIPTEN__ // the main loop never ends there
static Expected<nlohmann::json> mcpViewerShutdown( const nlohmann::json& args )
{
    const auto savePath = pathFromUtf8( args.at( "saveScenePath" ).get<std::string>() );
    return runOnMainThread( [&]() -> Expected<nlohmann::json>
    {
        // a running operation may still use the scene objects
        if ( ProgressBar::isOrdered() )
            return unexpected( "viewer_shutdown: an operation is in progress, see `ui_progressStatus`" );
        if ( !savePath.empty() )
        {
            MR_RETURN_IF_UNEXPECTED( ObjectSave::toAnySupportedSceneFormat( SceneRoot::get(), savePath,
                { { .lengthUnit = UnitSettings::getActualModelLengthUnit() } } ) )
        }
        // not interruptible: no save prompt for MCP
        MR::getViewerInstance().stopEventLoop( 0, false );
        return nlohmann::json::object();
    } );
}
#endif

static constexpr std::string_view kScreenshotOptions =
    "Default (`includeUi: true`) captures the whole window including panels, ribbon, and dialogs; set "
    "`includeUi: false` to capture only the 3D viewport. "
    "For the 3D-only mode, optional `width`/`height` request a specific resolution (zero or missing = "
    "current viewport size) and `transparentBg` (default false) omits the background — these options "
    "are ignored when `includeUi` is true (window capture always uses the current framebuffer with its "
    "normal background). "
    "Not available in -noWindow mode.";

MR_ON_INIT{
    Server& server = getDefaultServer();

    static const auto screenshotInputSchema = []
    {
        return Schema::Object{}
            .addMemberOpt( "includeUi",     Schema::Bool{} )
            .addMemberOpt( "width",         Schema::Number{} )
            .addMemberOpt( "height",        Schema::Number{} )
            .addMemberOpt( "transparentBg", Schema::Bool{} );
    };

    server.addTool(
        /*id*/  "viewer_fit",
        /*name*/"Fit camera to scene or a subset",
        /*desc*/"Frame a set of objects and/or world-space points in the active viewport. Pass `objectIds` (scene-object "
                "ids from `scene_listObjectTree`) and/or `points` (3-element `[x,y,z]` arrays). If both are present, "
                "their bounding volumes are unioned. If neither is given, fits the whole scene (same as the UI's "
                "\"Fit\" action). `factor` (default 1.0) controls framing margin — higher means more screen coverage. "
                "The camera angle is preserved (no canonical-view snapping). "
                "`animationSeconds` (default 0, at most 10) moves the camera smoothly to the new view during that time; "
                "the call returns when it has arrived.",
        /*input_schema*/Schema::Object{}
            .addMemberOpt( "objectIds", Schema::Array( Schema::Number{} ) )
            .addMemberOpt( "points",    Schema::Array( Schema::Base( vecSchema<Vector3f>() ) ) )
            .addMemberOpt( "factor",    Schema::Number{} )
            .addMemberOpt( "animationSeconds", Schema::Number{} ),
        /*output_schema*/Schema::Object{},
        /*func*/mcpViewerFit,
        /*effect*/ToolEffect::NonDestructive
    );

    server.addTool(
        /*id*/  "viewer_setupCamera",
        /*name*/"Set camera forward and up directions",
        /*desc*/"Point the camera along `forwardDir` (a world-space direction vector pointing from the camera toward "
                "the subject). `upDir` sets the screen-up direction; it is automatically orthogonalized against "
                "`forwardDir`, so it does not have to be exactly perpendicular, but it must not be parallel. "
                "`fit` (default `visible`) refits the camera after reorientation: `visible` fits the geometry of all "
                "visible objects, `selected` fits the selected objects, `none` keeps the zoom and the camera's distance "
                "to the point it looks at, `target` from `viewer_getCamera` (the camera turns around that point, so "
                "its position still changes). "
                "The fit uses the geometry itself, so it frames tighter than `viewer_fit` with `objectIds`, which "
                "fits the objects' bounding boxes. `factor` (default 1.0) is the same framing margin as in `viewer_fit`. "
                "`animationSeconds` (default 0, at most 10) turns and moves the camera smoothly to the new view during that time; "
                "the call returns when it has arrived.",
        /*input_schema*/Schema::Object{}
            .addMember(    "forwardDir", vecSchema<Vector3f>() )
            .addMember(    "upDir",      vecSchema<Vector3f>() )
            .addMemberOpt( "fit",        Schema::String( std::vector<std::string>{ "visible", "selected", "none" } ) )
            .addMemberOpt( "factor",     Schema::Number{} )
            .addMemberOpt( "animationSeconds", Schema::Number{} ),
        /*output_schema*/Schema::Object{},
        /*func*/mcpViewerSetupCamera,
        /*effect*/ToolEffect::NonDestructive
    );

    server.addTool(
        /*id*/  "viewer_setBackground",
        /*name*/"Set viewport background",
        /*desc*/"Change the background of all viewports: the color, the image or both; what is not given stays. `color` is "
                "`[r, g, b]` or `[r, g, b, a]` floats in [0, 1]. `imagePath` loads an image file (e.g. PNG or JPEG) drawn over "
                "the color and below the scene; an empty string removes the image. Only with a non-empty `imagePath`, "
                "`stretchMode` (default `fill`) is `fill` (covers the viewport, centered and cropped), `fit` (the whole image in "
                "the center, the color around it), `stretch` (covers the viewport exactly, the aspect ratio is not kept) or "
                "`none`: then `startPos` `[x, y]` (default `[0, 0]`) places the image's upper-left corner in framebuffer pixels "
                "from the viewport's upper-left corner, Y down, and `scaling` `[sx, sy]` (default `[1, 1]`, positive) is the size "
                "of an image pixel in framebuffer pixels. The image is not saved anywhere.",
        /*input_schema*/Schema::Object{}
            .addMemberOpt( "color",       colorSchema() )
            .addMemberOpt( "imagePath",   Schema::String{} )
            .addMemberOpt( "stretchMode", Schema::String( std::vector<std::string>{ "fill", "fit", "stretch", "none" } ) )
            .addMemberOpt( "startPos",    vecSchema<Vector2f>() )
            .addMemberOpt( "scaling",     vecSchema<Vector2f>() ),
        /*output_schema*/Schema::Object{},
        /*func*/mcpViewerSetBackground,
        /*effect*/ToolEffect::NonDestructive
    );

    server.addTool(
        /*id*/  "viewer_getCamera",
        /*name*/"Get camera state",
        /*desc*/"Read the active viewport's camera. `forwardDir` and `upDir` are unit world-space vectors in the same "
                "convention as `viewer_setupCamera` accepts, so passing them back with `fit: none` restores the "
                "orientation. `position` is the camera point in world space; `target` is the world point at the center "
                "of the view, which the camera turns around in `viewer_setupCamera` with `fit: none` (keeping its distance "
                "to it). `orthographic` is the projection mode, "
                "`zoom` is the camera zoom factor and `viewAngle` the vertical field of view in degrees.",
        /*input_schema*/Schema::Object{},
        /*output_schema*/Schema::Object{}
            .addMember( "forwardDir",   vecSchema<Vector3f>() )
            .addMember( "upDir",        vecSchema<Vector3f>() )
            .addMember( "position",     vecSchema<Vector3f>() )
            .addMember( "target",       vecSchema<Vector3f>() )
            .addMember( "orthographic", Schema::Bool{} )
            .addMember( "zoom",         Schema::Number{} )
            .addMember( "viewAngle",    Schema::Number{} ),
        /*func*/mcpViewerGetCamera,
        /*effect*/ToolEffect::ReadOnly
    );

    server.addTool(
        /*id*/  "viewer_captureScreenshot",
        /*name*/"Capture viewport screenshot",
        /*desc*/"Render the viewer to a PNG, returned inline as an MCP image content block; `structuredContent` carries "
                "`{width, height}`. To write a file instead, use `viewer_saveScreenshot`. " + std::string( kScreenshotOptions ),
        /*input_schema*/screenshotInputSchema(),
        /*output_schema*/Schema::Object{}
            .addMember( "width",  Schema::Number{} )
            .addMember( "height", Schema::Number{} ),
        /*func*/mcpViewerCaptureScreenshot,
        /*effect*/ToolEffect::ReadOnly
    );

    server.addTool(
        /*id*/  "viewer_saveScreenshot",
        /*name*/"Save viewport screenshot to file",
        /*desc*/"Render the viewer to an image file at `filePath` (server-side path; format selected by extension, e.g. `.png`; "
                "an existing file is overwritten). Returns `{path, width, height}`. " + std::string( kScreenshotOptions ),
        /*input_schema*/screenshotInputSchema().addMember( "filePath", Schema::String{} ),
        /*output_schema*/Schema::Object{}
            .addMember( "path",   Schema::String{} )
            .addMember( "width",  Schema::Number{} )
            .addMember( "height", Schema::Number{} ),
        /*func*/mcpViewerSaveScreenshot
    );

    server.addTool(
        /*id*/  "viewer_sendMouseEvent",
        /*name*/"Inject a mouse event",
        /*desc*/"Queue a mouse event on the viewer's event loop. `type` is one of `down`, `up`, `click`, `move`, `drag`, `scroll`. "
                "`button` is `left`/`right`/`middle` (required for `down`/`up`/`click`/`drag`). `x`/`y` are window pixels, "
                "top-left origin (required for `move` without `path`; optional for `down`/`up`/`click` — if given, a mouseMove is "
                "sent first so hover state resolves before the button event). `scrollDelta` is required for `scroll` "
                "(positive = scroll up). "
                "Smooth motion in one call: `move` with `path` (an array of `[x, y]`) goes through every point; `drag` presses "
                "`button` at the first point of `path`, moves through the others and releases it at the last; `scroll` with "
                "`steps` sends `scrollDelta` that many times. These events are `interval` seconds apart (default 1/60, at most 1), "
                "and the whole sequence may take at most 30 seconds. `modifiers` is an array of any of `ctrl`/`shift`/`alt`/`super`, held during this "
                "call's events, also for UI widgets (e.g. Ctrl+click in the scene list), in addition to the modifier keys "
                "held by `viewer_sendKeyboardEvent` `down` (e.g. Ctrl during a drag, until its `up`). "
                "`click` is shorthand for `down` + `up` at the same position. "
                "Waits until the UI has processed the events, at most 20 seconds; if an action they started keeps "
                "MeshInspector busy longer, returns `busy` with an explanation, see `ui_progressStatus`. "
                "Not available in -noWindow mode.",
        /*input_schema*/Schema::Object{}
            .addMember(    "type",        Schema::String( std::vector<std::string>{ "down", "up", "click", "move", "drag", "scroll" } ) )
            .addMemberOpt( "button",      Schema::String( std::vector<std::string>{ "left", "right", "middle" } ) )
            .addMemberOpt( "x",           Schema::Number{} )
            .addMemberOpt( "y",           Schema::Number{} )
            .addMemberOpt( "scrollDelta", Schema::Number{} )
            .addMemberOpt( "path",        Schema::Array( Schema::Base( vecSchema<Vector2f>() ) ) )
            .addMemberOpt( "steps",       Schema::Number{} )
            .addMemberOpt( "interval",    Schema::Number{} )
            .addMemberOpt( "modifiers",   Schema::Array( Schema::String{} ) ),
        /*output_schema*/Schema::Object{}.addMemberOpt( "busy", Schema::String{} ),
        /*func*/mcpViewerSendMouseEvent
    );

    server.addTool(
        /*id*/  "viewer_sendKeyboardEvent",
        /*name*/"Inject a keyboard event",
        /*desc*/"Queue a keyboard event on the viewer's event loop. `type` is one of `down`, `up`, `press`, `repeat`. "
                "`key` is either a single printable character (e.g. `\"a\"`, `\"A\"`, `\"5\"`) or a named key "
                "(`Escape`, `Enter`, `Space`, `Tab`, `Backspace`, `Delete`, `Home`, `End`, `PageUp`, `PageDown`, "
                "`ArrowUp`/`ArrowDown`/`ArrowLeft`/`ArrowRight`, `F1`…`F25`) or a modifier key (`Ctrl`/`Shift`/`Alt`/`Super`: "
                "the left one; `down` holds it until its `up`, for UI widgets and later mouse and key events too). "
                "`press` is for text input — it emits a "
                "unicode character event and requires a single printable character. `down`/`up`/`repeat` send raw "
                "key events (use these for shortcuts like Ctrl+S, or for keys that don't produce text). `modifiers` "
                "is an array of any of `ctrl`/`shift`/`alt`/`super`. "
                "Waits until the UI has processed the event, at most 20 seconds; if an action it started keeps "
                "MeshInspector busy longer, returns `busy` with an explanation, see `ui_progressStatus`. "
                "Not available in -noWindow mode.",
        /*input_schema*/Schema::Object{}
            .addMember(    "type",      Schema::String( std::vector<std::string>{ "down", "up", "press", "repeat" } ) )
            .addMember(    "key",       Schema::String{} )
            .addMemberOpt( "modifiers", Schema::Array( Schema::String{} ) ),
        /*output_schema*/Schema::Object{}.addMemberOpt( "busy", Schema::String{} ),
        /*func*/mcpViewerSendKeyboardEvent
    );

    server.addTool(
        /*id*/  "viewer_sendDragDropEvent",
        /*name*/"Inject a file drag-and-drop event",
        /*desc*/"Queue an event of files dragged from the OS over the viewer's window, as the OS sends it. `type` is one of "
                "`enter` (a drag enters the window), `over` (it moves to `x`/`y`), `leave` (it leaves without dropping), "
                "`drop` (drops `paths`, an array of file paths). `x`/`y` are window pixels, top-left origin, as in "
                "`viewer_sendMouseEvent`: required for `over`; with any other `type` an `over` to them is sent too. "
                "The drop lands where the last `over` was, e.g. on the scene list (files are added) or on the viewport "
                "(the scene is replaced); a mouse move in between forgets that position. Between `enter` and "
                "`drop`/`leave` the drop zones are highlighted. "
                "Waits until the UI has processed the events, at most 20 seconds; if an action they started keeps "
                "MeshInspector busy longer, returns `busy` with an explanation, see `ui_progressStatus`. "
                "Not available in -noWindow mode.",
        /*input_schema*/Schema::Object{}
            .addMember(    "type",  Schema::String( std::vector<std::string>{ "enter", "over", "leave", "drop" } ) )
            .addMemberOpt( "x",     Schema::Number{} )
            .addMemberOpt( "y",     Schema::Number{} )
            .addMemberOpt( "paths", Schema::Array( Schema::String{} ) ),
        /*output_schema*/Schema::Object{}.addMemberOpt( "busy", Schema::String{} ),
        /*func*/mcpViewerSendDragDropEvent
    );

    server.addTool(
        /*id*/  "viewer_sendTouchpadEvent",
        /*name*/"Inject a touchpad gesture event",
        /*desc*/"Queue a touchpad gesture event, as a precision touchpad or a Mac trackpad sends it. `gesture` is `rotate` "
                "(two fingers turning), `swipe` (two fingers moving) or `zoom` (pinch); `phase` is `begin`, `update` or `end`: "
                "send one `begin`, any number of `update`s, one `end`. `begin` acts on the viewport under the mouse, so send a "
                "`viewer_sendMouseEvent` `move` there first. `update` takes: for `rotate`, `angle` in radians since `begin`; "
                "for `swipe`, the move `dx`/`dy` in pixels since the previous `update`; for `zoom`, `scale` relative to "
                "`begin` (1 = unchanged, above 1 zooms in). `kinetic` (default false) marks momentum `update`s sent after "
                "the fingers left the touchpad (ignored by default settings). "
                "Waits until the UI has processed the event, at most 20 seconds; if an action it started keeps "
                "MeshInspector busy longer, returns `busy` with an explanation, see `ui_progressStatus`. "
                "Not available in -noWindow mode.",
        /*input_schema*/Schema::Object{}
            .addMember(    "gesture", Schema::String( std::vector<std::string>{ "rotate", "swipe", "zoom" } ) )
            .addMember(    "phase",   Schema::String( std::vector<std::string>{ "begin", "update", "end" } ) )
            .addMemberOpt( "angle",   Schema::Number{} )
            .addMemberOpt( "dx",      Schema::Number{} )
            .addMemberOpt( "dy",      Schema::Number{} )
            .addMemberOpt( "scale",   Schema::Number{} )
            .addMemberOpt( "kinetic", Schema::Bool{} ),
        /*output_schema*/Schema::Object{}.addMemberOpt( "busy", Schema::String{} ),
        /*func*/mcpViewerSendTouchpadEvent,
        /*effect*/ToolEffect::NonDestructive
    );

#ifndef __EMSCRIPTEN__
    server.addTool(
        /*id*/  "viewer_shutdown",
        /*name*/"Close MeshInspector",
        /*desc*/"Cleanly stop MeshInspector's event loop and exit the process, without a save prompt. "
                "`saveScenePath` is required: pass \"\" to discard unsaved changes, or an absolute file path to save the whole "
                "scene there first (a relative one is resolved against MeshInspector's working directory; an existing file is "
                "overwritten; the format follows the extension, e.g. `.mru`). While an operation is in progress "
                "(`ui_progressStatus`), the call fails. If saving fails, the error is returned and "
                "MeshInspector keeps running. Otherwise returns right after the save (a large scene takes a while) so the MCP "
                "response can flush before the server socket closes; the actual shutdown happens on the next frame. "
                "Until the process has exited, other tools fail and the gateway's `status` still says `running`; once it "
                "says `not started`, the gateway's `launch` tool can bring MeshInspector back up.",
        /*input_schema*/Schema::Object{}.addMember( "saveScenePath", Schema::String{} ),
        /*output_schema*/Schema::Object{},
        /*func*/mcpViewerShutdown
    );
#endif
}; // MR_ON_INIT

} // namespace MR::Mcp

#endif
