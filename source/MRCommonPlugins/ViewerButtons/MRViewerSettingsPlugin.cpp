#include "MRViewerSettingsPlugin.h"
#ifndef MESHLIB_NO_MCP
#include "MRMcp/MRMcp.h"
#endif
#include "MRViewer/MRRibbonMenu.h"
#include "MRViewer/ImGuiHelpers.h"
#include "MRViewer/MRColorTheme.h"
#include "MRViewer/MRMouseController.h"
#include "MRViewer/MRMcpSettings.h"
#include "MRViewer/MRViewport.h"
#include "MRViewer/MRFileDialog.h"
#include "MRViewer/MRModalDialog.h"
#include "MRViewer/MRCommandLoop.h"
#include "MRViewer/MRViewerSettingsManager.h"
#include "MRViewer/MRGLMacro.h"
#include "MRViewer/MRGladGlfw.h"
#include "MRViewer/MRRibbonConstants.h"
#include "MRViewer/MRViewer.h"
#include "MRViewer/MRImGuiVectorOperators.h"
#include "MRViewer/MRSpaceMouseHandlerHidapi.h"
#include "MRViewer/MRUIStyle.h"
#include "MRViewer/MRUnitSettings.h"
#include "MRViewer/MRShowModal.h"
#include "MRViewer/MRRibbonSceneObjectsListDrawer.h"
#include "MRMesh/MRObjectsAccess.h"
#include "MRMesh/MRSystem.h"
#include "MRMesh/MRLog.h"
#include "MRMesh/MRStringConvert.h"
#include "MRMesh/MRSceneSettings.h"
#include "MRIOExtras/MRExtraFormatSettings.h"
#include "MRMesh/MRDirectory.h"
#include <MRMesh/MRSceneRoot.h>
#include "MRMesh/MRObjectMesh.h"
#include "MRMesh/MRConfig.h"
#include "MRPch/MRSpdlog.h"
#include "MRViewer/MRViewportGlobalBasis.h"
#include "MRViewer/MRViewportCornerController.h"
#include "MRViewer/MRImGuiMultiViewport.h"
#include "MRViewer/MRShortcutManager.h"
#include "MRViewer/MRViewerConfigConstants.h"
#include "MRViewer/MRSpaceMouseController.h"
#include "MRViewer/MRTouchpadController.h"
#include "MRViewer/MRI18n.h"
#include "MRViewer/MRLocale.h"
#include "MRViewer/MRRibbonFontHolder.h"

namespace
{
const char* getViewerSettingTabName( MR::ViewerSettingsPlugin::TabType tab )
{
    constexpr const char* tabNames[] = {
        _t( "Quick" ),
        _t( "Application" ),
        _t( "Control" ),
        _t( "3D View" ),
        _t( "Units" ),
        _t( "MCP" ),
        _t( "Features" ),
    };
    static_assert( std::extent_v<decltype( tabNames )> == size_t( MR::ViewerSettingsPlugin::TabType::Count ) );

    return tabNames[int( tab )];
}
}

namespace MR
{

ViewerSettingsPlugin::ViewerSettingsPlugin() :
    StatePlugin( "Viewer settings" )
{
    shadowGl_ = std::make_unique<ShadowsGL>();
    CommandLoop::appendCommand( [&] ()
    {
        auto& viewer = getViewerInstance();

        if ( viewer.isGLInitialized() && loadGL() )
        {
            GL_EXEC( glGetIntegerv( GL_MAX_SAMPLES, &maxSamples_ ) );
            storedSamples_ = viewer.getMSAA();
            maxSamples_ = std::max( std::min( maxSamples_, 16 ), storedSamples_ ); // there are some known issues with 32 MSAA
            gpuOverridesMSAA_ = storedSamples_ != viewer.getRequestedMSAA(); // if it fails on application start - gpu overrides settings
#ifdef __EMSCRIPTEN__
            if ( !viewer.isSceneTextureEnabled() )
                maxSamples_ = std::min( maxSamples_, 4 ); // web does not allow more than x4 msaa for main framebuffer
#endif
        }
    }, CommandLoop::StartPosition::AfterWindowAppear );
}

void ViewerSettingsPlugin::drawDialog( ImGuiContext* )
{
    auto menuWidth = 440.0f * UI::scale();

    ImVec2 position = ImGuiMV::Window2ScreenSpaceImVec2( ImVec2( ( viewer->framebufferSize.x - menuWidth ) / 2, viewer->framebufferSize.y / 6.0f ) );
    if ( !ImGuiBeginWindow_( { .width = menuWidth, .position = &position } ) )
        return;

    if ( UI::beginTabBar( "##MainTabs" ) )
    {
        for ( int i = 0; i<int( TabType::Count ); ++i )
        {
            if ( i == int( TabType::Features ) && !viewer->experimentalFeatures )
            {
                // Check if features are considered experimental
                const auto& tabs = RibbonSchemaHolder::schema().tabsOrder;
                auto itFeatures = std::find_if( tabs.begin(), tabs.end(),
                    [] ( const RibbonTab& tab ) { return tab.name == "Features"; } );
                if ( itFeatures != tabs.end() && itFeatures->experimental )
                    continue;
            }
            auto tab = TabType( i );
            bool neetToSelect = orderedTab_ == tab;
            if ( UI::beginTabItem( _tr( getViewerSettingTabName( tab ) ), nullptr, neetToSelect ? ImGuiTabItemFlags_SetSelected : 0 ) )
            {
                if ( neetToSelect )
                    orderedTab_ = TabType::Count;
                activeTab_ = tab;
                drawTab_( menuWidth );
                drawCustomSettings_( _t( "Tools" ), true );
                UI::endTabItem();
            }
        }
        UI::endTabBar();
    }

    ImGui::EndCustomStatePlugin();
}

void ViewerSettingsPlugin::updateThemes()
{
    selectedUserPreset_ = -1;
    userThemesPresets_.clear();
    userThemesPresets_.push_back( _t( "Dark" ) );
    userThemesPresets_.push_back( _t( "Light" ) );
    auto colorThemeType = ColorTheme::getThemeType();
    auto colorThemeName = ColorTheme::getThemeName();
    if ( colorThemeType == ColorTheme::Type::Default )
    {
        if ( colorThemeName == ColorTheme::getPresetName( ColorTheme::Preset::Light ) )
            selectedUserPreset_ = 1;
        else
            selectedUserPreset_ = 0;
    }

    auto userThemesDir = ColorTheme::getUserThemesDirectory();
    int i = int( userThemesPresets_.size() );
    std::error_code ec;
    if ( std::filesystem::is_directory( userThemesDir, ec ) )
    {
        for ( auto entry : Directory{ userThemesDir, ec } )
        {
            if ( entry.is_regular_file( ec ) )
            {
                auto ext = entry.path().extension().u8string();
                for ( auto& c : ext )
                    c = ( char )tolower( c );

                if ( ext != u8".json" )
                    break;
                std::string themeName = utf8string( entry.path().stem() );
                userThemesPresets_.push_back( themeName );
                if ( selectedUserPreset_ == -1 && themeName == ColorTheme::getThemeName() )
                    selectedUserPreset_ = i;
                ++i;
            }
        }
    }
}

void ViewerSettingsPlugin::addComboSettings( const TabType tab, std::shared_ptr<ExternalSettings> settings )
{
    comboSettings_[size_t( tab )].push_back( settings );
}

void ViewerSettingsPlugin::delComboSettings( const TabType tab, const ExternalSettings * settings )
{
    [[maybe_unused]] auto c = std::erase_if( comboSettings_[size_t( tab )], [settings]( const auto & v ) { return v.get() == settings; } );
    assert( c == 1 );
}

ViewerSettingsPlugin* ViewerSettingsPlugin::instance()
{
    static ViewerSettingsPlugin* self = [&]()->ViewerSettingsPlugin*
    {
      const auto * viewerSettings = RibbonSchemaHolder::findItem( "Viewer settings" );
      if ( !viewerSettings )
          return nullptr;
      return dynamic_cast< ViewerSettingsPlugin* >( viewerSettings->item.get() );
      }();
    return self;
}

void ViewerSettingsPlugin::setActiveTab( TabType tab )
{
    orderedTab_ = tab;
}

bool ViewerSettingsPlugin::onEnable_()
{
    backgroundColor_.w = -1.0f;

    updateDialog_();

    return true;
}

bool ViewerSettingsPlugin::onDisable_()
{
    if ( viewer )
        if ( const auto& mgr = viewer->getViewerSettingsManager() )
            mgr->saveSettings( *viewer );
    userThemesPresets_.clear();
    return true;
}

void ViewerSettingsPlugin::drawTab_( float menuWidth )
{
    switch ( activeTab_ )
    {
    case MR::ViewerSettingsPlugin::TabType::Quick:
        drawQuickTab_( menuWidth );
        break;
    case MR::ViewerSettingsPlugin::TabType::Application:
        drawApplicationTab_( menuWidth );
        break;
    case MR::ViewerSettingsPlugin::TabType::Control:
        drawControlTab_( menuWidth );
        break;
    case MR::ViewerSettingsPlugin::TabType::Viewport:
        drawViewportTab_( menuWidth );
        break;
    case MR::ViewerSettingsPlugin::TabType::MeasurementUnits:
        drawMeasurementUnitsTab_();
        break;
    case MR::ViewerSettingsPlugin::TabType::Mcp:
        drawMcpTab_();
        break;
    case MR::ViewerSettingsPlugin::TabType::Features:
        drawFeaturesTab_();
        break;
    case MR::ViewerSettingsPlugin::TabType::Count:
    default:
        break;
    }
}

void ViewerSettingsPlugin::drawQuickTab_( float menuWidth )
{
    auto ribbonMenu = getViewerInstance().getMenuPluginAs<RibbonMenu>();
    if ( !ribbonMenu )
        return;

    drawSeparator_( _t( "General" ) );

    drawLanguageSelector_();

    drawThemeSelector_();

    const auto& style = ImGui::GetStyle();
    ImGui::PushStyleVar( ImGuiStyleVar_ItemSpacing, { style.ItemSpacing.x, style.ItemSpacing.y * 2 } );

    drawShadingModeCombo_( false, 200.0f * UI::scale() );
    drawBackgroundButton_( true );

    ImGui::PopStyleVar();

    const float btnHalfSizeX = ( menuWidth - style.WindowPadding.x * 2 - style.ItemSpacing.x ) / 2.f;
    if ( UI::button( _tr( "Toolbar Customize" ), Vector2f( btnHalfSizeX, 0 ) ) && ribbonMenu )
        ribbonMenu->openToolbarCustomize();
    ImGui::SameLine();
    if ( UI::button( _tr( "Show Hotkeys" ), Vector2f( btnHalfSizeX, 0 ) ) && ribbonMenu )
        ribbonMenu->setShowShortcuts( true );

    drawMouseSceneControlsSettings_( menuWidth );
}

void ViewerSettingsPlugin::drawStepImportSettings_( [[maybe_unused]] float menuWidth )
{
#ifndef MRIOEXTRAS_NO_STEP
    drawSeparator_( _t( "STEP Import" ) );

    auto settings = ExtraFormatSettings::getStepLoadSettings();
    bool changed = false;

    ImGui::PushItemWidth( menuWidth * 0.5f );

    auto angularDeflection = float( settings.angularDeflection );
    if ( UI::drag<AngleUnit>( _tr( "Angular Deflection" ), angularDeflection, 1e-3f, 1e-4f, 1.0f ) )
    {
        settings.angularDeflection = angularDeflection;
        changed = true;
    }
    UI::setTooltipIfHovered( _tr( "Maximum angle between the surface normal and the normal of a generated triangle. Smaller values give a more precise but heavier mesh." ) );

    auto linearDeflection = float( settings.linearDeflection );
    const bool linearChanged = settings.relative ?
        UI::drag<NoUnit>( _tr( "Linear Deflection" ), linearDeflection, 1e-3f, 1e-4f, 10.0f ) :
        UI::drag<LengthUnit>( _tr( "Linear Deflection" ), linearDeflection, 1e-2f, 1e-4f, 1e3f );
    if ( linearChanged )
    {
        settings.linearDeflection = linearDeflection;
        changed = true;
    }
    UI::setTooltipIfHovered( _tr( "Maximum distance between the exact surface and a generated triangle. Smaller values give a more precise but heavier mesh." ) );

    ImGui::PopItemWidth();

    if ( UI::checkbox( _tr( "Relative Deflection" ), &settings.relative ) )
        changed = true;
    UI::setTooltipIfHovered( _tr( "Treat the linear deflection as a fraction of the edge size instead of an absolute distance." ) );

    if ( UI::checkbox( _tr( "Auto Colorize" ), &settings.autoColorize ) )
        changed = true;
    UI::setTooltipIfHovered( _tr( "Assign distinct colors to the imported components. Has no effect if the STEP file already contains colors." ) );

    if ( UI::checkbox( _tr( "Force Load Sub-Shapes" ), &settings.forceLoadSubShapes ) )
        changed = true;
    UI::setTooltipIfHovered( _tr( "Always load the bodies (solids and shells) of a shape as separate child objects, even if the shape has a single body." ) );

    if ( changed )
        ExtraFormatSettings::setStepLoadSettings( settings );
#endif
}

void ViewerSettingsPlugin::drawGlobalSettings_( float buttonWidth )
{
    drawSeparator_( _t( "Global" ) );

    bool resetClicked = UI::button( _tr( "Reset Settings" ), Vector2f( buttonWidth, 0 ) );
    drawResetDialog_( resetClicked );
}

void ViewerSettingsPlugin::drawApplicationTab_( float menuWidth )
{
    auto ribbonMenu = getViewerInstance().getMenuPluginAs<RibbonMenu>();
    if ( !ribbonMenu )
        return;
    const float btnHalfSizeX = 168.0f * UI::scale();

    drawSeparator_( _t( "Interface" ) );

    drawLanguageSelector_();

    const auto& style = ImGui::GetStyle();
    ImGui::PushStyleVar( ImGuiStyleVar_ItemSpacing, { style.ItemSpacing.x, style.ItemSpacing.y * 1.5f } );
    drawThemeSelector_();

    ImGui::SetNextItemWidth( 200.0f * UI::scale() );
    UI::drag<RatioUnit>( _tr( "UI Scale" ), tempUserScaling_, 0.01f, 0.5f, 4.0f );
    if ( ImGui::IsItemDeactivatedAfterEdit() )
    {
        viewer->getMenuPlugin()->setUserScaling( tempUserScaling_ );
        tempUserScaling_ = viewer->getMenuPlugin()->getUserScaling();
    }

    bool savedDialogsBackUp = viewer->getMenuPlugin()->isSavedDialogPositionsEnabled();
    bool savedDialogsVal = savedDialogsBackUp;
    UI::checkbox( _tr( "Save Tool Window Positions" ), &savedDialogsVal );
    UI::setTooltipIfHovered( _tr( "If checked then enables using of saved positions of tool windows in the config file" ) );
    ImGui::PopStyleVar();

    if ( savedDialogsVal != savedDialogsBackUp )
        viewer->getMenuPlugin()->enableSavedDialogPositions( savedDialogsVal );

    if ( viewer->isMultiViewportAvailable() )
    {
        auto& config = Config::instance();
        bool value = config.getBool( cDefaultMultiViewportKey, true );
        if ( UI::checkbox( _tr( "Enable multi-windows" ), &value ) )
            config.setBool( cDefaultMultiViewportKey, value );
        UI::setTooltipIfHovered( _tr( "Allow tool windows to be moved outside the main window. To apply the changes, need to restart the application." ) );
    }

    if ( viewer->getLaunchParams().splashWindow )
    {
        auto& config = Config::instance();
        bool value = config.getBool( cShowSplashScreenKey, true );
        if ( UI::checkbox( _tr( "Show Splash Screen" ), &value ) )
            config.setBool( cShowSplashScreenKey, value );
        UI::setTooltipIfHovered( _tr( "Show the splash screen while the application is starting." ) );
    }

    if ( UI::button( _tr( "Toolbar Customize" ), Vector2f( btnHalfSizeX, 0 ) ) && ribbonMenu )
        ribbonMenu->openToolbarCustomize();

    drawSeparator_( _t( "Behavior" ) );

    ImGui::SetNextItemWidth( menuWidth * 0.5f );
    if ( ribbonMenu )
    {
        auto sceneObjectsListDrawer = ribbonMenu->getSceneObjectsList();
        if ( sceneObjectsListDrawer )
        {
            UI::checkbox( _tr( "Make Visible on Select" ),
                                                    std::bind( &SceneObjectsListDrawer::getShowNewSelectedObjects, sceneObjectsListDrawer ),
                                                    std::bind( &SceneObjectsListDrawer::setShowNewSelectedObjects, sceneObjectsListDrawer, std::placeholders::_1 ) );
            UI::checkbox( _tr( "Deselect on Hide" ),
                                                    std::bind( &SceneObjectsListDrawer::getDeselectNewHiddenObjects, sceneObjectsListDrawer ),
                                                    std::bind( &SceneObjectsListDrawer::setDeselectNewHiddenObjects, sceneObjectsListDrawer, std::placeholders::_1 ) );

            if ( auto ribbonSceneObjectsListDrawer = std::dynamic_pointer_cast< RibbonSceneObjectsListDrawer >( sceneObjectsListDrawer ) )
            {
                UI::checkbox( _tr( "Close Context Menu on Click" ),
                                                        std::bind( &RibbonSceneObjectsListDrawer::getCloseContextOnChange, ribbonSceneObjectsListDrawer ),
                                                        std::bind( &RibbonSceneObjectsListDrawer::setCloseContextOnChange, ribbonSceneObjectsListDrawer, std::placeholders::_1 ) );
                UI::setTooltipIfHovered( _tr( "Close scene context menu on any change or click outside" ) );
            }
        }

        UI::checkbox( _tr( "Auto Close Previous Tool" ),
                                                std::bind( &RibbonMenu::getAutoCloseBlockingPlugins, ribbonMenu ),
                                                std::bind( &RibbonMenu::setAutoCloseBlockingPlugins, ribbonMenu, std::placeholders::_1 ) );
        UI::setTooltipIfHovered( _tr( "Automatically close blocking tool when another blocking tool is activated" ) );

        UI::checkbox( _tr( "Sort Dropped Files" ),
                                                std::bind( &Viewer::getSortDroppedFiles, viewer ),
                                                std::bind( &Viewer::setSortDroppedFiles, viewer, std::placeholders::_1 ) );
        UI::setTooltipIfHovered( _tr( "Whether to sort the filenames received from Drag&Drop in lexicographical order before adding them in scene" ) );

        UI::checkbox( _tr( "Show Experimental Features" ), &viewer->experimentalFeatures );
        UI::setTooltipIfHovered( _tr( "Show experimental or diagnostic tools and controls" ) );
    }

    drawGlobalSettings_( btnHalfSizeX );

    if ( ribbonMenu )
    {
        drawSeparator_( _t( "Notifications" ) );

        UI::checkbox( _tr( "Time Reports" ), [&] ()
        {
            return bool( ribbonMenu->getRibbonNotifier().allowedTagMask & NotificationTags::Report );
        }, [&] ( bool on )
        {
            if ( on )
                ribbonMenu->getRibbonNotifier().allowedTagMask |= NotificationTags::Report;
            else
                ribbonMenu->getRibbonNotifier().allowedTagMask &= ~NotificationTags::Report;
        } );
        UI::setTooltipIfHovered( _tr( "Show duration of last operation of the application." ) );

        UI::checkbox( _tr( "Recommendations" ), [&] ()
        {
            return bool( ribbonMenu->getRibbonNotifier().allowedTagMask & NotificationTags::Recommendation );
        }, [&] ( bool on )
        {
            if ( on )
                ribbonMenu->getRibbonNotifier().allowedTagMask |= NotificationTags::Recommendation;
            else
                ribbonMenu->getRibbonNotifier().allowedTagMask &= ~NotificationTags::Recommendation;
        } );
        UI::setTooltipIfHovered( _tr( "Show notifications with recommended actions." ) );

        UI::checkbox( _tr( "Implicit Changes" ), [&] ()
        {
            return bool( ribbonMenu->getRibbonNotifier().allowedTagMask & NotificationTags::ImplicitChanges );
        }, [&] ( bool on )
        {
            if ( on )
                ribbonMenu->getRibbonNotifier().allowedTagMask |= NotificationTags::ImplicitChanges;
            else
                ribbonMenu->getRibbonNotifier().allowedTagMask &= ~NotificationTags::ImplicitChanges;
        } );
        UI::setTooltipIfHovered( _tr( "Notify when some changes were made implicitly by the application. (mostly appear on import of non-manifold models)" ) );

        UI::checkbox( _tr( "Important" ), [&] ()
        {
            return bool( ribbonMenu->getRibbonNotifier().allowedTagMask & NotificationTags::Important );
        }, [&] ( bool on )
        {
            if ( on )
                ribbonMenu->getRibbonNotifier().allowedTagMask |= NotificationTags::Important;
            else
                ribbonMenu->getRibbonNotifier().allowedTagMask &= ~NotificationTags::Important;
        } );
        UI::setTooltipIfHovered( _tr( "Show important messages about errors or warnings that could happen." ) );
    }

    drawMruInnerFormats_( menuWidth );
    drawStepImportSettings_( menuWidth );

#if 0 // Hide unimplemented settings
#ifndef __EMSCRIPTEN__
    drawSeparator_( _t( "Files and Folders" ) );
    // TODO
    static std::string logFolderPath = utf8string( Logger::instance().getLogFileName().parent_path() );
    ImGui::PushStyleVar( ImGuiStyleVar_FramePadding, { 1.5f * cButtonPadding * UI::scale(), cButtonPadding * UI::scale() } );
    UI::inputText( "##LogFolderPath", logFolderPath );
    ImGui::SameLine( 0, 1.5f * style.ItemInnerSpacing.x );
    if ( ImGui::Link( _tr( "Logs folder" ) ) )
        OpenDocument( asU8String( logFolderPath ) );
    ImGui::PopStyleVar();
    ImGui::SameLine( 0.0f, 0.0f );
    ImGui::SameLine( 0.0f, -30.0f * UI::scale() );
    if ( UI::button( "...", ImVec2( 24.0f * UI::scale(), 24.0f * UI::scale() ) ) )
    {
        std::filesystem::path newPath = openFolderDialog( asU8String( logFolderPath ) );
        if ( !newPath.empty() )
            logFolderPath = utf8string( newPath );
    }
#endif
#endif
}

void ViewerSettingsPlugin::drawControlTab_( float menuWidth )
{
    auto ribbonMenu = getViewerInstance().getMenuPluginAs<RibbonMenu>();
    if ( !ribbonMenu )
        return;
    drawSeparator_( _t( "Keyboard" ) );

    auto& style = ImGui::GetStyle();
    const float btnHalfSizeX = ( menuWidth - style.WindowPadding.x * 2 - style.ItemSpacing.x ) / 2.f;
    if ( UI::button( _tr( "Show Hotkeys" ), Vector2f( btnHalfSizeX, 0 ) ) && ribbonMenu )
        ribbonMenu->setShowShortcuts( true );

    drawMouseSceneControlsSettings_( menuWidth );
    drawTouchpadSettings_();
    drawSpaceMouseSettings_( menuWidth );
}

void ViewerSettingsPlugin::drawViewportTab_( float menuWidth )
{
    auto& viewport = viewer->viewport();
    const auto& viewportParameters = viewport.getParameters();
    const auto& style = ImGui::GetStyle();

    drawSeparator_( _t( "Viewport" ) );

    if ( viewer->viewport_list.size() > 1 )
        ImGui::Text( "%s: %d", _tr( "Current viewport" ), viewport.id.value() );

    ImGui::SetNextItemWidth( 170.0f * UI::scale() );
    auto rotMode = viewportParameters.rotationMode;

    ImGui::PushStyleVar( ImGuiStyleVar_ItemSpacing, { style.ItemSpacing.x, style.ItemSpacing.y * 1.5f } );

    ImGui::PushStyleVar( ImGuiStyleVar_FramePadding, { style.FramePadding.x, cButtonPadding * UI::scale() } );
    UI::combo( _tr( "Rotation Mode" ), ( int* )&rotMode, { _tr( "Scene Center" ), _tr( "Pick / Scene Center" ), _tr( "Pick" ), _tr( "Pick / Nearest Visible" ) } );
    viewport.rotationCenterMode( rotMode );
    ImGui::PopStyleVar();

    ImGui::PushItemWidth( 80 * UI::scale() );

    bool showAxes = viewer->basisAxes->isVisible( viewport.id );
    UI::checkbox( _tr( "Show Axes" ), &showAxes );
    viewport.showAxes( showAxes );
    ImGui::SameLine();

    ImGui::SetCursorPosX( 155.0f * UI::scale() );
    bool showGlobalBasis = viewer->globalBasis->isVisible( viewport.id );
    UI::checkbox( _tr( "Show Global Basis" ), &showGlobalBasis );
    viewport.showGlobalBasis( showGlobalBasis );

    ImGui::SameLine( 310 * UI::scale() );
    bool showGlobalBasisGrid = viewer->globalBasis->isGridVisible( viewport.id );
    UI::checkboxValid( _tr( "Grid" ), &showGlobalBasisGrid, showGlobalBasis );
    viewer->globalBasis->setGridVisible( showGlobalBasisGrid, viewport.id );

    ImGui::PushItemWidth( 170 * UI::scale() );
    ImGui::PushStyleVar( ImGuiStyleVar_FramePadding, { style.FramePadding.x, cButtonPadding * UI::scale() } );
    bool isAutoGlobalBasisSize = viewportParameters.globalBasisScaleMode == Viewport::Parameters::GlobalBasisScaleMode::Auto;
    if ( isAutoGlobalBasisSize )
    {
        UI::readOnlyValue<LengthUnit>( _tr( "Global Basis Scale" ), viewportParameters.objectScale * 0.5f );
    }
    else
    {
        auto size = viewer->globalBasis->getAxesLength( viewport.id );
        UI::drag<LengthUnit>( _tr( "Global Basis Scale" ), size, viewportParameters.objectScale * 0.01f, 1e-9f );
        viewer->globalBasis->setAxesProps( size, viewer->globalBasis->getAxesWidth( viewport.id ), viewport.id );
    }
    ImGui::PopStyleVar();
    ImGui::SameLine( 310 * UI::scale() );
    ImGui::SetCursorPosY( ImGui::GetCursorPosY() + ( cButtonPadding - cCheckboxPadding ) * UI::scale() );
    if ( UI::checkbox( _tr( "Auto" ), &isAutoGlobalBasisSize ) )
    {
        auto paramsCpy = viewportParameters;
        paramsCpy.globalBasisScaleMode = isAutoGlobalBasisSize ?
            Viewport::Parameters::GlobalBasisScaleMode::Auto :
            Viewport::Parameters::GlobalBasisScaleMode::Fixed;
        viewport.setParameters( paramsCpy );
    }

    bool showRotCenter = viewer->rotationSphere->isVisible( viewport.id );
    UI::checkbox( _tr( "Show Rotation Center" ), &showRotCenter );
    viewport.showRotationCenter( showRotCenter );

    if ( viewer->basisViewController )
    {
        bool viewCubeAnimation = viewer->basisViewController->isCameraAnimationEnabled();
        if ( UI::checkbox( _tr( "View Cube Animation" ), &viewCubeAnimation ) )
            viewer->basisViewController->enableCameraAnimation( viewCubeAnimation );
        UI::setTooltipIfHovered( _tr( "Smoothly turns the camera after a click on the view cube in the viewport corner." ) );
    }

    ImGui::PopItemWidth();
    ImGui::PopStyleVar();
    ImGui::PushStyleVar( ImGuiStyleVar_ItemSpacing, { style.ItemSpacing.x, style.ItemSpacing.y * 2 } );

    drawProjectionModeSelector_( 170.0f * UI::scale() );
    drawBackgroundButton_( false );

    ImGui::PopStyleVar();

    auto coef = SceneSettings::get( SceneSettings::FloatType::AmbientCoefSelectedObj );
    ImGui::SetNextItemWidth( 170.0f * UI::scale() );
    ImGui::PushStyleVar( ImGuiStyleVar_FramePadding, { style.FramePadding.x, cButtonPadding * UI::scale() } );
    if ( UI::drag<NoUnit>( _tr( "Selected Highlight Modifier" ), coef, 0.01f, 1.0f, 10.0f ) )
    {
        SceneSettings::set( SceneSettings::FloatType::AmbientCoefSelectedObj, coef );
    }

    UI::setTooltipIfHovered( _tr( "Ambient light brightness multiplication factor for selected objects" ) );
    ImGui::PopStyleVar();

    ImGui::PushStyleVar( ImGuiStyleVar_FramePadding, { style.FramePadding.x, cButtonPadding * UI::scale() } );
    const bool showClippingPlane = viewer->experimentalFeatures && RibbonButtonDrawer::CustomCollapsingHeader( _tr( "Clipping Plane" ) );
    ImGui::PopStyleVar();

    if ( showClippingPlane )
    {
        auto plane = viewportParameters.clippingPlane;
        auto showPlane = viewer->clippingPlaneObject->isVisible( viewport.id );
        plane.n = plane.n.normalized();
        auto w = ImGui::GetContentRegionAvail().x;
        ImGui::PushStyleVar( ImGuiStyleVar_FramePadding, { style.FramePadding.x, cButtonPadding * UI::scale() } );
        ImGui::SetNextItemWidth( w );
        UI::drag<NoUnit>( "##ClippingPlaneNormal", plane.n, 1e-3f );
        ImGui::SetNextItemWidth( w / 2.0f );
        UI::drag<NoUnit>( "##ClippingPlaneD", plane.d, 1e-3f );
        ImGui::SameLine();
        ImGui::PopStyleVar();
        ImGui::SetCursorPosY( ImGui::GetCursorPosY() + ( cButtonPadding - cCheckboxPadding ) * UI::scale() );
        const auto showClippingPlaneLabel = s_tr( "Show" ) + "##ClippingPlane";
        UI::checkbox( showClippingPlaneLabel.c_str(), &showPlane );
        viewport.setClippingPlane( plane );
        viewport.showClippingPlane( showPlane );
    }

    drawSeparator_( _t( "Options" ) );

    ImGui::SetNextItemWidth( 170.0f * UI::scale() );
    int pickRadius = int( getViewerInstance().glPickRadius );
    ImGui::PushStyleVar( ImGuiStyleVar_FramePadding, { style.FramePadding.x, cButtonPadding * UI::scale() } );
    UI::drag<PixelSizeUnit>( _tr( "Picker Radius" ), pickRadius, 1, 0, 10 );
    ImGui::PopStyleVar();
    getViewerInstance().glPickRadius = uint16_t( pickRadius );
    UI::setTooltipIfHovered( _tr( "Radius of area under cursor to pick objects in scene." ) );

    drawSeparator_( _t( "Defaults" ) );

    drawShadingModeCombo_( true, 170.0f * UI::scale() );

    ImGui::SetNextItemWidth( 170.0f * UI::scale() );
    // the setting is kept in screen pixels for the current UI scale, the field shows it for UI scale 1
    float pointSize = SceneSettings::get( SceneSettings::FloatType::PointCloudPointSize ) / UI::scale();
    ImGui::PushStyleVar( ImGuiStyleVar_FramePadding, { style.FramePadding.x, cButtonPadding * UI::scale() } );
    if ( UI::drag<PixelSizeUnit>( _tr( "Point Size" ), pointSize, 0.1f, 1.0f, 30.0f ) )
        SceneSettings::set( SceneSettings::FloatType::PointCloudPointSize, pointSize * UI::scale() );
    ImGui::PopStyleVar();
    UI::setTooltipIfHovered( _tr( "Size of points in new point clouds: opened from files or created by tools. "
        "Point size of existing objects is changed in their context menu." ) );

    drawUpDirectionSelector_();

    drawSeparator_( _t( "Render" ) );

    drawRenderOptions_();
    drawShadowsOptions_( menuWidth );

    drawGlobalSettings_( 168.0f * UI::scale() );
}

void ViewerSettingsPlugin::drawMeasurementUnitsTab_()
{
    static constexpr int cMaxPrecision = 9;

    { // Common.
        drawSeparator_( _t( "Common" ) );

        // --- Leading zero
        const auto& style = ImGui::GetStyle();
        ImGui::PushStyleVar( ImGuiStyleVar_ItemSpacing, { style.ItemSpacing.x, style.ItemSpacing.y * 1.5f } );
        bool value = UnitSettings::getShowLeadingZero();
        if ( UI::checkbox( _tr( "Leading zero" ), &value ) )
            UnitSettings::setShowLeadingZero( value );
        UI::setTooltipIfHovered( _tr( "If disabled, remove the lone zeroes before the decimal point." ) );
        ImGui::PopStyleVar();

        // --- Thousands separator

        ImGui::PushItemWidth( 170.0f * UI::scale() );
        MR_FINALLY{ ImGui::PopItemWidth(); };

        char thouSep[2] = { UnitSettings::getThousandsSeparator(), '\0' };
        ImGui::PushStyleVar( ImGuiStyleVar_FramePadding, ImVec2( std::floor( ( ImGui::CalcItemWidth() - ImGui::CalcTextSize( thouSep ).x ) / 2 ), cButtonPadding * UI::scale() ) );
        MR_FINALLY{ ImGui::PopStyleVar(); };

        if ( UI::inputTextIntoArray( _tr( "Thousands Separator" ), thouSep, sizeof thouSep, ImGuiInputTextFlags_AutoSelectAll ) )
            UnitSettings::setThousandsSeparator( thouSep[0] );
        UI::setTooltipIfHovered( _tr( "A symbol used to separate groups of thousands in large numbers to make them easier to read." ) );

        // If the separator is empty or a space, display a string explaining that on top of the textbox.
        if ( !ImGui::IsItemActive() )
        {
            std::string label;
            if ( thouSep[0] == 0 )
                label = s_tr( "None" );
            else if ( thouSep[0] == ' ' )
                label = s_tr( "Space" );

            if ( !label.empty() )
            {
                ImVec2 textSize = ImGui::CalcTextSize( label.c_str() );
                ImGui::GetWindowDrawList()->AddText( ImGui::GetItemRectMin() + ( ImVec2( ImGui::CalcItemWidth(), ImGui::GetItemRectSize().y ) - textSize ) / 2, ImGui::GetColorU32( ImGuiCol_TextDisabled ), label.c_str() );
            }
        }
    }


    { // Length.
        ImGui::PushItemWidth( 170.0f * UI::scale() );
        drawSeparator_( _t( "Linear" ) );

        ImGui::PushID( "length" );
        MR_FINALLY{ ImGui::PopID(); };

        // --- Units

        auto makeLengthUnitsVec = []( const char * lastOption )
        {
            std::vector<std::string> ret;
            ret.reserve( std::size_t( LengthUnit::_count ) + 1 );
            for ( std::size_t i = 0; i < std::size_t( LengthUnit::_count ); i++ )
                ret.emplace_back( getUnitInfo( LengthUnit( i ) ).prettyName );
            ret.emplace_back( lastOption );
            return ret;
        };

        int targetOption = int( UnitSettings::getUiLengthUnit().value_or( LengthUnit::_count ) );
        const auto& style = ImGui::GetStyle();
        ImGui::PushStyleVar( ImGuiStyleVar_FramePadding, { style.FramePadding.x, cButtonPadding * UI::scale() } );
        static const std::vector<std::string> uiLengthUnitNames = makeLengthUnitsVec( _t( "No Units" ) );
        const auto uiUnitsLengthLabel = s_tr( "UI Units" ) + "##length";
        if ( UI::combo( uiUnitsLengthLabel.c_str(), &targetOption, Locale::translateAll( uiLengthUnitNames ) ) )
        {
            if ( targetOption == int( LengthUnit::_count ) )
                UnitSettings::setUiLengthUnit( {}, true );
            else
                UnitSettings::setUiLengthUnit( LengthUnit( targetOption ), true );
        }
        UI::setTooltipIfHovered( _tr( "It selects length units to be show in the user interface. If model units are different, then stored values will be automatically converted when shown in UI." ) );

        int sourceOption = int( UnitSettings::getModelLengthUnit().value_or( LengthUnit::_count ) );
        static const std::vector<std::string> modelLengthUnitNames = makeLengthUnitsVec( _t( "Same as UI Units" ) );
        const auto modelUnitsLengthLabel = s_tr( "Model Units" ) + "##length";
        if ( UI::combo( modelUnitsLengthLabel.c_str(), &sourceOption, Locale::translateAll( modelLengthUnitNames ) ) )
        {
            if ( sourceOption == int( LengthUnit::_count ) )
                UnitSettings::setModelLengthUnit( {} );
            else
                UnitSettings::setModelLengthUnit( LengthUnit( sourceOption ) );
        }
        UI::setTooltipIfHovered( _tr( "It selects length units of model's actual values (e.g. coordinates of points stored in memory). And it affects on importing and exporting of data." ) );

        // --- Precision
        int precision = UnitSettings::getUiLengthPrecision();
        if ( UI::drag<NoUnit>( ( s_tr( "Precision" ) + "##length" ).c_str(), precision, 1, 0, cMaxPrecision ) )
            UnitSettings::setUiLengthPrecision( precision );
        UI::setTooltipIfHovered( _tr( "The number of digits to be shown after decimal point for length measurements." ) );

        ImGui::PopStyleVar();
        ImGui::PopItemWidth();
    }

    { // Angle.
        ImGui::PushItemWidth( 170.0f * UI::scale() );
        drawSeparator_( _t( "Angular" ) );

        static const std::vector<std::string> flavorOptions = []{
            std::vector<std::string> ret;
            ret.reserve( std::size_t( DegreesMode::_count ) );
            for ( std::size_t i = 0; i < std::size_t( DegreesMode::_count ); i++ )
                ret.emplace_back( toString( DegreesMode( i ) ) );
            return ret;
        }();

        int flavorOption = int( UnitSettings::getDegreesMode() );

        // Degree mode.
        const auto& style = ImGui::GetStyle();
        ImGui::PushStyleVar( ImGuiStyleVar_FramePadding, { style.FramePadding.x, cButtonPadding * UI::scale() } );
        const auto unitsAngleLabel = s_tr( "Units" ) + "##angle";
        if ( UI::combo( unitsAngleLabel.c_str(), &flavorOption, Locale::translateAll( flavorOptions ) ) )
            UnitSettings::setDegreesMode( DegreesMode( flavorOption ), true );
        UI::setTooltipIfHovered( _tr( "It selects angular units to be show in the user interface." ) );

        // Degree-mode-specific options.

        if ( getDefaultUnitParams<AngleUnit>().degreesMode == DegreesMode::degrees )
        {
            // --- Precision

            int precision = UnitSettings::getUiAnglePrecision();
            if ( UI::drag<NoUnit>( ( s_tr( "Precision" ) + "##angle" ).c_str(), precision, 1, 0, cMaxPrecision ) )
                UnitSettings::setUiAnglePrecision( precision );
            UI::setTooltipIfHovered( _tr( "The number of digits to be shown after decimal point for angular measurements." ) );
        }

        ImGui::PopStyleVar();
        ImGui::PopItemWidth();
    }

    { // Ratio.
        ImGui::PushItemWidth( 170.0f * UI::scale() );
        drawSeparator_( _t( "Scale and Ratios" ) );

        ImGui::PushStyleVar( ImGuiStyleVar_FramePadding, { ImGui::GetStyle().FramePadding.x, cButtonPadding * UI::scale() } );

        // --- Precision

        int precision = UnitSettings::getUiRatioPrecision();
        if ( UI::drag<NoUnit>( ( s_tr( "Precision" ) + "##ratio" ).c_str(), precision, 1, 0, cMaxPrecision ) )
            UnitSettings::setUiRatioPrecision( precision );
        UI::setTooltipIfHovered( _tr( "The number of digits to be shown after decimal point for dimensionless measurements." ) );

        ImGui::PopStyleVar();
        ImGui::PopItemWidth();
    }

    ImGui::Spacing();
    ImGui::Separator();
    ImGui::Spacing();

    if ( UI::button( _tr( "Reset Unit Settings" ) ) )
        UnitSettings::resetToDefaults();
    UI::setTooltipIfHovered( _tr( "Set all settings here to their default values." ) );
}

void ViewerSettingsPlugin::drawFeaturesTab_()
{
    const auto& style = ImGui::GetStyle();

    ImGui::PushStyleVar( ImGuiStyleVar_FramePadding, { style.FramePadding.x, cButtonPadding * UI::scale() } );
    MR_FINALLY{ ImGui::PopStyleVar(); };
    ImGui::PushItemWidth( 200.0f * UI::scale() );
    MR_FINALLY{ ImGui::PopItemWidth(); };

    float value = 0;

    drawSeparator_( _t( "Visuals" ) );

    value = SceneSettings::get( SceneSettings::FloatType::FeatureMeshAlpha );
    if ( UI::slider<NoUnit>( _tr( "Surface opacity" ), value, 0.f, 1.f ) )
        SceneSettings::set( SceneSettings::FloatType::FeatureMeshAlpha, value );

    value = SceneSettings::get( SceneSettings::FloatType::FeaturePointSize );
    if ( UI::slider<PixelSizeUnit>( _tr( "Point size" ), value, 1.f, 20.f ) )
        SceneSettings::set( SceneSettings::FloatType::FeaturePointSize, value );

    value = SceneSettings::get( SceneSettings::FloatType::FeatureSubPointSize );
    if ( UI::slider<PixelSizeUnit>( _tr( "Point size (subfeatures)" ), value, 1.f, 20.f ) )
        SceneSettings::set( SceneSettings::FloatType::FeatureSubPointSize, value );

    value = SceneSettings::get( SceneSettings::FloatType::FeatureLineWidth );
    if ( UI::slider<PixelSizeUnit>( _tr( "Line width" ), value, 1.f, 20.f ) )
        SceneSettings::set( SceneSettings::FloatType::FeatureLineWidth, value );

    value = SceneSettings::get( SceneSettings::FloatType::FeatureSubLineWidth );
    if ( UI::slider<PixelSizeUnit>( _tr( "Line width (subfeatures)" ), value, 1.f, 20.f ) )
        SceneSettings::set( SceneSettings::FloatType::FeatureSubLineWidth, value );
}

void ViewerSettingsPlugin::drawMcpTab_()
{
    #ifndef MESHLIB_NO_MCP
    auto ribbonMenu = getViewerInstance().getMenuPluginAs<RibbonMenu>();
    if ( !ribbonMenu )
        return;

    drawMcpSettings_();
    #endif
}


void ViewerSettingsPlugin::drawRenderOptions_()
{
    auto& style = ImGui::GetStyle();
    ImGui::PushStyleVar( ImGuiStyleVar_ItemSpacing, { style.ItemSpacing.x, style.ItemSpacing.y * 1.5f } );

    if ( viewer->isAlphaSortAvailable() )
    {
        bool alphaSortBackUp = viewer->isAlphaSortEnabled();
        bool alphaBoxVal = alphaSortBackUp;
        UI::checkbox( _tr( "Alpha Sort" ), &alphaBoxVal );
        if ( alphaBoxVal != alphaSortBackUp )
            viewer->enableAlphaSort( alphaBoxVal );
    }

    ImGui::PushItemWidth( 100.0f * UI::scale() );
    if ( viewer->isAlphaSortEnabled() )
    {
        UI::readOnlyValue<NoUnit>( _tr( "Depth Peeling Passes" ), viewer->getDepthPeelNumPasses() );
    }
    else
    {
        int dpNumPasses = viewer->getDepthPeelNumPasses();
        UI::input<NoUnit>( _tr( "Depth Peeling Passes" ), dpNumPasses, 0, 64 );
        viewer->setDepthPeelNumPasses( dpNumPasses );
    }
    ImGui::PopItemWidth();

    if ( viewer->isGLInitialized() )
    {
        if ( maxSamples_ > 1 )
        {
            auto backUpSamples = viewer->getRequestedMSAA();
            auto newSamples = backUpSamples;
            ImGui::Text( "%s", _tr( "Multisample anti-aliasing (MSAA):" ) );
            UI::setTooltipIfHovered( _tr( "The number of samples per pixel: more samples - better render quality but worse performance." ) );
            int counter = 0;
            for ( int i = 0; i <= maxSamples_; i <<= 1 )
            {
#ifdef __EMSCRIPTEN__
                if ( !viewer->isSceneTextureEnabled() && i == 2 )
                    continue; // only OFF and x4 are available for main framebuffer in web
#endif
                if ( i == 0 )
                {
                    UI::radioButton( _tr( "Off" ), &newSamples, i );
                    ++i;
                }
                else
                {
                    std::string label = 'x' + std::to_string( i );
                    UI::radioButton( label.c_str(), &newSamples, i );
                }
                if ( i << 1 <= maxSamples_ )
                    ImGui::SameLine( ( ( ++counter ) * 70.f + style.WindowPadding.x ) * UI::scale() );
            }
            if ( newSamples != backUpSamples )
                viewer->requestChangeMSAA( newSamples );
            int initMSAA = storedSamples_;
            int actualMSAA = viewer->getMSAA();
            int requestedMSAA = viewer->getRequestedMSAA();
            if ( actualMSAA != requestedMSAA )
            {
                if ( gpuOverridesMSAA_ )
                    UI::transparentTextWrapped( "%s", _tr( "GPU multisampling settings override application value." ) );
                if ( requestedMSAA != initMSAA && !viewer->isSceneTextureEnabled() )
                    UI::transparentTextWrapped( "%s", _tr( "Application requires restart to apply this change" ) );
            }
        }
    }

    ImGui::PopStyleVar();
}

void ViewerSettingsPlugin::drawShadowsOptions_( float )
{
    const auto& style = ImGui::GetStyle();
    ImGui::PushStyleVar( ImGuiStyleVar_FramePadding, { style.FramePadding.x, cButtonPadding * UI::scale() } );
    const bool showShadows = shadowGl_ && RibbonButtonDrawer::CustomCollapsingHeader( _tr( "Shadows" ) );
    ImGui::PopStyleVar();

    if ( showShadows )
    {
        ImGui::SetCursorPosY( ImGui::GetCursorPosY() + cDefaultItemSpacing * UI::scale() * 0.5f );
        ImGui::PushStyleVar( ImGuiStyleVar_ItemSpacing, { style.ItemSpacing.x, style.ItemSpacing.y * 1.5f } );
        bool isEnableShadows = shadowGl_->isEnabled();
        UI::checkbox( _tr( "Enabled" ), &isEnableShadows );
        if ( isEnableShadows != shadowGl_->isEnabled() )
        {
            CommandLoop::appendCommand( [shadowGl = shadowGl_.get(), isEnableShadows] ()
            {
                shadowGl->enable( isEnableShadows );
            } );
        }
        ImGui::SameLine( 116.0f * UI::scale() );
        auto color = shadowGl_->getShadowColor();
        UI::colorEdit4( _tr( "Shadow Color" ), color,
            ImGuiColorEditFlags_NoInputs | ImGuiColorEditFlags_PickerHueWheel );
        shadowGl_->setShadowColor( color );
        ImGui::PopStyleVar();

        ImGui::PushStyleVar( ImGuiStyleVar_FramePadding, { style.FramePadding.x, cButtonPadding * 1.5f } );
        ImGui::PushItemWidth( 208.0f * UI::scale() );
        auto shift = shadowGl_->getShadowShift();
        auto radius = shadowGl_->getBlurRadius();
        auto quality = shadowGl_->getQuality();
        UI::drag<PixelSizeUnit>( _tr( "Shift" ), shift, 0.4f, -200.0f, 200.0f );
        ImGui::SetItemTooltip( "%s", _tr( "X = shift to the left, Y = shift upwards" ) );
        UI::drag<PixelSizeUnit>( _tr( "Blur Radius" ), radius, 0.2f, 0.f, 200.f );
        UI::drag<NoUnit>( _tr( "Quality" ), quality, 0.001f, 0.0625f, 1.0f );
        ImGui::PopItemWidth();
        ImGui::PopStyleVar();
        UI::setTooltipIfHovered( _tr( "Blur texture downscaling coefficient" ) );
        shadowGl_->setShadowShift( shift );
        shadowGl_->setBlurRadius( radius );
        shadowGl_->setQuality( quality );
    }
}

void ViewerSettingsPlugin::drawLanguageSelector_()
{
#ifndef MRVIEWER_NO_LOCALE
    static const auto sLanguages = Locale::getAvailableLocales();
    static const auto sLanguageNames = [] ( const auto& languages )
    {
        auto results = languages;
        for ( auto& locale : results )
            locale = Locale::getDisplayName( locale );
        return results;
    } ( sLanguages );

    if ( selectedLanguage_ < 0 )
    {
        auto it = std::find( sLanguages.begin(), sLanguages.end(), Locale::getName() );
        if ( it == sLanguages.end() )
        {
            it = std::find( sLanguages.begin(), sLanguages.end(), "en" );
            assert( it != sLanguages.end() );
        }
        selectedLanguage_ = (int)std::distance( sLanguages.begin(), it );
    }

    ImGui::SetNextItemWidth( 200.0f * UI::scale() );
    if ( UI::combo( _tr( "Language" ), &selectedLanguage_, sLanguageNames ) )
        Locale::set( sLanguages[selectedLanguage_] );

    ImGui::SameLine();
    RibbonFontHolder icons( RibbonFontManager::FontType::Icons, cMiddleIconSize / cBigIconSize );
    ImGui::Text( "" );
    icons.popFont();
#else
    // GCC 11 doesn't allow to mark class fields with [[maybe_unused]]
    (void)selectedLanguage_;
#endif
}

void ViewerSettingsPlugin::drawThemeSelector_()
{
    const auto& style = ImGui::GetStyle();

    ImGui::SetNextItemWidth( 200.0f * UI::scale() );
    int selectedUserIdxBackup = selectedUserPreset_;
    ImGui::PushStyleVar( ImGuiStyleVar_FramePadding, { style.FramePadding.x, cButtonPadding * UI::scale() } );
    UI::combo( _tr( "Color Theme" ), &selectedUserPreset_, Locale::translateAll( userThemesPresets_ ) );
    ImGui::PopStyleVar();
    if ( selectedUserPreset_ != selectedUserIdxBackup )
    {
        if ( selectedUserPreset_ == 0 )
            ColorTheme::setupDefaultDark();
        else if ( selectedUserPreset_ == 1 )
            ColorTheme::setupDefaultLight();
        else
            ColorTheme::setupUserTheme( userThemesPresets_[selectedUserPreset_] );
        if ( !ColorTheme::isInitialized() )
        {
            if ( selectedUserIdxBackup == 0 )
                ColorTheme::setupDefaultDark();
            else if ( selectedUserIdxBackup == 1 )
                ColorTheme::setupDefaultLight();
            else
                ColorTheme::setupUserTheme( userThemesPresets_[selectedUserIdxBackup] );
            selectedUserPreset_ = selectedUserIdxBackup;

            showError( _tr( "This theme is not valid." ) );
        }
        backgroundColor_ = Vector4f( ColorTheme::getViewportColor( ColorTheme::ViewportColorsType::Background ) );
    }
    if ( const auto * item = RibbonSchemaHolder::findItem( "Add custom theme" ) )
    {
        ImGui::SameLine( 300.0f * UI::scale() );
        if ( UI::button( _tr( "Add" ),
            item->item->isAvailable( getAllObjectsInTree<const Object>( &SceneRoot::get(), ObjectSelectivityType::Selected ) ).empty(),
            Vector2f( 50.0f * UI::scale(), 0 ) ) )
        {
            item->item->action();
        }
        UI::setTooltipIfHovered( _tr( item->tooltip.c_str(), item->localeDomainId ) );
    }
}

void ViewerSettingsPlugin::drawResetDialog_( bool activated )
{
    const auto settingsResetId = s_tr( "Settings reset" ) + "##reset";
    if ( activated )
        ImGui::EnqueuePopup( settingsResetId.c_str() );
    ModalDialog dialog( settingsResetId, {
        .text = _tr( "Reset all application settings?" ),
    } );
    if ( dialog.beginPopup() )
    {
        const auto& style = ImGui::GetStyle();
        ImGui::PushStyleVar( ImGuiStyleVar_FramePadding, { style.FramePadding.x, cButtonPadding * UI::scale() } );

        const float p = style.ItemSpacing.x;
        const Vector2f btnSize{ ( ImGui::GetContentRegionAvail().x - p ) / 2.f, 0 };

        if ( UI::buttonCommonSize( _tr( "Reset" ), btnSize, ImGuiKey_Enter ) )
        {
            resetSettings_();
            ImGui::CloseCurrentPopup();
        }
        ImGui::SameLine( 0, p );
        if ( UI::buttonCommonSize( _tr( "Cancel" ), btnSize, ImGuiKey_Escape ) )
            ImGui::CloseCurrentPopup();

        ImGui::PopStyleVar(); // ImGuiStyleVar_FramePadding
        dialog.endPopup();
    }
}

void ViewerSettingsPlugin::drawShadingModeCombo_( bool inGroup, float toolWidth )
{
    const auto& style = ImGui::GetStyle();

    const std::vector<std::string> shadingModes = { _tr( "Auto Detect" ), _tr( "Smooth" ), _tr( "Flat" ) };
    SceneSettings::ShadingMode shadingMode = SceneSettings::getDefaultShadingMode();
    ImGui::SetNextItemWidth( toolWidth );
    ImGui::PushStyleVar( ImGuiStyleVar_FramePadding, { style.FramePadding.x, cButtonPadding * UI::scale() } );
    UI::combo( inGroup ? _tr( "Shading Mode" ) : _tr( "Default Shading Mode" ), ( int* )&shadingMode, shadingModes );
    ImGui::PopStyleVar();
    UI::setTooltipIfHovered( _tr( "Shading mode for mesh objects imported from files\n"
        "Detection depends on source format and mesh shape\n"
        "This setting also affects some tools" ) );
    if ( shadingMode != SceneSettings::getDefaultShadingMode() )
        SceneSettings::setDefaultShadingMode( shadingMode );
}

void ViewerSettingsPlugin::drawProjectionModeSelector_( float toolWidth )
{
    const auto& style = ImGui::GetStyle();

    ImGui::SetNextItemWidth( toolWidth );
    const std::vector<std::string> projectionModes = { _tr( "Orthographic" ), _tr( "Perspective" ) };
    int projectionMode = viewer->viewport().getParameters().orthographic ? 0 : 1;
    ImGui::PushStyleVar( ImGuiStyleVar_FramePadding, { style.FramePadding.x, cButtonPadding * UI::scale() } );
    if ( UI::combo( _tr( "Projection Mode" ), &projectionMode, projectionModes ) )
        viewer->viewport().setOrthographic( projectionMode == 0 );
    ImGui::PopStyleVar();
}

void ViewerSettingsPlugin::drawUpDirectionSelector_()
{
#if 0 // Hide unimplemented settings
    // TODO
    if ( !viewer->experimentalFeatures )
        return;
    ImGui::Text( "Up Direction" );
    static int axis = 2; // Z
    ImGui::SameLine();
    UI::radioButton( "Y", &axis, 1 );
    ImGui::SameLine();
    UI::radioButton( "Z", &axis, 2 );
#endif
}

void ViewerSettingsPlugin::drawBackgroundButton_( bool allViewports )
{
    bool needUpdateBackup = backgroundColor_.w == -1.0f;
    if ( needUpdateBackup )
        backgroundColor_ = Vector4f( viewer->viewport().getParameters().backgroundColor );

    auto backgroundColor = backgroundColor_;

    if ( UI::colorEdit4( _tr( "Background Color" ), backgroundColor,
        ImGuiColorEditFlags_NoInputs | ImGuiColorEditFlags_PickerHueWheel ) )
        backgroundColor_ = backgroundColor;
    else if ( ImGui::IsWindowFocused() || !ImGui::IsWindowFocused( ImGuiFocusedFlags_ChildWindows ) )
        backgroundColor_.w = -1.0f;
    if ( allViewports )
        for ( ViewportId vid : viewer->getPresentViewports() )
            viewer->viewport( vid ).setBackgroundColor( Color( backgroundColor ) );
    else
        viewer->viewport().setBackgroundColor( Color( backgroundColor ) );
}

void ViewerSettingsPlugin::drawMouseSceneControlsSettings_( float menuWidth )
{
    const auto& style = ImGui::GetStyle();

    drawSeparator_( _t( "Mouse" ) );

    ImGui::SetNextItemWidth( 100 * UI::scale() );
    ImGui::PushStyleVar( ImGuiStyleVar_FramePadding, { style.FramePadding.x, cButtonPadding * UI::scale() } );
    UI::drag<NoUnit>( _tr( "Zoom Gain" ), viewer->scrollForce, 0.01f, 0.2f, 3.0f );
    ImGui::PopStyleVar();
    UI::setTooltipIfHovered( _tr( "Sensitivity for mouse wheel rotation affecting the speed of zooming." ) );

    ImGui::SameLine( 0.f, 4.f * style.ItemSpacing.x );
    ImGui::SetCursorPosY( ImGui::GetCursorPosY() + ( cButtonPadding - cCheckboxPadding ) * UI::scale() );
    bool zoomInverted = viewer->mouseController().isZoomInverted();
    if ( UI::checkbox( _tr( "Invert Zoom" ), &zoomInverted ) )
        viewer->mouseController().setZoomInverted( zoomInverted );
    UI::setTooltipIfHovered( _tr( "Reverses the mouse wheel zoom direction." ) );

    UI::separator( UI::SeparatorParams{ .extraScale = cSeparatorIndentMultiplier } );

    // presets of the camera controls: rotation with one mouse button, translation with another one,
    // roll with the rotation button and the primary modifier
    struct NavigationPreset
    {
        const char* name;
        MouseButton rotate, translate;
    };
    static constexpr std::array<NavigationPreset, 3> cNavigationPresets = { {
        { _t( "Middle Button (as in Blender, 3ds Max)" ), MouseButton::Middle, MouseButton::Right },
        { _t( "Left Button (as in MeshLab, Metashape)" ), MouseButton::Left, MouseButton::Right },
        { _t( "Right Button (as in Rhino)" ), MouseButton::Right, MouseButton::Middle },
    } };
    auto& mouseController = viewer->mouseController();
    const auto hasControl = [&] ( MouseMode mode, MouseButton btn, int mod )
    {
        const auto ctrl = mouseController.findControlByMode( mode );
        return ctrl && ctrl->btn == btn && ctrl->mod == mod;
    };
    int navigationPreset = -1; // custom controls
    std::vector<std::string> navigationPresetNames;
    for ( int i = 0; i < int( cNavigationPresets.size() ); ++i )
    {
        const auto& preset = cNavigationPresets[i];
        navigationPresetNames.push_back( _tr( preset.name ) );
        if ( hasControl( MouseMode::Rotation, preset.rotate, 0 ) && hasControl( MouseMode::Translation, preset.translate, 0 ) &&
            hasControl( MouseMode::Roll, preset.rotate, getGlfwModPrimaryCtrl() ) )
            navigationPreset = i;
    }
    ImGui::SetNextItemWidth( 250.0f * UI::scale() );
    if ( UI::combo( _tr( "Rotate With" ), &navigationPreset, navigationPresetNames, true, {}, _tr( "Custom" ) ) )
    {
        const auto& preset = cNavigationPresets[navigationPreset];
        mouseController.setMouseControl( { preset.translate, 0 }, MouseMode::Translation );
        mouseController.setMouseControl( { preset.rotate, 0 }, MouseMode::Rotation );
        mouseController.setMouseControl( { preset.rotate, getGlfwModPrimaryCtrl() }, MouseMode::Roll );
    }
    UI::setTooltipIfHovered( _tr( "Mouse buttons for rotating, moving and rolling the camera, as in other 3D programs. "
        "Each control can also be changed below." ) );

    for ( int i = 0; i < int( MouseMode::Count ); ++i )
    {
        MouseMode mode = MouseMode( i );
        if ( mode == MouseMode::None )
            continue;
        std::string modeName = getMouseModeString( mode );
        std::string ctrlStr = s_tr( "None" );
        auto ctrl = viewer->mouseController().findControlByMode( mode );
        if ( ctrl )
            ctrlStr = MouseController::getControlString( *ctrl );

        const float posY = ImGui::GetCursorPosY();
        ImGui::SetCursorPosY( posY + cRibbonButtonWindowPaddingY * UI::scale() / 2.f );
        ImGui::Text( "%s", _tr( modeName) );

        ImGui::SetCursorPosX( 110.0f * UI::scale() );
        ImGui::SetCursorPosY( posY - cRibbonButtonWindowPaddingY * UI::scale() / 2.f );

        auto plusPos = ctrlStr.rfind( '+' );
        std::string uniqueKeyStr = "##key" + std::to_string( i );
        if ( plusPos == std::string::npos )
        {
            // Draw button name in a frame
            ImGui::PushStyleVar( ImGuiStyleVar_FramePadding, { style.FramePadding.x, ( cRibbonButtonWindowPaddingY + 1 ) * UI::scale() } );
            UI::inputTextCenteredReadOnly( uniqueKeyStr.c_str(), ctrlStr, 54 * UI::scale() );
            ImGui::PopStyleVar();
            ImGui::SameLine();
        }
        else
        {
            // Draw modifier and key in separate frames
            ImGui::PushStyleVar( ImGuiStyleVar_ItemSpacing, { style.ItemSpacing.x * 0.25f, style.ItemSpacing.y } );

            ImGui::PushStyleVar( ImGuiStyleVar_FramePadding, { style.FramePadding.x, ( cRibbonButtonWindowPaddingY + 1 ) * UI::scale() } );
            auto modKeyUniqueStr = "##modifierKey" + std::to_string( i );
            UI::inputTextCenteredReadOnly( modKeyUniqueStr.c_str(), ctrlStr.substr( 0, plusPos ),
                // Expand the area in case of multiple modifiers (assume that is rarely used)
                std::max( 54.0f, 7 * float( plusPos ) ) * UI::scale() );
            ImGui::PopStyleVar();

            ImGui::SameLine();
            ImGui::SetCursorPosY( posY - cRibbonButtonWindowPaddingY * UI::scale() / 2.f );
            ImGui::Text( "+" );
            ImGui::SameLine();
            ImGui::SetCursorPosY( posY - cRibbonButtonWindowPaddingY * UI::scale() / 2.f );

            ImGui::PushStyleVar( ImGuiStyleVar_FramePadding, { style.FramePadding.x, ( cRibbonButtonWindowPaddingY + 1 ) * UI::scale() } );
            UI::inputTextCenteredReadOnly( uniqueKeyStr.c_str(), ctrlStr.substr( plusPos + 1 ), 54 * UI::scale() );
            ImGui::PopStyleVar();

            ImGui::PopStyleVar();
        }

        ImGui::SetCursorPosX( menuWidth - 120.0f * UI::scale() );
        ImGui::SetCursorPosY( posY - cRibbonButtonWindowPaddingY * UI::scale() / 2.f );
        UI::buttonCommonSize( fmt::format( "{}##{}", _tr( "Set other" ), i ).c_str(), Vector2f( 80 * UI::scale(), 0 ) );
        if ( ImGui::IsItemHovered() )
        {
            ImGui::BeginTooltip();
            ctrlStr = ShortcutManager::getModifierString( getGlfwModPrimaryCtrl() );
            ImGui::Text( "%s (%s/%s/Shift)", _tr( "Click here with preferred mouse button \nwith/without modifier" ), getAltModName(), ctrlStr.c_str() );
            ImGui::EndTooltip();

            if ( ImGui::GetIO().MouseClicked[0] || ImGui::GetIO().MouseClicked[1] || ImGui::GetIO().MouseClicked[2] )
            {
                MouseButton clikedBtn = MouseButton::Left;
                if ( ImGui::GetIO().MouseClicked[1] )
                    clikedBtn = MouseButton::Right;
                else if ( ImGui::GetIO().MouseClicked[2] )
                    clikedBtn = MouseButton::Middle;

                int modifier = 0;
                if ( ImGui::IsKeyDown( UI::getImGuiModPrimaryCtrl() ) )
                    modifier |= getGlfwModPrimaryCtrl();
                if ( ImGui::GetIO().KeyAlt )
                    modifier |= GLFW_MOD_ALT;
                if ( ImGui::GetIO().KeyShift )
                    modifier |= GLFW_MOD_SHIFT;

                viewer->mouseController().setMouseControl( { clikedBtn,modifier }, mode );
            }
        }
    }

    std::string keysListWithAlt;
    for ( int i = 0; i < int( MouseMode::Count ); ++i )
    {
        MouseMode mode = MouseMode( i );
        auto ctrl = viewer->mouseController().findControlByMode( mode );
        if ( !ctrl || ( ctrl->mod & GLFW_MOD_ALT ) != 0 )
            continue;
        MouseController::MouseControlKey ctrlAlt = *ctrl;
        ctrlAlt.mod |= GLFW_MOD_ALT;
        if ( !keysListWithAlt.empty() )
            keysListWithAlt += ", ";
        keysListWithAlt += MouseController::getControlString( ctrlAlt );
    }
    UI::transparentTextWrapped( _tr( "Camera controls can also be used with %s" ), getAltModName() );
    if ( !keysListWithAlt.empty() )
        UI::setTooltipIfHovered( keysListWithAlt );
}

void ViewerSettingsPlugin::drawSpaceMouseSettings_( float menuWidth )
{
    drawSeparator_( _t( "Spacemouse" ) );

    bool anyChanged = false;
    auto drawSlider = [&anyChanged, menuWidth] ( const char* label, float& value )
    {
        int valueAbs = int( std::fabs( value ) );
        bool inverse = value < 0.f;
        ImGui::SetNextItemWidth( menuWidth * 0.6f );
        bool changed = UI::slider<NoUnit>( label, valueAbs, 10, 100 );
        ImGui::SameLine( menuWidth * 0.78f );
        const float cursorPosY = ImGui::GetCursorPosY();
        ImGui::SetCursorPosY( cursorPosY + ( cInputPadding - cCheckboxPadding ) * UI::scale() );
        changed = UI::checkbox( ( s_tr( "Inverse" ) + "##" + label ).c_str(), &inverse ) || changed;
        if ( changed )
            value = valueAbs * ( inverse ? -1.f : 1.f );
        anyChanged = anyChanged || changed;
    };

    const auto& style = ImGui::GetStyle();
    ImGui::PushStyleVar( ImGuiStyleVar_ItemSpacing, { style.ItemSpacing.x, style.ItemSpacing.y * 1.5f } );
    ImGui::Text( "%s", _tr( "Translation Sensitivity" ) );
    ImGui::PopStyleVar();

    ImGui::PushStyleVar( ImGuiStyleVar_FramePadding, { style.FramePadding.x, cButtonPadding * UI::scale() } );

    drawSlider( "X##translate", spaceMouseParams_.translateScale[0] );
    drawSlider( "Y##translate", spaceMouseParams_.translateScale[2] );
    ImGui::PushStyleVar( ImGuiStyleVar_ItemSpacing, { style.ItemSpacing.x, style.ItemSpacing.y * 2.0f } );
    drawSlider( "Zoom##translate", spaceMouseParams_.translateScale[1] );
    ImGui::PopStyleVar();

    ImGui::PushStyleVar( ImGuiStyleVar_ItemSpacing, { style.ItemSpacing.x, style.ItemSpacing.y * 1.5f } );
    ImGui::Text( "%s", _tr( "Rotation Sensitivity" ) );
    ImGui::PopStyleVar();

    drawSlider( "Ox##rotate", spaceMouseParams_.rotateScale[0] );
    drawSlider( "Oy##rotate", spaceMouseParams_.rotateScale[1] );
    ImGui::PushStyleVar( ImGuiStyleVar_ItemSpacing, { style.ItemSpacing.x, style.ItemSpacing.y * 2.0f } );
    drawSlider( "Oz##rotate", spaceMouseParams_.rotateScale[2] );
    ImGui::PopStyleVar( 2 );

    anyChanged = UI::checkboxValid( _tr( "Suppress Zoom by Mouse Scroll" ), &spaceMouseParams_.suppressMouseScrollZoom, viewer->spaceMouseController().canDriverSendScroll() ) || anyChanged;
    UI::setTooltipIfHovered( _tr( "This mode is recommended if you have 3Dconnexion driver installed, which sends fake mouse scroll events resulting in double reaction on SpaceMouse movement and camera tremble." ) );

    if ( anyChanged )
        getViewerInstance().spaceMouseController().setParameters(spaceMouseParams_);
}

void ViewerSettingsPlugin::drawTouchpadSettings_()
{
    const auto& style = ImGui::GetStyle();

    drawSeparator_( _t( "Touchpad" ) );

    const std::vector<std::string> swipeModeList = { _tr( "Swipe Rotates Camera" ), _tr( "Swipe Moves Camera" ), _tr( "Swipe Does Nothing" ) };
    assert( swipeModeList.size() == (size_t)TouchpadParameters::SwipeMode::Count );

    ImGui::PushStyleVar( ImGuiStyleVar_ItemSpacing, { style.ItemSpacing.x, style.ItemSpacing.y * 1.5f } );
    bool updateSettings = false;
    if ( UI::checkbox( _tr( "Enable Touchpad Gestures" ), &touchpadParameters_.gesturesEnabled ) )
        updateSettings = true;
    if ( UI::checkbox( _tr( "Ignore Kinetic Movements" ), &touchpadParameters_.ignoreKineticMoves ) )
        updateSettings = true;
    if ( UI::checkbox( _tr( "Allow System to Interrupt Gestures" ), &touchpadParameters_.cancellable ) )
        updateSettings = true;
    ImGui::PopStyleVar();

    ImGui::PushStyleVar( ImGuiStyleVar_FramePadding, { style.FramePadding.x, cButtonPadding * UI::scale() } );
    if ( UI::combo( _tr( "Swipe Mode" ), (int*)&touchpadParameters_.swipeMode, swipeModeList ) )
        updateSettings = true;
    ImGui::PopStyleVar();
    if ( updateSettings )
        viewer->touchpadController().setParameters( touchpadParameters_ );
}

void ViewerSettingsPlugin::drawMcpSettings_()
{
    #ifndef MESHLIB_NO_MCP
    drawSeparator_( _t( "MCP" ) );

    Mcp::Server& server = Mcp::getDefaultServer();

    bool enableNow = server.isRunning();
    if ( UI::checkbox( _tr( "Enable in This Session" ), &enableNow ) )
        server.setRunning( enableNow );

    bool enableByDefault = McpSettings::getEnableByDefault();
    if ( UI::checkbox( _tr( "Enable by Default" ), &enableByDefault ) )
        McpSettings::setEnableByDefault( enableByDefault );

    ImGui::SetNextItemWidth( ImGui::GetFrameHeight() * 3 );
    if ( McpSettings::isPortLockedFromCmdLine() )
    {
        UI::readOnlyValue<NoUnit>( _tr( "Port" ), server.getParams().port );
        UI::setTooltipIfHovered( _tr( "Port forced by -mcpPort command-line flag" ) );
    }
    else
    {
        int port = McpSettings::getPort();
        if ( UI::input<NoUnit>( _tr( "Port" ), port, 1, 65535, {}, UI::defaultSliderFlags, 0, 0 ) )
            McpSettings::setPort( port );
        if ( ImGui::IsItemDeactivatedAfterEdit() )
            McpSettings::applyToServer();
    }
    #endif
}

void ViewerSettingsPlugin::drawMruInnerFormats_( float menuWidth )
{
    drawSeparator_( _t( "MRU Inner Formats" ) );

    const std::vector<std::string> meshFormatNames = { "CTM", "PLY", "MRMESH" };
    const std::vector<std::string> pointsFormatNames = { meshFormatNames[0], meshFormatNames[1] };
    const std::vector<std::string> voxelsFormatNames = { "VDB", "RAW" };

    const std::vector<std::string> meshFormatTooltips = { _tr( "Slowest, high memory consumption, but best compression (typically) format" ),
                                                    _tr( "Fast and still relatively small format" ),
                                                    _tr( "Largest by size, but fastest to load / save and without any losses" ) };
    const std::vector<std::string> pointsFormatTooltips = { meshFormatTooltips[0], meshFormatTooltips[1] };
    const std::vector<std::string> voxelsFormatTooltips = { _tr( "Fast and efficient format for sparse data" ),
                                                            _tr( "Simplest but high disk space consumption format" ) };

    std::string format = SceneSettings::get( SceneSettings::StringType::MeshSerializeFormat );
    if ( format == ".ctm" )
        mruFormatParameters_.meshFormat = MruFormatParameters::MeshFormat::Ctm;
    else if ( format == ".mrmesh" )
        mruFormatParameters_.meshFormat = MruFormatParameters::MeshFormat::Mrmesh;
    else // format == ".ply"
        mruFormatParameters_.meshFormat = MruFormatParameters::MeshFormat::Ply;

    format = SceneSettings::get( SceneSettings::StringType::PointsSerializeFormat );
    if ( format == ".ctm" )
        mruFormatParameters_.pointsFormat = MruFormatParameters::PointsFormat::Ctm;
    else // format == ".ply"
        mruFormatParameters_.pointsFormat = MruFormatParameters::PointsFormat::Ply;

    #ifndef MESHLIB_NO_VOXELS
    format = SceneSettings::get( SceneSettings::StringType::VoxelsSerializeFormat );
    if ( format == ".raw" )
        mruFormatParameters_.voxelsFormat = MruFormatParameters::VoxelsFormat::Raw;
    else // format == ".vdb"
        mruFormatParameters_.voxelsFormat = MruFormatParameters::VoxelsFormat::Vdb;
    #endif

    ImGui::PushItemWidth( menuWidth * 0.5f );
    if ( UI::combo( _tr( "Mesh Format" ), ( int* )&mruFormatParameters_.meshFormat, meshFormatNames, true, meshFormatTooltips ) )
    {
        switch ( mruFormatParameters_.meshFormat )
        {
        case MruFormatParameters::MeshFormat::Ctm:
            format = ".ctm";
            break;
        case MruFormatParameters::MeshFormat::Mrmesh:
            format = ".mrmesh";
            break;
        case MruFormatParameters::MeshFormat::Ply:
        default:
            format = ".ply";
            break;
        }
        SceneSettings::set( SceneSettings::StringType::MeshSerializeFormat, format );
    }

    if ( UI::combo( _tr( "Points Format" ), ( int* )&mruFormatParameters_.pointsFormat, pointsFormatNames, true, pointsFormatTooltips ) )
    {
        switch ( mruFormatParameters_.pointsFormat )
        {
        case MruFormatParameters::PointsFormat::Ctm:
            format = ".ctm";
            break;
        case MruFormatParameters::PointsFormat::Ply:
        default:
            format = ".ply";
            break;
        }
        SceneSettings::set( SceneSettings::StringType::PointsSerializeFormat, format );
    }
    #ifndef MESHLIB_NO_VOXELS
    if ( UI::combo( _tr( "Voxels Format" ), ( int* )&mruFormatParameters_.voxelsFormat, voxelsFormatNames, true, voxelsFormatTooltips ) )
    {
        switch ( mruFormatParameters_.voxelsFormat )
        {
        case MruFormatParameters::VoxelsFormat::Raw:
            format = ".raw";
            break;
        case MruFormatParameters::VoxelsFormat::Vdb:
        default:
            format = ".vdb";
            break;
        }
        SceneSettings::set( SceneSettings::StringType::VoxelsSerializeFormat, format );
    }
    #endif
    ImGui::PopItemWidth();
}

void ViewerSettingsPlugin::drawCustomSettings_( const std::string& separatorName, bool needSeparator )
{
    if ( comboSettings_[size_t( activeTab_ )].empty() )
        return;
    int numRequired = 0;
    for ( auto& settings : comboSettings_[size_t( activeTab_ )] )
    {
        if ( settings->separatorName() == separatorName )
            ++numRequired;
    }
    if ( numRequired == 0 )
        return;
    if ( needSeparator )
        UI::separator( UI::SeparatorParams{ .label = s_tr( separatorName), .extraScale = cSeparatorIndentMultiplier } );
    for ( auto& settings : comboSettings_[size_t( activeTab_ )] )
    {
        if ( settings->separatorName() == separatorName )
            settings->draw();
    }
}


void ViewerSettingsPlugin::drawSeparator_( const std::string& separatorName )
{
    UI::separator( UI::SeparatorParams{ .label = s_tr( separatorName), .extraScale = cSeparatorIndentMultiplier } );
    drawCustomSettings_( separatorName, false );
}

void ViewerSettingsPlugin::updateDialog_()
{
    orderedTab_ = TabType::Count;
    updateThemes();

    tempUserScaling_ = viewer->getMenuPlugin()->getUserScaling();
    spaceMouseParams_ = viewer->spaceMouseController().getParameters();
    touchpadParameters_ = viewer->touchpadController().getParameters();
}

void ViewerSettingsPlugin::resetSettings_()
{
    viewer->getViewerSettingsManager()->resetSettings( *viewer );

    for ( size_t tabType = size_t( 0 ); tabType < size_t( TabType::Count ); tabType++ )
        for ( auto& settings : comboSettings_[ tabType ] )
            settings->reset();

    CommandLoop::appendCommand( [shadowGl = shadowGl_.get()] ()
    {
        shadowGl->enable( false );
    } );

    if ( auto& settingsManager = viewer->getViewerSettingsManager() )
        settingsManager->saveString( "multisampleAntiAliasing", "invalid" );// invalidate record, so next time - default value will be used

    updateDialog_();
}

MR_REGISTER_RIBBON_ITEM( ViewerSettingsPlugin )

}
