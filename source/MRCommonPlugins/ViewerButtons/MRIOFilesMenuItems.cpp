#include "MRIOFilesMenuItems.h"
#include "MRMesh/MRChrono.h"
#include "MRViewer/MRColorTheme.h"
#include "MRViewer/MRFileDialog.h"
#include "MRViewer/MRMouseController.h"
#include "MRViewer/MRRecentFilesStore.h"
#include "MRViewer/MRViewport.h"
#include "MRViewer/MROpenObjects.h"
#include "MRViewer/MRFileLoadOptions.h"
#include "MRViewer/MRUnitSettings.h"
#include "MRMesh/MRDirectory.h"
#include "MRMesh/MRLinesLoad.h"
#include "MRMesh/MRMeshLoad.h"
#include "MRMesh/MRSceneLoad.h"
#include "MRMesh/MRPointsLoad.h"
#include "MRMesh/MRSerializer.h"
#include "MRViewer/MRAppendHistory.h"
#include "MRMesh/MRObjectLoad.h"
#include "MRMesh/MRStringConvert.h"
#include "MRMesh/MRChangeSceneAction.h"
#include "MRViewer/MRProgressBar.h"
#include "MRMesh/MRObjectSave.h"
#include "MRMesh/MRMeshSave.h"
#include "MRMesh/MRLinesSave.h"
#include "MRMesh/MRPointsSave.h"
#include "MRMesh/MRDistanceMapSave.h"
#include "MRMesh/MRDistanceMapLoad.h"
#include "MRMesh/MRGcodeLoad.h"
#include "MRMesh/MRGcodeSave.h"
#include "MRMesh/MRObjectMesh.h"
#include "MRMesh/MRObjectLines.h"
#include "MRMesh/MRObjectPoints.h"
#include "MRMesh/MRObjectDistanceMap.h"
#include "MRMesh/MRObjectGcode.h"
#include "MRMesh/MRSceneRoot.h"
#include "MRViewer/MRRibbonMenu.h"
#include "MRViewer/MRViewer.h"
#include "MRViewer/MRViewerSignals.h"
#include "MRViewer/MRViewportCornerController.h"
#include "MRViewer/MRViewportGlobalBasis.h"
#include "MRMesh/MRImageSave.h"
#include "MRMesh/MRObjectsAccess.h"
#include "MRMesh/MRIOFormatsRegistry.h"
#include "MRViewer/MRCommandLoop.h"
#include "MRViewer/MRViewerSettingsManager.h"
#include "MRViewer/MRSceneCache.h"
#include "MRMesh/MRMeshSaveObj.h"
#include "MRViewer/MRShowModal.h"
#include "MRViewer/MRSaveObjects.h"
#include "MRViewer/MRViewerInstance.h"
#include "MRViewer/MRSwapRootAction.h"
#include "MRViewer/MRViewerEventsListener.h"
#include "MRViewer/ImGuiHelpers.h"
#include "MRViewer/MRUIStyle.h"
#include "MRViewer/MRLambdaRibbonItem.h"
#include "MRIOExtras/MRPng.h"
#include "MRViewer/MRRibbonFontHolder.h"
#include "MRViewer/MRImGuiMultiViewport.h"
#include "MRViewer/MRI18n.h"

#ifndef MESHLIB_NO_VOXELS
#include "MRVoxels/MRObjectVoxels.h"
#include "MRVoxels/MRVoxelsLoad.h"
#include "MRVoxels/MRVoxelsSave.h"
#ifndef MRVOXELS_NO_DICOM
#include "MRVoxels/MRDicom.h"
#endif
#endif

#include "MRPch/MRSpdlog.h"
#include "MRPch/MRWasm.h"

#ifndef __EMSCRIPTEN__
#include <fmt/chrono.h>
#endif

#ifdef _WIN32
#define GLFW_EXPOSE_NATIVE_WIN32
#include "MRViewer/MRGladGlfw.h"
#include <GLFW/glfw3native.h>
#endif

#if !defined( _WIN32 ) && !defined( __EMSCRIPTEN__ )
#include <clip.h>
#endif

#include <unordered_set>

namespace
{

using namespace MR;

void sSelectRecursive( Object& obj )
{
    obj.select( true );
    for ( auto& child : obj.children() )
        if ( child )
            sSelectRecursive( *child );
}

bool isMobileBrowser()
{
#ifndef __EMSCRIPTEN__
    return false;
#else
    static const auto isMobile = EM_ASM_INT( return is_mobile(); );
    return bool( isMobile );
#endif
}

bool checkPaths( const std::vector<std::filesystem::path>& paths, const MR::IOFilters& filters )
{
    if ( std::any_of( paths.begin(), paths.end(), [&] ( auto&& path )
    {
        std::error_code ec;
        if ( is_directory( path, ec ) )
            return true;
        const auto ext = toLower( utf8string( path.extension() ) );
        return std::any_of( filters.begin(), filters.end(), [&ext] ( auto&& filter )
        {
            return filter.isSupportedExtension( ext );
        } );
    } ) )
        return true;

    for ( int i = 0; i < paths.size(); ++i )
        spdlog::info( "path #{}: {}", i, utf8string( paths[i] ) );
    showError( stringUnsupportedFileExtension() );
    return false;
}

#ifdef __EMSCRIPTEN__

Json::Value prepareJsonObjHierarchyRecursive( const MR::Object& obj )
{
    Json::Value root;
    root["Name"] = obj.name();
    for (const auto& child : obj.constChildren())
    {
        root["Children"].append( prepareJsonObjHierarchyRecursive( *child ) );
    }
    return root;
}

Json::Value prepareJsonObjsHierarchy( const std::vector<std::shared_ptr<MR::Object>>& objs )
{
    Json::Value root;
    for (const auto& obj : objs )
        root["Children"].append( prepareJsonObjHierarchyRecursive( *obj ) );
    return root;
}
#endif

}


#ifdef __EMSCRIPTEN__
extern "C" {

EMSCRIPTEN_KEEPALIVE void emsAddFilesToScene( int count, const char** filenames, int contextId )
{
    using namespace MR;
    auto filters = MeshLoad::getFilters() | LinesLoad::getFilters() | PointsLoad::getFilters() | SceneLoad::getFilters() | DistanceMapLoad::getFilters() | GcodeLoad::Filters
#ifndef MESHLIB_NO_VOXELS
        | VoxelsLoad::getFilters()
#endif
    ;
#ifdef __EMSCRIPTEN_PTHREADS__
        filters = filters | ObjectLoad::getFilters();
#else
        filters = filters | AsyncObjectLoad::getFilters();
#endif
    std::vector<std::filesystem::path> paths( count );
    for ( int i = 0; i < count; ++i )
        paths[i] = pathFromUtf8( filenames[i] );
    if ( !checkPaths( paths, filters ) )
        return;
    FileLoadOptions opts;
    opts.loadedCallback = [contextId]( const std::vector<std::shared_ptr<Object>>& objs, const std::string& errors, const std::string& warnings )
    {
        auto hierarchyRoot = prepareJsonObjsHierarchy(objs);
        hierarchyRoot["Errors"] = errors;
        hierarchyRoot["Warnings"] = warnings;
        auto hierarchyLine = hierarchyRoot.toStyledString();
        // the scene may have changed outside a frame (in the single-threaded build files finish loading there),
        // so the cache may still hold the last frame's selection; the page may call into the viewer (e.g. open a tool on the loaded objects)
        // as soon as it is notified, before the next frame refreshes it
        SceneCache::invalidateAll();
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdollar-in-identifier-extension"
        EM_ASM( emplace_file_in_local_FS_and_open_notifier[$0]( UTF8ToString($1) ), contextId, hierarchyLine.c_str() );
#pragma GCC diagnostic pop
    };
    getViewerInstance().loadFiles( paths, opts );
}

EMSCRIPTEN_KEEPALIVE void emsGetObjectFromScene( const char* objectName, const char* filename )
{
    using namespace MR;
    auto obj = SceneRoot::get().find( objectName );
    if ( !obj )
        return;
    auto res = saveObjectToFile( *obj, pathFromUtf8(filename), { .backupOriginalFile = false} );
    if ( !res )
        showError( res.error() );
}

}
#endif


namespace MR
{

OpenFilesMenuItem::OpenFilesMenuItem() :
    RibbonMenuItem( "Open files" )
{
    type_ = RibbonItemType::ButtonWithDrop;
    // required to be deferred, resent items store to be initialized
    CommandLoop::appendCommand( [&] ()
    {
        if ( const auto * openDirInfo = RibbonSchemaHolder::findItem( "Open directory" ) )
        {
            openDirectoryItem_ = std::dynamic_pointer_cast<OpenDirectoryMenuItem>( openDirInfo->item );
        }
        else
        {
            spdlog::warn( "Cannot find \"Open directory\" menu item for recent files." );
            assert( false );
        }

        setupListUpdate_();
        connect( &getViewerInstance() );
        // required to be deferred, for valid emscripten static constructors order
        filters_ =
#ifndef __EMSCRIPTEN__
            AllFilter |
#endif
            MeshLoad::getFilters() | LinesLoad::getFilters() | PointsLoad::getFilters() | SceneLoad::getFilters() | DistanceMapLoad::getFilters() | GcodeLoad::Filters | ObjectLoad::getFilters();
#if defined( __EMSCRIPTEN__ ) && !defined( __EMSCRIPTEN_PTHREADS__ )
        filters_ = filters_ | AsyncObjectLoad::getFilters();
#endif
        parseLaunchParams_();
    }, CommandLoop::StartPosition::AfterPluginInit );
}

OpenFilesMenuItem::~OpenFilesMenuItem()
{
    disconnect();
}

bool OpenFilesMenuItem::action()
{
    openFilesDialogAsync( [&] ( const std::vector<std::filesystem::path>& filenames )
    {
        if ( filenames.empty() )
            return;
        if ( !checkPaths( filenames, filters_ ) )
            return;
        getViewerInstance().loadFiles( filenames );
    }, { .filters = filters_ } );
    return false;
}

const RibbonMenuItem::DropItemsList& OpenFilesMenuItem::dropItems() const
{
    return dropList_;
}

void OpenFilesMenuItem::dragEntrance_( bool entered )
{
    dragging_ = entered;
    auto& v = getViewerInstance();
    v.incrementForceRedrawFrames( v.forceRedrawMinimumIncrementAfterEvents, true );

}

bool OpenFilesMenuItem::dragOver_( int x, int y )
{
    dragPos_ = Vector2i( x, y );
    return dragging_;
}

bool OpenFilesMenuItem::dragDrop_( const std::vector<std::filesystem::path>& paths )
{
    dragging_ = false;
    if ( paths.empty() )
        return false;

    // if drop to menu scene window -> add objects
    // if drop to viewport -> replace objects
    auto& viewerRef = getViewerInstance();
    auto menu = viewerRef.getMenuPluginAs<RibbonMenu>();

    if ( ProgressBar::isOrdered() )
    {
        if ( menu )
            menu->pushNotification( { .text = _tr( "Another operation in progress." ), .lifeTimeSec = 3.0f } );
        return true;
    }

    if ( !checkPaths( paths, filters_ ) )
        return false;

    FileLoadOptions options{ .undoPrefix = _t( "Drop {}" ) };
    if ( menu )
    {
        auto sceneBoxSize = menu->getSceneSize();
        auto mousePos = viewerRef.mouseController().getMousePos();
        auto headerHeight = viewerRef.framebufferSize.y - sceneBoxSize.y;
        if ( mousePos.x > sceneBoxSize.x || mousePos.y < headerHeight )
            options.replaceMode = FileLoadOptions::ReplaceMode::ForceReplace;
        else
            options.replaceMode = FileLoadOptions::ReplaceMode::ForceAdd;
    }

    if ( viewerRef.getSortDroppedFiles() )
    {
        auto sortedPaths = paths;
        std::sort( sortedPaths.begin(), sortedPaths.end() );
        return viewerRef.loadFiles( sortedPaths, options );
    }
    else
        return viewerRef.loadFiles( paths, options );
}

void OpenFilesMenuItem::preDraw_()
{
    if ( !dragging_ || !ImGui::GetCurrentContext() )
        return;

    if ( ProgressBar::isOrdered() )
        return;

    auto* drawList = ImGui::GetForegroundDrawList();
    if ( !drawList )
        return;

    bool addAreaHovered = false;

    auto menu = getViewerInstance().getMenuPluginAs<RibbonMenu>();
    if ( menu )
    {
        auto sceneBoxSize = menu->getSceneSize();
        auto headerHeight = getViewerInstance().framebufferSize.y - sceneBoxSize.y;
        if ( dragPos_.x <= sceneBoxSize.x && dragPos_.y >= headerHeight )
            addAreaHovered = true;
    }

    auto mainColor = ColorTheme::getRibbonColor( ColorTheme::RibbonColorsType::BackgroundSecStyle );
    auto secondColor = ColorTheme::getRibbonColor( ColorTheme::RibbonColorsType::Background );
    
    ImVec2 offset = ImVec2( 10.0f, 10.0f ) * UI::scale();
    ImVec2 min = ImGuiMV::Window2ScreenSpaceImVec2( offset );
    ImVec2 max = ImGuiMV::Window2ScreenSpaceImVec2( ImVec2( Vector2f( getViewerInstance().framebufferSize ) ) - offset );
    drawList->AddRectFilled( min, max,
        ( addAreaHovered ? secondColor : mainColor ).scaledAlpha( 0.8f ).getUInt32(), 10.0f * UI::scale() );
    drawList->AddRect( min, max, ColorTheme::getRibbonColor( ColorTheme::RibbonColorsType::Borders ).getUInt32(), 10.0f * UI::scale(), 0, 2.0f * UI::scale() );

    RibbonFontHolder bigFont( RibbonFontManager::FontType::Headline );

    auto textSize = ImGui::CalcTextSize( _tr( "Load as Scene" ) );
    auto textPos = ImVec2( 0.5f * ( max.x + min.x - textSize.x ), 0.5f * ( max.y + min.y - textSize.y ) );
    drawList->AddText( textPos, ImGui::GetColorU32( ImGuiCol_Text ), _tr( "Load as Scene" ) );

    if ( menu )
    {
        auto sceneBoxSize = menu->getSceneSize();
        min.y += ( getViewerInstance().framebufferSize.y - sceneBoxSize.y );
        max.x = min.x + sceneBoxSize.x - offset.x * 2.f;
        drawList->AddRectFilled( min, max, ( addAreaHovered ? mainColor : secondColor ).scaledAlpha( 0.8f ).getUInt32(), 10.0f * UI::scale() );
        drawList->AddRect( min, max, ColorTheme::getRibbonColor( ColorTheme::RibbonColorsType::Borders ).getUInt32(), 10.0f * UI::scale(), 0, 2.0f * UI::scale() );

        textSize = ImGui::CalcTextSize( _tr( "Add Files" ) );
        textPos = ImVec2( 0.5f * ( max.x + min.x - textSize.x ), 0.5f * ( max.y + min.y - textSize.y ) );
        drawList->AddText( textPos, ImGui::GetColorU32( ImGuiCol_Text ), _tr( "Add Files" ) );
    }

    bigFont.popFont();
}

void OpenFilesMenuItem::parseLaunchParams_()
{
    std::vector<std::filesystem::path> supportedFiles;
    std::vector<int> processedArgs;
    auto& viewer = getViewerInstance();
    for ( int i = 0; i < viewer.commandArgs.size(); ++i )
    {
        const auto argAsPath = pathFromUtf8( viewer.commandArgs[i] );
        if ( viewer.isSupportedFormat( argAsPath ) )
        {
            supportedFiles.push_back( argAsPath );
            processedArgs.push_back( i );
        }
    }
    if ( !supportedFiles.empty() )
    {
        for ( int i = int( processedArgs.size() ) - 1; i >= 0; --i )
            viewer.commandArgs.erase( viewer.commandArgs.begin() + processedArgs[i] );
        viewer.loadFiles( supportedFiles );
    }
}

void OpenFilesMenuItem::setupListUpdate_()
{
    if ( recentStoreConnection_.connected() )
        return;

    const auto cutLongFileNames = [this]
    {
        static constexpr size_t fileNameLimit = 75;

        for ( int i = 0; i < dropList_.size(); ++i )
        {
            auto pathStr = utf8string( recentPathsCache_[i] );
            const auto size = pathStr.size();
            if ( size > fileNameLimit )
                pathStr = pathStr.substr( 0, fileNameLimit / 2 ) + " ... " + pathStr.substr( size - fileNameLimit / 2 );

            auto filesystemPath = recentPathsCache_[i];
            dropList_[i] = std::make_shared<LambdaRibbonItem>( pathStr + "##" + std::to_string( i ), [this, filesystemPath]
            {
                std::error_code ec;
                if ( std::filesystem::is_directory( filesystemPath, ec ) )
                {
                    if ( openDirectoryItem_ )
                        openDirectoryItem_->openDirectory( filesystemPath );
                }
                else
                {
                    getViewerInstance().loadFiles( { filesystemPath } );
                }
            } );
        }
    };

    recentStoreConnection_ = getViewerInstance().recentFilesStore().onUpdate( [this, cutLongFileNames] ( const FileNamesStack& fileNamesStack )
    {
        recentPathsCache_ = fileNamesStack;
        dropList_.resize( recentPathsCache_.size() );
        cutLongFileNames();
    } );
    recentPathsCache_ = getViewerInstance().recentFilesStore().getStoredFiles();
    dropList_.resize( recentPathsCache_.size() );
    cutLongFileNames();
}

OpenDirectoryMenuItem::OpenDirectoryMenuItem() :
    RibbonMenuItem( "Open directory" )
{
}

#if !defined( MESHLIB_NO_VOXELS ) && !defined( MRVOXELS_NO_DICOM )
void sOpenDICOMs( const std::filesystem::path & directory )
{
    ProgressBar::orderWithMainThreadPostProcessing( "Open DICOMs", [directory] () -> std::function<void()>
    {
        if ( auto loadRes = makeObjectTreeFromFolder( directory, true, ProgressBar::callBackSetProgress ) )
        {
            return [obj = std::move( loadRes->obj ), directory, warnings = std::move( loadRes->warnings ) ]
            {
                sSelectRecursive( *obj );
                AppendHistory<ChangeSceneAction>( _t( "Open DICOMs" ), obj, ChangeSceneAction::Type::AddObject );
                SceneRoot::get().addChild( obj );
                getViewerInstance().viewport().preciseFitDataToScreenBorder( { 0.9f } );
                getViewerInstance().recentFilesStore().storeFile( directory );
                if ( getAllObjectsInTree( obj.get() ).size() == 1 )
                {
                    std::filesystem::path scenePath = directory;
                    scenePath += ".mru";
                    getViewerInstance().onSceneSaved( scenePath, false );
                }
                if ( !warnings.empty() )
                    pushNotification( { .text = warnings, .type = NotificationType::Warning } );
            };
        }
        else
        {
            return [error = loadRes.error()]
            {
                showError( error );
            };
        }
    } );
}
#endif

std::string OpenDirectoryMenuItem::isAvailable( const std::vector<std::shared_ptr<const Object>>& ) const
{
    const std::string reason = isMobileBrowser() ? s_tr( "This web browser doesn't support directory selection" ) : std::string();
    return reason;
}

bool OpenDirectoryMenuItem::action()
{
    openFolderDialogAsync( [this] ( auto&& path ) { openDirectory( path ); }, {}, true );
    return false;
}

void OpenDirectoryMenuItem::openDirectory( const std::filesystem::path& directory ) const
{
    if ( directory.empty() )
        return;

    bool isAnySupportedFiles = isSupportedFileInSubfolders( directory );
    if ( isAnySupportedFiles )
    {
        ProgressBar::orderWithMainThreadPostProcessing( "Open Directory", [directory] ()->std::function<void()>
        {
            if ( auto loadRes = makeObjectTreeFromFolder( directory, false, ProgressBar::callBackSetProgress ) )
            {
                return [obj = std::move( loadRes->obj ), directory, warnings = std::move( loadRes->warnings ) ]
                {
                    sSelectRecursive( *obj );
                    AppendHistory<ChangeSceneAction>( _t( "Open Directory" ), obj, ChangeSceneAction::Type::AddObject );
                    SceneRoot::get().addChild( obj );
                    getViewerInstance().viewport().preciseFitDataToScreenBorder( { 0.9f } );
                    getViewerInstance().recentFilesStore().storeFile( directory );
                    getViewerInstance().signals().objectsLoadedSignal( { obj }, {}, warnings );
                    if ( !warnings.empty() )
                        pushNotification( { .text = warnings, .type = NotificationType::Warning } );
                };
            }
            else
            {
                return [error = loadRes.error()]
                {
                    showError( error );
                };
            }
        } );
    }
}

#if !defined( MESHLIB_NO_VOXELS ) && !defined( MRVOXELS_NO_DICOM )
OpenDICOMsMenuItem::OpenDICOMsMenuItem() :
    RibbonMenuItem( "Open DICOMs" )
{
}

bool OpenDICOMsMenuItem::action()
{
    openFolderDialogAsync( [] ( const std::filesystem::path& directory )
    {
        if ( directory.empty() )
            return;
        sOpenDICOMs( directory );
    }, {}, true );
    return false;
}
#endif

namespace {

struct SaveInfo
{
    ViewerSettingsManager::ObjType objType;
    const IOFilters& baseFilters;
};

std::optional<SaveInfo> getObjectSaveInfo( const Object& obj )
{
    if ( dynamic_cast<const ObjectMesh*>( &obj ) )
        return SaveInfo{ ViewerSettingsManager::ObjType::Mesh, MeshSave::getFilters() };
    if ( dynamic_cast<const ObjectLines*>( &obj ) )
        return SaveInfo{ ViewerSettingsManager::ObjType::Lines, LinesSave::getFilters() };
    if ( dynamic_cast<const ObjectPoints*>( &obj ) )
        return SaveInfo{ ViewerSettingsManager::ObjType::Points, PointsSave::getFilters() };
    if ( dynamic_cast<const ObjectDistanceMap*>( &obj ) )
        return SaveInfo{ ViewerSettingsManager::ObjType::DistanceMap, DistanceMapSave::getFilters() };
    if ( dynamic_cast<const ObjectGcode*>( &obj ) )
        return SaveInfo{ ViewerSettingsManager::ObjType::Gcode, GcodeSave::Filters };
#ifndef MESHLIB_NO_VOXELS
    if ( dynamic_cast<const ObjectVoxels*>( &obj ) )
        return SaveInfo{ ViewerSettingsManager::ObjType::Voxels, VoxelsSave::getFilters() };
#endif
    return {};
}

/// returns nullopt if objs has no VisualObject or its VisualObjects do not all map to one saver
template<typename T>
std::optional<SaveInfo> getSaveInfo( const std::vector<std::shared_ptr<T>> & objs )
{
    std::optional<SaveInfo> res;
    for ( const auto & obj : objs )
    {
        if ( !dynamic_cast<const VisualObject*>( obj.get() ) )
            continue; // skip not VisualObjects
        auto info = getObjectSaveInfo( *obj );
        if ( !info || ( res && res->objType != info->objType ) )
            return {};
        if ( !res )
            res.emplace( *info );
    }
    return res;
}

} //anonymous namespace

SaveObjectMenuItem::SaveObjectMenuItem() :
    RibbonMenuItem( "Save object" )
{
}

std::string SaveObjectMenuItem::isAvailable( const std::vector<std::shared_ptr<const Object>>&objs ) const
{
#ifdef __EMSCRIPTEN__
    if ( objs.size() != 1 )
        return _tr( "Select exactly one object of an exportable type (e.g. Mesh, Point Cloud or Volume)" );
#endif
    if ( getSaveInfo( objs ) )
        return "";
    for ( const auto & obj : objs )
    {
        if ( dynamic_cast<const VisualObject*>( obj.get() ) && !getObjectSaveInfo( *obj ) )
            // TRANSLATORS: example string: Plane objects cannot be exported
            return fmt::format( f_tr( "{} objects cannot be exported" ), _tr( obj->className() ) );
    }
#ifdef __EMSCRIPTEN__
    return _tr( "Select exactly one object of an exportable type (e.g. Mesh, Point Cloud or Volume)" );
#else
    return _tr( "Select objects of the same type (e.g. Meshes, Point Clouds or Volumes)" );
#endif
}

bool SaveObjectMenuItem::action()
{
    auto objs = getAllObjectsInTree<VisualObject>( &SceneRoot::get(), ObjectSelectivityType::Selected );
    // erase not VisualObjects from objs
    std::erase_if( objs, [&]( const auto & pObj )
        { return !dynamic_cast<const VisualObject*>( pObj.get() ); } );
    if ( objs.empty() )
        return false;
    const auto optInfo = getSaveInfo( objs );
    if ( !optInfo )
        return false;
    const auto & info = *optInfo;
    const auto objType = info.objType;
    const auto & baseFilters = info.baseFilters;

    int firstFilterNum = 0;
    ViewerSettingsManager* settingsManager = dynamic_cast< ViewerSettingsManager* >( getViewerInstance().getViewerSettingsManager().get() );
    if ( settingsManager )
    {
        const auto& lastExt = settingsManager->getLastExtention( objType );
        if ( !lastExt.empty() )
        {
            for ( int i = 0; i < baseFilters.size(); ++i )
            {
                if ( baseFilters[i].extensions.find( lastExt ) != std::string::npos )
                {
                    firstFilterNum = i;
                    break;
                }
            }
        }
    }

    IOFilters filters;
    if ( firstFilterNum == 0 )
        filters = baseFilters;
    else
    {
        //put filter # firstFilterNum in front of all
        filters = IOFilters( { baseFilters[firstFilterNum] } )
            | IOFilters( baseFilters.begin(), baseFilters.begin() + firstFilterNum )
            | IOFilters( baseFilters.begin() + firstFilterNum + 1, baseFilters.end() );
    }

    auto name = objs[0]->name(); // won't be able to get after moving objs into callback
    saveFileDialogAsync( [objs = std::move( objs ), objType, settingsManager] ( const std::filesystem::path& savePath0 ) mutable
    {
        if ( savePath0.empty() )
            return;
        int objTypeInt = int( objType );
        if ( settingsManager && objTypeInt >= 0 && objTypeInt < int( ViewerSettingsManager::ObjType::Count ) )
            settingsManager->setLastExtention( objType, utf8string( savePath0.extension() ) );
        ProgressBar::orderWithMainThreadPostProcessing( "Save object", [objs = std::move( objs ), savePath0]() -> std::function<void()>
        {
            const auto folder = savePath0.parent_path();
            const auto stem = utf8string( savePath0.stem() );
            // if filename is not the same as object name, then use it as a prefix
            const auto prefix = ( stem == objs[0]->name() ) ? std::string{} : ( stem + "_" );
            const auto ext = utf8string( savePath0.extension() );
            if ( ext.empty() )
                return [] { showError( _tr( "File name is not set" ) ); };

            std::vector<std::filesystem::path> savePaths;
            std::unordered_set<std::string> usedNames;
            for ( int i = 0; i < objs.size(); ++i )
            {
                std::filesystem::path path = savePath0;
                if ( objs.size() > 1 )
                {
                    auto name = objs[i]->name();
                    if ( !usedNames.insert( name ).second )
                    {
                        // make name unique by adding numeric suffix to it
                        for ( int attempt = 1; attempt < 1000; ++attempt )
                        {
                            name = objs[i]->name() + std::to_string( attempt );
                            if ( usedNames.insert( name ).second )
                                break;
                        }
                    }
                    path = folder / asU8String( prefix + name + ext );
                }
                const auto sp = subprogress( ProgressBar::callBackSetProgress, float( i ) / objs.size(), float( i + 1 ) / objs.size() );
                auto res = saveObjectToFile( *objs[i], path, { .backupOriginalFile = true, .callback = sp } );
                if ( !res )
                    return [error = std::move( res.error() )] { showError( error ); };
                savePaths.push_back( std::move( path ) );
            }
            return [savePaths = std::move( savePaths )]
            {
                for ( const auto & sp : savePaths )
                    getViewerInstance().recentFilesStore().storeFile( sp );
            };
        } );
    }, {
        .fileName = std::move( name ),
        .filters = std::move( filters ),
    } );
    return false;
}

SaveSelectedMenuItem::SaveSelectedMenuItem():
    RibbonMenuItem( "Save selected" )
{
}

void removeUnselectedRecursive( Object& obj )
{
    if ( obj.isAncillary() )
    {
        obj.detachFromParent();
        return;
    }
    auto children = obj.children(); // copy because children can be removed
    bool selected = obj.isSelected();
    if ( children.empty() && !selected )
    {
        obj.detachFromParent();
        return;
    }
    for ( auto& child : children )
        removeUnselectedRecursive( *child );
    if ( selected )
        return;
    if ( obj.children().empty() ) // children could be removed so double check
        obj.detachFromParent();
}

bool SaveSelectedMenuItem::action()
{
    auto selectedMeshes = getAllObjectsInTree<ObjectMesh>( &SceneRoot::get(), ObjectSelectivityType::Selected );
    auto selectedObjs = getAllObjectsInTree<Object>( &SceneRoot::get(), ObjectSelectivityType::Selected );

    IOFilters filters = SceneSave::getFilters();
    // allow obj format only if all selected objects are meshes
    if ( selectedMeshes.size() == selectedObjs.size() )
        filters = filters | IOFilters{ IOFilter{"OBJ meshes (.obj)","*.obj"} };

    auto savePath = saveFileDialog( { .filters = filters } );
    if ( savePath.empty() )
        return false;

    auto ext = savePath.extension().u8string();
    for ( auto& c : ext )
        c = ( char ) tolower( c );

    if ( ext != u8".obj" )
    {
        std::shared_ptr<Object> rootShallowClone;
        if ( ext == u8".3mf" )
        {
            // the hierarchy is flattened in 3MF, so unselected parents of selected objects must not be passed
            rootShallowClone = std::make_shared<Object>();
            for ( const auto& obj : selectedMeshes )
            {
                auto clone = obj->shallowClone();
                clone->setXf( obj->worldXf() );
                rootShallowClone->addChild( std::move( clone ) );
            }
        }
        else
        {
            rootShallowClone = SceneRoot::get().shallowCloneTree();
            auto children = rootShallowClone->children();
            for ( auto& child : children )
                removeUnselectedRecursive( *child );
        }

        ProgressBar::orderWithMainThreadPostProcessing( "Saving selected", [savePath, rootShallowClone]()->std::function<void()>
        {
            auto res = ObjectSave::toAnySupportedSceneFormat( *rootShallowClone, savePath,
                { {
                    .lengthUnit = UnitSettings::getActualModelLengthUnit(),
                    .progress = ProgressBar::callBackSetProgress
                } } );

            return[savePath, res]()
            {
                if ( res )
                    getViewerInstance().recentFilesStore().storeFile(savePath);
                else
                    showError( s_tr( "Error saving selected:" ) + " " + res.error() );
            };
        } );
    }
    else // if ( ext == u8".obj" )
    {
        std::vector<MeshSave::NamedXfMesh> objs;
        for ( auto obj : selectedMeshes )
            objs.push_back( MeshSave::NamedXfMesh{ obj->name(),obj->worldXf(),obj->varMesh() } );

        ProgressBar::orderWithMainThreadPostProcessing( "Saving selected", [savePath, objs] ()->std::function<void()>
        {
            auto res = MeshSave::sceneToObj( objs, savePath );

            return[savePath, res] ()
            {
                if ( res.has_value() )
                    getViewerInstance().recentFilesStore().storeFile( savePath );
                else
                    showError( s_tr( "Error saving selected:" ) + " " + res.error() );
            };
        } );
    }
    return false;
}

SaveSceneAsMenuItem::SaveSceneAsMenuItem( const std::string& pluginName ) :
    RibbonMenuItem( pluginName )
{
}

void SaveSceneAsMenuItem::saveScene_( const std::filesystem::path& savePath )
{
    ProgressBar::orderWithMainThreadPostProcessing( "Saving scene", [savePath, &root = SceneRoot::get()]()->std::function<void()>
    {
        if ( savePath.extension().empty() )
            return [] { showError( _tr( "File name is not set" ) ); };

        auto res = ObjectSave::toAnySupportedSceneFormat( root, savePath,
            { {
                .lengthUnit = UnitSettings::getActualModelLengthUnit(),
                .progress = ProgressBar::callBackSetProgress
            } } );

        return[savePath, res]()
        {
            if ( res )
                getViewerInstance().onSceneSaved( savePath );
            else
                showError( s_tr( "Error saving scene:" ) + " " + res.error() );
        };
    } );
}

void SaveSceneAsMenuItem::saveSceneAs_()
{
    FileParameters params{ .filters = SceneSave::getFilters() };
    auto savePath = SceneRoot::getScenePath();
    if ( savePath.empty() )
    {
        if ( auto obj = getDepthFirstObject( &SceneRoot::get(), ObjectSelectivityType::Selectable ) )
            params.fileName = obj->name();
    }
    else
    {
        params.baseFolder = savePath.parent_path();
        params.fileName = utf8string( savePath.stem() );
    }
    saveFileDialogAsync( [&] ( const std::filesystem::path& savePath )
    {
        if ( !savePath.empty() )
            saveScene_( savePath );
    }, params );
}

bool SaveSceneAsMenuItem::action()
{
    saveSceneAs_();
    return false;
}

std::string SaveSceneAsMenuItem::isAvailable( const std::vector<std::shared_ptr<const Object>>& ) const
{
    if ( SceneCache::getAllObjects<VisualObject, ObjectSelectivityType::Selectable>().empty() )
        return _tr( "Scene is empty - nothing to save" );
    return {};
}

SaveSceneMenuItem::SaveSceneMenuItem() :
    SaveSceneAsMenuItem( "Save Scene" )
{
}

bool SaveSceneMenuItem::action()
{
    auto savePath = SceneRoot::getScenePath();
    if ( savePath.empty() )
        saveSceneAs_();
    else
        saveScene_( savePath );
    return false;
}

CaptureScreenshotMenuItem::CaptureScreenshotMenuItem():
    StatePlugin( "Capture screenshot" )
{
    CommandLoop::appendCommand( [&] ()
    {
        resolution_ = getViewerInstance().framebufferSize;
    }, CommandLoop::StartPosition::AfterWindowAppear );
}

void CaptureScreenshotMenuItem::drawDialog( ImGuiContext* )
{
    auto menuWidth = 200.0f * UI::scale();
    if ( !ImGuiBeginWindow_( { .width = menuWidth } ) )
        return;

    UI::drag<PixelSizeUnit>( _tr( "Width" ), resolution_.x, 1, 256 );
    UI::drag<PixelSizeUnit>( _tr( "Height" ), resolution_.y, 1, 256 );
    UI::checkbox( _tr( "Transparent Background" ), &transparentBg_ );
    UI::checkbox( _tr( "Hide scene overlays" ), &hideOverlays_ );
    if ( UI::button( _tr( "Capture" ), ImVec2( -1, 0 ) ) )
    {
        auto now = std::chrono::system_clock::now();
        std::time_t t = std::chrono::system_clock::to_time_t( now );
        auto name = fmt::format( "Screenshot_{:%Y-%m-%d_%H-%M-%S}", LocaltimeOrZero( t ) );

        auto savePath = saveFileDialog( {
            .fileName = name,
            .filters = ImageSave::getFilters(),
        } );
        if ( !savePath.empty() )
        {
            std::vector<Color> backgroundBackup;
            if ( transparentBg_ )
            {
                for ( auto& vp : getViewerInstance().viewport_list )
                {
                    auto params = vp.getParameters();
                    backgroundBackup.push_back( params.backgroundColor );
                    params.backgroundColor = Color( 0, 0, 0, 0 );
                    vp.setParameters( params );
                }
            }
            // Hide 3D scene overlays (nav cube, basis axes, global basis, rotation center, viewport
            // border) so they are not baked into the saved image; all restored right after capture.
            ViewportMask basisAxesMaskBackup, globalBasisMaskBackup, rotationCenterMaskBackup, navCubeMaskBackup;
            std::vector<Color> borderColorBackup;
            if ( hideOverlays_ )
            {
                auto& viewerInst = getViewerInstance();
                if ( viewerInst.basisAxes )
                {
                    basisAxesMaskBackup = viewerInst.basisAxes->visibilityMask();
                    viewerInst.basisAxes->setVisibilityMask( {} );
                }
                if ( viewerInst.globalBasis )
                {
                    globalBasisMaskBackup = viewerInst.globalBasis->getVisibilityMask();
                    viewerInst.globalBasis->setVisibilityMask( {} );
                }
                if ( viewerInst.rotationSphere )
                {
                    rotationCenterMaskBackup = viewerInst.rotationSphere->visibilityMask();
                    viewerInst.rotationSphere->setVisibilityMask( {} );
                }
                if ( viewerInst.basisViewController )
                {
                    navCubeMaskBackup = viewerInst.basisViewController->getEnabledMask();
                    viewerInst.basisViewController->enable( {} );
                }
                for ( auto& vp : viewerInst.viewport_list )
                {
                    auto params = vp.getParameters();
                    borderColorBackup.push_back( params.borderColor );
                    params.borderColor = Color::transparent();
                    vp.setParameters( params );
                }
            }
            auto image = getViewerInstance().captureSceneScreenShot( resolution_ );
            if ( transparentBg_ )
            {
                int i = 0;
                for ( auto& vp : getViewerInstance().viewport_list )
                {
                    auto params = vp.getParameters();
                    params.backgroundColor = backgroundBackup[i];
                    i++;
                    vp.setParameters( params );
                }
            }
            if ( hideOverlays_ )
            {
                auto& viewerInst = getViewerInstance();
                if ( viewerInst.basisAxes )
                    viewerInst.basisAxes->setVisibilityMask( basisAxesMaskBackup );
                if ( viewerInst.globalBasis )
                    viewerInst.globalBasis->setVisibilityMask( globalBasisMaskBackup );
                if ( viewerInst.rotationSphere )
                    viewerInst.rotationSphere->setVisibilityMask( rotationCenterMaskBackup );
                if ( viewerInst.basisViewController )
                    viewerInst.basisViewController->enable( navCubeMaskBackup );
                int i = 0;
                for ( auto& vp : viewerInst.viewport_list )
                {
                    auto params = vp.getParameters();
                    params.borderColor = borderColorBackup[i++];
                    vp.setParameters( params );
                }
            }
            auto res = ImageSave::toAnySupportedFormat( image, savePath );
            if ( !res.has_value() )
                showError( s_tr( "Error saving screenshot:" ) + " " + res.error() );
        }
    }
    ImGui::EndCustomStatePlugin();
}

CaptureUIScreenshotMenuItem::CaptureUIScreenshotMenuItem():
    RibbonMenuItem("Capture UI screenshot")
{
}

bool CaptureUIScreenshotMenuItem::action()
{
    getViewerInstance().captureUIScreenShot( [] ( const Image& image )
    {
        auto now = std::chrono::system_clock::now();
        std::time_t t = std::chrono::system_clock::to_time_t( now );
        auto name = fmt::format( "Screenshot_{:%Y-%m-%d_%H-%M-%S}", LocaltimeOrZero( t ) );

        auto savePath = saveFileDialog( {
            .fileName = name,
            .filters = ImageSave::getFilters(),
        } );
        if ( !savePath.empty() )
        {
            auto res = ImageSave::toAnySupportedFormat( image, savePath );
            if ( !res.has_value() )
                showError( s_tr( "Error saving screenshot:" ) + " " + res.error() );
        }
    } );
    return false;
}

CaptureScreenshotToClipBoardMenuItem::CaptureScreenshotToClipBoardMenuItem() :
    RibbonMenuItem( "Screenshot to clipboard" )
{
}

std::string CaptureScreenshotToClipBoardMenuItem::isAvailable( const std::vector<std::shared_ptr<const Object>>& ) const
{
#if defined( __EMSCRIPTEN__ )
    return _tr( "This function is not currently supported in web edition" );
#else
    return "";
#endif
}

bool CaptureScreenshotToClipBoardMenuItem::action()
{
#ifndef __EMSCRIPTEN__
    auto image = Viewer::instanceRef().captureSceneScreenShot();

#if defined( _WIN32 )
    auto hwnd = glfwGetWin32Window( getViewerInstance().window );
    auto hdc = GetDC( hwnd );

    HDC memDC = CreateCompatibleDC( hdc );
    HBITMAP memBM = CreateCompatibleBitmap( hdc, image.resolution.x, image.resolution.y );
    SelectObject( memDC, memBM );

    BITMAPINFOHEADER bmih;
    bmih.biSize = sizeof( BITMAPINFOHEADER );
    bmih.biBitCount = 32;
    bmih.biClrImportant = 0;
    bmih.biClrUsed = 0;
    bmih.biCompression = BI_RGB;
    bmih.biHeight = image.resolution.y;
    bmih.biWidth = image.resolution.x;
    bmih.biPlanes = 1;
    bmih.biSizeImage = 0;
    bmih.biXPelsPerMeter = 0;
    bmih.biYPelsPerMeter = 0;

    BITMAPINFO bmpInfo;
    bmpInfo.bmiHeader = bmih;

    std::vector<uint8_t> buffer( 4 * image.resolution.x * image.resolution.y, 0 );
    for ( int y = 0; y < image.resolution.y; ++y )
    {
        int inputShift = y * image.resolution.x;
        int indShift = inputShift * 4;
        for ( int x = 0; x < image.resolution.x; ++x )
        {
            const Color& c = image.pixels[inputShift + x];
            auto ind = indShift + x * 4;
            buffer[ind + 0] = c.b;
            buffer[ind + 1] = c.g;
            buffer[ind + 2] = c.r;
            buffer[ind + 3] = c.a;
        }
    }

    auto res = SetDIBits( memDC, memBM, 0, image.resolution.y, buffer.data(), &bmpInfo, DIB_RGB_COLORS );
    if ( res )
    {
        res = OpenClipboard( hwnd );
        if ( res )
        {
            res = EmptyClipboard();
            if ( res )
            {
                auto hnd = SetClipboardData( CF_BITMAP, memBM );
                if ( !hnd )
                    spdlog::error( "Write screenshot to clipboard failed" );
            }
            else
                spdlog::error( "Cannot empty clipboard" );

            res = CloseClipboard();
            if ( !res )
                spdlog::error( "Cannot close clipboard" );
        }
        else
            spdlog::error( "Cannot open clipboard" );
    }
    else
        spdlog::error( "Make image for clipboard failed" );

    res = DeleteObject( memBM );
    if ( !res )
        spdlog::error( "Cannot clear image for clipboard" );
    res = DeleteDC( memDC );
    if ( !res )
        spdlog::error( "Cannot clear compatible device context" );
#elif defined( __APPLE__ )
    clip::image_spec image_spec;
    image_spec.width = image.resolution.x;
    image_spec.height = image.resolution.y;
    image_spec.bits_per_pixel = 32;
    image_spec.bytes_per_row = image.resolution.x * 4;
    image_spec.red_mask = 0x000000ff;
    image_spec.green_mask = 0x0000ff00;
    image_spec.blue_mask = 0x00ff0000;
    image_spec.alpha_mask = 0xff000000;
    image_spec.red_shift = 0;
    image_spec.green_shift = 8;
    image_spec.blue_shift = 16;
    image_spec.alpha_shift = 24;

    // flip image
    for (auto y1 = 0, y2 = image.resolution.y - 1; y1 < y2; y1++, y2--)
        for (auto x = 0, width = image.resolution.x; x < width; x++)
            std::swap(image.pixels[y1 * width + x], image.pixels[y2 * width + x]);

    clip::image img( image.pixels.data(), image_spec );
    clip::set_image( img );
#else
    std::ostringstream oss;
    auto res = MR::ImageSave::toPng( image, oss );
    if ( !res.has_value() )
    {
        spdlog::error( "Cannot convert screenshot" );
        return false;
    }
    auto image_data = oss.str();

    clip::lock lock;
    if ( !lock.clear() )
    {
        spdlog::error( "Cannot clear clipboard" );
        return false;
    }
    if ( !lock.set_data( clip::register_format( "image/png" ), image_data.data(), image_data.size() ) )
    {
        spdlog::error( "Write screenshot to clipboard failed" );
        return false;
    }
#endif
#endif
    return false;
}

MR_REGISTER_RIBBON_ITEM( OpenFilesMenuItem )

MR_REGISTER_RIBBON_ITEM( SaveObjectMenuItem )

MR_REGISTER_RIBBON_ITEM( SaveSceneAsMenuItem )

MR_REGISTER_RIBBON_ITEM( OpenDirectoryMenuItem )

#if !defined( MESHLIB_NO_VOXELS ) && !defined( MRVOXELS_NO_DICOM )
MR_REGISTER_RIBBON_ITEM( OpenDICOMsMenuItem )
#endif

#ifndef __EMSCRIPTEN__

MR_REGISTER_RIBBON_ITEM( SaveSelectedMenuItem )

MR_REGISTER_RIBBON_ITEM( SaveSceneMenuItem )

MR_REGISTER_RIBBON_ITEM( CaptureScreenshotMenuItem )

MR_REGISTER_RIBBON_ITEM( CaptureUIScreenshotMenuItem )

MR_REGISTER_RIBBON_ITEM( CaptureScreenshotToClipBoardMenuItem )

#endif

}
