#ifndef MESHLIB_NO_MCP

#include "MRMcp/MRMcp.h"
#include "MRMesh/MROnInit.h"
#include "MRMesh/MRObject.h"
#include "MRPch/MRFmt.h"
#include "MRViewer/MRCommandLoop.h"
#include "MRViewer/MRMcpCommon.h"
#include "MRViewer/MRProgressBar.h"
#include "MRViewer/MRRibbonMenuItem.h"
#include "MRViewer/MRRibbonSchema.h"
#include "MRViewer/MRSceneCache.h"
#include "MRViewer/MRStatePlugin.h"
#include "MRViewer/MRUITestEngine.h"
#include "MRViewer/MRViewer.h"

#include <algorithm>
#include <memory>
#include <string>
#include <vector>

namespace MR::Mcp
{

// Defined in MRUiMcp.cpp — drains TestEngine status messages and surfaces them as a tool error; call on the GUI thread.
Expected<void> surfaceTestEngineStatusMessages();

// Public type label for a ribbon item. State plugins split by `blocking()` (default: true);
// plain RibbonMenuItem subclasses are one-shot buttons.
static const char* mcpToolType( const RibbonMenuItem& item )
{
    if ( const auto* sp = dynamic_cast<const StateBasePlugin*>( &item ) )
        return sp->blocking() ? "stateBlocking" : "stateNonBlocking";
    return "button";
}

// Mirrors RibbonMenu::getRequirements_: active state plugins are always available (so they can
// be toggled off); otherwise availability comes from `isAvailable(selectedObjects)`.
static std::string mcpToolStatus( const RibbonMenuItem& item,
    const std::vector<std::shared_ptr<const Object>>& selected )
{
    if ( item.isActive() )
        return "available";
    auto reason = item.isAvailable( selected );
    return reason.empty() ? std::string( "available" ) : "disabled: " + reason;
}

static nlohmann::json mcpToolInfoJson( const std::string& id, const MenuItemInfo& info,
    const std::vector<std::shared_ptr<const Object>>& selected )
{
    const auto& item = *info.item;
    std::string tab;
    const int tabIdx = RibbonSchemaHolder::findItemTab( info.item );
    if ( tabIdx >= 0 )
        tab = RibbonSchemaHolder::schema().tabsOrder[tabIdx].name;

    // RibbonMenuItem::getDynamicTooltip overrides the static schema tooltip when non-empty.
    std::string tooltip = item.getDynamicTooltip();
    if ( tooltip.empty() )
        tooltip = info.tooltip;

    return nlohmann::json::object( {
        { "id",       id },
        { "caption",  info.getCaption() },
        { "tab",      std::move( tab ) },
        { "type",     mcpToolType( item ) },
        { "active",   item.isActive() },
        { "status",   mcpToolStatus( item, selected ) },
        { "tooltip",  std::move( tooltip ) },
        { "helpLink", info.helpLink },
    } );
}

static Expected<nlohmann::json> mcpToolsListAll( const nlohmann::json& )
{
    return runOnMainThread( [&]() -> Expected<nlohmann::json>
    {
        std::vector<std::string> ids;
        const auto& items = RibbonSchemaHolder::schema().items;
        ids.reserve( items.size() );
        for ( const auto& [id, info] : items )
            ids.push_back( id );
        std::sort( ids.begin(), ids.end() );
        return nlohmann::json::object( { { "result", std::move( ids ) } } );
    } );
}

static Expected<nlohmann::json> mcpToolsListActive( const nlohmann::json& )
{
    return runOnMainThread( [&]() -> Expected<nlohmann::json>
    {
        std::vector<std::string> ids;
        for ( const auto& [id, info] : RibbonSchemaHolder::schema().items )
        {
            if ( info.item && info.item->isActive() )
                ids.push_back( id );
        }
        std::sort( ids.begin(), ids.end() );
        return nlohmann::json::object( { { "result", std::move( ids ) } } );
    } );
}

static Expected<nlohmann::json> mcpToolsGetInfo( const nlohmann::json& args )
{
    const auto ids = args.at( "ids" ).get<std::vector<std::string>>();

    nlohmann::json items   = nlohmann::json::array();
    nlohmann::json missing = nlohmann::json::array();
    auto done = runOnMainThread( [&]
    {
        const auto& schemaItems = RibbonSchemaHolder::schema().items;
        // Snapshot once — same selection set every iteration.
        const auto& selected = SceneCache::getAllObjects<const Object, ObjectSelectivityType::Selected>();
        for ( const auto& id : ids )
        {
            auto it = schemaItems.find( id );
            if ( it == schemaItems.end() || !it->second.item )
            {
                missing.push_back( id );
                continue;
            }
            items.push_back( mcpToolInfoJson( id, it->second, selected ) );
        }
    } );
    MR_RETURN_IF_UNEXPECTED( done )

    return nlohmann::json::object( {
        { "items",   std::move( items ) },
        { "missing", std::move( missing ) },
    } );
}

static ToolResult mcpToolsAction( const nlohmann::json& args )
{
    const auto id = args.at( "id" ).get<std::string>();
    std::shared_ptr<RibbonMenuItem> item;
    auto done = runOnMainThread( [&]() -> Expected<void>
    {
        auto& items = RibbonSchemaHolder::schema().items;
        auto it = items.find( id );
        if ( it == items.end() || !it->second.item )
            return unexpected( fmt::format( "tool '{}' not found", id ) );
        item = it->second.item;
        if ( !item->isActive() )
        {
            const auto& selected = SceneCache::getAllObjects<const Object, ObjectSelectivityType::Selected>();
            auto reason = item->isAvailable( selected );
            if ( !reason.empty() )
                return unexpected( fmt::format( "tools_action {}: {}", id, reason ) );
        }
        // not here: a long action must not keep this call waiting, see waitFramesAfterInput
        getViewerInstance().emplaceEvent( "mcp tools_action", [item]
        {
            // Mark the frame as TE-driven so any TE-gated hook the action triggers
            // (file-dialog bypass via stageFileDialogPaths, etc.) sees the flag set.
            // tools_action calls item->action() directly without going through
            // TestEngine::createButton, which is the other code path that sets it.
            UI::TestEngine::markFrameTriggered();
            item->action();
        } );
        return {};
    } );
    MR_RETURN_IF_UNEXPECTED( done )
    auto active = std::make_shared<bool>( false );
    return waitFramesAfterInput( [active] ( std::string busy ) { return inputResult( std::move( busy ), nlohmann::json::object( { { "active", *active } } ) ); },
        [active, item]
        {
            *active = item->isActive();
            return surfaceTestEngineStatusMessages();
        } );
}

static ToolResult mcpToolsReset( const nlohmann::json& args )
{
    const auto id = args.at( "id" ).get<std::string>();
    auto done = runOnMainThread( [&]() -> Expected<void>
    {
        // a running operation may refer to the tool that ordered it
        if ( ProgressBar::isOrdered() )
            return unexpected( fmt::format( "tools_reset {}: an operation is in progress, see `ui_progressStatus`", id ) );
        if ( auto res = RibbonSchemaHolder::resetItem( id ); !res )
            return unexpected( fmt::format( "tools_reset {}: {}", id, res.error() ) );
        return {};
    } );
    MR_RETURN_IF_UNEXPECTED( done )
    return waitFramesAfterInput( [] ( const std::string& ) { return nlohmann::json::object(); } );
}

MR_ON_INIT{
    Server& server = getDefaultServer();

    server.addTool(
        /*id*/"tools_listAll",
        /*name*/"List all tool ids",
        /*desc*/"Sorted array of every registered tool/plugin id, regardless of which ribbon tab is currently rendered. "
                "Pass interesting ids to `tools_getInfo` for caption / tab / type / status / tooltip, or to "
                "`tools_action` to open or fire the tool. Same id space as the ribbon `ui_pressButton` entries.",
        /*input_schema*/Schema::Object{},
        /*output_schema*/Schema::Array( Schema::String{} ),
        /*func*/mcpToolsListAll,
        /*effect*/ToolEffect::ReadOnly
    );

    server.addTool(
        /*id*/"tools_listActive",
        /*name*/"List active tool ids",
        /*desc*/"Sorted array of currently-active tool ids — state plugins whose dialog is open. Empty when no tool is "
                "open. Subset of `tools_listAll`.",
        /*input_schema*/Schema::Object{},
        /*output_schema*/Schema::Array( Schema::String{} ),
        /*func*/mcpToolsListActive,
        /*effect*/ToolEffect::ReadOnly
    );

    server.addTool(
        /*id*/"tools_getInfo",
        /*name*/"Get tool metadata (batch)",
        /*desc*/"Look up metadata for one or more tool ids (from `tools_listAll`). "
                "`type`: `\"button\"` (one-shot) | `\"stateBlocking\"` (modal-style dialog) | `\"stateNonBlocking\"`. "
                "`active`: true while a state plugin's dialog is open; always false for a `button`, which has no on/off "
                "state (the ribbon never shows it pressed either). "
                "`status`: `\"available\"` | `\"disabled: <reason>\"` (active state plugins are always reported "
                "available so they can be toggled off). `tab` is the ribbon tab name or `\"\"` for non-tabbed items "
                "(scene buttons, quick access). `tooltip` prefers a plugin's dynamic tooltip over the static schema "
                "string. Ids absent from the schema land in `missing` instead of erroring the whole call.",
        /*input_schema*/Schema::Object{}.addMember( "ids", Schema::Array( Schema::String{} ) ),
        /*output_schema*/Schema::Object{}
            .addMember( "items", Schema::Array(
                Schema::Object{}
                    .addMember( "id",       Schema::String{} )
                    .addMember( "caption",  Schema::String{} )
                    .addMember( "tab",      Schema::String{} )
                    .addMember( "type",     Schema::String{} )
                    .addMember( "active",   Schema::Bool{} )
                    .addMember( "status",   Schema::String{} )
                    .addMember( "tooltip",  Schema::String{} )
                    .addMember( "helpLink", Schema::String{} )
            ) )
            .addMember( "missing", Schema::Array( Schema::String{} ) ),
        /*func*/mcpToolsGetInfo,
        /*effect*/ToolEffect::ReadOnly
    );

    server.addTool(
        /*id*/"tools_action",
        /*name*/"Toggle/fire tool by id",
        /*desc*/"Equivalent to clicking the tool's ribbon button. State plugins toggle open/closed; one-shot buttons "
                "run their action. Errors if the id isn't in `tools_listAll`, or if the tool is currently disabled "
                "(message has the same shape as `ui_pressButton` disabled errors). Returns `{active}` — the tool's "
                "post-call active state (always `false` for one-shot buttons). If the action keeps MeshInspector busy "
                "for more than 20 seconds, returns `{busy}` with an explanation instead, see `ui_progressStatus`.",
        /*input_schema*/Schema::Object{}.addMember( "id", Schema::String{} ),
        /*output_schema*/Schema::Object{}.addMemberOpt( "active", Schema::Bool{} ).addMemberOpt( "busy", Schema::String{} ),
        /*func*/mcpToolsAction
    );

    server.addTool(
        /*id*/"tools_reset",
        /*name*/"Reset tool to defaults",
        /*desc*/"Returns a tool with a dialog (`type` `stateBlocking` or `stateNonBlocking` in `tools_getInfo`) to the state "
                "it has right after application start: closes it if it is open without applying anything, restores the default "
                "values of its settings, and collapses the sections of its dialog expanded by the user. Open the tool again with "
                "`tools_action`. A tool keeps its settings while the application runs, also after it is closed, so call this "
                "before a scenario that must not depend on earlier ones. Settings a tool saves in the application's "
                "configuration file survive a restart, and are not reset here either. Errors if the id isn't in "
                "`tools_listAll`, for a one-shot `button`, and while an operation with the progress bar is running.",
        /*input_schema*/Schema::Object{}.addMember( "id", Schema::String{} ),
        /*output_schema*/Schema::Object{},
        /*func*/mcpToolsReset
    );
}; // MR_ON_INIT

} // namespace MR::Mcp

#endif
