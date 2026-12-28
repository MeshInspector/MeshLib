#ifndef __EMSCRIPTEN__
// Must not include any standard headers (fastmcpp's macro shenanigans rely on it).
#include "MRMcp/MRFastmcpp.h"
#endif

#include "MRMcp.h"

#include "MRMesh/MRBase64.h"
#include "MRMesh/MRStringConvert.h"
#include "MRMesh/MRSystem.h"
#include "MRMesh/MRTelemetry.h"
#include "MRPch/MRSpdlog.h"

#include <algorithm>
#include <cassert>
#include <fstream>
#include <map>
#include <optional>
#include <string>
#include <system_error>
#include <typeinfo>


namespace MR::Mcp
{

namespace
{

// Some MCP clients serialize array/object arguments as JSON-encoded strings
// instead of native JSON values, which makes the server's argument parsing fail.
// Tracked at https://github.com/anthropics/claude-code/issues/18260 .
// For each top-level argument that the input schema types as `array` or `object`,
// reify a string-encoded value back into the proper JSON shape. Idempotent for
// well-behaved clients that already send the right type.
nlohmann::json reifyStringEncodedArgs( nlohmann::json args, const nlohmann::json& schema )
{
    if ( !args.is_object() || !schema.is_object() )
        return args;
    auto propsIt = schema.find( "properties" );
    if ( propsIt == schema.end() || !propsIt->is_object() )
        return args;
    for ( const auto& [key, propSchema] : propsIt->items() )
    {
        if ( !propSchema.is_object() )
            continue;
        auto typeIt = propSchema.find( "type" );
        if ( typeIt == propSchema.end() || !typeIt->is_string() )
            continue;
        const auto& propType = typeIt->get_ref<const std::string&>();
        if ( propType != "array" && propType != "object" )
            continue;
        auto argIt = args.find( key );
        if ( argIt == args.end() || !argIt->is_string() )
            continue;
        auto parsed = nlohmann::json::parse( argIt->get_ref<const std::string&>(), nullptr, /* allow_exceptions */ false );
        if ( !parsed.is_discarded() )
            *argIt = std::move( parsed );
    }
    return args;
}

std::string stringField( const nlohmann::json& j, const char* key )
{
    auto it = j.find( key );
    return it != j.end() && it->is_string() ? it->get<std::string>() : std::string();
}

// What the schema accepts, for an error message, e.g. "a number or an array of 3 elements".
std::string describeSchema( const nlohmann::json& schema )
{
    if ( auto alts = schema.find( "anyOf" ); alts != schema.end() )
    {
        std::string res;
        for ( const auto& alt : *alts )
            res += ( res.empty() ? "" : " or " ) + describeSchema( alt );
        return res;
    }
    if ( auto allowed = schema.find( "enum" ); allowed != schema.end() )
    {
        std::string res;
        for ( const auto& value : *allowed )
            res += ( res.empty() ? "one of `" : ", `" ) + value.get<std::string>() + "`";
        return res;
    }
    const auto type = stringField( schema, "type" );
    auto res = ( type == "array" || type == "object" ? "an " : "a " ) + type;
    if ( auto minItems = schema.find( "minItems" ); minItems != schema.end() )
    {
        const auto& maxItems = schema.at( "maxItems" );
        res += " of " + minItems->dump() + ( *minItems == maxItems ? "" : " to " + maxItems.dump() ) + " elements";
    }
    return res;
}

// Checks an argument with the name `name`, or all arguments if it is empty, against a schema.
// Supports only what the classes in `Schema` produce. Members that are not in the schema are ignored.
Expected<void> validate( const nlohmann::json& value, const nlohmann::json& schema, const std::string& name )
{
    auto mismatch = [&]
    {
        return unexpected( ( name.empty() ? "The arguments" : "Argument `" + name + "`" ) + " must be " + describeSchema( schema ) + "." );
    };

    if ( auto alts = schema.find( "anyOf" ); alts != schema.end() )
    {
        for ( const auto& alt : *alts )
            if ( validate( value, alt, name ) )
                return {};
        return mismatch();
    }

    if ( schema.at( "type" ) != value.type_name() )
        return mismatch();
    if ( auto allowed = schema.find( "enum" ); allowed != schema.end() && std::find( allowed->begin(), allowed->end(), value ) == allowed->end() )
        return mismatch();

    if ( value.is_array() )
    {
        if ( auto minItems = schema.find( "minItems" ); minItems != schema.end() && ( value.size() < *minItems || value.size() > schema.at( "maxItems" ) ) )
            return mismatch();
        for ( std::size_t i = 0; i < value.size(); ++i )
            MR_RETURN_IF_UNEXPECTED( validate( value[i], schema.at( "items" ), name + "[" + std::to_string( i ) + "]" ) )
    }
    else if ( value.is_object() )
    {
        const std::string prefix = name.empty() ? "" : name + ".";
        for ( const auto& member : schema.at( "required" ) )
            if ( !value.contains( member.get_ref<const std::string&>() ) )
                return unexpected( "Missing required argument `" + prefix + member.get<std::string>() + "`." );
        for ( const auto& [member, memberSchema] : schema.at( "properties" ).items() )
            if ( auto it = value.find( member ); it != value.end() )
                MR_RETURN_IF_UNEXPECTED( validate( *it, memberSchema, prefix + member ) )
    }
    return {};
}

// Returns the arguments as the tool with this input schema must get them, or an error if they do not match the schema.
Expected<nlohmann::json> prepareArgs( const std::string& toolId, nlohmann::json args, const nlohmann::json& schema )
{
    if ( args.is_null() )
        args = nlohmann::json::object();
    args = reifyStringEncodedArgs( std::move( args ), schema );
    if ( auto res = validate( args, schema, {} ); !res )
    {
        spdlog::warn( "MCP tool `{}` rejected the call: {}", toolId, res.error() );
        TelemetrySignal( "MCP Tool Validation Failed: " + toolId );
        return unexpected( std::move( res.error() ) );
    }
    return args;
}

// MCP tool execution error: a regular `CallToolResult` with `isError`, which clients pass on to the model,
// unlike a JSON-RPC error. fastmcpp keeps a tool result that has `content` as is.
nlohmann::json toolErrorResult( const std::string& message )
{
    return nlohmann::json{
        { "content", nlohmann::json::array( { nlohmann::json{ { "type", "text" }, { "text", message } } } ) },
        { "isError", true },
    };
}

// JSON-RPC 2.0 standard error codes (https://www.jsonrpc.org/specification#error_object).
enum class RpcErrorCode : int
{
    ParseError     = -32700,
    InvalidRequest = -32600,
    MethodNotFound = -32601,
    InvalidParams  = -32602,
    InternalError  = -32603,
};

// Calls the tool and turns exceptions into errors: tools do not throw, but e.g. a library they use may.
// In Emscripten builds exceptions are not caught.
Expected<void> callTool( const std::string& toolId, const Server::WaitingToolFunc& func, const nlohmann::json& args, const OnToolDone& onDone )
{
    try
    {
        return func( args, onDone );
    }
    catch ( const std::system_error& e )
    {
        spdlog::error( "MCP tool `{}` threw {} ({} {})", toolId, typeid( e ).name(), e.code().category().name(), e.code().value() );
        return unexpected( e.what() );
    }
    catch ( const std::exception& e )
    {
        spdlog::error( "MCP tool `{}` threw {}", toolId, typeid( e ).name() );
        return unexpected( e.what() );
    }
    catch ( ... )
    {
        spdlog::error( "MCP tool `{}` threw an unknown exception", toolId );
        return unexpected( "Unknown exception." );
    }
}

struct Tool
{
    std::string name;
    std::string desc;
    nlohmann::json inputSchema;
    nlohmann::json outputSchema;
    nlohmann::json annotations;
    Server::WaitingToolFunc func;
};

} // namespace

struct Server::State
{
    std::map<std::string, Tool> tools; // by id
    Server::ToolValidator toolValidator; // Empty by default; consulted per tool call when set.

    void startTool( const std::string& id, const nlohmann::json& args, std::function<void( nlohmann::json res )> onDone ) const;

    // Build the catalog entry JSON for a single registered tool. Shared by
    // `dumpToolsAsJson()` and the `/api/tool/<id>` HTTP route.
    nlohmann::json buildToolEntryJson( const std::string& id ) const;

#ifndef __EMSCRIPTEN__
    fastmcpp::tools::ToolManager toolManager; // `tools` for fastmcpp. This has to be persistent, or `fastmcpp::mcp::make_mcp_handler()` dangles it.
    std::optional<fastmcpp::server::SseServerWrapper> server;

    void createServer( const Params& params );

    // `startTool` that returns the result.
    nlohmann::json callTool( const std::string& id, const nlohmann::json& args ) const;

    // HTTP handlers for the `/api/*` REST routes registered in createServer().
    void handleToolsList( const httplib::Request& req, httplib::Response& res );
    void handleToolDescribe( const httplib::Request& req, httplib::Response& res );
    void handleToolsCall( const httplib::Request& req, httplib::Response& res, bool isGet );
#endif
};

void Server::State::startTool( const std::string& id, const nlohmann::json& args, std::function<void( nlohmann::json res )> onDone ) const
{
    const auto it = tools.find( id );
    if ( it == tools.end() )
    {
        spdlog::warn( "MCP tool `{}` not found", id );
        return onDone( toolErrorResult( "tool not found: " + id ) );
    }
    if ( toolValidator )
    {
        if ( auto res = toolValidator( id ); !res )
            return onDone( toolErrorResult( res.error() ) );
    }
    // Analytics: tool id only, never args or error text (may carry file paths or object names).
    TelemetrySignal( "MCP Tool: " + id );
    const auto& tool = it->second;
    const auto prepared = prepareArgs( id, args, tool.inputSchema );
    if ( !prepared )
        return onDone( toolErrorResult( prepared.error() ) );
    const OnToolDone finish = [id, onDone = std::move( onDone )]( Expected<nlohmann::json> res )
    {
        if ( res )
            return onDone( std::move( *res ) );
        // Telemetry gets the tool id only, never the error text (unbounded, may carry object names or file paths).
        TelemetrySignal( "MCP Tool Failed: " + id );
        spdlog::warn( "MCP tool `{}` failed: {}", id, res.error() );
        onDone( toolErrorResult( res.error() ) );
    };
    if ( auto res = MR::Mcp::callTool( id, tool.func, *prepared, finish ); !res )
        finish( unexpected( std::move( res.error() ) ) );
}

#ifndef __EMSCRIPTEN__
nlohmann::json Server::State::callTool( const std::string& id, const nlohmann::json& args ) const
{
    nlohmann::json out;
    startTool( id, args, [&out]( nlohmann::json res ) { out = std::move( res ); } );
    return out;
}

void Server::State::createServer( const Params& params )
{
    assert( !server );
    toolManager = {};
    std::unordered_map<std::string, std::string> toolDescs; // No idea why this is not a part of `toolManager`.
    for ( const auto& [id, tool] : tools )
    {
        fastmcpp::tools::Tool fastmcppTool( id, tool.inputSchema, tool.outputSchema,
            [this, id = id]( const nlohmann::json& args ) { return callTool( id, args ); }, tool.name, tool.desc, {} );
        fastmcppTool.set_annotations( tool.annotations );
        toolManager.register_tool( fastmcppTool );
        toolDescs.emplace( id, tool.desc );
    }

    // Logs JSON-RPC errors made outside the tool wrapper (unknown method or tool, fastmcpp internals).
    // Notifications (no `id`) are skipped: fastmcpp answers e.g. `notifications/initialized` with "not found".
    auto handler = [inner = fastmcpp::mcp::make_mcp_handler( params.name, params.version, toolManager, toolDescs )]( const fastmcpp::Json& request )
    {
        auto response = inner( request );
        if ( auto err = response.find( "error" ); err != response.end() && request.contains( "id" ) )
        {
            std::string what = "`" + stringField( request, "method" ) + "`";
            if ( auto p = request.find( "params" ); p != request.end() )
                if ( auto tool = stringField( *p, "name" ); !tool.empty() )
                    what += " for tool `" + tool + "`";
            spdlog::warn( "MCP request {} failed: {}", what, err->dump() );
        }
        return response;
    };
    server.emplace( std::move( handler ), params.address, params.port );

    auto onList = [this]( const httplib::Request& req, httplib::Response& res ) {
        handleToolsList( req, res );
    };
    server->add_route( "GET",  "/api/tools/list", onList );
    server->add_route( "POST", "/api/tools/list", onList );

    auto onDescribe = [this]( const httplib::Request& req, httplib::Response& res ) {
        handleToolDescribe( req, res );
    };
    server->add_route( "GET",  R"(/api/tool/(.+))", onDescribe );
    server->add_route( "POST", R"(/api/tool/(.+))", onDescribe );

    auto onCall = [this]( const httplib::Request& req, httplib::Response& res ) {
        handleToolsCall( req, res, /* isGet = */ req.method == "GET" );
    };
    server->add_route( "GET",  R"(/api/tools/call/(.+))", onCall );
    server->add_route( "POST", R"(/api/tools/call/(.+))", onCall );
}

#endif

nlohmann::json Server::State::buildToolEntryJson( const std::string& id ) const
{
    const auto& tool = tools.at( id );
    nlohmann::json entry = {
        { "name", id },
        { "title", tool.name },
        { "description", tool.desc },
        { "inputSchema", tool.inputSchema },
        { "annotations", tool.annotations },
    };
    const auto& outSchema = tool.outputSchema;
    if ( !outSchema.is_null() && !( outSchema.is_object() && outSchema.empty() ) )
    {
        // MCP requires `outputSchema.type == "object"`. fastmcpp's mcp/handler.cpp
        // wraps non-object schemas at runtime; mirror the same shape here so
        // cached entries match what the live server emits in `tools/list`.
        const bool alreadyObject = outSchema.is_object()
            && outSchema.contains( "type" ) && outSchema.at( "type" ) == "object";
        if ( alreadyObject )
            entry["outputSchema"] = outSchema;
        else
            entry["outputSchema"] = {
                { "type", "object" },
                { "properties", { { "result", outSchema } } },
                { "required", nlohmann::json::array( { "result" } ) },
                { "x-fastmcp-wrap-result", true },
            };
    }
    return entry;
}

#ifndef __EMSCRIPTEN__
namespace
{

void writeJsonError( httplib::Response& res, int httpStatus, std::string message, RpcErrorCode rpcCode )
{
    res.status = httpStatus;
    res.set_content( nlohmann::json{
        { "error", std::move( message ) },
        { "code",  static_cast<int>( rpcCode ) },
    }.dump(), "application/json" );
}

struct BinaryOutput
{
    std::string data;     // base64
    std::string mimeType;
};

// Match a binary payload in a tool result for the `/api/` raw-bytes response.
// Accepts `{bytes, contentType}` (optionally wrapped in `{result: ...}`), a
// single-block image content `{content: [{type:image, data, mimeType}]}`, or
// a single-block resource content `{content: [{type:resource, resource:{blob,
// mimeType, ...}}]}`. Returns nullopt otherwise; caller falls back to JSON.
std::optional<BinaryOutput> extractBinaryOutput( const nlohmann::json& result )
{
    auto matchLegacy = []( const nlohmann::json& j ) -> std::optional<BinaryOutput> {
        if ( j.is_object()
            && j.contains( "bytes" )       && j["bytes"].is_string()
            && j.contains( "contentType" ) && j["contentType"].is_string() )
            return BinaryOutput{ j["bytes"].get<std::string>(), j["contentType"].get<std::string>() };
        return std::nullopt;
    };
    if ( auto m = matchLegacy( result ); m )
        return m;
    if ( result.is_object() && result.contains( "result" ) )
        if ( auto m = matchLegacy( result["result"] ); m )
            return m;

    // Single-block image or embedded-resource content array.
    if ( !( result.is_object() && result.contains( "content" ) && result["content"].is_array() && result["content"].size() == 1 ) )
        return std::nullopt;
    const auto& block = result["content"][0];
    if ( !( block.is_object() && block.contains( "type" ) && block["type"].is_string() ) )
        return std::nullopt;
    const auto& type = block["type"].get_ref<const std::string&>();
    if ( type == "image"
        && block.contains( "data" )     && block["data"].is_string()
        && block.contains( "mimeType" ) && block["mimeType"].is_string() )
        return BinaryOutput{ block["data"].get<std::string>(), block["mimeType"].get<std::string>() };
    if ( type == "resource"
        && block.contains( "resource" ) && block["resource"].is_object() )
    {
        const auto& r = block["resource"];
        if ( r.contains( "blob" )     && r["blob"].is_string()
            && r.contains( "mimeType" ) && r["mimeType"].is_string() )
            return BinaryOutput{ r["blob"].get<std::string>(), r["mimeType"].get<std::string>() };
    }
    return std::nullopt;
}

} // namespace

void Server::State::handleToolsList( const httplib::Request&, httplib::Response& res )
{
    auto entries = nlohmann::json::array();
    for ( const auto& [id, _] : tools )
        entries.push_back( buildToolEntryJson( id ) );
    res.status = 200;
    res.set_content( nlohmann::json{ { "tools", std::move( entries ) } }.dump(), "application/json" );
}

void Server::State::handleToolDescribe( const httplib::Request& req, httplib::Response& res )
{
    const std::string toolId = req.matches.size() > 1 ? req.matches[1].str() : std::string{};
    if ( !tools.contains( toolId ) )
    {
        writeJsonError( res, 404, "tool not found: " + toolId, RpcErrorCode::MethodNotFound );
        return;
    }
    res.status = 200;
    res.set_content( buildToolEntryJson( toolId ).dump(), "application/json" );
}

void Server::State::handleToolsCall( const httplib::Request& req, httplib::Response& res, bool isGet )
{
    const std::string toolId = req.matches.size() > 1 ? req.matches[1].str() : std::string{};
    if ( !tools.contains( toolId ) )
    {
        writeJsonError( res, 404, "tool not found: " + toolId, RpcErrorCode::MethodNotFound );
        return;
    }

    nlohmann::json args = nlohmann::json::object();
    if ( isGet )
    {
        // URL query params become tool arguments. Each value is JSON-parsed when
        // possible (so `?width=1920` -> 1920, `?path=[]` -> [], `?on=true` -> true)
        // and falls back to the raw string when not (`?label=foo` -> "foo").
        for ( const auto& [k, v] : req.params )
        {
            auto parsed = nlohmann::json::parse( v, nullptr, /* allow_exceptions */ false );
            args[k] = parsed.is_discarded() ? nlohmann::json( v ) : std::move( parsed );
        }
    }
    else if ( !req.body.empty() )
    {
        auto parsed = nlohmann::json::parse( req.body, nullptr, /* allow_exceptions */ false );
        if ( parsed.is_discarded() )
        {
            writeJsonError( res, 400, "invalid JSON request body", RpcErrorCode::ParseError );
            return;
        }
        args = std::move( parsed );
    }

    // `startTool` does the same check but reports it as an `isError` result; here it stays a 400.
    auto prepared = prepareArgs( toolId, std::move( args ), tools.at( toolId ).inputSchema );
    if ( !prepared )
    {
        writeJsonError( res, 400, std::move( prepared.error() ), RpcErrorCode::InvalidParams );
        return;
    }
    const auto result = callTool( toolId, *prepared );
    if ( result.is_object() && result.value( "isError", false ) )
    {
        // "MCP Tool Failed" is emitted by `startTool()`.
        writeJsonError( res, 500, result["content"][0].value( "text", std::string() ), RpcErrorCode::InternalError );
        return;
    }

    if ( auto bin = extractBinaryOutput( result ); bin )
    {
        auto bytes = decode64( bin->data );
        res.status = 200;
        res.set_content(
            std::string( reinterpret_cast<const char*>( bytes.data() ), bytes.size() ),
            bin->mimeType.c_str() );
        return;
    }

    res.status = 200;
    res.set_content( result.dump(), "application/json" );
}
#endif

Server::Params::Params()
    : name( getProductName() ),
    version( GetMRVersionString() )
{}

Server::Server() = default;
Server::Server( Server&& ) = default;
Server& Server::operator=( Server&& ) = default;
Server::~Server() = default;

bool Server::addTool( std::string id, std::string name, std::string desc, Schema::Base inputSchema, Schema::Base outputSchema, ToolFunc func,
    ToolEffect effect )
{
    return addTool( std::move( id ), std::move( name ), std::move( desc ), std::move( inputSchema ), std::move( outputSchema ),
        [func = std::move( func )]( const nlohmann::json& args, const OnToolDone& onDone ) -> Expected<void>
        {
            MR_TRY_ASSIGN( res, func( args ) );
            onDone( std::move( res ) );
            return {};
        }, effect );
}

bool Server::addTool( std::string id, std::string name, std::string desc, Schema::Base inputSchema, Schema::Base outputSchema, WaitingToolFunc func,
    ToolEffect effect )
{
    if ( !state_ )
        state_ = std::make_unique<State>();
#ifndef __EMSCRIPTEN__
    if ( state_->server )
    {
        assert( false && "`MR::Mcp::Server::addTool()`: Called too late, the server is already initialized." );
        return false;
    }
#endif

    nlohmann::json annotations = { { "title", name } };
    if ( effect == ToolEffect::ReadOnly )
        annotations["readOnlyHint"] = true;
    else
        annotations["destructiveHint"] = effect == ToolEffect::Destructive;

    if ( !state_->tools.try_emplace( std::move( id ), Tool{
        .name = std::move( name ),
        .desc = std::move( desc ),
        .inputSchema = std::move( inputSchema ).asJson(),
        .outputSchema = std::move( outputSchema ).asJson(),
        .annotations = std::move( annotations ),
        .func = std::move( func ),
    } ).second )
    {
        assert( false && "`MR::Mcp::Server::addTool()`: Duplicate tool id." );
        return false;
    }
    return true;
}

void Server::startTool( const std::string& id, const nlohmann::json& args, std::function<void( nlohmann::json res )> onDone ) const
{
    if ( state_ )
        state_->startTool( id, args, std::move( onDone ) );
    else
        onDone( toolErrorResult( "No tools are registered." ) );
}

const Server::Params& Server::getParams() const
{
    return params_;
}

void Server::setParams( Server::Params params )
{
    if ( params_ == params )
        return;

#ifdef __EMSCRIPTEN__
    params_ = std::move( params );
#else
    const bool serverExisted = state_ && bool( state_->server );
    const bool serverWasRunning = serverExisted && isRunning();

    if ( serverWasRunning )
        setRunning( false );
    if ( serverExisted )
        state_->server.reset();

    params_ = std::move( params );

    if ( serverExisted )
        state_->createServer( params_ );
    if ( serverWasRunning )
        setRunning( true );
#endif
}

bool Server::isRunning() const
{
#ifdef __EMSCRIPTEN__
    return false;
#else
    return state_ && state_->server && state_->server->running();
#endif
}

bool Server::setRunning( bool enable )
{
#ifdef __EMSCRIPTEN__
    return !enable;
#else
    if ( enable )
    {
        if ( !state_ )
            state_ = std::make_unique<State>();
        if ( !state_->server )
            state_->createServer( params_ );

        bool ok = state_->server->start();
        if ( ok )
            spdlog::info( "MCP server started on port {}", getParams().port );
        else
            spdlog::error( "MCP server failed to start on port {}", getParams().port );
        return ok;
    }
    else
    {
        if ( state_ && state_->server )
        {
            state_->server->stop();
            spdlog::info( "MCP server stopped" );
        }
        return true;
    }
#endif
}

void Server::shutdown()
{
    state_.reset();
}

nlohmann::json Server::dumpToolsAsJson() const
{
    auto out = nlohmann::json::array();
    if ( !state_ )
        return out;
    for ( const auto& [id, _] : state_->tools )
        out.push_back( state_->buildToolEntryJson( id ) );
    return out;
}

Expected<void> Server::saveToolsCache( const std::filesystem::path& path ) const
{
    nlohmann::json envelope = { { "tools", dumpToolsAsJson() } };

    std::error_code ec;
    if ( !path.parent_path().empty() )
    {
        std::filesystem::create_directories( path.parent_path(), ec );
        if ( ec )
            return unexpected( fmt::format( "cannot create directory {}: {}",
                utf8string( path.parent_path() ), ec.message() ) );
    }

    // Write to a sibling .tmp first then rename: this is atomic on the filesystem,
    // so a concurrent reader (e.g. the gateway polling for the cache) never sees a
    // partial write or an empty file mid-flush.
    auto tmp = path;
    tmp += ".tmp";
    {
        std::ofstream f( tmp );
        if ( !f )
            return unexpected( fmt::format( "cannot open {} for writing", utf8string( tmp ) ) );
        f << envelope.dump( 2 );
    }
    std::filesystem::rename( tmp, path, ec );
    if ( ec )
    {
        std::error_code removeTempEc;
        std::filesystem::remove( tmp, removeTempEc );
        return unexpected( fmt::format( "cannot rename {} -> {}: {}",
            utf8string( tmp ), utf8string( path ), ec.message() ) );
    }
    spdlog::info( "MRMcp: dumped {} tools to {}", state_ ? state_->tools.size() : 0u, utf8string( path ) );
    return {};
}

void Server::setToolValidator( ToolValidator validator )
{
    if ( !state_ )
        state_ = std::make_unique<State>();
    state_->toolValidator = std::move( validator );
}

Server& getDefaultServer()
{
    static Server ret;
    return ret;
}

} // namespace MR
