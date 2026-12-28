#pragma once

#include "exports.h"

#include "MRMesh/MRExpected.h"

#include <nlohmann/json.hpp>

#include <chrono>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace MR::Mcp
{

/// This is used to build json schemas.
namespace Schema
{
    /// A common base class for the different schemas. Functions can accept this by value, it's fine to slice it.
    struct Base
    {
      protected:
        nlohmann::json json;
        Base( nlohmann::json json ) : json( std::move( json ) ) {}

      public:
        [[nodiscard]] const nlohmann::json& asJson() const & { return json; }
        [[nodiscard]] nlohmann::json&& asJson() && { return std::move( json ); }
    };

    /// A schema describing a scalar.
    struct Number : Base
    {
        Number()
            : Base( nlohmann::json::object( {
                { "type", "number" },
            } ) )
        {}
    };

    /// A schema describing a string.
    struct String : Base
    {
        String()
            : Base( nlohmann::json::object( {
                { "type", "string" },
            } ) )
        {}

        /// A string limited to one of `allowedValues`.
        explicit String( std::vector<std::string> allowedValues )
            : String()
        {
            json["enum"] = std::move( allowedValues );
        }
    };

    /// A schema describing a boolean.
    struct Bool : Base
    {
        Bool()
            : Base( nlohmann::json::object( {
                { "type", "boolean" },
            } ) )
        {}
    };

    /// A schema describing an array of whatever is passed to the constructor.
    /// For an array of arrays write `Array( Base( Array( ... ) ) )`: `Array( Array( ... ) )` is just the inner array,
    /// because initializing from a prvalue of the same type skips the constructors.
    struct Array : Base
    {
        Array( Base elemSchema )
            : Base( nlohmann::json::object( {
                { "type", "array" },
                { "items", std::move( elemSchema ).asJson() },
            } ) )
        {}

        /// An array with a limited number of elements, e.g. `Array( Number{}, 3, 3 )` for a 3D vector.
        Array( Base elemSchema, std::size_t minSize, std::size_t maxSize )
            : Array( std::move( elemSchema ) )
        {
            json["minItems"] = minSize;
            json["maxItems"] = maxSize;
        }
    };

    /// A schema matching any of the given schemas, e.g. a number or an array of numbers.
    struct AnyOf : Base
    {
        AnyOf( std::vector<Base> alternatives )
            : Base( nlohmann::json::object( {
                { "anyOf", nlohmann::json::array() },
            } ) )
        {
            for ( auto& alt : alternatives )
                json["anyOf"].push_back( std::move( alt ).asJson() );
        }
    };

    /// A schema describing an object.
    /// Construct like this: `Object{}.addMember(...).addMember(...)`.
    struct Object : Base
    {
        Object()
            : Base( nlohmann::json::object( {
                { "type", "object" },
                { "properties", nlohmann::json::object() },
                { "required", nlohmann::json::array() },
            } ) )
        {}

        /// Add required member. Returns a reference to `*this`.
        Object &addMember( std::string name, Base schema ) &
        {
            json.at("required").push_back( name );
            addMemberOpt( std::move( name ), std::move( schema ) );
            return *this;
        }
        /// Add optional member. Returns a reference to `*this`.
        Object &addMemberOpt( std::string name, Base schema ) &
        {
            json.at( "properties" ).push_back( nlohmann::json::object_t::value_type( std::move( name ), std::move( schema ).asJson() ) );
            return *this;
        }

        /// Add required member. Returns a reference to `*this`.
        [[nodiscard]] Object&& addMember( std::string name, Base schema ) &&
        {
            addMember( std::move( name ), std::move( schema ) );
            return std::move( *this );
        }
        /// Add optional member. Returns a reference to `*this`.
        [[nodiscard]] Object&& addMemberOpt( std::string name, Base schema ) &&
        {
            addMemberOpt( std::move( name ), std::move( schema ) );
            return std::move( *this );
        }
    };
} // namespace Schema

/// What a tool may do to the scene, the application and the files of the user.
/// Clients get it as the `readOnlyHint` or `destructiveHint` annotation, so they may e.g. run read-only calls concurrently,
/// or ask the user before a destructive one.
enum class ToolEffect
{
    ReadOnly,       ///< changes nothing
    NonDestructive, ///< only adds data, or changes the view or the state of the UI
    Destructive,    ///< may modify or delete the user's data, or start any action that does
};

/// What a tool returns: its result, an error (`return unexpected( "message" );`), or the next step to call to get one of those.
/// A tool that has to wait, e.g. until the UI processes an input, returns a step instead of blocking its thread:
/// in the browser tools run on the main thread, and nothing else happens there until they return.
struct ToolResult
{
    Expected<nlohmann::json> value;     ///< the result or an error, if `next` is empty
    std::function<ToolResult()> next;   ///< the next step
    std::chrono::microseconds delay{};  ///< how long to wait before calling `next`

    ToolResult( nlohmann::json value ) : value( std::move( value ) ) {}
    ToolResult( Expected<nlohmann::json> value ) : value( std::move( value ) ) {}
    template <typename E>
    ToolResult( Unexpected<E> error ) : value( std::move( error ) ) {}
    ToolResult( std::chrono::microseconds delay, std::function<ToolResult()> next ) : next( std::move( next ) ), delay( delay ) {}
};

/// A registry of tools, and a HTTP MCP server for them (using the SSE protocol).
/// Under Emscripten there is no HTTP server, the tools are only available through `startTool`.
class Server
{
public:
    struct Params
    {
        std::string address = "127.0.0.1"; ///< You don't need to change this, unless you want to accept connections from the outside world.
        int port = 7887;
        std::string name; ///< A default string is set in the constructor.
        std::string version; ///< A default string is set in the constructor.

        friend bool operator==( const Params&, const Params& ) = default;

        MRMCP_API Params();
    };

    MRMCP_API Server();
    MRMCP_API Server( Server&& );
    MRMCP_API Server& operator=( Server&& );
    MRMCP_API ~Server();

    /// The arguments are already checked against the input schema of the tool, so the tool itself needs to check only what the schema
    /// does not express, e.g. that an optional argument is present before reading it.
    /// Report errors by returning `unexpected( "message" )`. Exceptions are turned into errors too, but not in Emscripten builds:
    /// there they terminate the application.
    using ToolFunc = std::function<ToolResult( const nlohmann::json& args )>;

    /// Registers a new tool.
    /// @param id An arbitrary function name, e.g. `foo.bar`.
    /// @param name A human/ai-readable name.
    /// @param desc A human/ai-readable explanation of what the tool does.
    /// @param inputSchema Describes the arguments. Normally it should be `Schema::Object{}` with some fields added.
    /// @param outputSchema Describes the returned JSON.
    /// @param effect What the tool may do with any arguments, e.g. `Destructive` if it can write its result to a given file.
    /// Fails if the tool with this `id` already exists.
    /// Must be called early, before `setRunning(true)` is called for the first time, otherwise fails.
    /// Returns true on success. Asserts when returning false, so you don't have to check the return value.
    /// NOTE: Consult `docs/testing_mcp.md` for how to test your tool.
    MRMCP_API bool addTool( std::string id, std::string name, std::string desc, Schema::Base inputSchema, Schema::Base outputSchema, ToolFunc func,
        ToolEffect effect = ToolEffect::Destructive );

    /// Calls a tool from inside the application, with the same checks as for MCP clients.
    /// Never throws, also in the steps it returns: an error is the result `{content: [{type: "text", text: <message>}], isError: true}`.
    [[nodiscard]] MRMCP_API ToolResult startTool( const std::string& id, const nlohmann::json& args ) const;

    [[nodiscard]] MRMCP_API const Params& getParams() const;

    /// This restarts the server if necessary.
    MRMCP_API void setParams( Params params );

    [[nodiscard]] MRMCP_API bool isRunning() const;
    /// Returns true on success, including if the server is already running and you're trying to start it again.
    /// Stopping always returns true.
    MRMCP_API bool setRunning( bool enable );

    /// Tears down the running asio server (if any) and clears all registered tools.
    /// Use before unloading DLLs whose translation units called `addTool` — their captured
    /// std::function deleters dangle once those DLLs are unmapped, so a later `~Server`
    /// would segfault. Idempotent. Safe to call when nothing was registered.
    MRMCP_API void shutdown();

    /// Returns the list of currently-registered tools as a JSON array of MCP `tool` entries
    /// (`name`, optional `title`/`description`, `inputSchema`, `outputSchema`, `annotations`).
    /// Suitable for splicing into a `tools/list` response or persisting to a cache file.
    [[nodiscard]] MRMCP_API nlohmann::json dumpToolsAsJson() const;

    /// Atomically writes `{ "tools": dumpToolsAsJson() }` to @p path, creating parent
    /// directories as needed. Returns an error message on I/O failure.
    MRMCP_API Expected<void> saveToolsCache( const std::filesystem::path& path ) const;

    /// Optional predicate consulted before every tool dispatch, given the tool's id.
    /// Return {} to allow; return `unexpected("reason")` to block — the reason surfaces
    /// to the MCP client as the tool-call error.
    /// Evaluated per call, so changes (e.g. user sign-in) take effect immediately.
    using ToolValidator = std::function<Expected<void>( const std::string& toolId )>;
    MRMCP_API void setToolValidator( ToolValidator validator );

private:
    struct State;

    /// This is null until `addTool()`, `setToolValidator()` or `setRunning(true)` is called for the first time.
    std::unique_ptr<State> state_;

    Params params_;
};

/// The global instance of the MCP server.
[[nodiscard]] MRMCP_API Server& getDefaultServer();

} // namespace MR
