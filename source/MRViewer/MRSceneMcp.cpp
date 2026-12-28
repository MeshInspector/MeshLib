#ifndef MESHLIB_NO_MCP

#include "MRMcp/MRMcp.h"
#include "MRMesh/MRAffineXf3.h"
#include "MRMesh/MRBase64.h"
#include "MRMesh/MRBox.h"
#include "MRMesh/MRChangeColoringActions.h"
#include "MRMesh/MRChangeNameAction.h"
#include "MRMesh/MRChangeObjectFields.h"
#include "MRMesh/MRChangeSceneAction.h"
#include "MRMesh/MRChangeXfAction.h"
#include "MRMesh/MRColor.h"
#include "MRMesh/MRConstants.h"
#include "MRMesh/MRExpected.h"
#include "MRMesh/MRIOParsing.h"
#include "MRMesh/MRMatrix3Decompose.h"
#include "MRMesh/MRMesh.h"
#include "MRMesh/MROnInit.h"
#include "MRMesh/MRObject.h"
#include "MRMesh/MRObjectLinesHolder.h"
#include "MRMesh/MRObjectLoad.h"
#include "MRMesh/MRObjectMeshHolder.h"
#include "MRMesh/MRObjectPointsHolder.h"
#include "MRMesh/MRObjectSave.h"
#include "MRMesh/MRObjectsAccess.h"
#include "MRMesh/MRSceneRoot.h"
#include "MRMesh/MRStringConvert.h"
#include "MRMesh/MRUniqueTemporaryFolder.h"
#include "MRMesh/MRViewportProperty.h"
#include "MRMesh/MRVisualObject.h"
#include "MRPch/MRFmt.h"
#include "MRViewer/MRAppendHistory.h"
#include "MRViewer/MRCommandLoop.h"
#include "MRViewer/MRMcpCommon.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <fstream>
#include <memory>

namespace MR::Mcp
{

// Pick the root for a listObjectTree / getObjectInfo call: the supplied id, or SceneRoot if 0/absent.
static Expected<Object*> pickRoot( const nlohmann::json& args )
{
    const uint64_t id = args.value( "rootId", uint64_t( 0 ) );
    if ( id == 0 )
        return &SceneRoot::get();
    auto resolved = resolveId( id );
    if ( !resolved )
        return unexpected( resolved.error() );
    return resolved->get();
}

// Same translation/rotation/scale shape that `scene_setObjectState` accepts. Rotation is XYZ-Euler
// in degrees. Agents can read-modify-write without matrix math.
struct DecomposedXf { Vector3f translation, rotationDeg, scale; };

static DecomposedXf decomposeXf( const AffineXf3f& xf )
{
    Matrix3f rotation, scaling;
    decomposeMatrix3( xf.A, rotation, scaling, true ); // Euler angles cannot express an improper rotation of a mirror
    return {
        .translation = xf.b,
        .rotationDeg = rotation.toEulerAngles() * ( 180.f / PI_F ),
        .scale       = { scaling.x.x, scaling.y.y, scaling.z.z },
    };
}

// Inverse of decomposeXf: build an AffineXf3f from translation + XYZ-Euler degrees + scale.
static AffineXf3f composeXf( const DecomposedXf& d )
{
    AffineXf3f xf;
    xf.A = Matrix3f::rotationFromEuler( d.rotationDeg * ( PI_F / 180.f ) ) * Matrix3f::scale( d.scale );
    xf.b = d.translation;
    return xf;
}

// Parse the `transform` subobject accepted by scene_setObjectState. Every field is optional;
// omitted components fall back to identity (translation=0, rotation=0, scale=1). `scale` may be
// a scalar (applies uniformly) or a 3-element array.
static DecomposedXf parseTransform( const nlohmann::json& t )
{
    DecomposedXf d{ .translation = {}, .rotationDeg = {}, .scale = { 1.f, 1.f, 1.f } };
    const auto readVec3 = []( const nlohmann::json& j ) // the size is checked by vec3Schema
    {
        return Vector3f{ j[0].get<float>(), j[1].get<float>(), j[2].get<float>() };
    };
    if ( t.contains( "translation" ) )
        d.translation = readVec3( t["translation"] );
    if ( t.contains( "rotation" ) )
        d.rotationDeg = readVec3( t["rotation"] );
    if ( t.contains( "scale" ) )
    {
        const auto& s = t["scale"];
        d.scale = s.is_number() ? Vector3f::diagonal( s.get<float>() ) : readVec3( s );
    }
    return d;
}

static nlohmann::json transformToJson( const AffineXf3f& xf )
{
    const auto d = decomposeXf( xf );
    return nlohmann::json::object( {
        { "translation", nlohmann::json::array( { d.translation.x, d.translation.y, d.translation.z } ) },
        { "rotation",    nlohmann::json::array( { d.rotationDeg.x, d.rotationDeg.y, d.rotationDeg.z } ) },
        { "scale",       nlohmann::json::array( { d.scale.x,       d.scale.y,       d.scale.z } ) },
    } );
}

// Color out as `[r, g, b, a]` floats in [0, 1], as `parseColor` reads it.
static nlohmann::json colorToJson( const Color& c )
{
    return nlohmann::json::array( { c.r / 255.f, c.g / 255.f, c.b / 255.f, c.a / 255.f } );
}

// Geometry counts and measures of mesh and point-cloud objects, in object-local units;
// the same numbers as the `info` lines. Empty for other object types.
static nlohmann::json statsToJson( const Object& obj )
{
    nlohmann::json stats = nlohmann::json::object();
    if ( const auto* mh = dynamic_cast<const ObjectMeshHolder*>( &obj ); mh && mh->meshPtr() )
    {
        const auto& topology = mh->meshPtr()->topology;
        stats["vertices"]          = topology.numValidVerts();
        stats["triangles"]         = topology.numValidFaces();
        stats["selectedTriangles"] = mh->numSelectedFaces();
        stats["edges"]             = mh->numUndirectedEdges();
        stats["components"]        = mh->numComponents();
        stats["holes"]             = mh->numHoles();
        stats["area"]              = mh->totalArea();
        if ( mh->numHoles() == 0 )
            stats["volume"] = mh->volume();
        stats["avgEdgeLength"]     = mh->avgEdgeLen();
    }
    else if ( const auto* ph = dynamic_cast<const ObjectPointsHolder*>( &obj ); ph && ph->pointCloudPtr() )
    {
        stats["points"]         = ph->numValidPoints();
        stats["selectedPoints"] = ph->numSelectedPoints();
    }
    return stats;
}

// Per-object visualization properties (colors, alpha, size, flags). Fields only present if the
// object type supports them.
static nlohmann::json visualizationToJson( const Object& obj )
{
    nlohmann::json viz = nlohmann::json::object();
    const auto* vo = dynamic_cast<const VisualObject*>( &obj );
    if ( !vo )
        return viz;

    viz["selectedColor"]   = colorToJson( vo->getFrontColor( true ) );
    viz["unselectedColor"] = colorToJson( vo->getFrontColor( false ) );
    viz["globalAlpha"]     = vo->getGlobalAlpha() / 255.f;

    if ( const auto* mh = dynamic_cast<const ObjectMeshHolder*>( &obj ) )
    {
        viz["flatShading"] = mh->getVisualizeProperty( MeshVisualizePropertyType::FlatShading, ViewportMask::any() );
        viz["showEdges"]   = mh->getVisualizeProperty( MeshVisualizePropertyType::Edges, ViewportMask::any() );
        viz["edgeWidth"]   = mh->getEdgeWidth();
    }
    else if ( const auto* lh = dynamic_cast<const ObjectLinesHolder*>( &obj ) )
    {
        viz["edgeWidth"] = lh->getLineWidth();
    }
    if ( const auto* ph = dynamic_cast<const ObjectPointsHolder*>( &obj ) )
    {
        viz["pointSize"] = ph->getPointSize();
    }
    return viz;
}

static nlohmann::json objectRow( const Object& obj, const Object* parent )
{
    return nlohmann::json::object( {
        { "id",        idOf( &obj ) },
        { "parentId",  idOf( parent ) },
        { "name",      obj.name() },
        { "type",      obj.className() },
        { "selected",  obj.isSelected() },
        { "visible",   obj.isVisible( ViewportMask::any() ) },
        { "transform", transformToJson( obj.xf() ) },
    } );
}

static Expected<nlohmann::json> mcpSceneListObjectTree( const nlohmann::json& args )
{
    nlohmann::json rows = nlohmann::json::array();
    auto done = runOnMainThread( [&]() -> Expected<void>
    {
        auto rootEx = pickRoot( args );
        if ( !rootEx )
            return unexpected( rootEx.error() );
        Object* root = *rootEx;

        for ( const auto& obj : getAllObjectsInTree<Object>( root, ObjectSelectivityType::Selectable ) )
            rows.push_back( objectRow( *obj, obj->parent() ) );
        return {};
    } );
    MR_RETURN_IF_UNEXPECTED( done )
    return nlohmann::json::object( { { "result", std::move( rows ) } } );
}

static Expected<nlohmann::json> mcpSceneGetObjectInfo( const nlohmann::json& args )
{
    nlohmann::json out;
    auto done = runOnMainThread( [&]() -> Expected<void>
    {
        const uint64_t id = args.at( "id" ).get<uint64_t>();
        auto objEx = resolveId( id );
        if ( !objEx )
            return unexpected( objEx.error() );
        const auto& obj = *objEx;

        out = objectRow( *obj, obj->parent() );

        nlohmann::json childIds = nlohmann::json::array();
        for ( const auto& child : obj->children() )
            childIds.push_back( idOf( child.get() ) );
        out["childIds"] = std::move( childIds );

        const Box3f box = obj->getWorldBox();
        out["worldBox"] = nlohmann::json::object( {
            { "min", nlohmann::json::array( { box.min.x, box.min.y, box.min.z } ) },
            { "max", nlohmann::json::array( { box.max.x, box.max.y, box.max.z } ) },
        } );

        // Start with the object's own info lines (same as MI's Information panel), then mirror
        // the structured `transform` field in text form too — LLMs often skim `info` as the
        // human-readable summary. Derived from `transformToJson`'s output so the text can't
        // drift from JSON.
        std::vector<std::string> info = obj->getInfoLines();
        const auto tfJson = transformToJson( obj->xf() );
        const auto vec3Line = []( std::string_view label, const nlohmann::json& v )
        {
            return fmt::format( "{}: ({}, {}, {})", label,
                v[0].get<float>(), v[1].get<float>(), v[2].get<float>() );
        };
        info.push_back( vec3Line( "translation",  tfJson["translation"] ) );
        info.push_back( vec3Line( "rotation deg", tfJson["rotation"] ) );
        info.push_back( vec3Line( "scale",        tfJson["scale"] ) );
        out["info"] = std::move( info );
        out["stats"] = statsToJson( *obj );

        out["visualization"] = visualizationToJson( *obj );
        return {};
    } );
    MR_RETURN_IF_UNEXPECTED( done )
    return out;
}

static Expected<nlohmann::json> mcpSceneSetObjectState( const nlohmann::json& args )
{
    auto done = runOnMainThread( [&]() -> Expected<void>
    {
        auto objEx = resolveId( args.at( "id" ).get<uint64_t>() );
        if ( !objEx )
            return unexpected( objEx.error() );
        auto obj = *objEx;

        SCOPED_HISTORY( _t( "MCP setObjectState" ) );
        if ( args.contains( "name" ) )
        {
            AppendHistory<ChangeNameAction>( "rename", obj );
            obj->setName( args["name"].get<std::string>() );
        }
        if ( args.contains( "visible" ) )
        {
            AppendHistory<ChangeObjectVisibilityAction>( "visibility", obj );
            obj->setVisible( args["visible"].get<bool>(), ViewportMask::all() );
        }
        if ( args.contains( "selected" ) )
        {
            AppendHistory<ChangeObjectSelectedAction>( "selection", obj );
            obj->select( args["selected"].get<bool>() );
        }
        if ( args.contains( "transform" ) )
        {
            AppendHistory<ChangeXfAction>( "transform", obj );
            obj->setXf( composeXf( parseTransform( args["transform"] ) ) );
        }
        if ( args.contains( "visualization" ) )
        {
            const auto& viz = args["visualization"];

            auto visObj = std::dynamic_pointer_cast<VisualObject>( obj );
            const bool touchesVisProps =
                viz.contains( "selectedColor" ) || viz.contains( "unselectedColor" ) || viz.contains( "globalAlpha" );
            if ( touchesVisProps && !visObj )
                return unexpected( "Object does not support color/alpha visualization properties." );

            if ( viz.contains( "selectedColor" ) )
            {
                const Color c = parseColor( viz["selectedColor"] );
                AppendHistory<ChangeObjectColorAction>( "selected color", visObj, ChangeObjectColorAction::Type::Selected );
                visObj->setFrontColorsForAllViewports( ViewportProperty<Color>{ c }, true );
            }
            if ( viz.contains( "unselectedColor" ) )
            {
                const Color c = parseColor( viz["unselectedColor"] );
                AppendHistory<ChangeObjectColorAction>( "unselected color", visObj, ChangeObjectColorAction::Type::Unselected );
                visObj->setFrontColorsForAllViewports( ViewportProperty<Color>{ c }, false );
            }
            if ( viz.contains( "globalAlpha" ) )
            {
                const float a = viz["globalAlpha"].get<float>();
                if ( !std::isfinite( a ) || a < 0.f || a > 1.f )
                    return unexpected( "`globalAlpha` must be in [0, 1]" );
                // No dedicated history action for alpha yet — note: Ctrl+Z won't revert this alone.
                visObj->setGlobalAlphaForAllViewports( ViewportProperty<uint8_t>{ uint8_t( a * 255.f + 0.5f ) } );
            }

            auto meshHolder   = std::dynamic_pointer_cast<ObjectMeshHolder>( obj );
            auto linesHolder  = std::dynamic_pointer_cast<ObjectLinesHolder>( obj );
            auto pointsHolder = std::dynamic_pointer_cast<ObjectPointsHolder>( obj );

            if ( viz.contains( "flatShading" ) )
            {
                if ( !meshHolder )
                    return unexpected( "`flatShading` is only available on mesh objects." );
                const bool v = viz["flatShading"].get<bool>();
                AppendHistory<ChangeVisualizePropertyAction>( "flat shading", meshHolder, AnyVisualizeMaskEnum{ MeshVisualizePropertyType::FlatShading } );
                meshHolder->setVisualizeProperty( v, MeshVisualizePropertyType::FlatShading, ViewportMask::all() );
            }
            if ( viz.contains( "showEdges" ) )
            {
                if ( !meshHolder )
                    return unexpected( "`showEdges` is only available on mesh objects." );
                const bool v = viz["showEdges"].get<bool>();
                AppendHistory<ChangeVisualizePropertyAction>( "show edges", meshHolder, AnyVisualizeMaskEnum{ MeshVisualizePropertyType::Edges } );
                meshHolder->setVisualizeProperty( v, MeshVisualizePropertyType::Edges, ViewportMask::all() );
            }
            if ( viz.contains( "edgeWidth" ) )
            {
                const float w = viz["edgeWidth"].get<float>();
                if ( !std::isfinite( w ) || w < 0.f )
                    return unexpected( "`edgeWidth` must be a non-negative finite number." );
                // No dedicated history action yet — Ctrl+Z won't revert this alone.
                if ( meshHolder )
                    meshHolder->setEdgeWidth( w );
                else if ( linesHolder )
                    linesHolder->setLineWidth( w );
                else
                    return unexpected( "`edgeWidth` is only available on mesh or polyline objects." );
            }
            if ( viz.contains( "pointSize" ) )
            {
                if ( !pointsHolder )
                    return unexpected( "`pointSize` is only available on point-cloud objects." );
                const float s = viz["pointSize"].get<float>();
                if ( !std::isfinite( s ) || s < 0.f )
                    return unexpected( "`pointSize` must be a non-negative finite number." );
                // No dedicated history action yet — Ctrl+Z won't revert this alone.
                pointsHolder->setPointSize( s );
            }
        }
        return {};
    } );
    MR_RETURN_IF_UNEXPECTED( done )
    (void)waitFramesAfterInput();
    return nlohmann::json::object();
}

static Expected<nlohmann::json> mcpSceneRemoveObject( const nlohmann::json& args )
{
    auto done = runOnMainThread( [&]() -> Expected<void>
    {
        auto objEx = resolveId( args.at( "id" ).get<uint64_t>() );
        if ( !objEx )
            return unexpected( objEx.error() );
        auto obj = *objEx;

        AppendHistory<ChangeSceneAction>( _t( "MCP removeObject" ), obj, ChangeSceneAction::Type::RemoveObject );
        obj->detachFromParent();
        return {};
    } );
    MR_RETURN_IF_UNEXPECTED( done )
    (void)waitFramesAfterInput();
    return nlohmann::json::object();
}

// Registered mesh-format media types, with `application/octet-stream` for the
// rest. Used when emitting an embedded-resource content block for a serialized
// scene object.
static std::string mimeForExt( std::string_view ext )
{
    std::string e( ext );
    if ( !e.empty() && e.front() == '.' )
        e.erase( e.begin() );
    std::transform( e.begin(), e.end(), e.begin(), []( unsigned char c ){ return char( std::tolower( c ) ); } );
    if ( e == "stl"  ) return "model/stl";
    if ( e == "obj"  ) return "model/obj";
    if ( e == "ply"  ) return "model/ply";
    if ( e == "gltf" ) return "model/gltf+json";
    if ( e == "glb"  ) return "model/gltf-binary";
    return "application/octet-stream";
}

static Expected<nlohmann::json> mcpSceneSaveObject( const nlohmann::json& args )
{
    const auto path = pathFromUtf8( args.at( "filePath" ).get<std::string>() );
    auto done = runOnMainThread( [&]() -> Expected<void>
    {
        auto objEx = resolveId( args.at( "id" ).get<uint64_t>() );
        if ( !objEx )
            return unexpected( objEx.error() );
        auto saved = ObjectSave::toAnySupportedFormat( **objEx, path );
        if ( !saved )
            return unexpected( saved.error() );
        return {};
    } );
    MR_RETURN_IF_UNEXPECTED( done )
    return nlohmann::json::object( { { "path", utf8string( path ) } } );
}

static Expected<nlohmann::json> mcpSceneGetObject( const nlohmann::json& args )
{
    if ( args.contains( "filePath" ) ) // this tool accepted it before
        return unexpected( "`scene_getObject` does not write files, pass `filePath` to `scene_saveObject`." );
    nlohmann::json out = nlohmann::json::object();
    auto done = runOnMainThread( [&]() -> Expected<void>
    {
        auto objEx = resolveId( args.at( "id" ).get<uint64_t>() );
        if ( !objEx )
            return unexpected( objEx.error() );
        auto obj = *objEx;

        std::string ext = args.at( "extension" ).get<std::string>();
        if ( !ext.empty() && ext.front() != '.' )
            ext.insert( ext.begin(), '.' );

        UniqueTemporaryFolder tmp{};
        if ( !tmp )
            return unexpected( "Cannot create temporary folder" );
        // not the object's name, which may be a path or no valid file name
        const std::filesystem::path path = tmp / pathFromUtf8( "object" + replaceProhibitedChars( ext ) );
        auto saved = ObjectSave::toAnySupportedFormat( *obj, path );
        if ( !saved )
            return unexpected( saved.error() );
        std::ifstream in( path, std::ios::binary );
        const auto bytes = readCharBuffer( in );
        if ( !bytes )
            return unexpected( fmt::format( "Could not read back temp file {}", utf8string( path ) ) );

        // MCP-spec embedded-resource block. URN form because the resource is
        // ephemeral (regenerated per call) — the URI is an identity label, not
        // a fetchable location. Media type is the registered model/* for known
        // mesh formats, `application/octet-stream` otherwise.
        const std::string normExt = ext.front() == '.' ? ext.substr( 1 ) : ext;
        const std::string urn = fmt::format( "urn:meshinspector:object:{}:{}",
            args.at( "id" ).get<uint64_t>(), normExt );
        out = nlohmann::json{
            { "content", nlohmann::json::array( {
                {
                    { "type", "resource" },
                    { "resource", {
                        { "uri",      urn },
                        { "mimeType", mimeForExt( ext ) },
                        { "blob",     encode64( ( const std::uint8_t* )bytes->data(), bytes->size() ) },
                    } },
                },
            } ) },
        };
        return {};
    } );
    MR_RETURN_IF_UNEXPECTED( done )
    return out;
}

static Expected<nlohmann::json> mcpSceneAddObject( const nlohmann::json& args )
{
    std::vector<uint64_t> addedIds;
    auto done = runOnMainThread( [&]() -> Expected<void>
    {
        std::shared_ptr<Object> parentHolder;
        Object* parent = &SceneRoot::get();
        if ( args.contains( "parentId" ) && args["parentId"].get<uint64_t>() != 0 )
        {
            auto pEx = resolveId( args["parentId"].get<uint64_t>() );
            if ( !pEx )
                return unexpected( pEx.error() );
            parentHolder = *pEx;
            parent = parentHolder.get();
        }

        std::filesystem::path path;
        std::optional<UniqueTemporaryFolder> tmp;
        std::optional<std::string> overrideName;

        if ( args.contains( "filePath" ) )
        {
            path = pathFromUtf8( args["filePath"].get<std::string>() );
        }
        else if ( args.contains( "bytes" ) && args.contains( "extension" ) && args.contains( "name" ) )
        {
            std::string ext = args.at( "extension" ).get<std::string>();
            if ( !ext.empty() && ext.front() != '.' )
                ext.insert( ext.begin(), '.' );
            overrideName = args.at( "name" ).get<std::string>();
            const auto decoded = decode64( args["bytes"].get<std::string>() );

            tmp.emplace();
            if ( !*tmp )
                return unexpected( "Cannot create temporary folder" );
            path = *tmp / pathFromUtf8( "object" + replaceProhibitedChars( ext ) ); // not the given name, see mcpSceneGetObject
            std::ofstream out( path, std::ios::binary );
            if ( !out )
                return unexpected( fmt::format( "Could not write temp file {}", utf8string( path ) ) );
            out.write( reinterpret_cast<const char*>( decoded.data() ), std::streamsize( decoded.size() ) );
        }
        else
        {
            return unexpected( "scene_addObject requires either `filePath` or `bytes`+`extension`+`name`." );
        }

        auto loaded = loadObjectFromFile( path );
        if ( !loaded )
            return unexpected( loaded.error() );

        SCOPED_HISTORY( _t( "MCP addObject" ) );
        for ( auto& obj : loaded->objs )
        {
            if ( overrideName )
                obj->setName( *overrideName );
            AppendHistory<ChangeSceneAction>( "add", obj, ChangeSceneAction::Type::AddObject );
            parent->addChild( obj );
            addedIds.push_back( idOf( obj.get() ) );
        }
        return {};
    } );
    MR_RETURN_IF_UNEXPECTED( done )
    (void)waitFramesAfterInput();
    return nlohmann::json::object( { { "ids", addedIds } } );
}

static constexpr std::string_view kSceneIdSemantics =
    "`id`: opaque uint64 from `scene_listObjectTree` / `scene_getObjectInfo`. Same integer appears as the `##<id>` "
    "suffix in ImGui labels for the object, so it's usable across `scene_*` and `ui_*`. "
    "Invalidated when the object is removed; subsequent calls with a stale id return a typed error.\n\n";

MR_ON_INIT{
    Server& server = getDefaultServer();

    static const auto vec3Schema = [] { return Schema::Array( Schema::Number{}, 3, 3 ); };
    static const auto transformSchema = []
    {
        return Schema::Object{}
            .addMember( "translation", vec3Schema() )
            .addMember( "rotation",    vec3Schema() )
            .addMember( "scale",       vec3Schema() );
    };
    // `scene_setObjectState` input: every component is optional, see parseTransform().
    static const auto transformInputSchema = []
    {
        return Schema::Object{}
            .addMemberOpt( "translation", vec3Schema() )
            .addMemberOpt( "rotation",    vec3Schema() )
            .addMemberOpt( "scale",       Schema::AnyOf( { Schema::Number{}, vec3Schema() } ) );
    };
    static const auto entrySchema = []
    {
        return Schema::Object{}
            .addMember( "id",        Schema::Number{} )
            .addMember( "parentId",  Schema::Number{} )
            .addMember( "name",      Schema::String{} )
            .addMember( "type",      Schema::String{} )
            .addMember( "selected",  Schema::Bool{} )
            .addMember( "visible",   Schema::Bool{} )
            .addMember( "transform", transformSchema() );
    };

    server.addTool(
        /*id*/  "scene_listObjectTree",
        /*name*/"List scene objects (subtree)",
        /*desc*/std::string( kSceneIdSemantics ) +
                "Flat depth-first list of every descendant of `rootId` (root itself excluded; pass `rootId = 0` or "
                "omit to walk from the scene root). Each row carries its own `parentId`, so the tree structure is "
                "recoverable. `transform` decomposes the object's xf into `{translation:[x,y,z], rotation:[rx,ry,rz], "
                "scale:[sx,sy,sz]}` (rotation is XYZ-Euler in degrees; a mirror has a negative scale; a shear is not "
                "represented) — same shape `scene_setObjectState` accepts. "
                "`type` values include `\"Mesh\"`, `\"Point Cloud\"`, `\"Polyline\"`, `\"Voxel Volume\"`.",
        /*input_schema*/Schema::Object{}.addMemberOpt( "rootId", Schema::Number{} ),
        /*output_schema*/Schema::Array( entrySchema() ),
        /*func*/mcpSceneListObjectTree,
        /*effect*/ToolEffect::ReadOnly
    );

    server.addTool(
        /*id*/  "scene_getObjectInfo",
        /*name*/"Get scene object info",
        /*desc*/std::string( kSceneIdSemantics ) +
                "Return a single object's row (same shape as `scene_listObjectTree` entries) plus `childIds` (direct "
                "children), `worldBox` (axis-aligned world-space bounding box), `info` (human-readable property "
                "lines - e.g. vertex/face counts, area - from the UI's info panel), `stats` (the same numbers as fields: "
                "for meshes `vertices`, `triangles`, `selectedTriangles`, `edges`, `components`, `holes`, `area`, "
                "`volume` (only for closed meshes), `avgEdgeLength`; for point clouds `points`, `selectedPoints`; "
                "empty for other types; lengths, area and volume are in object-local units, before `transform`), "
                "and `visualization` (current "
                "render-time properties — colors, alpha, size, flags; see `scene_setObjectState` for field semantics; "
                "fields that don't apply to this object's type are omitted).",
        /*input_schema*/Schema::Object{}.addMember( "id", Schema::Number{} ),
        /*output_schema*/entrySchema()
            .addMember( "childIds", Schema::Array( Schema::Number{} ) )
            .addMember( "worldBox", Schema::Object{}
                .addMember( "min", vec3Schema() )
                .addMember( "max", vec3Schema() ) )
            .addMember( "info",     Schema::Array( Schema::String{} ) )
            .addMember( "stats",    Schema::Object{} )
            .addMember( "visualization", Schema::Object{} ),
        /*func*/mcpSceneGetObjectInfo,
        /*effect*/ToolEffect::ReadOnly
    );

    server.addTool(
        /*id*/  "scene_setObjectState",
        /*name*/"Set scene object state",
        /*desc*/std::string( kSceneIdSemantics ) +
                "Mutate an existing object. Every field other than `id` is optional; absent fields leave state alone. "
                "`transform` replaces the full xf and is itself composed from optional `translation` / `rotation` / `scale` "
                "(missing components default to identity; `rotation` is XYZ-Euler degrees; `scale` accepts a scalar or a "
                "3-element array). `visualization` updates render-time properties: `selectedColor` / `unselectedColor` as "
                "`[r,g,b]` or `[r,g,b,a]` floats in [0,1]; `globalAlpha` as a float in [0,1]; `flatShading` / `showEdges` "
                "as bools (mesh objects only); `edgeWidth` as a non-negative float (meshes use it for edge width, "
                "polylines for line width); `pointSize` as a non-negative float (point-cloud objects only). Fields "
                "not applicable to the object's type return a typed error. "
                "A single call that touches multiple fields is wrapped in one history entry, so Ctrl+Z reverts it "
                "atomically (note: `globalAlpha`, `edgeWidth`, and `pointSize` do not have dedicated history actions "
                "yet — they are applied but the undo step will skip them).",
        /*input_schema*/Schema::Object{}
            .addMember(    "id",        Schema::Number{} )
            .addMemberOpt( "name",      Schema::String{} )
            .addMemberOpt( "visible",   Schema::Bool{} )
            .addMemberOpt( "selected",  Schema::Bool{} )
            .addMemberOpt( "transform", transformInputSchema() )
            .addMemberOpt( "visualization", Schema::Object{}
                .addMemberOpt( "selectedColor",   colorSchema() )
                .addMemberOpt( "unselectedColor", colorSchema() )
                .addMemberOpt( "globalAlpha",     Schema::Number{} )
                .addMemberOpt( "flatShading",     Schema::Bool{} )
                .addMemberOpt( "showEdges",       Schema::Bool{} )
                .addMemberOpt( "edgeWidth",       Schema::Number{} )
                .addMemberOpt( "pointSize",       Schema::Number{} ) ),
        /*output_schema*/Schema::Object{},
        /*func*/mcpSceneSetObjectState
    );

    server.addTool(
        /*id*/  "scene_removeObject",
        /*name*/"Remove scene object",
        /*desc*/std::string( kSceneIdSemantics ) +
                "Detach the object from its parent (recursive — removing a group removes its subtree). Undoable.",
        /*input_schema*/Schema::Object{}.addMember( "id", Schema::Number{} ),
        /*output_schema*/Schema::Object{},
        /*func*/mcpSceneRemoveObject
    );

    server.addTool(
        /*id*/  "scene_getObject",
        /*name*/"Serialize scene object (inline resource)",
        /*desc*/std::string( kSceneIdSemantics ) +
                "Serialize an object to the format given by `extension` (e.g. `\"stl\"`, `\"obj\"`, `\"ply\"`) "
                "and return the bytes inline as an MCP embedded-resource content block "
                "(`content[0].resource.blob` is the base64 payload; `mimeType` is the registered model/* "
                "media type for known mesh formats, `application/octet-stream` otherwise). Some clients accept only "
                "images inline (Claude chat rejects the block as an unsupported image); use `scene_saveObject` there.",
        /*input_schema*/Schema::Object{}
            .addMember( "id",        Schema::Number{} )
            .addMember( "extension", Schema::String{} ),
        /*output_schema*/Schema::Object{},
        /*func*/mcpSceneGetObject,
        /*effect*/ToolEffect::ReadOnly
    );

    server.addTool(
        /*id*/  "scene_saveObject",
        /*name*/"Save scene object to file",
        /*desc*/std::string( kSceneIdSemantics ) +
                "Serialize an object to a file at `filePath` (server-side path; format selected by extension, e.g. `.stl`, "
                "`.obj`, `.ply`; an existing file is overwritten). Returns `{path: <written-path>}`.",
        /*input_schema*/Schema::Object{}
            .addMember( "id",       Schema::Number{} )
            .addMember( "filePath", Schema::String{} ),
        /*output_schema*/Schema::Object{}.addMember( "path", Schema::String{} ),
        /*func*/mcpSceneSaveObject
    );

    server.addTool(
        /*id*/  "scene_addObject",
        /*name*/"Add scene object from file or bytes",
        /*desc*/std::string( kSceneIdSemantics ) +
                "Load one or more objects into the scene. Pass either `filePath` (server-side path to an STL/OBJ/PLY/etc. "
                "file), or `bytes` (base64 payload) + `extension` (e.g. `\"stl\"`) + `name` (display name). Optional "
                "`parentId` (default = scene root). Returns `{ids: [uint64...]}` — loaders can produce multiple objects "
                "for scene files (.mru, glTF). Undoable.",
        /*input_schema*/Schema::Object{}
            .addMemberOpt( "filePath",  Schema::String{} )
            .addMemberOpt( "bytes",     Schema::String{} )
            .addMemberOpt( "extension", Schema::String{} )
            .addMemberOpt( "name",      Schema::String{} )
            .addMemberOpt( "parentId",  Schema::Number{} ),
        /*output_schema*/Schema::Object{}.addMember( "ids", Schema::Array( Schema::Number{} ) ),
        /*func*/mcpSceneAddObject,
        /*effect*/ToolEffect::NonDestructive
    );
}; // MR_ON_INIT

} // namespace MR::Mcp

#endif
