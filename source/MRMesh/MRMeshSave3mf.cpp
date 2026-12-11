#include "MRMeshSave.h"
#include "MRMeshOrTriMesh.h"
#include "MRIOFormatsRegistry.h"
#include "MRIOFilters.h"
#include "MRStringConvert.h"
#include "MRMesh.h"
#include "MRObjectMesh.h"
#include "MRObjectSave.h"
#include "MRObjectsAccess.h"
#include "MRUniqueTemporaryFolder.h"
#include "MRZip.h"
#include "MRTimer.h"
#include "MRPch/MRFmt.h"
#include <fstream>

namespace MR
{

namespace MeshSave
{

using namespace MR::detail;

namespace
{

constexpr const char * sUnitNames[(int)LengthUnit::_count] =
{
    "micron",
    "millimeter",
    "centimeter",
    "meter",
    "inch",
    "foot"
};

template<typename I>
Vector<int, I> makePalette( const Vector<Color, I>& colors, const TypedBitSet<I>& validColors, std::ostream& out, int id )
{
    MR_TIMER;
    Vector<int, I> res( colors.size() );

    HashMap<Color, int> hmap;
    int nextPaletteCell = 0;
    out << "    <m:colorgroup id=\"" << id << "\">\n";
    for ( I i : validColors )
    {
        if ( i >= colors.endId() )
            break;
        const auto& c = colors[i];
        auto [it, inserted] = hmap.insert( { c, nextPaletteCell } );
        if ( inserted )
        {
            out << fmt::format( "      <m:color color=\"#{:02X}{:02X}{:02X}{:02X}\"/>\n",
                c.r, c.g, c.b, c.a );
            ++nextPaletteCell;
        }
        res[i] = it->second;
    }
    out << "    </m:colorgroup>\n";

    return res;
}

void writeModelBegin( std::ostream & out, const std::optional<LengthUnit> & lengthUnit )
{
    assert( !lengthUnit || *lengthUnit < LengthUnit::_count );
    const char * unitName = sUnitNames[int( lengthUnit ? *lengthUnit : LengthUnit::millimeters )];

    out <<
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
        "<model unit=\"" << unitName << "\" xml:lang=\"en-US\" xmlns:m=\"http://schemas.microsoft.com/3dmanufacturing/material/2015/02\" xmlns=\"http://schemas.microsoft.com/3dmanufacturing/core/2015/02\">\n"
        "  <resources>\n";
}

void writeBuildBegin( std::ostream & out )
{
    out <<
        "  </resources>\n"
        "  <build>\n";
}

void writeBuildItem( std::ostream & out, int objectId, const AffineXf3d & xf )
{
    const auto & A = xf.A;
    const auto & b = xf.b;
    out << fmt::format(
        "    <item objectid=\"{}\" transform=\"{} {} {} {} {} {} {} {} {} {} {} {}\" />\n",
        objectId,
        A.x.x, A.y.x, A.z.x,
        A.x.y, A.y.y, A.z.y,
        A.x.z, A.y.z, A.z.z,
        b.x,   b.y,   b.z );
}

void writeModelEnd( std::ostream & out )
{
    out <<
        "  </build>\n"
        "</model>\n";
}

std::string xmlEscaped( const std::string & s )
{
    std::string res;
    res.reserve( s.size() );
    for ( char c : s )
    {
        switch ( c )
        {
        case '&': res += "&amp;"; break;
        case '<': res += "&lt;"; break;
        case '>': res += "&gt;"; break;
        case '"': res += "&quot;"; break;
        default:
            // other control characters are not allowed in XML 1.0
            if ( (unsigned char)c >= 0x20 || c == '\t' )
                res += c;
        }
    }
    return res;
}

/// writes the resources of one mesh: the color group with id=(objectId-1) if any color is given, and the object itself;
/// settings.xf is ignored here
template<typename MeshType>
Expected<void> writeObject( const MeshType & mesh, std::ostream & out, const SaveSettings & settings, int objectId, const std::string & name = {} )
{
    MR_TIMER;
    const int colorsId = objectId - 1;
    const auto nameAttr = name.empty() ? std::string{} : " name=\"" + xmlEscaped( name ) + "\"";

    const auto vertRenumber = getVertRenumber( mesh, settings.onlyValidPoints );
    const int numPoints = vertRenumber.sizeVerts();
    const VertId lastVertId = lastValidVert( mesh );

    bool saveColors = settings.colors && !settings.colors->empty();
    bool savePrimColors = settings.primitiveColors && !settings.primitiveColors->empty();

    Vector<int, VertId> vertPalette;
    Vector<int, FaceId> facePalette;
    if ( saveColors )
    {
        vertPalette = makePalette( *settings.colors, validVerts( mesh ), out, colorsId );
        out << fmt::format( "    <object id=\"{}\"{} type=\"model\">\n", objectId, nameAttr );
    }
    else if ( savePrimColors )
    {
        facePalette = makePalette( *settings.primitiveColors, validFaces( mesh ), out, colorsId );
        out << fmt::format( "    <object id=\"{}\"{} type=\"model\">\n", objectId, nameAttr );
    }
    else if ( settings.solidColor )
    {
        out <<
            fmt::format(
            "    <m:colorgroup id=\"{}\">\n"
            "      <m:color color=\"#{:02X}{:02X}{:02X}{:02X}\" />\n"
            "    </m:colorgroup>\n"
            "    <object id=\"{}\"{} type=\"model\" pid=\"{}\" pindex=\"0\">\n",
                colorsId,
                settings.solidColor->r, settings.solidColor->g, settings.solidColor->b, settings.solidColor->a,
                objectId, nameAttr, colorsId );
    }
    else
        out << fmt::format( "    <object id=\"{}\"{} type=\"model\">\n", objectId, nameAttr );

    // write vertices
    out <<
        "      <mesh>\n"
        "        <vertices>\n";
    int numSaved = 0;
    for ( VertId i{ 0 }; i <= lastVertId; ++i )
    {
        if ( settings.onlyValidPoints && !hasVert( mesh, i ) )
            continue;
        const Vector3f& p = mesh.points[i];
        out << fmt::format( "          <vertex x=\"{}\" y=\"{}\" z=\"{}\" />\n", p.x, p.y, p.z );
        ++numSaved;
        if ( settings.progress && !( numSaved & 0x3FF ) && !settings.progress( float( numSaved ) / numPoints * 0.5f ) )
            return unexpectedOperationCanceled();
    }

    out <<
        "        </vertices>\n"
        "        <triangles>\n";

    const auto fLast = lastValidFace( mesh );
    const auto numSaveFaces = settings.packPrimitives ? numValidFaces( mesh ) : int( fLast + 1 );

    // write triangles
    int savedFaces = 0;
    for ( FaceId f{0}; f <= fLast; ++f )
    {
        ThreeVertIds vs = {};
        int v[3] = {};
        if ( hasFace( mesh, f ) )
        {
            vs = getTriVerts( mesh, f );
            for ( int i = 0; i < 3; ++i )
                v[i] = vertRenumber( vs[i] );
        }
        else if ( settings.packPrimitives )
            continue;
        if ( saveColors )
        {
            out << fmt::format( "          <triangle p1=\"{}\" p2=\"{}\" p3=\"{}\" pid=\"{}\" v1=\"{}\" v2=\"{}\" v3=\"{}\" />\n",
                getAt( vertPalette, vs[0] ), getAt( vertPalette, vs[1] ), getAt( vertPalette, vs[2] ), colorsId,
                v[0], v[1], v[2] );
        }
        else if ( savePrimColors )
        {
            auto p = getAt( facePalette, f );
            out << fmt::format( "          <triangle p1=\"{}\" p2=\"{}\" p3=\"{}\" pid=\"{}\" v1=\"{}\" v2=\"{}\" v3=\"{}\" />\n",
                p, p, p, colorsId, v[0], v[1], v[2] );
        }
        else
        {
            out << fmt::format( "          <triangle v1=\"{}\" v2=\"{}\" v3=\"{}\" />\n", v[0], v[1], v[2] );
        }
        ++savedFaces;
        if ( settings.progress && !( savedFaces & 0x3FF ) && !settings.progress( float( savedFaces ) / numSaveFaces * 0.5f + 0.5f ) )
            return unexpectedOperationCanceled();
    }

    out <<
        "        </triangles>\n"
        "      </mesh>\n"
        "    </object>\n";
    return {};
}

} // anonymous namespace

template<typename MeshType>
static Expected<void> toModel3mfImpl( const MeshType & mesh, std::ostream & out, const SaveSettings & settings )
{
    MR_TIMER;

    writeModelBegin( out, settings.lengthUnit );
    if ( auto maybeDone = writeObject( mesh, out, settings, 2 ); !maybeDone )
        return maybeDone;
    writeBuildBegin( out );
    writeBuildItem( out, 2, settings.xf ? *settings.xf : AffineXf3d{} );
    writeModelEnd( out );

    if ( !out )
        return unexpected( std::string( "Error saving in 3MF model-format" ) );

    reportProgress( settings.progress, 1.f );
    return {};
}

template<typename MeshType>
static Expected<void> toModel3mfImpl( const MeshType & mesh, const std::filesystem::path & file, const SaveSettings & settings )
{
    std::ofstream out( file, std::ofstream::binary );
    if ( !out )
        return unexpected( std::string( "Cannot open file for writing " ) + utf8string( file ) );

    return toModel3mfImpl( mesh, out, settings );
}

/// makes .3mf package, where the model is written by the given function( modelFile, progress )
template<typename F>
static Expected<void> write3mfPackage( const std::filesystem::path& file, const ProgressCallback & progress, F && writeModel )
{
    MR_TIMER;
    if ( file.empty() )
        return unexpected( "Cannot save to empty path" );

    UniqueTemporaryFolder scenePath;
    if ( !scenePath )
        return unexpected( "Cannot create temporary folder" );

    {
        std::ofstream f( scenePath / "[Content_Types].xml" );
        f <<
R"(<?xml version="1.0" encoding="utf-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml" />
  <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml" />
  <Default Extension="texture" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodeltexture" />
  <Default Extension="xml" ContentType="application/vnd.ms-printing.printticket+xml" />
  <Default Extension="prop" ContentType="application/vnd.openxmlformats-package.core-properties+xml" />
  <Default Extension="gif" ContentType="image/gif" />
  <Default Extension="jpg" ContentType="image/jpeg" />
  <Default Extension="png" ContentType="image/png" />
</Types>
)";
        if ( !f )
            return unexpected( "Cannot write file inside temporary folder" );
    }

    {
        const auto dirRels = scenePath / "_rels";
        std::error_code ec;
        if ( !create_directory( dirRels, ec ) )
            return unexpected( "Cannot create subdirectory inside temporary folder" );

        std::ofstream f( dirRels / ".rels" );
        f <<
R"(<?xml version="1.0" encoding="utf-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel" Target="/3D/3dmodel.model" Id="rel0" />
</Relationships>
)";
        if ( !f )
            return unexpected( "Cannot write file inside temporary folder" );
    }

    {
        const auto dir3D = scenePath / "3D";
        std::error_code ec;
        if ( !create_directory( dir3D, ec ) )
            return unexpected( "Cannot create subdirectory inside temporary folder" );

        if ( auto maybeDone = writeModel( dir3D / "3dmodel.model", subprogress( progress, 0.0f, 0.9f ) ); !maybeDone )
            return unexpected( std::move( maybeDone.error() ) );
    }

    return compressZip( file, scenePath, { .cb = subprogress( progress, 0.9f, 1.0f ) } );
}

template<typename MeshType>
static Expected<void> to3mfImpl( const MeshType & mesh, const std::filesystem::path& file, const SaveSettings & settings )
{
    return write3mfPackage( file, settings.progress, [&]( const std::filesystem::path & modelFile, const ProgressCallback & cb )
    {
        auto settings1 = settings;
        settings1.progress = cb;
        return toModel3mfImpl( mesh, modelFile, settings1 );
    } );
}

Expected<void> toModel3mf( const Mesh & mesh, const std::filesystem::path & file, const SaveSettings & settings )
{
    return toModel3mfImpl( mesh, file, settings );
}

Expected<void> toModel3mf( const Mesh & mesh, std::ostream & out, const SaveSettings & settings )
{
    return toModel3mfImpl( mesh, out, settings );
}

Expected<void> toModel3mf( const TriMesh & mesh, const std::filesystem::path & file, const SaveSettings & settings, const FaceBitSet * region )
{
    return region ? toModel3mfImpl( TriMeshPart( mesh, *region ), file, settings ) : toModel3mfImpl( mesh, file, settings );
}

Expected<void> toModel3mf( const TriMesh & mesh, std::ostream & out, const SaveSettings & settings, const FaceBitSet * region )
{
    return region ? toModel3mfImpl( TriMeshPart( mesh, *region ), out, settings ) : toModel3mfImpl( mesh, out, settings );
}

Expected<void> to3mf( const Mesh & mesh, const std::filesystem::path & file, const SaveSettings & settings )
{
    return to3mfImpl( mesh, file, settings );
}

Expected<void> to3mf( const TriMesh & mesh, const std::filesystem::path & file, const SaveSettings & settings, const FaceBitSet * region )
{
    return region ? to3mfImpl( TriMeshPart( mesh, *region ), file, settings ) : to3mfImpl( mesh, file, settings );
}

MR_ADD_MESH_SAVER( IOFilter( "3D Manufacturing model (.model)", "*.model" ), toModel3mf, {} )

MR_ON_INIT { using namespace MR::MeshSave; setMeshSaver( IOFilter( "3D Manufacturing format (.3mf)", "*.3mf" ), { to3mf, nullptr, {} } ); };

} //namespace MeshSave

Expected<void> serializeObjectTreeTo3mf( const Object & object, const std::filesystem::path & file, const SceneSave::Settings & settings )
{
    MR_TIMER;

    // 3MF object must have at least one triangle
    auto hasTriangles = []( const ObjectMesh * objMesh )
    {
        return objMesh && objMesh->meshPtr() && objMesh->meshPtr()->topology.numValidFaces() > 0;
    };
    std::vector<const ObjectMesh *> objs;
    if ( const auto * objMesh = dynamic_cast<const ObjectMesh *>( &object ); hasTriangles( objMesh ) )
        objs.push_back( objMesh );
    const auto descendants = getAllObjectsInTree<ObjectMesh>( const_cast<Object *>( &object ), ObjectSelectivityType::Selectable );
    for ( const auto & objMesh : descendants )
        if ( hasTriangles( objMesh.get() ) )
            objs.push_back( objMesh.get() );
    if ( objs.empty() )
        return unexpected( "No meshes to save in 3MF" );

    return MeshSave::write3mfPackage( file, settings.progress, [&]( const std::filesystem::path & modelFile, const ProgressCallback & cb ) -> Expected<void>
    {
        std::ofstream out( modelFile, std::ofstream::binary );
        if ( !out )
            return unexpected( std::string( "Cannot open file for writing " ) + utf8string( modelFile ) );

        using namespace MeshSave;
        writeModelBegin( out, settings.lengthUnit );
        for ( size_t i = 0; i < objs.size(); ++i )
        {
            const auto & obj = *objs[i];
            SaveSettings s;
            if ( obj.getColoringType() == ColoringType::VertsColorMap )
                s.colors = &obj.getVertsColorMap();
            else if ( obj.getColoringType() == ColoringType::FacesColorMap )
                s.primitiveColors = &obj.getFacesColorMap();
            s.solidColor = obj.getFrontColor( false );
            s.progress = subprogress( cb, i, objs.size() );
            // i-th object has id=2*i+2, and its color group has id=2*i+1
            if ( auto maybeDone = writeObject( *obj.meshPtr(), out, s, int( 2 * i + 2 ), obj.name() ); !maybeDone )
                return maybeDone;
        }
        writeBuildBegin( out );
        for ( size_t i = 0; i < objs.size(); ++i )
            writeBuildItem( out, int( 2 * i + 2 ), AffineXf3d( objs[i]->worldXf() ) );
        writeModelEnd( out );

        if ( !out )
            return unexpected( std::string( "Error saving in 3MF model-format" ) );
        return {};
    } );
}

MR_ADD_SCENE_SAVER( IOFilter( "3D Manufacturing format (.3mf)", "*.3mf" ), serializeObjectTreeTo3mf )

} //namespace MR
