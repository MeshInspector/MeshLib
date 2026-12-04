#include "MRPly.h"
#include "miniply.h"
#include "MRVector3.h"
#include "MRVector.h"
#include "MRAffineXf3.h"
#include "MRComputeBoundingBox.h"
#include "MRParallelFor.h"
#include "MRColor.h"
#include "MRStringConvert.h"
#include "MRImageLoad.h"
#include "MRMeshTexture.h"
#include "MRTelemetry.h"
#include "MRTimer.h"
#include <istream>

namespace MR
{

namespace
{

/// meaningless or case-specific comments to skip
bool ignoreComment( const std::string & comment )
{
    return comment == "File generated"
        || comment == "-"
        || ( comment.starts_with( "Created " ) && comment.size() > 13 && comment[10] == '/' && comment[13] == '/' ) // e.g. 'Created 26/12/2019 10:15'
        || ( comment.starts_with( "Created 20" ) && comment.size() > 12 && comment[12] == '-' ) // e.g. 'Created 2025-12-19T22:09:05'
        || comment.starts_with( "#" )
        || comment.starts_with( "--" ) // e.g. reconstruction CLI args '--depth 13', '--in /tmp/...ply'
        || comment.ends_with( ".jpg" ) || comment.ends_with( ".jpeg" ) || comment.ends_with( ".png" ) // source image file lists
        || comment.starts_with( "camera_app_index " )
        || comment.starts_with( "camera_frame_number " )
        || comment.starts_with( "Coordinate Orientation: " )
        || comment.starts_with( "dataType " )
        || comment.starts_with( "Density: " )
        || comment.starts_with( "density: " )
        || comment.starts_with( "epsg " ) // coordinate reference system code
        || comment.starts_with( "FOV: " )
        || comment.starts_with( "geotag " )
        || comment.starts_with( "local origin " ) // per-file coordinates, like origin_x below
        || comment.starts_with( "maxx " )
        || comment.starts_with( "maxy " )
        || comment.starts_with( "maxz " )
        || comment.starts_with( "minx " )
        || comment.starts_with( "miny " )
        || comment.starts_with( "minz " )
        || comment.starts_with( "offsetx " )
        || comment.starts_with( "offsety " )
        || comment.starts_with( "offsetz " )
        || comment.starts_with( "origin_x = " )
        || comment.starts_with( "origin_y = " )
        || comment.starts_with( "Range: " )
        || comment.starts_with( "scale_x = " )
        || comment.starts_with( "scale_y = " )
        || comment.starts_with( "scalex " )
        || comment.starts_with( "scaley " )
        || comment.starts_with( "scalez " )
        || comment.starts_with( "shiftx " )
        || comment.starts_with( "shifty " )
        || comment.starts_with( "shiftz " )
        || comment.starts_with( "source " ) // e.g. 'source PortalCam' - per-instance capture metadata
        || comment.starts_with( "source_tactile_frame_number " )
        || comment.starts_with( "source_vertex_count " )
        || comment.starts_with( "tactile_minus_camera_ms " )
        || comment.starts_with( "Time stamp: " )
        || comment.starts_with( "Timestamp: " ) // e.g. 'Timestamp: 2026-02-06 15:12:26'
        || comment.starts_with( "unit = " )
        || comment.starts_with( "Unit: " )
        || comment.starts_with( "Vertical Axis: " )
        || comment.starts_with( "Vertical axis: " )
        ;
}

} // anonymous namespace

Expected<VertCoords> loadPly( std::istream& in, const PlyLoadParams& params )
{
    MR_TIMER;

    const auto posStart = in.tellg();
    miniply::PLYReader reader( in );
    if ( !reader.valid() )
        return unexpected( std::string( "PLY file open error" ) );

    uint32_t indecies[3];
    bool gotVerts = false;

    VertCoords res;
    const auto posEnd = reader.get_end_pos();
    const float streamSize = float( posEnd - posStart );

    std::string signalString = "PLY";
    for ( ; reader.has_element(); reader.next_element() )
    {
        if ( reader.element_is(miniply::kPLYVertexElement) && reader.load_element() )
        {
            signalString += " V";
            auto numVerts = reader.num_rows();
            if ( reader.find_pos( indecies ) )
            {
                Timer t( "extractPoints" );
                signalString += 'P';
                res.resize( numVerts );
                if ( params.xf && reader.element()->properties[indecies[0]].type == miniply::PLYPropertyType::Double )
                {
                    Vector<Vector3d, VertId> points( numVerts );
                    reader.extract_properties( indecies, 3, miniply::PLYPropertyType::Double, points.data() );
                    // shift the reference frame to the center of bounding box for best relative precision of float point coordinates,
                    // with the exception when boundary box already contains the origin point (0,0,0);
                    // the shift is rounded to float to be exactly representable in the output transform
                    const auto box = computeBoundingBox( points );
                    const auto shift = box.contains( Vector3d{} ) ? Vector3f{} : Vector3f( box.center() );
                    *params.xf = AffineXf3f::translation( shift );
                    ParallelFor( res, [&] ( VertId v ) { res[v] = Vector3f( points[v] - Vector3d( shift ) ); } );
                }
                else
                    reader.extract_properties( indecies, 3, miniply::PLYPropertyType::Float, res.data() );
                gotVerts = true;
            }
            if ( reader.find_normal( indecies ) )
            {
                signalString += 'N';
                if ( params.normals )
                {
                    Timer t( "extractNormals" );
                    params.normals->resize( numVerts );
                    reader.extract_properties( indecies, 3, miniply::PLYPropertyType::Float, params.normals->data() );
                }
            }
            if ( reader.find_color( indecies ) )
            {
                signalString += 'C';
                if ( params.colors )
                {
                    Timer t( "extractVertColors" );
                    std::vector<unsigned char> colorsBuffer( 3 * numVerts );
                    reader.extract_properties( indecies, 3, miniply::PLYPropertyType::UChar, colorsBuffer.data() );
                    params.colors->resize( numVerts );
                    for ( VertId v{ 0 }; v < res.size(); ++v )
                    {
                        int ind = 3 * v;
                        ( *params.colors )[v] = Color( colorsBuffer[ind], colorsBuffer[ind + 1], colorsBuffer[ind + 2] );
                    }
                }
            }
            if ( reader.find_texcoord( indecies ) )
            {
                signalString += "UV";
                if ( params.uvCoords )
                {
                    Timer t( "extractUVs" );
                    params.uvCoords->resize( numVerts );
                    reader.extract_properties( indecies, 2, miniply::PLYPropertyType::Float, params.uvCoords->data() );
                }
            }

            const float progress = float( in.tellg() - posStart ) / streamSize;
            if ( !reportProgress( params.callback, progress ) )
                return unexpectedOperationCanceled();
            continue;
        }

        const auto posLast = in.tellg();
        if ( reader.element_is(miniply::kPLYFaceElement) && reader.load_element() && reader.find_indices(indecies) )
        {
            const size_t numRows( reader.num_rows() );
            const bool polys = reader.requires_triangulation( indecies[0] );
            signalString += polys ? " POLY" : " TRI";
            if ( params.tris )
            {
                Triangulation tris;
                if (polys)
                {
                    Timer t( "extractTriangles" );
                    if ( !gotVerts )
                    {
                        signalString += " ENOVC";
                        if ( params.telemetrySignal )
                            TelemetrySignal( signalString );
                        return unexpected( std::string( "PLY file open: need vertex positions to triangulate faces" ) );
                    }
                    auto numIndices = reader.num_triangles( indecies[0] );
                    tris.resize( numIndices );
                    reader.extract_triangles( indecies[0], &res.front().x, (std::uint32_t)res.size(), miniply::PLYPropertyType::Int, tris.data() );
                }
                else
                {
                    Timer t( "extractTriples" );
                    tris.resize( numRows );
                    reader.extract_list_property( indecies[0], miniply::PLYPropertyType::Int, tris.data() );
                }
                *params.tris = std::move( tris );
            }

            if ( reader.find_color( indecies ) )
            {
                signalString += 'C';
                if ( params.faceColors )
                {
                    Timer t( "extractFaceColors" );
                    std::vector<unsigned char> colorsBuffer( 3 * numRows );
                    reader.extract_properties( indecies, 3, miniply::PLYPropertyType::UChar, colorsBuffer.data() );
                    params.faceColors->resize( numRows );
                    for ( FaceId f{ 0 }; f < numRows; ++f )
                    {
                        int ind = 3 * f;
                        ( *params.faceColors )[f] = Color( colorsBuffer[ind], colorsBuffer[ind + 1], colorsBuffer[ind + 2] );
                    }
                }
            }
            if ( reader.find_properties( indecies, 1, "texcoord" ) )
            {
                signalString += "UV";
                if ( params.triCornerUvCoords )
                {
                    Timer t( "extractFaceUVs" );
                    // the number of float-values in the property
                    const auto propSize = reader.sum_of_list_counts( indecies[0] );
                    // round upward to allocate not smaller amount of space
                    static_assert( sizeof( params.triCornerUvCoords->front() ) == 6 * sizeof( float ) );
                    params.triCornerUvCoords->resize( ( propSize + 5 ) / 6 );
                    reader.extract_list_property( indecies[0], miniply::PLYPropertyType::Float, params.triCornerUvCoords->data() );
                }
            }

            const auto posCurrent = in.tellg();
            // suppose  that reading is 10% of progress and building mesh is 90% of progress
            if ( !reportProgress( params.callback, ( float( posLast ) + ( posCurrent - posLast ) * 0.1f - posStart ) / streamSize ) )
                return unexpectedOperationCanceled();
        }

        if ( reader.element_is( "edge" ) && reader.load_element() && reader.find_properties( indecies, 2, "vertex1", "vertex2" ) )
        {
            signalString += " EDGE";
            if ( params.edges )
            {
                auto numEdges = reader.num_rows();
                Edges es( numEdges );
                static_assert( sizeof( es.front() ) == 8 );
                if ( reader.extract_properties( indecies, 2, miniply::PLYPropertyType::Int, es.data() ) )
                    *params.edges = std::move( es );
            }
        }
    }

    if ( !reader.valid() )
    {
        signalString += " EREAD";
        if ( params.telemetrySignal )
            TelemetrySignal( signalString );
        return unexpected( std::string( "PLY file read or parse error" ) );
    }

    if ( !gotVerts )
    {
        signalString += " ENOVC";
        if ( params.telemetrySignal )
            TelemetrySignal( signalString );
        return unexpected( std::string( "PLY file does not contain vertices" ) );
    }

    auto textureToLoad = params.texture;
    for ( const auto& comment : reader.comments() )
    {
        if ( !comment.starts_with( "TextureFile" ) )
        {
            if ( params.telemetrySignal && !ignoreComment( comment ) )
                TelemetrySignal( "PLY comment " + comment );
            continue;
        }
        signalString += " TEX";
        int n = 11;
        while ( n < comment.size() && ( comment[n] == ' ' || comment[n] == '\t' ) )
            ++n;
        const auto texFile = params.dir / asU8String( comment.substr( n ) );
        std::error_code ec;
        if ( !is_regular_file( texFile, ec ) )
        {
            signalString += '-';
            continue;
        }
        if ( textureToLoad )
        {
            if ( auto image = ImageLoad::fromAnySupportedFormat( texFile ) )
            {
                textureToLoad->resolution = std::move( image->resolution );
                textureToLoad->pixels = std::move( image->pixels );
                textureToLoad->filter = FilterType::Linear;
                textureToLoad->wrap = WrapType::Clamp;
            }
            textureToLoad = nullptr; // load the first texture only
        }
    }

    if ( params.telemetrySignal )
        TelemetrySignal( signalString );
    return res;
}

} //namespace MR
