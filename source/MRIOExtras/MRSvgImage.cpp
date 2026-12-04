#include "MRSvgImage.h"
#ifndef MRIOEXTRAS_NO_LUNASVG
#include <MRMesh/MRBuffer.h>
#include <MRMesh/MRIOParsing.h>
#include <MRMesh/MRStringConvert.h>

#include <lunasvg/lunasvg.h>

#include <algorithm>
#include <cstring>
#include <fstream>

namespace MR::ImageLoad
{

Expected<Image> fromSvg( const std::filesystem::path& file, const Vector2i& resolution )
{
    std::ifstream in( file, std::ifstream::binary );
    if ( !in )
        return unexpected( "Cannot open file for reading " + utf8string( file ) );

    return addFileNameInError( readCharBuffer( in ).and_then( [&] ( Buffer<char>&& buf )
    {
        return fromSvg( buf.data(), buf.size(), resolution );
    } ), file );
}

Expected<Image> fromSvg( const char* data, size_t size, const Vector2i& resolution )
{
    const auto doc = lunasvg::Document::loadFromData( data, size );
    if ( !doc )
        return unexpected( "Failed to parse SVG" );
    const float width = doc->width();
    const float height = doc->height();
    if ( !( width > 0 && height > 0 ) )
        return unexpected( "SVG has empty size" );

    lunasvg::Bitmap bitmap( resolution.x, resolution.y );
    if ( bitmap.isNull() )
        return unexpected( "Invalid image resolution" );
    const float scale = std::min( resolution.x / width, resolution.y / height );
    doc->render( bitmap, lunasvg::Matrix( scale, 0, 0, scale, ( resolution.x - scale * width ) / 2, ( resolution.y - scale * height ) / 2 ) );
    bitmap.convertToRGBA();

    Image image{ .pixels = std::vector<Color>( size_t( resolution.x ) * resolution.y ), .resolution = resolution };
    // bitmap rows go from top to bottom, image rows from bottom to top
    for ( int y = 0; y < resolution.y; ++y )
        std::memcpy( &image.pixels[size_t( resolution.y - 1 - y ) * resolution.x], bitmap.data() + size_t( y ) * bitmap.stride(), resolution.x * sizeof( Color ) );
    return image;
}

} // namespace MR::ImageLoad
#endif
