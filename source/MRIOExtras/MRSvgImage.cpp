#include "MRSvgImage.h"
#ifndef MRIOEXTRAS_NO_LUNASVG
#include <MRMesh/MRBuffer.h>
#include <MRMesh/MRIOParsing.h>
#include <MRMesh/MRStringConvert.h>
#include <MRPch/MRFmt.h>

#include <lunasvg/lunasvg.h>

#include <algorithm>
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
    // lunasvg 3.5.0 does not skip a UTF-8 BOM
    if ( hasBom( { data, size } ) )
    {
        data += 3;
        size -= 3;
    }
    const auto doc = lunasvg::Document::loadFromData( data, size );
    if ( !doc )
        return unexpected( "Failed to parse SVG" );
    const float width = doc->width();
    const float height = doc->height();
    if ( !( width > 0 && height > 0 ) )
        return unexpected( "SVG has empty size" );
    // lunasvg 3.5.0 renders a missing width or height as 100% of the viewBox, not as the reported size
    doc->documentElement().setAttribute( "width", fmt::format( "{}", width ) );
    doc->documentElement().setAttribute( "height", fmt::format( "{}", height ) );

    // plutovg needs each side below 2^15 and computes byte sizes of the image in int
    if ( resolution.x <= 0 || resolution.y <= 0 || resolution.x >= 32768 || resolution.y >= 32768
        || size_t( resolution.x ) * size_t( resolution.y ) >= ( size_t( 1 ) << 29 ) )
        return unexpected( "Invalid image resolution" );

    Image image{ .pixels = std::vector<Color>( size_t( resolution.x ) * resolution.y, Color::transparent() ), .resolution = resolution };
    lunasvg::Bitmap bitmap( ( uint8_t* )image.pixels.data(), resolution.x, resolution.y, resolution.x * 4 );
    const float scale = std::min( resolution.x / width, resolution.y / height );
    doc->render( bitmap, lunasvg::Matrix( scale, 0, 0, scale, ( resolution.x - scale * width ) / 2, ( resolution.y - scale * height ) / 2 ) );
    bitmap.convertToRGBA();

    // bitmap rows go from top to bottom, image rows from bottom to top
    const auto row = [&] ( int y ) { return image.pixels.begin() + size_t( y ) * resolution.x; };
    for ( int y = 0; y < resolution.y / 2; ++y )
        std::swap_ranges( row( y ), row( y + 1 ), row( resolution.y - 1 - y ) );
    return image;
}

} // namespace MR::ImageLoad
#endif
