#include "MRPng.h"
#ifndef MRIOEXTRAS_NO_PNG

#include <MRMesh/MRIOFormatsRegistry.h>
#include <MRMesh/MRStringConvert.h>

#ifdef __EMSCRIPTEN__
#include <png.h>
#else
#include <libpng16/png.h>
#endif

#include <csetjmp>
#include <fstream>

namespace
{

// libpng calls it on an error, and it must not return (by default libpng aborts the program if nobody called setjmp);
// the control returns to the last setjmp( png_jmpbuf( pngPtr ) )
[[noreturn]] void onPngError( png_structp pngPtr, png_const_charp msg )
{
    if ( auto error = ( std::string* )png_get_error_ptr( pngPtr ) )
        *error = msg;
    png_longjmp( pngPtr, 1 );
}

struct ReadPng
{
    ReadPng( std::istream& in )
    {
        pngPtr = png_create_read_struct( PNG_LIBPNG_VER_STRING, &error, onPngError, NULL );
        if ( !pngPtr )
            return;
        infoPtr = png_create_info_struct( pngPtr );

        png_set_read_fn( pngPtr, ( png_voidp )&in, userReadData );
    }

    ~ReadPng()
    {
        if ( pngPtr )
            png_destroy_read_struct( &pngPtr, &infoPtr, NULL );
    }

    static void userReadData( png_structp pngPtr, png_bytep data, png_size_t length )
    {
        png_voidp a = png_get_io_ptr( pngPtr );
        if ( !( ( std::istream* )a )->read( ( char* )data, length ) )
            png_error( pngPtr, "Unexpected end of data" );
    }

    std::string error;
    png_structp pngPtr{ nullptr };
    png_infop infoPtr{ nullptr };
    png_colorp palette{ nullptr };
    int paletteSize{ 0 };
    png_bytep alphaPalette{ nullptr };
    int alphaPaletteSize{ 0 };
};

struct WritePng
{
    WritePng()
    {
        pngPtr = png_create_write_struct( PNG_LIBPNG_VER_STRING, &error, onPngError, NULL );
        if ( !pngPtr )
            return;
        infoPtr = png_create_info_struct( pngPtr );
    }
    ~WritePng()
    {
        if ( pngPtr )
            png_destroy_write_struct( &pngPtr, &infoPtr );
    }

    std::string error;
    png_structp pngPtr{ nullptr };
    png_infop infoPtr{ nullptr };
};

static void write_to_png( png_structp png_ptr, png_bytep data, png_size_t length )
{
    std::ostream* stream = ( std::ostream* )png_get_io_ptr( png_ptr );
    stream->write( ( char* )data, length );
}

static void flush_png( png_structp png_ptr )
{
    std::ostream* stream = ( std::ostream* )png_get_io_ptr( png_ptr );
    stream->flush();
}

#ifdef _MSC_VER
#pragma warning( push )
#pragma warning( disable: 4611 ) // interaction between '_setjmp' and C++ object destruction is non-portable
#endif

// The functions below return false if libpng reported an error. It does it by longjmp,
// which skips destructors, so no object with a destructor is created in these functions.

bool readInfo( png_structp pngPtr, png_infop infoPtr )
{
    if ( setjmp( png_jmpbuf( pngPtr ) ) )
        return false;
    png_read_info( pngPtr, infoPtr );
    return true;
}

bool readImage( png_structp pngPtr, png_bytepp rows )
{
    if ( setjmp( png_jmpbuf( pngPtr ) ) )
        return false;
    png_read_image( pngPtr, rows );
    png_read_end( pngPtr, NULL );
    return true;
}

// writes 8-bit RGBA image
bool writeImage( png_structp pngPtr, png_infop infoPtr, int width, int height, png_bytepp rows )
{
    if ( setjmp( png_jmpbuf( pngPtr ) ) )
        return false;
    png_set_IHDR(
        pngPtr,
        infoPtr,
        width, height,
        8,
        PNG_COLOR_TYPE_RGBA,
        PNG_INTERLACE_NONE,
        PNG_COMPRESSION_TYPE_DEFAULT,
        PNG_FILTER_TYPE_DEFAULT
    );
    png_write_info( pngPtr, infoPtr );
    png_write_image( pngPtr, rows );
    png_write_end( pngPtr, NULL );
    return true;
}

#ifdef _MSC_VER
#pragma warning( pop )
#endif

} // namespace

namespace MR
{

namespace ImageLoad
{

Expected<Image> fromPng( const std::filesystem::path& path )
{
    std::ifstream in( path, std::ios::binary );
    if ( !in )
        return unexpected( "Cannot open file " + utf8string( path ) );

    return addFileNameInError( fromPng( in ), path );
}

Expected<MR::Image> fromPng( std::istream& in )
{
    ReadPng png( in );

    if ( !png.pngPtr )
        return unexpected( std::string( "Cannot read png" ) );

    if ( !png.infoPtr )
        return unexpected( std::string( "Cannot create png info" ) );

    Image result;

    char sign[8];
    if ( !in.read( sign, 8 ) )
        return unexpected( "Cannot read png signature" );
    png_set_sig_bytes( png.pngPtr, 8 ); // the signature is already consumed, so non-seekable streams work too

    if ( png_sig_cmp( ( png_const_bytep )sign, 0, 8 ) != 0 )
        return unexpected( "Invalid png signature" );

    unsigned w{ 0 }, h{ 0 };
    int depth{ 0 }; // 8
    int colorType{ 0 }; // PNG_COLOR_TYPE_RGBA
    int interlace{ 0 }; // PNG_INTERLACE_NONE
    int compression{ 0 }; // PNG_COMPRESSION_TYPE_DEFAULT
    int filter{ 0 }; // PNG_FILTER_TYPE_DEFAULT
    // Read info
    if ( !readInfo( png.pngPtr, png.infoPtr ) )
        return unexpected( "Cannot read png: " + png.error );
    png_get_IHDR(
        png.pngPtr,
        png.infoPtr,
        &w, &h,
        &depth,
        &colorType,
        &interlace,
        &compression,
        &filter
    );

    if ( depth != 8 )
        return unexpected( std::string( "Unsupported png depth: " ) + std::to_string( depth ) );

    result.resolution = Vector2i{ int( w ),int( h ) };
    result.pixels.resize( result.resolution.x * result.resolution.y );

    std::vector<unsigned char*> ptrs( result.resolution.y );
    if ( colorType == PNG_COLOR_TYPE_GRAY )
    {
        std::vector<unsigned char> rawPixels( result.resolution.x * result.resolution.y );
        for ( int i = 0; i < result.resolution.y; ++i )
            ptrs[result.resolution.y - i - 1] = rawPixels.data() + result.resolution.x * i;
        if ( !readImage( png.pngPtr, ptrs.data() ) )
            return unexpected( "Cannot read png: " + png.error );
        for ( size_t i = 0; i < result.pixels.size(); ++i )
        {
            auto v = rawPixels[i];
            result.pixels[i] = Color( v, v, v );
        }
    }
    else if ( colorType == PNG_COLOR_TYPE_RGBA )
    {
        for ( int i = 0; i < result.resolution.y; ++i )
            ptrs[result.resolution.y - i - 1] = ( unsigned char* )( result.pixels.data() + result.resolution.x * i );
        if ( !readImage( png.pngPtr, ptrs.data() ) )
            return unexpected( "Cannot read png: " + png.error );
    }
    else if ( colorType == PNG_COLOR_TYPE_RGB )
    {
        std::vector<Vector3<unsigned char>> rawPixels( result.resolution.x * result.resolution.y );
        for ( int i = 0; i < result.resolution.y; ++i )
            ptrs[result.resolution.y - i - 1] = ( unsigned char* )( rawPixels.data() + result.resolution.x * i );
        if ( !readImage( png.pngPtr, ptrs.data() ) )
            return unexpected( "Cannot read png: " + png.error );
        for ( size_t i = 0; i < result.pixels.size(); ++i )
            result.pixels[i] = Color( rawPixels[i] );
    }
    else if ( colorType == PNG_COLOR_TYPE_PALETTE )
    {
        png_get_PLTE( png.pngPtr, png.infoPtr, &png.palette, &png.paletteSize );
        png_get_tRNS( png.pngPtr, png.infoPtr, &png.alphaPalette, &png.alphaPaletteSize, nullptr );

        std::vector<Color> palette( png.paletteSize );
        for ( int i = 0; i < png.paletteSize; ++i )
        {
            palette[i] = Color( png.palette[i].red, png.palette[i].green, png.palette[i].blue );
            if ( png.alphaPalette && i < png.alphaPaletteSize )
                palette[i].a = png.alphaPalette[i];
        }

        std::vector<unsigned char> rawPixels( result.resolution.x * result.resolution.y );
        for ( int i = 0; i < result.resolution.y; ++i )
            ptrs[result.resolution.y - i - 1] = ( unsigned char* )( rawPixels.data() + result.resolution.x * i );

        if ( !readImage( png.pngPtr, ptrs.data() ) )
            return unexpected( "Cannot read png: " + png.error );
        for ( int i = 0; i < result.resolution.y; ++i )
            for ( int j = 0; j < result.resolution.x; ++j )
            {
                result.pixels[i * result.resolution.x + j] = palette[rawPixels[i * result.resolution.x + j]];
            }
    }
    else
        return unexpected( "Unsupported png color type" );

    return result;
}

MR_ADD_IMAGE_LOADER_WITH_PRIORITY( IOFilter( "Portable Network Graphics (.png)", "*.png" ), fromPng, -2 )

} // namespace ImageLoad

namespace ImageSave
{

Expected<void> toPng( const Image& image, const std::filesystem::path& file )
{
    std::ofstream fp( file, std::ios::binary );
    if ( !fp )
        return unexpected( std::string( "Cannot open file for writing " ) + utf8string( file ) );

    return toPng( image, fp );
}

Expected<void> toPng( const Image& image, std::ostream& os )
{
    WritePng png;
    if ( !png.pngPtr )
        return unexpected( "Cannot create png" );

    if ( !png.infoPtr )
        return unexpected( "Cannot create png info" );

    png_set_write_fn( png.pngPtr, &os, write_to_png, flush_png );

    std::vector<unsigned char*> ptrs( image.resolution.y );
    for ( int i = 0; i < image.resolution.y; ++i )
        ptrs[image.resolution.y - i - 1] = ( unsigned char* )( image.pixels.data() + image.resolution.x * i );

    if ( !writeImage( png.pngPtr, png.infoPtr, image.resolution.x, image.resolution.y, ptrs.data() ) )
        return unexpected( "Cannot write png: " + png.error );
    return {};
}

MR_ADD_IMAGE_SAVER_WITH_PRIORITY( IOFilter( "Portable Network Graphics (.png)", "*.png" ), toPng, -2 )

} // namespace ImageSave

} // namespace MR
#endif