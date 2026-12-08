#include "MRRibbonIcons.h"
#include "MRImGuiImage.h"
#include "MRViewer.h"
#include "MRMesh/MRImageLoad.h"
#include "MRMesh/MRParallelFor.h"
#include "MRMesh/MRStringConvert.h"
#include "MRMesh/MRSystem.h"
#include "MRMesh/MRSystemPath.h"
#include "MRMesh/MRDirectory.h"
#include "MRMesh/MRString.h"
#include "MRMesh/MRTimer.h"
#include "MRMesh/MRZip.h"
#include "MRPch/MRSpdlog.h"

#include "MRIOExtras/MRPng.h"
#include "MRIOExtras/MRSvg.h"

#include <fstream>

#if !defined( MRIOEXTRAS_NO_XML ) && !defined( MRIOEXTRAS_NO_FREETYPE )
#define MR_SVG_ICONS
#endif

namespace MR
{

namespace
{

// std::istream over a buffer in memory
struct MemoryStreamBuf : std::streambuf
{
    MemoryStreamBuf( std::vector<char>& data ) { setg( data.data(), data.data(), data.data() + data.size() ); }
};

// lower-case extension of an icon file: ".png" or ".svg" for the files to load
std::string iconExtension( const std::filesystem::path& file )
{
    auto ext = utf8string( file.extension() );
    for ( auto& c : ext )
        c = ( char )tolower( c );
#ifndef MR_SVG_ICONS
    if ( ext == ".svg" )
    {
        static bool warned = false;
        if ( !std::exchange( warned, true ) )
            spdlog::warn( "SVG icons are skipped: this build cannot rasterize SVG" );
        return {};
    }
#endif
    return ext;
}

} // anonymous namespace

void RibbonIcons::load()
{
    MR_TIMER;
    auto& instance = instance_();
    instance.load_( IconType::RibbonItemIcon );
    instance.load_( IconType::ObjectTypeIcon );
    instance.load_( IconType::IndependentIcons );
    // without icons.zip, IconType::Logos is loaded lazily on first request
}

void RibbonIcons::free()
{
    auto& instance = instance_();
    for ( auto& curData : instance.data_ )
    {
        curData.map.clear();
        curData.loaded = false;
    }
    instance.zipTried_ = false;
}

const ImGuiImage* RibbonIcons::findByName( const std::string& name, float width, 
                                           ColorType colorType, IconType iconType )
{
    auto& instance = instance_();
    auto& data = instance.data_[size_t(iconType)];
    if ( !data.loaded )
        instance.load_( iconType );
    auto iconsIt = data.map.find( name );
    if ( iconsIt == data.map.end() )
        return nullptr;
    const auto* png = instance.findRequiredSize_( iconsIt->second.png, width, colorType, iconType );
#ifdef MR_SVG_ICONS
    // an SVG drawing rasterized at the rounded width is preferred over upscaling a PNG
    const int px = int( std::lround( width ) );
    if ( png && png->getImageWidth() >= px && png->getImageWidth() <= 1.05f * px )
        return png;
    if ( const auto* svg = instance.findSvg_( iconsIt->second, name, px, colorType, iconType ) )
        return svg;
#endif
    return png;
}

RibbonIcons::RibbonIcons()
{
    data_[size_t( IconType::RibbonItemIcon )] = {
        SystemPath::getResourcesDirectory() / "resource" / "icons",
        std::make_pair( Sizes::X0_5, Sizes::X3 ),
        IconTypeData::AvailableColor::White | IconTypeData::AvailableColor::Colored,
    };

    data_[size_t( IconType::ObjectTypeIcon )] = {
        SystemPath::getResourcesDirectory() / "resource" / "object_icons",
        std::make_pair( Sizes::X1, Sizes::X3 ),
        IconTypeData::AvailableColor::White,
    };

    data_[size_t( IconType::IndependentIcons )] = {
        SystemPath::getResourcesDirectory() / "resource" / "independent_icons",
        std::make_pair( Sizes::X1, Sizes::X3 ),
        IconTypeData::AvailableColor::White,
    };

    data_[size_t( IconType::Logos )] = {
        SystemPath::getResourcesDirectory() / "resource" / "logos",
        std::make_pair( Sizes::X1, Sizes::X3 ),
        IconTypeData::AvailableColor::Colored,
    };
}

RibbonIcons& RibbonIcons::instance_()
{
    static RibbonIcons instance;

    return instance;
}

const char* RibbonIcons::sizeSubFolder_( Sizes sz )
{
    constexpr std::array<const char*, size_t( Sizes::Count )> folders =
    {
        "X0_5",
        "X0_75",
        "X1",
        "X3"
    };
    return folders[int( sz )];
}

const ImGuiImage* RibbonIcons::findRequiredSize_( const SizedIcons& icons, float width, ColorType colorType, IconType iconType ) const
{
    const auto& curData = data_[size_t( iconType )];

    int maxSize = -1;
    const ImGuiImage* maxIcon{ nullptr };
    for ( int i = int( curData.minMaxSizes.first ); i <= int( curData.minMaxSizes.second ); ++i )
    {
        const auto& icon = colorType == ColorType::White ? icons[i].white : icons[i].colored;
        if ( !icon )
            continue;
        if ( i > maxSize )
        {
            maxSize = i;
            maxIcon = icon.get();
        }
        float rate = float( icon->getImageWidth() ) / width;
        if ( rate > 0.95f ) // 5% upscaling is OK
            return maxIcon;
    }
    return maxIcon;
}

#ifdef MR_SVG_ICONS
const ImGuiImage* RibbonIcons::findSvg_( IconSet& icons, const std::string& name, int px, ColorType colorType, IconType iconType )
{
    // the drawing with the largest design size not bigger than the width, else the smallest one;
    // only ribbon item icons have drawings, other types have different pixel sizes of the size folders
    constexpr std::array<int, size_t( Sizes::Count )> designSizes = { 16, 24, 32, 96 };
    int sz = -1;
    for ( int i = 0; i < int( Sizes::Count ); ++i )
        if ( !icons.svg[i].empty() && ( sz < 0 || designSizes[i] <= px ) )
            sz = i;
    if ( sz < 0 )
        return nullptr;

    auto [it, inserted] = icons.svgRasters.try_emplace( px );
    if ( inserted )
    {
        const auto& svg = icons.svg[sz];
        if ( auto image = ImageLoad::fromSvg( svg.data(), svg.size(), { px, px } ) )
        {
            auto textures = makeTextures_( data_[size_t( iconType )], sz, std::move( *image ) );
            // rasters are drawn at fractional widths too
            textures.colored.filter = textures.white.filter = FilterType::Linear;
            it->second = makeIcons_( std::move( textures ) );
        }
        else
            spdlog::warn( "Cannot rasterize icon {} at {} pixels: {}", name, px, image.error() );
    }
    return ( colorType == ColorType::White ? it->second.white : it->second.colored ).get();
}
#endif

RibbonIcons::Textures RibbonIcons::makeTextures_( const IconTypeData& data, int sz, Image&& image )
{
    MeshTexture texture{ std::move( image ) };
    if ( sz != int( Sizes::X0_5 ) )
        texture.filter = FilterType::Linear;

    Textures res;
    if ( bool( data.availableColor & IconTypeData::AvailableColor::Colored ) )
        res.colored = texture;
    if ( bool( data.availableColor & IconTypeData::AvailableColor::White ) )
    {
        for ( auto& pixel : texture.pixels )
        {
            auto alpha = pixel.a;
            pixel = Color::white();
            pixel.a = alpha;
        }
        res.white = std::move( texture );
    }
    return res;
}

RibbonIcons::Icons RibbonIcons::makeIcons_( Textures&& textures )
{
    Icons icons;
    if ( !textures.colored.pixels.empty() )
    {
        icons.colored = std::make_unique<ImGuiImage>();
        icons.colored->update( textures.colored );
    }
    if ( !textures.white.pixels.empty() )
    {
        icons.white = std::make_unique<ImGuiImage>();
        icons.white->update( textures.white );
    }
    return icons;
}

bool RibbonIcons::loadZips_()
{
    const auto resourceDir = SystemPath::getResourcesDirectory() / "resource";
    std::error_code ec;
    std::vector<std::filesystem::path> zipPaths;
    for ( auto entry : Directory{ resourceDir, ec } )
    {
        const auto name = utf8string( entry.path().filename() );
        if ( entry.is_regular_file( ec ) && name.starts_with( "icons" ) && name.ends_with( ".zip" ) )
            zipPaths.push_back( entry.path() );
    }
    if ( zipPaths.empty() )
        return false;
    MR_TIMER;

    struct ZipIcon
    {
        IconTypeData* data = nullptr;
        int sz = 0;
        std::string name;
        std::vector<char> png;
        Textures textures;
    };
    std::vector<ZipIcon> icons;
    int num = 0;
    for ( const auto& zipPath : zipPaths )
    {
        auto res = decompressZip( zipPath, [&] ( const std::string& path, std::vector<char>&& content ) -> Expected<void>
        {
            // path is "<icon type folder>/<size folder>/<name>.png" or ".svg"
            const auto parts = split( path, "/" );
            if ( parts.size() != 3 )
                return {};
            const auto ext = iconExtension( parts[2] );
            if ( ext != ".png" && ext != ".svg" )
                return {};
            for ( auto& data : data_ )
            {
                if ( utf8string( data.pathDirectory.filename() ) != parts[0] )
                    continue;
                for ( int sz = int( data.minMaxSizes.first ); sz <= int( data.minMaxSizes.second ); ++sz )
                {
                    if ( parts[1] != sizeSubFolder_( Sizes( sz ) ) )
                        continue;
                    auto name = utf8string( std::filesystem::path( parts[2] ).stem() );
                    if ( ext == ".png" )
                        icons.push_back( { &data, sz, std::move( name ), std::move( content ) } );
                    else if ( &data == &data_[size_t( IconType::RibbonItemIcon )] )
                    {
                        // rasterized on first request of each width
                        data.map[name].svg[sz] = std::move( content );
                        ++num;
                    }
                }
                break;
            }
            return {};
        } );
        if ( !res )
            spdlog::error( "Cannot load icons from {}: {}", utf8string( zipPath ), res.error() );
    }

    // PNG decoding takes most of the time, so it is parallel; only the GPU textures are created on this thread
    ParallelFor( icons, [&] ( size_t i )
    {
        auto& icon = icons[i];
        MemoryStreamBuf buf( icon.png );
        std::istream in( &buf );
        if ( auto image = ImageLoad::fromPng( in ) )
            icon.textures = makeTextures_( *icon.data, icon.sz, std::move( *image ) );
    } );
    for ( auto& icon : icons )
    {
        if ( icon.textures.colored.pixels.empty() && icon.textures.white.pixels.empty() )
            continue;
        icon.data->map[icon.name].png[icon.sz] = makeIcons_( std::move( icon.textures ) );
        ++num;
    }
    spdlog::info( "Loaded {} icons from {} icons*.zip in {}", num, zipPaths.size(), utf8string( resourceDir ) );
    for ( auto& data : data_ )
        data.loaded = true;
    return true;
}

void RibbonIcons::load_( IconType type )
{
    size_t num = static_cast< size_t >( type );
    auto& currentData = data_[num];
    if ( currentData.loaded )
        return;
    if ( !zipTried_ )
    {
        zipTried_ = true;
        if ( loadZips_() )
            return;
    }
    currentData.loaded = true;

    std::filesystem::path path = currentData.pathDirectory;
    int minSize = static_cast< int >( currentData.minMaxSizes.first );
    int maxSize = static_cast< int >( currentData.minMaxSizes.second );

    std::error_code ec;
    if ( !std::filesystem::is_directory( path, ec ) )
    {
        // an application may have no icons of this type at all, e.g. the viewer started from the Python package
        spdlog::warn( "no icons directory {}", utf8string( path ) );
        return;
    }

    for ( int sz = minSize; sz <= maxSize; ++sz )
    {
        auto dirPath = path / sizeSubFolder_( Sizes( sz ) );

        if ( !std::filesystem::is_directory( dirPath, ec ) )
        {
            spdlog::error( "icons path {} is not directory", utf8string( dirPath ) );
            continue;
        }

        for ( auto entry : Directory{ dirPath, ec } )
        {
            if ( !entry.is_regular_file( ec ) )
                continue;
            const auto ext = iconExtension( entry.path() );
            const auto name = utf8string( entry.path().stem() );
            if ( ext == ".svg" && type == IconType::RibbonItemIcon )
            {
                std::ifstream in( entry.path(), std::ifstream::binary );
                currentData.map[name].svg[sz].assign( std::istreambuf_iterator<char>( in ), {} );
            }
            else if ( ext == ".png" )
            {
                if ( auto image = ImageLoad::fromPng( entry.path() ) )
                    currentData.map[name].png[sz] = makeIcons_( makeTextures_( currentData, sz, std::move( *image ) ) );
            }
        }
    }
}

}
