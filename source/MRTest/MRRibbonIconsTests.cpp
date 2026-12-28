#include <MRViewer/MRRibbonIcons.h>
#include <MRViewer/MRImGuiImage.h>
#include <MRIOExtras/MRPng.h>
#include <MRIOExtras/MRSvg.h>
#include <MRMesh/MRImage.h>
#include <MRMesh/MRSystemPath.h>
#include <MRMesh/MRUniqueTemporaryFolder.h>
#include <MRMesh/MRZip.h>
#include <gtest/gtest.h>

#include <fstream>

namespace MR
{

// the icon folders are looked for in the resources directory at the time of loading
TEST( MRViewer, RibbonIconsFromFolders )
{
    UniqueTemporaryFolder tmp;
    ASSERT_TRUE( bool( tmp ) );

    const Image image{ .pixels = std::vector<Color>( 4, Color::red() ), .resolution = { 2, 2 } };
    const auto iconsDir = tmp / "resource" / "icons";
    std::error_code ec;
    for ( const char* size : { "X0_5", "X0_75", "X1", "X3" } )
        std::filesystem::create_directories( iconsDir / size, ec );
    ASSERT_TRUE( ImageSave::toPng( image, iconsDir / "X1" / "Tool.png" ).has_value() );

    RibbonIcons::free(); // the icons are created before the resources directory changes
    const auto oldResourcesDir = SystemPath::getResourcesDirectory();
    SystemPath::overrideDirectory( SystemPath::Directory::Resources, tmp );
    EXPECT_TRUE( RibbonIcons::findByName( "Tool", 32, RibbonIcons::ColorType::White, RibbonIcons::IconType::RibbonItemIcon ) );
    RibbonIcons::free();
    SystemPath::overrideDirectory( SystemPath::Directory::Resources, oldResourcesDir );
}

// resource/icons*.zip (one per library) replace the per-type icon folders
TEST( MRViewer, RibbonIconsFromZip )
{
    UniqueTemporaryFolder tmp;
    ASSERT_TRUE( bool( tmp ) );

    const Image image{ .pixels = std::vector<Color>( 4, Color::red() ), .resolution = { 2, 2 } };
    const auto resourcesDir = tmp / "resources";
    std::error_code ec;
    std::filesystem::create_directories( resourcesDir / "resource", ec );
    int numZips = 0;
    for ( const auto& [zipName, files] : std::initializer_list<std::pair<const char*, std::vector<const char*>>>{
        { "icons-a.zip", { "icons/X1/Tool.png", "icons/X3/Tool.png" } },
        { "icons-b.zip", { "object_icons/X1/mesh.png" } } } )
    {
        const auto iconsDir = tmp / ( "src" + std::to_string( ++numZips ) );
        for ( const char* file : files )
        {
            std::filesystem::create_directories( ( iconsDir / file ).parent_path(), ec );
            ASSERT_TRUE( ImageSave::toPng( image, iconsDir / file ).has_value() );
        }
        ASSERT_TRUE( compressZip( resourcesDir / "resource" / zipName, iconsDir ).has_value() );
    }

    const auto oldResourcesDir = SystemPath::getResourcesDirectory();
    SystemPath::overrideDirectory( SystemPath::Directory::Resources, resourcesDir );
    RibbonIcons::free();
    EXPECT_TRUE( RibbonIcons::findByName( "Tool", 32, RibbonIcons::ColorType::White, RibbonIcons::IconType::RibbonItemIcon ) );
    EXPECT_TRUE( RibbonIcons::findByName( "Tool", 32, RibbonIcons::ColorType::Colored, RibbonIcons::IconType::RibbonItemIcon ) );
    EXPECT_TRUE( RibbonIcons::findByName( "mesh", 32, RibbonIcons::ColorType::White, RibbonIcons::IconType::ObjectTypeIcon ) );
    EXPECT_FALSE( RibbonIcons::findByName( "mesh", 32, RibbonIcons::ColorType::White, RibbonIcons::IconType::RibbonItemIcon ) );
    EXPECT_FALSE( RibbonIcons::findByName( "Tool", 32, RibbonIcons::ColorType::White, RibbonIcons::IconType::ObjectTypeIcon ) );
    RibbonIcons::free();
    SystemPath::overrideDirectory( SystemPath::Directory::Resources, oldResourcesDir );
}

#if !defined( MRIOEXTRAS_NO_XML ) && !defined( MRIOEXTRAS_NO_FREETYPE )
// an SVG drawing of an icon is rasterized at the requested width, unless a PNG is up to 5% bigger
TEST( MRViewer, RibbonIconsSvg )
{
    UniqueTemporaryFolder tmp;
    ASSERT_TRUE( bool( tmp ) );
    const auto iconsDir = tmp / "src";
    std::error_code ec;
    std::filesystem::create_directories( iconsDir / "icons" / "X0_5", ec );
    std::filesystem::create_directories( iconsDir / "icons" / "X1", ec );
    std::filesystem::create_directories( iconsDir / "object_icons" / "X0_5", ec );
    // a drawing filled with the color; its folder gives the size it is made for
    const auto writeSvg = [&] ( const char* file, const char* color )
    {
        std::ofstream( iconsDir / file, std::ofstream::binary )
            << R"(<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16"><rect width="16" height="16" fill=")" << color << R"("/></svg>)";
    };
    writeSvg( "icons/X0_5/Tool.svg", "#ff0000" );
    writeSvg( "icons/X1/Tool.svg", "#0000ff" );
    writeSvg( "icons/X1/Only.svg", "#0000ff" );
    writeSvg( "object_icons/X0_5/Mesh.svg", "#0000ff" );
    std::ofstream( iconsDir / "icons/X1/Wide.svg", std::ofstream::binary ) << R"(<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 8"><rect width="32" height="8"/></svg>)";
    const Image png{ .pixels = std::vector<Color>( 32 * 32, Color::green() ), .resolution = { 32, 32 } };
    ASSERT_TRUE( ImageSave::toPng( png, iconsDir / "icons/X1/Tool.png" ).has_value() );
    const auto resourcesDir = tmp / "resources";
    std::filesystem::create_directories( resourcesDir / "resource", ec );
    ASSERT_TRUE( compressZip( resourcesDir / "resource" / "icons.zip", iconsDir ).has_value() );

    const auto oldResourcesDir = SystemPath::getResourcesDirectory();
    SystemPath::overrideDirectory( SystemPath::Directory::Resources, resourcesDir );
    RibbonIcons::free();
    // the width of the found icon and the color in its center
    const auto find = [] ( const char* name, float width, RibbonIcons::ColorType colorType = RibbonIcons::ColorType::Colored )
    {
        const auto* icon = RibbonIcons::findByName( name, width, colorType, RibbonIcons::IconType::RibbonItemIcon );
        if ( !icon )
            return std::pair( 0, Color() );
        const auto& tex = icon->getMeshTexture();
        return std::pair( icon->getImageWidth(), tex.pixels[tex.resolution.x * ( tex.resolution.y / 2 ) + tex.resolution.x / 2] );
    };
    EXPECT_EQ( find( "Tool", 32 ), std::pair( 32, Color::green() ) ); // the PNG of the exact size
    EXPECT_EQ( find( "Tool", 31 ), std::pair( 32, Color::green() ) ); // a PNG up to 5% bigger
    EXPECT_EQ( find( "Tool", 32.3f ), std::pair( 32, Color::green() ) ); // the PNG of the rounded width
    EXPECT_EQ( find( "Tool", 33 ), std::pair( 33, Color::blue() ) ); // the drawing instead of upscaling the PNG
    EXPECT_EQ( find( "Tool", 40 ), std::pair( 40, Color::blue() ) ); // the 32-pixel drawing
    EXPECT_EQ( find( "Tool", 20 ), std::pair( 20, Color::red() ) ); // the 16-pixel drawing
    EXPECT_EQ( find( "Tool", 23 ), std::pair( 23, Color::blue() ) ); // the drawing nearest by ratio, even if bigger
    EXPECT_EQ( find( "Tool", 12 ), std::pair( 12, Color::red() ) ); // the smallest drawing
    EXPECT_EQ( find( "Only", 24 ), std::pair( 24, Color::blue() ) );
    EXPECT_EQ( find( "Only", 24, RibbonIcons::ColorType::White ), std::pair( 24, Color::white() ) );
    // rasterized once per width, always with the linear filter
    const auto* raster = RibbonIcons::findByName( "Tool", 20, RibbonIcons::ColorType::White, RibbonIcons::IconType::RibbonItemIcon );
    EXPECT_EQ( raster, RibbonIcons::findByName( "Tool", 20.2f, RibbonIcons::ColorType::White, RibbonIcons::IconType::RibbonItemIcon ) );
    EXPECT_TRUE( raster && raster->getMeshTexture().filter == FilterType::Linear );
    // other icon types have drawings too, also in the size folders their PNGs do not use
    const auto* mesh = RibbonIcons::findByName( "Mesh", 20, RibbonIcons::ColorType::White, RibbonIcons::IconType::ObjectTypeIcon );
    EXPECT_TRUE( mesh && mesh->getImageWidth() == 20 );
    // a drawing that is not square keeps its aspect ratio
    const auto* wide = RibbonIcons::findByName( "Wide", 40, RibbonIcons::ColorType::White, RibbonIcons::IconType::RibbonItemIcon );
    EXPECT_TRUE( wide && wide->getImageWidth() == 40 && wide->getImageHeight() == 10 );
    RibbonIcons::free();
    SystemPath::overrideDirectory( SystemPath::Directory::Resources, oldResourcesDir );
}
#endif

} //namespace MR
