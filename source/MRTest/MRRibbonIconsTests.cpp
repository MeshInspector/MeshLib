#include <MRViewer/MRRibbonIcons.h>
#include <MRIOExtras/MRPng.h>
#include <MRMesh/MRImage.h>
#include <MRMesh/MRSystemPath.h>
#include <MRMesh/MRUniqueTemporaryFolder.h>
#include <MRMesh/MRZip.h>
#include <gtest/gtest.h>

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

} //namespace MR
