#include <MRIOExtras/MRSvg.h>
#ifndef MRIOEXTRAS_NO_XML
#include <MRMesh/MRPolyline.h>
#include <MRMesh/MRUniqueTemporaryFolder.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <fstream>

namespace MR
{

// a file with symbols outside of any single code page in its name must be opened on Windows as well
TEST( MRIOExtras, SvgUnicodeFileName )
{
    UniqueTemporaryFolder folder;
    ASSERT_TRUE( bool( folder ) );
    const auto path = folder / std::filesystem::path( u8"\u0442\u0435\u0441\u0442 \u6587\u4ef6 \u00e9.svg" );
    std::ofstream( path, std::ofstream::binary )
        << R"(<svg xmlns="http://www.w3.org/2000/svg"><line x1="0" y1="0" x2="10" y2="5"/></svg>)";

    const auto loaded = LinesLoad::fromSvg( path );
    ASSERT_TRUE( loaded ) << loaded.error();
    EXPECT_EQ( loaded->topology.numValidVerts(), 2 );

    const auto absent = LinesLoad::fromSvg( folder / "absent.svg" );
    ASSERT_FALSE( absent );
    EXPECT_TRUE( absent.error().starts_with( "Cannot open file for reading" ) ) << absent.error();
}

// the radius of this arc is almost exactly half of its chord
TEST( MRIOExtras, SvgSemicircleArc )
{
    const std::string svg = R"(<svg viewBox="0 0 8 8"><path d="M2.37 3.29 A2.6 2.6 0 0 1 6.5 6.46"/></svg>)";
    const auto loaded = LinesLoad::fromSvg( svg.data(), svg.size() );
    ASSERT_TRUE( loaded ) << loaded.error();
    EXPECT_EQ( loaded->topology.numValidVerts(), 33 );
    for ( const auto& p : loaded->points )
        EXPECT_TRUE( std::isfinite( p.x ) && std::isfinite( p.y ) );
    const auto image = ImageLoad::fromSvg( svg.data(), svg.size(), { 8, 8 } );
    EXPECT_TRUE( image ) << image.error();
}

// an arc with identical endpoints is omitted, and an arc with a zero radius is a straight line
TEST( MRIOExtras, SvgDegenerateArcs )
{
    for ( const std::string d : { "M1 1 A1 1 0 0 1 1 1", "M0 0 A0 1 0 0 1 2 0" } )
    {
        const auto svg = R"(<svg viewBox="0 0 2 2"><path stroke="black" d=")" + d + R"("/></svg>)";
        const auto loaded = LinesLoad::fromSvg( svg.data(), svg.size() );
        ASSERT_TRUE( loaded ) << loaded.error();
        for ( const auto& p : loaded->points )
            EXPECT_TRUE( std::isfinite( p.x ) && std::isfinite( p.y ) ) << d;
        const auto image = ImageLoad::fromSvg( svg.data(), svg.size(), { 2, 2 } );
        EXPECT_TRUE( image ) << image.error();
    }
}

// arc flags are single characters, so they need no separators
TEST( MRIOExtras, SvgArcFlags )
{
    const std::string compact = R"(<svg viewBox="0 0 24 24"><path d="M9 12l2 2 4-4m6 2a9 9 0 11-18 0 9 9 0 0118 0z"/></svg>)";
    const std::string spaced = R"(<svg viewBox="0 0 24 24"><path d="M9 12l2 2 4-4m6 2a9 9 0 1 1-18 0 9 9 0 0,1 18 0z"/></svg>)";
    const auto loaded = LinesLoad::fromSvg( compact.data(), compact.size() );
    ASSERT_TRUE( loaded ) << loaded.error();
    const auto expected = LinesLoad::fromSvg( spaced.data(), spaced.size() );
    ASSERT_TRUE( expected ) << expected.error();
    EXPECT_EQ( loaded->topology.numValidVerts(), 68 );
    EXPECT_TRUE( loaded->points == expected->points );
    const auto image = ImageLoad::fromSvg( compact.data(), compact.size(), { 24, 24 } );
    EXPECT_TRUE( image ) << image.error();
}

// shapes without their geometry attributes are empty
TEST( MRIOExtras, SvgMissingAttributes )
{
    const std::string svg = R"(<svg viewBox="0 0 1 1"><path/><path d=""/><path d=" "/><polygon/><polyline/></svg>)";
    const auto loaded = LinesLoad::fromSvg( svg.data(), svg.size() );
    ASSERT_TRUE( loaded ) << loaded.error();
    EXPECT_EQ( loaded->topology.numValidVerts(), 0 );
    const auto image = ImageLoad::fromSvg( svg.data(), svg.size(), { 1, 1 } );
    ASSERT_TRUE( image ) << image.error();
    EXPECT_EQ( ( *image )[Vector2i( 0, 0 )], Color::transparent() );
}

TEST( MRIOExtras, SvgRasterize )
{
    // red top-left quadrant, and blue horizontal line 1 wide at y = 3
    const std::string svg = R"svg(<svg viewBox="0 0 4 4" fill="none" xmlns="http://www.w3.org/2000/svg">
<rect width="2" height="2" fill="#000" style="stroke-width: 0; fill: #f00"/>
<g transform="translate(0 1)"><line x1="0" y1="2" x2="4" y2="2" stroke="rgb(0, 0, 255)"/></g>
</svg>)svg";
    const auto image = ImageLoad::fromSvg( svg.data(), svg.size(), { 8, 8 } );
    ASSERT_TRUE( image ) << image.error();
    ASSERT_EQ( image->resolution, Vector2i( 8, 8 ) );
    // image rows go from bottom to top
    EXPECT_EQ( ( *image )[Vector2i( 1, 6 )], Color( 255, 0, 0 ) );
    EXPECT_EQ( ( *image )[Vector2i( 6, 6 )], Color::transparent() );
    EXPECT_EQ( ( *image )[Vector2i( 5, 3 )], Color::transparent() );
    EXPECT_EQ( ( *image )[Vector2i( 5, 2 )], Color( 0, 0, 255 ) );
    EXPECT_EQ( ( *image )[Vector2i( 5, 1 )], Color( 0, 0, 255 ) );
    EXPECT_EQ( ( *image )[Vector2i( 5, 0 )], Color::transparent() );
}

TEST( MRIOExtras, SvgRasterizeFillRuleOpacity )
{
    const auto ring = [] ( const std::string& rule )
    {
        const auto svg = R"(<svg width="4px" height="4px"><path fill-rule=")" + rule + R"(" d="M0 0H4V4H0Z M1 1H3V3H1Z"/></svg>)";
        return ImageLoad::fromSvg( svg.data(), svg.size(), { 4, 4 } );
    };
    const auto evenOdd = ring( "evenodd" );
    ASSERT_TRUE( evenOdd ) << evenOdd.error();
    EXPECT_EQ( ( *evenOdd )[Vector2i( 0, 0 )], Color::black() );
    EXPECT_EQ( ( *evenOdd )[Vector2i( 1, 1 )], Color::transparent() );
    const auto nonZero = ring( "nonzero" );
    ASSERT_TRUE( nonZero ) << nonZero.error();
    EXPECT_EQ( ( *nonZero )[Vector2i( 1, 1 )], Color::black() );

    // group opacity applies to the group as a whole, so the overlap of its rectangles is not darker
    const std::string group = R"(<svg viewBox="0 0 2 1"><g opacity="0.5"><rect width="2" height="1" fill="white"/><rect width="1" height="1" fill="white"/></g></svg>)";
    const auto image = ImageLoad::fromSvg( group.data(), group.size(), { 2, 1 } );
    ASSERT_TRUE( image ) << image.error();
    EXPECT_EQ( ( *image )[Vector2i( 0, 0 )], Color( 255, 255, 255, 128 ) );
    EXPECT_EQ( ( *image )[Vector2i( 1, 0 )], Color( 255, 255, 255, 128 ) );

    const std::string gradient = R"svg(<svg viewBox="0 0 1 1"><rect width="1" height="1" fill="url(#g)"/></svg>)svg";
    const auto unsupported = ImageLoad::fromSvg( gradient.data(), gradient.size(), { 1, 1 } );
    ASSERT_FALSE( unsupported );
    EXPECT_TRUE( unsupported.error().starts_with( "Unsupported paint" ) ) << unsupported.error();

    // use in defs is not drawn by itself
    const std::string useInDefs = R"(<svg viewBox="0 0 1 1"><defs><use href="#a"/></defs></svg>)";
    EXPECT_TRUE( ImageLoad::fromSvg( useInDefs.data(), useInDefs.size(), { 1, 1 } ) );
    const std::string use = R"(<svg viewBox="0 0 1 1"><g><use href="#a"/></g></svg>)";
    const auto unsupportedUse = ImageLoad::fromSvg( use.data(), use.size(), { 1, 1 } );
    ASSERT_FALSE( unsupportedUse );
    EXPECT_EQ( unsupportedUse.error(), "Unsupported SVG element use" );
}

// a zero-length subpath draws only its caps, which are nothing for butt caps
TEST( MRIOExtras, SvgRasterizeDot )
{
    const auto dot = [] ( const std::string& cap )
    {
        const auto svg = R"(<svg viewBox="0 0 8 8"><path d="M4 4h0" stroke="black" stroke-width="5" stroke-linecap=")" + cap + R"("/></svg>)";
        return ImageLoad::fromSvg( svg.data(), svg.size(), { 8, 8 } );
    };
    const auto round = dot( "round" );
    ASSERT_TRUE( round ) << round.error();
    EXPECT_EQ( ( *round )[Vector2i( 3, 3 )], Color::black() );
    EXPECT_EQ( ( *round )[Vector2i( 0, 0 )], Color::transparent() );
    const auto square = dot( "square" );
    ASSERT_TRUE( square ) << square.error();
    EXPECT_EQ( ( *square )[Vector2i( 2, 2 )], Color::black() );
    const auto butt = dot( "butt" );
    ASSERT_TRUE( butt ) << butt.error();
    EXPECT_EQ( std::count( butt->pixels.begin(), butt->pixels.end(), Color::transparent() ), 64 );
}

// a stroked circle is closed, so it has a join and no notch between two caps at its seam on the right
TEST( MRIOExtras, SvgRasterizeCircleSeam )
{
    const std::string svg = R"(<svg viewBox="-32 -32 64 64"><circle cy="0.5" r="16" fill="none" stroke="black" stroke-width="24"/></svg>)";
    const auto image = ImageLoad::fromSvg( svg.data(), svg.size(), { 64, 64 } );
    ASSERT_TRUE( image ) << image.error();
    // 8 pixels outward from the seam, and from the opposite point
    EXPECT_EQ( ( *image )[Vector2i( 56, 31 )], ( *image )[Vector2i( 7, 31 )] );
    EXPECT_EQ( ( *image )[Vector2i( 7, 31 )], Color::black() );
}

// elements and attributes that would be drawn wrong give errors
TEST( MRIOExtras, SvgRasterizeUnsupported )
{
    const auto rasterize = [] ( const std::string& shapes )
    {
        const auto svg = R"(<svg viewBox="0 0 2 1">)" + shapes + "</svg>";
        return ImageLoad::fromSvg( svg.data(), svg.size(), { 2, 1 } );
    };
    const std::pair<std::string, std::string> errors[] = {
        { "<g><svg/></g>", "Unsupported SVG element svg" },
        { "<switch/>", "Unsupported SVG element switch" },
        { "<defs><style>rect { fill: red }</style></defs>", "Unsupported SVG element style" },
        { R"svg(<rect width="1" height="1" mask="url(#m)"/>)svg", "Unsupported SVG attribute mask" },
        { R"svg(<g style="filter: url(#f)"/>)svg", "Unsupported SVG attribute filter" },
        { R"(<g stroke-dasharray="1 1"/>)", "Unsupported SVG attribute stroke-dasharray" },
    };
    for ( const auto& [shapes, error] : errors )
    {
        const auto image = rasterize( shapes );
        ASSERT_FALSE( image ) << shapes;
        EXPECT_EQ( image.error(), error );
    }

    // a is a group, currentColor is black, hidden elements are not drawn even if they are unsupported
    const auto image = rasterize( R"(<a><rect width="1" height="1" fill="currentColor" style="stroke-dasharray: none; mask: none"/></a>)"
        R"(<rect x="1" width="1" height="1" display="none"/><g style="display: none"><text/></g><use display="none"/>)" );
    ASSERT_TRUE( image ) << image.error();
    EXPECT_EQ( ( *image )[Vector2i( 0, 0 )], Color::black() );
    EXPECT_EQ( ( *image )[Vector2i( 1, 0 )], Color::transparent() );
}

} // namespace MR
#endif
