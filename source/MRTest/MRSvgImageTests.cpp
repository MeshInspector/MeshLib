#include <MRIOExtras/MRSvgImage.h>
#ifndef MRIOEXTRAS_NO_LUNASVG
#include <MRMesh/MRUniqueTemporaryFolder.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <fstream>

namespace MR
{

static Expected<Image> rasterize( const std::string& svg, const Vector2i& res )
{
    return ImageLoad::fromSvg( svg.data(), svg.size(), res );
}

// a file with symbols outside of any single code page in its name must be opened on Windows as well
TEST( MRIOExtras, SvgImageUnicodeFileName )
{
    UniqueTemporaryFolder folder;
    ASSERT_TRUE( bool( folder ) );
    const auto path = folder / std::filesystem::path( u8"тест 文件 é.svg" );
    std::ofstream( path, std::ofstream::binary ) << R"(<svg viewBox="0 0 2 1"><rect width="1" height="1"/></svg>)";

    const auto image = ImageLoad::fromSvg( path, { 2, 1 } );
    ASSERT_TRUE( image ) << image.error();
    EXPECT_EQ( ( *image )[Vector2i( 0, 0 )], Color::black() );
    EXPECT_EQ( ( *image )[Vector2i( 1, 0 )], Color::transparent() );

    const auto absent = ImageLoad::fromSvg( folder / "absent.svg", { 2, 1 } );
    ASSERT_FALSE( absent );
    EXPECT_TRUE( absent.error().starts_with( "Cannot open file for reading" ) ) << absent.error();
}

TEST( MRIOExtras, SvgImageRasterize )
{
    // red top-left quadrant, and blue horizontal line 1 wide at y = 3
    const auto image = rasterize( R"svg(<svg viewBox="0 0 4 4" fill="none" xmlns="http://www.w3.org/2000/svg">
<rect width="2" height="2" fill="#000" style="stroke-width: 0; fill: #f00"/>
<g transform="translate(0 1)"><line x1="0" y1="2" x2="4" y2="2" stroke="rgb(0, 0, 255)"/></g>
</svg>)svg", { 8, 8 } );
    ASSERT_TRUE( image ) << image.error();
    ASSERT_EQ( image->resolution, Vector2i( 8, 8 ) );
    // image rows go from bottom to top
    EXPECT_EQ( ( *image )[Vector2i( 1, 6 )], Color::red() );
    EXPECT_EQ( ( *image )[Vector2i( 6, 6 )], Color::transparent() );
    EXPECT_EQ( ( *image )[Vector2i( 5, 3 )], Color::transparent() );
    EXPECT_EQ( ( *image )[Vector2i( 5, 2 )], Color::blue() );
    EXPECT_EQ( ( *image )[Vector2i( 5, 1 )], Color::blue() );
    EXPECT_EQ( ( *image )[Vector2i( 5, 0 )], Color::transparent() );

    // the stroke width is scaled by the group transform, so the line at y = 4 is 2 pixels wide
    const auto scaled = rasterize( R"svg(<svg viewBox="0 0 8 8"><g transform="scale(2)"><path d="M0 2h4" stroke="#000"/></g></svg>)svg", { 8, 8 } );
    ASSERT_TRUE( scaled ) << scaled.error();
    for ( int y = 2; y <= 5; ++y )
        EXPECT_EQ( ( *scaled )[Vector2i( 4, y )], y == 3 || y == 4 ? Color::black() : Color::transparent() ) << y;
}

TEST( MRIOExtras, SvgImageFillRuleOpacity )
{
    const auto ring = [] ( const std::string& rule )
    {
        return rasterize( R"(<svg width="4px" height="4px"><path fill-rule=")" + rule + R"(" d="M0 0H4V4H0Z M1 1H3V3H1Z"/></svg>)", { 4, 4 } );
    };
    const auto evenOdd = ring( "evenodd" );
    ASSERT_TRUE( evenOdd ) << evenOdd.error();
    EXPECT_EQ( ( *evenOdd )[Vector2i( 0, 0 )], Color::black() );
    EXPECT_EQ( ( *evenOdd )[Vector2i( 1, 1 )], Color::transparent() );
    const auto nonZero = ring( "nonzero" );
    ASSERT_TRUE( nonZero ) << nonZero.error();
    EXPECT_EQ( ( *nonZero )[Vector2i( 1, 1 )], Color::black() );

    // group opacity applies to the group as a whole, so the overlap of its rectangles is not darker
    const auto image = rasterize( R"(<svg viewBox="0 0 2 1"><g opacity="0.5"><rect width="2" height="1" fill="white"/><rect width="1" height="1" fill="white"/></g></svg>)", { 2, 1 } );
    ASSERT_TRUE( image ) << image.error();
    EXPECT_EQ( ( *image )[Vector2i( 0, 0 )], Color( 255, 255, 255, 127 ) );
    EXPECT_EQ( ( *image )[Vector2i( 1, 0 )], Color( 255, 255, 255, 127 ) );
}

// use draws the referenced element moved by x, y and its transform, which inherits the style of use but keeps its own, also through a group or another use;
// opacity of use applies to the drawn element, the elements in defs are not drawn by themselves, and a reference to a missing element draws nothing
TEST( MRIOExtras, SvgImageUse )
{
    const auto image = rasterize( R"svg(<svg xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 7 1">)svg"
        R"svg(<defs><rect id="a" width="1" height="1"/><rect id="b" width="1" height="1" fill="#0f0"/>)svg"
        R"svg(<g id="c"><rect width="1" height="1"/></g><use id="d" href="#a" x="3"/></defs>)svg"
        R"svg(<use xlink:href="#a" fill="#f00"/><use href="#a" x="1" fill="#00f"/><use href="#b" transform="translate(2)" fill="#f00"/>)svg"
        R"svg(<use href="#c" x="3" fill="#f00"/><use href="#d" x="1" fill="#00f"/><use href="#a" x="5" opacity="0.5"/><use href="#missing"/></svg>)svg", { 7, 1 } );
    ASSERT_TRUE( image ) << image.error();
    const Color expected[] = { Color::red(), Color::blue(), Color::green(), Color::red(), Color::blue(), Color( 0, 0, 0, 127 ), Color::transparent() };
    for ( int x = 0; x < 7; ++x )
        EXPECT_EQ( ( *image )[Vector2i( x, 0 )], expected[x] ) << x;
}

// the SVG is fitted uniformly in the center of a non-square image
TEST( MRIOExtras, SvgImageAspectRatio )
{
    const std::string svg = R"(<svg viewBox="0 0 2 2"><rect width="2" height="2"/></svg>)";
    for ( const auto& res : { Vector2i( 4, 2 ), Vector2i( 2, 4 ) } )
    {
        const auto image = rasterize( svg, res );
        ASSERT_TRUE( image ) << image.error();
        // columns or rows 0 and 3 are empty
        for ( int y = 0; y < res.y; ++y )
            for ( int x = 0; x < res.x; ++x )
                EXPECT_EQ( ( *image )[Vector2i( x, y )], ( res.x > res.y ? x : y ) % 3 == 0 ? Color::transparent() : Color::black() ) << x << ' ' << y;
    }
}

// the viewBox, whose origin is not at zero as in icons with viewBox="0 -960 960 960", is fitted in the center of width and height
TEST( MRIOExtras, SvgImageViewBox )
{
    // red square at the top left of the viewBox, blue one at the bottom right
    const auto image = rasterize( R"(<svg width="3" height="1" viewBox="1 -2 4 2"><rect x="1" y="-2" width="1" height="1" fill="#f00"/>)"
        R"(<rect x="4" y="-1" width="1" height="1" fill="#00f"/></svg>)", { 12, 6 } );
    ASSERT_TRUE( image ) << image.error();
    // 2 pixels per viewBox unit, columns 0, 1, 10, 11 and rows 0, 5 are empty
    for ( int y = 0; y < 6; ++y )
        for ( int x = 0; x < 12; ++x )
            EXPECT_EQ( ( *image )[Vector2i( x, y )], x >= 2 && x < 4 && y >= 3 && y < 5 ? Color::red() : x >= 8 && x < 10 && y >= 1 && y < 3 ? Color::blue() : Color::transparent() ) << x << ' ' << y;

    // with only width or only height, the other side follows the aspect ratio of the viewBox
    for ( const std::string size : { R"(width="4")", R"(height="2")" } )
    {
        const auto filled = rasterize( "<svg " + size + R"( viewBox="0 0 2 1"><rect width="2" height="1" fill="#f00"/></svg>)", { 4, 2 } );
        ASSERT_TRUE( filled ) << filled.error();
        EXPECT_EQ( std::count( filled->pixels.begin(), filled->pixels.end(), Color::red() ), 8 ) << size;
    }
}

// currentColor is the color property of the element, even if it is inherited or set after it
TEST( MRIOExtras, SvgImageCurrentColor )
{
    const auto image = rasterize( R"(<svg viewBox="0 0 2 1"><rect width="1" height="1" fill="currentColor" color="#f00"/>)"
        R"(<g style="color: #f00"><path d="M1 0.5h1" fill="none" stroke="currentColor"/></g></svg>)", { 6, 3 } );
    ASSERT_TRUE( image ) << image.error();
    for ( int x : { 1, 4 } )
        EXPECT_EQ( ( *image )[Vector2i( x, 1 )], Color::red() ) << x;
}

TEST( MRIOExtras, SvgImageDashes )
{
    // a stroke through the only row of pixels, dash ends are on pixel borders; opaque is '#', transparent is '.', otherwise '?'
    const auto row = [] ( const std::string& stroke )
    {
        const auto image = rasterize( R"svg(<svg viewBox="0 0 10 1"><path stroke="#000" )svg" + stroke + "/></svg>", { 10, 1 } );
        if ( !image )
            return image.error();
        std::string res;
        for ( const auto& c : image->pixels )
            res += c.a == 255 ? '#' : c.a == 0 ? '.' : '?';
        return res;
    };
    EXPECT_EQ( row( R"(d="M0 0.5H8" stroke-dasharray="2")" ), "##..##...." );
    EXPECT_EQ( row( R"(d="M0 0.5H8" stroke-dasharray="2 2" stroke-dashoffset="1")" ), "#..##..#.." );
    EXPECT_EQ( row( R"(d="M0 0.5H8" stroke-dasharray="2,2" stroke-dashoffset="-1")" ), ".##..##..." );
    EXPECT_EQ( row( R"(d="M0 0.5H8" style="stroke-dasharray: 1, 2, 3")" ), "#..###.#.." );
    EXPECT_EQ( row( R"(d="M0 0.5H8" stroke-dasharray="0 0")" ), "########.." );
}

// features beyond plain shapes: gradients, style sheets, symbols, clip paths as exported from Figma
TEST( MRIOExtras, SvgImageFeatures )
{
    const auto image = rasterize( R"svg(<svg viewBox="0 0 4 1"><style>.r { fill: #f00 }</style>)svg"
        R"svg(<defs><linearGradient id="g"><stop offset="0" stop-color="#00f"/><stop offset="1" stop-color="#00f"/></linearGradient>)svg"
        R"svg(<symbol id="s"><rect width="1" height="1" fill="#0f0"/></symbol><clipPath id="c"><rect x="3" width="0.5" height="1"/></clipPath></defs>)svg"
        R"svg(<rect class="r" width="1" height="1"/><rect x="1" width="1" height="1" fill="url(#g)"/><use href="#s" x="2"/>)svg"
        R"svg(<rect x="3" width="1" height="1" clip-path="url(#c)"/></svg>)svg", { 8, 2 } );
    ASSERT_TRUE( image ) << image.error();
    const Color expected[] = { Color::red(), Color::red(), Color::blue(), Color::blue(), Color::green(), Color::green(), Color::black(), Color::transparent() };
    for ( int x = 0; x < 8; ++x )
        EXPECT_EQ( ( *image )[Vector2i( x, 0 )], expected[x] ) << x;
}

// a file as saved by editors: BOM, XML declaration, comment, DOCTYPE; text is not drawn, since no fonts are loaded
TEST( MRIOExtras, SvgImageProlog )
{
    const auto image = rasterize( "\xEF\xBB\xBF" R"(<?xml version="1.0" encoding="UTF-8"?><!-- comment -->)"
        R"(<!DOCTYPE svg PUBLIC "-//W3C//DTD SVG 1.1//EN" "http://www.w3.org/Graphics/SVG/1.1/DTD/svg11.dtd">)"
        R"(<svg viewBox="0 0 2 1"><rect width="1" height="1" fill="#f00"/><text x="1" y="1" font-size="1">W</text></svg>)", { 20, 10 } );
    ASSERT_TRUE( image ) << image.error();
    for ( int y = 0; y < 10; ++y )
        for ( int x = 0; x < 20; ++x )
            EXPECT_EQ( ( *image )[Vector2i( x, y )], x < 10 ? Color::red() : Color::transparent() ) << x << ' ' << y;
}

// an image is drawn from a data: URI
TEST( MRIOExtras, SvgImageEmbeddedImage )
{
    // 1x1 red PNG
    const auto image = rasterize( R"(<svg viewBox="0 0 1 1"><image width="1" height="1" href="data:image/png;base64,)"
        R"(iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR42mP4z8AAAAMBAQD3A0FDAAAAAElFTkSuQmCC"/></svg>)", { 1, 1 } );
    ASSERT_TRUE( image ) << image.error();
    EXPECT_EQ( ( *image )[Vector2i( 0, 0 )], Color::red() );
}

TEST( MRIOExtras, SvgImageErrors )
{
    const std::pair<std::string, std::string> errors[] = {
        { "", "Failed to parse SVG" },
        { "<html/>", "Failed to parse SVG" },
        { "<svg/>", "SVG has empty size" },
        { R"(<svg width="0" height="1"/>)", "SVG has empty size" },
    };
    for ( const auto& [svg, error] : errors )
    {
        const auto image = rasterize( svg, { 1, 1 } );
        ASSERT_FALSE( image ) << svg;
        EXPECT_EQ( image.error(), error ) << svg;
    }
    for ( const Vector2i& res : { Vector2i( 0, 1 ), Vector2i( -1, 10 ), Vector2i( 32768, 1 ), Vector2i( 23200, 23200 ) } )
    {
        const auto invalid = rasterize( R"(<svg viewBox="0 0 2 1"/>)", res );
        ASSERT_FALSE( invalid ) << res.x << " " << res.y;
        EXPECT_EQ( invalid.error(), "Invalid image resolution" );
    }
    // the largest side is accepted
    const auto widest = rasterize( R"(<svg viewBox="0 0 32767 1"><rect width="32767" height="1" fill="#f00"/></svg>)", { 32767, 1 } );
    ASSERT_TRUE( widest ) << widest.error();
    EXPECT_TRUE( std::all_of( widest->pixels.begin(), widest->pixels.end(), [] ( const Color& c ) { return c == Color::red(); } ) );
}

// inputs that made other rasterizers fail or loop: deep and cyclic references, too many dashes
TEST( MRIOExtras, SvgImageHardInputs )
{
    const auto chain = [] ( int length )
    {
        std::string shapes = R"(<defs><rect id="u0" width="1" height="1"/>)";
        for ( int i = 1; i <= length; ++i )
            shapes += "<use id=\"u" + std::to_string( i ) + "\" href=\"#u" + std::to_string( i - 1 ) + "\"/>";
        return shapes + "</defs><use href=\"#u" + std::to_string( length ) + "\"/>";
    };
    const std::string shapes[] = {
        chain( 200 ),
        R"svg(<g id="a"><use href="#a"/></g>)svg",
        R"svg(<defs><use id="a" href="#b"/><use id="b" href="#a"/></defs><use href="#a"/>)svg",
        R"(<path d="M0 0L1e3 0" fill="none" stroke="#000" stroke-dasharray="0.001"/>)",
    };
    for ( const auto& s : shapes )
    {
        const auto image = rasterize( R"(<svg viewBox="0 0 2 1">)" + s + "</svg>", { 2, 1 } );
        EXPECT_TRUE( image ) << s.substr( 0, 100 ) << ": " << image.error();
    }
}

} // namespace MR
#endif
