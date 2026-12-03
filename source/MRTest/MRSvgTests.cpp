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
        << R"(<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 5"><line x1="0" y1="0" x2="10" y2="5"/></svg>)";

    const auto loaded = LinesLoad::fromSvg( path );
    ASSERT_TRUE( loaded ) << loaded.error();
    EXPECT_EQ( loaded->topology.numValidVerts(), 2 );
    const auto image = ImageLoad::fromSvg( path, { 10, 5 } );
    EXPECT_TRUE( image ) << image.error();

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
    const std::pair<std::string, int> paths[] = { { "M0 0 L1 1 A1 1 0 0 1 1 1 L2 0", 3 }, { "M0 0 A0 1 0 0 1 2 0", 2 } };
    for ( const auto& [d, numVerts] : paths )
    {
        const auto svg = R"(<svg viewBox="0 0 2 2"><path stroke="black" d=")" + d + R"("/></svg>)";
        const auto loaded = LinesLoad::fromSvg( svg.data(), svg.size() );
        ASSERT_TRUE( loaded ) << loaded.error();
        EXPECT_EQ( loaded->topology.numValidVerts(), numVerts ) << d;
        for ( const auto& p : loaded->points )
            EXPECT_TRUE( std::isfinite( p.x ) && std::isfinite( p.y ) ) << d;
        const auto image = ImageLoad::fromSvg( svg.data(), svg.size(), { 2, 2 } );
        EXPECT_TRUE( image ) << image.error();
    }
}

// rounding errors of arc points grow with the magnitude of coordinates or radii
TEST( MRIOExtras, SvgArcLargeCoordinates )
{
    for ( const std::string d : { "M100000.3 100000.7 A5.3 4.1 20 0 1 100007.1 100006.2", "M0 0 A100000 100000 0 0 1 1 0" } )
    {
        const auto svg = R"(<svg viewBox="0 0 8 8"><path d=")" + d + R"("/></svg>)";
        const auto loaded = LinesLoad::fromSvg( svg.data(), svg.size() );
        ASSERT_TRUE( loaded ) << loaded.error();
        EXPECT_EQ( loaded->topology.numValidVerts(), 33 ) << d;
        for ( const auto& p : loaded->points )
            EXPECT_TRUE( std::isfinite( p.x ) && std::isfinite( p.y ) ) << d;
    }
}

// a smooth curve reflects the control point of the previous curve only if it is of the same kind, otherwise its control point is the current point
TEST( MRIOExtras, SvgSmoothCurves )
{
    const auto load = [] ( const std::string& d )
    {
        const auto svg = R"(<svg viewBox="0 0 20 20"><path d=")" + d + R"("/></svg>)";
        return LinesLoad::fromSvg( svg.data(), svg.size() );
    };
    // smooth and equivalent full commands
    const std::pair<std::string, std::string> paths[] = {
        { "M0 0 Q5 10 10 0 S10 10 10 10", "M0 0 Q5 10 10 0 C10 0 10 10 10 10" },
        { "M0 0 C0 5 5 5 5 0 T10 0", "M0 0 C0 5 5 5 5 0 Q5 0 10 0" },
        { "M0 0 C0 5 5 5 5 0 S10 -5 10 0", "M0 0 C0 5 5 5 5 0 C5 -5 10 -5 10 0" },
        { "M0 0 Q5 10 10 0 T20 0", "M0 0 Q5 10 10 0 Q15 -10 20 0" },
    };
    for ( const auto& [smooth, full] : paths )
    {
        const auto loaded = load( smooth );
        ASSERT_TRUE( loaded ) << loaded.error();
        const auto expected = load( full );
        ASSERT_TRUE( expected ) << expected.error();
        EXPECT_TRUE( loaded->points == expected->points ) << smooth;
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

// a rect starts at ( x + rx, y ) and goes in +x direction as its equivalent path in SVG, which sets its dash pattern
TEST( MRIOExtras, SvgRectDirection )
{
    const std::pair<std::string, float> rects[] = { { "0", 1.f }, { "2", 3.f } };
    for ( const auto& [rx, startX] : rects )
    {
        const auto svg = R"(<svg viewBox="0 0 12 8"><rect x="1" y="1" width="10" height="6" rx=")" + rx + R"("/></svg>)";
        const auto loaded = LinesLoad::fromSvg( svg.data(), svg.size() );
        ASSERT_TRUE( loaded ) << loaded.error();
        EXPECT_TRUE( loaded->topology.isClosed() ) << rx;
        EXPECT_EQ( loaded->topology.numValidVerts(), rx == "0" ? 4 : 132 ) << rx;
        // Y axis is flipped
        EXPECT_EQ( loaded->points[0_v], Vector3f( startX, -1.f, 0.f ) ) << rx;
        EXPECT_EQ( loaded->points[1_v].y, -1.f ) << rx;
        EXPECT_GT( loaded->points[1_v].x, startX ) << rx;
    }

    const auto draw = [] ( const std::string& shape )
    {
        const auto svg = R"(<svg viewBox="0 0 12 8"><)" + shape + R"( fill="none" stroke="#000" stroke-width="2" stroke-dasharray="3 2"/></svg>)";
        return ImageLoad::fromSvg( svg.data(), svg.size(), { 24, 16 } );
    };
    const auto rect = draw( R"(rect x="1" y="1" width="10" height="6")" );
    ASSERT_TRUE( rect ) << rect.error();
    const auto path = draw( R"(path d="M1 1H11V7H1Z")" );
    ASSERT_TRUE( path ) << path.error();
    EXPECT_TRUE( rect->pixels == path->pixels );
}

// shapes without their geometry attributes or with empty ones are empty
TEST( MRIOExtras, SvgMissingAttributes )
{
    const std::string svg = R"(<svg viewBox="0 0 1 1"><path/><path d=""/><path d=" "/><polygon/><polyline/><polygon points=""/><polyline points=" "/></svg>)";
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

    // the stroke width is scaled by the group transform, so the line at y = 4 is 2 pixels wide
    const std::string scaled = R"svg(<svg viewBox="0 0 8 8"><g transform="scale(2)"><path d="M0 2h4" stroke="#000"/></g></svg>)svg";
    const auto scaledImage = ImageLoad::fromSvg( scaled.data(), scaled.size(), { 8, 8 } );
    ASSERT_TRUE( scaledImage ) << scaledImage.error();
    for ( int y = 2; y <= 5; ++y )
        EXPECT_EQ( ( *scaledImage )[Vector2i( 4, y )], y == 3 || y == 4 ? Color::black() : Color::transparent() ) << y;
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

    // element opacity applies to its fill and stroke together, so their overlap is not darker
    const std::string element = R"(<svg viewBox="0 0 8 8"><rect x="2" y="2" width="4" height="4" fill="white" stroke="white" stroke-width="3" opacity="0.5"/></svg>)";
    const auto elementImage = ImageLoad::fromSvg( element.data(), element.size(), { 8, 8 } );
    ASSERT_TRUE( elementImage ) << elementImage.error();
    EXPECT_EQ( ( *elementImage )[Vector2i( 2, 4 )], Color( 255, 255, 255, 128 ) );

    const std::string gradient = R"svg(<svg viewBox="0 0 1 1"><rect width="1" height="1" fill="url(#g)"/></svg>)svg";
    const auto unsupported = ImageLoad::fromSvg( gradient.data(), gradient.size(), { 1, 1 } );
    ASSERT_FALSE( unsupported );
    EXPECT_TRUE( unsupported.error().starts_with( "Unsupported paint" ) ) << unsupported.error();

}

TEST( MRIOExtras, SvgRasterizeUse )
{
    const auto rasterize = [] ( const std::string& shapes )
    {
        const auto svg = R"(<svg xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 7 1">)" + shapes + "</svg>";
        return ImageLoad::fromSvg( svg.data(), svg.size(), { 7, 1 } );
    };
    // use draws the referenced element moved by x, y and its transform, which inherits the style of use but keeps its own, also through a group or another use;
    // opacity of use applies to the drawn element, the elements in defs are not drawn by themselves, and a reference to a missing element draws nothing
    const auto image = rasterize( R"svg(<defs><rect id="a" width="1" height="1"/><rect id="b" width="1" height="1" fill="#0f0"/>)svg"
        R"svg(<g id="c"><rect width="1" height="1"/></g><use id="d" href="#a" x="3"/></defs>)svg"
        R"svg(<use xlink:href="#a" fill="#f00"/><use href="#a" x="1" fill="#00f"/><use href="#b" transform="translate(2)" fill="#f00"/>)svg"
        R"svg(<use href="#c" x="3" fill="#f00"/><use href="#d" x="1" fill="#00f"/><use href="#a" x="5" opacity="0.5"/><use href="#missing"/>)svg" );
    ASSERT_TRUE( image ) << image.error();
    const Color expected[] = { Color( 255, 0, 0 ), Color( 0, 0, 255 ), Color( 0, 255, 0 ), Color( 255, 0, 0 ), Color( 0, 0, 255 ), Color( 0, 0, 0, 128 ), Color::transparent() };
    for ( int x = 0; x < 7; ++x )
    {
        EXPECT_EQ( ( *image )[Vector2i( x, 0 )], expected[x] ) << x;
    }

    // use can nest elements deeper than XML does, so too deep nesting gives an error instead of overflowing the stack
    const auto chain = [&] ( int length )
    {
        std::string shapes = R"(<defs><rect id="u0" width="1" height="1"/>)";
        for ( int i = 1; i <= length; ++i )
            shapes += "<use id=\"u" + std::to_string( i ) + "\" href=\"#u" + std::to_string( i - 1 ) + "\"/>";
        return rasterize( shapes + "</defs><use href=\"#u" + std::to_string( length ) + "\"/>" );
    };
    const auto deep = chain( 200 );
    ASSERT_FALSE( deep );
    EXPECT_EQ( deep.error(), "SVG nesting is too deep" );
    const auto shallow = chain( 50 );
    ASSERT_TRUE( shallow ) << shallow.error();
    EXPECT_EQ( ( *shallow )[Vector2i( 0, 0 )], Color::black() );

    const std::pair<std::string, std::string> errors[] = {
        { R"svg(<g id="a"><use href="#a"/></g>)svg", "SVG use references form a cycle" },
        { R"svg(<defs><use id="a" href="#b"/><use id="b" href="#a"/></defs><use href="#a"/>)svg", "SVG use references form a cycle" },
        { R"svg(<defs><symbol id="a"><rect width="1" height="1"/></symbol></defs><use href="#a"/>)svg", "Unsupported SVG element symbol" },
        { R"svg(<use href="other.svg#a"/>)svg", "Unsupported SVG use reference other.svg#a" },
    };
    for ( const auto& [shapes, error] : errors )
    {
        const auto res = rasterize( shapes );
        ASSERT_FALSE( res ) << shapes;
        EXPECT_EQ( res.error(), error );
    }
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

// the view box is fitted uniformly in the center of a non-square image
TEST( MRIOExtras, SvgRasterizeAspectRatio )
{
    const std::string svg = R"(<svg viewBox="0 0 2 2" preserveAspectRatio="xMidYMid meet"><rect width="2" height="2"/></svg>)";
    for ( const auto& res : { Vector2i( 4, 2 ), Vector2i( 2, 4 ) } )
    {
        const auto image = ImageLoad::fromSvg( svg.data(), svg.size(), res );
        ASSERT_TRUE( image ) << image.error();
        // columns or rows 0 and 3 are empty
        for ( int y = 0; y < res.y; ++y )
            for ( int x = 0; x < res.x; ++x )
                EXPECT_EQ( ( *image )[Vector2i( x, y )], ( res.x > res.y ? x : y ) % 3 == 0 ? Color::transparent() : Color::black() ) << x << ' ' << y;
    }
}

// currentColor is the color property of the drawn element even if it is inherited or set after it
TEST( MRIOExtras, SvgRasterizeCurrentColor )
{
    const std::string svg = R"(<svg viewBox="0 0 3 1"><rect width="1" height="1" fill="currentColor" color="#f00"/>)"
        R"(<g style="color: #f00"><path d="M1 0.5h1" fill="none" stroke="currentColor"/></g>)"
        R"(<g fill="currentColor"><rect x="2" width="1" height="1" color="#f00"/></g></svg>)";
    const auto image = ImageLoad::fromSvg( svg.data(), svg.size(), { 9, 3 } );
    ASSERT_TRUE( image ) << image.error();
    for ( int x : { 1, 4, 7 } )
        EXPECT_EQ( ( *image )[Vector2i( x, 1 )], Color( 255, 0, 0 ) ) << x;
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
        { "<foreignObject/>", "Unsupported SVG element foreignObject" },
        { "<text>a</text>", "Unsupported SVG element text" },
        { "<defs><style>rect { fill: red }</style></defs>", "Unsupported SVG element style" },
        { R"svg(<rect width="1" height="1" mask="url(#m)"/>)svg", "Unsupported SVG attribute mask" },
        { R"svg(<g style="filter: url(#f)"/>)svg", "Unsupported SVG attribute filter" },
        { R"(<g stroke-dasharray="1 -1"/>)", "Invalid stroke-dasharray 1 -1" },
        { R"(<path d="M0 0L1e5 0" fill="none" stroke="#000" stroke-dasharray="0.01"/>)", "Too many points or contours in SVG shape" },
        { R"(<path pathLength="2" d="M0 0L1 0" style="stroke: #000; stroke-dasharray: 1"/>)", "Unsupported SVG attribute pathLength" },
        { R"svg(<g marker="url(#m)"/>)svg", "Unsupported SVG attribute marker" },
        { R"svg(<g marker-start="url(#m)"/>)svg", "Unsupported SVG attribute marker-start" },
        { R"svg(<g marker-mid="url(#m)"/>)svg", "Unsupported SVG attribute marker-mid" },
        { R"svg(<g style="marker-end: url(#m)"/>)svg", "Unsupported SVG attribute marker-end" },
        { R"(<g vector-effect="non-scaling-stroke"/>)", "Unsupported SVG attribute vector-effect" },
        { R"(<g mix-blend-mode="multiply"/>)", "Unsupported SVG attribute mix-blend-mode" },
        { R"(<g paint-order="stroke"/>)", "Unsupported SVG attribute paint-order" },
        { R"(<path d="M0 0L3e7 0" stroke="#000"/>)", "SVG coordinates out of range" },
        { R"(<path d="M0 0L1 0" stroke="#000" stroke-width="1e9"/>)", "SVG coordinates out of range" },
        { R"(<path d="M0 0Lnan 0" stroke="#000"/>)", "SVG coordinates out of range" },
    };
    for ( const auto& [shapes, error] : errors )
    {
        const auto image = rasterize( shapes );
        ASSERT_FALSE( image ) << shapes;
        EXPECT_EQ( image.error(), error );
    }

    const std::string stretched = R"(<svg viewBox="0 0 2 1" preserveAspectRatio="none"/>)";
    const auto unsupportedAspect = ImageLoad::fromSvg( stretched.data(), stretched.size(), { 2, 2 } );
    ASSERT_FALSE( unsupportedAspect );
    EXPECT_EQ( unsupportedAspect.error(), "Unsupported SVG attribute preserveAspectRatio" );

    // a is a group, currentColor is black, default values are supported, hidden elements are not drawn even if they are unsupported;
    // text without content and a symbol not drawn by use draw nothing
    const auto image = rasterize( R"(<a paint-order="fill stroke" mix-blend-mode="normal"><rect width="1" height="1" fill="currentColor")"
        R"( style="stroke-dasharray: none; mask: none; marker: none; vector-effect: none"/></a>)"
        R"(<rect x="1" width="1" height="1" display="none"/><g style="display: none"><text>a</text></g><use display="none"/>)"
        R"(<text/><symbol id="s"><rect width="2" height="1"/></symbol>)" );
    ASSERT_TRUE( image ) << image.error();
    EXPECT_EQ( ( *image )[Vector2i( 0, 0 )], Color::black() );
    EXPECT_EQ( ( *image )[Vector2i( 1, 0 )], Color::transparent() );
}

// FreeType's rasterizer never ends on an edge of 32768 pixels or longer, as in this fill or the caps of this stroke
TEST( MRIOExtras, SvgRasterizeLongEdges )
{
    for ( const std::string shape : { R"(<path d="M0 10 L32800 11 L0 12 Z"/>)", R"(<path d="M30 30 L34 33" stroke="#000" stroke-width="60000"/>)" } )
    {
        const auto svg = R"(<svg viewBox="0 0 64 64">)" + shape + "</svg>";
        const auto image = ImageLoad::fromSvg( svg.data(), svg.size(), { 64, 64 } );
        ASSERT_FALSE( image ) << shape;
        EXPECT_EQ( image.error(), "SVG coordinates out of range" );
    }
}

TEST( MRIOExtras, SvgRasterizeDashes )
{
    // a line through the only row of pixels, with dash ends on pixel borders
    const auto row = [] ( const std::string& dashes )
    {
        const auto svg = R"svg(<svg viewBox="0 0 8 1"><path d="M0 0.5H8" stroke="#000" )svg" + dashes + "/></svg>";
        const auto image = ImageLoad::fromSvg( svg.data(), svg.size(), { 8, 1 } );
        if ( !image )
            return image.error();
        std::string res;
        for ( const auto& c : image->pixels )
            res += c.a == 255 ? '#' : c.a == 0 ? '.' : '?';
        return res;
    };
    EXPECT_EQ( row( R"(stroke-dasharray="2")" ), "##..##.." );
    EXPECT_EQ( row( R"(stroke-dasharray="2 2" stroke-dashoffset="1")" ), "#..##..#" );
    EXPECT_EQ( row( R"(stroke-dasharray="2,2" stroke-dashoffset="-1")" ), ".##..##." );
    EXPECT_EQ( row( R"(style="stroke-dasharray: 1, 2, 3")" ), "#..###.#" );
    EXPECT_EQ( row( R"(stroke-dasharray="0 0")" ), "########" );
    // the pattern goes on through the vertices of a polyline, and its lengths are transformed as the stroke width
    const std::string polyline = R"svg(<svg viewBox="0 0 16 2"><g transform="scale(2)"><polyline points="0 0.5 3 0.5 3 0.5 8 0.5" stroke="#000" stroke-dasharray="1"/></g></svg>)svg";
    const auto image = ImageLoad::fromSvg( polyline.data(), polyline.size(), { 16, 2 } );
    ASSERT_TRUE( image ) << image.error();
    for ( int x = 0; x < 16; ++x )
    {
        EXPECT_EQ( ( *image )[Vector2i( x, 1 )].a, x % 4 < 2 ? 255 : 0 ) << x;
    }

    // a zero-length dash at the start is a dot of round caps, and no dash starts at the end of a path
    const auto roundRow = [] ( const std::string& d, const std::string& dashes )
    {
        const auto svg = R"(<svg viewBox="0 0 10 1"><path d=")" + d + R"(" stroke="#000" stroke-linecap="round" stroke-dasharray=")" + dashes + R"("/></svg>)";
        const auto roundImage = ImageLoad::fromSvg( svg.data(), svg.size(), { 10, 1 } );
        if ( !roundImage )
            return roundImage.error();
        std::string res;
        for ( const auto& c : roundImage->pixels )
            res += c.a > 128 ? '#' : c.a < 16 ? '.' : '?';
        return res;
    };
    EXPECT_EQ( roundRow( "M0.5 .5H9.5", "0 3" ), "#..#..#..." );
    EXPECT_EQ( roundRow( "M1 .5H9", "2" ), "?##??##?.." );

    // a dash through the start of a closed path has a join there instead of two caps, so the outer corner is filled
    const std::string closed = R"(<svg viewBox="0 0 12 8"><path d="M1 1H11V7H1Z" fill="none" stroke="#000" stroke-width="2" stroke-dasharray="3 2"/></svg>)";
    const auto closedImage = ImageLoad::fromSvg( closed.data(), closed.size(), { 12, 8 } );
    ASSERT_TRUE( closedImage ) << closedImage.error();
    EXPECT_EQ( ( *closedImage )[Vector2i( 0, 7 )], Color::black() );
}

// a miter limit beyond the range of FreeType's fixed-point format still gives miter joins
TEST( MRIOExtras, SvgRasterizeMiterLimit )
{
    const std::string svg = R"(<svg viewBox="0 0 8 8"><path d="M1 7V1H7" fill="none" stroke="#000" stroke-width="2" stroke-miterlimit="1e30"/></svg>)";
    const auto image = ImageLoad::fromSvg( svg.data(), svg.size(), { 8, 8 } );
    ASSERT_TRUE( image ) << image.error();
    // the tip of the miter at the top-left corner
    EXPECT_EQ( ( *image )[Vector2i( 0, 7 )], Color::black() );
}

// an icon as exported from Figma, whose clip path covers the whole icon
TEST( MRIOExtras, SvgRasterizeFigmaIcon )
{
    const std::string svg = R"svg(<svg width="24" height="24" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg"><g clip-path="url(#clip0)"><path d="M4 4H20V20H4Z" fill="#1C9C01"/></g>)svg"
        R"(<defs><clipPath id="clip0"><rect width="24" height="24" fill="white"/></clipPath></defs></svg>)";
    const auto image = ImageLoad::fromSvg( svg.data(), svg.size(), { 24, 24 } );
    ASSERT_TRUE( image ) << image.error();
    EXPECT_EQ( ( *image )[Vector2i( 12, 12 )], Color( 0x1C, 0x9C, 0x01 ) );
    EXPECT_EQ( ( *image )[Vector2i( 0, 0 )], Color::transparent() );
}

} // namespace MR
#endif
