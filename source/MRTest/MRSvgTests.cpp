#include <MRIOExtras/MRSvg.h>
#ifndef MRIOEXTRAS_NO_XML
#include <MRMesh/MRConstants.h>
#include <MRMesh/MRPolyline.h>
#include <MRMesh/MRUniqueTemporaryFolder.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <numeric>

namespace MR
{

#ifndef MRIOEXTRAS_NO_FREETYPE
static Expected<Image> rasterize( const std::string& svg, const Vector2i& res )
{
    return ImageLoad::fromSvg( svg.data(), svg.size(), res );
}
#endif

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
#ifndef MRIOEXTRAS_NO_FREETYPE
    const auto image = ImageLoad::fromSvg( path, { 10, 5 } );
    EXPECT_TRUE( image ) << image.error();
#endif

    const auto absent = LinesLoad::fromSvg( folder / "absent.svg" );
    ASSERT_FALSE( absent );
    EXPECT_TRUE( absent.error().starts_with( "Cannot open file for reading" ) ) << absent.error();
}

// arcs with the radius almost exactly half of the chord, with identical endpoints, which are omitted, with a zero radius, huge radii, endpoints too close for float
// or a small arc flatter than float rounding, which are straight lines, with tiny radii, which are scaled up to half of the chord, with flags without separators, and with large coordinates or radii,
// whose rounding errors grow with the magnitude
TEST( MRIOExtras, SvgArcs )
{
    const std::pair<std::string, int> paths[] = {
        { "M2.37 3.29 A2.6 2.6 0 0 1 6.5 6.46", 33 },
        { "M0 0 L1 1 A1 1 0 0 1 1 1 L2 0", 3 },
        { "M0 0 A0 1 0 0 1 2 0", 2 },
        { "M0 0 A1 1 0 0 1 1e-20 0", 2 },
        { "M0 0 A1 1 0 0 1 1e-40 0", 2 },
        { "M0 0 A1e20 1e20 0 0 1 1 1", 2 },
        { "M0 0 A1e30 1 0 0 1 1 1", 2 },
        { "M0 0 A1e-20 1e-20 0 0 1 1 0", 33 },
        { "M9 12l2 2 4-4m6 2a9 9 0 11-18 0 9 9 0 0118 0z", 67 },
        { "M100000.3 100000.7 A5.3 4.1 20 0 1 100007.1 100006.2", 33 },
        { "M0 0 A100000 100000 0 0 1 1 0", 2 },
        { "M0 0 A1 1e8 0 0 1 1 0", 33 },
    };
    for ( const auto& [d, numVerts] : paths )
    {
        const auto svg = R"(<svg viewBox="0 0 24 24"><path stroke="black" d=")" + d + R"("/></svg>)";
        const auto loaded = LinesLoad::fromSvg( svg.data(), svg.size() );
        ASSERT_TRUE( loaded ) << loaded.error();
        EXPECT_EQ( loaded->topology.numValidVerts(), numVerts ) << d;
        for ( const auto& p : loaded->points )
            EXPECT_TRUE( std::isfinite( p.x ) && std::isfinite( p.y ) ) << d;
#ifndef MRIOEXTRAS_NO_FREETYPE
        // the arc of the ellipse 2e8 units tall leaves its chord by 1.3e7 units, out of the range of the rasterizer
        const auto image = rasterize( svg, { 24, 24 } );
        const std::string error = image ? "" : image.error();
        EXPECT_EQ( error, d == "M0 0 A1 1e8 0 0 1 1 0" ? "SVG coordinates out of range" : "" ) << d;
#endif
    }

    // a large arc over a tiny chord is nearly a full circle of the huge radius
    for ( const std::string d : { "M0 0 A1e8 1e8 0 1 1 1 0", "M0 0 A1e8 1e8 0 1 0 1 0" } )
    {
        const auto svg = R"(<svg viewBox="0 0 24 24"><path d=")" + d + R"("/></svg>)";
        const auto loaded = LinesLoad::fromSvg( svg.data(), svg.size() );
        ASSERT_TRUE( loaded ) << loaded.error();
        float maxDist = 0.f;
        for ( const auto& p : loaded->points )
            maxDist = std::max( maxDist, p.length() );
        EXPECT_GT( maxDist, 1e8f ) << d;
    }

    // a relative command continues from the exact end of the arc
    const std::string svg = R"(<svg viewBox="0 0 24 24"><path d="M100000 100000 A5 4 20 0 1 100007 100006 h1"/></svg>)";
    const auto loaded = LinesLoad::fromSvg( svg.data(), svg.size() );
    ASSERT_TRUE( loaded ) << loaded.error();
    EXPECT_EQ( loaded->points.back(), Vector3f( 100008.f, -100006.f, 0.f ) );
}

// a smooth curve reflects the control point of the previous curve only if it is of the same kind, otherwise its control point is the current point;
// arc flags are single characters, so they need no separators
TEST( MRIOExtras, SvgSmoothCurves )
{
    const auto load = [] ( const std::string& d )
    {
        const auto svg = R"(<svg viewBox="0 0 20 20"><path d=")" + d + R"("/></svg>)";
        return LinesLoad::fromSvg( svg.data(), svg.size() );
    };
    // smooth and equivalent full commands, compact and spaced arc flags
    const std::pair<std::string, std::string> paths[] = {
        { "M0 0 Q5 10 10 0 S10 10 10 10", "M0 0 Q5 10 10 0 C10 0 10 10 10 10" },
        { "M0 0 C0 5 5 5 5 0 T10 0", "M0 0 C0 5 5 5 5 0 Q5 0 10 0" },
        { "M0 0 C0 5 5 5 5 0 S10 -5 10 0", "M0 0 C0 5 5 5 5 0 C5 -5 10 -5 10 0" },
        { "M0 0 Q5 10 10 0 T20 0", "M0 0 Q5 10 10 0 Q15 -10 20 0" },
        { "M9 12l2 2 4-4m6 2a9 9 0 11-18 0 9 9 0 0118 0z", "M9 12l2 2 4-4m6 2a9 9 0 1 1-18 0 9 9 0 0,1 18 0z" },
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

#ifndef MRIOEXTRAS_NO_FREETYPE
    const auto draw = [] ( const std::string& shape )
    {
        return rasterize( R"(<svg viewBox="0 0 12 8"><)" + shape + R"( fill="none" stroke="#000" stroke-width="2" stroke-dasharray="3 2"/></svg>)", { 24, 16 } );
    };
    const auto rect = draw( R"(rect x="1" y="1" width="10" height="6")" );
    ASSERT_TRUE( rect ) << rect.error();
    const auto path = draw( R"(path d="M1 1H11V7H1Z")" );
    ASSERT_TRUE( path ) << path.error();
    EXPECT_TRUE( rect->pixels == path->pixels );
    // a dash through the start of a closed path has a join there instead of two caps, so the outer corner is filled
    EXPECT_EQ( ( *path )[Vector2i( 0, 15 )], Color::black() );
#endif
}

// shapes without their geometry attributes or with empty ones are empty
TEST( MRIOExtras, SvgMissingAttributes )
{
    const std::string svg = R"(<svg viewBox="0 0 1 1"><path/><path d=""/><path d=" "/><polygon/><polyline/><polygon points=""/><polyline points=" "/></svg>)";
    const auto loaded = LinesLoad::fromSvg( svg.data(), svg.size() );
    ASSERT_TRUE( loaded ) << loaded.error();
    EXPECT_EQ( loaded->topology.numValidVerts(), 0 );
#ifndef MRIOEXTRAS_NO_FREETYPE
    const auto image = rasterize( svg, { 1, 1 } );
    ASSERT_TRUE( image ) << image.error();
    EXPECT_EQ( ( *image )[Vector2i( 0, 0 )], Color::transparent() );
#endif
}

#ifndef MRIOEXTRAS_NO_FREETYPE
TEST( MRIOExtras, SvgRasterize )
{
    // red top-left quadrant, and blue horizontal line 1 wide at y = 3
    const auto image = rasterize( R"svg(<svg viewBox="0 0 4 4" fill="none" xmlns="http://www.w3.org/2000/svg">
<rect width="2" height="2" fill="#000" style="stroke-width: 0; fill: #f00"/>
<g transform="translate(0 1)"><line x1="0" y1="2" x2="4" y2="2" stroke="rgb(0, 0, 255)"/></g>
</svg>)svg", { 8, 8 } );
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
    const auto scaled = rasterize( R"svg(<svg viewBox="0 0 8 8"><g transform="scale(2)"><path d="M0 2h4" stroke="#000"/></g></svg>)svg", { 8, 8 } );
    ASSERT_TRUE( scaled ) << scaled.error();
    for ( int y = 2; y <= 5; ++y )
        EXPECT_EQ( ( *scaled )[Vector2i( 4, y )], y == 3 || y == 4 ? Color::black() : Color::transparent() ) << y;
}

TEST( MRIOExtras, SvgRasterizeFillRuleOpacity )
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
    EXPECT_EQ( ( *image )[Vector2i( 0, 0 )], Color( 255, 255, 255, 128 ) );
    EXPECT_EQ( ( *image )[Vector2i( 1, 0 )], Color( 255, 255, 255, 128 ) );

    // element opacity applies to its fill and stroke together, so their overlap is not darker
    const auto element = rasterize( R"(<svg viewBox="0 0 8 8"><rect x="2" y="2" width="4" height="4" fill="white" stroke="white" stroke-width="3" opacity="0.5"/></svg>)", { 8, 8 } );
    ASSERT_TRUE( element ) << element.error();
    EXPECT_EQ( ( *element )[Vector2i( 2, 4 )], Color( 255, 255, 255, 128 ) );

    // red of alpha 128, by fill-opacity and by opacity, over opaque blue leaves 127 blue, and over green of alpha 128 gives alpha 192 of 2/3 red and 1/3 green
    const auto colors = rasterize( R"(<svg viewBox="0 0 2 1"><rect width="1" height="1" fill="#00f"/><rect x="1" width="1" height="1" fill="#0f0" fill-opacity="0.5"/>)"
        R"(<rect width="1" height="1" fill="#f00" fill-opacity="0.5"/><rect x="1" width="1" height="1" fill="#f00" opacity="0.5"/></svg>)", { 2, 1 } );
    ASSERT_TRUE( colors ) << colors.error();
    EXPECT_EQ( ( *colors )[Vector2i( 0, 0 )], Color( 128, 0, 127, 255 ) );
    EXPECT_EQ( ( *colors )[Vector2i( 1, 0 )], Color( 170, 85, 0, 192 ) );

    // a line draws no fill, so its opacity gives the same image as the opacity of its group
    const auto line = [] ( const std::string& groupOpacity, const std::string& lineOpacity )
    {
        return rasterize( R"(<svg viewBox="0 0 8 8"><g opacity=")" + groupOpacity + R"("><line x1="0.3" y1="1.2" x2="7.4" y2="6.1" stroke="#000" stroke-width="2" opacity=")"
            + lineOpacity + R"("/></g></svg>)", { 8, 8 } );
    };
    const auto own = line( "1", "0.5" );
    ASSERT_TRUE( own ) << own.error();
    const auto group = line( "0.5", "1" );
    ASSERT_TRUE( group ) << group.error();
    EXPECT_TRUE( own->pixels == group->pixels );
    EXPECT_EQ( ( *own )[Vector2i( 4, 3 )], Color( 0, 0, 0, 128 ) );
}

TEST( MRIOExtras, SvgRasterizeUse )
{
    const auto draw = [] ( const std::string& shapes )
    {
        return rasterize( R"(<svg xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 7 1">)" + shapes + "</svg>", { 7, 1 } );
    };
    // use draws the referenced element moved by x, y and its transform, which inherits the style of use but keeps its own, also through a group or another use;
    // opacity of use applies to the drawn element, the elements in defs are not drawn by themselves, and a reference to a missing element draws nothing
    const auto image = draw( R"svg(<defs><rect id="a" width="1" height="1"/><rect id="b" width="1" height="1" fill="#0f0"/>)svg"
        R"svg(<g id="c"><rect width="1" height="1"/></g><use id="d" href="#a" x="3"/></defs>)svg"
        R"svg(<use xlink:href="#a" fill="#f00"/><use href="#a" x="1" fill="#00f"/><use href="#b" transform="translate(2)" fill="#f00"/>)svg"
        R"svg(<use href="#c" x="3" fill="#f00"/><use href="#d" x="1" fill="#00f"/><use href="#a" x="5" opacity="0.5"/><use href="#missing"/>)svg" );
    ASSERT_TRUE( image ) << image.error();
    const Color expected[] = { Color( 255, 0, 0 ), Color( 0, 0, 255 ), Color( 0, 255, 0 ), Color( 255, 0, 0 ), Color( 0, 0, 255 ), Color( 0, 0, 0, 128 ), Color::transparent() };
    for ( int x = 0; x < 7; ++x )
        EXPECT_EQ( ( *image )[Vector2i( x, 0 )], expected[x] ) << x;

    // use can nest elements deeper than XML does, so too deep nesting gives an error instead of overflowing the stack
    const auto chain = [&] ( int length )
    {
        std::string shapes = R"(<defs><rect id="u0" width="1" height="1"/>)";
        for ( int i = 1; i <= length; ++i )
            shapes += "<use id=\"u" + std::to_string( i ) + "\" href=\"#u" + std::to_string( i - 1 ) + "\"/>";
        return draw( shapes + "</defs><use href=\"#u" + std::to_string( length ) + "\"/>" );
    };
    const auto deep = chain( 200 );
    ASSERT_FALSE( deep );
    EXPECT_EQ( deep.error(), "SVG nesting is too deep" );
    const auto shallow = chain( 50 );
    ASSERT_TRUE( shallow ) << shallow.error();
    EXPECT_EQ( ( *shallow )[Vector2i( 0, 0 )], Color::black() );
}

// a zero-length subpath draws only its caps, which are nothing for butt caps; a single point is no subpath and draws nothing
TEST( MRIOExtras, SvgRasterizeDot )
{
    const auto dot = [] ( const std::string& cap, const std::string& shape = R"(path d="M4 4h0")" )
    {
        return rasterize( R"(<svg viewBox="0 0 8 8"><)" + shape + R"( stroke="black" stroke-width="5" stroke-linecap=")" + cap + R"("/></svg>)", { 8, 8 } );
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
    for ( const std::string shape : { R"(path d="M4 4")", R"(polyline points="4 4")", R"(polygon points="4 4")" } )
    {
        const auto point = dot( "round", shape );
        ASSERT_TRUE( point ) << shape << ": " << point.error();
        EXPECT_EQ( std::count( point->pixels.begin(), point->pixels.end(), Color::transparent() ), 64 ) << shape;
    }
}

// a stroked circle is closed, so it has a join and no notch between two caps at its seam on the right
TEST( MRIOExtras, SvgRasterizeCircleSeam )
{
    const auto image = rasterize( R"(<svg viewBox="-32 -32 64 64"><circle cy="0.5" r="16" fill="none" stroke="black" stroke-width="24"/></svg>)", { 64, 64 } );
    ASSERT_TRUE( image ) << image.error();
    // 8 pixels outward from the seam, and from the opposite point
    EXPECT_EQ( ( *image )[Vector2i( 56, 31 )], ( *image )[Vector2i( 7, 31 )] );
    EXPECT_EQ( ( *image )[Vector2i( 7, 31 )], Color::black() );
}

// FreeType can leave holes in strokes reaching the center of a circle or an ellipse, and in rect strokes wider than the smaller size and within 2% of the larger one,
// which give errors, but not in narrower ones
TEST( MRIOExtras, SvgRasterizeWideStrokes )
{
    const auto draw = [] ( const std::string& shape )
    {
        return rasterize( R"(<svg viewBox="-12 -12 24 24" fill="none" stroke="#000"><)" + shape + "/></svg>", { 96, 96 } );
    };
    // strokes as wide as the smaller size of a circle or an ellipse, or 2% narrower than the larger size of a rect, cover the center
    for ( const std::string shape : { R"(circle r="1" stroke-width="2")", R"(ellipse rx="2" ry="1" stroke-width="2")", R"(rect x="-5" y="-2" width="10" height="4" rx="2" stroke-width="9.8")" } )
    {
        const auto image = draw( shape );
        ASSERT_TRUE( image ) << shape << ": " << image.error();
        EXPECT_EQ( ( *image )[Vector2i( 48, 48 )], Color::black() ) << shape;
    }
    // rects stroked as wide as their size or wider than the smaller one are covered whole, 16 pixels per unit of area
    const std::pair<std::string, int> rects[] = { { R"(rect x="-1" y="-1" width="2" height="2" stroke-width="2")", 16 },
        { R"(rect x="-5" y="-1" width="10" height="2" stroke-width="3")", 65 }, { R"(rect x="-5" y="-1" width="10" height="2" stroke-width="9")", 209 } };
    for ( const auto& [shape, area] : rects )
    {
        const auto image = draw( shape );
        ASSERT_TRUE( image ) << shape << ": " << image.error();
        EXPECT_EQ( std::count( image->pixels.begin(), image->pixels.end(), Color::black() ), 16 * area ) << shape;
        EXPECT_EQ( std::count( image->pixels.begin(), image->pixels.end(), Color::transparent() ), 96 * 96 - 16 * area ) << shape;
    }
    // the limit of a rect does not depend on the resolution
    for ( const int res : { 20, 200 } )
    {
        const auto rect = [res] ( const std::string& strokeWidth )
        {
            return rasterize( R"(<svg viewBox="-50 -50 100 100"><rect x="-25" y="-5" width="50" height="10" fill="none" stroke="#000" stroke-width=")" + strokeWidth + R"("/></svg>)",
                { res, res } );
        };
        const auto image = rect( "49" );
        ASSERT_TRUE( image ) << res << ": " << image.error();
        EXPECT_EQ( ( *image )[Vector2i( res / 2, res / 2 )], Color::black() ) << res;
        const auto wider = rect( "49.5" );
        ASSERT_FALSE( wider ) << res;
        EXPECT_EQ( wider.error(), "Unsupported SVG stroke wider than its shape" ) << res;
    }
    // an ellipse stroked narrower than its smaller size is a ring
    const auto ring = draw( R"(ellipse rx="2" ry="1" stroke-width="1.1")" );
    ASSERT_TRUE( ring ) << ring.error();
    EXPECT_EQ( ( *ring )[Vector2i( 48, 44 )], Color::black() );
    EXPECT_EQ( ( *ring )[Vector2i( 48, 48 )], Color::transparent() );
}

// a circle of radius 1 pixel keeps its area with at least 16 segments, a polygon of area 3.06, while 4 segments would give 2
TEST( MRIOExtras, SvgRasterizeSmallCircle )
{
    const auto image = rasterize( R"(<svg viewBox="0 0 16 16"><circle cx="8" cy="8" r="1"/></svg>)", { 16, 16 } );
    ASSERT_TRUE( image ) << image.error();
    const auto area = std::accumulate( image->pixels.begin(), image->pixels.end(), 0, [] ( int s, const Color& c ) { return s + c.a; } ) / 255.f;
    EXPECT_NEAR( area, PI_F, 0.15f );
}

// an arc of a radius too large for the angle of the tolerance in float, whose number of segments for the tolerance is infinite, gets 32 segments
// and gives an image instead of a crash; it bulges 1 pixel from its chord, so it is not a straight segment; its points are not checked here
TEST( MRIOExtras, SvgRasterizeDegenerateCurves )
{
    const auto image = rasterize( R"(<svg viewBox="-4 -4 8 8"><path d="M-2000 0 A2e6 2e6 0 0 1 2000 0" fill="none" stroke="#000"/></svg>)", { 8, 8 } );
    EXPECT_TRUE( image ) << image.error();
}

// curves are flattened by their size in pixels, so a circle scaled by a group, use or its own transform gets the same segments as the circle drawn at that size,
// 24 for a radius of 4 pixels, which is under the limit of 32
TEST( MRIOExtras, SvgRasterizeScaledCurves )
{
    const auto draw = [] ( const std::string& shapes )
    {
        return rasterize( R"(<svg viewBox="-5 -5 10 10">)" + shapes + "</svg>", { 10, 10 } );
    };
    const auto direct = draw( R"(<circle r="4"/>)" );
    ASSERT_TRUE( direct ) << direct.error();
    for ( const std::string shapes : { R"svg(<g transform="scale(4)"><circle r="1"/></g>)svg", R"svg(<defs><circle id="c" r="1"/></defs><use href="#c" transform="scale(4)"/>)svg",
        R"svg(<circle r="1" transform="scale(4)"/>)svg" } )
    {
        const auto scaled = draw( shapes );
        ASSERT_TRUE( scaled ) << shapes << ": " << scaled.error();
        EXPECT_TRUE( scaled->pixels == direct->pixels ) << shapes;
    }
}

// the view box is fitted uniformly in the center of a non-square image
TEST( MRIOExtras, SvgRasterizeAspectRatio )
{
    const std::string svg = R"(<svg viewBox="0 0 2 2" preserveAspectRatio="xMidYMid meet"><rect width="2" height="2"/></svg>)";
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

TEST( MRIOExtras, SvgViewBoxSize )
{
    const auto size = [] ( const std::string& svg ) { return ImageLoad::getSvgViewBoxSize( svg.data(), svg.size() ); };
    EXPECT_EQ( size( R"(<svg viewBox="1 2 30 6" width="4" height="4"/>)" ), Vector2f( 30, 6 ) );
    EXPECT_EQ( size( R"(<svg width="4" height="3"/>)" ), Vector2f( 4, 3 ) );
    EXPECT_FALSE( size( R"(<svg viewBox="0 0 0 6"/>)" ) );
    EXPECT_FALSE( size( "<html/>" ) );
}

// currentColor is the color property of the drawn element even if it is inherited or set after it
TEST( MRIOExtras, SvgRasterizeCurrentColor )
{
    const auto image = rasterize( R"(<svg viewBox="0 0 3 1"><rect width="1" height="1" fill="currentColor" color="#f00"/>)"
        R"(<g style="color: #f00"><path d="M1 0.5h1" fill="none" stroke="currentColor"/></g>)"
        R"(<g fill="currentColor"><rect x="2" width="1" height="1" color="#f00"/></g></svg>)", { 9, 3 } );
    ASSERT_TRUE( image ) << image.error();
    for ( int x : { 1, 4, 7 } )
        EXPECT_EQ( ( *image )[Vector2i( x, 1 )], Color( 255, 0, 0 ) ) << x;
}

// inherit keeps the value of the parent: a red ring with a hole by evenodd, and a square dot
TEST( MRIOExtras, SvgRasterizeInherit )
{
    const auto image = rasterize( R"(<svg viewBox="0 0 8 4"><g fill="#f00" fill-rule="evenodd" stroke-linecap="square">)"
        R"(<path fill="inherit" style="fill-rule: inherit" display="inherit" d="M0 0H4V4H0Z M1 1H3V3H1Z"/>)"
        R"(<path d="M6 2h0" stroke="#000" stroke-width="2" stroke-linecap="inherit"/></g></svg>)", { 8, 4 } );
    ASSERT_TRUE( image ) << image.error();
    EXPECT_EQ( ( *image )[Vector2i( 0, 0 )], Color( 255, 0, 0 ) );
    EXPECT_EQ( ( *image )[Vector2i( 2, 2 )], Color::transparent() );
    EXPECT_EQ( ( *image )[Vector2i( 5, 1 )], Color::black() );

    // a style declaration overrides the presentation attribute, also by inherit and without the attribute's error, while an empty one is ignored:
    // a blue and two red squares, and a stroke 1 wide at y = 2.5
    const auto declared = rasterize( R"svg(<svg viewBox="0 0 2 4"><g fill="#00f"><rect width="1" height="1" fill="#f00" style="fill: inherit"/>)svg"
        R"svg(<rect y="1" width="1" height="1" fill="url(#g)" style="fill: #f00"/><rect y="2" width="1" height="1" fill="#f00" style="fill: ; stroke:"/>)svg"
        R"svg(<path d="M1 2.5h1" stroke="#000" stroke-width="4" style="stroke-width: inherit"/></g></svg>)svg", { 2, 4 } );
    ASSERT_TRUE( declared ) << declared.error();
    EXPECT_EQ( ( *declared )[Vector2i( 0, 3 )], Color( 0, 0, 255 ) );
    EXPECT_EQ( ( *declared )[Vector2i( 0, 2 )], Color( 255, 0, 0 ) );
    EXPECT_EQ( ( *declared )[Vector2i( 0, 1 )], Color( 255, 0, 0 ) );
    for ( int y = 0; y < 4; ++y )
        EXPECT_EQ( ( *declared )[Vector2i( 1, y )], y == 1 ? Color::black() : Color::transparent() ) << y;
}

// geometry that an element does not read in its attributes or style, transform none and transform-origin of zeros or without a transform change nothing,
// transform none in style replaces the transform attribute, and empty shapes whose style gives them no size draw nothing
TEST( MRIOExtras, SvgRasterizeIgnoredGeometry )
{
    const auto draw = [] ( const std::string& shapes )
    {
        return rasterize( R"svg(<svg viewBox="0 0 8 2"><defs><rect id="r" width="2" height="2"/></defs>)svg" + shapes + "</svg>", { 32, 8 } );
    };
    const auto plain = draw( R"svg(<circle cx="1" cy="1" r="1"/><line x1="2" y1="1" x2="4" y2="1" stroke="#000"/><rect x="4" width="2" height="2" transform="rotate(5)"/>)svg"
        R"svg(<use href="#r" x="6"/>)svg" );
    ASSERT_TRUE( plain ) << plain.error();
    EXPECT_EQ( ( *plain )[Vector2i( 28, 4 )], Color::black() );
    const auto styled = draw( R"svg(<circle cx="1" cy="1" r="1" width="50%" style="width: 10px; transform: none" transform-origin="1 1"/>)svg"
        R"svg(<g transform="scale(1)" style="transform-origin: 0px 0px"><line x1="2" y1="1" x2="4" y2="1" stroke="#000" style="x: 1px; x1: 3px"/></g>)svg"
        R"svg(<rect x="4" width="2" height="2" transform="rotate(5)" transform-origin="0 0" style="r: 2px"/>)svg"
        R"svg(<use href="#r" x="6" width="100%" transform="translate(9)" style="width: 100%; transform: none"/>)svg"
        R"svg(<rect style="transform: scale(2)"/><path d="" style="transform: scale(2)"/><circle style="cx: 5px"/><g style="transform-origin: center"/>)svg" );
    ASSERT_TRUE( styled ) << styled.error();
    EXPECT_TRUE( styled->pixels == plain->pixels );
}

// linear and radial gradients span the bounding box of the filled shape, and the end colors spread beyond the ends
TEST( MRIOExtras, SvgRasterizeGradients )
{
    const auto row = [] ( const std::string& svg, int n )
    {
        std::vector<int> res;
        if ( const auto image = rasterize( svg, { n, 1 } ) )
            for ( int x = 0; x < n; ++x )
                res.push_back( ( *image )[Vector2i( x, 0 )].r );
        return res;
    };
    // the pixel centers at 1/8, 3/8, 5/8 and 7/8 of the way
    EXPECT_EQ( row( R"svg(<svg viewBox="0 0 4 1"><linearGradient id="g"><stop stop-color="#000"/><stop offset="1" stop-color="#fff"/></linearGradient>)svg"
        R"svg(<rect width="4" height="1" fill="url(#g)"/></svg>)svg", 4 ), std::vector<int>( { 32, 96, 159, 223 } ) );
    EXPECT_EQ( row( R"svg(<svg viewBox="0 0 4 1"><defs><linearGradient id="g" x1="25%" x2="75%"><stop offset="0%" stop-color="#000"/><stop offset="100%" stop-color="#fff"/>)svg"
        R"svg(</linearGradient></defs><g transform="translate(-4)"><rect x="4" width="4" height="1" fill="url(#g)"/></g></svg>)svg", 4 ), std::vector<int>( { 0, 64, 191, 255 } ) );

    // before the start is the first stop, even if more stops are at offset 0
    EXPECT_EQ( row( R"svg(<svg viewBox="0 0 4 1"><linearGradient id="g" x1="0.5"><stop stop-color="#f00"/><stop stop-color="#00f"/><stop offset="1" stop-color="#0f0"/></linearGradient>)svg"
        R"svg(<rect width="4" height="1" fill="url(#g)"/></svg>)svg", 4 ), std::vector<int>( { 255, 255, 0, 0 } ) );

    // top to bottom over a box twice as high as wide, in an image whose rows go from bottom to top
    const auto vertical = rasterize( R"svg(<svg viewBox="0 0 1 2"><linearGradient id="g" x2="0" y2="1"><stop stop-color="#000"/><stop offset="1" stop-color="#fff"/></linearGradient>)svg"
        R"svg(<rect width="1" height="2" fill="url(#g)"/></svg>)svg", { 2, 4 } );
    ASSERT_TRUE( vertical ) << vertical.error();
    for ( int y = 0; y < 4; ++y )
        EXPECT_EQ( ( *vertical )[Vector2i( 0, y )].r, std::vector<int>( { 223, 159, 96, 32 } )[y] );

    // white in the center, darker by the distance from it relative to the radius
    const auto radial = rasterize( R"svg(<svg viewBox="0 0 3 3"><radialGradient id="g" fx="50%" fy="0.5"><stop stop-color="#fff"/><stop offset="1" stop-color="#000"/></radialGradient>)svg"
        R"svg(<rect width="3" height="3" fill="url(#g)"/></svg>)svg", { 3, 3 } );
    ASSERT_TRUE( radial ) << radial.error();
    EXPECT_EQ( ( *radial )[Vector2i( 1, 1 )], Color::white() );
    EXPECT_EQ( ( *radial )[Vector2i( 1, 0 )], Color( 85, 85, 85 ) );
    EXPECT_EQ( ( *radial )[Vector2i( 0, 0 )], Color( 15, 15, 15 ) );

    // a stop styled with opacity, a single stop and a gradient of zero length have one color; a plain fill of a child replaces the inherited gradient
    const auto solid = rasterize( R"svg(<svg viewBox="0 0 3 1"><linearGradient id="g" x2="0"><stop style="stop-color: #f00; stop-opacity: 0.5"/></linearGradient>)svg"
        R"svg(<g fill="url(#g)"><rect width="1" height="1"/><rect x="1" width="1" height="1" fill="#00f"/></g>)svg"
        R"svg(<linearGradient id="z" x2="0"><stop stop-color="#000"/><stop offset="1" stop-color="#0f0"/></linearGradient><rect x="2" width="1" height="1" fill="url(#z)"/></svg>)svg", { 3, 1 } );
    ASSERT_TRUE( solid ) << solid.error();
    EXPECT_EQ( ( *solid )[Vector2i( 0, 0 )], Color( 255, 0, 0, 128 ) );
    EXPECT_EQ( ( *solid )[Vector2i( 1, 0 )], Color::blue() );
    EXPECT_EQ( ( *solid )[Vector2i( 2, 0 )], Color::green() );

    // a length or radius so small that the inverse transform overflows has the last color too; sRGB interpolation overrides an inherited other one
    const auto tiny = rasterize( R"svg(<svg viewBox="0 0 2 1"><g color-interpolation="linearRGB"><linearGradient id="l" x2="1e-20" color-interpolation="sRGB"><stop stop-color="#000"/><stop offset="1" stop-color="#0f0"/></linearGradient></g>)svg"
        R"svg(<radialGradient id="r" r="1e-20"><stop stop-color="#000"/><stop offset="1" stop-color="#0f0"/></radialGradient>)svg"
        R"svg(<rect width="1" height="1" fill="url(#l)"/><rect x="1" width="1" height="1" fill="url(#r)"/></svg>)svg", { 2, 1 } );
    ASSERT_TRUE( tiny ) << tiny.error();
    EXPECT_EQ( ( *tiny )[Vector2i( 0, 0 )], Color::green() );
    EXPECT_EQ( ( *tiny )[Vector2i( 1, 0 )], Color::green() );
}

// elements and attributes that would be drawn wrong give errors
TEST( MRIOExtras, SvgRasterizeUnsupported )
{
    const auto draw = [] ( const std::string& shapes )
    {
        return rasterize( R"(<svg viewBox="0 0 2 1">)" + shapes + "</svg>", { 2, 1 } );
    };
    const std::pair<std::string, std::string> errors[] = {
        { "<g><svg/></g>", "Unsupported SVG element svg" },
        { "<switch/>", "Unsupported SVG element switch" },
        { "<foreignObject/>", "Unsupported SVG element foreignObject" },
        { "<text>a</text>", "Unsupported SVG element text" },
        { "<defs><style>rect { fill: red }</style></defs>", "Unsupported SVG element style" },
        { R"svg(<rect width="1" height="1" fill="url(#g)"/>)svg", "Unsupported paint url(#g)" },
        { R"svg(<rect id="g" width="1" height="1" fill="url(#g)"/>)svg", "Unsupported paint url(#g)" },
        { R"svg(<linearGradient id="g"/><rect width="1" height="1" fill="url(#g) #f00"/>)svg", "Unsupported paint url(#g) #f00" },
        { R"svg(<linearGradient id="g"/><path d="M0 0L1 0" stroke="url(#g)"/>)svg", "Unsupported paint url(#g)" },
        { R"svg(<linearGradient id="g" gradientUnits="userSpaceOnUse"/><rect width="1" height="1" fill="url(#g)"/>)svg", "Unsupported SVG attribute gradientUnits" },
        { R"svg(<linearGradient id="g" gradientTransform="scale(2)"/><rect width="1" height="1" fill="url(#g)"/>)svg", "Unsupported SVG attribute gradientTransform" },
        { R"svg(<linearGradient id="g" spreadMethod="reflect"/><rect width="1" height="1" fill="url(#g)"/>)svg", "Unsupported SVG attribute spreadMethod" },
        { R"svg(<linearGradient id="g" href="#h"/><rect width="1" height="1" fill="url(#g)"/>)svg", "Unsupported SVG attribute href" },
        { R"svg(<radialGradient id="g" fx="0"><stop/></radialGradient><rect width="1" height="1" fill="url(#g)"/>)svg", "Unsupported SVG attribute fx" },
        { R"svg(<radialGradient id="g"><stop stop-color="currentColor"/></radialGradient><rect width="1" height="1" fill="url(#g)"/>)svg", "Unsupported paint currentColor" },
        { R"svg(<linearGradient id="g" color-interpolation="linearRGB"/><rect width="1" height="1" fill="url(#g)"/>)svg", "Unsupported SVG attribute color-interpolation" },
        { R"svg(<linearGradient id="g" color-interpolation="sRGB" style="color-interpolation: linearRGB"/><rect width="1" height="1" fill="url(#g)"/>)svg", "Unsupported SVG attribute color-interpolation" },
        { R"svg(<defs color-interpolation="linearRGB"><linearGradient id="g" color-interpolation="inherit"/></defs><rect width="1" height="1" fill="url(#g)"/>)svg", "Unsupported SVG attribute color-interpolation" },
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
        { R"svg(<g id="a"><use href="#a"/></g>)svg", "SVG use references form a cycle" },
        { R"svg(<defs><use id="a" href="#b"/><use id="b" href="#a"/></defs><use href="#a"/>)svg", "SVG use references form a cycle" },
        { R"svg(<defs><symbol id="a"><rect width="1" height="1"/></symbol></defs><use href="#a"/>)svg", "Unsupported SVG element symbol" },
        { R"svg(<use href="other.svg#a"/>)svg", "Unsupported SVG use reference other.svg#a" },
        { R"(<path d="M0 0L3e7 0" stroke="#000"/>)", "SVG coordinates out of range" },
        { R"(<path d="M0 0L1 0" stroke="#000" stroke-width="1e9"/>)", "SVG coordinates out of range" },
        { R"(<path d="M0 0Lnan 0" stroke="#000"/>)", "SVG coordinates out of range" },
        { R"(<path d="M0 0 A nan 1 0 0 1 1 0"/>)", "SVG coordinates out of range" },
        { R"(<path d="M0 0 A inf 1 0 0 1 1 0"/>)", "SVG coordinates out of range" },
        { R"(<path d="M0 0 A1 1 nan 0 1 1 0"/>)", "SVG coordinates out of range" },
        { R"(<path d="M0 0 C nan 0 1 1 2 0"/>)", "SVG coordinates out of range" },
        // FreeType's rasterizer never ends on an edge of 32768 pixels or longer, as in this fill or the caps of this stroke
        { R"(<path d="M0 10 L32800 11 L0 12 Z"/>)", "SVG coordinates out of range" },
        { R"(<path d="M30 30 L34 33" stroke="#000" stroke-width="60000"/>)", "SVG coordinates out of range" },
        { R"svg(<path d="M0 0.5H2" stroke="#000" transform="scale(2 1)"/>)svg", "Unsupported SVG stroke under non-uniform scale or skew" },
        { R"svg(<path d="M0 0.5H2" stroke="#000" transform="skewX(10)"/>)svg", "Unsupported SVG stroke under non-uniform scale or skew" },
        { R"(<path d="M0 0.5H2" stroke="#000" stroke-width="0.5mm"/>)", "Invalid stroke-width 0.5mm" },
        { R"(<g opacity="50%"/>)", "Invalid opacity 50%" },
        { R"(<rect width="50%" height="1"/>)", "Failed to parse number 50%" },
        { R"(<circle r="2mm"/>)", "Failed to parse number 2mm" },
        { R"svg(<defs><rect id="a" width="1" height="1"/></defs><use href="#a" x="1em"/>)svg", "Failed to parse number 1em" },
        { R"(<g stroke-dasharray="1px 2em"/>)", "Invalid stroke-dasharray 1px 2em" },
        // non-finite numbers would draw nothing, an opaque element or a solid line
        { R"(<rect width="1" height="1" fill-opacity="nan"/>)", "Invalid fill-opacity nan" },
        { R"(<g opacity="nan"/>)", "Invalid opacity nan" },
        { R"(<g stroke-dashoffset="inf"/>)", "Invalid stroke-dashoffset inf" },
        { R"(<g stroke-miterlimit="nan"/>)", "Invalid stroke-miterlimit nan" },
        { R"(<g stroke-dasharray="1 inf"/>)", "Invalid stroke-dasharray 1 inf" },
        // invalid in SVG, where browsers ignore them; unknown keywords would draw the default instead of the inherited value
        { R"(<g stroke-width="-1"/>)", "Invalid stroke-width -1" },
        { R"(<g style="stroke-miterlimit: 0.5"/>)", "Invalid stroke-miterlimit 0.5" },
        { R"(<g fill-rule="even-odd"/>)", "Invalid fill-rule even-odd" },
        { R"(<g style="stroke-linecap: rounded"/>)", "Invalid stroke-linecap rounded" },
        { R"(<g stroke-linejoin="miter-clip"/>)", "Invalid stroke-linejoin miter-clip" },
        { R"(<rect width="1" height="1" fill=""/>)", "Invalid fill" },
        { R"(<g stroke-width=" "/>)", "Invalid stroke-width" },
        // opacity is not inherited, so inherit would need the opacity of the parent
        { R"(<g opacity="inherit"/>)", "Invalid opacity inherit" },
        // negative sizes and radii are errors in SVG, while a rect would be mirrored or draw loops at its corners
        { R"(<circle r="-2"/>)", "Invalid r -2" },
        { R"(<rect x="-2" y="-2" width="4" height="4" rx="-1"/>)", "Invalid rx -1" },
        { R"(<ellipse rx="1" ry="-1"/>)", "Invalid ry -1" },
        { R"(<rect x="1" width="-1" height="1"/>)", "Invalid width -1" },
        { R"(<rect width="1" height="-1"/>)", "Invalid height -1" },
        // FreeType can leave holes in strokes reaching the center of a circle or an ellipse, and in rect strokes wider than the smaller size and within 2% of the larger one
        { R"(<circle r="0.5" fill="none" stroke="#000" stroke-width="2"/>)", "Unsupported SVG stroke wider than its shape" },
        { R"(<ellipse rx="7" ry="5" fill="none" stroke="#000" stroke-width="14"/>)", "Unsupported SVG stroke wider than its shape" },
        { R"(<ellipse rx="1.4" ry="1" fill="none" stroke="#000" stroke-width="2.79"/>)", "Unsupported SVG stroke wider than its shape" },
        { R"(<rect width="2" height="2" stroke="#000" stroke-width="3"/>)", "Unsupported SVG stroke wider than its shape" },
        { R"(<rect width="4" height="4" rx="2" stroke="#000" stroke-width="6"/>)", "Unsupported SVG stroke wider than its shape" },
        { R"(<rect width="4" height="2" stroke="#000" stroke-width="3.95"/>)", "Unsupported SVG stroke wider than its shape" },
        // a style declaration shows an element hidden by its attribute
        { R"svg(<rect width="1" height="1" display="none" style="display: inline; fill: url(#g)"/>)svg", "Unsupported paint url(#g)" },
        // SVG 2 geometry properties of the element and transform other than none in style would replace the attributes, also of an empty shape given a size,
        // and transform-origin other than zeros would move a transformed element, where a single value is followed by center and inherit takes the unknown origin of the parent
        { R"(<circle cx="1" cy="1" style="r: 1px"/>)", "Unsupported SVG style property r" },
        { R"(<ellipse rx="1" style="ry: 1px"/>)", "Unsupported SVG style property ry" },
        { R"(<rect width="1" height="1" style="width: 2px"/>)", "Unsupported SVG style property width" },
        { R"(<rect width="1" height="1" style="rx: 1px"/>)", "Unsupported SVG style property rx" },
        { R"svg(<path style="d: path('M0 0H1V1Z')"/>)svg", "Unsupported SVG style property d" },
        { R"svg(<defs><rect id="a" width="1" height="1"/></defs><use href="#a" style="x: 1px"/>)svg", "Unsupported SVG style property x" },
        { R"svg(<g style="transform: rotate(45deg)"/>)svg", "Unsupported SVG style property transform" },
        { R"svg(<rect width="1" height="1" style="transform: none; transform: scale(2)"/>)svg", "Unsupported SVG style property transform" },
        { R"svg(<rect width="1" height="1" transform="rotate(45)" transform-origin="0.5 0.5"/>)svg", "Unsupported SVG attribute transform-origin" },
        { R"svg(<g transform="scale(2)" style="transform-origin: center"/>)svg", "Unsupported SVG attribute transform-origin" },
        { R"svg(<rect width="1" height="1" transform="scale(2)" transform-origin="0"/>)svg", "Unsupported SVG attribute transform-origin" },
        { R"svg(<rect width="1" height="1" transform="scale(2)" style="transform-origin: inherit"/>)svg", "Unsupported SVG attribute transform-origin" },
    };
    for ( const auto& [shapes, error] : errors )
    {
        const auto image = draw( shapes );
        ASSERT_FALSE( image ) << shapes;
        EXPECT_EQ( image.error(), error );
    }

    const std::pair<std::string, std::string> roots[] = {
        { R"(<svg viewBox="0 0 2 1" preserveAspectRatio="none"/>)", "Unsupported SVG attribute preserveAspectRatio" },
        // negative sizes give no view box
        { R"(<svg viewBox="0 0 -2 1"/>)", "Empty SVG view box" },
        { R"(<svg width="2" height="-1"/>)", "Empty SVG view box" },
    };
    for ( const auto& [root, error] : roots )
    {
        const auto invalid = rasterize( root, { 2, 2 } );
        ASSERT_FALSE( invalid ) << root;
        EXPECT_EQ( invalid.error(), error );
    }

    // the size of the root is ignored when it has a view box, also in style, and px is the default unit of geometry
    const auto percentRoot = rasterize( R"(<svg width="100%" height="100%" viewBox="0 0 2 1" style="width: 1em; height: 1em"><rect width="1px" height="1"/></svg>)", { 2, 1 } );
    ASSERT_TRUE( percentRoot ) << percentRoot.error();
    EXPECT_EQ( ( *percentRoot )[Vector2i( 0, 0 )], Color::black() );

    const std::pair<Vector2i, std::string> resolutions[] = {
        { { 0, 1 }, "Invalid image resolution" },
        { { -1, 10 }, "Invalid image resolution" },
        { { 32768, 1 }, "Image resolution above 32767" },
        { { 1, 32768 }, "Image resolution above 32767" },
    };
    for ( const auto& [res, error] : resolutions )
    {
        const auto invalid = rasterize( R"(<svg viewBox="0 0 2 1"/>)", res );
        ASSERT_FALSE( invalid ) << res.x << " " << res.y;
        EXPECT_EQ( invalid.error(), error );
    }

    // use can multiply the drawn elements beyond any limit: here 10^6 empty groups
    std::string fanOut = R"(<defs><g id="g0"/>)";
    for ( int i = 1; i <= 6; ++i )
    {
        fanOut += "<g id=\"g" + std::to_string( i ) + "\">";
        for ( int j = 0; j < 10; ++j )
            fanOut += "<use href=\"#g" + std::to_string( i - 1 ) + "\"/>";
        fanOut += "</g>";
    }
    const auto tooMany = draw( fanOut + R"(</defs><use href="#g6"/>)" );
    ASSERT_FALSE( tooMany );
    EXPECT_EQ( tooMany.error(), "SVG has too many elements to draw" );

    // a is a group, currentColor is black, default values and px are supported, hidden elements are not drawn even if they are unsupported or have invalid properties,
    // and an empty declaration does not show them; text without content, an empty path, a symbol not drawn by use and geometry in the style of a group
    // or of an element that is not drawn draw nothing; a fill is right under any transform
    const auto image = draw( R"svg(<a paint-order="fill stroke" mix-blend-mode="normal"><rect width="1" height="2" transform="scale(1 0.5)" fill="currentColor" stroke-width="1px")svg"
        R"( style="stroke-dasharray: none; mask: none; marker: none; vector-effect: none"/></a>)"
        R"(<rect x="1" width="1" height="1" display="none"/><g style="display: none"><text>a</text></g><use display="none"/>)"
        R"svg(<rect x="1" width="1" height="1" display="none" fill="url(#g)"/><g display="none" stroke-width="-1"><rect x="1" width="1" height="1"/></g>)svg"
        R"svg(<rect x="1" width="1" height="1" fill="url(#g)" style="display: none"/><rect x="1" width="1" height="1" style="fill: url(#g); display: none"/>)svg"
        R"(<rect x="1" width="1" height="1" display="none" style="display: "/><circle cx="1.5" cy="0.5" style="r: 0.5px; display: none"/>)"
        R"svg(<g display="none" style="transform: rotate(45deg); transform-origin: center"/><g display="none" transform="scale(2)" transform-origin="1 1"/><g style="x: 1px; width: 2px"/>)svg"
        R"svg(<text/><path d="" fill="url(#g)"/><symbol id="s" style="width: 1px"><rect width="2" height="1"/></symbol><clipPath style="transform: scale(2)"/>)svg" );
    ASSERT_TRUE( image ) << image.error();
    EXPECT_EQ( ( *image )[Vector2i( 0, 0 )], Color::black() );
    EXPECT_EQ( ( *image )[Vector2i( 1, 0 )], Color::transparent() );
}

TEST( MRIOExtras, SvgRasterizeDashes )
{
    // a stroke through the only row of pixels, dash ends are on pixel borders; alpha of at least hi is '#', at most lo is '.', otherwise '?'
    const auto row = [] ( const std::string& stroke, int lo = 0, int hi = 255 )
    {
        const auto image = rasterize( R"svg(<svg viewBox="0 0 10 1"><path stroke="#000" )svg" + stroke + "/></svg>", { 10, 1 } );
        if ( !image )
            return image.error();
        std::string res;
        for ( const auto& c : image->pixels )
            res += c.a >= hi ? '#' : c.a <= lo ? '.' : '?';
        return res;
    };
    EXPECT_EQ( row( R"(d="M0 0.5H8" stroke-dasharray="2")" ), "##..##...." );
    EXPECT_EQ( row( R"(d="M0 0.5H8" stroke-dasharray="2 2" stroke-dashoffset="1")" ), "#..##..#.." );
    EXPECT_EQ( row( R"(d="M0 0.5H8" stroke-dasharray="2,2" stroke-dashoffset="-1")" ), ".##..##..." );
    EXPECT_EQ( row( R"(d="M0 0.5H8" style="stroke-dasharray: 1, 2, 3")" ), "#..###.#.." );
    EXPECT_EQ( row( R"(d="M0 0.5H8" stroke-dasharray="0 0")" ), "########.." );
    // a zero-length dash at the start is a dot of round caps, and no dash starts at the end of a path
    EXPECT_EQ( row( R"(d="M0.5 .5H9.5" stroke-linecap="round" stroke-dasharray="0 3")", 15, 129 ), "#..#..#..." );
    EXPECT_EQ( row( R"(d="M1 .5H9" stroke-linecap="round" stroke-dasharray="2")", 15, 129 ), "?##??##?.." );

    // the pattern goes on through the vertices of a polyline, and its lengths are transformed as the stroke width
    const auto image = rasterize( R"svg(<svg viewBox="0 0 16 2"><g transform="scale(2)"><polyline points="0 0.5 3 0.5 3 0.5 8 0.5" stroke="#000" stroke-dasharray="1"/></g></svg>)svg", { 16, 2 } );
    ASSERT_TRUE( image ) << image.error();
    for ( int x = 0; x < 16; ++x )
        EXPECT_EQ( ( *image )[Vector2i( x, 1 )].a, x % 4 < 2 ? 255 : 0 ) << x;
}

// a miter limit beyond the range of FreeType's fixed-point format still gives miter joins
TEST( MRIOExtras, SvgRasterizeMiterLimit )
{
    const auto image = rasterize( R"(<svg viewBox="0 0 8 8"><path d="M1 7V1H7" fill="none" stroke="#000" stroke-width="2" stroke-miterlimit="1e30"/></svg>)", { 8, 8 } );
    ASSERT_TRUE( image ) << image.error();
    // the tip of the miter at the top-left corner
    EXPECT_EQ( ( *image )[Vector2i( 0, 7 )], Color::black() );
}

// an icon as exported from Figma, whose clip path covers the whole icon
TEST( MRIOExtras, SvgRasterizeFigmaIcon )
{
    const auto image = rasterize( R"svg(<svg width="24" height="24" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg"><g clip-path="url(#clip0)"><path d="M4 4H20V20H4Z" fill="#1C9C01"/></g>)svg"
        R"(<defs><clipPath id="clip0"><rect width="24" height="24" fill="white"/></clipPath></defs></svg>)", { 24, 24 } );
    ASSERT_TRUE( image ) << image.error();
    EXPECT_EQ( ( *image )[Vector2i( 12, 12 )], Color( 0x1C, 0x9C, 0x01 ) );
    EXPECT_EQ( ( *image )[Vector2i( 0, 0 )], Color::transparent() );
}

#endif

} // namespace MR
#endif
