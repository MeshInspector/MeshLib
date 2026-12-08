#include <MRIOExtras/MRSvg.h>
#ifndef MRIOEXTRAS_NO_XML
#include <MRMesh/MRPolyline.h>
#include <MRMesh/MRUniqueTemporaryFolder.h>
#include <gtest/gtest.h>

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
        const auto svg = R"(<svg viewBox="0 0 24 24"><path d=")" + d + R"("/></svg>)";
        const auto loaded = LinesLoad::fromSvg( svg.data(), svg.size() );
        ASSERT_TRUE( loaded ) << loaded.error();
        EXPECT_EQ( loaded->topology.numValidVerts(), numVerts ) << d;
        for ( const auto& p : loaded->points )
            EXPECT_TRUE( std::isfinite( p.x ) && std::isfinite( p.y ) ) << d;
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

// a rect starts at ( x + rx, y ) and goes in +x direction as its equivalent path in SVG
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
}

// shapes without their geometry attributes or with empty ones are empty
TEST( MRIOExtras, SvgMissingAttributes )
{
    const std::string svg = R"(<svg viewBox="0 0 1 1"><path/><path d=""/><path d=" "/><polygon/><polyline/><polygon points=""/><polyline points=" "/></svg>)";
    const auto loaded = LinesLoad::fromSvg( svg.data(), svg.size() );
    ASSERT_TRUE( loaded ) << loaded.error();
    EXPECT_EQ( loaded->topology.numValidVerts(), 0 );
}

} // namespace MR
#endif
