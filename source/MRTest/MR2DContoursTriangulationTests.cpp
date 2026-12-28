#include <MRMesh/MR2DContoursTriangulation.h>
#include <MRMesh/MRCutTrianglePredicates.h>
#include <MRMesh/MRMesh.h>
#include <MRMesh/MRBox.h>
#include <MRMesh/MRContour.h>
#include <MRMesh/MRVector2.h>
#include <MRMesh/MRConstants.h>
#include <MRMesh/MRTorus.h>
#include <MRMesh/MRExtractIsolines.h>
#include <MRMesh/MRAffineXf3.h>
#include <MRMesh/MRRegionBoundary.h>
#include <MRMesh/MRRingIterator.h>
#include <MRMesh/MRMeshFillHole.h>
#include <MRMesh/MR2to3.h>
#include <MRMesh/MRPrecisePredicates2.h>
#include <MRMesh/MRPrecisePredicates3.h>
#include <MRSymbolMesh/MRSymbolMesh.h>
#include <gtest/gtest.h>
#include <chrono>
#include <algorithm>
#include <vector>
#include <functional>
#include <cstdio>
#include <cmath>
#include <limits>
#include <set>

namespace MR
{

TEST( MRMesh, PlanarTriangulation )
{
    // Create a quadrangle with three points on a straight line
    Contour2f cont;
    cont.push_back( Vector2f( 1.f, 0.f ) );
    cont.push_back( Vector2f( 0.f, 0.f ) );
    cont.push_back( Vector2f( 0.f, 1.f ) );
    cont.push_back( Vector2f( 0.f, 2.f ) );
    cont.push_back( Vector2f( 1.f, 0.f ) );

    Mesh mesh = PlanarTriangulation::triangulateContours( { cont } );
    mesh.pack();
    EXPECT_TRUE( mesh.topology.lastValidFace() == 1_f );
    // Must not contain degenerate faces
    EXPECT_TRUE( mesh.triangleAspectRatio( 0_f ) < 10.0f );
    EXPECT_TRUE( mesh.triangleAspectRatio( 1_f ) < 10.0f );
}

TEST( MRMesh, PlanarTriangulationWindingAndIntersections )
{
    // signed crossing number, independent of the sweep line internals
    auto windingOracle = [] ( const Contours2f& conts, const Vector2f& p )
    {
        int w = 0;
        for ( const auto& cont : conts )
        {
            for ( size_t i = 0; i + 1 < cont.size(); ++i )
            {
                const auto& a = cont[i];
                const auto& b = cont[i + 1];
                if ( a.y <= p.y && b.y > p.y && cross( b - a, p - a ) > 0 )
                    ++w;
                else if ( b.y <= p.y && a.y > p.y && cross( b - a, p - a ) < 0 )
                    --w;
            }
        }
        return w;
    };

    // checks each face's winding against the oracle at the face centroid (a mismatch means the face
    // straddles two winding regions, e.g. if a Delone flip crossed a contour edge), then total areas per winding
    auto checkWinding = [&] ( const Contours2f& conts, const Mesh& mesh, const Vector<int, FaceId>& faceWinding,
        double expectedArea1, double expectedArea2 )
    {
        ASSERT_EQ( faceWinding.size(), mesh.topology.faceSize() );
        double areaByWinding[3] = {};
        for ( auto f : mesh.topology.getValidFaces() )
        {
            const int w = faceWinding[f];
            EXPECT_EQ( w, windingOracle( conts, to2dim( mesh.triCenter( f ) ) ) );
            ASSERT_TRUE( w == 1 || w == 2 );
            areaByWinding[w] += mesh.area( f );
        }
        EXPECT_NEAR( areaByWinding[1], expectedArea1, 1e-4 );
        EXPECT_NEAR( areaByWinding[2], expectedArea2, 1e-4 );
    };

    {
        // two overlapping ccw squares [0,2]^2 and [1,3]^2: the [1,2]^2 overlap has winding number 2, the rest of the union 1
        const Contours2f conts =
        {
            { { 0.f, 0.f }, { 2.f, 0.f }, { 2.f, 2.f }, { 0.f, 2.f }, { 0.f, 0.f } },
            { { 1.f, 1.f }, { 3.f, 1.f }, { 3.f, 3.f }, { 1.f, 3.f }, { 1.f, 1.f } }
        };

        PlanarTriangulation::IntersectionsMap interMap;
        Vector<int, FaceId> faceWinding;
        const Mesh mesh = PlanarTriangulation::triangulateContours( conts,
            { .outFaceWinding = &faceWinding, .outInterMap = &interMap } );

        // squares' edges cross at (2,1) and (1,2); each crossing vertex interpolates both of its source edges
        EXPECT_EQ( interMap.shift, size_t( 8 ) );
        ASSERT_EQ( interMap.map.size(), size_t( 2 ) );
        for ( size_t i = 0; i < interMap.map.size(); ++i )
        {
            const auto& info = interMap.map[i];
            ASSERT_TRUE( info.isIntersection() );
            const auto p = to2dim( mesh.points[VertId( interMap.shift + i )] );
            const auto l = ( 1 - info.lRatio ) * to2dim( mesh.points[info.lOrg] ) + info.lRatio * to2dim( mesh.points[info.lDest] );
            const auto u = ( 1 - info.uRatio ) * to2dim( mesh.points[info.uOrg] ) + info.uRatio * to2dim( mesh.points[info.uDest] );
            EXPECT_LE( ( l - p ).length(), 1e-6f );
            EXPECT_LE( ( u - p ).length(), 1e-6f );
        }

        checkWinding( conts, mesh, faceWinding, 6.0, 1.0 ); // union 7 = 6 + the [1,2]^2 overlap
    }

    {
        // long thin overlap strip [0,10]x[0,0.3] (winding 2) with a far midpoint vertex below: if Delone flips
        // ran here, they would cross the strip's long boundary edges and smear face winding
        const Contours2f conts =
        {
            { { 0.f, -2.f }, { 5.f, -2.f }, { 10.f, -2.f }, { 10.f, 0.3f }, { 0.f, 0.3f }, { 0.f, -2.f } },
            { { -1.f, 0.f }, { 11.f, 0.f }, { 11.f, 2.f }, { -1.f, 2.f }, { -1.f, 0.f } }
        };

        Vector<int, FaceId> faceWinding;
        const Mesh mesh = PlanarTriangulation::triangulateContours( conts, { .outFaceWinding = &faceWinding } );

        checkWinding( conts, mesh, faceWinding, 41.0, 3.0 ); // areas 23 + 24 with the strip counted once per winding
    }
}

TEST( MRMesh, PlanarTriangulationCacheReuse )
{
    // stale state left in a cache would show up as a difference from the cache-less run
    auto square = [] ( float x, float y, float s, bool ccw )
    {
        Contour2f c{ { x, y }, { x + s, y }, { x + s, y + s }, { x, y + s }, { x, y } };
        if ( !ccw )
            std::reverse( c.begin(), c.end() );
        return c;
    };
    const std::vector<Contours2f> inputs{
        { square( 0.f, 0.f, 1.f, true ) },                                    // one square
        { square( 0.f, 0.f, 3.f, true ), square( 1.f, 1.f, 1.f, false ) },    // a square with a hole in it
        { square( 0.f, 0.f, 1.f, true ) },                                    // the first input again
        { square( 0.f, 0.f, 2.f, true ), square( 5.f, 0.f, 1.f, true ) },     // two disjoint squares
    };
    auto cache = PlanarTriangulation::makeSweepLineCache();
    for ( const auto& conts : inputs )
    {
        const auto fresh = PlanarTriangulation::triangulateDisjointContours( conts );
        const auto cached = PlanarTriangulation::triangulateDisjointContours( conts, cache.get() );
        ASSERT_TRUE( fresh.has_value() );
        ASSERT_TRUE( cached.has_value() );
        EXPECT_EQ( fresh->topology.numValidVerts(), cached->topology.numValidVerts() );
        EXPECT_EQ( fresh->topology.numValidFaces(), cached->topology.numValidFaces() );
        EXPECT_EQ( fresh->topology.undirectedEdgeSize(), cached->topology.undirectedEdgeSize() );
        ASSERT_EQ( fresh->points.size(), cached->points.size() );
        for ( VertId v( 0 ); v < fresh->points.size(); ++v )
            EXPECT_EQ( fresh->points[v], cached->points[v] );
        EXPECT_EQ( fresh->area(), cached->area() );
    }
}

TEST( MRMesh, PlanarTriangulationMeshSpace )
{
    // a square boundary lying on a plane tilted off all axes, triangulated in its own 3d space
    const Vector3f normal = Vector3f( 1.f, 2.f, 3.f ).normalized();
    Vector3f u = cross( normal, Vector3f::plusX() );
    if ( u.lengthSq() < 1e-6f )
        u = cross( normal, Vector3f::plusY() );
    u = u.normalized();
    const Vector3f w = cross( normal, u );

    const Vector3f center( 10.f, -5.f, 2.f );
    const std::vector<Vector3f> corners = { center - u - w, center + u - w, center + u + w, center - u + w };

    Mesh mesh;
    const EdgeId e0 = mesh.addSeparateEdgeLoop( corners );
    const EdgeLoop loop = trackRightBoundaryLoop( mesh.topology, e0 );
    ASSERT_GE( loop.size(), size_t( 3 ) );

    const auto res = PlanarTriangulation::triangulateDisjointContours( mesh, EdgeLoops{ loop }, normal );
    ASSERT_TRUE( res.has_value() );
    const Mesh& patch = *res;

    EXPECT_EQ( patch.topology.numValidFaces(), 2 ); // convex quad -> 2 triangles

    // output vertices keep the exact mesh coordinates (no projection round-trip)
    for ( const EdgeId e : loop )
    {
        const Vector3f src = mesh.orgPnt( e );
        float best = std::numeric_limits<float>::max();
        for ( auto vId : patch.topology.getValidVerts() )
            best = std::min( best, ( patch.points[vId] - src ).length() );
        EXPECT_LE( best, 1e-4f );
    }

    // output faces are oriented consistently with the input loop's winding around +normal (validates the dominant-axis parity)
    Vector3f loopNormal;
    for ( const EdgeId e : loop )
        loopNormal += cross( mesh.orgPnt( e ), mesh.destPnt( e ) );
    const float inSign = dot( loopNormal, normal );
    for ( auto f : patch.topology.getValidFaces() )
        EXPECT_GT( inSign * dot( patch.normal( f ), normal ), 0.f );
}

namespace
{
// circle of n points (closed: first == last)
Contour2d circle( int n, double r, const Vector2d& center )
{
    Contour2d cont;
    cont.reserve( n + 1 );
    for ( int i = 0; i < n; ++i )
    {
        const double a = 2.0 * PI * i / n;
        cont.push_back( center + Vector2d( r * std::cos( a ), r * std::sin( a ) ) );
    }
    cont.push_back( cont.front() );
    return cont;
}
}

TEST( MRMesh, PlanarTriangulationMergeSame1 )
{
    Contours2d conts( 2 );
    conts[0] = circle( 10, 20, Vector2d( 100, 100 ) );
    conts[1] =
    {
        {0.0,0.0},
        {0.0,0.0},

        {5.0,10.0},
        {15.0,15.0},
        {20.0,5.0},

        {0.0,0.0},
        {0.0,0.0}
    };
    auto mesh = PlanarTriangulation::triangulateContours( conts );
    EXPECT_NEAR( mesh.area(), -calcOrientedArea( conts[0] ) + calcOrientedArea( conts[1] ), 1e-3 );
}

TEST( MRMesh, PlanarTriangulationMergeSame2 )
{
    Contours2d conts( 2 );
    conts[0] = circle( 10, 20, Vector2d( 100, 100 ) );
    conts[1] =
    {
        {0.0,0.0},
        {0.0,0.0},
        {0.0,0.0},
        {0.0,0.0}
    };
    auto mesh = PlanarTriangulation::triangulateContours( conts );
    EXPECT_NEAR( mesh.area(), -calcOrientedArea( conts[0] ), 1e-3 );
}

TEST( MRMesh, PlanarTriangulationMergeSame3 )
{
    Contours2d conts( 2 );
    conts[0] = circle( 10, 20, Vector2d( 0.0, 0.0 ) );
    conts[1] =
    {
        {0.0,0.0},
        {45.0,45.0},
        {0.0,0.0},
        {0.0,0.0}
    };
    auto mesh = PlanarTriangulation::triangulateContours( conts );
    EXPECT_NEAR( mesh.area(), -calcOrientedArea( conts[0] ), 1e-3 );
}

// Degenerate polygons quantized to a coarse grid: coincident vertices and doubled segments that
// mergeSamePoints_ has to fold into a single sweep vertex. Each of these used to assert in the
// sweep line, mostly as ccw called with duplicate vertex ids.

TEST( MRMesh, PlanarTriangulationMergeSameCascade )
{
    // self-intersecting 6-gon visiting ( -4, 8 ) twice at non-adjacent positions
    Contour2f cont = {
        { -3, 6 }, { -8, 16 }, { -4, 8 }, { -6, 10 }, { -4, 8 }, { -7, 1 }
    };
    cont.push_back( cont.front() ); // close the contour
    Mesh mesh = PlanarTriangulation::triangulateContours( { cont } );
    EXPECT_GT( mesh.topology.numValidFaces(), 0 );
}

TEST( MRMesh, PlanarTriangulationPinchedMonotoneBlock )
{
    // segment (-7,2)-(-13,3) traversed twice, then a tail through (-18,1): the doubled edge
    // collapses on merge, so both its directions have to fold into one winding modifier
    Contour2f cont = {
        { -7, 2 }, { -13, 3 }, { -7, 2 }, { -13, 3 }, { -18, 1 }
    };
    cont.push_back( cont.front() );
    Mesh mesh = PlanarTriangulation::triangulateContours( { cont } );
    EXPECT_GT( mesh.topology.numValidFaces(), 0 ); // the net winding covers triangle (-7,2)(-13,3)(-18,1)
}

TEST( MRMesh, PlanarTriangulationPinchedMonotoneBlock2 )
{
    // the same doubled segment, this time preceded by a self-crossing cluster
    Contour2f cont = {
        { 14, 2 }, { 18, 2 }, { 9, 1 }, { 18, 3 },
        { -7, 2 }, { -13, 3 }, { -7, 2 }, { -13, 3 }, { 18, -3 }
    };
    cont.push_back( cont.front() );
    Mesh mesh = PlanarTriangulation::triangulateContours( { cont } );
    EXPECT_GT( mesh.topology.numValidFaces(), 0 );
}

TEST( MRMesh, PlanarTriangulationChainedActiveEdges )
{
    // four points on one line with two coincident pairs: (-15,-1) and (-10,-1) each appear twice
    Contour2f cont = {
        { -9, 0 }, { -10, -1 }, { -15, -1 }, { -19, -2 },
        { -15, -1 }, { -7, -1 }, { -11, -1 }, { -10, -1 }
    };
    cont.push_back( cont.front() );
    Mesh mesh = PlanarTriangulation::triangulateContours( { cont } );
    EXPECT_GT( mesh.topology.numValidFaces(), 0 );
}

TEST( MRMesh, PlanarTriangulationChainedActiveEdges2 )
{
    // four points on y=0 walked back and forth, plus two points above
    Contour2f cont = {
        { 14, 0 }, { 7, 0 }, { 15, 0 }, { 14, 3 }, { 18, 4 }, { 13, 0 }
    };
    cont.push_back( cont.front() );
    Mesh mesh = PlanarTriangulation::triangulateContours( { cont } );
    EXPECT_GT( mesh.topology.numValidFaces(), 0 );
}

TEST( MRMesh, PlanarTriangulationMergeSameCascade2 )
{
    // one segment traversed back and forth three times: the merge cascade folds all three
    // traversals into nothing
    Contour2f cont = {
        { 11, -12 }, { 7, -7 }, { 11, -12 }, { 7, -7 }, { 11, -12 }, { 7, -7 }
    };
    cont.push_back( cont.front() );
    Mesh mesh = PlanarTriangulation::triangulateContours( { cont } );
    EXPECT_EQ( mesh.topology.numValidFaces(), 0 ); // zero-area input: survive and produce nothing
}

TEST( MRMesh, PlanarTriangulationChainedActiveEdges3 )
{
    // six points on one line walked back and forth, ( 0.4, 0 ) visited twice; zero area;
    // keep the float literals exact - the repro is sensitive to the float->int quantization
    Contour2f cont = {
        { 0.800000012f, 0.f }, { 0.400000006f, 0.f }, { 0.5f, 0.f },
        { 0.349999994f, 0.f }, { 0.600000024f, 0.f }, { 0.400000006f, 0.f }
    };
    cont.push_back( cont.front() );
    Mesh mesh = PlanarTriangulation::triangulateContours( { cont } );
    EXPECT_GE( mesh.topology.numValidFaces(), 0 ); // completing without the assert is the test
}

TEST( MRMesh, PlanarTriangulationMergeSameSeparateSquares )
{
    // rectangles drawn one by one share corners and sides, but points of other rectangles at the same x
    // lie between the equal points in the sweep order (x, then id), and every group must still merge
    auto rect = [] ( Contours2f& conts, int x0, int y0, int x1, int y1 )
    {
        const float fx0 = float( x0 ), fy0 = float( y0 ), fx1 = float( x1 ), fy1 = float( y1 );
        conts.push_back( { { fx0, fy0 }, { fx1, fy0 }, { fx1, fy1 }, { fx0, fy1 }, { fx0, fy0 } } );
    };
    // checks the area and that the input points merged into one vertex per position; returns the number of crossings found
    auto check = [] ( const Contours2f& conts, double area )
    {
        PlanarTriangulation::IntersectionsMap interMap;
        const Mesh mesh = PlanarTriangulation::triangulateContours( conts, { .outInterMap = &interMap } );
        EXPECT_NEAR( mesh.area(), area, 1e-4 );
        std::set<std::pair<float, float>> pos;
        size_t numInputVerts = 0;
        for ( auto v : mesh.topology.getValidVerts() )
        {
            if ( v >= VertId( interMap.shift ) )
                continue; // a crossing
            pos.insert( { mesh.points[v].x, mesh.points[v].y } );
            ++numInputVerts;
        }
        EXPECT_EQ( pos.size(), numInputVerts );
        return interMap.map.size();
    };

    // checkerboard, drawn column by column: squares touch at corners
    Contours2f board;
    for ( int x = 0; x < 5; ++x )
        for ( int y = x % 2; y < 5; y += 2 )
            rect( board, x, y, x + 1, y + 1 );
    EXPECT_EQ( check( board, 13 ), size_t( 0 ) );

    // QR-like modules: squares share sides and corners
    const char* rows[] = { "##.#.", "###..", ".#.##", "##.#.", "#.###" };
    Contours2f modules;
    for ( int y = 0; y < 5; ++y )
        for ( int x = 0; x < 5; ++x )
            if ( rows[y][x] == '#' )
                rect( modules, x, y, x + 1, y + 1 );
    EXPECT_EQ( check( modules, double( modules.size() ) ), size_t( 0 ) );

    // brick wall: neighbor bricks of one row share sides; rows are shifted by half a brick, so the corners of a row lie
    // in the middle of the sides of the next one, and the sweep may find crossings there
    Contours2f wall;
    for ( int y = 0; y < 4; ++y )
        for ( int x = y % 2; x + 2 <= 8; x += 2 )
            rect( wall, x, y, x + 2, y + 1 );
    check( wall, 28 );
}

TEST( MRMesh, PlanarTriangulationMergeSameVerticalFolds )
{
    // triangle ( 2, 1 ), ( 0, 0 ), ( 2, 2 ) with its vertical side and another side traversed three times: the merges fold the
    // traversals while ids still change, and ids decide which way the vertical side goes in the sweep order
    Contour2f cont = { { 2, 1 }, { 0, 0 }, { 2, 2 }, { 2, 1 }, { 2, 2 }, { 0, 0 }, { 2, 2 } };
    cont.push_back( cont.front() );
    Mesh mesh = PlanarTriangulation::triangulateContours( { cont } );
    EXPECT_NEAR( mesh.area(), 1, 1e-4 );
}

TEST( MRMesh, PlanarTriangulationMonotonePlan )
{
    // a flat disk inside a flat ring: the gap between them is bounded by two concentric circles, and
    // the disk touches nothing, so only chords can join its loop to the ring's
    constexpr int n = 8;
    VertCoords pts;
    pts.push_back( Vector3f() ); // disk center
    for ( int ring = 0; ring < 3; ++ring ) // circles of radius 1 (the disk), 2 and 3 (the ring)
        for ( int i = 0; i < n; ++i )
        {
            const float a = 2 * PI_F * i / n + 0.3f; // off the axes, so no two vertices share an x
            pts.push_back( Vector3f( ( ring + 1 ) * std::cos( a ), ( ring + 1 ) * std::sin( a ), 0.f ) );
        }
    auto v = [] ( int ring, int i ) { return VertId( 1 + ring * n + i % n ); };
    Triangulation t;
    for ( int i = 0; i < n; ++i )
    {
        t.push_back( { VertId( 0 ), v( 0, i ), v( 0, i + 1 ) } );
        t.push_back( { v( 1, i ), v( 2, i ), v( 2, i + 1 ) } );
        t.push_back( { v( 1, i ), v( 2, i + 1 ), v( 1, i + 1 ) } );
    }
    Mesh mesh = Mesh::fromTriangles( std::move( pts ), t );

    // the hole loops of the gap: the disk's boundary and the ring's inner boundary,
    // as opposed to the ring's outer boundary at radius 3
    auto inGap = [&mesh] ( const EdgeLoop& l ) { return mesh.orgPnt( l.front() ).lengthSq() < 5.f; };
    EdgeLoops loops = findRightBoundary( mesh.topology );
    std::erase_if( loops, [&] ( const EdgeLoop& l ) { return !inGap( l ); } );
    ASSERT_EQ( loops.size(), size_t( 2 ) );

    const Vector3f normal = Vector3f::plusZ();
    // around the opposite normal the sweep works in a mirrored plane, so every chord would land in a
    // wedge that faces occupy: the plan is rejected instead
    EXPECT_FALSE( PlanarTriangulation::getMonotonePlan( mesh, loops, -normal ).has_value() );

    auto plan = PlanarTriangulation::getMonotonePlan( mesh, loops, normal );
    ASSERT_TRUE( plan.has_value() );
    EXPECT_EQ( plan->numTris, 0 ); // the plan only adds edges
    // the sweep splits the gap where it reaches the disk and closes it back up where it leaves it
    ASSERT_EQ( plan->items.size(), size_t( 2 ) );
    executeHoleFillPlan( mesh, loops[0][0], *plan );

    // each of the two holes the chords left is monotone along x: walking it, x turns around twice
    EdgeLoops parts = findRightBoundary( mesh.topology );
    std::erase_if( parts, [&] ( const EdgeLoop& l ) { return !inGap( l ); } );
    for ( const EdgeLoop& loop : parts )
    {
        auto rightGoing = [&] ( size_t i ) { return mesh.orgPnt( loop[i] ).x < mesh.destPnt( loop[i] ).x; };
        int turns = 0;
        for ( size_t i = 0; i < loop.size(); ++i )
            turns += rightGoing( i ) != rightGoing( ( i + 1 ) % loop.size() );
        EXPECT_EQ( turns, 2 );
    }
    EXPECT_EQ( parts.size(), size_t( 2 ) );
}

// on the exact predicates of a cut triangle, two vertices of the loops defined alike (as where both edges of a multiple edge
// of the other mesh cross the triangle) are told apart only by different wedges (the third vertices of the triangles of their edges),
// and an invalid definition makes addPoint fail, so without such wedges, or with an invalid point, the plan is rejected without running the sweep
TEST( MRMesh, PlanarTriangulationMonotonePlanSameDefinitions )
{
    // the hole of triangle 0_f with island 1_f inside it
    VertCoords pts{ Vector3f( 0, 0, 0 ), Vector3f( 1000, 0, 0 ), Vector3f( 0, 1000, 0 ),
        Vector3f( 200, 200, 0 ), Vector3f( 400, 200, 0 ), Vector3f( 200, 400, 0 ) };
    Mesh mesh = Mesh::fromTriangles( std::move( pts ), { { 0_v, 1_v, 2_v }, { 3_v, 4_v, 5_v } } );
    const auto outer = mesh.topology.edgeWithLeft( 0_f );
    mesh.topology.setLeft( outer, {} );
    auto ringOf = [&] ( EdgeId e )
    {
        EdgeLoop res;
        for ( auto le : leftRing( mesh.topology, e ) )
            res.push_back( le );
        return res;
    };
    const EdgeLoops loops{ ringOf( outer ), ringOf( mesh.topology.edgeWithLeft( 1_f ).sym() ) };

    // the corners of the triangle are vertex points, the island vertices are the crossings of vertical segments with the triangle,
    // the segment of vertex v having the ends of ids 2v and 2v + 1 (larger than those of the triangle)
    const std::array<PreciseVertCoords, 3> tri{ PreciseVertCoords{ 0_v, { 0, 0, 0 } }, { 1_v, { 1000, 0, 0 } }, { 2_v, { 0, 1000, 0 } } };
    auto pointOf = [&] ( VertId v, VertId sameAs )
    {
        if ( v < 3 )
            return PreciseCutPoint{ .seg = { tri[v] } };
        const auto u = v == 4_v && sameAs ? sameAs : v;
        const auto p = Vector3i( mesh.points[u] );
        return PreciseCutPoint{ .seg = { PreciseVertCoords{ VertId( 2 * u ), p - Vector3i( 0, 0, 100 ) }, { VertId( 2 * u + 1 ), p + Vector3i( 0, 0, 100 ) } },
            .tri = tri };
    };

    auto plan = PlanarTriangulation::getMonotonePlan( mesh, loops, tri, [&] ( VertId v ) { return pointOf( v, {} ); } );
    ASSERT_TRUE( plan.has_value() );
    EXPECT_EQ( plan->items.size(), size_t( 2 ) ); // where the sweep reaches the island and where it leaves it

    // vertex 4 defined as vertex 3, also with the ends of the segment and the vertices of the triangle in another order
    EXPECT_FALSE( PlanarTriangulation::getMonotonePlan( mesh, loops, tri, [&] ( VertId v ) { return pointOf( v, 3_v ); } ).has_value() );
    auto reordered = [&] ( VertId v )
    {
        auto res = pointOf( v, 3_v );
        if ( v == 4_v )
        {
            std::swap( res.seg[0], res.seg[1] );
            std::rotate( res.tri.begin(), res.tri.begin() + 1, res.tri.end() );
        }
        return res;
    };
    EXPECT_FALSE( PlanarTriangulation::getMonotonePlan( mesh, loops, tri, reordered ).has_value() );

    // with wedges, of the triangles of two edges between the ends of the segment of vertex 3 at ( 200, 200 ), one to the left and one
    // to the right of the segment: the shifts toward them keep vertex 4 to the right of vertex 3, so the island keeps its orientation,
    // and the plan is the same as with vertex 4 at its own place; with the same wedge, in either order, or without the wedge of one of them,
    // the points stay defined alike
    const Vector3i p3( mesh.points[3_v] );
    auto wedgeVert = [&] ( int id, int dx, int dy, int dz ) { return PreciseVertCoords{ VertId( id ), p3 + Vector3i( dx, dy, dz ) }; };
    const std::array<PreciseVertCoords, 2> left{ wedgeVert( 20, -10, 5, 50 ), wedgeVert( 21, -10, -5, -50 ) };
    const std::array<PreciseVertCoords, 2> right{ wedgeVert( 22, 10, 5, 50 ), wedgeVert( 23, 10, -5, -50 ) };
    auto withWedges = [&] ( const std::array<PreciseVertCoords, 2>& w3, const std::array<PreciseVertCoords, 2>& w4 )
    {
        return [&reordered, w3, w4] ( VertId v )
        {
            auto res = reordered( v );
            if ( v == 3_v )
                res.wedge = w3;
            else if ( v == 4_v )
                res.wedge = w4;
            return res;
        };
    };
    plan = PlanarTriangulation::getMonotonePlan( mesh, loops, tri, withWedges( left, right ) );
    ASSERT_TRUE( plan.has_value() );
    EXPECT_EQ( plan->items.size(), size_t( 2 ) );
    EXPECT_FALSE( PlanarTriangulation::getMonotonePlan( mesh, loops, tri, withWedges( left, left ) ).has_value() );
    EXPECT_FALSE( PlanarTriangulation::getMonotonePlan( mesh, loops, tri, withWedges( left, { left[1], left[0] } ) ).has_value() );
    EXPECT_FALSE( PlanarTriangulation::getMonotonePlan( mesh, loops, tri, withWedges( left, {} ) ).has_value() );

    // vertex 4 as a vertex point off the corners of the triangle, or as a segment not reaching the plane of the triangle
    for ( bool asVertex : { true, false } )
    {
        EXPECT_FALSE( PlanarTriangulation::getMonotonePlan( mesh, loops, tri, [&] ( VertId v )
        {
            auto res = pointOf( v, {} );
            if ( v == 4_v && asVertex )
                res = PreciseCutPoint{ .seg = { res.seg[0] } };
            else if ( v == 4_v )
                res.seg[0].pt.z += 150;
            return res;
        } ).has_value() );
    }
}

// findCrossings on the exact predicates of a cut triangle: the crossings in the order of the sweep, each two edges directed along it,
// the first one passing from the right of the second one to its left, or std::nullopt
TEST( MRMesh, PlanarTriangulationFindCrossings )
{
    // the hole of triangle 0_f, and every cut as a slit: the segment where the plane of another triangle crosses the plane z = 0,
    // between the crossings of two edges of that triangle (from its bottom vertex to its top ones)
    Mesh mesh = Mesh::fromTriangles( { Vector3f( 0, 0, 0 ), Vector3f( 1000, 0, 0 ), Vector3f( 0, 1000, 0 ) }, { { 0_v, 1_v, 2_v } } );
    const auto outer = mesh.topology.edgeWithLeft( 0_f );
    mesh.topology.setLeft( outer, {} );
    const std::array<PreciseVertCoords, 3> tri{ PreciseVertCoords{ 0_v, { 0, 0, 0 } }, { 1_v, { 1000, 0, 0 } }, { 2_v, { 0, 1000, 0 } } };
    Vector<PreciseCutPoint, VertId> defs{ { .seg = { tri[0] } }, { .seg = { tri[1] } }, { .seg = { tri[2] } } };
    Vector<std::array<PreciseVertCoords, 3>> cuts; // the triangle of every cut edge
    Vector<UndirectedEdgeId> cutEdges;
    auto addCut = [&] ( Vector2i bottom, Vector2i top0, Vector2i top1 )
    {
        const int id = 10 * int( cuts.size() + 1 );
        const std::array<PreciseVertCoords, 3> t{ PreciseVertCoords{ VertId( id ), to3dim( bottom ) - Vector3i( 0, 0, 100 ) },
            { VertId( id + 1 ), to3dim( top0 ) + Vector3i( 0, 0, 100 ) }, { VertId( id + 2 ), to3dim( top1 ) + Vector3i( 0, 0, 100 ) } };
        cuts.push_back( t );
        const auto e = mesh.topology.makeEdge();
        cutEdges.push_back( e.undirected() );
        for ( int i : { 1, 2 } )
        {
            mesh.topology.setOrg( i == 1 ? e : e.sym(), mesh.addPoint( Vector3f( to3dim( ( bottom + ( i == 1 ? top0 : top1 ) ) / 2 ) ) ) );
            defs.push_back( { .seg = { t[0], t[i] }, .tri = tri } );
        }
        return EdgeLoop{ e, e.sym() };
    };
    // no slit is along an axis, where the sweeps could order its ends differently
    const auto a = addCut( { 320, 300 }, { 50, 290 }, { 550, 310 } ); // from ( 185, 295 ) to ( 435, 305 )
    const auto b = addCut( { 300, 260 }, { 310, 600 }, { 290, 100 } ); // from ( 305, 430 ) to ( 295, 180 ), against the sweep
    const auto c = addCut( { 380, 270 }, { 370, 120 }, { 390, 620 } ); // from ( 375, 195 ) to ( 385, 445 ), parallel to B
    // P, Q and R through one point ( 600, 200 ), met from below by Q, P and R before it
    const auto p = addCut( { 600, 240 }, { 300, 130 }, { 900, 190 } ); // from ( 450, 185 ) to ( 750, 215 )
    const auto q = addCut( { 560, 200 }, { 610, -100 }, { 670, 500 } ); // from ( 585, 50 ) to ( 615, 350 )
    const auto r = addCut( { 630, 240 }, { 330, 340 }, { 810, -20 } ); // from ( 480, 290 ) to ( 720, 110 )
    EdgeLoop outerLoop;
    for ( auto e : leftRing( mesh.topology, outer ) )
        outerLoop.push_back( e );

    auto pointOf = [&] ( VertId v ) { return defs[v]; };
    auto cutOf = [&] ( UndirectedEdgeId ue )
    {
        for ( int i = 0; i < cuts.size(); ++i )
            if ( ue == cutEdges[i] )
                return cuts[i];
        return std::array<PreciseVertCoords, 3>{}; // a side
    };
    auto res = PlanarTriangulation::findCrossings( mesh, { outerLoop, a, b, c }, tri, pointOf, cutOf );
    ASSERT_TRUE( res.has_value() );
    ASSERT_EQ( res->size(), size_t( 2 ) );

    CutTrianglePredicates preds;
    preds.reset( tri );
    for ( auto v = 0_v; v < defs.endId(); ++v )
        preds.addPoint( v, defs[v] );
    const auto& tp = mesh.topology;
    // whether crossing x is of the cuts of slits s and t
    auto isOf = [] ( EdgePair x, const EdgeLoop& s, const EdgeLoop& t )
    {
        const auto u = x.first.undirected(), w = x.second.undirected();
        return ( u == s[0].undirected() && w == t[0].undirected() ) || ( w == s[0].undirected() && u == t[0].undirected() );
    };
    auto checkDirections = [&]
    {
        for ( const auto& [e0, e1] : *res )
        {
            EXPECT_TRUE( preds.less( tp.org( e0 ), tp.dest( e0 ) ) );
            EXPECT_TRUE( preds.less( tp.org( e1 ), tp.dest( e1 ) ) );
            EXPECT_FALSE( preds.ccw( tp.org( e1 ), tp.dest( e1 ), tp.org( e0 ) ) );
            EXPECT_TRUE( preds.ccw( tp.org( e1 ), tp.dest( e1 ), tp.dest( e0 ) ) );
        }
    };
    // with A, crossed by B first, near x = 300
    EXPECT_TRUE( isOf( ( *res )[0], a, b ) );
    EXPECT_TRUE( isOf( ( *res )[1], a, c ) );
    checkDirections();
    EXPECT_FALSE( preds.failed() );

    // B and C are parallel
    res = PlanarTriangulation::findCrossings( mesh, { outerLoop, b, c }, tri, pointOf, cutOf );
    ASSERT_TRUE( res.has_value() );
    EXPECT_TRUE( res->empty() );
    res = PlanarTriangulation::findCrossings( mesh, {}, tri, pointOf, cutOf );
    ASSERT_TRUE( res.has_value() );
    EXPECT_TRUE( res->empty() );

    // A as if along a side
    res = PlanarTriangulation::findCrossings( mesh, { outerLoop, a, b }, tri, pointOf, [&] ( UndirectedEdgeId ue )
    {
        return ue == a[0].undirected() ? std::array<PreciseVertCoords, 3>{} : cutOf( ue );
    } );
    EXPECT_FALSE( res.has_value() );
    // the predicates fail on the crossing of two cuts by one triangle
    res = PlanarTriangulation::findCrossings( mesh, { outerLoop, a, b }, tri, pointOf, [&] ( UndirectedEdgeId ) { return cuts[0]; } );
    EXPECT_FALSE( res.has_value() );

    // the same crossings on the float predicates
    res = PlanarTriangulation::findCrossings( mesh, { outerLoop, a, b, c }, [&, toInt = getToIntConverter( Box3d( mesh.computeBoundingBox() ) )] ( VertId v )
        { const auto q = toInt( mesh.points[v] ); return Vector2i( q.x, q.y ); } );
    ASSERT_TRUE( res.has_value() );
    EXPECT_EQ( res, PlanarTriangulation::findCrossings( mesh, { outerLoop, a, b, c }, tri, pointOf, cutOf ) );

    // three cuts through one point are crossed one by one, the second time by the outer ones Q and R, so every two once and along every edge
    // in the order of the sweep, which the points of the crossings follow
    res = PlanarTriangulation::findCrossings( mesh, { outerLoop, p, q, r }, tri, pointOf, cutOf );
    ASSERT_TRUE( res.has_value() );
    ASSERT_EQ( res->size(), size_t( 3 ) );
    EXPECT_TRUE( isOf( ( *res )[1], q, r ) );
    EXPECT_TRUE( ( isOf( ( *res )[0], p, q ) && isOf( ( *res )[2], p, r ) ) || ( isOf( ( *res )[0], p, r ) && isOf( ( *res )[2], p, q ) ) );
    checkDirections();
    for ( int i = 0; i < 3; ++i )
        preds.addPoint( defs.endId() + i, { .tri = cutOf( ( *res )[i].first.undirected() ), .tri2 = cutOf( ( *res )[i].second.undirected() ) } );
    EXPECT_TRUE( preds.less( defs.endId(), defs.endId() + 1 ) );
    EXPECT_TRUE( preds.less( defs.endId() + 1, defs.endId() + 2 ) );
    EXPECT_FALSE( preds.failed() );
}

namespace
{

// the winding number of closed contours around p, which must be off them
int windingNumber( const Contours2d& conts, const Vector2d& p )
{
    int w = 0;
    for ( const auto& cont : conts )
        for ( size_t i = 0; i + 1 < cont.size(); ++i )
        {
            const auto& a = cont[i];
            const auto& b = cont[i + 1];
            if ( a.y <= p.y && b.y > p.y && cross( b - a, p - a ) > 0 )
                ++w;
            else if ( b.y <= p.y && a.y > p.y && cross( b - a, p - a ) < 0 )
                --w;
        }
    return w;
}

// the number of points of a grid over box, at least margin away from the contours, that the faces of their triangulation
// do not cover once with the winding number of the contours there, or cover where it is zero
int countWrongSamples( const Contours2f& contsf, const Mesh& mesh, const Vector<int, FaceId>& faceWinding, const Box2d& box, double margin )
{
    const auto conts = convertContours<Contours2d>( contsf );
    auto farFromContours = [&] ( const Vector2d& p )
    {
        for ( const auto& cont : conts )
            for ( size_t i = 0; i + 1 < cont.size(); ++i )
            {
                const auto a = cont[i], ab = cont[i + 1] - a;
                if ( ( a + std::clamp( dot( p - a, ab ) / ab.lengthSq(), 0.0, 1.0 ) * ab - p ).length() < margin )
                    return false;
            }
        return true;
    };
    constexpr int n = 200;
    int wrong = 0;
    for ( int i = 0; i < n; ++i )
        for ( int j = 0; j < n; ++j )
        {
            const Vector2d p( box.min.x + ( i + 0.4321 ) * box.size().x / n, box.min.y + ( j + 0.5678 ) * box.size().y / n );
            if ( !farFromContours( p ) )
                continue;
            const int w = windingNumber( conts, p );
            int cover = 0, coverWinding = 0;
            for ( auto f : mesh.topology.getValidFaces() )
            {
                const auto t = mesh.getTriPoints( f );
                const Vector2d a( to2dim( t[0] ) ), b( to2dim( t[1] ) ), c( to2dim( t[2] ) );
                const double o0 = cross( b - a, p - a ), o1 = cross( c - b, p - b ), o2 = cross( a - c, p - c );
                if ( ( o0 > 0 && o1 > 0 && o2 > 0 ) || ( o0 < 0 && o1 < 0 && o2 < 0 ) )
                {
                    ++cover;
                    coverWinding = faceWinding[f];
                }
            }
            if ( cover != ( w != 0 ? 1 : 0 ) || ( w != 0 && coverWinding != w ) )
                ++wrong;
        }
    return wrong;
}

// triangulates the polygons scaled to points of the grid of the converter of the box of two small triangles far away, where floats
// near its centre take exact grid points; checks that the edges cross as often as after the perturbation of the points, and the coverage
void checkPolygonsOnGrid( const Vector<Vector<Vector2i>>& polys, int scale, size_t expectedCrossings, const Box2i& sampleBox )
{
    Contours2f conts = {
        { { -1000, -1000 }, { -999, -1000 }, { -1000, -999 }, { -1000, -1000 } },
        { { 1000, 1000 }, { 1001, 1000 }, { 1000, 1001 }, { 1000, 1000 } } };
    Box3d box;
    for ( const auto& cont : conts )
        for ( const auto& p : cont )
            box.include( Vector3d( to3dim( p ) ) );
    const auto toInt = getToIntConverter( box );
    const auto toFlt = getToFloatConverter( box );
    Vector<PreciseVertCoords2> vs; // the points with the ids that the triangulation gives them
    Vector<std::pair<int, int>> segs;
    Contours2f polyConts;
    for ( const auto& poly : polys )
    {
        polyConts.emplace_back();
        const int first = int( vs.size() );
        for ( int i = 0; i < int( poly.size() ); ++i )
        {
            const Vector2i q = scale * poly[i];
            polyConts.back().push_back( to2dim( toFlt( to3dim( q ) ) ) );
            ASSERT_EQ( to2dim( toInt( to3dim( polyConts.back().back() ) ) ), q );
            segs.emplace_back( first + i, first + ( i + 1 ) % int( poly.size() ) );
            vs.push_back( { VertId( vs.size() ), q } );
        }
        polyConts.back().push_back( polyConts.back().front() );
    }
    conts.insert( conts.begin(), polyConts.begin(), polyConts.end() );
    size_t numCrossings = 0;
    for ( size_t i = 0; i < segs.size(); ++i )
        for ( size_t j = i + 1; j < segs.size(); ++j )
        {
            const auto [a, b] = segs[i];
            const auto [c, d] = segs[j];
            if ( a != c && a != d && b != c && b != d && doSegmentSegmentIntersect( { vs[a], vs[b], vs[c], vs[d] } ) )
                ++numCrossings;
        }
    EXPECT_EQ( numCrossings, expectedCrossings );

    PlanarTriangulation::IntersectionsMap interMap;
    Vector<int, FaceId> faceWinding;
    const Mesh mesh = PlanarTriangulation::triangulateContours( conts, { .outFaceWinding = &faceWinding, .outInterMap = &interMap } );
    EXPECT_EQ( interMap.map.size(), numCrossings );
    EXPECT_EQ( size_t( mesh.topology.numValidVerts() ), interMap.shift + numCrossings );
    const Box2d box2( Vector2d( to2dim( toFlt( to3dim( scale * sampleBox.min ) ) ) ), Vector2d( to2dim( toFlt( to3dim( scale * sampleBox.max ) ) ) ) );
    EXPECT_EQ( countWrongSamples( conts, mesh, faceWinding, box2, 2 * toFlt.range ), 0 );
}

} // anonymous namespace

TEST( MRMesh, PlanarTriangulationCrossingNearVertex )
{
    // a bowtie whose long edges cross less than half a grid unit after the start vertex of a triangle (on the grid of the converter
    // of their bounding box): the sweep must meet the vertex first, although the crossing rounded to the grid is in the column of the vertex;
    // the crossing moves with c by a fraction of a grid unit, and only some c put it close enough to the vertex
    int numTested = 0;
    for ( float c : { 40.f, 40.0003f, 40.0007f, 40.001f, 40.002f, 40.003f, 40.005f, 40.008f } )
    {
        const Contour2f bow = { { -10, -1000 - c }, { 400, 40000 - c }, { 400, -40000 + c }, { -10, 1000 + c }, { -10, -1000 - c } };
        Box3d box;
        for ( const auto& p : bow )
            box.include( Vector3d( to3dim( p ) ) );
        const auto toInt = getToIntConverter( box );
        const auto toFlt = getToFloatConverter( box );
        auto gridOf = [&] ( const Vector2f& p ) { return to2dim( toInt( to3dim( p ) ) ); };
        auto floatOf = [&] ( const Vector2i& q ) { return to2dim( toFlt( to3dim( q ) ) ); };

        // the crossing of the edges in grid units, and the start vertex in the middle of the wedge between them, at the column before the crossing
        const Vector2d x0( gridOf( bow[0] ) ), x1( gridOf( bow[1] ) ), y0( gridOf( bow[3] ) ), y1( gridOf( bow[2] ) );
        const double a0 = cross( x1 - x0, y0 - x0 ), a1 = cross( x1 - x0, y1 - x0 );
        const double crossingX = y0.x + ( y1.x - y0.x ) * a0 / ( a0 - a1 );
        const int vx = int( std::floor( crossingX ) );
        if ( crossingX - vx >= 0.5 )
            continue;
        ++numTested;
        auto yAt = [vx] ( const Vector2d& a, const Vector2d& b ) { return a.y + ( b.y - a.y ) * ( vx - a.x ) / ( b.x - a.x ); };
        const Vector2i v( vx, int( std::lround( ( yAt( x0, x1 ) + yAt( y0, y1 ) ) / 2 ) ) );
        Contour2f tri;
        for ( const auto& q : { v, v + Vector2i( 300, -100 ), v + Vector2i( 300, 100 ), v } )
        {
            tri.push_back( floatOf( q ) );
            ASSERT_EQ( gridOf( tri.back() ), q );
        }

        const Contours2f conts = { bow, tri };
        Vector<int, FaceId> faceWinding;
        const Mesh mesh = PlanarTriangulation::triangulateContours( conts, { .outFaceWinding = &faceWinding } );
        const Box2d sampleBox( Vector2d( floatOf( v + Vector2i( 0, -120 ) ) ), Vector2d( floatOf( v + Vector2i( 310, 120 ) ) ) );
        EXPECT_EQ( countWrongSamples( conts, mesh, faceWinding, sampleBox, 2 * toFlt.range ), 0 );
    }
    EXPECT_GE( numTested, 3 );
}

TEST( MRMesh, PlanarTriangulationCrossingsOnVerticalLine )
{
    // many vertices and crossings on the line x = 5, some of them on one point: the reflex tests of the monotone triangulation
    // decide them as the order of the sweep does, after the perturbation of the points, else the triangles overlap
    Contours2f conts = {
        { { 8, 0 }, { 5, 1 }, { 5, 10 }, { 1, 12 }, { 5, 3 } },
        { { 5, 7 }, { 8, 12 }, { 10, 0 }, { 8, 5 }, { 1, 1 }, { 12, 7 }, { 8, 10 } },
        { { 5, 0 }, { 5, 8 }, { 6, 4 }, { 3, 9 }, { 9, 1 }, { 12, 6 } } };
    for ( auto& cont : conts )
        cont.push_back( cont.front() );
    Vector<int, FaceId> faceWinding;
    const Mesh mesh = PlanarTriangulation::triangulateContours( conts, { .outFaceWinding = &faceWinding } );
    EXPECT_EQ( countWrongSamples( conts, mesh, faceWinding, Box2d( { 1, 0 }, { 12, 12 } ), 1e-3 ), 0 );
}

TEST( MRMesh, PlanarTriangulationCrossingThroughVertex )
{
    // a vertex of the quad is exactly on an edge of the triangle and on another edge of the quad, so three pairs of edges cross after
    // the perturbation of the points, which a sweep ordering the crossings rounded to the grid by their ids took for two
    checkPolygonsOnGrid( { { { 3, 6 }, { 11, 6 }, { 5, 12 } }, { { 9, 3 }, { 6, 6 }, { 7, 9 }, { 4, 0 } } }, 1 << 18, 3, Box2i( { 0, -1 }, { 13, 13 } ) );
}

TEST( MRMesh, PlanarTriangulationCrossingsOnSpike )
{
    // a spike of the quad goes down and back up along x = 9 across two edges of the triangle, and a quad vertex is on a triangle edge:
    // the monotone triangulation must order the crossings on the spike as the sweep does, else its triangles overlap
    checkPolygonsOnGrid( { { { 10, 8 }, { 10, 0 }, { 0, 12 } }, { { 9, 9 }, { 9, 0 }, { 9, 6 }, { 5, 6 } } }, 1000, 6, Box2i( { 0, -1 }, { 11, 13 } ) );
}

namespace
{

// star polygon {n/step} as a single self-intersecting closed contour (needs gcd(n,step)==1)
Contour2d benchStar( int n, int step, double r, const Vector2d& center )
{
    Contour2d cont;
    cont.reserve( n + 1 );
    for ( int i = 0; i < n; ++i )
    {
        const int idx = ( i * step ) % n;
        const double a = 2.0 * PI * idx / n;
        cont.push_back( center + Vector2d( r * std::cos( a ), r * std::sin( a ) ) );
    }
    cont.push_back( cont.front() );
    return cont;
}

template <typename Contours>
size_t countVerts( const Contours& cs )
{
    size_t n = 0;
    for ( const auto& c : cs )
        n += c.size();
    return n;
}

template <typename Contours>
double triangulateOnceMs( const Contours& conts )
{
    const auto t0 = std::chrono::steady_clock::now();
    [[maybe_unused]] const Mesh m = PlanarTriangulation::triangulateContours( conts );
    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>( t1 - t0 ).count();
}

// runs `once` (returns elapsed ms) warmup+iters times, prints min/median/mean
void runBench( const char* name, size_t nverts, int warmup, int iters, const std::function<double()>& once )
{
    for ( int i = 0; i < warmup; ++i )
        once();
    std::vector<double> ts;
    ts.reserve( iters );
    for ( int i = 0; i < iters; ++i )
        ts.push_back( once() );
    std::sort( ts.begin(), ts.end() );
    double sum = 0.0;
    for ( double t : ts )
        sum += t;
    std::printf( "[BENCH] %-22s verts=%-8zu min=%9.3f median=%9.3f mean=%9.3f ms\n",
        name, nverts, ts.front(), ts[ts.size() / 2], sum / ts.size() );
    std::fflush( stdout );
}

} // anonymous namespace

// local A/B benchmark for the SweepLineQueue predicate refactor; opt-in:
//   MRTest.exe --gtest_also_run_disabled_tests --gtest_filter=*PlanarTriangulationBench*
// Order matters for interleaved (DLL-swap) A/B: the priority sort-bound workload runs
// FIRST (measured from a cool CPU), the heavy sort-insensitive control runs LAST.
TEST( MRMesh, DISABLED_PlanarTriangulationBench )
{
    constexpr int warmup = 3, iters = 30;

    // 1) one big circle: single large monotone polygon -> dominated by the `less` sort.
    //    This is the path the predicate refactor regressed and parallel_sort targets.
    {
        Contours2d conts{ circle( 100000, 1.0, Vector2d() ) };
        runBench( "one-big-circle", countVerts( conts ), warmup, iters,
            [&] { return triangulateOnceMs( conts ); } );
    }

    // 2) many disjoint circles: sort/sweep/monotone bound (stresses `less` + `ccw`, ~no intersections)
    {
        Contours2d conts;
        constexpr int grid = 24, ptsPer = 48;
        for ( int gx = 0; gx < grid; ++gx )
            for ( int gy = 0; gy < grid; ++gy )
                conts.push_back( circle( ptsPer, 0.4, Vector2d( double( gx ), double( gy ) ) ) );
        runBench( "disjoint-circles", countVerts( conts ), warmup, iters,
            [&] { return triangulateOnceMs( conts ); } );
    }

    // 3) grid of overlapping circles: many cross-contour intersections
    {
        Contours2d conts;
        constexpr int grid = 10, ptsPer = 40;
        for ( int gx = 0; gx < grid; ++gx )
            for ( int gy = 0; gy < grid; ++gy )
                conts.push_back( circle( ptsPer, 0.5, Vector2d( 0.8 * gx, 0.8 * gy ) ) );
        runBench( "overlapping-circles", countVerts( conts ), warmup, iters,
            [&] { return triangulateOnceMs( conts ); } );
    }

    // 4) single heavily self-intersecting star polygon
    {
        Contours2d conts{ benchStar( 101, 10, 1.0, Vector2d() ) }; // gcd(101,10)==1 -> one loop
        runBench( "self-intersecting-star", countVerts( conts ), warmup, iters,
            [&] { return triangulateOnceMs( conts ); } );
    }

    // 5) text outlines: many contours, letters with holes (multi-contour + winding)
    {
        SymbolMeshParams sp;
        sp.text = "MeshLib planar triangulation 0123456789 quick brown fox";
        auto exp = createSymbolContours( sp );
        if ( exp.has_value() && !exp->empty() )
        {
            const Contours2f& tc = *exp;
            runBench( "text-symbols", countVerts( tc ), warmup, iters,
                [&] { return triangulateOnceMs( tc ); } );
        }
        else
            std::printf( "[BENCH] text-symbols           SKIPPED (createSymbolContours failed)\n" );
    }

    // 6) CONTROL: real cross-sections of a torus. Each slice contour is small, so the per-slice
    //    sort is below parallel_sort's serial cutoff -> this workload is ~insensitive to the sort
    //    change. If interleaved A/B shows B ~= M here, the measurement method is validated.
    //    Runs LAST because it is the heaviest (CPU-heating) workload.
    {
        const Mesh torus = makeTorus( 2.0f, 0.7f, 256, 64 );
        const Box3f bb = torus.computeBoundingBox();
        std::vector<Contours2f> slices;
        constexpr int nSlices = 16;
        for ( int i = 1; i < nSlices; ++i )
        {
            const float z = bb.min.z + ( bb.max.z - bb.min.z ) * float( i ) / float( nSlices );
            const PlaneSections sec = extractXYPlaneSections( torus, z );
            Contours2f cs = planeSectionsToContours2f( torus, sec, AffineXf3f() );
            Contours2f closed;
            for ( auto& c : cs )
                if ( c.size() >= 3 )
                {
                    if ( c.front() != c.back() )
                        c.push_back( c.front() );
                    closed.push_back( std::move( c ) );
                }
            if ( !closed.empty() )
                slices.push_back( std::move( closed ) );
        }
        size_t nv = 0;
        for ( const auto& s : slices )
            nv += countVerts( s );
        auto once = [&] ()
        {
            double ms = 0.0;
            for ( const auto& s : slices )
            {
                const auto t0 = std::chrono::steady_clock::now();
                [[maybe_unused]] const Mesh m = PlanarTriangulation::triangulateContours( s );
                const auto t1 = std::chrono::steady_clock::now();
                ms += std::chrono::duration<double, std::milli>( t1 - t0 ).count();
            }
            return ms;
        };
        if ( !slices.empty() )
            runBench( "mesh-slices(torus)", nv, warmup, iters, once );
        else
            std::printf( "[BENCH] mesh-slices(torus)     SKIPPED (no sections)\n" );
    }
}

} //namespace MR
