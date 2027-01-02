#include "MRMesh/MRConvexHull.h"
#include "MRMesh/MRVector2.h"
#include "MRMesh/MRTorus.h"
#include "MRMesh/MRMesh.h"
#include "MRMesh/MRPlane3.h"
#include "MRMesh/MRBitSet.h"
#include <gtest/gtest.h>
#include <cmath>

namespace MR
{

// Test case for an empty set of points
TEST(MakeConvexHullTest, EmptyInput) {
    std::vector<Vector2f> points;
    std::vector<Vector2f> hull = makeConvexHull(points);
    ASSERT_TRUE(hull.empty());
}

// Test case for a single point
TEST(MakeConvexHullTest, SinglePoint) {
    std::vector<Vector2f> points = {{1.0f, 1.0f}};
    std::vector<Vector2f> hull = makeConvexHull(points);
    EXPECT_EQ(hull, points);
}

// Test case for two points
TEST(MakeConvexHullTest, TwoPoints) {
    std::vector<Vector2f> points = {{2.0f, 2.0f}, {1.0f, 1.0f} };
    std::vector<Vector2f> hull = makeConvexHull(points);
    ASSERT_EQ(hull.size(), 2);
    // The hull should start from a minimal coords point.
    EXPECT_EQ(hull[0], points[1]);
    EXPECT_EQ(hull[1], points[0]);
}

// Test case for three collinear points
TEST(MakeConvexHullTest, ThreeCollinearPoints) {
    std::vector<Vector2f> points = {{1.0f, 1.0f}, {2.0f, 2.0f}, {3.0f, 3.0f}};
    std::vector<Vector2f> hull = makeConvexHull(points);
    ASSERT_EQ(hull.size(), 2);
    // The hull should only contain the two extreme points
    EXPECT_EQ(hull[0], points[0]);
    EXPECT_EQ(hull[1], points[2]);
}

// Test case for a simple square
TEST(MakeConvexHullTest, SimpleSquare) {
    std::vector<Vector2f> points = {{0.0f, 0.0f}, {1.0f, 0.0f}, {0.0f, 1.0f}, {1.0f, 1.0f}};
    std::vector<Vector2f> hull = makeConvexHull(points);
    ASSERT_EQ(hull.size(), 4);

    // The expected hull in counter-clockwise order
    std::vector<Vector2f> expected_hull = {{0.0f, 0.0f}, {1.0f, 0.0f}, {1.0f, 1.0f}, {0.0f, 1.0f}};
    EXPECT_EQ(hull, expected_hull);
}

// Test case with points inside the hull
TEST(MakeConvexHullTest, PointsInside) {
    std::vector<Vector2f> points = {
        {0.0f, 0.0f}, {5.0f, 0.0f}, {0.0f, 5.0f}, {5.0f, 5.0f}, // The corners of the hull
        {1.0f, 1.0f}, {2.0f, 3.0f}, {4.0f, 2.0f}               // Points inside
    };
    std::vector<Vector2f> hull = makeConvexHull(points);
    ASSERT_EQ(hull.size(), 4);

    std::vector<Vector2f> expected_hull = {{0.0f, 0.0f}, {5.0f, 0.0f}, {5.0f, 5.0f}, {0.0f, 5.0f}};
    EXPECT_EQ(hull, expected_hull);
}

// Test case with duplicate points
TEST(MakeConvexHullTest, DuplicatePoints) {
    std::vector<Vector2f> points = {{0.0f, 0.0f}, {1.0f, 0.0f}, {0.0f, 1.0f}, {0.0f, 0.0f}};
    std::vector<Vector2f> hull = makeConvexHull(points);
    ASSERT_EQ(hull.size(), 3);

    std::vector<Vector2f> expected_hull = {{0.0f, 0.0f}, {1.0f, 0.0f}, {0.0f, 1.0f}};
    EXPECT_EQ(hull, expected_hull);
}

// A more complex test case with various points
TEST(MakeConvexHullTest, ComplexShape) {
    std::vector<Vector2f> points = {
        {0, 3}, {1, 1}, {2, 2}, {4, 4},
        {0, 0}, {1, 2}, {3, 1}, {3, 3}
    };
    std::vector<Vector2f> hull = makeConvexHull(points);
    ASSERT_EQ(hull.size(), 4);

    std::vector<Vector2f> expected_hull = {{0, 0}, {3, 1}, {4, 4}, {0, 3}};
    EXPECT_EQ(hull, expected_hull);
}

// many points almost on the lines through the start point, where the signs of cross products depend on rounding errors
TEST( MakeConvexHullTest, AlmostCollinearPoints )
{
    Contour2f points;
    points.emplace_back( 0.1f, 0.1f );
    for ( int i = 0; i < 3000; ++i )
    {
        const float t = 0.5f + 0.5f * std::sin( 12.9898f * float( i ) );
        const Vector2f dir = i % 3 == 0 ? Vector2f( 0.7f, 0.3f ) : i % 3 == 1 ? Vector2f( 0.3f, 0.7f ) : Vector2f( 0.61f, 0.53f );
        points.push_back( points[0] + t * dir );
    }
    const auto hull = makeConvexHull( points );
    ASSERT_GE( hull.size(), 3 );
    EXPECT_EQ( hull[0], points[0] );
    const double eps = 1e-6;
    for ( size_t i = 0; i < hull.size(); ++i )
    {
        const Vector2d a( hull[i] ), b( hull[( i + 1 ) % hull.size()] ), c( hull[( i + 2 ) % hull.size()] );
        EXPECT_GT( cross( b - a, c - a ), -1e-12 );
        const Vector2d n = Vector2d( a.y - b.y, b.x - a.x ).normalized();
        for ( const auto& p : points )
        {
            ASSERT_GT( dot( n, Vector2d( p ) - a ), -eps );
        }
    }
}

TEST( MakeConvexHullTest, Torus )
{
    Mesh torus = makeTorus( 1.0f, 0.3f, 16, 16 );
    Mesh discus = makeConvexHull( torus );
    EXPECT_EQ( discus.topology.numValidVerts(), 144 );
    EXPECT_EQ( discus.topology.numValidFaces(), 284 );
    EXPECT_EQ( discus.topology.lastNotLoneEdge(), EdgeId( 426 * 2 - 1 ) );
}

TEST( MakeConvexHullTest, PointsInPlaneOfFirstTriangle )
{
    // all points but the last lie in the plane of the initial triangle, and all of them are hull vertices
    const VertCoords points{ { 44, 100, 0 }, { -100, 87, 0 }, { -40, -75, 0 }, { -71, 100, 0 }, { -63, -21, 0 }, { -11, 16, -14 } };
    VertBitSet validPoints( points.size() );
    validPoints.set();
    Mesh hull = makeConvexHull( points, validPoints );
    EXPECT_EQ( hull.topology.numValidVerts(), 6 );
    EXPECT_EQ( hull.topology.numValidFaces(), 8 );
    for ( auto f : hull.topology.getValidFaces() )
    {
        const auto pl = hull.getPlane3d( f );
        for ( const auto & p : points )
            EXPECT_LE( pl.distance( Vector3d{ p } ), 1e-6 );
    }
}

} // namespace MR
