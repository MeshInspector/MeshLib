#include <MRMesh/MRDipole.h>
#include <MRMesh/MRAABBTree.h>
#include <MRMesh/MRMesh.h>
#include <MRMesh/MRMeshProject.h>
#include <MRMesh/MRTorus.h>
#include <MRMesh/MRMeshFwd.h>
#include <MRMesh/MRVector3.h>
#include <MRMesh/MRMatrix3.h>
#include <MRMesh/MRConstants.h>
#include <gtest/gtest.h>

namespace MR
{

/// see (6) in https://users.cs.utah.edu/~ladislav/jacobson13robust/jacobson13robust.pdf
static float triangleSolidAngle( const Vector3f & p, const Triangle3f & tri )
{
    Matrix3f m;
    m.x = tri[0] - p;
    m.y = tri[1] - p;
    m.z = tri[2] - p;
    auto x = m.x.length();
    auto y = m.y.length();
    auto z = m.z.length();
    auto den = x * y * z + dot( m.x, m.y ) * z + dot( m.y, m.z ) * x + dot( m.z, m.x ) * y;
    return 2 * std::atan2( m.det(), den );
}

TEST(MRMesh, TriangleSolidAngle)
{
    const Triangle3f tri =
    {
        Vector3f{ 0.0f, 0.0f, 0.0f },
        Vector3f{ 1.0f, 0.0f, 0.0f },
        Vector3f{ 0.0f, 1.0f, 0.0f }
    };
    const auto c = ( tri[0] + tri[1] + tri[2] ) / 3.0f;

    // solid angle near triangle center abruptly changes from -2pi to 2pi when the point crosses the triangle plane
    const auto x = triangleSolidAngle( c + Vector3f( 0, 0, 1e-5f ), tri );
    EXPECT_NEAR( x, -2 * PI_F, 1e-3f );
    auto y = triangleSolidAngle( c - Vector3f( 0, 0, 1e-5f ), tri );
    EXPECT_NEAR( y,  2 * PI_F, 1e-3f );

    // solid angle in triangle vertices is equal to zero exactly
    for ( int i = 0; i < 3; ++i )
    {
        EXPECT_EQ( triangleSolidAngle( tri[i], tri ), 0 );
    }

    // solid angle in the triangle plane outside of triangle is equal to zero exactly
    EXPECT_EQ( triangleSolidAngle( tri[1] + tri[2], tri ), 0 );
    EXPECT_EQ( triangleSolidAngle( -tri[1], tri ), 0 );
    EXPECT_EQ( triangleSolidAngle( -tri[2], tri ), 0 );
}

TEST( MRMesh, WindingNumberInBall )
{
    // three open surfaces near one another make the winding number change more than from 0 to 1
    auto part = makeTorus( 1.0f, 0.4f, 32, 16 );
    FaceBitSet upper;
    for ( auto f : part.topology.getValidFaces() )
        if ( part.triCenter( f ).z > 0 )
            upper.autoResizeSet( f );
    part.deleteFaces( upper );
    auto mesh = part;
    for ( float shift : { 0.02f, 0.04f } )
    {
        auto next = part;
        next.transform( AffineXf3f::translation( { 0, 0, shift } ) );
        mesh.addMesh( next );
    }

    const auto& tree = mesh.getAABBTree();
    const auto& dipoles = mesh.getDipoles();
    int numBalls = 0;
    float maxRatio = 0; // of actual change to the estimation
    for ( float x = -2; x <= 2; x += 0.41f )
    for ( float y = -2; y <= 0; y += 0.41f )
    for ( float z = -1; z <= 1; z += 0.31f )
    {
        const Vector3f q( x, y, z );
        const auto dist = std::sqrt( findProjection( q, mesh ).distSq );
        for ( float part1 : { 0.1f, 0.5f } )
        {
            const auto radius = part1 * dist;
            if ( radius <= 0 )
                continue;
            // large beta to have the approximation errors much less than the changes
            const auto w = calcFastWindingNumberInBall( dipoles, tree, mesh, q, radius, dist, 10 );
            EXPECT_NEAR( w.center, mesh.calcFastWindingNumber( q, 10 ), 1e-4f );
            for ( int i = 0; i < 26; ++i )
            {
                const int j = i < 13 ? i : i + 1; // skip zero direction
                const auto dir = Vector3f( float( j % 3 - 1 ), float( j / 3 % 3 - 1 ), float( j / 9 - 1 ) ).normalized();
                const auto change = std::abs( mesh.calcFastWindingNumber( q + radius * dir, 10 ) - w.center );
                EXPECT_LE( change, w.maxDiff + 1e-3f );
                if ( w.maxDiff > 0.05f )
                    maxRatio = std::max( maxRatio, change / w.maxDiff );
            }
            ++numBalls;
        }
    }
    EXPECT_GT( numBalls, 500 );
    EXPECT_GT( maxRatio, 0.7f ); // the estimation is not too rough
}

// most of the area is in the point closest to the ball, and the rest is far behind it
TEST( MRMesh, WindingNumberInBallUnevenMass )
{
    const float side = 1e-2f;
    Triangulation t;
    VertCoords points;
    for ( float z : { 2.5f, 2.5f, 4.0f } )
    {
        const auto v = points.endId();
        points.push_back( { -side, -side, z } );
        points.push_back( { side, -side, z } );
        points.push_back( { 0, 2 * side, z } );
        t.push_back( { v, v + 1, v + 2 } );
    }
    const auto mesh = Mesh::fromTriangles( std::move( points ), t );
    const float area = float( mesh.area() );

    // center of mass is at the distance 3, and the whole mesh is approximated by one dipole
    const auto w = calcFastWindingNumberInBall( mesh.getDipoles(), mesh.getAABBTree(), mesh, Vector3f(), 1.0f, 2.5f, 1.9f );
    const float scale = area / ( 4 * PI_F );
    EXPECT_NEAR( std::abs( w.center ) / scale, 1 / 9.0f, 1e-3f );
    const auto remainder = [] ( float r ) { return 1 / sqr( r - 1 ) - 1 / sqr( r ) - 2 / ( r * r * r ); };
    const float expected = 2 / 27.0f + ( 2 * remainder( 2.5f ) + remainder( 4.0f ) ) / 3;
    EXPECT_GE( w.maxDiff / scale, expected - 1e-3f );
    EXPECT_LE( w.maxDiff / scale, 1.1f * expected );
}

} //namespace MR
