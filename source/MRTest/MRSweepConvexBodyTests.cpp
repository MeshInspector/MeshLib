#include <MRMesh/MRSweepConvexBody.h>
#include <MRMesh/MRAffineXf3.h>
#include <MRMesh/MRBitSet.h>
#include <MRMesh/MRBox.h>
#include <MRMesh/MRCube.h>
#include <MRMesh/MRCylinder.h>
#include <MRMesh/MRMatrix3.h>
#include <MRMesh/MRMesh.h>
#include <MRMesh/MRMeshCollide.h>
#include <gtest/gtest.h>

namespace MR
{

namespace
{

void expectClean( const Mesh& mesh )
{
    EXPECT_EQ( mesh.topology.findNumHoles(), 0 );
    EXPECT_TRUE( findSelfCollidingTrianglesBS( mesh )->none() );
}

const std::vector<Vector3f> cTiltedAxes{ { 1, 2, 3 }, { -2, 1, 1 }, { 3, -1, 2 }, { 1, 1, -4 }, { -1, -3, 1 } };

} // namespace

TEST( MRMesh, SweepConvexBodyCube )
{
    const auto res = sweepConvexBody( makeCube(), { { { 0, 0, 0 }, { 2, 0, 0 }, { 2, 3, 0 } } } );
    ASSERT_TRUE( res.has_value() );
    expectClean( *res );
    EXPECT_NEAR( res->volume(), 6, 1e-4 );
}

TEST( MRMesh, SweepConvexBodyTilted )
{
    const auto body = makeCylinder( 5, 20, 32 );
    const Contour3f path{ { 0, 0, 0 }, { 13, 7, 0 }, { 5, 31, 0 } };
    const auto upright = sweepConvexBody( body, { path } );
    ASSERT_TRUE( upright.has_value() );
    for ( const auto& axis : cTiltedAxes )
    {
        const auto rot = Matrix3f::rotation( Vector3f::plusZ(), axis );
        auto tiltedBody = body;
        tiltedBody.transform( AffineXf3f::linear( rot ) );
        for ( size_t i = 1; i < path.size(); ++i )
        {
            const auto uprightMove = sweepConvexBody( body, { { path[i - 1], path[i] } } );
            const auto move = sweepConvexBody( tiltedBody, { { rot * path[i - 1], rot * path[i] } } );
            ASSERT_TRUE( uprightMove.has_value() );
            ASSERT_TRUE( move.has_value() );
            // not checked for self-intersections: findSelfCollidingTriangles is not exact, and on some platforms it reports the coplanar triangles of a flat end
            ASSERT_NEAR( move->volume(), uprightMove->volume(), 1e-4 * uprightMove->volume() );
        }
        const auto tilted = sweepConvexBody( tiltedBody, { { rot * path[0], rot * path[1], rot * path[2] } } );
        ASSERT_TRUE( tilted.has_value() );
        EXPECT_NEAR( tilted->volume(), upright->volume(), 1e-3 * upright->volume() );
    }
}

TEST( MRMesh, SweepConvexBodyUncutCore )
{
    // the tool covers a box 6 high with rounded vertical edges, but its middle cube of size 2
    auto body = makeCylinder( 1, 2, 32 );
    body.transform( AffineXf3f::translation( { 0, 0, -1 } ) );
    Contours3f path;
    for ( float z : { -2.f, -0.7f, 0.7f, 2.f } )
        path.push_back( { { -2, -2, z }, { 2, -2, z }, { 2, 2, z }, { -2, 2, z }, { -2, -2, z } } );
    for ( float z : { -2.f, 2.f } )
        path.push_back( { { -2, -0.7f, z }, { 2, -0.7f, z }, { 2, 0.7f, z }, { -2, 0.7f, z } } );
    const auto res = sweepConvexBody( body, path );
    ASSERT_TRUE( res.has_value() );
    const auto expected = 6 * ( 32 + body.volume() / 2 ) - 8;
    EXPECT_NEAR( res->volume(), expected, 1e-3 * expected );
}

TEST( MRMesh, SweepTurningConvexBodyConstantNormal )
{
    const auto body = makeCylinder( 5, 20, 32 );
    const Contour3f path{ { 0, 0, 0 }, { 13, 7, 3 }, { 5, 31, 0 } };
    for ( const auto& axis : cTiltedAxes )
    {
        auto tiltedBody = body;
        tiltedBody.transform( AffineXf3f::linear( Matrix3f::rotation( Vector3f::plusZ(), axis ) ) );
        const auto expected = sweepConvexBody( tiltedBody, { path } );
        const auto res = sweepTurningConvexBody( body, Vector3f::plusZ(), { path }, { Contour3f( path.size(), axis ) } );
        ASSERT_TRUE( expected.has_value() );
        ASSERT_TRUE( res.has_value() );
        EXPECT_NEAR( res->volume(), expected->volume(), 1e-4 * expected->volume() );
    }
}

TEST( MRMesh, SweepTurningConvexBodySinglePoint )
{
    const auto body = makeCube();
    body.getAABBTree();
    const auto z = Vector3f::plusZ();
    const auto res = sweepTurningConvexBody( body, z, { { { 10, 0, 0 } }, { { 10.5f, 0, 0 }, { 13, 0, 0 } } }, { { z }, { z, z } } );
    ASSERT_TRUE( res.has_value() );
    expectClean( *res );
    EXPECT_NEAR( res->volume(), 4, 1e-4 );
}

TEST( MRMesh, SweepTurningConvexBodyTurn )
{
    const auto body = makeCylinder( 2, 20, 32 );
    const Vector3f to( 10, 0, 0 );
    const auto res = sweepTurningConvexBody( body, Vector3f::plusZ(), { { {}, to } }, { { Vector3f::plusZ(), Vector3f::plusX() } }, { .maxTurnDeviation = 0.2f } );
    ASSERT_TRUE( res.has_value() );
    for ( float t : { 0.f, 0.21f, 0.5f, 0.83f, 1.f } )
    {
        const auto rot = Matrix3f::rotation( Vector3f::plusY(), t * PI2_F );
        for ( auto v : body.topology.getValidVerts() )
            EXPECT_LE( res->signedDistance( t * to + rot * body.points[v] ), 0.01f );
    }
}

TEST( MRMesh, SharpenFlatEndsRounded )
{
    for ( const auto& axis : cTiltedAxes )
    {
        auto body = makeCylinder( 5, 20, 32 );
        const auto rot = Matrix3f::rotation( axis, PI2_F );
        body.transform( AffineXf3f::linear( rot ) );
        body.transform( AffineXf3f::linear( rot.transposed() ) );
        sharpenFlatEnds( body, 0.5f );
        EXPECT_EQ( body.topology.findNumHoles(), 0 );
        const auto box = body.computeBoundingBox();
        EXPECT_NEAR( box.min.z, -0.5f, 1e-3f );
        EXPECT_NEAR( box.max.z, 20.5f, 1e-3f );
    }
}

} // namespace MR
