#include <MRMesh/MRGridPlate.h>
#include <MRMesh/MRMesh.h>
#include <MRMesh/MRBox.h>
#include <MRMesh/MRMeshCollide.h>
#include <MRMesh/MRMeshComponents.h>
#include <MRMesh/MRVector2.h>
#include <gtest/gtest.h>

namespace MR
{

TEST( MRMesh, GridPlate )
{
    struct Params { Vector2f hole, wall; float height; Vector2i num; };
    for ( const auto& p : {
        Params{ { 1, 1 }, { 0.2f, 0.2f }, 0.5f, { 3, 3 } },
        Params{ { 1, 2 }, { 0.3f, 0.1f }, 1.0f, { 1, 1 } },
        Params{ { 0.5f, 1.5f }, { 0.25f, 0.5f }, 0.75f, { 5, 2 } } } )
    {
        const auto mesh = makeGridPlate( p.hole, p.wall, p.height, p.num );
        EXPECT_TRUE( mesh.topology.isClosed() );
        EXPECT_EQ( MeshComponents::getNumComponents( mesh ), 1 );
        EXPECT_TRUE( findSelfCollidingTriangles( mesh ).value().empty() );

        const float sizeX = p.num.x * ( p.hole.x + p.wall.x ) + p.wall.x;
        const float sizeY = p.num.y * ( p.hole.y + p.wall.y ) + p.wall.y;
        const double expected = ( double( sizeX ) * sizeY - double( p.num.x ) * p.num.y * p.hole.x * p.hole.y ) * p.height;
        EXPECT_NEAR( mesh.volume(), expected, 1e-5 * expected );

        const auto box = mesh.computeBoundingBox();
        EXPECT_NEAR( ( box.min - Vector3f{} ).length(), 0, 1e-6f );
        EXPECT_NEAR( ( box.max - Vector3f( sizeX, sizeY, p.height ) ).length(), 0, 1e-5f );
    }
}

} //namespace MR
