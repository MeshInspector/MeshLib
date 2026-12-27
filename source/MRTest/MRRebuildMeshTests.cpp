#ifndef MESHLIB_NO_VOXELS
#include <MRMesh/MRCube.h>
#include <MRMesh/MRFastWindingNumber.h>
#include <MRMesh/MRMesh.h>
#include <MRVoxels/MRRebuildMesh.h>
#include <gtest/gtest.h>

namespace MR
{

TEST( MRMesh, RebuildMeshFwnFactory )
{
    Mesh mesh = makeCube();
    const int numFaces = mesh.topology.numValidFaces();

    int numCalls = 0, facesInCall = 0;
    RebuildMeshSettings settings;
    settings.voxelSize = 0.05f;
    settings.fwnFactory = [&] ( const Mesh& m )
    {
        ++numCalls;
        facesInCall = m.topology.numValidFaces();
        return std::make_shared<FastWindingNumber>( m );
    };

    // closed mesh without self-intersections needs no winding numbers
    auto res = rebuildMesh( mesh, settings );
    ASSERT_TRUE( res.has_value() );
    EXPECT_EQ( numCalls, 0 );

    // mesh with a hole: the factory receives the subdivided mesh
    mesh.topology.deleteFace( 0_f );
    mesh.invalidateCaches(); // the tree was built for the closed mesh
    res = rebuildMesh( mesh, settings );
    ASSERT_TRUE( res.has_value() );
    EXPECT_EQ( numCalls, 1 );
    EXPECT_GT( facesInCall, numFaces );
    EXPECT_TRUE( res->topology.isClosed() );
    EXPECT_NEAR( res->volume(), 1.0f, 0.05f );

    // and the input mesh if the subdivision is off
    settings.preSubdivide = false;
    res = rebuildMesh( mesh, settings );
    ASSERT_TRUE( res.has_value() );
    EXPECT_EQ( numCalls, 2 );
    EXPECT_EQ( facesInCall, numFaces - 1 );
}

} //namespace MR
#endif
