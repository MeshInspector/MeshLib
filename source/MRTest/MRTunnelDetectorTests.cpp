#include <MRMesh/MRTunnelDetector.h>
#include <MRMesh/MRMakeSphereMesh.h>
#include <MRMesh/MRMesh.h>
#include <MRMesh/MRTorus.h>
#include <gtest/gtest.h>

namespace MR
{

TEST( MRMesh, FindMultiBoundaryNeighborhoodVerts )
{
    // tube circumference is 2*pi*0.1, so a neighborhood of radius 0.5 wraps around it, and one of radius 0.2 does not
    const auto torus = makeTorus( 1.0f, 0.1f, 64, 16 );
    const auto all = findMultiBoundaryNeighborhoodVerts( torus, 0.5f );
    ASSERT_TRUE( all.has_value() );
    EXPECT_EQ( *all, torus.topology.getValidVerts() );

    const auto none = findMultiBoundaryNeighborhoodVerts( torus, 0.2f );
    ASSERT_TRUE( none.has_value() );
    EXPECT_TRUE( none->none() );

    const auto sphere = makeUVSphere( 1.0f, 32, 32 );
    const auto sphereRes = findMultiBoundaryNeighborhoodVerts( sphere, 0.5f );
    ASSERT_TRUE( sphereRes.has_value() );
    EXPECT_TRUE( sphereRes->none() );
}

} //namespace MR
