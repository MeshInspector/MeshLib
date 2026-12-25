#include <MRCuda/config.h>
#ifndef MRCUDA_NO_VOXELS
#include <MRCuda/MRCudaSweptVolume.h>
#include <MRMesh/MRCylinder.h>
#include <MRMesh/MRMesh.h>
#include <MRMesh/MRPolyline.h>
#include <MRVoxels/MRSweptVolume.h>

#include <gtest/gtest.h>

using namespace MR;

// the tool given only by its mesh must sweep the same volume as in the CPU version
TEST( MRCuda, SweptVolumeByToolMesh )
{
    const auto tool = makeCylinder( 0.5f, 1.0f, 64 );
    const Contour3f paths[] = {
        { { 0.0f, 0.0f, 0.0f }, { 2.0f, 0.3f, 0.1f }, { 2.1f, 1.0f, 0.5f }, { 0.2f, 1.7f, 0.0f } },
        { { 0.0625f, 0.0625f, 0.0f }, { 2.0625f, 0.0625f, 0.0f } }, // passes exactly through voxel centers
    };
    for ( const auto& contour : paths )
    {
        const Polyline3 path( contour );
        const ComputeSweptVolumeParameters params{ .path = path, .toolMesh = tool, .voxelSize = 0.125f };

        const auto cpuMesh = computeSweptVolumeWithDistanceVolume( params );
        ASSERT_TRUE( cpuMesh ) << cpuMesh.error();
        Cuda::ComputeToolDistance toolDistance;
        const auto gpuMesh = computeSweptVolumeWithCustomToolDistance( toolDistance, params );
        ASSERT_TRUE( gpuMesh ) << gpuMesh.error();

        EXPECT_GT( cpuMesh->volume(), 0.0 );
        EXPECT_NEAR( gpuMesh->volume(), cpuMesh->volume(), 1e-4 );
    }
}

#endif
