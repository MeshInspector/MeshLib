#include <MRCuda/config.h>
#ifndef MRCUDA_NO_VOXELS
#include <MRCuda/MRCudaSweptVolume.h>
#include <MRMesh/MRCylinder.h>
#include <MRMesh/MRMesh.h>
#include <MRMesh/MRPolyline.h>
#include <MRVoxels/MRSweptVolume.h>

#include <gtest/gtest.h>

#include <algorithm>

using namespace MR;

namespace
{

// splits the volume into small parts
struct SmallParts : Cuda::ComputeToolDistance
{
    using ComputeToolDistance::prepare;
    Expected<Vector3i> prepare( const Vector3i& dims, const Polyline3& toolpath, const Polyline2& toolProfile ) override
    {
        auto res = ComputeToolDistance::prepare( dims, toolpath, toolProfile );
        if ( res )
            res->z = std::min( res->z, 5 );
        return res;
    }
};

// the same distances without the parts reduced on GPU
struct SmallFloatParts : IComputeToolDistance
{
    SmallParts impl;
    Expected<Vector3i> prepare( const Vector3i& dims, const Polyline3& toolpath, const EndMillTool& toolSpec ) override { return impl.prepare( dims, toolpath, toolSpec ); }
    Expected<Vector3i> prepare( const Vector3i& dims, const Polyline3& toolpath, const Polyline2& toolProfile ) override { return impl.prepare( dims, toolpath, toolProfile ); }
    Expected<void> computeToolDistance( VoxelScalars& output, const Vector3i& dims, float voxelSize, const Vector3f& origin, float padding ) const override
        { return impl.computeToolDistance( output, dims, voxelSize, origin, padding ); }
};

} // namespace

// the tool given only by its mesh must sweep the same volume as in the CPU version
TEST( MRCuda, SweptVolumeByToolMesh )
{
    const auto tool = makeCylinder( 0.5f, 1.0f, 64 );
    const Contour3f paths[] = {
        { { 0.0f, 0.0f, 0.0f }, { 2.0f, 0.3f, 0.1f }, { 2.1f, 1.0f, 0.5f }, { 0.2f, 1.7f, 0.0f } },
        { { 0.0625f, 0.0625f, 0.0f }, { 2.0625f, 0.0625f, 0.0f } }, // passes exactly through voxel centers
    };
    SmallParts toolDistance;
    SmallFloatParts floatToolDistance;
    for ( const auto& contour : paths )
    {
        const Polyline3 path( contour );
        const ComputeSweptVolumeParameters params{ .path = path, .toolMesh = tool, .voxelSize = 0.125f };

        const auto cpuMesh = computeSweptVolumeWithDistanceVolume( params );
        ASSERT_TRUE( cpuMesh ) << cpuMesh.error();
        const auto gpuMesh = computeSweptVolumeWithCustomToolDistance( toolDistance, params );
        ASSERT_TRUE( gpuMesh ) << gpuMesh.error();

        EXPECT_GT( cpuMesh->volume(), 0.0 );
        EXPECT_NEAR( gpuMesh->volume(), cpuMesh->volume(), 1e-4 );

        const auto floatMesh = computeSweptVolumeWithCustomToolDistance( floatToolDistance, params );
        ASSERT_TRUE( floatMesh ) << floatMesh.error();
        EXPECT_TRUE( gpuMesh->topology == floatMesh->topology );
        ASSERT_EQ( gpuMesh->points.size(), floatMesh->points.size() );
        for ( auto v = 0_v; v < gpuMesh->points.size(); ++v )
            ASSERT_NEAR( distance( gpuMesh->points[v], floatMesh->points[v] ), 0.f, 1e-5f );
    }
}

#endif
