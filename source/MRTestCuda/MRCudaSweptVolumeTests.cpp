#include <MRCuda/config.h>
#ifndef MRCUDA_NO_VOXELS
#include <MRCuda/MRCudaSweptVolume.h>
#include <MRMesh/MRCylinder.h>
#include <MRMesh/MREndMill.h>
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
    Expected<void> computeToolDistance( VoxelScalars& output, const Vector3i& dims, int zBegin, float voxelSize, const Vector3f& origin, float padding ) const override
        { return impl.computeToolDistance( output, dims, zBegin, voxelSize, origin, padding ); }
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

// neighbor parts have a common layer, and Marching Cubes needs the same distances there from both of them
TEST( MRCuda, SweptVolumeSameDistancesInAllParts )
{
    const Polyline3 path( Contour3f{ { 0.0f, 0.0f, 0.0f }, { 2.0f, 0.3f, 0.1f }, { 2.1f, 1.0f, 0.5f }, { 0.2f, 1.7f, 0.0f } } );
    EndMillTool tool;
    tool.length = 1;
    tool.diameter = 0.5f;
    tool.cutter.type = EndMillCutter::Type::Ball;

    const Vector3i dims( 40, 34, 25 ); // the parts below cover all layers
    const float voxelSize = 0.07f; // the positions of voxels are not exact in floats
    const Vector3f origin( -0.31f, -0.27f, -0.23f );
    const float padding = 3 * voxelSize;
    const size_t layerSize = size_t( dims.x ) * dims.y;

    Cuda::ComputeToolDistance comp;
    ASSERT_TRUE( comp.prepare( dims, path, tool ) );
    VoxelScalars whole( layerSize * dims.z );
    ASSERT_TRUE( comp.computeToolDistance( whole, dims, 0, voxelSize, origin, padding ) );
    EXPECT_TRUE( std::any_of( whole.vec.begin(), whole.vec.end(), [] ( float v ) { return v < 0; } ) );
    EXPECT_TRUE( std::any_of( whole.vec.begin(), whole.vec.end(), [] ( float v ) { return v > 0; } ) );

    constexpr int cPartLayers = 4;
    VoxelScalars part( layerSize * cPartLayers );
    for ( int zBegin = 0; zBegin + cPartLayers <= dims.z; zBegin += cPartLayers - 1 )
    {
        ASSERT_TRUE( comp.computeToolDistance( part, { dims.x, dims.y, cPartLayers }, zBegin, voxelSize, origin, padding ) );
        ASSERT_TRUE( std::equal( part.vec.begin(), part.vec.end(), whole.vec.begin() + layerSize * zBegin ) ) << "zBegin=" << zBegin;
    }
}

#endif
