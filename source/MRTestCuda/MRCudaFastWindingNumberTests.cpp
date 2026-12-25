#include <MRCuda/config.h>
#include <MRCuda/MRCudaFastWindingNumber.h>
#include <MRMesh/MRAffineXf3.h>
#include <MRMesh/MRBox.h>
#include <MRMesh/MRDistanceToMeshOptions.h>
#include <MRMesh/MRFastWindingNumber.h>
#include <MRMesh/MRMatrix3.h>
#include <MRMesh/MRMesh.h>
#include <MRMesh/MRTorus.h>
#include <MRMesh/MRVector.h>
#ifndef MRCUDA_NO_VOXELS
#include <MRMesh/MRTriMesh.h>
#include <MRVoxels/MRMarchingCubes.h>
#include <MRVoxels/MROffset.h>
#include <MRVoxels/MRVoxelsVolume.h>
#endif

#include <gtest/gtest.h>

#include <cmath>

using namespace MR;

namespace
{

AffineXf3f gridToMesh( const Box3f& box, const Vector3i& dims )
{
    const auto size = box.size();
    return AffineXf3f( Matrix3f::scale( size.x / ( dims.x - 1 ), size.y / ( dims.y - 1 ), size.z / ( dims.z - 1 ) ), box.min );
}

} // namespace

// the output vectors are empty on input and must be resized by the calls
TEST( MRCuda, FastWindingNumberFromGrid )
{
    const auto torus = makeTorus( 1.0f, 0.3f, 32, 16 );
    const Vector3i dims{ 24, 24, 12 };
    auto box = torus.computeBoundingBox();
    box.include( box.min - Vector3f::diagonal( 0.1f ) );
    box.include( box.max + Vector3f::diagonal( 0.1f ) );
    const auto xf = gridToMesh( box, dims );
    const auto numVoxels = size_t( dims.x ) * dims.y * dims.z;

    FastWindingNumber cpu( torus );
    Cuda::FastWindingNumber gpu( torus );

    std::vector<float> cpuWn, gpuWn;
    ASSERT_TRUE( cpu.calcFromGrid( cpuWn, dims, xf, 2, {} ) );
    auto r = gpu.calcFromGrid( gpuWn, dims, xf, 2, {} );
    ASSERT_TRUE( r ) << r.error();
    ASSERT_EQ( gpuWn.size(), numVoxels );
    for ( size_t i = 0; i < numVoxels; ++i )
        ASSERT_NEAR( gpuWn[i], cpuWn[i], 1e-3f ) << "voxel " << i;

    VoxelScalars parts;
    r = gpu.calcFromGridByParts( [&] ( VoxelScalars&& data, const Vector3i&, int zOffset ) -> Expected<void>
    {
        EXPECT_EQ( parts.size(), size_t( dims.x ) * dims.y * zOffset );
        parts.vec.insert( parts.vec.end(), data.begin(), data.end() );
        return {};
    }, dims, xf, 2, 0, {} );
    ASSERT_TRUE( r ) << r.error();
    ASSERT_EQ( parts.size(), numVoxels );
    for ( size_t i = 0; i < numVoxels; ++i )
        ASSERT_EQ( parts.vec[i], gpuWn[i] ) << "voxel " << i;

    r = gpu.calcFromGridByParts( [] ( VoxelScalars&&, const Vector3i&, int ) -> Expected<void> { ADD_FAILURE(); return {}; },
        dims, xf, 2, 0, [] ( float v ) { return v < 0.7f; } ); // canceled right after the first part is computed
    EXPECT_FALSE( r );

    for ( auto [minDist, maxDist] : { std::pair( -0.2f, 0.2f ), std::pair( 0.05f, 0.2f ), std::pair( -0.2f, -0.05f ) } )
    {
        DistanceToMeshOptions opts;
        opts.minDist = minDist;
        opts.maxDist = maxDist;
        VoxelScalars cpuDist, gpuDist;
        ASSERT_TRUE( cpu.calcFromGridWithDistances( cpuDist, dims, xf, opts, {} ) );
        r = gpu.calcFromGridWithDistances( gpuDist, dims, xf, opts, {} );
        ASSERT_TRUE( r ) << r.error();
        ASSERT_EQ( gpuDist.size(), numVoxels );
        for ( size_t i = 0; i < numVoxels; ++i )
        {
            const float g = gpuDist.vec[i], c = cpuDist.vec[i];
            ASSERT_EQ( std::isnan( g ), std::isnan( c ) ) << "voxel " << i;
            if ( !std::isnan( c ) )
            {
                ASSERT_NEAR( g, c, 1e-5f ) << "voxel " << i;
            }
        }
    }
}

#ifndef MRCUDA_NO_VOXELS
// the parts reduced on GPU must give the same mesh as the parts with all distances
TEST( MRCuda, SignedDistancesByIsoParts )
{
    const auto torus = makeTorus( 1.0f, 0.3f, 32, 16 );
    const Vector3i dims{ 60, 60, 20 };
    const auto voxelSize = Vector3f::diagonal( 0.05f );
    const MarchingCubesParams mcParams{ .origin = Vector3f( -1.5f, -1.5f, -0.5f ), .iso = 0.1f, .lessInside = true };
    const AffineXf3f xf( Matrix3f::scale( voxelSize ), mcParams.origin + 0.5f * voxelSize );
    Cuda::FastWindingNumber fwn( torus );
    for ( bool nullOutside : { false, true } )
    {
        DistanceToMeshOptions opts;
        opts.minDist = 0.04f;
        opts.maxDist = 0.16f;
        opts.nullOutsideMinMax = nullOutside;
        MarchingCubesByParts mesher( dims, mcParams ), isoMesher( dims, mcParams );
        ASSERT_TRUE( fwn.calcFromGridWithDistancesByParts( [&] ( VoxelScalars&& data, const Vector3i& partDims, int )
        {
            return mesher.addPart( { .data = std::move( data ), .dims = partDims, .voxelSize = voxelSize } );
        }, dims, xf, opts, 1, {} ) );
        ASSERT_TRUE( fwn.calcFromGridWithDistancesByIsoParts( [&] ( const IsoVolumePart& part ) { return isoMesher.addIsoPart( part ); },
            mcParams.iso, voxelSize, dims, xf, opts, {} ) );
        const auto mesh = mesher.finalize();
        const auto isoMesh = isoMesher.finalize();
        ASSERT_TRUE( mesh && isoMesh );
        EXPECT_GT( mesh->tris.size(), 0 );
        EXPECT_TRUE( mesh->tris == isoMesh->tris );
        ASSERT_EQ( mesh->points.size(), isoMesh->points.size() );
        for ( auto v = 0_v; v < mesh->points.size(); ++v )
            ASSERT_NEAR( distance( mesh->points[v], isoMesh->points[v] ), 0.f, 1e-5f );
    }
}

TEST( MRCuda, OffsetByWindingNumber )
{
    const auto torus = makeTorus( 1.0f, 0.3f, 32, 16 );
    OffsetParameters params;
    params.voxelSize = 0.05f;
    params.signDetectionMode = SignDetectionMode::HoleWindingRule;
    const auto cpuMesh = mcOffsetMesh( torus, 0.1f, params );
    ASSERT_TRUE( cpuMesh ) << cpuMesh.error();
    params.fwn = std::make_shared<Cuda::FastWindingNumber>( torus );
    const auto gpuMesh = mcOffsetMesh( torus, 0.1f, params );
    ASSERT_TRUE( gpuMesh ) << gpuMesh.error();

    EXPECT_GT( cpuMesh->volume(), torus.volume() );
    EXPECT_NEAR( gpuMesh->volume(), cpuMesh->volume(), 1e-3 );
}
#endif
