#include <MRCuda/config.h>
#ifndef MRCUDA_NO_VOXELS
#include <MRCuda/MRCudaTest.h>
#include <MRMesh/MRIsNaN.h>
#include <MRMesh/MRTriMesh.h>
#include <MRMesh/MRVolumeIndexer.h>
#include <MRVoxels/MRMarchingCubes.h>
#include <MRVoxels/MRVoxelsVolume.h>

#include <gtest/gtest.h>

#include <cstring>
#include <random>
#include <thread>

using namespace MR;

// noise with many values equal to 0.25, single invalid voxels, and the layers with only invalid, only lower and only higher values
static SimpleVolume makeNoise( const Vector3i& dims )
{
    const VolumeIndexer indexer( dims );
    SimpleVolume volume{ .data = VoxelScalars( indexer.size() ), .dims = dims, .voxelSize = Vector3f( 0.1f, 0.2f, 0.3f ) };
    std::mt19937 gen;
    for ( auto v = 0_vox; v < volume.data.size(); ++v )
    {
        const int z = indexer.toPos( v ).z;
        const auto random = gen();
        if ( random % 8 == 0 || z / 2 == 40 )
            volume.data[v] = cQuietNan;
        else if ( z / 2 == 45 )
            volume.data[v] = z % 2 ? 1.0f : -1.0f;
        else
            volume.data[v] = float( random / 8 % 9 ) / 4 - 1;
    }
    return volume;
}

// the parts packed on GPU must give the same mesh as the whole volume
TEST( MRCuda, VolumePacker )
{
    const Vector3i dims{ 130, 110, 103 };
    constexpr int cPartLayers = 35; // 3 parts with one common layer
    const VolumeIndexer indexer( dims );
    const auto volume = makeNoise( dims );

    const MarchingCubesParams params{ .origin = Vector3f( 1, 2, 3 ), .iso = 0.25f };
    MarchingCubesByParts isoMesher( dims, params );
    while ( isoMesher.nextZ() + 1 < dims.z )
    {
        const auto first = volume.data.data() + indexer.sizeXY() * isoMesher.nextZ();
        const auto part = Cuda::packVolumePart( VoxelScalars( first, first + indexer.sizeXY() * cPartLayers ), Vector3i( dims.x, dims.y, cPartLayers ), volume.voxelSize, params.iso );
        ASSERT_TRUE( part ) << part.error();
        EXPECT_GT( part->crossings.size(), size_t( 1 ) << 18 ); // more than the packer copies at once
        ASSERT_TRUE( isoMesher.addIsoPart( *part ) );
    }

    const auto mesh = marchingCubesAsTriMesh( volume, params );
    const auto isoMesh = isoMesher.finalize();
    ASSERT_TRUE( mesh && isoMesh );
    EXPECT_GT( mesh->tris.size(), 0 );
    EXPECT_TRUE( mesh->tris == isoMesh->tris );
    ASSERT_EQ( mesh->points.size(), isoMesh->points.size() );
    for ( auto v = 0_v; v < mesh->points.size(); ++v )
        ASSERT_NEAR( distance( mesh->points[v], isoMesh->points[v] ), 0.f, 1e-4f );
}

// the parts packed one after another in the same pinned memory must not change, also if two threads do it at once
TEST( MRCuda, VolumePackerPinned )
{
    const Vector3i dims{ 130, 110, 103 };
    constexpr int cPartLayers = 20; // the last part is smaller
    constexpr float cIso = 0.25f;
    const auto volume = makeNoise( dims );

    auto check = [&]
    {
        int z = 0;
        const auto res = Cuda::packVolumePartsPinned( volume.data, dims, volume.voxelSize, cIso, cPartLayers, [&] ( const IsoVolumePart& part ) -> Expected<void>
        {
            const auto first = volume.data.data() + size_t( dims.x ) * dims.y * z;
            const auto expected = Cuda::packVolumePart( VoxelScalars( first, first + size_t( dims.x ) * dims.y * part.dims.z ), part.dims, volume.voxelSize, cIso );
            if ( !expected )
                return unexpected( expected.error() );
            EXPECT_TRUE( part.invalids == expected->invalids );
            EXPECT_TRUE( part.lowerIso == expected->lowerIso );
            EXPECT_EQ( part.crossings.size(), expected->crossings.size() );
            EXPECT_EQ( std::memcmp( part.crossings.data(), expected->crossings.data(), std::min( part.crossings.size(), expected->crossings.size() ) * sizeof( VoxelCrossing ) ), 0 );
            z += part.dims.z - 1;
            return {};
        } );
        EXPECT_TRUE( res ) << res.error();
        EXPECT_EQ( z, dims.z - 1 );
    };
    std::thread other( check );
    check();
    other.join();
}

// positions above 2^24 are not exact in float
TEST( MRCuda, VolumePackerBigLayer )
{
    const Vector3i dims{ 4097, 4097, 2 };
    const VolumeIndexer indexer( dims );
    const VoxelId lastInLayer( indexer.sizeXY() - 1 );
    VoxelScalars values( indexer.size(), 1.0f );
    values[lastInLayer] = -1.0f;

    const auto part = Cuda::packVolumePart( values, dims, Vector3f::diagonal( 1.0f ), 0.0f );
    ASSERT_TRUE( part ) << part.error();
    ASSERT_EQ( part->crossings.size(), 3 ); // that voxel and its previous neighbors in X and Y
    EXPECT_EQ( part->crossings.back().voxel, lastInLayer );
}
#endif
