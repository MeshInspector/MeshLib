#include <MRCuda/config.h>
#ifndef MRCUDA_NO_VOXELS
#include <MRCuda/MRCudaBasic.h>
#include <MRCuda/MRCudaTest.h>
#include <MRMesh/MRChunkIterator.h>
#include <MRMesh/MRFinally.h>
#include <MRMesh/MRIsNaN.h>
#include <MRMesh/MRTriMesh.h>
#include <MRMesh/MRVolumeIndexer.h>
#include <MRVoxels/MRMarchingCubes.h>
#include <MRVoxels/MRVoxelsVolume.h>

#include <gtest/gtest.h>

#include <random>

using namespace MR;

TEST( MRCuda, FastestVolumePartSize )
{
    const size_t layerSize = 1024 * 1024; // 4 MiB
    const auto numParts = [&] ( int numLayers )
    {
        return chunkCount( numLayers * layerSize, Cuda::maxVolumePartSize( { 1024, 1024, numLayers } ), layerSize ); // with one common layer
    };
    EXPECT_EQ( numParts( 63 ), 1 );
    EXPECT_EQ( numParts( 64 ), 2 ); // 256 MiB
    EXPECT_EQ( numParts( 256 ), 4 ); // 1 GiB
    EXPECT_EQ( numParts( 1024 ), 8 ); // 4 GiB
    EXPECT_EQ( Cuda::maxVolumePartSize( { 2048, 2048, 16 } ), 10 * 4 * layerSize ); // at least 10 layers
    EXPECT_EQ( Cuda::maxVolumePartSize( { 2048, 2048, 40 } ), 15 * 4 * layerSize );
    EXPECT_EQ( Cuda::maxVolumePartSize( { 2048, 2048, 40 }, 15 ), 30 * 4 * layerSize ); // at least twice the common layers

    const auto oldMemory = Cuda::setVolumePartMemory( 100 * layerSize * sizeof( float ) );
    MR_FINALLY { Cuda::setVolumePartMemory( oldMemory ); };
    EXPECT_EQ( Cuda::maxVolumePartSize( { 1024, 1024, 256 } ), 100 * layerSize );
    EXPECT_EQ( Cuda::maxVolumePartSize( { 1024, 1024, 50 } ), 50 * layerSize );
    Cuda::setVolumePartMemory( 1 );
    EXPECT_EQ( Cuda::maxVolumePartSize( { 1024, 1024, 256 } ), 10 * layerSize );
    EXPECT_EQ( Cuda::maxVolumePartSize( { 1024, 1024, 256 }, 15 ), 30 * layerSize );
}

TEST( MRCuda, VolumePartSize )
{
    const Vector3i dims{ 130, 110, 45 };
    const size_t layerSize = 130 * 110;
    EXPECT_EQ( Cuda::maxVolumePartSize( dims ), 45 * layerSize );

    const auto oldLimit = Cuda::setCudaMemoryLimit( Cuda::minVolumePartMemory( dims ) );
    MR_FINALLY { Cuda::setCudaMemoryLimit( oldLimit ); };
    EXPECT_EQ( Cuda::maxVolumePartSize( dims ), 10 * layerSize );
    Cuda::setCudaMemoryLimit( 10 * layerSize * sizeof( float ) ); // no memory for the states of voxel blocks
    EXPECT_EQ( Cuda::maxVolumePartSize( dims ), 9 * layerSize );
}

// the parts packed on GPU must give the same mesh as the whole volume
TEST( MRCuda, VolumePacker )
{
    const Vector3i dims{ 130, 110, 103 };
    constexpr int cPartLayers = 35; // 3 parts with one common layer

    // noise with many values equal to iso, single invalid voxels, and the layers with only invalid, only lower and only higher values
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

    const MarchingCubesParams params{ .origin = Vector3f( 1, 2, 3 ), .iso = 0.25f };
    MarchingCubesByParts isoMesher( dims, params );
    while ( isoMesher.nextZ() + 1 < dims.z )
    {
        const auto first = volume.data.data() + indexer.sizeXY() * isoMesher.nextZ();
        const auto part = Cuda::packVolumePart( VoxelScalars( first, first + indexer.sizeXY() * cPartLayers ), Vector3i( dims.x, dims.y, cPartLayers ), volume.voxelSize, params.iso );
        ASSERT_TRUE( part ) << part.error();
        EXPECT_GT( part->crossings.size(), size_t( 1 ) << 18 ); // more than the packer copies at once
        const auto layerWords = part->invalids.size() / cPartLayers;
        for ( auto word = layerWords - 1; word < part->invalids.size(); word += layerWords ) // no bits after the end of a layer
            EXPECT_EQ( ( part->invalids[word] | part->lowerIso[word] ) >> indexer.sizeXY() % 64, 0 );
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
