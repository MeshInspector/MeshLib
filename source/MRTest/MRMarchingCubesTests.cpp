#include <MRMesh/MRMesh.h>
#include <MRMesh/MRBitSetParallelFor.h>
#include <MRMesh/MRIsNaN.h>
#include <MRMesh/MRTriMesh.h>
#include <MRMesh/MRVolumeIndexer.h>
#include <gtest/gtest.h>
#include <MRVoxels/MRMarchingCubes.h>
#include <algorithm>
#include <iterator>
#include <random>

namespace MR
{

TEST( MRMesh, MarchingCubes )
{
    SimpleVolume fltVol
    {
        .dims = { 10, 10, 10 },
        .voxelSize = { 1, 1, 1 }
    };
    fltVol.data.reserve( 1000 );
    for ( int z = 0; z < 10; ++z )
    {
        for ( int y = 0; y < 10; ++y )
        {
            for ( int x = 0; x < 10; ++x )
            {
                fltVol.data.push_back( Vector3f( x - 4.5f, y - 4.5f, z - 4.5f ).lengthSq() < sqr( 4 ) );
            }
        }
    }

    MarchingCubesParams vparams;
    vparams.iso = 0.5f;
    vparams.cb = [](float) { return true; };
    auto maybeMeshA = marchingCubes( fltVol, vparams );
    EXPECT_TRUE( maybeMeshA.has_value() );
    EXPECT_TRUE( maybeMeshA->topology.numValidFaces() > 0 );

    SimpleBinaryVolume binVol
    {
        .data = VoxelBitSet{ fltVol.data.size() },
        .dims = fltVol.dims,
        .voxelSize = fltVol.voxelSize
    };
    BitSetParallelForAll( binVol.data, [&]( VoxelId v )
    {
        if ( fltVol.data[v] > 0.5f )
            binVol.data.set( v );
    } );
    auto maybeMeshB = marchingCubes( binVol, vparams );
    EXPECT_TRUE( maybeMeshB.has_value() );
    EXPECT_TRUE( maybeMeshB->topology.numValidFaces() > 0 );
    EXPECT_EQ( *maybeMeshA, *maybeMeshB );
}

// cubes are found by 64-bit words: check the ends of rows and words, and two layers without lower voxels
TEST( MRMesh, MarchingCubesRowLength )
{
    std::mt19937 rng( 0 );
    for ( int dimX : { 1, 2, 63, 64, 65, 66, 130 } )
    {
        SimpleVolume vol{ .dims = { dimX, 5, 4 } };
        const VolumeIndexer indexer( vol.dims );
        vol.data.resize( indexer.size() );
        for ( auto& v : vol.data )
            v = rng() % 2 ? 1.f : -1.f;
        std::fill_n( vol.data.begin(), 2 * indexer.sizeXY(), 1.f );

        Vector<VoxelId> expectedCubes;
        for ( auto v = vol.data.beginId(); v < vol.data.endId(); ++v )
        {
            const auto pos = indexer.toPos( v );
            if ( !indexer.isInDims( pos + Vector3i::diagonal( 1 ) ) )
                continue;
            int numLower = 0;
            for ( int i = 0; i < 8; ++i )
                numLower += vol.data[indexer.toVoxelId( pos + Vector3i( i & 1, ( i >> 1 ) & 1, i >> 2 ) )] < 0;
            if ( numLower > 0 && numLower < 8 )
                expectedCubes.push_back( v );
        }

        Vector<VoxelId, FaceId> cubePerFace;
        ASSERT_TRUE( marchingCubesAsTriMesh( vol, { .iso = 0, .outVoxelPerFaceMap = &cubePerFace } ).has_value() );
        Vector<VoxelId> cubes;
        std::unique_copy( cubePerFace.begin(), cubePerFace.end(), std::back_inserter( cubes ) );
        EXPECT_EQ( cubes, expectedCubes ) << "dims.x = " << dimX;
    }
}

// the expected number of faces is from the previous voxel-by-voxel search
TEST( MRMesh, MarchingCubesInvalidVoxels )
{
    std::mt19937 rng( 0 );
    SimpleVolume vol{ .dims = { 65, 20, 20 } };
    vol.data.resize( VolumeIndexer( vol.dims ).size() );
    for ( auto& v : vol.data )
        v = rng() % 8 == 0 ? cQuietNan : rng() % 2 ? 1.f : -1.f;
    EXPECT_EQ( marchingCubesAsTriMesh( vol, { .iso = 0 } )->tris.size(), 31060 );
}

} //namespace MR
