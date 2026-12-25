#include <MRCuda/config.h>
#ifndef MRCUDA_NO_VOXELS
#include <MRCuda/MRCudaTest.h>
#include <MRMesh/MRIsNaN.h>
#include <MRMesh/MRTriMesh.h>
#include <MRMesh/MRVolumeIndexer.h>
#include <MRVoxels/MRMarchingCubes.h>
#include <MRVoxels/MRVoxelsVolume.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <random>

using namespace MR;

// the parts packed on GPU must give the same mesh as the original parts
TEST( MRCuda, VolumePacker )
{
    const Vector3i dims{ 130, 110, 103 };
    constexpr int cPartLayers = 35; // 3 parts with one common layer
    constexpr float cIso = 0.25f;

    // noise with many values equal to iso, single invalid voxels, and the layers with only invalid, only lower and only higher values
    const VolumeIndexer indexer( dims );
    VoxelScalars values( indexer.size() );
    std::mt19937 gen;
    for ( auto v = 0_vox; v < values.size(); ++v )
    {
        const int z = indexer.toPos( v ).z;
        const auto random = gen();
        if ( random % 8 == 0 || z / 2 == 40 )
            values[v] = cQuietNan;
        else if ( z / 2 == 45 )
            values[v] = z % 2 ? 1.0f : -1.0f;
        else
            values[v] = float( random / 8 % 9 ) / 4 - 1;
    }

    const MarchingCubesParams params{ .origin = Vector3f( 1, 2, 3 ), .iso = cIso };
    MarchingCubesByParts mesher( dims, params ), isoMesher( dims, params );
    while ( mesher.nextZ() + 1 < dims.z )
    {
        const auto first = values.data() + indexer.sizeXY() * mesher.nextZ();
        const SimpleVolume part
        {
            .data = VoxelScalars( first, first + indexer.sizeXY() * cPartLayers ),
            .dims = Vector3i( dims.x, dims.y, cPartLayers ),
            .voxelSize = Vector3f( 0.1f, 0.2f, 0.3f )
        };
        auto isoPart = Cuda::packVolumePart( part.data, part.dims, cIso );
        ASSERT_TRUE( isoPart ) << isoPart.error();
        EXPECT_GT( isoPart->crossings.size(), size_t( 1 ) << 18 ); // more than the packer copies at once

        ASSERT_TRUE( mesher.addPart( part ) );
        ASSERT_TRUE( isoMesher.addIsoPart( *isoPart, part.voxelSize ) );
    }

    const auto mesh = mesher.finalize();
    const auto isoMesh = isoMesher.finalize();
    ASSERT_TRUE( mesh && isoMesh );
    EXPECT_GT( mesh->tris.size(), 0 );
    EXPECT_TRUE( mesh->tris == isoMesh->tris );
    ASSERT_EQ( mesh->points.size(), isoMesh->points.size() );
    float maxDist = 0; // compilers can round the points of the two paths differently on ARM
    for ( auto v = 0_v; v < mesh->points.size(); ++v )
        maxDist = std::max( maxDist, distance( mesh->points[v], isoMesh->points[v] ) );
    EXPECT_LT( maxDist, 1e-4f );
}
#endif
