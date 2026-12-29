#include <MRCuda/config.h>
#ifndef MRCUDA_NO_VOXELS
#include <MRCuda/MRCudaBasic.h>
#include <MRCuda/MRCudaPointsToDistanceVolume.h>
#include <MRMesh/MRFinally.h>
#include <MRMesh/MRPointCloud.h>
#include <MRMesh/MRMakeSphereMesh.h>
#include <MRMesh/MRMesh.h>
#include <MRMesh/MRTriMesh.h>
#include <MRVoxels/MRMarchingCubes.h>
#include <MRVoxels/MRPointsToDistanceVolume.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>

using namespace MR;

namespace
{

// compares the volumes made on CPU and on GPU (as a whole and by parts)
void testPointsToDistanceVolume( const PointCloud& cloud, const PointsToDistanceVolumeParams& params )
{
    const auto cpuRes = MR::pointsToDistanceVolume( cloud, params );
    ASSERT_TRUE( cpuRes.has_value() ) << cpuRes.error();
    const auto& cpu = cpuRes->data;

    const auto cudaRes = Cuda::pointsToDistanceVolume( cloud, params );
    ASSERT_TRUE( cudaRes.has_value() ) << cudaRes.error();
    const auto& cuda = cudaRes->data;
    ASSERT_EQ( cuda.size(), cpu.size() );

    Vector<float, VoxelId> parts( cpu.size(), 0.f );
    const size_t layerSize = size_t( params.dimensions.x ) * params.dimensions.y;
    const auto partsRes = Cuda::pointsToDistanceVolumeByParts( cloud, params,
        [&] ( const SimpleVolumeMinMax& part, int zOffset ) -> Expected<void>
    {
        const size_t partSize = layerSize * part.dims.z;
        const size_t offset = layerSize * zOffset;
        if ( offset + partSize > parts.size() || partSize > part.data.size() )
            return unexpected( "invalid part" );
        std::copy_n( part.data.data(), partSize, parts.data() + offset );
        return {};
    }, 1 );
    ASSERT_TRUE( partsRes.has_value() ) << partsRes.error();

    // a few voxels may differ: the weight of a voxel can be just at minWeight,
    // and a point on the very border of the ball of a voxel may be taken or not
    const float eps = 1e-4f * params.sigma;
    size_t numValid = 0, numMismatched = 0, numDifferent = 0;
    for ( auto v = 0_vox; v < cpu.size(); ++v )
    {
        const bool cpuNan = std::isnan( cpu[v] );
        if ( !cpuNan )
            ++numValid;
        if ( std::isnan( cuda[v] ) != cpuNan || std::isnan( parts[v] ) != cpuNan )
            ++numMismatched;
        else if ( !cpuNan && ( std::abs( cuda[v] - cpu[v] ) > eps || std::abs( parts[v] - cpu[v] ) > eps ) )
            ++numDifferent;
    }
    ASSERT_GT( numValid, cpu.size() / 100 );
    ASSERT_LE( numMismatched, numValid / 1000 );
    ASSERT_LE( numDifferent, numValid / 1000 );

    // the parts reduced on GPU must give the same mesh as the whole volume
    const MarchingCubesParams mcParams{ .origin = params.origin, .lessInside = true };
    MarchingCubesByParts isoMesher( params.dimensions, mcParams );
    ASSERT_TRUE( Cuda::ComputePointsToDistanceVolume{}.computeByIsoParts( cloud, params, mcParams.iso,
        [&] ( const IsoVolumePart& part ) { return isoMesher.addIsoPart( part ); } ) );
    const auto mesh = marchingCubesAsTriMesh( *cudaRes, mcParams );
    const auto isoMesh = isoMesher.finalize();
    ASSERT_TRUE( mesh && isoMesh );
    EXPECT_GT( mesh->tris.size(), 0 );
    EXPECT_TRUE( mesh->tris == isoMesh->tris );
    ASSERT_EQ( mesh->points.size(), isoMesh->points.size() );
    for ( auto v = 0_v; v < mesh->points.size(); ++v )
        ASSERT_NEAR( distance( mesh->points[v], isoMesh->points[v] ), 0.f, 1e-5f );
}

} // namespace

TEST( MRCuda, PointsToDistanceVolume )
{
    const auto sphere = makeUVSphere( 1.f, 32, 32 );
    PointCloud cloud;
    cloud.points = sphere.points;
    cloud.validPoints = sphere.topology.getValidVerts();
    cloud.normals.resize( cloud.points.size() );
    for ( auto v : cloud.validPoints )
        cloud.normals[v] = cloud.points[v].normalized();

    PointsToDistanceVolumeParams params;
    params.dimensions = Vector3i( 40, 40, 43 );
    params.origin = Vector3f::diagonal( -1.3f );
    params.voxelSize = Vector3f::diagonal( 2.6f / 40 );
    params.sigma = 0.2f;
    testPointsToDistanceVolume( cloud, params );

    params.sqrtAngleWeight = true;
    testPointsToDistanceVolume( cloud, params );

    params.sqrtAngleWeight = false;
    params.invSigmaModifier = 1.5f;
    testPointsToDistanceVolume( cloud, params );
}

// the bits of the voxels must not depend on whether large parts are copied to pinned memory
TEST( MRCuda, PointsToDistanceVolumePinned )
{
    PointCloud cloud;
    cloud.addPoint( Vector3f( 512, 512, 300 ), Vector3f::plusZ() );
    PointsToDistanceVolumeParams params;
    params.dimensions = Vector3i( 1024, 1024, 600 );
    params.sigma = 50;
    params.minWeight = 0.1f;

    const auto getBits = [&] ( size_t partLayers )
    {
        const auto oldLimit = Cuda::setCudaMemoryLimit( partLayers * 1024 * 1024 * sizeof( float ) );
        MR_FINALLY { Cuda::setCudaMemoryLimit( oldLimit ); };
        std::array<BitSet::Blocks, 2> res;
        EXPECT_TRUE( Cuda::ComputePointsToDistanceVolume{}.computeByIsoParts( cloud, params, 0, [&] ( const IsoVolumePart& part ) -> Expected<void>
        {
            // the first layer of a part repeats the last one of the previous part
            const auto skip = res[0].empty() ? 0 : 1024 * 1024 / 64;
            res[0].insert( res[0].end(), part.invalids.begin() + skip, part.invalids.end() );
            res[1].insert( res[1].end(), part.lowerIso.begin() + skip, part.lowerIso.end() );
            return {};
        } ) );
        return res;
    };
    const auto pinned = getBits( 128 ), notPinned = getBits( 127 ); // 32 MB in two bit sets of a part, and less
    EXPECT_EQ( pinned[0].size(), 600 * 1024 * 1024 / 64 );
    EXPECT_TRUE( pinned == notPinned );
}
#endif
