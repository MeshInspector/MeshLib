#include "MRCudaPointsToDistanceVolume.h"
#ifndef MRCUDA_NO_VOXELS
#include "MRCudaPointsToDistanceVolume.cuh"

#include "MRCudaBasic.h"
#include "MRCudaMath.h"
#include "MRCudaPipeline.h"
#include "MRCudaPointCloud.h"
#include "MRCudaVolumePacker.h"

#include "MRMesh/MRChunkIterator.h"
#include "MRMesh/MRPointCloud.h"
#include "MRMesh/MRStringConvert.h"
#include "MRMesh/MRTimer.h"
#include "MRPch/MRSpdlog.h"

#include <algorithm>

namespace MR
{

namespace Cuda
{

Expected<MR::SimpleVolumeMinMax> pointsToDistanceVolume( const PointCloud& cloud, const MR::PointsToDistanceVolumeParams& params )
{
    MR_TIMER;

    auto cudaCloud = copyDataFrom( cloud, true, params.ptNormals );
    if ( !cudaCloud )
        return unexpected( std::move( cudaCloud.error() ) );

    PointsToDistanceVolumeParams cudaParams
    {
        .origin = fromVec( params.origin ),
        .voxelSize = fromVec( params.voxelSize ),
        .dimensions = fromVec( params.dimensions ),
        .sigma = params.sigma,
        .minWeight = params.minWeight,
        .invSigmaModifier = params.invSigmaModifier,
        .sqrtAngleWeight = params.sqrtAngleWeight
    };

    const auto totalSize = (size_t)params.dimensions.x * params.dimensions.y * params.dimensions.z;
    const auto bufferSize = maxBufferSizeAlignedByBlock( getCudaSafeMemoryLimit(), params.dimensions, sizeof( float ) );

    DynamicArrayF cudaVolume;
    CUDA_LOGE_RETURN_UNEXPECTED( cudaVolume.resize( bufferSize ) );

    MR::SimpleVolumeMinMax res;
    res.dims = params.dimensions;
    res.voxelSize = params.voxelSize;
    res.max = params.sigma * std::exp( -0.5f );
    res.min = -res.max;
    res.data.resize( totalSize );

    for ( const auto [offset, size] : splitByChunks( totalSize, bufferSize ) )
    {
        pointsToDistanceVolumeKernel( ( *cudaCloud )->data(), cudaVolume.data(), cudaParams, size, offset );
        CUDA_LOGE_RETURN_UNEXPECTED( cudaGetLastError() );

        CUDA_LOGE_RETURN_UNEXPECTED( cudaVolume.copyTo( res.data.data() + offset, size ) );
    }

    return res;
}

/// computes the volume by parts, each of them is brought from GPU memory by \p toHost( const DynamicArrayF& volume, const Vector3i& dims, Part& part ),
/// and then processed by \p addPart( const Part& part, int zOffset ) in parallel with the computation of the next one
template <typename Part, typename ToHost, typename AddPart>
static Expected<void> computeVolumeByParts( const PointCloud& cloud, const MR::PointsToDistanceVolumeParams& params,
    const Part& init, ToHost toHost, AddPart addPart, int layerOverlap )
{
    MR_TIMER;

    auto cudaCloud = copyDataFrom( cloud, true, params.ptNormals );
    if ( !cudaCloud )
        return unexpected( std::move( cudaCloud.error() ) );

    PointsToDistanceVolumeParams cudaParams
    {
        .origin = fromVec( params.origin ),
        .voxelSize = fromVec( params.voxelSize ),
        .dimensions = fromVec( params.dimensions ),
        .sigma = params.sigma,
        .minWeight = params.minWeight,
        .invSigmaModifier = params.invSigmaModifier, 
        .sqrtAngleWeight = params.sqrtAngleWeight
    };

    const auto layerSize = (size_t)params.dimensions.x * params.dimensions.y;
    const auto totalSize = layerSize * params.dimensions.z;
    const auto bufferSize = maxBufferSizeAlignedByBlock( getCudaSafeMemoryLimit(), params.dimensions, sizeof( float ) );
    if ( bufferSize != totalSize )
    {
        spdlog::debug( "Not enough free GPU memory to process all data at once; processing in several iterations" );
        spdlog::debug(
            "Required memory: {}, available memory: {}, iterations: {}",
            bytesString( totalSize * sizeof( float ) ),
            bytesString( bufferSize * sizeof( float ) ),
            chunkCount( totalSize, bufferSize )
        );
    }

    DynamicArrayF cudaVolume;
    CUDA_LOGE_RETURN_UNEXPECTED( cudaVolume.resize( bufferSize ) );

    const auto [begin, end] = splitByChunks( totalSize, bufferSize, layerSize * layerOverlap );
    return cudaPipeline( init, begin, end,
        [&] ( Part& part, Chunk chunk ) -> Expected<void>
        {
            pointsToDistanceVolumeKernel( ( *cudaCloud )->data(), cudaVolume.data(), cudaParams, chunk.size, chunk.offset );
            CUDA_LOGE_RETURN_UNEXPECTED( cudaGetLastError() );

            return toHost( cudaVolume, Vector3i( params.dimensions.x, params.dimensions.y, int( chunk.size / layerSize ) ), part );
        },
        [&] ( Part& part, Chunk chunk )
        {
            return addPart( part, int( chunk.offset / layerSize ) );
        }
    );
}

MRCUDA_API Expected<void> pointsToDistanceVolumeByParts( const PointCloud& cloud, const MR::PointsToDistanceVolumeParams& params,
    std::function<Expected<void> ( const SimpleVolumeMinMax&, int )> addPart, int layerOverlap )
{
    MR::SimpleVolumeMinMax init;
    init.voxelSize = params.voxelSize;
    init.max = params.sigma * std::exp( -0.5f );
    init.min = -init.max;

    return computeVolumeByParts( cloud, params, init,
        [] ( const DynamicArrayF& volume, const Vector3i& dims, MR::SimpleVolumeMinMax& part ) -> Expected<void>
        {
            part.dims = dims;
            part.data.resize( size_t( dims.x ) * dims.y * dims.z );
            CUDA_LOGE_RETURN_UNEXPECTED( volume.copyTo( part.data.data(), part.data.size() ) );
            return {};
        }, addPart, layerOverlap );
}

size_t pointsToDistanceVolumeMemory( const PointCloud& cloud, const Vector3i& dims, const VertNormals* ptNormals )
{
    constexpr size_t cMinLayerCount = 10;

    return
        pointCloudHeapBytes( cloud, true, ptNormals )
        + std::min( (size_t)dims.z, cMinLayerCount ) * dims.x * dims.y * sizeof( float )
    ;
}

bool ComputePointsToDistanceVolume::canCompute( const PointCloud& cloud, const MR::PointsToDistanceVolumeParams& params ) const
{
    const auto required = MR::Cuda::pointsToDistanceVolumeMemory( cloud, params.dimensions, params.ptNormals );
    const auto available = getCudaAvailableMemory();
    const bool res = required < available;
    spdlog::info( "{} GPU memory to build distance volume: required {}, available {}",
        res ? "Enough" : "Not enough", bytesString( required ), bytesString( available ) );
    return res;
}

Expected<MR::SimpleVolumeMinMax> ComputePointsToDistanceVolume::compute( const PointCloud& cloud, const MR::PointsToDistanceVolumeParams& params ) const
{
    return MR::Cuda::pointsToDistanceVolume( cloud, params );
}

Expected<void> ComputePointsToDistanceVolume::computeByParts( const PointCloud& cloud, const MR::PointsToDistanceVolumeParams& params,
    AddPartFunc addPart, int layerOverlap ) const
{
    return MR::Cuda::pointsToDistanceVolumeByParts( cloud, params, std::move( addPart ), layerOverlap );
}

Expected<void> ComputePointsToDistanceVolume::computeByIsoParts( const PointCloud& cloud, const MR::PointsToDistanceVolumeParams& params,
    float iso, AddIsoPartFunc addPart ) const
{
    VolumePacker packer;
    return computeVolumeByParts( cloud, params, IsoVolumePart{ .voxelSize = params.voxelSize },
        [&] ( const DynamicArrayF& volume, const Vector3i& dims, IsoVolumePart& part ) { return packer.pack( volume.data(), dims, iso, part ); },
        [&] ( const IsoVolumePart& part, int ) { return addPart( part ); }, 1 );
}

} //namespace Cuda

} //namespace MR
#endif
