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

/// at least so many layers of voxels must fit in GPU memory
constexpr size_t cMinLayerCount = 10;

static Expected<void> computeDistances( float* volume, const PointCloudData& cloud, const MR::PointsToDistanceVolumeParams& params, Chunk chunk,
    DynamicArray<VoxelBlockState>& states )
{
    const PointsToDistanceVolumeParams cudaParams
    {
        .origin = fromVec( params.origin ),
        .voxelSize = fromVec( params.voxelSize ),
        .sigma = params.sigma,
        .minWeight = params.minWeight,
        .invSigmaModifier = params.invSigmaModifier,
        .sqrtAngleWeight = params.sqrtAngleWeight
    };

    const auto layerSize = (size_t)params.dimensions.x * params.dimensions.y;
    assert( chunk.offset % layerSize == 0 && chunk.size % layerSize == 0 );
    GridPart part;
    part.dims = fromVec( params.dimensions );
    part.zBegin = int( chunk.offset / layerSize );
    part.zEnd = int( ( chunk.offset + chunk.size ) / layerSize );
    const auto exactRadius = 0.5f * ( cVoxelBlockSize - 1 ) * params.voxelSize.length();
    const auto gridEnd = params.origin + mult( params.voxelSize, Vector3f( params.dimensions ) );
    const auto maxCoord = params.origin.length() + gridEnd.length(); // not less than the distance from zero to any corner of the grid
    part.blockRadius = 1.001f * exactRadius + 1e-6f * ( maxCoord + cudaParams.maxInfluenceDistance() ); // to compensate rounding errors in voxel centers and in distances

    // only grows, because it is slow to allocate GPU memory again in every part
    if ( states.size() < part.numBlocks() )
        CUDA_LOGE_RETURN_UNEXPECTED( states.resize( part.numBlocks() ) );
    findVoxelBlocksNearPoints( part, cloud, cudaParams, states.data() );
    CUDA_LOGE_RETURN_UNEXPECTED( cudaGetLastError() );
    computeVoxelDistances( part, cloud, cudaParams, states.data(), volume );
    CUDA_LOGE_RETURN_UNEXPECTED( cudaGetLastError() );
    return {};
}

Expected<MR::SimpleVolumeMinMax> pointsToDistanceVolume( const PointCloud& cloud, const MR::PointsToDistanceVolumeParams& params )
{
    MR_TIMER;

    auto cudaCloud = copyDataFrom( cloud, true, params.ptNormals );
    if ( !cudaCloud )
        return unexpected( std::move( cudaCloud.error() ) );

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

    DynamicArray<VoxelBlockState> blockStates;
    for ( const auto chunk : splitByChunks( totalSize, bufferSize ) )
    {
        if ( auto ok = computeDistances( cudaVolume.data(), ( *cudaCloud )->data(), params, chunk, blockStates ); !ok )
            return unexpected( std::move( ok.error() ) );

        CUDA_LOGE_RETURN_UNEXPECTED( cudaVolume.copyTo( res.data.data() + chunk.offset, chunk.size ) );
    }

    return res;
}

/// \p arrays are bit sets of a part to be allocated in advance
template <typename Part, typename... Arrays>
static Expected<void> computeVolumeByParts( const PointCloud& cloud, const MR::PointsToDistanceVolumeParams& params, int layerOverlap,
    std::function<Expected<void> ( Part& part, const DynamicArrayF& volume, const Vector3i& dims, const VoxelBlockState* blockStates, int zBegin )> toHost,
    std::function<Expected<void> ( const Part& part, int zOffset )> addPart, Arrays Part::*... arrays )
{
    MR_TIMER;

    auto cudaCloud = copyDataFrom( cloud, true, params.ptNormals );
    if ( !cudaCloud )
        return unexpected( std::move( cudaCloud.error() ) );

    const auto layerSize = (size_t)params.dimensions.x * params.dimensions.y;
    const auto totalSize = layerSize * params.dimensions.z;
    // larger parts are slower: their buffers take longer to allocate, and CPU and GPU work less in parallel
    const auto maxPartBytes = std::max( size_t( 4 ) << 30, cMinLayerCount * layerSize * sizeof( float ) );
    const auto bufferSize = maxBufferSizeAlignedByBlock( std::min( getCudaSafeMemoryLimit(), maxPartBytes ), params.dimensions, sizeof( float ) );
    if ( bufferSize != totalSize )
    {
        spdlog::debug(
            "Processing in several iterations; required memory: {}, memory of one part: {}, iterations: {}",
            bytesString( totalSize * sizeof( float ) ),
            bytesString( bufferSize * sizeof( float ) ),
            chunkCount( totalSize, bufferSize, layerSize * layerOverlap )
        );
    }

    DynamicArrayF cudaVolume;
    CUDA_LOGE_RETURN_UNEXPECTED( cudaVolume.resize( bufferSize ) );
    DynamicArray<VoxelBlockState> blockStates;

    const auto [begin, end] = splitByChunks( totalSize, bufferSize, layerSize * layerOverlap );
    return cudaPipeline( Part{}, begin, end,
        [&] ( Part& part, Chunk chunk ) -> Expected<void>
        {
            MR_RETURN_IF_UNEXPECTED( computeDistances( cudaVolume.data(), ( *cudaCloud )->data(), params, chunk, blockStates ) )

            return toHost( part, cudaVolume, Vector3i( params.dimensions.x, params.dimensions.y, int( chunk.size / layerSize ) ),
                blockStates.data(), int( chunk.offset / layerSize ) );
        },
        [&] ( Part& part, Chunk chunk )
        {
            return addPart( part, int( chunk.offset / layerSize ) );
        },
        VolumePartData{ nullptr, { params.dimensions.x, params.dimensions.y, int( bufferSize / layerSize ) }, 0 }.wordCount(), arrays...
    );
}

MRCUDA_API Expected<void> pointsToDistanceVolumeByParts( const PointCloud& cloud, const MR::PointsToDistanceVolumeParams& params,
    std::function<Expected<void> ( const SimpleVolumeMinMax&, int )> addPart, int layerOverlap )
{
    return computeVolumeByParts<SimpleVolumeMinMax>( cloud, params, layerOverlap,
        [&] ( SimpleVolumeMinMax& part, const DynamicArrayF& volume, const Vector3i& dims, const VoxelBlockState*, int ) -> Expected<void>
        {
            part.dims = dims;
            part.voxelSize = params.voxelSize;
            part.max = params.sigma * std::exp( -0.5f );
            part.min = -part.max;
            part.data.resize( size_t( dims.x ) * dims.y * dims.z );
            CUDA_LOGE_RETURN_UNEXPECTED( volume.copyTo( part.data.data(), part.data.size() ) );
            return {};
        }, std::move( addPart ) );
}

size_t pointsToDistanceVolumeMemory( const PointCloud& cloud, const Vector3i& dims, const VertNormals* ptNormals )
{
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
    return computeVolumeByParts<IsoVolumePart>( cloud, params, 1,
        [&] ( IsoVolumePart& part, const DynamicArrayF& volume, const Vector3i& dims, const VoxelBlockState* blockStates, int zBegin )
        {
            return packer.pack( part, volume, dims, params.voxelSize, iso, blockStates, zBegin );
        },
        [&] ( const IsoVolumePart& part, int ) { return addPart( part ); },
        &IsoVolumePart::invalids, &IsoVolumePart::lowerIso );
}

} //namespace Cuda

} //namespace MR
#endif
