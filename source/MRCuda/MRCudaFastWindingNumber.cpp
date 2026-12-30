#include "MRCudaFastWindingNumber.h"
#include "MRCudaFastWindingNumber.cuh"

#include "MRCudaBasic.h"
#include "MRCudaMath.h"
#include "MRCudaMath.cuh"
#include "MRCudaPipeline.h"
#include "MRCudaAABBTree.hpp"
#include "MRCudaVolumePacker.h"

#include "MRMesh/MRAABBTree.h"
#include "MRMesh/MRBitSetParallelFor.h"
#include "MRMesh/MRChunkIterator.h"
#include "MRMesh/MRDipole.h"
#include "MRMesh/MRDistanceToMeshOptions.h"
#include "MRMesh/MRStringConvert.h"
#include "MRMesh/MRTimer.h"
#include "MRPch/MRSpdlog.h"

#include <optional>

#define RETURN_UNEXPECTED( expr ) if ( auto res = ( expr ); !res ) return MR::unexpected( std::move( res.error() ) )

namespace MR
{
namespace Cuda
{



struct FastWindingNumberDataBuffers
{
    DynamicArray<Dipole> dipoles;
    DynamicArray<float3> cudaMeshPoints;
    MeshTreeBuffers tree;
    DynamicArray<FaceToThreeVerts> cudaFaces;
    bool closedMesh = false;

    [[nodiscard]] FastWindingNumberData toData() const
    {
        return {
            .dipoles = dipoles.data(),
            .tree = tree.toData(),
            .meshPoints = cudaMeshPoints.data(),
            .faces = cudaFaces.data(),
            .closedMesh = closedMesh,
        };
    }
};

/// returns the maximum number of voxels in whole layers, which distances together with the states of blocks fit in the safe GPU memory limit
static size_t maxSignedDistancesBufferSize( const Vector3i& dims )
{
    const auto layerSize = (size_t)dims.x * dims.y;
    const auto blocksInLayer = size_t( ( dims.x + cVoxelBlockSize - 1 ) / cVoxelBlockSize ) * ( ( dims.y + cVoxelBlockSize - 1 ) / cVoxelBlockSize );
    const auto blockLayerBytes = blocksInLayer * sizeof( VoxelBlockState );
    // n layers of voxels intersect less than n / cVoxelBlockSize + 2 layers of blocks
    const auto limit = getCudaSafeMemoryLimit();
    const auto available = limit - std::min( limit, 2 * blockLayerBytes );
    const auto bytesPerLayer = layerSize * sizeof( float ) + ( blockLayerBytes + cVoxelBlockSize - 1 ) / cVoxelBlockSize;
    return std::min( available / bytesPerLayer, (size_t)dims.z ) * layerSize;
}

/// computes signed distances in the voxels of given chunk, which must consist of whole layers;
/// if iso is given, then the voxels not near that iso-surface can get any values on the same side of iso
static Expected<void> computeSignedDistances( float* volume, const Vector3i& dims, const AffineXf3f& gridToMeshXf, Chunk chunk,
    const FastWindingNumberData& data, const DistanceToMeshOptions& options, DynamicArray<VoxelBlockState>& states, std::optional<float> iso = {} )
{
    const auto layerSize = (size_t)dims.x * dims.y;
    assert( chunk.offset % layerSize == 0 && chunk.size % layerSize == 0 );

    MeshGridPart part;
    part.dims = fromVec( dims );
    part.zBegin = int( chunk.offset / layerSize );
    part.zEnd = int( ( chunk.offset + chunk.size ) / layerSize );
    part.gridToMeshXf = fromXf( gridToMeshXf );
    float maxCoord = 0; // the distance from the origin to the farthest corner of the grid
    for ( int i = 0; i < 8; ++i )
    {
        const Vector3f corner( float( i & 1 ), float( ( i >> 1 ) & 1 ), float( i >> 2 ) );
        part.blockRadius = std::max( part.blockRadius, ( gridToMeshXf.A * ( ( corner - Vector3f::diagonal( 0.5f ) ) * float( cVoxelBlockSize - 1 ) ) ).length() );
        maxCoord = std::max( maxCoord, gridToMeshXf( mult( corner, Vector3f( dims ) ) ).length() );
    }
    part.maxVoxelSide = std::max( { gridToMeshXf.A.col( 0 ).length(), gridToMeshXf.A.col( 1 ).length(), gridToMeshXf.A.col( 2 ).length() } );
    part.onlyIsoSurface = iso && !options.nullOutsideMinMax
        && options.minDist <= *iso - part.maxVoxelSide && *iso + part.maxVoxelSide <= options.maxDist;
    part.blockRadius = 1.001f * part.blockRadius + 1e-6f * maxCoord; // to compensate rounding errors in voxel centers and in distances

    CUDA_LOGE_RETURN_UNEXPECTED( states.resize( part.numBlocks() ) );
    findVoxelBlockStates( part, data, states.data(), options );
    CUDA_LOGE_RETURN_UNEXPECTED( cudaGetLastError() );
    signedDistance( part, data, states.data(), volume, options );
    CUDA_LOGE_RETURN_UNEXPECTED( cudaGetLastError() );
    return {};
}

FastWindingNumber::FastWindingNumber( const Mesh& mesh ) : mesh_( mesh )
{
}

Expected<void> FastWindingNumber::prepareData_( ProgressCallback cb )
{
    CUDA_LOGE_RETURN_UNEXPECTED( cudaSetDevice( 0 ) );
    if ( data_ )
    {
        if ( !reportProgress( cb, 1.0f ) )
            return unexpectedOperationCanceled();
        return {};
    }
    MR_TIMER;

    auto data = std::make_shared<FastWindingNumberDataBuffers>();

    if ( !reportProgress( cb, 0.0f ) )
        return unexpectedOperationCanceled();

    CUDA_LOGE_RETURN_UNEXPECTED( data->cudaMeshPoints.fromVector( mesh_.points ) );
    if ( !reportProgress( cb, 0.1f ) )
        return unexpectedOperationCanceled();

    CUDA_LOGE_RETURN_UNEXPECTED( data->cudaFaces.fromVector( mesh_.topology.getTriangulation() ) );
    if ( !reportProgress( cb, 0.3f ) )
        return unexpectedOperationCanceled();

    const AABBTree& tree = mesh_.getAABBTree();
    if ( !reportProgress( cb, 0.5f ) )
        return unexpectedOperationCanceled();

    CUDA_LOGE_RETURN_UNEXPECTED( data->tree.fromTree( tree ) );
    if ( !reportProgress( cb, 0.6f ) )
        return unexpectedOperationCanceled();

    // the dipoles are in the order of the node ids of the tree
    CUDA_LOGE_RETURN_UNEXPECTED( data->dipoles.fromVector( mesh_.getDipoles() ) );
    if ( !reportProgress( cb, 1.0f ) )
        return unexpectedOperationCanceled();

    data->closedMesh = mesh_.topology.isClosed();
    data_ = std::move( data );
    return {};
}

Expected<void> FastWindingNumber::calcFromVector( std::vector<float>& res, const std::vector<Vector3f>& points, float beta, FaceId skipFace, const ProgressCallback& cb )
{
    MR_TIMER;
    return prepareData_( subprogress( cb, 0.0, 0.5f ) ).and_then( [&]() -> Expected<void>
    {
        const auto totalSize = points.size();
        const auto bufferSize = maxBufferSize( getCudaSafeMemoryLimit(), totalSize, sizeof( float ) + sizeof( float3 ) );

        DynamicArray<float3> cudaPoints;
        CUDA_LOGE_RETURN_UNEXPECTED( cudaPoints.resize( bufferSize ) );
        if ( !reportProgress( cb, 0.6f ) )
            return unexpectedOperationCanceled();

        DynamicArrayF cudaResult;
        CUDA_LOGE_RETURN_UNEXPECTED( cudaResult.resize( bufferSize ) );

        res.resize( points.size() );

        const auto cb1 = subprogress( cb, 0.60f, 1.00f );
        const auto iterCount = chunkCount( totalSize, bufferSize );
        size_t iterIndex = 0;

        for ( const auto [offset, size] : splitByChunks( totalSize, bufferSize ) )
        {
            const auto cb2 = subprogress( cb1, iterIndex++, iterCount );

            CUDA_LOGE_RETURN_UNEXPECTED( cudaPoints.copyFrom( points.data() + offset, size ) );

            fastWindingNumberFromVector( cudaPoints.data(), data_->toData(), cudaResult.data(), beta, int( skipFace ), size );
            CUDA_LOGE_RETURN_UNEXPECTED( cudaGetLastError() );
            if ( !reportProgress( cb2, 0.25f ) )
                return unexpectedOperationCanceled();

            CUDA_LOGE_RETURN_UNEXPECTED( cudaResult.copyTo( res.data() + offset, size ) );
            if ( !reportProgress( cb2, 1.00f ) )
                return unexpectedOperationCanceled();
        }

        return {};
    } );
}

Expected<void> FastWindingNumber::calcSelfIntersections( FaceBitSet& res, float beta, const ProgressCallback& cb )
{
    MR_TIMER;
    return prepareData_( subprogress( cb, 0.0, 0.5f ) ).and_then( [&]() -> Expected<void>
    {
        const auto totalSize = mesh_.topology.faceSize();
        const auto bufferSize = maxBufferSize( getCudaSafeMemoryLimit(), totalSize, sizeof( float ) );

        DynamicArrayF cudaResult;
        CUDA_LOGE_RETURN_UNEXPECTED( cudaResult.resize( bufferSize ) );
        if ( !reportProgress( cb, 0.6f ) )
            return unexpectedOperationCanceled();

        std::vector<float> wns;
        wns.resize( totalSize );

        const auto cb1 = subprogress( cb, 0.60f, 0.90f );
        const auto iterCount = chunkCount( totalSize, bufferSize );
        size_t iterIndex = 0;

        for ( const auto [offset, size] : splitByChunks( totalSize, bufferSize ) )
        {
            const auto cb2 = subprogress( cb1, iterIndex++, iterCount );

            fastWindingNumberFromMesh( data_->toData(), cudaResult.data(), beta, size, offset );
            CUDA_LOGE_RETURN_UNEXPECTED( cudaGetLastError() );
            if ( !reportProgress( cb2, 0.33f ) )
                return unexpectedOperationCanceled();

            CUDA_LOGE_RETURN_UNEXPECTED( cudaResult.copyTo( wns.data() + offset, size ) );
            if ( !reportProgress( cb2, 1.00f ) )
                return unexpectedOperationCanceled();
        }

        res.resize( totalSize );
        if ( !BitSetParallelForAll( res, [&] (FaceId f)
        {
            if ( wns[f] < 0 || wns[f] > 1 )
                res.set( f );
        }, subprogress( cb, 0.9f, 1.0f ) ) )
            return unexpectedOperationCanceled();

        return {};
    } );
}

Expected<void> FastWindingNumber::calcFromGrid( std::vector<float>& res, const Vector3i& dims, const AffineXf3f& gridToMeshXf, float beta, const ProgressCallback& cb )
{
    MR_TIMER;
    if ( auto maybe = prepareData_( subprogress( cb, 0.0, 0.5f ) ); !maybe )
        return unexpected( std::move( maybe.error() ) );

    const auto cudaGridToMeshXf = fromXf( gridToMeshXf );

    const auto totalSize = (size_t)dims.x * dims.y * dims.z;
    const auto bufferSize = maxBufferSizeAlignedByBlock( getCudaSafeMemoryLimit(), dims, sizeof( float ) );
    if ( bufferSize == 0 && totalSize > 0 )
        return unexpected( "Not enough GPU memory" );

    DynamicArrayF cudaResult;
    CUDA_LOGE_RETURN_UNEXPECTED( cudaResult.resize( bufferSize ) );
    if ( !reportProgress( cb, 0.6f ) )
        return unexpectedOperationCanceled();

    res.resize( totalSize );
    const auto cb1 = subprogress( cb, 0.60f, 1.00f );
    const auto iterCount = chunkCount( totalSize, bufferSize );
    size_t iterIndex = 0;

    for ( const auto [offset, size] : splitByChunks( totalSize, bufferSize ) )
    {
        const auto cb2 = subprogress( cb1, iterIndex++, iterCount );

        fastWindingNumberFromGrid(
            int3 { dims.x, dims.y, dims.z },
            cudaGridToMeshXf,
            data_->toData(),
            cudaResult.data(),
            beta,
            size,
            offset
        );
        CUDA_LOGE_RETURN_UNEXPECTED( cudaGetLastError() );
        if ( !reportProgress( cb2, 0.25f ) )
            return unexpectedOperationCanceled();

        CUDA_LOGE_RETURN_UNEXPECTED( cudaResult.copyTo( res.data() + offset, size ) );
        if ( !reportProgress( cb2, 1.00f ) )
            return unexpectedOperationCanceled();
    }

    return {};
}

Expected<void> FastWindingNumber::calcFromGridWithDistances( VoxelScalars& res, const Vector3i& dims, const AffineXf3f& gridToMeshXf, const DistanceToMeshOptions& options, const ProgressCallback& cb )
{
    MR_TIMER;
    if ( auto maybe = prepareData_( subprogress( cb, 0.0, 0.5f ) ); !maybe )
        return unexpected( std::move( maybe.error() ) );

    const auto totalSize = (size_t)dims.x * dims.y * dims.z;
    const auto bufferSize = maxSignedDistancesBufferSize( dims );
    if ( bufferSize == 0 && totalSize > 0 )
        return unexpected( "Not enough GPU memory" );

    DynamicArrayF cudaResult;
    CUDA_LOGE_RETURN_UNEXPECTED( cudaResult.resize( bufferSize ) );
    if ( !reportProgress( cb, 0.6f ) )
        return unexpectedOperationCanceled();

    DynamicArray<VoxelBlockState> blockStates;
    res.resize( totalSize );
    const auto cb1 = subprogress( cb, 0.60f, 1.00f );
    const auto iterCount = chunkCount( totalSize, bufferSize );
    size_t iterIndex = 0;

    for ( const auto [offset, size] : splitByChunks( totalSize, bufferSize ) )
    {
        const auto cb2 = subprogress( cb1, iterIndex++, iterCount );

        if ( auto maybe = computeSignedDistances( cudaResult.data(), dims, gridToMeshXf, { offset, size }, data_->toData(), options, blockStates ); !maybe )
            return unexpected( std::move( maybe.error() ) );
        if ( !reportProgress( cb2, 0.25f ) )
            return unexpectedOperationCanceled();

        CUDA_LOGE_RETURN_UNEXPECTED( cudaResult.copyTo( res.data() + offset, size ) );
        if ( !reportProgress( cb2, 1.00f ) )
            return unexpectedOperationCanceled();
    }

    return {};
}

/// \p kernel computes a part in GPU memory, \p toHost copies it from there, \p addPart processes it in parallel with the next part,
/// \p arrays are bit sets of a part to be allocated in advance
template <typename Part, typename... Arrays>
static Expected<void> computeVolumeByParts( const char* logPrefix, const Vector3i& dims, size_t bufferSize, int layerOverlap, const ProgressCallback& cb,
    std::function<Expected<void> ( float* volume, Chunk chunk )> kernel,
    std::function<Expected<void> ( Part& part, const DynamicArrayF& volume, const Vector3i& dims )> toHost,
    std::function<Expected<void> ( Part&& part, const Vector3i& dims, int zOffset )> addPart, Arrays Part::*... arrays )
{
    const auto layerSize = (size_t)dims.x * dims.y;
    const auto totalSize = layerSize * dims.z;
    const auto iterCount = chunkCount( totalSize, bufferSize, layerSize * layerOverlap );
    // not spdlog::debug to see it in Release logs
    spdlog::info(
        "{}: Required memory: {}, available memory: {}, iterations: {}",
        logPrefix,
        bytesString( totalSize * sizeof( float ) ),
        bytesString( bufferSize * sizeof( float ) ),
        iterCount
    );
    if ( iterCount == 0 )
        return unexpected( "Not enough GPU memory" );

    DynamicArrayF cudaResult;
    CUDA_LOGE_RETURN_UNEXPECTED( cudaResult.resize( bufferSize ) );
    if ( !reportProgress( cb, 0.6f ) )
        return unexpectedOperationCanceled();

    const auto cb1 = subprogress( cb, 0.60f, 1.00f );
    size_t iterIndex = 0;

    const auto [begin, end] = splitByChunks( totalSize, bufferSize, layerSize * layerOverlap );
    return cudaPipeline( Part{}, begin, end,
        [&] ( Part& part, Chunk chunk ) -> Expected<void>
        {
            spdlog::info( "{}: chunk [{}, {}) starting", logPrefix, chunk.offset, chunk.offset + chunk.size );
            RETURN_UNEXPECTED( kernel( cudaResult.data(), chunk ) );

            RETURN_UNEXPECTED( toHost( part, cudaResult, { dims.x, dims.y, int( chunk.size / layerSize ) } ) );
            spdlog::info( "{}: chunk [{}, {}) computed", logPrefix, chunk.offset, chunk.offset + chunk.size );

            // CPU does nothing during the first chunk, for the others cancellation is checked after CPU part
            if ( chunk.offset == 0 && !reportProgress( subprogress( cb1, 0, iterCount ), 0.5f ) )
                return unexpectedOperationCanceled();

            return {};
        },
        [&] ( Part& part, Chunk chunk ) -> Expected<void>
        {
            const auto cb2 = subprogress( cb1, iterIndex++, iterCount );
            RETURN_UNEXPECTED( addPart(
                std::move( part ),
                { dims.x, dims.y, int( chunk.size / layerSize ) },
                int( chunk.offset / layerSize )
            ) );
            if ( !reportProgress( cb2, 1.00f ) )
                return unexpectedOperationCanceled();
            return {};
        },
        VolumePartData{ nullptr, { dims.x, dims.y, int( bufferSize / layerSize ) }, 0 }.wordCount(), arrays...
    );
}

static Expected<void> copyToHost( VoxelScalars& data, const DynamicArrayF& volume, const Vector3i& dims )
{
    data.resize( size_t( dims.x ) * dims.y * dims.z );
    CUDA_LOGE_RETURN_UNEXPECTED( volume.copyTo( data.data(), data.size() ) );
    return {};
}

Expected<void> FastWindingNumber::calcFromGridByParts( GridByPartsFunc resFunc, const Vector3i& dims, const AffineXf3f& gridToMeshXf, float beta, int layerOverlap, const ProgressCallback& cb )
{
    MR_TIMER;
    RETURN_UNEXPECTED( prepareData_( subprogress( cb, 0.0f, 0.5f ) ) );
    return computeVolumeByParts<VoxelScalars>( "CudaFastWindingNumber", dims, maxBufferSizeAlignedByBlock( getCudaSafeMemoryLimit(), dims, sizeof( float ) ), layerOverlap, cb,
        [&] ( float* volume, Chunk chunk ) -> Expected<void>
        {
            fastWindingNumberFromGrid( fromVec( dims ), fromXf( gridToMeshXf ), data_->toData(), volume, beta, chunk.size, chunk.offset );
            CUDA_LOGE_RETURN_UNEXPECTED( cudaGetLastError() );
            return {};
        },
        copyToHost, std::move( resFunc ) );
}

Expected<void> FastWindingNumber::calcFromGridWithDistancesByParts( GridByPartsFunc resFunc, const Vector3i& dims, const AffineXf3f& gridToMeshXf, const DistanceToMeshOptions& options, int layerOverlap, const ProgressCallback& cb )
{
    MR_TIMER;
    RETURN_UNEXPECTED( prepareData_( subprogress( cb, 0.0f, 0.5f ) ) );
    DynamicArray<VoxelBlockState> blockStates;
    return computeVolumeByParts<VoxelScalars>( "CudaFastWindingNumber+dist", dims, maxSignedDistancesBufferSize( dims ), layerOverlap, cb,
        [&] ( float* volume, Chunk chunk ) { return computeSignedDistances( volume, dims, gridToMeshXf, chunk, data_->toData(), options, blockStates ); },
        copyToHost, std::move( resFunc ) );
}

Expected<void> FastWindingNumber::calcFromGridWithDistancesByIsoParts( AddIsoPartFunc addPart, float iso, const Vector3f& voxelSize, const Vector3i& dims, const AffineXf3f& gridToMeshXf, const DistanceToMeshOptions& options, const ProgressCallback& cb )
{
    MR_TIMER;
    RETURN_UNEXPECTED( prepareData_( subprogress( cb, 0.0f, 0.5f ) ) );
    VolumePacker packer;
    DynamicArray<VoxelBlockState> blockStates;
    return computeVolumeByParts<IsoVolumePart>( "CudaFastWindingNumber+dist", dims, maxSignedDistancesBufferSize( dims ), 1, cb,
        [&] ( float* volume, Chunk chunk ) { return computeSignedDistances( volume, dims, gridToMeshXf, chunk, data_->toData(), options, blockStates, iso ); },
        [&] ( IsoVolumePart& part, const DynamicArrayF& volume, const Vector3i& partDims ) { return packer.pack( part, volume, partDims, voxelSize, iso ); },
        [&] ( const IsoVolumePart& part, const Vector3i&, int ) { return addPart( part ); },
        &IsoVolumePart::invalids, &IsoVolumePart::lowerIso );
}

} //namespace Cuda

} //namespace MR
