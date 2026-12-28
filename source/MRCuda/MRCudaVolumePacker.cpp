#include "MRCudaVolumePacker.h"

#include "MRCudaMath.h"

#include <algorithm>
#include <climits>
#include <cstddef>
#include <numeric>

namespace MR::Cuda
{

// VoxelCrossing is copied from GPU as raw bytes
static_assert( offsetof( VoxelCrossing, voxel ) == offsetof( MR::VoxelCrossing, voxel ) );
static_assert( offsetof( VoxelCrossing, value ) == offsetof( MR::VoxelCrossing, value ) );
static_assert( offsetof( VoxelCrossing, next ) == offsetof( MR::VoxelCrossing, next ) );

Expected<void> VolumePacker::pack( IsoVolumePart& res, const DynamicArrayF& volume, const Vector3i& dims, const Vector3f& voxelSize, float iso )
{
    assert( size_t( dims.x ) * dims.y <= INT_MAX );
    const VolumePartData part{ volume.data(), fromVec( dims ), iso };
    const auto groupCount = part.groupCount();

    CUDA_LOGE_RETURN_UNEXPECTED( invalids_.resize( part.wordCount() ) );
    CUDA_LOGE_RETURN_UNEXPECTED( lowerIso_.resize( part.wordCount() ) );
    CUDA_LOGE_RETURN_UNEXPECTED( groupOffsets_.resize( groupCount + 1 ) );
    packVolumeBitsKernel( part, invalids_.data(), lowerIso_.data(), groupOffsets_.data() );
    CUDA_LOGE_RETURN_UNEXPECTED( cudaGetLastError() );

    res.dims = dims;
    res.voxelSize = voxelSize;
    CUDA_LOGE_RETURN_UNEXPECTED( invalids_.toVector( res.invalids ) );
    CUDA_LOGE_RETURN_UNEXPECTED( lowerIso_.toVector( res.lowerIso ) );

    // convert the number of crossings in each group into the number of crossings before it
    Vector<uint64_t> offsets( groupCount + 1 );
    CUDA_LOGE_RETURN_UNEXPECTED( groupOffsets_.copyTo( offsets.data() + 1, groupCount ) );
    std::partial_sum( offsets.begin(), offsets.end(), offsets.begin() );
    CUDA_LOGE_RETURN_UNEXPECTED( groupOffsets_.copyFrom( offsets.data(), offsets.size() ) );

    // the volume takes most of GPU memory, so the crossings are copied in several steps through a small buffer
    constexpr size_t cMaxCrossings = 1 << 18;
    static_assert( cMaxCrossings >= VolumePartData::cGroupSize );
    CUDA_LOGE_RETURN_UNEXPECTED( crossings_.resize( cMaxCrossings ) );
    res.crossings.resizeNoInit( offsets.back() );
    for ( size_t groupBegin = 0; groupBegin < groupCount; )
    {
        const auto groupEnd = std::upper_bound( offsets.begin() + groupBegin, offsets.end(), offsets[groupBegin] + cMaxCrossings ) - offsets.begin() - 1;
        packVolumeCrossingsKernel( part, groupOffsets_.data(), groupBegin, groupEnd, crossings_.data() );
        CUDA_LOGE_RETURN_UNEXPECTED( cudaGetLastError() );
        CUDA_LOGE_RETURN_UNEXPECTED( crossings_.copyTo( res.crossings.data() + offsets[groupBegin], offsets[groupEnd] - offsets[groupBegin] ) );
        groupBegin = groupEnd;
    }
    return {};
}

bool isPinningFaster( const Vector3i& partDims, size_t numParts )
{
    // a rough limit measured on one PC: pinning takes as much time as it saves on about four parts, and small parts are copied fast anyway
    constexpr size_t cMinPartSize = 1 << 27; // in voxels, 16 MB in each of two bit sets
    return numParts > 4 && size_t( partDims.x ) * partDims.y * partDims.z >= cMinPartSize;
}

void allocateBits( IsoVolumePart& part, const Vector3i& partDims, bool pin )
{
    for ( auto* bits : { &part.invalids, &part.lowerIso } )
    {
        bits->resize( VolumePartData{ nullptr, fromVec( partDims ), 0 }.wordCount() );
        if ( pin && cudaHostRegister( bits->data(), bits->size() * sizeof( bits->front() ), cudaHostRegisterDefault ) != cudaSuccess )
            (void)cudaGetLastError(); // the memory is used as is, and the next kernel must not report this error
    }
}

void unpinBits( IsoVolumePart& part )
{
    for ( auto* bits : { &part.invalids, &part.lowerIso } )
        if ( cudaHostUnregister( bits->data() ) != cudaSuccess )
            (void)cudaGetLastError(); // it was not pinned
}

} // namespace MR::Cuda
