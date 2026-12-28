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

/// measured: pinning takes as much time as it saves on two parts, and small parts are copied fast anyway
static bool isPinningFaster( size_t partSize, size_t volumeSize )
{
    constexpr size_t cMinPartSize = 1 << 27; // 32 MB of bits
    return partSize >= cMinPartSize && volumeSize > 2 * partSize;
}

void pinBits( PinnedIsoVolumePart& res, size_t partSize, const Vector3i& volumeDims )
{
    const auto layerSize = size_t( volumeDims.x ) * volumeDims.y;
    if ( res.pins[0] || !isPinningFaster( partSize, layerSize * volumeDims.z ) )
        return;

    const VolumePartData part{ nullptr, { volumeDims.x, volumeDims.y, int( partSize / layerSize ) }, 0 };
    for ( int i = 0; i < 2; ++i )
    {
        auto& bits = i == 0 ? res.invalids : res.lowerIso;
        bits.resize( part.wordCount() );
        if ( cudaHostRegister( bits.data(), bits.size() * sizeof( bits[0] ), cudaHostRegisterDefault ) == cudaSuccess )
            res.pins[i] = { bits.data(), [] ( void* data ) { CUDA_LOGE( cudaHostUnregister( data ) ); } };
        else
            (void)cudaGetLastError(); // the memory is used as is, and the next kernel must not report this error
    }
}

} // namespace MR::Cuda
