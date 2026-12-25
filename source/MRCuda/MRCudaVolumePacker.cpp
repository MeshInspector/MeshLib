#include "MRCudaVolumePacker.h"

#include "MRCudaMath.h"

#include <algorithm>
#include <numeric>

namespace MR::Cuda
{

Expected<void> VolumePacker::pack( const DynamicArrayF& volume, const Vector3i& dims, float iso, IsoVolumePart& res )
{
    const VolumePartData part{ volume.data(), fromVec( dims ), iso };
    const auto groupCount = part.groupCount();

    CUDA_LOGE_RETURN_UNEXPECTED( invalids_.resize( part.wordCount() ) );
    CUDA_LOGE_RETURN_UNEXPECTED( lowerIso_.resize( part.wordCount() ) );
    CUDA_LOGE_RETURN_UNEXPECTED( groupOffsets_.resize( groupCount + 1 ) );
    isoBitsKernel( part, invalids_.data(), lowerIso_.data(), groupOffsets_.data() );
    CUDA_LOGE_RETURN_UNEXPECTED( cudaGetLastError() );

    res.dims = dims;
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
    res.crossings.resize( offsets.back() );
    for ( size_t groupBegin = 0; groupBegin < groupCount; )
    {
        const auto groupEnd = std::upper_bound( offsets.begin() + groupBegin, offsets.end(), offsets[groupBegin] + cMaxCrossings ) - offsets.begin() - 1;
        crossingsKernel( part, groupOffsets_.data(), groupBegin, groupEnd, crossings_.data() );
        CUDA_LOGE_RETURN_UNEXPECTED( cudaGetLastError() );
        CUDA_LOGE_RETURN_UNEXPECTED( crossings_.copyTo( res.crossings.data() + offsets[groupBegin], offsets[groupEnd] - offsets[groupBegin] ) );
        groupBegin = groupEnd;
    }
    return {};
}

} // namespace MR::Cuda
