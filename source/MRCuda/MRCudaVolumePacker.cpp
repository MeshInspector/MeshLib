#include "MRCudaVolumePacker.h"

#include "MRCudaBasic.h"
#include "MRCudaMath.h"

#include "MRMesh/MRSeparationPoint.h"

#include <algorithm>
#include <numeric>

namespace MR::Cuda
{

Expected<void> VolumePacker::pack( const float* volume, const Vector3i& dims, float iso, IsoVolumePart& res )
{
    const IsoGrid grid{ volume, fromVec( dims ), iso };
    const auto wordCount = grid.wordCount();
    const auto groupCount = grid.groupCount();

    // the last part of a volume can be smaller, do not reallocate the buffers for it
    if ( invalids_.size() < wordCount )
    {
        CUDA_LOGE_RETURN_UNEXPECTED( invalids_.resize( wordCount ) );
        CUDA_LOGE_RETURN_UNEXPECTED( lowerIso_.resize( wordCount ) );
    }
    if ( groupOffsets_.size() <= groupCount )
        CUDA_LOGE_RETURN_UNEXPECTED( groupOffsets_.resize( groupCount + 1 ) );
    // small fixed buffer, the crossings are copied in several steps if they do not fit in it
    constexpr size_t cMaxCrossings = 1 << 18;
    static_assert( cMaxCrossings >= IsoGrid::cGroupSize );
    CUDA_LOGE_RETURN_UNEXPECTED( crossings_.resize( cMaxCrossings ) );

    isoBitsKernel( grid, invalids_.data(), lowerIso_.data(), groupOffsets_.data() );
    CUDA_LOGE_RETURN_UNEXPECTED( cudaGetLastError() );

    res.dims = dims;
    res.invalids.resize( wordCount );
    CUDA_LOGE_RETURN_UNEXPECTED( invalids_.copyTo( res.invalids.data(), wordCount ) );
    res.lowerIso.resize( wordCount );
    CUDA_LOGE_RETURN_UNEXPECTED( lowerIso_.copyTo( res.lowerIso.data(), wordCount ) );

    // convert the number of crossings in each group into the number of crossings before it
    std::vector<uint64_t> offsets( groupCount + 1 );
    CUDA_LOGE_RETURN_UNEXPECTED( groupOffsets_.copyTo( offsets.data() + 1, groupCount ) );
    std::partial_sum( offsets.begin(), offsets.end(), offsets.begin() );
    CUDA_LOGE_RETURN_UNEXPECTED( groupOffsets_.copyFrom( offsets.data(), offsets.size() ) );

    res.layerCrossings.resize( dims.z + 1 );
    for ( int z = 0; z <= dims.z; ++z )
        res.layerCrossings[z] = offsets[size_t( z ) * grid.layerGroups()];

    res.crossings.resize( offsets.back() );
    for ( size_t group = 0; group < groupCount; )
    {
        const auto nextGroup = std::upper_bound( offsets.begin() + group, offsets.end(), offsets[group] + cMaxCrossings ) - offsets.begin() - 1;
        crossingsKernel( grid, groupOffsets_.data(), group, nextGroup, crossings_.data() );
        CUDA_LOGE_RETURN_UNEXPECTED( cudaGetLastError() );
        CUDA_LOGE_RETURN_UNEXPECTED( crossings_.copyTo( res.crossings.data() + offsets[group], offsets[nextGroup] - offsets[group] ) );
        group = nextGroup;
    }
    return {};
}

} // namespace MR::Cuda
