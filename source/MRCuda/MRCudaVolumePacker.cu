#include "MRCudaVolumePacker.cuh"

#include <limits>

namespace MR::Cuda
{

constexpr int cThreadsPerGroup = 32; // one warp
constexpr int cGroupsPerBlock = 4;
constexpr float cQuietNan = std::numeric_limits<float>::quiet_NaN();

/// the voxels processed by one warp: its threads take adjacent voxels, because GPU reads them together much faster than distant ones
struct VoxelGroup
{
    int z;
    int begin, end; // positions in the layer

    __device__ VoxelGroup( const VolumePartData& part, size_t group )
    {
        z = int( group / part.layerGroups() );
        begin = int( group % part.layerGroups() ) * VolumePartData::cGroupSize;
        end = min( begin + VolumePartData::cGroupSize, part.layerSize() );
    }
};

/// by bits, since fast math of Release builds breaks isnan()
__device__ bool isNaN( float v )
{
    return ( __float_as_uint( v ) & 0x7fffffffu ) > 0x7f800000u;
}

/// returns false if there are no crossings on the edges from the voxel to its next neighbors
__device__ bool findCrossings( VoxelCrossing& res, const VolumePartData& part, int z, int pos )
{
    res.voxel = size_t( z ) * part.layerSize() + pos;
    const float* value = part.values + res.voxel;
    if ( isNaN( *value ) )
        return false;
    const bool lower = *value < part.iso;
    bool found = false;
    const auto getNext = [&] ( bool exists, int step )
    {
        if ( !exists || isNaN( value[step] ) || ( value[step] < part.iso ) == lower )
            return cQuietNan;
        found = true;
        return value[step];
    };
    res.value = *value;
    res.next.x = getNext( pos % part.dims.x + 1 < part.dims.x, 1 );
    res.next.y = getNext( pos + part.dims.x < part.layerSize(), part.dims.x );
    res.next.z = getNext( z + 1 < part.dims.z, part.layerSize() );
    return found;
}

__device__ bool isInSkipBlock( const VolumePartData& part, int z, int pos )
{
    if ( !part.blockStates )
        return false;
    constexpr int s = cVoxelBlockSize;
    const auto blockDims = GridPart{ part.dims, part.zBegin, part.zBegin + part.dims.z }.blockDims();
    const int3 block{ pos % part.dims.x / s, pos / part.dims.x / s, ( part.zBegin + z ) / s - part.zBegin / s };
    return part.blockStates[block.x + size_t( blockDims.x ) * ( block.y + size_t( blockDims.y ) * block.z )] == VoxelBlockState::Skip;
}

/// returns the index of the group processed by this thread
__device__ size_t groupOfThread()
{
    return size_t( blockIdx.x ) * cGroupsPerBlock + threadIdx.x / cThreadsPerGroup;
}

/// returns the values of \p b in all threads of the group; they must call it together
__device__ uint32_t gatherBits( bool b )
{
#ifdef __HIP_PLATFORM_AMD__
    // a warp has 64 threads on some AMD GPUs, then it processes two groups
    return uint32_t( __ballot( b ) >> ( threadIdx.x % warpSize / cThreadsPerGroup * cThreadsPerGroup ) );
#else
    return __ballot_sync( ~0u, b );
#endif
}

__global__ void packVolumeBitsKernelImpl( VolumePartData part, uint64_t* __restrict__ invalids, uint64_t* __restrict__ lowerIso, uint64_t* __restrict__ groupCrossings )
{
    const size_t groupIndex = groupOfThread();
    if ( groupIndex >= part.groupCount() )
        return;
    const VoxelGroup group( part, groupIndex );
    const int lane = threadIdx.x % cThreadsPerGroup;
    const float* layer = part.values + size_t( group.z ) * part.layerSize();
    size_t word = size_t( group.z ) * part.layerWords() + group.begin / VolumePartData::cWordSize;

    uint64_t numCrossings = 0;
    for ( int wordBegin = group.begin; wordBegin < group.end; wordBegin += VolumePartData::cWordSize, ++word )
    {
        uint64_t invalid = 0;
        uint64_t lower = 0;
        for ( int shift = 0; shift < VolumePartData::cWordSize; shift += cThreadsPerGroup )
        {
            const int pos = wordBegin + shift + lane;
            const bool inLayer = pos < group.end;
            const bool valid = inLayer && !isInSkipBlock( part, group.z, pos ) && !isNaN( layer[pos] );
            VoxelCrossing crossing;
            const bool crossed = valid && findCrossings( crossing, part, group.z, pos );
            invalid |= uint64_t( gatherBits( inLayer && !valid ) ) << shift;
            lower |= uint64_t( gatherBits( valid && layer[pos] < part.iso ) ) << shift;
            numCrossings += __popc( gatherBits( crossed ) );
        }
        if ( lane == 0 )
        {
            invalids[word] = invalid;
            lowerIso[word] = lower;
        }
    }
    if ( lane == 0 )
        groupCrossings[groupIndex] = numCrossings;
}

__global__ void packVolumeCrossingsKernelImpl( VolumePartData part, const uint64_t* __restrict__ invalids, const uint64_t* __restrict__ groupOffsets, size_t groupBegin, size_t groupEnd, VoxelCrossing* __restrict__ res )
{
    const size_t groupIndex = groupBegin + groupOfThread();
    if ( groupIndex >= groupEnd )
        return;
    const VoxelGroup group( part, groupIndex );
    const int lane = threadIdx.x % cThreadsPerGroup;
    const uint64_t* layerInvalids = invalids + size_t( group.z ) * part.layerWords();
    VoxelCrossing* out = res + ( groupOffsets[groupIndex] - groupOffsets[groupBegin] );
    VoxelCrossing* const outEnd = out + ( groupOffsets[groupIndex + 1] - groupOffsets[groupIndex] );
    for ( int wordBegin = group.begin; out < outEnd; wordBegin += VolumePartData::cWordSize )
    {
        const bool allInvalid = ~layerInvalids[wordBegin / VolumePartData::cWordSize] == 0;
        if ( allInvalid )
            continue;
        for ( int shift = 0; shift < VolumePartData::cWordSize; shift += cThreadsPerGroup )
        {
            const int pos = wordBegin + shift + lane;
            VoxelCrossing crossing;
            const bool crossed = pos < group.end && findCrossings( crossing, part, group.z, pos );
            const uint32_t crossedLanes = gatherBits( crossed );
            if ( crossed )
                out[__popc( crossedLanes & ( ( 1u << lane ) - 1 ) )] = crossing; // after the crossings of the previous lanes
            out += __popc( crossedLanes );
        }
    }
}

/// returns the number of blocks of threads
static unsigned int blockCount( size_t numGroups )
{
    return (unsigned int)( ( numGroups + cGroupsPerBlock - 1 ) / cGroupsPerBlock );
}

void packVolumeBitsKernel( VolumePartData part, uint64_t* invalids, uint64_t* lowerIso, uint64_t* groupCrossings )
{
    packVolumeBitsKernelImpl<<< blockCount( part.groupCount() ), cGroupsPerBlock * cThreadsPerGroup >>>( part, invalids, lowerIso, groupCrossings );
}

void packVolumeCrossingsKernel( VolumePartData part, const uint64_t* invalids, const uint64_t* groupOffsets, size_t groupBegin, size_t groupEnd, VoxelCrossing* res )
{
    packVolumeCrossingsKernelImpl<<< blockCount( groupEnd - groupBegin ), cGroupsPerBlock * cThreadsPerGroup >>>( part, invalids, groupOffsets, groupBegin, groupEnd, res );
}

} // namespace MR::Cuda
