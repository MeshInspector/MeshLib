#include "MRCudaVolumePacker.cuh"

#include <limits>

namespace MR::Cuda
{

constexpr int maxThreadsPerBlock = 128;
constexpr float cQuietNan = std::numeric_limits<float>::quiet_NaN();

/// the voxels processed by one thread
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

/// returns the bits of the voxels from skipped blocks among at most 64 voxels [begin, end) of the layer
__device__ uint64_t findSkippedVoxels( const VolumePartData& part, int z, int begin, int end )
{
    uint64_t res = 0;
    if ( !part.blockStates )
        return res;
    constexpr int s = cVoxelBlockSize;
    const int blocksX = ( part.dims.x + s - 1 ) / s;
    const int blocksY = ( part.dims.y + s - 1 ) / s;
    const auto* layerStates = part.blockStates + size_t( blocksX ) * blocksY * ( ( part.zBegin + z ) / s - part.zBegin / s );
    for ( int pos = begin; pos < end; )
    {
        const int x = pos % part.dims.x;
        const int y = pos / part.dims.x;
        const int count = min( min( s - x % s, part.dims.x - x ), end - pos ); // of the voxels in the same block
        if ( layerStates[x / s + blocksX * ( y / s )] == VoxelBlockState::Skip )
            res |= ( ( uint64_t( 1 ) << count ) - 1 ) << ( pos - begin );
        pos += count;
    }
    return res;
}

__global__ void packVolumeBitsKernelImpl( VolumePartData part, uint64_t* __restrict__ invalids, uint64_t* __restrict__ lowerIso, uint64_t* __restrict__ groupCrossings )
{
    const size_t groupIndex = size_t( blockIdx.x ) * blockDim.x + threadIdx.x;
    if ( groupIndex >= part.groupCount() )
        return;
    const VoxelGroup group( part, groupIndex );
    const float* layer = part.values + size_t( group.z ) * part.layerSize();
    size_t word = size_t( group.z ) * part.layerWords() + group.begin / VolumePartData::cWordSize;

    uint64_t numCrossings = 0;
    for ( int pos = group.begin; pos < group.end; ++word )
    {
        const int wordEnd = min( pos + VolumePartData::cWordSize, group.end );
        const uint64_t skipped = findSkippedVoxels( part, group.z, pos, wordEnd );
        uint64_t invalid = skipped, lower = 0;
        for ( uint64_t bit = 1; pos < wordEnd; bit <<= 1, ++pos )
        {
            if ( skipped & bit )
                continue;
            if ( isNaN( layer[pos] ) )
                invalid |= bit;
            else if ( layer[pos] < part.iso )
                lower |= bit;
            VoxelCrossing crossing;
            if ( findCrossings( crossing, part, group.z, pos ) )
                ++numCrossings;
        }
        invalids[word] = invalid;
        lowerIso[word] = lower;
    }
    groupCrossings[groupIndex] = numCrossings;
}

__global__ void packVolumeCrossingsKernelImpl( VolumePartData part, const uint64_t* __restrict__ invalids, const uint64_t* __restrict__ groupOffsets, size_t groupBegin, size_t groupEnd, VoxelCrossing* __restrict__ res )
{
    const size_t groupIndex = groupBegin + size_t( blockIdx.x ) * blockDim.x + threadIdx.x;
    if ( groupIndex >= groupEnd )
        return;
    const VoxelGroup group( part, groupIndex );
    const uint64_t* layerInvalids = invalids + size_t( group.z ) * part.layerWords();
    VoxelCrossing* out = res + ( groupOffsets[groupIndex] - groupOffsets[groupBegin] );
    VoxelCrossing* const outEnd = out + ( groupOffsets[groupIndex + 1] - groupOffsets[groupIndex] );
    for ( int wordBegin = group.begin; out < outEnd; wordBegin += VolumePartData::cWordSize )
    {
        const bool allInvalid = ~layerInvalids[wordBegin / VolumePartData::cWordSize] == 0;
        if ( allInvalid )
            continue;
        for ( int pos = wordBegin; pos < wordBegin + VolumePartData::cWordSize && out < outEnd; ++pos )
        {
            VoxelCrossing crossing;
            if ( findCrossings( crossing, part, group.z, pos ) )
                *out++ = crossing;
        }
    }
}

void packVolumeBitsKernel( VolumePartData part, uint64_t* invalids, uint64_t* lowerIso, uint64_t* groupCrossings )
{
    const auto numBlocks = (unsigned int)( ( part.groupCount() + maxThreadsPerBlock - 1 ) / maxThreadsPerBlock );
    packVolumeBitsKernelImpl<<< numBlocks, maxThreadsPerBlock >>>( part, invalids, lowerIso, groupCrossings );
}

void packVolumeCrossingsKernel( VolumePartData part, const uint64_t* invalids, const uint64_t* groupOffsets, size_t groupBegin, size_t groupEnd, VoxelCrossing* res )
{
    const auto numBlocks = (unsigned int)( ( groupEnd - groupBegin + maxThreadsPerBlock - 1 ) / maxThreadsPerBlock );
    packVolumeCrossingsKernelImpl<<< numBlocks, maxThreadsPerBlock >>>( part, invalids, groupOffsets, groupBegin, groupEnd, res );
}

} // namespace MR::Cuda
