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

    __device__ VoxelGroup( const IsoGrid& grid, size_t group )
    {
        z = int( group / grid.layerGroups() );
        begin = int( group % grid.layerGroups() ) * IsoGrid::cGroupSize;
        end = min( begin + IsoGrid::cGroupSize, grid.layerSize() );
    }
};

/// unlike a floating-point comparison, it is reliable with fast math options of the compiler
__device__ bool isNaN( float v )
{
    return ( __float_as_uint( v ) & 0x7fffffffu ) > 0x7f800000u;
}

/// returns false if there are no crossings on the edges from the voxel to its next neighbors
__device__ bool findCrossings( const IsoGrid& grid, int z, int pos, VoxelCrossings& res )
{
    const float* voxel = grid.volume + size_t( z ) * grid.layerSize() + pos;
    if ( isNaN( *voxel ) )
        return false;
    const bool lower = *voxel < grid.iso;
    bool found = false;
    const auto getNext = [&] ( bool exists, int step )
    {
        if ( !exists || isNaN( voxel[step] ) || ( voxel[step] < grid.iso ) == lower )
            return cQuietNan;
        found = true;
        return voxel[step];
    };
    res.pos = pos;
    res.value = *voxel;
    res.next.x = getNext( pos % grid.dims.x + 1 < grid.dims.x, 1 );
    res.next.y = getNext( pos + grid.dims.x < grid.layerSize(), grid.dims.x );
    res.next.z = getNext( z + 1 < grid.dims.z, grid.layerSize() );
    return found;
}

__global__ void isoBitsKernelImpl( IsoGrid grid, uint64_t* __restrict__ invalids, uint64_t* __restrict__ lowerIso, uint64_t* __restrict__ groupCrossings )
{
    const size_t groupIndex = size_t( blockIdx.x ) * blockDim.x + threadIdx.x;
    if ( groupIndex >= grid.groupCount() )
        return;
    const VoxelGroup group( grid, groupIndex );
    const float* layer = grid.volume + size_t( group.z ) * grid.layerSize();
    size_t word = size_t( group.z ) * grid.layerWords() + group.begin / IsoGrid::cWordSize;

    uint64_t numCrossings = 0;
    for ( int pos = group.begin; pos < group.end; ++word )
    {
        uint64_t invalid = 0, lower = 0;
        for ( uint64_t bit = 1; bit && pos < group.end; bit <<= 1, ++pos )
        {
            if ( isNaN( layer[pos] ) )
                invalid |= bit;
            else if ( layer[pos] < grid.iso )
                lower |= bit;
            VoxelCrossings crossings;
            if ( findCrossings( grid, group.z, pos, crossings ) )
                ++numCrossings;
        }
        invalids[word] = invalid;
        lowerIso[word] = lower;
    }
    groupCrossings[groupIndex] = numCrossings;
}

__global__ void crossingsKernelImpl( IsoGrid grid, const uint64_t* __restrict__ groupOffsets, size_t firstGroup, size_t lastGroup, VoxelCrossings* __restrict__ res )
{
    const size_t groupIndex = firstGroup + size_t( blockIdx.x ) * blockDim.x + threadIdx.x;
    if ( groupIndex >= lastGroup )
        return;
    const VoxelGroup group( grid, groupIndex );
    VoxelCrossings* out = res + ( groupOffsets[groupIndex] - groupOffsets[firstGroup] );
    VoxelCrossings* const outEnd = res + ( groupOffsets[groupIndex + 1] - groupOffsets[firstGroup] );
    for ( int pos = group.begin; out < outEnd; ++pos )
    {
        VoxelCrossings crossings;
        if ( findCrossings( grid, group.z, pos, crossings ) )
            *out++ = crossings;
    }
}

void isoBitsKernel( IsoGrid grid, uint64_t* invalids, uint64_t* lowerIso, uint64_t* groupCrossings )
{
    const auto numBlocks = (unsigned int)( ( grid.groupCount() + maxThreadsPerBlock - 1 ) / maxThreadsPerBlock );
    isoBitsKernelImpl<<< numBlocks, maxThreadsPerBlock >>>( grid, invalids, lowerIso, groupCrossings );
}

void crossingsKernel( IsoGrid grid, const uint64_t* groupOffsets, size_t firstGroup, size_t lastGroup, VoxelCrossings* res )
{
    const auto numBlocks = (unsigned int)( ( lastGroup - firstGroup + maxThreadsPerBlock - 1 ) / maxThreadsPerBlock );
    crossingsKernelImpl<<< numBlocks, maxThreadsPerBlock >>>( grid, groupOffsets, firstGroup, lastGroup, res );
}

} // namespace MR::Cuda
