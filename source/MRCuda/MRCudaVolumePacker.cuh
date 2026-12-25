#pragma once

#include "MRCudaBasic.cuh"
#include "MRCudaMath.cuh"

namespace MR::Cuda
{

// GPU analog of CPU VoxelCrossing struct
struct VoxelCrossing
{
    size_t voxel;
    float value;
    float3 next;
};

/// a part of a volume with the iso-value to be found in it;
/// each layer is split on groups of voxels, and one thread processes one group
struct IsoGrid
{
    static constexpr int cWordSize = 64;
    static constexpr int cGroupSize = 64 * cWordSize;

    const float* volume;
    int3 dims;
    float iso;

    __host__ __device__ int layerSize() const { return dims.x * dims.y; }
    __host__ __device__ int layerWords() const { return ( layerSize() + cWordSize - 1 ) / cWordSize; }
    __host__ __device__ int layerGroups() const { return ( layerSize() + cGroupSize - 1 ) / cGroupSize; }
    __host__ __device__ size_t wordCount() const { return size_t( layerWords() ) * dims.z; }
    __host__ __device__ size_t groupCount() const { return size_t( layerGroups() ) * dims.z; }
};

/// finds invalid and lower than iso voxels, and the number of voxels with crossings in each group
void isoBitsKernel( IsoGrid grid, uint64_t* invalids, uint64_t* lowerIso, uint64_t* groupCrossings );

/// writes the crossings of the groups [firstGroup, lastGroup), starting from the ones with number groupOffsets[firstGroup]
void crossingsKernel( IsoGrid grid, const uint64_t* groupOffsets, size_t firstGroup, size_t lastGroup, VoxelCrossing* res );

} // namespace MR::Cuda
