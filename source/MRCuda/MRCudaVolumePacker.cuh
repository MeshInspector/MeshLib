#pragma once

#include "MRCudaBasic.cuh"
#include "MRCudaMath.cuh"
#include "MRCudaFastWindingNumber.cuh" // for VoxelBlockState

namespace MR::Cuda
{

// GPU analog of CPU VoxelCrossing struct
struct VoxelCrossing
{
    size_t voxel;
    float value;
    float3 next;
};

/// a part of a volume in GPU memory with the iso-value to be found in it
struct VolumePartData
{
    static constexpr int cWordSize = 64;
    static constexpr int cGroupSize = 64 * cWordSize; ///< the voxels for one thread, all from the same z-layer

    const float* values;
    int3 dims;
    float iso;
    const VoxelBlockState* blockStates = nullptr; ///< optional states of the blocks containing the part; all voxels of the blocks in Skip state must be NaN
    int zBegin = 0; ///< the first layer of the part in the whole grid, which is divided on blocks

    __host__ __device__ int layerSize() const { return dims.x * dims.y; }
    __host__ __device__ int layerWords() const { return ( layerSize() + cWordSize - 1 ) / cWordSize; }
    __host__ __device__ int layerGroups() const { return ( layerSize() + cGroupSize - 1 ) / cGroupSize; }
    __host__ __device__ size_t wordCount() const { return size_t( layerWords() ) * dims.z; }
    __host__ __device__ size_t groupCount() const { return size_t( layerGroups() ) * dims.z; }
};

/// finds invalid and lower than iso voxels, and the number of voxels with crossings in each group
void packVolumeBitsKernel( VolumePartData part, uint64_t* invalids, uint64_t* lowerIso, uint64_t* groupCrossings );

/// writes in \p res all crossings of the groups [groupBegin, groupEnd), given the invalid voxels and the number of crossings before each group
void packVolumeCrossingsKernel( VolumePartData part, const uint64_t* invalids, const uint64_t* groupOffsets, size_t groupBegin, size_t groupEnd, VoxelCrossing* res );

} // namespace MR::Cuda
