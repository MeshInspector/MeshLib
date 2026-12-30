#pragma once

#include "MRCudaBasic.cuh"
#include "MRCudaMath.cuh"

namespace MR::Cuda
{

/// the grid is divided on cubic blocks with this number of voxels along each side
constexpr int cVoxelBlockSize = 4;

/// what is known about all voxels of a block
enum class VoxelBlockState : char
{
    Skip,       ///< no voxel has a distance in the requested range
    TooClose,   ///< all voxels are not farther from the mesh than the minimal distance, only if MeshGridPart::onlyIsoSurface
    Compute,    ///< nothing, both distance and sign must be found for each voxel
    Outside,    ///< all voxels are outside of the mesh
    Inside,     ///< all voxels are inside the mesh
    FarOutside, ///< all voxels are outside of the mesh, and not closer to it than the maximal distance or (only if onlyIsoSurface) not near the iso-surface
    FarInside   ///< all voxels are inside the mesh, and not closer to it than the maximal distance or (only if onlyIsoSurface) not near the iso-surface
};

/// some layers of a three-dimensional grid, and the blocks containing them;
/// the division on blocks does not depend on the layers, so a voxel is computed equally in all parts containing it
struct GridPart
{
    int3 dims;            ///< of the whole grid
    int zBegin = 0;       ///< the first layer of the part
    int zEnd = 0;         ///< the layer after the last one of the part
    float blockRadius = 0; ///< the distance from the center of a block to the centers of all its voxels is not more than this value

    __host__ __device__ int3 blockDims() const
    {
        constexpr int s = cVoxelBlockSize;
        return { ( dims.x + s - 1 ) / s, ( dims.y + s - 1 ) / s, ( zEnd + s - 1 ) / s - zBegin / s };
    }
    __host__ __device__ size_t numBlocks() const
    {
        const auto b = blockDims();
        return size_t( b.x ) * b.y * b.z;
    }
    /// returns the first voxel of given block
    __device__ int3 blockBegin( size_t block ) const
    {
        const auto b = blockDims();
        const size_t layer = size_t( b.x ) * b.y;
        const int inLayer = int( block % layer );
        return { cVoxelBlockSize * ( inLayer % b.x ), cVoxelBlockSize * ( inLayer / b.x ), cVoxelBlockSize * ( int( block / layer ) + zBegin / cVoxelBlockSize ) };
    }
};

} // namespace MR::Cuda
