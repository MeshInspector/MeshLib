#pragma once

#include "MRCuda/MRCudaMath.cuh"
#include "MRCuda/MRCudaPolyline.cuh"

namespace MR::Cuda
{

struct VolumeIndexer
{
    int3 dims; ///< of the part
    int zBegin; ///< the first layer of the part in the whole grid
    float voxelSize;
    float3 origin; ///< of the whole grid

    VolumeIndexer( int3 dims, int zBegin, float voxelSize, float3 origin ) : dims( dims ), zBegin( zBegin ), voxelSize( voxelSize ), origin( origin )
    {
        sizeXY_ = std::uint64_t( dims.x ) * dims.y;
    }

    __host__ __device__ inline std::uint64_t size() const
    {
        return sizeXY_ * dims.z;
    }

    __host__ __device__ inline int3 toCoord( std::uint64_t vox ) const
    {
        int3 result;
        result.z = int( vox / sizeXY_ );
        const auto xy = vox % sizeXY_;
        result.y = int( xy / dims.x );
        result.x = int( xy % dims.x );
        return result;
    }

    /// the point depends only on the position of the voxel in the whole grid, so it is the same in all parts containing the voxel
    __host__ __device__ inline float3 toPoint( int3 coord ) const
    {
        return float3 {
            ( (float)coord.x + 0.5f ) * voxelSize + origin.x,
            ( (float)coord.y + 0.5f ) * voxelSize + origin.y,
            ( (float)( coord.z + zBegin ) + 0.5f ) * voxelSize + origin.z
        };
    }

private:
    std::uint64_t sizeXY_;
};

struct FlatEndMillTool
{
    float length;
    float radius;
};

struct BallEndMillTool
{
    float length;
    float radius;
};

struct BullNoseEndMillTool
{
    float length;
    float radius;
    float cornerRadius;
};

struct ChamferEndMillTool
{
    float length;
    float radius;
    float endRadius;
    float cutterHeight;
};

void computeToolDistanceKernel(
    float* __restrict__ output, size_t size,
    VolumeIndexer indexer,
    Polyline3Data toolpath,
    Polyline2Data toolPolyline,
    float toolRadius, float toolMinHeight, float toolMaxHeight,
    float padding
);

void computeToolDistanceKernel(
    float* __restrict__ output, size_t size,
    VolumeIndexer indexer,
    Polyline3Data toolpath,
    FlatEndMillTool tool,
    float padding
);

void computeToolDistanceKernel(
    float* __restrict__ output, size_t size,
    VolumeIndexer indexer,
    Polyline3Data toolpath,
    BallEndMillTool tool,
    float padding
);

void computeToolDistanceKernel(
    float* __restrict__ output, size_t size,
    VolumeIndexer indexer,
    Polyline3Data toolpath,
    BullNoseEndMillTool tool,
    float padding
);

void computeToolDistanceKernel(
    float* __restrict__ output, size_t size,
    VolumeIndexer indexer,
    Polyline3Data toolpath,
    ChamferEndMillTool tool,
    float padding
);

} // namespace MR::Cuda
