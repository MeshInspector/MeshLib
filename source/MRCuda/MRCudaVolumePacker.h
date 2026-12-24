#pragma once

#if !( defined( MR_PARSING_FOR_ANY_BINDINGS ) || defined( MR_COMPILING_ANY_BINDINGS ) )

#include "MRCudaVolumePacker.cuh"

#include "MRMesh/MRExpected.h"

namespace MR::Cuda
{

/// reduces the parts of a volume on GPU to the data necessary for Marching Cubes, and copies only that data to the host
class VolumePacker
{
public:
    /// \param volume a part of the volume in GPU memory
    /// \param res everything except voxelSize is written here
    Expected<void> pack( const float* volume, const Vector3i& dims, float iso, IsoVolumePart& res );

private:
    DynamicArrayU64 invalids_;
    DynamicArrayU64 lowerIso_;
    DynamicArrayU64 groupOffsets_;
    DynamicArray<VoxelCrossings> crossings_;
};

} // namespace MR::Cuda

#endif
