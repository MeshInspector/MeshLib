#pragma once

#if !( defined( MR_PARSING_FOR_ANY_BINDINGS ) || defined( MR_COMPILING_ANY_BINDINGS ) )

#include "MRCudaVolumePacker.cuh"

#include "MRMesh/MRExpected.h"
#include "MRMesh/MRSeparationPoint.h"

namespace MR::Cuda
{

/// reduces the parts of a volume on GPU to the data necessary for Marching Cubes, and copies only that data to the host
class VolumePacker
{
public:
    Expected<void> pack( const DynamicArrayF& volume, const Vector3i& dims, float iso, IsoVolumePart& res );

private:
    DynamicArrayU64 invalids_;
    DynamicArrayU64 lowerIso_;
    DynamicArrayU64 groupOffsets_;
    DynamicArray<VoxelCrossing> crossings_;
};

} // namespace MR::Cuda

#endif
