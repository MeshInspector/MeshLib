#pragma once

#if !( defined( MR_PARSING_FOR_ANY_BINDINGS ) || defined( MR_COMPILING_ANY_BINDINGS ) )

#include "exports.h"
#include "MRCudaVolumePacker.cuh"

#include "MRMesh/MRExpected.h"
#include "MRMesh/MRSeparationPoint.h"

namespace MR::Cuda
{

/// reduces the parts of a volume on GPU to the data necessary for Marching Cubes, and copies only that data to the host;
/// needs 1/16 of the volume's GPU memory and 6 MB more; getCudaSafeMemoryLimit() leaves enough for that
class VolumePacker
{
public:
    Expected<void> pack( IsoVolumePart& res, const DynamicArrayF& volume, const Vector3i& dims, const Vector3f& voxelSize, float iso );

private:
    DynamicArrayU64 invalids_;
    DynamicArrayU64 lowerIso_;
    DynamicArrayU64 groupOffsets_;
    DynamicArray<VoxelCrossing> crossings_;
};

/// returns true if copying the bits of so many parts to pinned memory saves more time than pinning takes
[[nodiscard]] MRCUDA_API bool isPinningFaster( const Vector3i& partDims, size_t numParts );

/// allocates the memory for the bits of a part and optionally pins it; then it must be unpinned before it is reallocated or freed
MRCUDA_API void allocateBits( IsoVolumePart& part, const Vector3i& partDims, bool pin );
MRCUDA_API void unpinBits( IsoVolumePart& part );

} // namespace MR::Cuda

#endif
