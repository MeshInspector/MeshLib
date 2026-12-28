#pragma once

#if !( defined( MR_PARSING_FOR_ANY_BINDINGS ) || defined( MR_COMPILING_ANY_BINDINGS ) )

#include "MRCudaVolumePacker.cuh"

#include "MRMesh/MRExpected.h"
#include "MRMesh/MRSeparationPoint.h"

#include <memory>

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

/// a part with the bits in pinned memory, where they are copied from GPU faster
struct PinnedIsoVolumePart : IsoVolumePart
{
    std::shared_ptr<void> pins[2]; ///< released before the memory of the bits
};

/// pins the bits of \p res before its first use, if it pays off for a volume of given dimensions computed by parts of given size
void pinBits( PinnedIsoVolumePart& res, size_t partSize, const Vector3i& volumeDims );

} // namespace MR::Cuda

#endif
