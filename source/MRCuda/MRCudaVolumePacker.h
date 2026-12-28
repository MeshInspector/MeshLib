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

/// a buffer for the parts of a volume, which can have its bits in pinned memory: they are copied there from GPU faster
struct PinnedIsoVolumePart
{
    IsoVolumePart part;
    std::shared_ptr<void> invalidsPin, lowerIsoPin; ///< end the pinning before the part frees its memory

    /// allocates and pins the memory for the bits, if it is not done yet; the first part must be the largest one;
    /// if the memory cannot be pinned, then it is used as is
    void pinBits( const Vector3i& dims );
};

/// returns true if two buffers for the parts of given size (in voxels) are worth pinning
[[nodiscard]] bool isPinningFaster( size_t partSize, size_t totalSize );

} // namespace MR::Cuda

#endif
