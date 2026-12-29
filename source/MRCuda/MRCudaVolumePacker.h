#pragma once

#if !( defined( MR_PARSING_FOR_ANY_BINDINGS ) || defined( MR_COMPILING_ANY_BINDINGS ) )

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
    /// \param blockStates optional states of the blocks containing the layers [zBegin, zBegin + dims.z) of the grid, in the order of GridPart;
    ///     all voxels of the blocks in Skip state must be NaN, which makes packing faster
    /// \param zBegin the first layer of the part in the grid, it is necessary only together with blockStates
    Expected<void> pack( IsoVolumePart& res, const DynamicArrayF& volume, const Vector3i& dims, const Vector3f& voxelSize, float iso,
        const VoxelBlockState* blockStates = nullptr, int zBegin = 0 );

private:
    DynamicArrayU64 invalids_;
    DynamicArrayU64 lowerIso_;
    DynamicArrayU64 groupOffsets_;
    DynamicArray<VoxelCrossing> crossings_;
};

} // namespace MR::Cuda

#endif
