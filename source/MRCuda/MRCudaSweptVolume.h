#pragma once

#include "config.h"
#ifndef MRCUDA_NO_VOXELS
#include "exports.h"

#include "MRMesh/MREndMill.h"
#include "MRVoxels/MRSweptVolume.h"

#include <vector>

namespace MR::Cuda
{

/// CUDA implementation of tool distance computation
class MRCUDA_CLASS ComputeToolDistance : public IComputeToolDistanceIsoPart
{
public:
    MRCUDA_API ComputeToolDistance();
    MRCUDA_API ~ComputeToolDistance() override;

    MRCUDA_API Expected<Vector3i> prepare( const Vector3i& dims, const Polyline3& toolpath,
        const EndMillTool& toolSpec ) override;
    MRCUDA_API Expected<Vector3i> prepare( const Vector3i& dims, const Polyline3& toolpath,
        const Polyline2& toolProfile ) override;

    MRCUDA_API Expected<void> computeToolDistance( VoxelScalars& output, const Vector3i& dims,
        int zBegin, float voxelSize, const Vector3f& origin, float padding ) const override;
    MRCUDA_API Expected<void> computeToolDistanceIsoPart( IsoVolumePart& output, const Vector3i& dims,
        int zBegin, float voxelSize, const Vector3f& origin, float padding, float iso ) const override;

private:
    /// computes the distances in first \p size voxels in GPU memory
    Expected<void> compute_( size_t size, const Vector3i& dims, int zBegin, float voxelSize, const Vector3f& origin, float padding ) const;

    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace MR::Cuda

#endif
