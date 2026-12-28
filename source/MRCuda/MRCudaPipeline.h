#pragma once

#include "MRMesh/MRExpected.h"

namespace MR::Cuda
{

/// Process data by blocks alternately by GPU and CPU. GPUFunc is executed in a separate thread.
/// Both GPUFunc and CPUFunc must satisfy the following signature:
/// MR::Expected<void> (*funcName) ( BufferType& buffer, InputIt::value_type value )
/// If BufferType is IsoVolumePart, then the buffers are allocated for the parts of \p maxPartDims at once, and pinned if it makes copying faster
template <typename BufferType, typename InputIt, typename GPUFunc, typename CPUFunc>
Expected<void> cudaPipeline( BufferType init, InputIt begin, InputIt end, GPUFunc gpuFunc, CPUFunc cpuFunc, const Vector3i& maxPartDims = {} );

} // namespace MR::Cuda

#include "MRCudaPipeline.hpp"
