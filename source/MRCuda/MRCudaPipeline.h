#pragma once

#include "MRMesh/MRExpected.h"

namespace MR::Cuda
{

/// Process data by blocks alternately by GPU and CPU. GPUFunc is executed in a separate thread.
/// Both GPUFunc and CPUFunc must satisfy the following signature:
/// MR::Expected<void> (*funcName) ( BufferType& buffer, InputIt::value_type value )
/// The given \p arrays (vectors in BufferType) are allocated in advance with \p arraySize elements in each, and pinned if it makes copying faster;
/// so the functions must not move them away or make them larger
template <typename BufferType, typename InputIt, typename GPUFunc, typename CPUFunc, typename... Arrays>
Expected<void> cudaPipeline( BufferType init, InputIt begin, InputIt end, GPUFunc gpuFunc, CPUFunc cpuFunc, size_t arraySize = 0, Arrays BufferType::*... arrays );

} // namespace MR::Cuda

#include "MRCudaPipeline.hpp"
