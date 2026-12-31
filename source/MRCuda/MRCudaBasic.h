#pragma once

#include "exports.h"

#include "MRMesh/MRMeshFwd.h"
#include "MRMesh/MRExpected.h"

namespace MR
{

namespace Cuda
{

struct DeviceInfo
{
    /// maximum CUDA version supported by the driver
    int driverVersion = 0;

    /// application's CUDA version
    int runtimeVersion = 0;

    /// compute capability major version
    int computeMajor = 0;

    /// compute capability minor version
    int computeMinor = 0;

    /// global memory on device in bytes (not all is available for our process)
    size_t totalGlobalMem = 0;

    /// name of the device
    std::string name;

    /// returns true if all versions pass the checks
    [[nodiscard]] MRCUDA_API bool fitForComputations() const;
};

/// Returns an error if CUDA is not available
MRCUDA_API Expected<DeviceInfo> getDeviceInfo();

/// Returns true if Cuda is present on this GPU
/// optional out maximum driver supported version
/// optional out current runtime version
/// optional out compute capability major version
/// optional out compute capability minor version
[[deprecated( "Use getRuntimeInfo")]] MRCUDA_API bool isCudaAvailable( int* driverVersion = nullptr, int* runtimeVersion = nullptr, int* computeMajor = nullptr, int* computeMinor = nullptr );

/// Returns available GPU memory in bytes
MRCUDA_API size_t getCudaAvailableMemory();

/// Returns maximum safe amount of free GPU memory that will be used for dynamic-sized buffers
MRCUDA_API size_t getCudaSafeMemoryLimit();

/// Makes getCudaSafeMemoryLimit() return not more than given number of bytes, e.g. to test the processing of large data by parts;
/// returns the previous value, which is the maximum of size_t (no limitation) by default
MRCUDA_API MR_BIND_IGNORE size_t setCudaMemoryLimit( size_t bytes );

/// Returns maximum buffer size in elements that can be allocated with given memory limit
MRCUDA_API size_t maxBufferSize( size_t availableBytes, size_t elementCount, size_t elementBytes );

/// Returns maximum buffer size in elements that can be allocated with given memory limit
/// The size is aligned to the block dimensions
MRCUDA_API size_t maxBufferSizeAlignedByBlock( size_t availableBytes, const Vector2i& blockDims, size_t elementBytes );
[[deprecated( "Use maxVolumePartSize" )]] MRCUDA_API size_t maxBufferSizeAlignedByBlock( size_t availableBytes, const Vector3i& blockDims, size_t elementBytes );

/// Sets how many bytes of voxels (floats) to compute at once in offset, swept volume, winding numbers in a grid, and fusion of point clouds;
/// a part has at least 10 layers of voxels and twice as many layers as are common for neighbor parts, and it is smaller than requested if there is not enough free GPU memory.
/// By default (0) the size of a part is selected automatically by the size of the volume. The resulting meshes slightly depend on it.
/// Returns the previous value
MRCUDA_API size_t setVolumePartMemory( size_t bytes );

/// Returns how many voxels of a volume of floats to compute at once: whole layers that fit in getCudaSafeMemoryLimit() together with the states of voxel blocks,
/// but not more than the largest of: the size set by setVolumePartMemory() or selected automatically, 10 layers, 2 * \p layerOverlap layers; 0 if not even one layer fits
/// \param layerOverlap the number of common layers of two neighbor parts
[[nodiscard]] MRCUDA_API MR_BIND_IGNORE size_t maxVolumePartSize( const Vector3i& dims, int layerOverlap = 1 );

/// Returns GPU memory in bytes for a part of 10 layers, or for the whole volume if it has fewer
[[nodiscard]] MRCUDA_API MR_BIND_IGNORE size_t minVolumePartMemory( const Vector3i& dims );

/// Returns true if pinning a host buffer saves more time than it takes, when so many parts are copied to it one after another
[[nodiscard]] MRCUDA_API MR_BIND_IGNORE bool isPinningFaster( size_t bufferBytes, size_t numParts );

/// Pins host memory to copy it to and from GPU faster; if it fails, the memory can be used as is.
/// The memory must be unpinned before it is freed; unpinning does nothing if the memory was not pinned
MRCUDA_API MR_BIND_IGNORE void pinHostMemory( void* data, size_t bytes );
MRCUDA_API MR_BIND_IGNORE void unpinHostMemory( void* data );

} //namespace Cuda

} //namespace MR
