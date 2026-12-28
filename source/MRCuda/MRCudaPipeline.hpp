#pragma once

#include "MRCudaVolumePacker.h"

#include "MRMesh/MRExpected.h"
#include "MRMesh/MRFinally.h"
#include "MRMesh/MRVector3.h"
#include "MRPch/MRTBB.h"

namespace MR::Cuda
{

template <typename BufferType, typename InputIt, typename GPUFunc, typename CPUFunc>
Expected<void> cudaPipeline( BufferType init, InputIt begin, InputIt end, GPUFunc gpuFunc, CPUFunc cpuFunc, [[maybe_unused]] const Vector3i& maxPartDims )
{
    std::array<BufferType, 2> buffers { init, init };
    constexpr bool cAllocate = std::is_same_v<BufferType, IsoVolumePart>;
    bool pinned = false;
    if constexpr ( cAllocate )
    {
        pinned = isPinningFaster( maxPartDims, std::distance( begin, end ) );
        allocateBits( buffers[0], maxPartDims, pinned );
    }
    MR_FINALLY
    {
        if constexpr ( cAllocate )
            if ( pinned )
                for ( auto& buffer : buffers )
                    unpinBits( buffer );
    };

    std::array<InputIt, 2> it;
    enum Device
    {
        GPU = 0,
        CPU = 1,
    };

    tbb::task_group gpuTask;

    for ( it[GPU] = begin; it[GPU] != end; it[CPU] = it[GPU]++ )
    {
        // TODO: replace with cudaStream usage
        Expected<void> gpuRes;
        gpuTask.run( [&]
        {
            gpuRes = gpuFunc( buffers[GPU], *it[GPU] );
        } );

        if ( it[GPU] != begin )
        {
            if ( auto cpuRes = cpuFunc( buffers[CPU], *it[CPU] ); !cpuRes )
            {
                gpuTask.wait();
                return cpuRes;
            }
        }
        else if constexpr ( cAllocate )
        {
            // CPU has nothing else to do during the first part
            if ( std::next( begin ) != end )
                allocateBits( buffers[CPU], maxPartDims, pinned );
        }

        gpuTask.wait();
        if ( !gpuRes )
            return gpuRes;

        std::swap( buffers[GPU], buffers[CPU] );
    }
    // process the last item
    return cpuFunc( buffers[CPU], *it[CPU] );
}

} // namespace MR::Cuda
