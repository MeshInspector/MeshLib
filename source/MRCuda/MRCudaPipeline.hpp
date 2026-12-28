#pragma once

#include "MRCudaBasic.h"

#include "MRMesh/MRExpected.h"
#include "MRMesh/MRFinally.h"
#include "MRPch/MRTBB.h"

namespace MR::Cuda
{

template <typename BufferType, typename InputIt, typename GPUFunc, typename CPUFunc, typename... Arrays>
Expected<void> cudaPipeline( BufferType init, InputIt begin, InputIt end, GPUFunc gpuFunc, CPUFunc cpuFunc, size_t arraySize, Arrays BufferType::*... arrays )
{
    std::array<BufferType, 2> buffers { init, init };
    const bool pinned = isPinningFaster( arraySize * ( sizeof( typename Arrays::value_type ) + ... + 0 ), std::distance( begin, end ) );
    [[maybe_unused]] const auto allocate = [&] ( auto& array )
    {
        array.resize( arraySize );
        if ( pinned )
            pinHostMemory( array.data(), arraySize * sizeof( array[0] ) );
    };
    ( allocate( buffers[0].*arrays ), ... );
    MR_FINALLY
    {
        if ( pinned )
            for ( [[maybe_unused]] auto& buffer : buffers )
                ( unpinHostMemory( ( buffer.*arrays ).data() ), ... );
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
        else if ( std::next( begin ) != end )
        {
            // CPU has nothing else to do during the first part
            [[maybe_unused]] auto& buffer = buffers[CPU]; // VS 2019 crashes on buffers[CPU].*arrays below
            ( allocate( buffer.*arrays ), ... );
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
