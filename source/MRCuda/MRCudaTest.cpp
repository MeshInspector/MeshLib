#include "MRCudaTest.h"
#include "MRCudaTest.cuh"

#include "MRCuda.cuh"
#include "MRCudaBasic.h"
#include "MRCudaVolumePacker.h"

#include "MRMesh/MRChunkIterator.h"
#include "MRMesh/MRImage.h"

namespace MR
{

namespace Cuda
{
Expected<void> negatePicture( Image& image )
{
    CUDA_LOGE_RETURN_UNEXPECTED( cudaSetDevice( 0 ) );

    DynamicArray<Cuda::Color> cudaArray;
    CUDA_LOGE_RETURN_UNEXPECTED( cudaArray.fromVector( image.pixels ) );

    negatePictureKernel( cudaArray );
    CUDA_LOGE_RETURN_UNEXPECTED( cudaGetLastError() );

    CUDA_LOGE_RETURN_UNEXPECTED( cudaArray.toVector( image.pixels ) );

    return {};
}

Expected<IsoVolumePart> packVolumePart( const VoxelScalars& values, const Vector3i& dims, const Vector3f& voxelSize, float iso )
{
    CUDA_LOGE_RETURN_UNEXPECTED( cudaSetDevice( 0 ) );

    DynamicArrayF cudaValues;
    CUDA_LOGE_RETURN_UNEXPECTED( cudaValues.fromVector( values ) );

    IsoVolumePart part;
    MR_RETURN_IF_UNEXPECTED( VolumePacker{}.pack( part, cudaValues, dims, voxelSize, iso ) )
    return part;
}

Expected<void> packVolumePartsPinned( const VoxelScalars& values, const Vector3i& dims, const Vector3f& voxelSize, float iso, int partLayers, AddIsoPartFunc addPart )
{
    CUDA_LOGE_RETURN_UNEXPECTED( cudaSetDevice( 0 ) );

    const auto layerSize = size_t( dims.x ) * dims.y;
    DynamicArrayF cudaValues;
    CUDA_LOGE_RETURN_UNEXPECTED( cudaValues.resize( layerSize * partLayers ) );

    VolumePacker packer;
    PinnedIsoVolumePart buffer;
    for ( const auto [offset, size] : splitByChunks( values.size(), cudaValues.size(), layerSize ) )
    {
        CUDA_LOGE_RETURN_UNEXPECTED( cudaValues.copyFrom( values.data() + offset, size ) );
        const Vector3i partDims( dims.x, dims.y, int( size / layerSize ) );
        buffer.pinBits( partDims );
        if ( !buffer.invalidsPin || !buffer.lowerIsoPin )
            return unexpected( "Cannot pin the memory" );
        MR_RETURN_IF_UNEXPECTED( packer.pack( buffer.part, cudaValues, partDims, voxelSize, iso ) )
        MR_RETURN_IF_UNEXPECTED( addPart( buffer.part ) )
    }
    return {};
}

void loadMRCudaDll()
{
}

} //namespace Cuda

} //namespace MR
