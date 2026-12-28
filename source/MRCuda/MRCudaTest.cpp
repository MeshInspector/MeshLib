#include "MRCudaTest.h"
#include "MRCudaTest.cuh"

#include "MRCuda.cuh"
#include "MRCudaBasic.h"
#include "MRCudaVolumePacker.h"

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

void loadMRCudaDll()
{
}

} //namespace Cuda

} //namespace MR
