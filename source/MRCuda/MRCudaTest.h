#pragma once
#include "exports.h"
#include "MRMesh/MRMeshFwd.h"
#include "MRMesh/MRExpected.h"
#include "MRMesh/MRSeparationPoint.h"

// This file exists for testing some cuda features

namespace MR
{

namespace Cuda
{

// This function inverts Color value (255 - value in each channel except alpha) 
MRCUDA_API Expected<void> negatePicture( MR::Image& image );

// This function reduces a part of a volume to the data necessary for Marching Cubes, as the functions computing volumes by parts do
MRCUDA_API Expected<IsoVolumePart> packVolumePart( const VoxelScalars& values, const Vector3i& dims, float iso );

// call this function to load MRCuda shared library
MRCUDA_API void loadMRCudaDll();

}

}