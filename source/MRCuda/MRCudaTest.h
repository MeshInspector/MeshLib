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

// This function reduces a part of a volume by VolumePacker, which is not exported
MRCUDA_API Expected<IsoVolumePart> packVolumePart( const VoxelScalars& values, const Vector3i& dims, const Vector3f& voxelSize, float iso );

// This function does the same with all parts of a volume, which have one common layer and are packed one after another in the same pinned memory
MRCUDA_API MR_BIND_IGNORE Expected<void> packVolumePartsPinned( const VoxelScalars& values, const Vector3i& dims, const Vector3f& voxelSize, float iso, int partLayers, AddIsoPartFunc addPart );

// call this function to load MRCuda shared library
MRCUDA_API void loadMRCudaDll();

}

}