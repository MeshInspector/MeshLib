#pragma once
#include "config.h"
#ifndef MRIOEXTRAS_NO_XML
#include "exports.h"

#include "MRMesh/MRMeshFwd.h"
#include "MRMesh/MRNestingStructures.h"
#include "MRMesh/MRExpected.h"
#include "MRMesh/MRVector.h"

#include <filesystem>

namespace MR
{

namespace Nesting
{

struct Nesting3mfParams
{
    /// nested meshes with their transforms into nest
    Vector<MeshXf, ObjId> meshes;

    /// slicing step
    float zStep = 1.0f;

    /// max error for slice decimation:
    /// 0 - no decimation, >0 - used directly as the slice decimation max error
    float decimateMaxError = 0.f;

    /// false - the mesh of each object is its bounding box, so only the slices give its shape;
    /// true - the mesh of each object is the nested mesh itself
    bool fullMeshes = false;

    /// if fullMeshes, whether the saved meshes are decimated with decimateMaxError
    bool decimateFullMeshes = false;

    /// if fullMeshes, whether the saved meshes are written without any scale of their transforms (e.g. material shrinkage compensation),
    /// each keeping the min corner of its world box; the slices stay scaled
    bool unscaleFullMeshes = false;

    /// optional image of all meshes in nest
    const Image* image = nullptr;

    /// optional screen shots of each mesh one by one
    const std::vector<Image>* meshImages{ nullptr };

    /// optional names of each mesh one by one
    const std::vector<std::string>* meshNames{ nullptr };

    ProgressCallback cb;
};

/// exports slicestack 3mf file based on placed meshes
MRIOEXTRAS_API Expected<void> exportNesting3mf( const std::filesystem::path& path, const Nesting3mfParams& params );

}

}
#endif
