#pragma once

// see explanation in MRMesh/MRMeshFwd.h
#ifdef _WIN32
#   ifdef MRCad_EXPORTS
#       define MRCAD_API __declspec(dllexport)
#   else
#       define MRCAD_API __declspec(dllimport)
#   endif
#   define MRCAD_CLASS
#else
#   define MRCAD_API   __attribute__((visibility("default")))
#   ifdef __clang__
#       define MRCAD_CLASS __attribute__((type_visibility("default")))
#   else
#       define MRCAD_CLASS __attribute__((visibility("default")))
#   endif
#endif

#include <MRMesh/MRMeshFwd.h>

class TopoDS_Shape;

namespace MR
{

class ObjectCAD;

} // namespace MR
