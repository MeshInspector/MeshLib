#pragma once

#include "MRMeshFwd.h"
#include "MRUnitInfo.h"
#include <memory>
#include <optional>

namespace MR
{

class ObjectVoxels;
using ObjectPtr = std::shared_ptr<Object>;

/// result of loading (e.g. from a file) as one object (with possible subobjects)
template<typename ObjectT = Object>
struct LoadedObjectT
{
    std::shared_ptr<ObjectT> obj;
    std::string warnings; //either empty or ends with '\n'

    /// units of object coordinates and transformations (if known)
    std::optional<LengthUnit> lengthUnit;
};

using LoadedObject =       LoadedObjectT<Object>;
using LoadedObjectMesh =   LoadedObjectT<ObjectMesh>;
using LoadedObjectPoints = LoadedObjectT<ObjectPoints>;
using LoadedObjectLines  = LoadedObjectT<ObjectLines>;
using LoadedObjectVoxels = LoadedObjectT<ObjectVoxels>;

/// result of loading (e.g. from a file) as a number of objects
struct LoadedObjects
{
    std::vector<ObjectPtr> objs;
    std::string warnings; //either empty or ends with '\n'

    /// units of object coordinates and transformations (if known)
    std::optional<LengthUnit> lengthUnit;

    /// units of object data if known and different from the units of transformations,
    /// e.g. DICOM voxel size is in meters while the volume position is in millimeters;
    /// SceneLoad converts lengthUnit by scaling transformations (data stay in file units),
    /// and dataLengthUnit by rescaling the data with Object::applyScale (transformations stay)
    std::optional<LengthUnit> dataLengthUnit;
};

} //namespace MR
