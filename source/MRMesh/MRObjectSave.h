#pragma once

#include "MRObjectSaveSettings.h"
#include "MRExpected.h"
#include "MRIOFilters.h"
#include "MRUniqueTemporaryFolder.h"
#include <filesystem>

namespace MR
{

namespace ObjectSave
{

/// save an object tree to a given file
/// file format must be scene-capable
MRMESH_API Expected<void> toAnySupportedSceneFormat( const Object& object, const std::filesystem::path& file,
                                                     const Settings& settings = {} );

/// save a scene object to a given file
/// if the file format is scene-capable, saves all the object's entities
/// otherwise, saves only merged entities of the corresponding type (mesh, polyline, point cloud, etc.)
MRMESH_API Expected<void> toAnySupportedFormat( const Object& object, const std::filesystem::path& file,
                                                const Settings& settings = {} );

} // namespace ObjectSave

/**
 * \brief saves object subtree in given scene file (zip/mru)
 * \details format specification:
 *  children are saved under folder with name of their parent object
 *  all objects parameters are saved in one JSON file in the root folder
 *
 * if preCompress is set, it is called before compression
 * saving is controlled with Object::serializeModel_ and Object::serializeFields_
 */
MRMESH_API Expected<void> serializeObjectTree( const Object& object, const std::filesystem::path& path,
                                             FolderCallback preCompress, const SceneSave::Settings& settings = {} );
MRMESH_API Expected<void> serializeObjectTree( const Object& object, const std::filesystem::path& path,
                                             const SceneSave::Settings& settings = {} );

/// saves all meshes of the object subtree in .3mf file as separate models with their names, colors and world transformations;
/// the hierarchy of objects is not preserved, and the objects of other types and the meshes without triangles are skipped
MRMESH_API Expected<void> serializeObjectTreeTo3mf( const Object& object, const std::filesystem::path& file,
                                                  const SceneSave::Settings& settings = {} );

} // namespace MR
