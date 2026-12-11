#pragma once

#include "MRObject.h"
#include "MRUnitInfo.h"
#include <optional>

namespace MR::SceneLoad
{

struct Settings
{
    /// if both targetUnit and loadedObject.lengthUnit are not nullopt,
    /// then converts the loaded objects to target units by Object::changeLengthUnits
    std::optional<LengthUnit> targetUnit;

    /// to report loading progress and allow the user to cancel it
    ProgressCallback progress;

    /// if provided then folders will be open using this functions and added to scene,
    /// otherwise folders will be skipped
    using OpenFolder = std::function<Expected<LoadedObjects>( const std::filesystem::path&, const ProgressCallback& )>;
    OpenFolder openFolder;
};

/// Scene loading result
struct Result
{
    /// The loaded scene or empty object
    std::shared_ptr<SceneRootObject> scene;
    /// Marks whether the scene was loaded from a single file (false) or was built from scratch (true)
    bool isSceneConstructed = false;
    /// List of successfully loaded files
    std::vector<std::filesystem::path> loadedFiles;
    /// Error summary text
    // TODO: user-defined error format
    std::string errorSummary;
    /// Warning summary text
    // TODO: user-defined warning format
    std::string warningSummary;
};

/// Load scene from file;
/// if both targetUnit and loadedObject.lengthUnit are not nullopt, then converts the loaded objects to target units by Object::changeLengthUnits
MRMESH_API Result fromAnySupportedFormat( const std::vector<std::filesystem::path>& files, const Settings& settings = {} );

/// Async load scene from file;
/// calls `postLoadCallback` from a working thread (or from the main thread on single-thread platforms) after all files being loaded
using PostLoadCallback = std::function<void ( Result )>;
MRMESH_API void asyncFromAnySupportedFormat( const std::vector<std::filesystem::path>& files, const PostLoadCallback& postLoadCallback, const Settings& settings = {} );

} // namespace MR::SceneLoad
