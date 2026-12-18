#pragma once

#include "MRViewerFwd.h"
#include <MRMesh/MRExpected.h>
#include <MRMesh/MRLoadedObjects.h>
#include <filesystem>

namespace MR
{

/// load all supported files from given folder in new container object;
/// the loaded objects are converted to the model length units (UnitSettings::getActualModelLengthUnit)
MRVIEWER_API Expected<LoadedObject> makeObjectTreeFromFolder( const std::filesystem::path& folder, bool dicomOnly, const ProgressCallback& callback = {} );

/// load all supported files from given zip-archive in new container object
MRVIEWER_API Expected<LoadedObject> makeObjectTreeFromZip( const std::filesystem::path& zipPath, const ProgressCallback& callback = {} );

} //namespace MR
