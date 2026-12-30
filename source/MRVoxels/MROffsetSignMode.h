#pragma once

#include "MRVoxelsFwd.h"
#include "MRMesh/MREnums.h"
#include "MRMesh/MRExpected.h"
#include "MRMesh/MRMesh.h"
#include "MRMesh/MRMeshPart.h"
#include "MRMesh/MRProgressCallback.h"
#include "MRMesh/MRSignDetectionMode.h"
#include <optional>

namespace MR
{

struct OffsetSignMode
{
    SignDetectionMode mode = SignDetectionMode::HoleWindingRule;

    /// if set, then this whole mesh must be offset instead of the input: it is the copy of the input with inside-out components flipped
    /// and/or the copy of the input region without deleted faces
    std::optional<Mesh> mesh;
};

/// selects the sign detection mode giving correct result of zero or positive (outward) offset of given mesh or region:
/// overlapping, touching and nested solids are united, cavities are kept, and inside-out components of a closed mesh are corrected.
/// It returns OpenVDB (in Smooth offset) or ProjectionNormal (in the others) if they are safe, otherwise HoleWindingRule, e.g. for the meshes with holes.
/// An open region of a closed mesh is checked only for self-intersections. Deleted faces in the region are ignored.
/// Negative offset can still be wrong in the meshes with overlapping, touching or nested solids or with large holes: make zero offset first to heal them
[[nodiscard]] MRVOXELS_API Expected<OffsetSignMode> selectOffsetSignMode( const MeshPart& mp, OffsetMode offsetMode, const ProgressCallback& progress = {} );

} //namespace MR
