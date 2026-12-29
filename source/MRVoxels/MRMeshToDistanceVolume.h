#pragma once

#include "MRDistanceVolumeParams.h"
#include "MRVoxelsVolume.h"
#include "MRMesh/MRExpected.h"
#include "MRMesh/MRMeshDistance.h"
#include "MRPch/MRBindingMacros.h"
#include <functional>
#include <memory>

namespace MR
{

struct MeshToDistanceVolumeParams
{
    DistanceVolumeParams vol;

    SignedDistanceToMeshOptions dist;

    /// only for SignDetectionMode::HoleWindingRule in meshToDistanceVolume: computes the whole volume (e.g. on GPU);
    /// if not specified, then the volume is computed on CPU, which is faster than to pass FastWindingNumber here
    std::shared_ptr<IFastWindingNumber> fwn;

    /// only for SignDetectionMode::HoleWindingRule (without fwn), SignDetectionMode::Unsigned, and (in meshToDistanceFunctionVolume) SignDetectionMode::OpenVDB,
    /// all with dist.nullOutsideMinMax = false:
    /// true means that the volume will be used only to find its iso-surface, with the iso-value away from both dist.minDist and dist.maxDist
    /// by at least the largest side of a voxel (otherwise the iso-surface will be wrong);
    /// then in the voxels that cannot have a neighbor on the other side of the iso-surface, the distances and the signs are not computed,
    /// and only an approximate value on the right side of the iso-surface is returned, which makes the computation several times faster
    bool onlyIsoSurface = false;
};

/// makes SimpleVolume filled with (signed or unsigned) distances from Mesh with given settings
MRVOXELS_API Expected<SimpleVolumeMinMax> meshToDistanceVolume( const MeshPart& mp, const MeshToDistanceVolumeParams& params );

/// makes FunctionVolume representing (signed or unsigned) distances from Mesh with given settings;
/// params.vol.cb is ignored: the preparation before return reports no progress and cannot be canceled
MRVOXELS_API FunctionVolume meshToDistanceFunctionVolume( const MeshPart& mp, const MeshToDistanceVolumeParams& params );

/// same as \ref meshToDistanceFunctionVolume, but the preparation before return reports its progress in \p prepareCb (not called if there is nothing to report) and can be canceled by it
MRVOXELS_API Expected<FunctionVolume> meshToDistanceFunctionVolumeWithProgress( const MeshPart& mp, const MeshToDistanceVolumeParams& params,
    const ProgressCallback& prepareCb );

/// same as \ref meshToDistanceFunctionVolumeWithProgress, but also outputs the function that quickly tells about the parts of the volume with constant values
/// \param outSameInBlock receives the function returning true if all voxels in the cubic block with given minimal corner and size (32 or 8, the corner is divisible by it)
/// certainly have the same value; the block must be completely inside the volume; the function is empty if nothing is known
MR_BIND_IGNORE MRVOXELS_API Expected<FunctionVolume> meshToDistanceFunctionVolumeWithBlocks( const MeshPart& mp, const MeshToDistanceVolumeParams& params,
    const ProgressCallback& prepareCb, std::function<bool( const Vector3i&, int )>& outSameInBlock );

struct CloseToMeshVolumeParams
{
    /// a resulting voxel will get 1 if that voxel's center is not further than unsigned (closeDist) from the surface, and 0 otherwise
    float closeDist = 0;

    /// dimensions, location, and scaling in world space of the expected volume
    DistanceVolumeParams vol;

    /// optional transformation from mesh space to world space
    const AffineXf3f* meshToWorld = nullptr;
};

/// makes a binary volume with close-to-surface predicate values according to the given parameters
MRVOXELS_API Expected<SimpleBinaryVolume> makeCloseToMeshVolume( const MeshPart& mp, const CloseToMeshVolumeParams& params );

/// how makeInsideMeshVolume decides whether a voxel is inside
enum class InsideMeshRule
{
    /// the surface is crossed an odd number of times on the way from the voxel to infinity, triangle orientation is ignored:
    /// enclosed cavities stay empty, nested layers alternate inside and outside, and overlapping parts of a self-intersecting surface cancel each other
    OddCrossings,

    /// the winding number of the surface around the voxel is positive (for a mesh with outward normals):
    /// overlapping parts of a self-intersecting surface are united, a cavity stays empty if its triangles look inside it
    PositiveWinding
};

/// makes a binary volume, where a voxel gets 1 if its center is inside closed mesh according to given rule, and 0 otherwise;
/// it casts one ray per row of voxels and finds the intersections with precise predicates,
/// so no distances are computed, unlike in meshToDistanceVolume followed by thresholding at zero
MRVOXELS_API Expected<SimpleBinaryVolume> makeInsideMeshVolume( const MeshPart& mp, const DistanceVolumeParams& params,
    InsideMeshRule rule = InsideMeshRule::OddCrossings );

/// makes a binary volume, where a voxel gets 1 if its center is inside closed mesh, and 0 otherwise;
/// it is computed by OpenVDB in a narrow band of half a voxel, 15-30 times slower than makeInsideMeshVolume
/// (512^3 voxels and 2.6M triangles on a 12-core Ryzen 9 3900X: 1.3-2.8 s vs 0.08 s);
/// inside are all voxels separated from infinity by the surface, ignoring triangle orientation: enclosed cavities and the space
/// between nested layers are filled, and overlapping parts of a self-intersecting surface are united
MRVOXELS_API Expected<SimpleBinaryVolume> makeInsideMeshVolumeVdb( const MeshPart& mp, const DistanceVolumeParams& params );

/// returns a volume filled with the values: (unsigned distance to region-part) - (unsigned distance to not-region-part);
/// v < 0: this point is within offset distance to region-part of mesh and it is closer to region-part than to not-region-part
MRVOXELS_API Expected<SimpleVolumeMinMax> meshRegionToIndicatorVolume( const Mesh& mesh, const FaceBitSet& region,
    float offset, const DistanceVolumeParams& params );

struct MeshToDirectionVolumeParams
{
    DistanceVolumeParams vol;
    DistanceToMeshOptions dist; // note that signMode is ignored in this algorithm
    std::shared_ptr<IPointsToMeshProjector> projector;
};

/// Converts mesh into 4d voxels, so that each cell in 3d space holds the direction from the closest point on mesh to the cell position.
/// Resulting volume is encoded by 3 separate 3d volumes, corresponding to `x`, `y` and `z` components of vectors respectively.
/// \param params Expected to have valid (not null) projector, with invoked method \ref IPointsToMeshProjector::updateMeshData
MRVOXELS_API Expected<std::array<SimpleVolumeMinMax, 3>> meshToDirectionVolume( const MeshToDirectionVolumeParams& params );

} //namespace MR
