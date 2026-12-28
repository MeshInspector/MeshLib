#pragma once

#include "MRVoxelsFwd.h"
#include "MRMesh/MRMeshPart.h"
#include "MRMesh/MRExpected.h"
#include "MRMesh/MREnums.h"
#include "MRMesh/MRSignDetectionMode.h"

namespace MR
{

struct RebuildMeshSettings
{
    /// whether to make subdivision of initial mesh before conversion to voxels,
    /// despite time and memory required for the subdivision, it typically makes the whole rebuilding faster (or even much faster in case of large initial triangles),
    /// because AABB tree contains small triangles in leaves, which is good for both
    /// 1) search for closest triangle because the closest box more frequently contains the closest triangle,
    /// 2) and winding number approximation because of more frequent usage of approximation for distant dipoles
    bool preSubdivide = true;

    /// Size of voxel in grid conversions;
    /// The user is responsible for setting some positive value here
    float voxelSize = 0;

    SignDetectionModeShort signMode = SignDetectionModeShort::Auto;

    /// whether to construct closed mesh in signMode = SignDetectionModeShort::HoleWindingNumber
    bool closeHolesInHoleWindingNumber = true;

    OffsetMode offsetMode = OffsetMode::Standard;

    /// if non-null then created sharp edges (only if offsetMode = OffsetMode::Sharpening) will be saved here
    UndirectedEdgeBitSet* outSharpEdges = nullptr;

    /// if general winding number is used to differentiate inside from outside:
    /// positive distance if winding number below or equal this threshold;
    /// ideal threshold: 0.5 for closed meshes; 0.0 for planar meshes
    float windingNumberThreshold = 0.5f;

    /// if general winding number is used to differentiate inside from outside:
    /// determines the precision of fast approximation: the more the better, minimum value is 1
    float windingNumberBeta = 2;

    /// the implementation of IFastWindingNumber interface, which was constructed for the input mesh and therefore gets no benefit from \ref preSubdivide;
    /// at most one of \ref fwn and \ref fwnFactory can be set
    /// \deprecated use \ref fwnFactory; no [[deprecated]] attribute here, because GCC then warns on every aggregate initialization of this struct
    std::shared_ptr<IFastWindingNumber> fwn;

    /// makes the implementation of IFastWindingNumber interface that will compute windings for the mesh actually converted in voxels,
    /// which is the subdivided copy of the input mesh if \ref preSubdivide is on; it is called only if the windings are required.
    /// If it is not specified, then default FastWindingNumber is used in OffsetMode::Smooth,
    /// and in other modes the windings are computed on CPU, for whole blocks of voxels where possible
    std::function<std::shared_ptr<IFastWindingNumber>( const Mesh& )> fwnFactory;

    /// the number of iterations to minimize summed deviation of triangle-triangle angles from plane;
    /// this mode highlights sharp edges;
    /// if decimation is on, this mode is performed before and after decimation and further reduces the number of triangles
    int reduceAngleNumIters = 0;

    /// whether to decimate resulting mesh
    bool decimate = true;

    /// only if decimate = true:
    /// edges not longer than this value will be collapsed even if it results in appearance of a triangle with high aspect ratio
    float tinyEdgeLength = -1;

    /// To report algorithm's progress and cancel it on user demand
    ProgressCallback progress;

    /// this callback is invoked when SignDetectionMode is determined (useful if signMode = SignDetectionModeShort::Auto),
    /// but before actual work begins
    std::function<void(SignDetectionMode)> onSignDetectionModeSelected;
};

/// fixes all types of issues in input mesh (degenerations, holes, self-intersections, etc.)
/// by first converting mesh in voxel representation, and then backward
[[nodiscard]] MRVOXELS_API Expected<Mesh> rebuildMesh( const MeshPart& mp, const RebuildMeshSettings& settings );

struct MeshFromVoxelsPostProcessingParams
{
    /// The size of voxel that was used for mesh creation, must be set
    float voxelSize = 0;

    /// the number of iterations to minimize summed deviation of triangle-triangle angles from plane;
    /// this mode highlights sharp edges;
    /// if decimation is on, this mode is performed before and after decimation and further reduces the number of triangles
    int reduceAngleNumIters = 0;

    /// whether to decimate resulting mesh
    bool decimate = true;

    /// only if decimate = true:
    /// edges not longer than this value will be collapsed even if it results in appearance of a triangle with high aspect ratio
    float tinyEdgeLength = -1;

    /// sharp edges that are maintained during post-processing
    UndirectedEdgeBitSet* sharpEdges = nullptr;
};

/// improves mesh received from a marching cubes algorithm by 
/// 1) flipping some edges to reduce total angle on the surface (optional)
/// 2) decimating the mesh with a possible error smaller than voxel size (optional)
MRVOXELS_API Expected<void> postprocessMeshFromVoxels( Mesh& mesh, const MeshFromVoxelsPostProcessingParams& params, const ProgressCallback& progress = {} );

} //namespace MR
