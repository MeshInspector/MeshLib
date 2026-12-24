#pragma once
#include "exports.h"
#include "MRMesh/MRFastWindingNumber.h"
#include "MRMesh/MRMesh.h"
#include "MRMesh/MRDistanceToMeshOptions.h" // only for bindings generation

namespace MR
{

namespace Cuda
{

struct FastWindingNumberDataBuffers;

/// the class for fast approximate computation of winding number for a mesh (using its AABB tree)
/// \ingroup AABBTreeGroup
class MRCUDA_CLASS FastWindingNumber : public IFastWindingNumber, public IFastWindingNumberByIsoParts
{
    const Mesh & mesh_;
    std::shared_ptr<FastWindingNumberDataBuffers> data_;

public:
    /// constructs this from AABB tree of given mesh;
    MRCUDA_API FastWindingNumber( const Mesh& mesh );

    // see methods' descriptions in IFastWindingNumber
    MRCUDA_API Expected<void> calcFromVector( std::vector<float>& res, const std::vector<Vector3f>& points, float beta, FaceId skipFace, const ProgressCallback& cb ) override;
    MRCUDA_API Expected<void> calcSelfIntersections( FaceBitSet& res, float beta, const ProgressCallback& cb ) override;
    MRCUDA_API Expected<void> calcFromGrid( std::vector<float>& res, const Vector3i& dims, const AffineXf3f& gridToMeshXf, float beta, const ProgressCallback& cb ) override;
    MRCUDA_API Expected<void> calcFromGridWithDistances( VoxelScalars& res, const Vector3i& dims, const AffineXf3f& gridToMeshXf, const DistanceToMeshOptions& options, const ProgressCallback& cb ) override;

    // see methods' descriptions in IFastWindingNumberByParts
    MRCUDA_API Expected<void> calcFromGridByParts( GridByPartsFunc resFunc, const Vector3i& dims, const AffineXf3f& gridToMeshXf, float beta, int layerOverlap, const ProgressCallback& cb ) override;
    MRCUDA_API Expected<void> calcFromGridWithDistancesByParts( GridByPartsFunc resFunc, const Vector3i& dims, const AffineXf3f& gridToMeshXf, const DistanceToMeshOptions& options, int layerOverlap, const ProgressCallback& cb ) override;

    // see methods' descriptions in IFastWindingNumberByIsoParts
    MRCUDA_API Expected<void> calcFromGridWithDistancesByIsoParts( AddIsoPartFunc addPart, float iso, const Vector3f& voxelSize, const Vector3i& dims, const AffineXf3f& gridToMeshXf, const DistanceToMeshOptions& options, const ProgressCallback& cb ) override;

private:
    Expected<void> prepareData_( ProgressCallback cb );

    /// computes signed distances by parts, each of them is brought from GPU memory by \p toHost( const DynamicArrayF& volume, const Vector3i& dims, Part& part ),
    /// and then processed by \p addPart( Part& part, const Vector3i& dims, int zOffset ) in parallel with the computation of the next one
    template <typename Part, typename ToHost, typename AddPart>
    Expected<void> calcDistancesByParts_( const Part& init, ToHost toHost, AddPart addPart, const Vector3i& dims, const AffineXf3f& gridToMeshXf, const DistanceToMeshOptions& options, int layerOverlap, const ProgressCallback& cb );
};

} // namespace Cuda
} // namespace MR
