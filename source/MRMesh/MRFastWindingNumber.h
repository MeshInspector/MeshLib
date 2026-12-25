#pragma once

#include "MRProgressCallback.h"
#include "MRExpected.h"
#include "MRId.h"
#include "MRSeparationPoint.h"

namespace MR
{

/// Abstract class for fast approximate computation of generalized winding number for a mesh (using its AABB tree)
class IFastWindingNumber
{
public:
    /// explicitly define ctors to avoid warning C5267: definition of implicit copy constructor is deprecated because it has a user-provided destructor
    IFastWindingNumber() = default;
    IFastWindingNumber( const IFastWindingNumber & ) = default;
    IFastWindingNumber( IFastWindingNumber && ) noexcept = default;

    virtual ~IFastWindingNumber() = default;

    /// calculates winding numbers in the points from given vector
    /// \param res resulting winding numbers, will be resized automatically
    /// \param points incoming points
    /// \param beta determines the precision of the approximation: the more the better, recommended value 2 or more
    /// \param skipFace this triangle (if it is close to `q`) will be skipped from summation
    virtual Expected<void> calcFromVector( std::vector<float>& res, const std::vector<Vector3f>& points, float beta, FaceId skipFace = {}, const ProgressCallback& cb = {} ) = 0;

    /// calculates winding numbers for all centers of mesh's triangles. if winding number is less than 0 or greater then 1, that face is marked as self-intersected
    /// \param res resulting bit set
    /// \param beta determines the precision of the approximation: the more the better, recommended value 2 or more
    virtual Expected<void> calcSelfIntersections( FaceBitSet& res, float beta, const ProgressCallback& cb = {} ) = 0;

    /// calculates winding numbers in each point from a three-dimensional grid
    /// \param res resulting winding numbers, will be resized automatically
    /// \param dims dimensions of the grid
    /// \param gridToMeshXf transform from integer grid locations to voxel's centers in mesh reference frame
    /// \param beta determines the precision of the approximation: the more the better, recommended value 2 or more
    virtual Expected<void> calcFromGrid( std::vector<float>& res, const Vector3i& dims, const AffineXf3f& gridToMeshXf, float beta, const ProgressCallback& cb = {} ) = 0;

    /// calculates distances with the sign obtained from generalized winding number in each point from a three-dimensional grid;
    /// if options.nullOutsideMinMax and the distance is outside [options.minDist, options.maxDist] range, then NaN is returned for such point
    /// \param res resulting signed distances, will be resized automatically
    /// \param dims dimensions of the grid
    virtual Expected<void> calcFromGridWithDistances( VoxelScalars& res, const Vector3i& dims, const AffineXf3f& gridToMeshXf, const DistanceToMeshOptions& options, const ProgressCallback& cb ) = 0;
};

/// the class for fast approximate computation of winding number for a mesh (using its AABB tree)
/// \ingroup AABBTreeGroup
/// Note, this used to be `[[nodiscard]]`, but GCC 12 doesn't understand both `[[...]]` and `__attribute__(...)` on the same class.
/// A possible fix is to change `MRMESH_CLASS` globally to `[[__gnu__::__visibility__("default")]]`.
class MRMESH_CLASS FastWindingNumber : public IFastWindingNumber
{
public:
    /// constructs this from AABB tree of given mesh;
    /// this remains valid only if tree is valid
    [[nodiscard]] MRMESH_API FastWindingNumber( const Mesh & mesh );

    // see methods' descriptions in IFastWindingNumber
    MRMESH_API Expected<void> calcFromVector( std::vector<float>& res, const std::vector<Vector3f>& points, float beta, FaceId skipFace, const ProgressCallback& cb ) override;
    MRMESH_API Expected<void> calcSelfIntersections( FaceBitSet& res, float beta, const ProgressCallback& cb ) override;
    MRMESH_API Expected<void> calcFromGrid( std::vector<float>& res, const Vector3i& dims, const AffineXf3f& gridToMeshXf, float beta, const ProgressCallback& cb ) override;
    MRMESH_API float calcWithDistances( const Vector3f& p, const DistanceToMeshOptions& options );
    MRMESH_API Expected<void> calcFromGridWithDistances( VoxelScalars& res, const Vector3i& dims, const AffineXf3f& gridToMeshXf, const DistanceToMeshOptions& options, const ProgressCallback& cb ) override;

private:
    [[nodiscard]] float calc_( const Vector3f & q, float beta, FaceId skipFace = {} ) const;

    const Mesh & mesh_;
    const AABBTree & tree_;
    const Dipoles & dipoles_;
};

/// Abstract class that complements \ref IFastWindingNumber with chunked processing variants of its methods
class IFastWindingNumberByParts
{
public:
    /// explicitly define ctors to avoid warning C5267: definition of implicit copy constructor is deprecated because it has a user-provided destructor
    IFastWindingNumberByParts() = default;
    IFastWindingNumberByParts( const IFastWindingNumberByParts& ) = default;
    IFastWindingNumberByParts( IFastWindingNumberByParts&& ) noexcept = default;

    virtual ~IFastWindingNumberByParts() = default;

    /// callback that gets a block of resulting winding numbers
    /// \param data - block data
    /// \param dims - block dimensions
    /// \param zOffset - block offset in XY dimension
    using GridByPartsFunc = std::function<Expected<void> ( VoxelScalars&& data, const Vector3i& dims, int zOffset )>;

    /// calculates winding numbers in each point from a three-dimensional grid
    /// \param resFunc callback that gets a block of resulting winding numbers
    /// \param dims dimensions of the grid
    /// \param gridToMeshXf transform from integer grid locations to voxel's centers in mesh reference frame
    /// \param beta determines the precision of the approximation: the more the better, recommended value 2 or more
    /// \param layerOverlap overlap between two blocks of the grid, set as XY layer count
    virtual Expected<void> calcFromGridByParts( GridByPartsFunc resFunc, const Vector3i& dims,
        const AffineXf3f& gridToMeshXf, float beta, int layerOverlap, const ProgressCallback& cb ) = 0;

    /// calculates distances with the sign obtained from generalized winding number in each point from a three-dimensional grid;
    /// if options.nullOutsideMinMax and the distance is outside [options.minDist, options.maxDist] range, then NaN is returned for such point
    /// \param resFunc callback that gets a block of resulting winding numbers
    /// \param dims dimensions of the grid
    /// \param gridToMeshXf transform from integer grid locations to voxel's centers in mesh reference frame
    /// \param layerOverlap overlap between two blocks of the grid, set as XY layer count
    [[deprecated( "Use IFastWindingNumberByIsoParts::calcFromGridWithDistancesByIsoParts" )]]
    virtual Expected<void> calcFromGridWithDistancesByParts( GridByPartsFunc /*resFunc*/, const Vector3i& /*dims*/,
        const AffineXf3f& /*gridToMeshXf*/, const DistanceToMeshOptions& /*options*/, int /*layerOverlap*/, const ProgressCallback& /*cb*/ )
        { return unexpected( "calcFromGridWithDistancesByParts is not implemented" ); }
};

/// Abstract class that complements \ref IFastWindingNumberByParts with the parts reduced to the data necessary for Marching Cubes
class MRMESH_CLASS IFastWindingNumberByIsoParts : public IFastWindingNumberByParts
{
public:
    /// same as \ref calcFromGridWithDistancesByParts with layerOverlap = 1, but every part is reduced for Marching Cubes with given iso-value
    /// \param voxelSize is only copied in every part, the computations use gridToMeshXf
    virtual Expected<void> calcFromGridWithDistancesByIsoParts( AddIsoPartFunc addPart, float iso, const Vector3f& voxelSize, const Vector3i& dims,
        const AffineXf3f& gridToMeshXf, const DistanceToMeshOptions& options, const ProgressCallback& cb ) = 0;
};

} // namespace MR
