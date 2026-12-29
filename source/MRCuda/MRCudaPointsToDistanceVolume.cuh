#include "MRCudaBasic.cuh"
#include "MRCudaMath.cuh"
#include "MRCudaPointCloud.cuh"
#include "MRCudaFastWindingNumber.cuh" // for GridPart and VoxelBlockState

namespace MR
{
namespace Cuda
{
    // struct similar to MR::PointsToDistanceVolumeParams
    struct PointsToDistanceVolumeParams
    {
        /// origin point of voxels box
        float3 origin;
        /// size of voxel on each axis
        float3 voxelSize;
        /// it the distance of highest influence of a point;
        /// the maximal influence distance is 3*sigma; beyond that distance the influence is strictly zero
        float sigma = 1;
        __host__ __device__ float maxInfluenceDistance() const { return 3 * sigma; }

        /// minimum sum of influence weights from surrounding points for a triangle to appear, meaning that there shall be at least this number of points in close proximity
        float minWeight = 1;

        /// coefficient used for weight calculation: e^(dist^2 * -invSigmaModifier * sigma^-2)
        /// values: (0;inf)
        float invSigmaModifier = 0.5f;

        /// changes the way point angle affects weight, by default it is linearly increasing with dot product
        /// if enabled - increasing as dot product^(0.5) (with respect to its sign)
        bool sqrtAngleWeight{ false };
    };
    
    /// finds the state of each block in the part: Skip if no point can influence its voxels, otherwise Compute
    void findVoxelBlocksNearPoints( const GridPart& part, PointCloudData pc, const PointsToDistanceVolumeParams& params, VoxelBlockState* states );

    /// computes the distances in all voxels of the part given the states of its blocks
    void computeVoxelDistances( const GridPart& part, PointCloudData pc, const PointsToDistanceVolumeParams& params, const VoxelBlockState* states, float* volume );
}
}