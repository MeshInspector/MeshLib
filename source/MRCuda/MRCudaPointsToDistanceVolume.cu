#include "MRCudaPointsToDistanceVolume.cuh"
#include "MRCudaInplaceStack.cuh"

#include <limits>

namespace MR
{
namespace Cuda
{
    constexpr float cQuietNan = std::numeric_limits<float>::quiet_NaN();

    /// returns the location of the point given in voxels
    __device__ float3 gridToWorld( const PointsToDistanceVolumeParams& params, const float3& p )
    {
        float3 res = params.origin;
        res.x += params.voxelSize.x * p.x;
        res.y += params.voxelSize.y * p.y;
        res.z += params.voxelSize.z * p.z;
        return res;
    }

    /// calls the callback with every point in the ball and its squared distance to the center, until the callback returns false
    template <typename F>
    __device__ void findPointsInBall( const PointCloudData& pc, const float3& center, float radiusSq, F&& callback )
    {
        // every level adds at most 3 tasks
        InplaceStack<int, 49> subtasks;
        auto inBall = [&] ( const Box3 & box )
        {
            return lengthSq( box.getBoxClosestPointTo( center ) - center ) <= radiusSq;
        };
        if ( inBall( pc.rootBox ) )
            subtasks.push( pc.rootRef );

        while ( !subtasks.empty() )
        {
            const auto ref = subtasks.top();
            subtasks.pop();

            if ( ref < 0 )
            {
                const auto range = pc.leafPointRange( ~ref );
                for ( int i = range.x; i < range.y; ++i )
                {
                    const auto distSq = lengthSq( pc.points[i].coord - center );
                    if ( distSq <= radiusSq && !callback( pc.points[i], distSq ) )
                        return;
                }
                continue;
            }

            // the first child is looked at first
            const auto & node = pc.nodes[ref];
            for ( int i = 3; i >= 0; --i )
                if ( node.child[i] && inBall( node.childBox( i ) ) )
                    subtasks.push( node.child[i] );
        }
    }

    __global__ void findVoxelBlocksNearPointsKernel( GridPart part, PointCloudData pc, PointsToDistanceVolumeParams params, VoxelBlockState* __restrict__ states )
    {
        const size_t block = size_t( blockIdx.x ) * blockDim.x + threadIdx.x;
        if ( block >= part.numBlocks() )
            return;

        const auto begin = part.blockBegin( block );
        constexpr float cHalf = 0.5f * cVoxelBlockSize;
        const auto center = gridToWorld( params, { begin.x + cHalf, begin.y + cHalf, begin.z + cHalf } );
        const float radius = 3 * params.sigma + part.blockRadius;

        auto state = VoxelBlockState::Skip;
        findPointsInBall( pc, center, radius * radius, [&] ( const OrderedPoint&, float )
        {
            state = VoxelBlockState::Compute;
            return false;
        } );
        states[block] = state;
    }

    // the voxels of one block are computed by one group of threads: they are close to each other, so they visit almost the same nodes of the tree
    constexpr int cVoxelsInBlock = cVoxelBlockSize * cVoxelBlockSize * cVoxelBlockSize;

    __global__ void kernel( GridPart part, PointCloudData pc, PointsToDistanceVolumeParams params, const VoxelBlockState* __restrict__ states, float* __restrict__ volume )
    {
        const int block = blockIdx.x;
        const int t = threadIdx.x;
        int3 voxel = part.blockBegin( block );
        voxel.x += t % cVoxelBlockSize;
        voxel.y += t / cVoxelBlockSize % cVoxelBlockSize;
        voxel.z += t / ( cVoxelBlockSize * cVoxelBlockSize );
        if ( voxel.x >= part.dims.x || voxel.y >= part.dims.y || voxel.z < part.zBegin || voxel.z >= part.zEnd )
            return;

        const size_t index = voxel.x + size_t( part.dims.x ) * ( voxel.y + size_t( part.dims.y ) * ( voxel.z - part.zBegin ) );
        volume[index] = cQuietNan;
        if ( states[block] == VoxelBlockState::Skip )
            return;

        const auto voxelCenter = gridToWorld( params, { voxel.x + 0.5f, voxel.y + 0.5f, voxel.z + 0.5f } );
        const float radius = 3 * params.sigma;
        const auto inv2SgSq = -params.invSigmaModifier / ( params.sigma * params.sigma );
        float sumDist = 0;
        float sumWeight = 0;
        findPointsInBall( pc, voxelCenter, radius * radius, [&] ( const OrderedPoint& point, float distSq )
        {
            const auto w = exp( distSq * inv2SgSq );
            sumWeight += w;
            const auto dt = dot( pc.normals[point.id], voxelCenter - point.coord );
            if ( !params.sqrtAngleWeight )
                sumDist += dt * w;
            else
                sumDist += copysignf( sqrt( abs( dt ) ), dt ) * w;
            return true;
        } );

        if ( sumWeight >= params.minWeight )
            volume[index] = sumDist / sumWeight;
    }

    void findVoxelBlocksNearPoints( const GridPart& part, PointCloudData pc, const PointsToDistanceVolumeParams& params, VoxelBlockState* states )
    {
        constexpr int maxThreadsPerBlock = 32;
        const int numGroups = int( ( part.numBlocks() + maxThreadsPerBlock - 1 ) / maxThreadsPerBlock );
        findVoxelBlocksNearPointsKernel<<< numGroups, maxThreadsPerBlock >>>( part, pc, params, states );
    }

    void pointsToDistanceVolumeKernel( const GridPart& part, PointCloudData pc, const PointsToDistanceVolumeParams& params, const VoxelBlockState* states, float* volume )
    {
        kernel<<< int( part.numBlocks() ), cVoxelsInBlock >>>( part, pc, params, states, volume );
    }
} // namespace Cuda
} // namespace MR
