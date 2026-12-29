#pragma once

#include "MRCudaBasic.cuh"
#include "MRCudaMath.cuh"
#include "MRCudaFloat.cuh"

namespace MR
{

struct DistanceToMeshOptions;

namespace Cuda
{

// GPU analog of CPU Dipole struct
struct Dipole
{
    float3 pos;
    float area = 0;
    float3 dirArea;
    float rr = 0; // maximum squared distance from pos to any corner of the bounding box

    /// returns true if this dipole is good approximation for a point \param q;
    /// and adds the contribution of this dipole to the winding number at point \param q to \param addTo
    __device__ bool addIfGoodApprox( const float3& q, float betaSq, float& addTo ) const
    {
        const auto dp = pos - q;
        const auto dd = lengthSq( dp );
        if ( dd <= betaSq * rr )
            return false;
        if ( const auto d = std::sqrt( dd ); d > 0 )
            addTo += dot( dp, dirArea ) / ( d * dd );
        return true;
    }
};

struct FastWindingNumberData
{
    const Dipole* __restrict__ dipoles{ nullptr };
    MeshTree3 tree; ///< the dipoles are in the order of its node ids
    const float3* __restrict__ meshPoints{ nullptr };
    const FaceToThreeVerts* __restrict__ faces{ nullptr }; ///< the vertices of every face, for the triangle centers
    bool closedMesh = false;
};

// calls fast winding number for each point in parallel
void fastWindingNumberFromVector( const float3* points,
                           FastWindingNumberData data,
                           float* resVec, float beta, int skipFace, size_t size );

// calls fast winding number for each triangle center
void fastWindingNumberFromMesh( FastWindingNumberData data,
                                      float* resVec, float beta, size_t chunkSize, size_t chunkOffset );

// calls fast winding number for each point in three-dimensional grid
void fastWindingNumberFromGrid( int3 gridSize, Matrix4 gridToMeshXf,
                                      FastWindingNumberData data,
                                      float* resVec, float beta, size_t chunkSize, size_t chunkOffset );

/// the grid is divided on cubic blocks with this number of voxels along each side
constexpr int cVoxelBlockSize = 4;

/// what is known about all voxels of a block
enum class VoxelBlockState : char
{
    Skip,       ///< no voxel has the distance to mesh in the requested range
    TooClose,   ///< all voxels are not farther from the mesh than the minimal distance, only if onlyIsoSurface
    Compute,    ///< nothing, both distance and sign must be found for each voxel
    Outside,    ///< all voxels are outside of the mesh
    Inside,     ///< all voxels are inside the mesh
    FarOutside, ///< all voxels are outside of the mesh, and not closer to it than the maximal distance or (only if onlyIsoSurface) not near the iso-surface
    FarInside   ///< all voxels are inside the mesh, and not closer to it than the maximal distance or (only if onlyIsoSurface) not near the iso-surface
};

/// some layers of a three-dimensional grid, and the blocks containing them;
/// the division on blocks does not depend on the layers, so a voxel is computed equally in all parts containing it
struct GridPart
{
    int3 dims;            ///< of the whole grid
    int zBegin = 0;       ///< the first layer of the part
    int zEnd = 0;         ///< the layer after the last one of the part
    Matrix4 gridToMeshXf;
    float blockRadius = 0; ///< the distance from the center of a block to the centers of all its voxels is not more than this value
    float maxVoxelSide = 0; ///< the maximal distance between the centers of adjacent voxels

    /// only the voxels near the iso-surface must have exact distances, the others can have any value on the same side of the iso-value;
    /// requires that the iso-value is at least maxVoxelSide away from both minDist and maxDist, and nullOutsideMinMax = false
    bool onlyIsoSurface = false;

    __host__ __device__ int3 blockDims() const
    {
        constexpr int s = cVoxelBlockSize;
        return { ( dims.x + s - 1 ) / s, ( dims.y + s - 1 ) / s, ( zEnd + s - 1 ) / s - zBegin / s };
    }
    __host__ __device__ size_t numBlocks() const
    {
        const auto b = blockDims();
        return size_t( b.x ) * b.y * b.z;
    }
    /// returns the first voxel of given block
    __device__ int3 blockBegin( size_t block ) const
    {
        const auto b = blockDims();
        const size_t layer = size_t( b.x ) * b.y;
        const int inLayer = int( block % layer );
        return { cVoxelBlockSize * ( inLayer % b.x ), cVoxelBlockSize * ( inLayer / b.x ), cVoxelBlockSize * ( int( block / layer ) + zBegin / cVoxelBlockSize ) };
    }
};

/// finds the state of each block in the part
void findVoxelBlockStates( const GridPart& part, FastWindingNumberData data, VoxelBlockState* states, const DistanceToMeshOptions& options );

/// computes signed distances in all voxels of the part given the states of its blocks
void signedDistance( const GridPart& part, FastWindingNumberData data, const VoxelBlockState* states,
    float* resVec, const DistanceToMeshOptions& options );

} // namespace Cuda

} // namespace MR
