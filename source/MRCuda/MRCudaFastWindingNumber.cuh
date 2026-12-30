#pragma once

#include "MRCudaBasic.cuh"
#include "MRCudaMath.cuh"
#include "MRCudaFloat.cuh"
#include "MRCudaGridPart.cuh"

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

/// a part of the grid and what is necessary to find the distances from its voxels to a mesh
struct MeshGridPart : GridPart
{
    Matrix4 gridToMeshXf;
    float maxVoxelSide = 0; ///< the maximal distance between the centers of adjacent voxels

    /// only the voxels near the iso-surface must have exact distances, the others can have any value on the same side of the iso-value;
    /// requires that the iso-value is at least maxVoxelSide away from both minDist and maxDist, and nullOutsideMinMax = false
    bool onlyIsoSurface = false;
};

/// finds the state of each block in the part; the exact distances are not necessary in the voxels not closer to the mesh than the maximal distance,
/// and (only if part.onlyIsoSurface) in the voxels closer to it than the minimal distance or not near the iso-surface
void findVoxelBlockStates( const MeshGridPart& part, FastWindingNumberData data, VoxelBlockState* states, const DistanceToMeshOptions& options );

/// computes signed distances in all voxels of the part given the states of its blocks
void signedDistance( const MeshGridPart& part, FastWindingNumberData data, const VoxelBlockState* states,
    float* resVec, const DistanceToMeshOptions& options );

} // namespace Cuda

} // namespace MR
