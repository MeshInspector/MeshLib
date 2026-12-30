#include "MRCudaFastWindingNumber.cuh"
#include "MRCudaInplaceStack.cuh"

#include "MRMesh/MRConstants.h"
#include "MRMesh/MRDistanceToMeshOptions.h"

#include <limits>

namespace MR
{

namespace Cuda
{

constexpr int maxThreadsPerBlock = 32;

__device__ float triangleSolidAngle( const float3& p, const float3& tri0, const float3& tri1, const float3& tri2 )
{
    const auto mx = tri0 - p;
    const auto my = tri1 - p;
    const auto mz = tri2 - p;

    const auto x = length( mx );
    const auto y = length( my );
    const auto z = length( mz );

    auto den = x * y * z + dot( mx, my ) * z + dot( my, mz ) * x + dot( mz, mx ) * y;
    return 2 * std::atan2( mx.x * ( my.y * mz.z - my.z * mz.y ) - mx.y * ( my.x * mz.z - my.z * mz.x ) + mx.z * ( my.x * mz.y - my.y * mz.x ), den );
}

__device__ void processPoint( const float3& q, float& res, const Dipole* dipoles,
    const MeshTree3 tree, const float3* __restrict__ meshPoints,
    float beta, int skipFace = -1 )
{
    const float betaSq = beta * beta;
    res = 0;

    // every level adds at most 3 nodes, and the tree of 2^31 triangles has 16 levels
    // only the nodes with not good enough approximation by their dipoles get in the stack
    InplaceStack<int, 64> subtasks;
    if ( !dipoles[tree.nodeId( tree.rootRef )].addIfGoodApprox( q, betaSq, res ) )
        subtasks.push( tree.rootRef );

    while ( !subtasks.empty() )
    {
        const int ref = subtasks.top();
        subtasks.pop();
        if ( ref >= 0 )
        {
            const SimdNode3 node = tree.nodes[ref]; // to registers
            #pragma unroll
            for ( int c = 3; c >= 0; --c )
                if ( const int ch = node.child[c]; ch && !dipoles[tree.nodeId( ch )].addIfGoodApprox( q, betaSq, res ) )
                    subtasks.push( ch );
            continue;
        }
        // the triangles of a leaf with not good enough approximation by its dipole are summed exactly
        const auto* lts = tree.leafSlots( ref );
        for ( int t = 0; t < cMaxLeafTris && lts[t].face >= 0; ++t )
        {
            const auto& lt = lts[t];
            if ( lt.face != skipFace )
                res += triangleSolidAngle( q, meshPoints[lt.verts[0]], meshPoints[lt.verts[1]], meshPoints[lt.verts[2]] );
        }
    }
    constexpr float INV_4PI = 1.0f / ( 4 * PI_F );
    res *= INV_4PI;
}

/// the gradient of \ref triangleSolidAngle relative to p, as the sum of the integrals over triangle's edges
__device__ float3 triangleSolidAngleGradient( const float3& p, const float3 ( &tri )[3] )
{
    float3 res{ 0, 0, 0 };
    #pragma unroll
    for ( int i = 0; i < 3; ++i )
    {
        const auto a = tri[i] - p;
        const auto b = tri[( i + 1 ) % 3] - p;
        const auto la = length( a );
        const auto lb = length( b );
        const auto den = la * lb * ( la * lb + dot( a, b ) );
        if ( den > 0 )
            res = res + cross( a, b ) * ( ( la + lb ) / den );
    }
    return res;
}

// GPU analog of CPU WindingNumberInBall struct
struct WindingNumberInBall
{
    float center = 0;
    float maxDiff = 0;
    float approxError = 0;

    __device__ bool isSameSide( float threshold ) const { return fabsf( center - threshold ) > maxDiff + approxError; }
};

// GPU analog of CPU function calcFastWindingNumberInBall, see the explanations there
__device__ WindingNumberInBall processBall( const float3& q, float radius, float distToMesh, const Dipole* dipoles,
    const MeshTree3 tree, const float3* __restrict__ meshPoints, float beta )
{
    const float betaSq = beta * beta;
    const float approxError = 0.1f * fmaxf( 1.0f, 4 / betaSq );
    if ( radius <= 0 )
    {
        WindingNumberInBall res;
        processPoint( q, res.center, dipoles, tree, meshPoints, beta );
        res.approxError = approxError;
        return res;
    }

    const auto remainder = [radius] ( float r )
    {
        return 1 / ( ( r - radius ) * ( r - radius ) ) - 1 / ( r * r ) - 2 * radius / ( r * r * r );
    };
    const float x = radius / distToMesh;
    const float maxTriRemainder = 2 * PI_F * ( x / ( 1 - x ) - logf( 1 - x ) - 2 * x );

    float sum = 0;                // of solid angles
    float3 sumGrad{ 0, 0, 0 };    // of their gradients
    float sumRem = 0;             // of their remainders

    InplaceStack<int, 64> subtasks;
    subtasks.push( tree.rootRef );
    while ( !subtasks.empty() )
    {
        const int ref = subtasks.top();
        subtasks.pop();
        const Dipole d = dipoles[tree.nodeId( ref )]; // to registers
        const auto dp = d.pos - q;
        const auto dd = lengthSq( dp );
        const bool goodApprox = dd > betaSq * d.rr;
        if ( ref >= 0 && !goodApprox )
        {
            const SimdNode3 node = tree.nodes[ref]; // to registers
            #pragma unroll
            for ( int c = 3; c >= 0; --c )
                if ( node.child[c] )
                    subtasks.push( node.child[c] );
            continue;
        }

        const float dist = sqrtf( dd );
        const float r = sqrtf( d.rr );
        const float minR = fmaxf( distToMesh, dist - r );
        const float maxR = fmaxf( minR, dist + r );
        const float farPart = maxR > minR ? fmaxf( dist - minR, 0.0f ) / ( maxR - minR ) : 0.0f;
        float rem = d.area * ( ( 1 - farPart ) * remainder( minR ) + farPart * remainder( maxR ) );
        if ( goodApprox )
        {
            const float rd3 = 1 / ( dist * dd );
            const float dpa = dot( dp, d.dirArea );
            sum += dpa * rd3;
            sumGrad = sumGrad + ( dp * ( 3 * dpa / dd ) - d.dirArea ) * rd3;
        }
        else
        {
            const auto* lts = tree.leafSlots( ref );
            int numTris = 0;
            for ( ; numTris < cMaxLeafTris && lts[numTris].face >= 0; ++numTris )
            {
                const auto& lt = lts[numTris];
                const float3 tri[3] = { meshPoints[lt.verts[0]], meshPoints[lt.verts[1]], meshPoints[lt.verts[2]] };
                sum += triangleSolidAngle( q, tri[0], tri[1], tri[2] );
                sumGrad = sumGrad + triangleSolidAngleGradient( q, tri );
            }
            rem = fminf( rem, numTris * maxTriRemainder );
        }
        sumRem += rem;
    }

    constexpr float INV_4PI = 1.0f / ( 4 * PI_F );
    WindingNumberInBall res;
    res.center = INV_4PI * sum;
    res.maxDiff = INV_4PI * ( length( sumGrad ) * radius + sumRem );
    res.approxError = approxError;
    return res;
}

__device__ float calcDistanceSq( const float3& pt,
    const MeshTree3 tree, const float3* __restrict__ meshPoints,
    float maxDistSq, float minDistSq )
{
    float resSq = maxDistSq;
    struct SubTask
    {
        int n;
        float distSq;
    };

    // every level adds at most 3 tasks, and the tree of 2^31 triangles has 16 levels
    InplaceStack<SubTask, 64> subtasks;

    auto boxDistSq = [&] ( const Box3& box )
    {
        return lengthSq( box.getBoxClosestPointTo( pt ) - pt );
    };

    // the node to visit next is not pushed in the stack
    SubTask s{ tree.rootRef, boxDistSq( tree.rootBox ) };
    while ( true )
    {
        if ( s.distSq < resSq )
        {
            if ( s.n >= 0 )
            {
                const SimdNode3 node = tree.nodes[s.n]; // to registers
                // the children closer than the found point ordered by distance, the farthest first
                SubTask ch[4];
                int numCh = 0;
                #pragma unroll
                for ( int c = 0; c < 4 && node.child[c]; ++c )
                {
                    const int n = node.child[c];
                    const float d = boxDistSq( node.childBox( c ) );
                    if ( !( d < resSq ) )
                        continue;
                    int k = numCh++;
                    for ( ; k > 0 && ch[k - 1].distSq < d; --k )
                        ch[k] = ch[k - 1];
                    ch[k] = { n, d };
                }
                if ( numCh > 0 )
                {
                    // descend in the nearest child, the others wait in the stack
                    for ( int i = 0; i + 1 < numCh; ++i )
                        subtasks.push( ch[i] );
                    s = ch[numCh - 1];
                    continue;
                }
            }
            else
            {
                const auto* lts = tree.leafSlots( s.n );
                for ( int t = 0; t < cMaxLeafTris && lts[t].face >= 0; ++t )
                {
                    const auto& lt = lts[t];
                    const auto closestPointRes = closestPointInTriangle( pt, meshPoints[lt.verts[0]], meshPoints[lt.verts[1]], meshPoints[lt.verts[2]] );
                    const float distSq = lengthSq( closestPointRes.proj - pt );
                    if ( distSq < resSq )
                        resSq = distSq;
                }
                if ( resSq <= minDistSq )
                    break;
            }
        }
        if ( subtasks.empty() )
            break;
        s = subtasks.top();
        subtasks.pop();
    }
    return resSq;
}

__global__ void fastWindingNumberFromVectorKernel( const float3* points,
    const Dipole* __restrict__ dipoles, const MeshTree3 tree, const float3* __restrict__ meshPoints, const FaceToThreeVerts* __restrict__ faces,
    float* resVec, float beta, int skipFace, size_t size )
{
    if ( size == 0 )
    {
        assert( false );
        return;
    }

    size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if ( index >= size )
        return;

    processPoint( points[index], resVec[index], dipoles, tree, meshPoints, beta, skipFace );
}

__global__ void fastWindingNumberFromMeshKernel( const Dipole* __restrict__ dipoles,
    const MeshTree3 tree, const float3* __restrict__ meshPoints, const FaceToThreeVerts* __restrict__ faces,
    float* resVec, float beta, size_t chunkSize, size_t chunkOffset )
{
    if ( chunkSize == 0 )
    {
        assert( false );
        return;
    }

    size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if ( index >= chunkSize )
        return;

    const size_t faceIndex = index + chunkOffset;
    const auto& face = faces[faceIndex];
    if ( face.verts[0] < 0 || face.verts[1] < 0 || face.verts[2] < 0 )
        return;

    const auto q = ( meshPoints[face.verts[0]] + meshPoints[face.verts[1]] + meshPoints[face.verts[2]] ) / 3.0f;
    processPoint( q, resVec[index], dipoles, tree, meshPoints, beta, faceIndex );
}

__global__ void fastWindingNumberFromGridKernel( int3 dims, Matrix4 gridToMeshXf,
    const Dipole* __restrict__ dipoles, const MeshTree3 tree, const float3* __restrict__ meshPoints, const FaceToThreeVerts* __restrict__ faces,
    float* resVec, float beta, size_t chunkSize, size_t chunkOffset )
{
    if ( chunkSize == 0 )
    {
        assert( false );
        return;
    }

    size_t index = size_t( blockIdx.x ) * blockDim.x + threadIdx.x;
    if ( index >= chunkSize )
        return;

    const size_t gridIndex = index + chunkOffset;
    const size_t gridSize = size_t( dims.x ) * dims.y * dims.z;
    if ( gridIndex >= gridSize )
        return;

    const int sizeXY = dims.x * dims.y;
    const int sumZ = int( gridIndex % sizeXY );
    const int3 voxel{ sumZ % dims.x, sumZ / dims.x, int( gridIndex / sizeXY ) };
    const float3 point{ float( voxel.x ), float( voxel.y ), float( voxel.z ) };
    const float3 transformedPoint = gridToMeshXf.isIdentity ? point : gridToMeshXf.transform( point );

    processPoint( transformedPoint, resVec[index], dipoles, tree, meshPoints, beta );
}

static constexpr float cQuietNan = std::numeric_limits<float>::quiet_NaN();

__global__ void findVoxelBlockStatesKernel( MeshGridPart part,
    const Dipole* __restrict__ dipoles, const MeshTree3 tree, const float3* __restrict__ meshPoints,
    bool closedMesh, VoxelBlockState* states, DistanceToMeshOptions options, float minDist, float maxDist ) // pass options by value to avoid reference on CPU memory
{
    const size_t block = size_t( blockIdx.x ) * blockDim.x + threadIdx.x;
    if ( block >= part.numBlocks() )
        return;

    const auto begin = part.blockBegin( block );
    constexpr float cHalf = 0.5f * ( cVoxelBlockSize - 1 );
    const float3 gridCenter{ begin.x + cHalf, begin.y + cHalf, begin.z + cHalf };
    const float3 center = part.gridToMeshXf.isIdentity ? gridCenter : part.gridToMeshXf.transform( gridCenter );
    const float radius = part.blockRadius;

    const float farSq = fminf( ( maxDist + radius ) * ( maxDist + radius ), FLT_MAX );
    float tooCloseSq = 0, tooFarSq = farSq;
    if ( options.nullOutsideMinMax || part.onlyIsoSurface )
    {
        const float tooClose = fmaxf( minDist - radius, 0.0f );
        tooCloseSq = tooClose * tooClose;
    }
    // the exact distance is not necessary in far blocks, and its search is very slow if many triangles are equidistant (e.g. in the center of a sphere)
    if ( !options.nullOutsideMinMax && !closedMesh )
    {
        // too small lower bound of the distance does not allow processBall to find the sign near an open mesh
        constexpr float cMinSearchRadii = 4;
        tooFarSq = fmaxf( farSq, cMinSearchRadii * cMinSearchRadii * radius * radius );
    }
    const float distSq = calcDistanceSq( center, tree, meshPoints, tooFarSq, tooCloseSq );
    // if tooCloseSq is reached, then the search stops before the closest point is found
    if ( options.nullOutsideMinMax && ( ( tooCloseSq > 0 && distSq <= tooCloseSq ) || distSq >= tooFarSq ) )
    {
        states[block] = VoxelBlockState::Skip;
        return;
    }
    if ( part.onlyIsoSurface && tooCloseSq > 0 && distSq <= tooCloseSq )
    {
        states[block] = VoxelBlockState::TooClose;
        return;
    }

    const float dist = sqrt( distSq ); // or its lower bound if the search was stopped by tooFarSq
    // returns the sign of all points in the ball or VoxelBlockState::Compute if they can be different;
    // the winding number of a closed mesh is the same in all points of a ball without triangles, so its value in the center is enough
    const auto findSign = [&] ( float ballRadius )
    {
        if ( dist <= ( closedMesh ? 1 : 2 ) * ballRadius ) // closer to an open mesh the winding number usually changes too much
            return VoxelBlockState::Compute;
        const auto w = processBall( center, closedMesh ? 0.0f : ballRadius, dist, dipoles, tree, meshPoints, options.windingNumberBeta );
        if ( !w.isSameSide( options.windingNumberThreshold ) )
            return VoxelBlockState::Compute;
        return w.center > options.windingNumberThreshold ? VoxelBlockState::Inside : VoxelBlockState::Outside;
    };
    auto state = findSign( radius );
    if ( state != VoxelBlockState::Compute )
    {
        const bool inside = state == VoxelBlockState::Inside;
        const bool wrongSide = inside ? options.minDist > 0 : options.maxDist < 0; // all distances with this sign are out of range
        if ( options.nullOutsideMinMax && wrongSide )
            state = VoxelBlockState::Skip;
        else if ( !options.nullOutsideMinMax && ( distSq >= farSq
            // the voxels adjacent to the block are on the same side of the iso-surface as well: either they have the same sign,
            // or (always in a closed mesh) they are across the surface and not farther from it than one voxel
            || ( part.onlyIsoSurface && wrongSide && ( closedMesh || findSign( radius + part.maxVoxelSide ) == state ) ) ) )
            state = inside ? VoxelBlockState::FarInside : VoxelBlockState::FarOutside;
    }
    states[block] = state;
}

// the voxels of one block are computed by one group of threads: they are close to each other, so they visit almost the same nodes of the tree
constexpr int cVoxelsInBlock = cVoxelBlockSize * cVoxelBlockSize * cVoxelBlockSize;

__global__ void signedDistanceKernel( MeshGridPart part,
    const Dipole* __restrict__ dipoles, const MeshTree3 tree, const float3* __restrict__ meshPoints,
    const VoxelBlockState* __restrict__ states,
    float* resVec, DistanceToMeshOptions options, float minDistSq, float maxDistSq ) // pass options by value to avoid reference on CPU memory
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
    const auto state = states[block];
    switch ( state )
    {
    case VoxelBlockState::Skip:
        resVec[index] = cQuietNan;
        return;
    case VoxelBlockState::TooClose:
        resVec[index] = std::sqrt( minDistSq );
        return;
    case VoxelBlockState::FarOutside:
        resVec[index] = std::sqrt( maxDistSq );
        return;
    case VoxelBlockState::FarInside:
        resVec[index] = -std::sqrt( maxDistSq );
        return;
    default:
        break;
    }

    const float3 point{ float( voxel.x ), float( voxel.y ), float( voxel.z ) };
    const float3 transformedPoint = part.gridToMeshXf.isIdentity ? point : part.gridToMeshXf.transform( point );

    float resSq = calcDistanceSq( transformedPoint, tree, meshPoints, maxDistSq, minDistSq );
    if ( options.nullOutsideMinMax && ( resSq < minDistSq || resSq >= maxDistSq ) ) // note that resSq == minDistSq (e.g. == 0) is a valid situation
    {
        resVec[index] = cQuietNan;
        return;
    }

    if ( part.onlyIsoSurface && state == VoxelBlockState::Compute && resSq <= minDistSq )
    {
        resVec[index] = std::sqrt( minDistSq ); // all adjacent voxels are also on the same side of the iso-surface independently of the signs
        return;
    }

    bool inside = state == VoxelBlockState::Inside;
    if ( state == VoxelBlockState::Compute )
    {
        float fwn{ 0 };
        processPoint( transformedPoint, fwn, dipoles, tree, meshPoints, options.windingNumberBeta );
        inside = fwn > options.windingNumberThreshold;
    }
    float res = sqrt( resSq );
    if ( inside )
        res = -res;
    if ( options.nullOutsideMinMax && ( res < options.minDist || res > options.maxDist ) )
        res = cQuietNan; // the distance has the other sign
    resVec[index] = res;
}

void fastWindingNumberFromVector( const float3* points,
                                FastWindingNumberData data,
                                float* resVec, float beta, int skipFace, size_t size )
{
    int numBlocks = int( ( size + maxThreadsPerBlock - 1 ) / maxThreadsPerBlock );
    fastWindingNumberFromVectorKernel<<< numBlocks, maxThreadsPerBlock >>>( points, data.dipoles, data.tree, data.meshPoints, data.faces, resVec, beta, skipFace, size );
}

void fastWindingNumberFromMesh( FastWindingNumberData data,
                                        float* resVec, float beta, size_t chunkSize, size_t chunkOffset )
{
    int numBlocks = int( ( chunkSize + maxThreadsPerBlock - 1 ) / maxThreadsPerBlock );
    fastWindingNumberFromMeshKernel<<< numBlocks, maxThreadsPerBlock >>>( data.dipoles, data.tree, data.meshPoints, data.faces, resVec, beta, chunkSize, chunkOffset );
}

void fastWindingNumberFromGrid( int3 dims, Matrix4 gridToMeshXf,
                                        FastWindingNumberData data,
                                        float* resVec, float beta, size_t chunkSize, size_t chunkOffset )
{
    int numBlocks = int( ( chunkSize + maxThreadsPerBlock - 1 ) / maxThreadsPerBlock );
    fastWindingNumberFromGridKernel<<< numBlocks, maxThreadsPerBlock >>>( dims, gridToMeshXf, data.dipoles, data.tree, data.meshPoints, data.faces, resVec, beta, chunkSize, chunkOffset );
}

void findVoxelBlockStates( const MeshGridPart& part, FastWindingNumberData data, VoxelBlockState* states, const DistanceToMeshOptions& options )
{
    const int numGroups = int( ( part.numBlocks() + maxThreadsPerBlock - 1 ) / maxThreadsPerBlock );
    findVoxelBlockStatesKernel<<< numGroups, maxThreadsPerBlock >>>( part, data.dipoles, data.tree, data.meshPoints, data.closedMesh, states,
        options, std::sqrt( options.minDistSq() ), std::sqrt( options.maxDistSq() ) );
}

void signedDistance( const MeshGridPart& part, FastWindingNumberData data, const VoxelBlockState* states,
    float* resVec, const DistanceToMeshOptions& options )
{
    signedDistanceKernel<<< int( part.numBlocks() ), cVoxelsInBlock >>>( part, data.dipoles, data.tree, data.meshPoints, states,
        resVec, options, options.minDistSq(), options.maxDistSq() );
}

} //namespace Cuda

} //namespace MR
