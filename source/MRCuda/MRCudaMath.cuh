#pragma once

#include "exports.h"
#include "MRCuda.cuh"
#include "MRCudaFloat.cuh"
#include "MRCudaInplaceStack.cuh"

#include <cfloat>
#include <cstdint>

namespace MR
{
namespace Cuda
{

// struct simular to MR::Box2 with minimal needed functions
struct Box2
{
    float2 min;
    float2 max;

    __device__ float2 getBoxClosestPointTo( const float2& pt ) const
    {
        return { clamp( pt.x, min.x, max.x ), clamp( pt.y, min.y, max.y ) };
    }
};

// struct simular to MR::Box3 with minimal needed functions
struct Box3
{
    float3 min;
    float3 max;

    __device__ bool valid() const
    {
        return min.x <= max.x && min.y <= max.y && min.z <= max.z;
    }

    __device__ float3 getBoxClosestPointTo( const float3& pt ) const
    {
        return { clamp( pt.x, min.x, max.x ), clamp( pt.y, min.y, max.y ), clamp( pt.z, min.z, max.z ) };
    }

    __device__ void include( const float3& pt )
    {
        if ( pt.x < min.x ) min.x = pt.x;
        if ( pt.x > max.x ) max.x = pt.x;
        if ( pt.y < min.y ) min.y = pt.y;
        if ( pt.y > max.y ) max.y = pt.y;
        if ( pt.z < min.z ) min.z = pt.z;
        if ( pt.z > max.z ) max.z = pt.z;
    }

    __device__ Box3 intersection( const Box3& b ) const
    {
        Box3 res;
        res.min.x = fmax( min.x, b.min.x );
        res.min.y = fmax( min.y, b.min.y );
        res.min.z = fmax( min.z, b.min.z );
        res.max.x = fmin( max.x, b.max.x );
        res.max.y = fmin( max.y, b.max.y );
        res.max.z = fmin( max.z, b.max.z );
        return res;
    }

    __device__ float3 operator[]( const int i ) const
    {
        assert( i == 0 || i == 1 );
        return ( i == 0 ) ? min : max;
    }
};

struct IntersectionPrecomputes
{
    float3 dir;
    float3 invDir;
    int maxDimIdxZ = 2;
    int idxX = 0;
    int idxY = 1;
    int3 sign;
    float Sx, Sy, Sz;
};

// the same as AABBTreeNode<LineTreeTraits<Vector2f>>: each child is either another node (non-negative) or a leaf (encoded as ~leafIndex)
struct Node2
{
    Box2 box;
    int l, r;
};

// the same as AABBTreeNode of the trees of 3D polylines: each child is either another node (non-negative) or a leaf (encoded as ~leafIndex)
struct TreeNode3
{
    Box3 box;
    int l, r;
};

// the same as BoxedLeaf<LineTreeTraits<Vector2f>>: the box is stored by floats, because float2 would align it by 8 bytes
struct LineLeaf2
{
    int line;
    float minX, minY, maxX, maxY;

    __device__ Box2 box() const
    {
        return { { minX, minY }, { maxX, maxY } };
    }
};

// the same as BoxedLeaf<LineTreeTraits<Vector3f>>
struct LineLeaf3
{
    int line;
    Box3 box;
};

struct FaceToThreeVerts
{
    int verts[3];
};

// GPU analog of AABBTreeSimdNode: an internal node of the mesh's AABBTree or of AABBTreePoints with the boxes of its (up to 4) children in SoA order;
// aligned as on CPU, so a copy of a node to registers is loaded by 16-byte loads
struct alignas( 16 ) SimdNode3
{
    float box[6][4]; ///< [0..2][i] - min x, y, z of the box of child i, [3..5][i] - its max x, y, z
    int child[4]; ///< child i: the index of an internal node if > 0, ~(the index of a leaf) if < 0, no child if 0

    __device__ Box3 childBox( int i ) const
    {
        Box3 res;
        res.min = make_float3( box[0][i], box[1][i], box[2][i] );
        res.max = make_float3( box[3][i], box[4][i], box[5][i] );
        return res;
    }
};

// struct similar to AABBTreeWideLeafTri: a triangle in a leaf of the mesh's AABBTree
struct LeafTri3
{
    int face;
    int verts[3];
};

/// the number of triangle slots in a leaf of the mesh's AABBTree
constexpr int cMaxLeafTris = 4;

// the mesh's AABBTree in its own layout (as in AABBTree::simdNodes() and AABBTree::leafTris())
struct MeshTree3
{
    const SimdNode3* nodes = nullptr; ///< the internal nodes, the root is the first one (if the tree has more than one leaf)
    const LeafTri3* leafTris = nullptr; ///< cMaxLeafTris slots per leaf, the unused slots have negative faces
    Box3 rootBox; ///< the box of the whole tree
    int rootRef = 0; ///< the reference to the root as in SimdNode3::child: 0, or ~0 if the tree has one leaf only
    int numInternal = 0; ///< the number of internal nodes: the id of a node (as in the dipoles) is its index if internal, otherwise numInternal + the index of the leaf

    __device__ int nodeId( int ref ) const
    {
        return ref >= 0 ? ref : numInternal + ~ref;
    }
    /// the triangle slots of a leaf
    __device__ const LeafTri3* leafSlots( int ref ) const
    {
        return leafTris + size_t( ~ref ) * cMaxLeafTris;
    }
};

// GPU analog of CPU PointOnFace struct
struct PointOnFace
{
    int faceId = -1;
    float3 point;
};

// GPU analog of CPU MeshTriPoint struct
struct MeshTriPoint
{
    int unused = -1; //always -1, but necessary to have the same size as MeshTriPoint in CPU
    float a;
    float b;
};

// GPU analog of CPU TriPointf struct
struct TriPoint
{
    float a;
    float b;
};

struct MeshIntersectionResult
{
    PointOnFace proj;
    TriPoint tp;
    float distanceAlongLine = 0;
};

struct TriIntersectResult
{
    // barycentric representation
    float a;
    float b;
    // distance from ray origin to p in dir length units
    float t = -FLT_MAX;
};

// GPU analog of CPU AffineXf3f
struct Matrix4
{
    float3 x = { 1.f, 0.f, 0.f };
    float3 y = { 0.f, 1.f, 0.f };
    float3 z = { 0.f, 0.f, 1.f };
    float3 b = { 0.f, 0.f, 0.f };
    bool isIdentity = true;
    /// application of the transformation to a point
    __device__ float3 transform( const float3& pt ) const
    {
        float3 res = { dot( x, pt ), dot( y, pt ), dot( z, pt ) };
        res = res + b;
        return res;
    }
    /// application of only the linear part of the transformation to a vector (without the shift)
    __device__ float3 transformVector( const float3& v ) const
    {
        return { dot( x, v ), dot( y, v ), dot( z, v ) };
    }
    /// application of the transformation to a box
    __device__ Box3 transform( const Box3& box ) const
    {
        const auto p = transform( float3{ box.min.x, box.min.y, box.min.z } );
        Box3 res{ p, p };
        res.include( transform( float3{ box.min.x, box.min.y, box.max.z } ) );
        res.include( transform( float3{ box.min.x, box.max.y, box.min.z } ) );
        res.include( transform( float3{ box.min.x, box.max.y, box.max.z } ) );
        res.include( transform( float3{ box.max.x, box.min.y, box.min.z } ) );
        res.include( transform( float3{ box.max.x, box.min.y, box.max.z } ) );
        res.include( transform( float3{ box.max.x, box.max.y, box.min.z } ) );
        res.include( transform( float3{ box.max.x, box.max.y, box.max.z } ) );
        return res;
    }
};

struct ClosestPointRes
{
    float2 bary;
    float3 proj;
};

// whether x is closer to p than y; more accurate for far p than the comparison of two squared distances
__device__ inline bool closer( const float3& x, const float3& y, const float3& p )
{
    return dot( x - y, ( x - p ) + ( y - p ) ) < 0;
}

// finds the point of a thin triangle closest to p in coordinates relative to vertex a (including the returned point):
// the rounding errors of a + ab * t would be too large for comparison of the points on the edges if p is far;
// first the closest point on the edges is found, which is accurate in any triangle, and then it is shifted inside the triangle if necessary;
// abNum = dot( ab, ap ), acNum = dot( ac, ap ), bcNum = dot( ac - ab, bp )
__device__ inline ClosestPointRes closestPointInThinTriangle( const float3& ap, const float3& ab, const float3& ac,
    float abNum, float acNum, float bcNum, float abSq, float acSq )
{
    // the position in [0,1] on the edge closest to p
    auto param = []( float num, float den )
    {
        return num <= 0 ? 0.f : num >= den ? 1.f : num / den;
    };
    const float3 bc = ac - ab;
    const float bcSq = lengthSq( bc );
    const float tab = param( abNum, abSq );
    const float tac = param( acNum, acSq );
    const float tbc = param( bcNum, bcSq );

    // the closest edge is ab, ac or bc; its point at t is the closest on the edges
    float3 proj = ab * tab;
    float t = tab;
    float3 edge = ab;
    float edgeSq = abSq;
    float foot = dot( ab, ac ); // the position of the projection of the opposite vertex on the edge, times edgeSq
    float3 normal = cross( ab, ac );
    bool isAb = true, isBc = false;
    const float3 onAc = ac * tac;
    if ( closer( onAc, proj, ap ) )
    {
        proj = onAc;
        t = tac;
        edge = ac;
        edgeSq = acSq;
        normal = normal * -1.f;
        isAb = false;
    }
    const float3 onBc = ab + bc * tbc;
    if ( closer( onBc, proj, ap ) )
    {
        proj = onBc;
        t = tbc;
        edge = bc;
        edgeSq = bcSq;
        foot = -dot( ab, bc );
        normal = cross( ab, bc ); // more accurate than cross( ab, ac ) if bc is short
        isAb = false;
        isBc = true;
    }

    float o = 0; // barycentric coordinate of the opposite vertex
    if ( t > 0 && t < 1 ) // otherwise a vertex is the closest point both on the edges and in the whole triangle
    {
        const float3 height = cross( normal, edge ); // directed inside the triangle
        const float shift = dot( height, ap - proj );
        if ( shift > 0 )
        {
            // do not leave the triangle even if the direction is wrong because of rounding errors
            float k = shift / lengthSq( height );
            if ( foot > 0 )
                k = fminf( k, t / foot );
            if ( edgeSq > foot )
                k = fminf( k, ( 1 - t ) / ( edgeSq - foot ) );
            proj = proj + height * k;
            t = fmaxf( t - foot * k, 0.f );
            o = edgeSq * k;
        }
    }
    if ( isBc )
        return { { fmaxf( 1 - t - o, 0.f ), t }, proj };
    return { isAb ? float2{ t, o } : float2{ o, t }, proj };
}

// GPU analog of CPU closestPointInTriangle, see the comments there
__device__ inline ClosestPointRes closestPointInTriangle( const float3& p, const float3& a, const float3& b, const float3& c )
{
    const float3 ab = b - a;
    const float3 ac = c - a;
    const float3 ap = p - a;

    const float d1 = dot( ab, ap );
    const float d2 = dot( ac, ap );
    if ( d1 <= 0 && d2 <= 0 )
        return { { 0, 0 }, a };

    const float3 bp = p - b;
    const float d3 = dot( ab, bp );
    const float d4 = dot( ac, bp );
    if ( d3 >= 0 && d4 <= d3 )
        return { { 1, 0 }, b };

    const float3 cp = p - c;
    const float d5 = dot( ab, cp );
    const float d6 = dot( ac, cp );
    if ( d6 >= 0 && d5 <= d6 )
        return { { 0, 1 }, c };

    const float vc = d1 * d4 - d3 * d2;
    const float vb = d5 * d2 - d1 * d6;
    const float va = d3 * d6 - d5 * d4;
    const float sum = va + vb + vc; // the squared doubled area of the triangle

    // in a thin triangle the rounding errors in va, vb, vc are too large relative to their values
    const float abSq = lengthSq( ab );
    const float acSq = lengthSq( ac );
    const float edgesSq = abSq + acSq;
    if ( sum <= 1e-3f * edgesSq * edgesSq )
    {
        ClosestPointRes res = closestPointInThinTriangle( ap, ab, ac, d1, d2, d4 - d3, abSq, acSq );
        res.proj = a + res.proj;
        return res;
    }

    if ( vc <= 0 && d1 >= 0 && d3 <= 0 )
    {
        const float v = d1 / ( d1 - d3 );
        return { { v, 0 }, a + ab * v };
    }

    if ( vb <= 0 && d6 <= 0 && d2 >= 0 )
    {
        const float v = d2 / ( d2 - d6 );
        return { { 0, v }, a + ac * v };
    }

    if ( va <= 0 )
    {
        if ( d4 < d3 )
            return { { 1, 0 }, b };

        if ( d5 < d6 )
            return { { 0, 1 }, c };

        const float v = ( d4 - d3 ) / ( ( d4 - d3 ) + ( d5 - d6 ) );
        return { { 1 - v, v }, b + ( c - b ) * v };
    }

    if ( vb <= 0 || vc <= 0 ) // floating-point rounding errors
    {
        ClosestPointRes res = closestPointInThinTriangle( ap, ab, ac, d1, d2, d4 - d3, abSq, acSq );
        res.proj = a + res.proj;
        return res;
    }

    const float denom = 1 / sum;
    const float v = vb * denom;
    const float w = vc * denom;
    return { { v, w }, a + ab * v + ac * w };
}

__device__ inline bool rayBoxIntersect( const Box3& box, const float3& rayOrigin, float& t0, float& t1, const IntersectionPrecomputes& prec )
{
    const int3& sign = prec.sign;

    // compare and update x-dimension with t0-t1
    t1 = min( ( box[sign.x].x - rayOrigin.x ) * prec.invDir.x, t1 );
    t0 = max( ( box[1 - sign.x].x - rayOrigin.x ) * prec.invDir.x, t0 );

    // compare and update y-dimension with t0-t1
    t1 = min( ( box[sign.y].y - rayOrigin.y ) * prec.invDir.y, t1 );
    t0 = max( ( box[1 - sign.y].y - rayOrigin.y ) * prec.invDir.y, t0 );

    // compare and update z-dimension with t0-t1
    t1 = min( ( box[sign.z].z - rayOrigin.z ) * prec.invDir.z, t1 );
    t0 = max( ( box[1 - sign.z].z - rayOrigin.z ) * prec.invDir.z, t0 );
    return t0 <= t1;
}

__device__ inline TriIntersectResult rayTriangleIntersect(const float* oriA, const float* oriB, const float* oriC, const IntersectionPrecomputes& prec)
{
    const float Sx = prec.Sx;
    const float Sy = prec.Sy;
    const float Sz = prec.Sz;

    const float Ax = oriA[prec.idxX] - Sx * oriA[prec.maxDimIdxZ];
    const float Ay = oriA[prec.idxY] - Sy * oriA[prec.maxDimIdxZ];
    const float Bx = oriB[prec.idxX] - Sx * oriB[prec.maxDimIdxZ];
    const float By = oriB[prec.idxY] - Sy * oriB[prec.maxDimIdxZ];
    const float Cx = oriC[prec.idxX] - Sx * oriC[prec.maxDimIdxZ];
    const float Cy = oriC[prec.idxY] - Sy * oriC[prec.maxDimIdxZ];

    // bound of rounding errors in U,V,W, e.g. due to fused multiply-add (FMA) (A*B-A*B) can be different from zero
    const float eps = FLT_EPSILON
        * max( fabsf( Ax ), fabsf( Bx ), fabsf( Cx ) )
        * max( fabsf( Ay ), fabsf( By ), fabsf( Cy ) );

    float U = Cx * By - Cy * Bx;
    float V = Ax * Cy - Ay * Cx;
    float W = Bx * Ay - By * Ax;
    TriIntersectResult res;
    const bool someNeg = U < -eps || V < -eps || W < -eps;
    const bool somePos = U > eps || V > eps || W > eps;
    if ( someNeg == somePos )
        return res; // U,V,W have clearly different signs (the ray misses the triangle), or all are within rounding errors (the triangle is degenerate in the projection)

    float det = U + V + W;
    if ( det == 0 )
        return res;

    const float Az = Sz * oriA[prec.maxDimIdxZ];
    const float Bz = Sz * oriB[prec.maxDimIdxZ];
    const float Cz = Sz * oriC[prec.maxDimIdxZ];
    const float t = U * Az + V * Bz + W * Cz;
    
    res.a = V / det;
    res.b = W / det;
    res.t = t / det;
    return res;
}

__device__ inline MeshIntersectionResult rayMeshIntersect( const MeshTree3& tree, const float3* meshPoints,
                                                           const float3& rayOrigin, float rayStart, float rayEnd, const IntersectionPrecomputes& prec, bool closestIntersect = true )
{
    MeshIntersectionResult res;

    float start = rayStart;
    float end = rayEnd;
    if ( !rayBoxIntersect( tree.rootBox, rayOrigin, start, end, prec ) )
        return res;

    struct SubTask
    {
        int n;
        float rayStart;
    };

    // every level adds at most 3 tasks, and the tree of 2^31 triangles has 16 levels
    InplaceStack<SubTask, 64> subtasks;
    float baryA = 0;
    float baryB = 0;

    // the node to visit next is not pushed in the stack
    SubTask s{ tree.rootRef, rayStart };
    while ( true )
    {
        if ( s.rayStart < rayEnd )
        {
            if ( s.n >= 0 )
            {
                const auto& node = tree.nodes[s.n];
                // the children crossed by the ray ordered by the entry, the farthest first
                SubTask ch[4];
                int numCh = 0;
                for ( int c = 0; c < 4 && node.child[c]; ++c )
                {
                    const int n = node.child[c];
                    float cStart = rayStart, cEnd = rayEnd;
                    if ( !rayBoxIntersect( node.childBox( c ), rayOrigin, cStart, cEnd, prec ) )
                        continue;
                    int k = numCh++;
                    for ( ; k > 0 && ch[k - 1].rayStart < cStart; --k )
                        ch[k] = ch[k - 1];
                    ch[k] = { n, cStart };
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
                bool stop = false;
                const auto* lts = tree.leafSlots( s.n );
                for ( int i = 0; i < cMaxLeafTris && lts[i].face >= 0; ++i )
                {
                    const auto& lt = lts[i];
                    float3 a = meshPoints[lt.verts[0]] - rayOrigin;
                    float3 b = meshPoints[lt.verts[1]] - rayOrigin;
                    float3 c = meshPoints[lt.verts[2]] - rayOrigin;

                    const auto tri = rayTriangleIntersect( ( float* ) (&a), ( float* ) (&b), ( float* ) (&c), prec );
                    if ( !( tri.t < rayEnd && tri.t > rayStart ) )
                        continue;
                    res.distanceAlongLine = tri.t;
                    res.proj.faceId = lt.face;
                    baryA = tri.a;
                    baryB = tri.b;
                    if ( tri.t == 0 )
                    {
                        rayStart = rayEnd = 0;
                        stop = true; // intersection exactly at ray origin
                        break;
                    }
                    if ( tri.t < 0 )
                    {
                        assert( rayStart < 0 );
                        rayStart = tri.t;
                        rayEnd = min( rayEnd, -tri.t );
                    }
                    else
                    {
                        assert( rayEnd > 0 );
                        rayEnd = tri.t;
                        rayStart = max( rayStart, -tri.t );
                    }
                    if ( !closestIntersect )
                        break;
                }
                if ( stop || ( !closestIntersect && res.proj.faceId >= 0 ) )
                    break;
            }
        }
        if ( subtasks.empty() )
            break;
        s = subtasks.top();
        subtasks.pop();
    }
    if ( res.proj.faceId < 0 )
        return res;

    res.proj.point.x = rayOrigin.x + res.distanceAlongLine * prec.dir.x;
    res.proj.point.y = rayOrigin.y + res.distanceAlongLine * prec.dir.y;
    res.proj.point.z = rayOrigin.z + res.distanceAlongLine * prec.dir.z;

    res.tp.a = baryA;
    res.tp.b = baryB;

    return res;
}

__device__ inline bool testBit( const uint64_t* bitSet, const size_t bitNumber )
{
    return bool( ( bitSet[bitNumber / 64] >> ( bitNumber % 64 ) ) & 1 );
}

__device__ inline void setBit( uint64_t* bitSet, const size_t bitNumber )
{
    bitSet[bitNumber / 64] += ( 1ull << ( bitNumber % 64 ) );
}

template <typename T>
__device__ inline auto sqr( T x ) -> decltype( x * x )
{
    return x * x;
}

template <typename T>
__device__ inline int sgn( T x )
{
    return x > 0 ? 1 : ( x < 0 ? -1 : 0 );
}

}
}