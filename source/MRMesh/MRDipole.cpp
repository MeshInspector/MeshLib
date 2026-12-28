#include "MRDipole.h"
#include "MRAABBTree.h"
#include "MRAtan2.h"
#include "MRInplaceStack.h"
#include "MRMesh.h"
#include "MRParallelFor.h"
#include "MRTimer.h"

namespace MR
{

static float distToFarthestCornerSq( const Box3f & box, const Vector3f & pos )
{
    float res = 0;
    for ( int i = 0; i < 3; ++i )
    {
        const auto toMinSq = sqr( pos[i] - box.min[i] );
        const auto toMaxSq = sqr( pos[i] - box.max[i] );
        res += std::max( toMinSq, toMaxSq );
    }
    return res;
}

void calcDipoles( Dipoles& dipoles, const AABBTree& tree, const Mesh& mesh )
{
    MR_TIMER;
    dipoles.resize( tree.numNodes() );
    if ( tree.empty() )
        return;
    const auto & simdNodes = tree.simdNodes();
    const auto & leafTris = tree.leafTris();
    const int numInternal = (int)simdNodes.size();

    // the leaves from their triangles
    ParallelFor( size_t( 0 ), size_t( tree.numLeaves() ), [&]( size_t l )
    {
        Dipole d;
        for ( int t = int( l ) * AABBTree::MaxLeafTris, end = t + AABBTree::MaxLeafTris; t < end && leafTris[t].face; ++t )
        {
            const auto & lt = leafTris[t];
            const auto & a = mesh.points[lt.verts[0]];
            const auto & b = mesh.points[lt.verts[1]];
            const auto & c = mesh.points[lt.verts[2]];
            const auto da = 0.5f * cross( b - a, c - a );
            const auto area = da.length();
            d.pos += area * ( a + b + c ) / 3.0f; // ( area * pos ) for now
            d.area += area;
            d.dirArea += da;
        }
        dipoles[NodeId( numInternal + int( l ) )] = d;
    } );

    // the internal nodes from the last: children follow their parent
    for ( int n = numInternal - 1; n >= 0; --n )
    {
        const auto & sn = simdNodes[n];
        Dipole d;
        for ( int c = 0; c < AABBTree::MaxChildren && sn.child[c]; ++c )
        {
            const auto & dc = dipoles[tree.nodeId( sn.child[c] )];
            d.pos += dc.pos;
            d.area += dc.area;
            d.dirArea += dc.dirArea;
        }
        dipoles[NodeId( n )] = d;
    }

    // center of mass and the distance to the farthest corner for all nodes
    const auto boxes = tree.getNodeBoxes();
    ParallelFor( dipoles, [&]( NodeId i )
    {
        auto & d = dipoles[i];
        if ( d.area > 0 )
            d.pos /= d.area;
        d.rr = distToFarthestCornerSq( boxes[i], d.pos );
    } );
}

Dipoles calcDipoles( const AABBTree& tree, const Mesh& mesh )
{
    Dipoles dipoles;
    calcDipoles( dipoles, tree, mesh );
    return dipoles;
}

/// see (6) in https://users.cs.utah.edu/~ladislav/jacobson13robust/jacobson13robust.pdf
static float triangleSolidAngle( const Vector3f & p, const Triangle3f & tri )
{
    Matrix3f m;
    m.x = tri[0] - p;
    m.y = tri[1] - p;
    m.z = tri[2] - p;
    auto x = m.x.length();
    auto y = m.y.length();
    auto z = m.z.length();
    auto den = x * y * z + dot( m.x, m.y ) * z + dot( m.y, m.z ) * x + dot( m.z, m.x ) * y;
    return 2 * MR::atan2( m.det(), den );
}

float calcFastWindingNumber( const Dipoles& dipoles, const AABBTree& tree, const Mesh& mesh,
    const Vector3f & q, float beta, FaceId skipFace )
{
    if ( tree.empty() )
        return 0;
    if ( dipoles.empty() )
    {
        assert( false );
        return 0;
    }
    assert( dipoles.size() == tree.numNodes() );

    const float betaSq = sqr( beta );
    const auto & simdNodes = tree.simdNodes();
    const auto & leafTris = tree.leafTris();
    // every level adds at most MaxChildren - 1 nodes, and the tree has at most MaxDepth levels
    // only the nodes with not good enough approximation by their dipoles get in the stack
    InplaceStack<int, 64> subtasks;

    float res = 0;
    if ( !dipoles[NodeId( 0 )].addIfGoodApprox( q, betaSq, res ) )
        subtasks.push( tree.rootRef() );
    while ( !subtasks.empty() )
    {
        const int r = subtasks.top();
        subtasks.pop();
        if ( r >= 0 )
        {
            const auto & sn = simdNodes[r];
            for ( int c = AABBTree::MaxChildren - 1; c >= 0; --c )
                if ( sn.child[c] && !dipoles[tree.nodeId( sn.child[c] )].addIfGoodApprox( q, betaSq, res ) )
                    subtasks.push( sn.child[c] );
            continue;
        }
        for ( int t = ~r * AABBTree::MaxLeafTris, end = t + AABBTree::MaxLeafTris; t < end && leafTris[t].face; ++t )
        {
            const auto & lt = leafTris[t];
            if ( lt.face != skipFace )
                res += triangleSolidAngle( q, { mesh.points[lt.verts[0]], mesh.points[lt.verts[1]], mesh.points[lt.verts[2]] } );
        }
    }
    constexpr float INV_4PI = 1.0f / ( 4 * PI_F );
    return INV_4PI * res;
}

/// the gradient of \ref triangleSolidAngle relative to p, as the sum of the integrals over triangle's edges
static Vector3f triangleSolidAngleGradient( const Vector3f & p, const Triangle3f & tri )
{
    Vector3f res;
    for ( int i = 0; i < 3; ++i )
    {
        const auto a = tri[i] - p;
        const auto b = tri[( i + 1 ) % 3] - p;
        const auto la = a.length();
        const auto lb = b.length();
        const auto den = la * lb * ( la * lb + dot( a, b ) );
        if ( den > 0 )
            res += ( la + lb ) / den * cross( a, b );
    }
    return res;
}

WindingNumberInBall calcFastWindingNumberInBall( const Dipoles& dipoles, const AABBTree& tree, const Mesh& mesh,
    const Vector3f & q, float radius, float distToMesh, float beta )
{
    assert( radius < distToMesh );
    if ( tree.empty() )
        return {};
    assert( dipoles.size() == tree.numNodes() );

    const float approxError = 0.1f * std::max( 1.0f, sqr( 2 / beta ) ); // selected for beta = 2, see the limitation in the header
    if ( radius <= 0 )
        return { .center = calcFastWindingNumber( dipoles, tree, mesh, q, beta, {} ), .maxDiff = 0, .approxError = approxError };

    // the change of the solid angle of a mesh part with the shift on t <= radius from q is dot( gradient( q ), t ) plus the remainder,
    // and the second derivative of the solid angle of a small triangle in any direction is at most 6 * area / r^4 at the distance r from it;
    // the integration of that gives the remainder per unit of area:
    const auto remainder = [radius]( float r )
    {
        return 1 / sqr( r - radius ) - 1 / sqr( r ) - 2 * radius / ( r * r * r );
    };
    // the integration over infinite plane at distToMesh from q, which has not smaller remainder than any triangle
    const auto x = radius / distToMesh;
    const auto maxTriRemainder = 2 * PI_F * ( x / ( 1 - x ) - std::log( 1 - x ) - 2 * x );

    const float betaSq = sqr( beta );
    const auto & simdNodes = tree.simdNodes();
    const auto & leafTris = tree.leafTris();
    float sum = 0;       // of solid angles
    Vector3f sumGrad;    // of their gradients
    float sumRem = 0;    // of their remainders

    InplaceStack<int, 64> subtasks;
    subtasks.push( tree.rootRef() );
    while ( !subtasks.empty() )
    {
        const int ref = subtasks.top();
        subtasks.pop();
        const auto & d = dipoles[tree.nodeId( ref )];
        const auto dp = d.pos - q;
        const auto dd = dp.lengthSq();
        const bool goodApprox = dd > betaSq * d.rr;
        if ( ref >= 0 && !goodApprox )
        {
            const auto & sn = simdNodes[ref];
            for ( int c = AABBTree::MaxChildren - 1; c >= 0; --c )
                if ( sn.child[c] )
                    subtasks.push( sn.child[c] );
            continue;
        }

        const auto dist = std::sqrt( dd );
        // all distances to the mass are in [minR, maxR], and their average is not less than the distance to the center of mass d.pos;
        // the remainder is a convex decreasing function of the distance, so its average is maximal if the mass is only in
        // the closest and in the farthest possible points, and the average distance is the least possible
        const auto r = std::sqrt( d.rr );
        const auto minR = std::max( distToMesh, dist - r );
        const auto maxR = std::max( minR, dist + r );
        const auto farPart = maxR > minR ? std::max( dist - minR, 0.0f ) / ( maxR - minR ) : 0.0f;
        auto rem = d.area * ( ( 1 - farPart ) * remainder( minR ) + farPart * remainder( maxR ) );
        if ( goodApprox )
        {
            const auto rd3 = 1 / ( dist * dd );
            const auto dpa = dot( dp, d.dirArea );
            sum += dpa * rd3;
            sumGrad += rd3 * ( 3 * dpa / dd * dp - d.dirArea );
        }
        else
        {
            int numTris = 0;
            for ( int t = ~ref * AABBTree::MaxLeafTris, end = t + AABBTree::MaxLeafTris; t < end && leafTris[t].face; ++t, ++numTris )
            {
                const auto & lt = leafTris[t];
                const Triangle3f tri{ mesh.points[lt.verts[0]], mesh.points[lt.verts[1]], mesh.points[lt.verts[2]] };
                sum += triangleSolidAngle( q, tri );
                sumGrad += triangleSolidAngleGradient( q, tri );
            }
            rem = std::min( rem, numTris * maxTriRemainder );
        }
        sumRem += rem;
    }

    constexpr float INV_4PI = 1.0f / ( 4 * PI_F );
    return
    {
        .center = INV_4PI * sum,
        .maxDiff = INV_4PI * ( sumGrad.length() * radius + sumRem ),
        .approxError = approxError
    };
}

} //namespace MR
