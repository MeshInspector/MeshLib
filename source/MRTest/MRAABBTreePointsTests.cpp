#include <MRMesh/MRAABBTreePoints.h>
#include <MRMesh/MRAffineXf3.h>
#include <MRMesh/MRBall.h>
#include <MRMesh/MRBitSet.h>
#include <MRMesh/MRDirMax.h>
#include <MRMesh/MRFewSmallest.h>
#include <MRMesh/MRMakeSphereMesh.h>
#include <MRMesh/MRMatrix3.h>
#include <MRMesh/MRMesh.h>
#include <MRMesh/MRMeshToPointCloud.h>
#include <MRMesh/MRPointCloud.h>
#include <MRMesh/MRPointsInBall.h>
#include <MRMesh/MRPointsInBox.h>
#include <MRMesh/MRPointsProject.h>
#include <MRMesh/MRVector.h>
#include <gtest/gtest.h>
#include <tbb/global_control.h>
#include <algorithm>
#include <limits>
#include <random>
#include <vector>

namespace MR
{

TEST( MRMesh, AABBTreePoints )
{
    PointCloud spherePC = meshToPointCloud( makeUVSphere( 1, 8, 8 ) );
    AABBTreePoints tree( spherePC );
    EXPECT_EQ( tree.orderedPoints().size(), spherePC.validPoints.count() );

    Box3f box;
    for ( auto v : spherePC.validPoints )
        box.include( spherePC.points[v] );

    EXPECT_EQ( tree.getBoundingBox(), box );
    ASSERT_FALSE( tree.simdNodes().empty() );
    EXPECT_EQ( tree.rootRef(), 0 );
    EXPECT_NE( tree.simdNodes()[0].child[1], 0 );

    EXPECT_FALSE( tree.empty() );
    auto m = std::move( tree );
    EXPECT_FALSE( m.empty() );
}

TEST( MRMesh, AABBTreePointsFromMesh )
{
    Mesh sphere = makeUVSphere( 1, 8, 8 );
    AABBTreePoints tree( sphere );
    EXPECT_EQ( tree.orderedPoints().size(), sphere.topology.numValidVerts() );

    Box3f box;
    for ( auto v : sphere.topology.getValidVerts() )
        box.include( sphere.points[v] );

    EXPECT_EQ( tree.getBoundingBox(), box );
    ASSERT_FALSE( tree.simdNodes().empty() );
    EXPECT_NE( tree.simdNodes()[0].child[1], 0 );
}

namespace
{

/// checks that every leaf is referenced once, the children follow their parent, and every child box is exactly the box of its points
void checkTreeStructure( const AABBTreePoints & tree, const VertCoords & points, const VertBitSet * valid )
{
    const auto & op = tree.orderedPoints();
    ASSERT_EQ( op.size(), valid ? valid->count() : points.size() );
    VertBitSet seen( points.size() );
    int numWrong = 0;
    for ( const auto & p : op )
        numWrong += seen.test_set( p.id ) || p.coord != points[p.id];
    EXPECT_EQ( numWrong, 0 );
    if ( op.empty() )
        return;

    // the box of all points in the subtree of the node with given reference
    std::vector<int> leafRefs( tree.numLeaves(), 0 );
    auto subtreeBox = [&] ( int ref, int depth, auto && self ) -> Box3f
    {
        EXPECT_LE( depth, AABBTreePoints::MaxDepth );
        Box3f res;
        if ( ref < 0 )
        {
            ++leafRefs[~ref];
            const auto [first, last] = tree.leafPointRange( ~ref );
            EXPECT_TRUE( last - first == AABBTreePoints::MaxNumPointsInLeaf || last == int( op.size() ) );
            for ( int i = first; i < last; ++i )
                res.include( op[i].coord );
            return res;
        }
        const auto & node = tree.simdNodes()[ref];
        EXPECT_NE( node.child[0], 0 );
        EXPECT_NE( node.child[1], 0 );
        for ( int i = 0; i < AABBTreePoints::MaxChildren; ++i )
        {
            if ( !node.child[i] )
            {
                EXPECT_FALSE( node.get( i ).valid() );
                continue;
            }
            EXPECT_TRUE( node.child[i] < 0 || node.child[i] > ref );
            const auto b = self( node.child[i], depth + 1, self );
            EXPECT_EQ( node.get( i ), b );
            res.include( b );
        }
        return res;
    };
    EXPECT_EQ( subtreeBox( tree.rootRef(), 0, subtreeBox ), tree.getBoundingBox() );
    for ( int c : leafRefs )
        EXPECT_EQ( c, 1 );
}

/// checks that the points [first, first + n) of a binary node are split by the largest dimension of their box, and the points of each leaf are in the order of ids;
/// returns the box
Box3f checkSplits( const AABBTreePoints & tree, int first, int n )
{
    constexpr int cLeaf = AABBTreePoints::MaxNumPointsInLeaf;
    Box3f box;
    if ( n <= cLeaf )
    {
        const auto * p = tree.orderedPoints().data() + first;
        EXPECT_TRUE( std::is_sorted( p, p + n, []( const auto & a, const auto & b ) { return a.id < b.id; } ) );
        for ( int i = 0; i < n; ++i )
            box.include( p[i].coord );
        return box;
    }
    const int a = ( n / 2 + cLeaf - 1 ) / cLeaf * cLeaf;
    const auto box0 = checkSplits( tree, first, a );
    const auto box1 = checkSplits( tree, first + a, n - a );
    box.include( box0 );
    box.include( box1 );
    const int splitDim = findSortedBoxDims( box )[2];
    EXPECT_LE( box0.max[splitDim], box1.min[splitDim] );
    return box;
}

VertCoords randomPoints( int n, unsigned seed )
{
    std::mt19937 rng( seed );
    std::uniform_real_distribution<float> u( -1, 1 );
    VertCoords res;
    res.resize( n );
    for ( auto & p : res )
        p = { u( rng ), u( rng ), u( rng ) };
    return res;
}

} // anonymous namespace

TEST( MRMesh, AABBTreePointsStructure )
{
    for ( int n : { 1, 15, 16, 17, 32, 33, 48, 63, 64, 65, 100, 257, 1000, 4097, 12345, 65536, 70000, 300000 } )
    {
        const auto points = randomPoints( n, n );
        const AABBTreePoints tree( points );
        checkTreeStructure( tree, points, nullptr );
        checkSplits( tree, 0, n );

        VertBitSet valid( n );
        for ( int i = 0; i < n; i += 3 )
            valid.set( VertId( i ) );
        checkTreeStructure( AABBTreePoints( points, &valid ), points, &valid );
    }

    // long ranges of ids without valid points, and a set shorter than the points
    const auto points = randomPoints( 300000, 1 );
    VertBitSet valid( 200100 );
    EXPECT_TRUE( AABBTreePoints( points, &valid ).empty() );
    valid.set( 10_v, 20, true );
    valid.set( 200000_v, 100, true );
    checkTreeStructure( AABBTreePoints( points, &valid ), points, &valid );

    const VertCoords none;
    AABBTreePoints empty( none );
    EXPECT_TRUE( empty.empty() );
    EXPECT_FALSE( empty.getBoundingBox().valid() );
}

TEST( MRMesh, AABBTreePointsSkippedIds )
{
    // many equal coordinates, so the tree depends on the order of points before the splits
    const int n = 150000;
    std::mt19937 rng( 1 );
    VertCoords dense( n ), sparse( 3 * n );
    VertBitSet valid( 3 * n );
    for ( int i = 0; i < n; ++i )
    {
        dense[VertId( i )] = { float( rng() % 32 ), float( rng() % 32 ), float( rng() % 32 ) };
        sparse[VertId( 3 * i )] = dense[VertId( i )];
        valid.set( VertId( 3 * i ) );
    }

    const AABBTreePoints denseTree( dense ), sparseTree( sparse, &valid );
    checkTreeStructure( sparseTree, sparse, &valid );
    ASSERT_EQ( denseTree.orderedPoints().size(), dense.size() );
    int numDifferent = 0;
    for ( int i = 0; i < n; ++i )
        numDifferent += sparseTree.orderedPoints()[i].id != VertId( 3 * denseTree.orderedPoints()[i].id );
    EXPECT_EQ( numDifferent, 0 );
}

// a cloud with enough points to sort them by grid cells first, with many equal coordinates and one far point;
// with this number of points, the nodes split by cells have both halves that are split again and halves that are not
TEST( MRMesh, AABBTreePointsManyPoints )
{
    auto points = randomPoints( 2169500, 1 );
    for ( auto & p : points )
        p = Vector3f( Vector3i( 100.0f * p.normalized() ) );
    points.back() = Vector3f::diagonal( 1e6f );
    VertBitSet valid( points.size(), true );
    for ( auto v = 0_v; v < points.size(); v += 30 )
        valid.reset( v );
    const AABBTreePoints tree( points, &valid );
    checkTreeStructure( tree, points, &valid );
    checkSplits( tree, 0, int( tree.orderedPoints().size() ) );

    {
        tbb::global_control singleThread( tbb::global_control::max_allowed_parallelism, 1 );
        const AABBTreePoints oneThread( points, &valid );
        EXPECT_TRUE( std::equal( tree.orderedPoints().begin(), tree.orderedPoints().end(), oneThread.orderedPoints().begin(), oneThread.orderedPoints().end(),
            []( const auto & a, const auto & b ) { return a.id == b.id; } ) );
    }

    // no grid is made with NaN in one point, and then in one coordinate of all points
    points[100_v].x = std::numeric_limits<float>::quiet_NaN();
    EXPECT_EQ( AABBTreePoints( points, &valid ).orderedPoints().size(), tree.orderedPoints().size() );
    for ( auto & p : points )
        p.x = std::numeric_limits<float>::quiet_NaN();
    EXPECT_EQ( AABBTreePoints( points, &valid ).orderedPoints().size(), tree.orderedPoints().size() );
}

TEST( MRMesh, AABBTreePointsRefit )
{
    for ( int n : { 10, 100, 5000 } )
    {
        auto points = randomPoints( n, 7 );
        AABBTreePoints tree( points );
        // move a part of the points
        VertBitSet changed( n );
        for ( int i = 0; i < n; i += 7 )
        {
            changed.set( VertId( i ) );
            points[VertId( i )] = 3.0f * points[VertId( i )] + Vector3f( 1, 0, 0 );
        }
        tree.refit( points, &changed );
        checkTreeStructure( tree, points, nullptr );
        // move all points
        for ( auto & p : points )
            p *= 0.5f;
        tree.refit( points, nullptr );
        checkTreeStructure( tree, points, nullptr );
    }
}

/// the searches in the tree find the same as brute force
TEST( MRMesh, AABBTreePointsSearches )
{
    PointCloud pc;
    pc.points = randomPoints( 3000, 1 );
    pc.validPoints.resize( pc.points.size(), true );
    for ( int i = 0; i < 3000; i += 5 )
        pc.validPoints.reset( VertId( i ) );
    const auto & tree = pc.getAABBTree();

    VertBitSet region( pc.points.size() );
    for ( int i = 0; i < 3000; i += 2 )
        region.set( VertId( i ) );
    const AffineXf3f xf( Matrix3f::rotation( Vector3f( 1, 2, 3 ).normalized(), 0.7f ), Vector3f( 0.1f, -0.2f, 0.3f ) );

    std::mt19937 rng( 2 );
    std::uniform_real_distribution<float> u( -1.5f, 1.5f );
    for ( int q = 0; q < 300; ++q )
    {
        const Vector3f pt( u( rng ), u( rng ), u( rng ) );
        for ( int mode = 0; mode < 3; ++mode )
        {
            const AffineXf3f * pxf = mode == 1 ? &xf : nullptr;
            const VertBitSet * reg = mode == 2 ? &region : nullptr;
            float best = FLT_MAX;
            for ( auto v : pc.validPoints )
                if ( !reg || reg->test( v ) )
                    best = std::min( best, ( ( pxf ? ( *pxf )( pc.points[v] ) : pc.points[v] ) - pt ).lengthSq() );
            const auto res = findProjectionOnPoints( pt, tree, FLT_MAX, pxf, 0, reg );
            EXPECT_EQ( res.distSq, best );
            ASSERT_TRUE( res.vId.valid() );
            EXPECT_EQ( ( ( pxf ? ( *pxf )( pc.points[res.vId] ) : pc.points[res.vId] ) - pt ).lengthSq(), best );
        }

        // the few closest points
        FewSmallest<PointsProjectionResult> few( 5 );
        findFewClosestPoints( pt, pc, few );
        std::vector<float> got, expected;
        for ( const auto & r : few.get() )
            got.push_back( r.distSq );
        for ( auto v : pc.validPoints )
            expected.push_back( ( pc.points[v] - pt ).lengthSq() );
        std::sort( got.begin(), got.end() );
        std::sort( expected.begin(), expected.end() );
        expected.resize( 5 );
        EXPECT_EQ( got, expected );

        // the points in a ball and in a box
        const float r = 0.3f;
        std::vector<int> inBall, inBallExp, inBox, inBoxExp;
        findPointsInBall( tree, Ball3f( pt, r * r ), [&] ( const PointsProjectionResult & p, const Vector3f &, Ball3f & )
        {
            inBall.push_back( p.vId );
            return Processing::Continue;
        } );
        const Box3f box( pt - Vector3f::diagonal( r ), pt + Vector3f::diagonal( r ) );
        findPointsInBox( tree, box, [&] ( VertId v, const Vector3f & ) { inBox.push_back( v ); } );
        for ( auto v : pc.validPoints )
        {
            if ( ( pc.points[v] - pt ).lengthSq() <= r * r )
                inBallExp.push_back( v );
            if ( box.contains( pc.points[v] ) )
                inBoxExp.push_back( v );
        }
        std::sort( inBall.begin(), inBall.end() );
        std::sort( inBox.begin(), inBox.end() );
        EXPECT_EQ( inBall, inBallExp );
        EXPECT_EQ( inBox, inBoxExp );

        // the extreme point
        const Vector3f dir( u( rng ), u( rng ), u( rng ) );
        float maxProj = -FLT_MAX;
        for ( auto v : pc.validPoints )
            maxProj = std::max( maxProj, dot( pc.points[v], dir ) );
        const auto v = findDirMax( dir, tree );
        ASSERT_TRUE( v.valid() );
        EXPECT_EQ( dot( pc.points[v], dir ), maxProj );
    }
}

TEST( MRMesh, AABBTreePointsSearchOptions )
{
    PointCloud pc;
    pc.points = randomPoints( 3000, 4 );
    pc.validPoints.resize( pc.points.size(), true );
    const auto & tree = pc.getAABBTree();
    VertBitSet region( pc.points.size() );
    for ( int i = 0; i < 3000; i += 3 )
        region.set( VertId( i ) );
    const AffineXf3f xf( Matrix3f::rotation( Vector3f( 3, -1, 2 ).normalized(), 1.1f ), Vector3f( -0.2f, 0.1f, 0.4f ) );

    std::mt19937 rng( 5 );
    std::uniform_real_distribution<float> u( -1.5f, 1.5f );
    for ( int q = 0; q < 200; ++q )
    {
        const Vector3f pt( u( rng ), u( rng ), u( rng ) );
        for ( const AffineXf3f * pxf : { (const AffineXf3f *)nullptr, &xf } )
        {
            auto pos = [&] ( VertId v ) { return pxf ? ( *pxf )( pc.points[v] ) : pc.points[v]; };

            // the points in a ball with the transformation
            const float r = 0.3f;
            std::vector<int> inBall, inBallExp;
            findPointsInBall( tree, Ball3f( pt, r * r ), [&] ( const PointsProjectionResult & p, const Vector3f & xfPos, Ball3f & )
            {
                EXPECT_EQ( xfPos, pos( p.vId ) );
                EXPECT_EQ( p.distSq, ( xfPos - pt ).lengthSq() );
                inBall.push_back( p.vId );
                return Processing::Continue;
            }, pxf );
            for ( auto v : pc.validPoints )
                if ( ( pos( v ) - pt ).lengthSq() <= r * r )
                    inBallExp.push_back( v );
            std::sort( inBall.begin(), inBall.end() );
            EXPECT_EQ( inBall, inBallExp );

            // the closest point by a ball shrinking to every found point
            float bestBall = FLT_MAX;
            findPointsInBall( tree, Ball3f( pt, 1.0f ), [&] ( const PointsProjectionResult & p, const Vector3f &, Ball3f & ball )
            {
                EXPECT_LE( p.distSq, ball.radiusSq );
                bestBall = std::min( bestBall, p.distSq );
                ball.radiusSq = p.distSq;
                return Processing::Continue;
            }, pxf );
            float best = FLT_MAX;
            for ( auto v : pc.validPoints )
                best = std::min( best, ( pos( v ) - pt ).lengthSq() );
            if ( best <= 1.0f )
                EXPECT_EQ( bestBall, best );
            else
                EXPECT_EQ( bestBall, FLT_MAX );

            // the projection skipping the points out of the region by the callback
            float bestSkip = FLT_MAX;
            for ( auto v : region )
                bestSkip = std::min( bestSkip, ( pos( v ) - pt ).lengthSq() );
            const auto res = findProjectionOnPoints( pt, tree, FLT_MAX, pxf, 0, nullptr, [&] ( VertId v ) { return !region.test( v ); } );
            ASSERT_TRUE( res.vId.valid() );
            EXPECT_TRUE( region.test( res.vId ) );
            EXPECT_EQ( res.distSq, bestSkip );
        }

        // the extreme point in the region
        const Vector3f dir( u( rng ), u( rng ), u( rng ) );
        float maxProj = -FLT_MAX;
        for ( auto v : region )
            maxProj = std::max( maxProj, dot( pc.points[v], dir ) );
        const auto v = findDirMax( dir, tree, &region );
        ASSERT_TRUE( v.valid() );
        EXPECT_TRUE( region.test( v ) );
        EXPECT_EQ( dot( pc.points[v], dir ), maxProj );
    }
}

TEST( MRMesh, AABBTreePointsDirMaxAlongAxes )
{
    // a zero component of the direction makes NaN projections of the empty boxes in the unused slots of a node;
    // 17 and 40 points give a root with 2 and 3 children
    for ( int n : { 17, 40, 300, 3000 } )
    {
        PointCloud pc;
        pc.points = randomPoints( n, 5 );
        pc.validPoints.resize( pc.points.size(), true );
        const auto & tree = pc.getAABBTree();
        // the region without the first leaf of every node, so the search has to return to the other children
        VertBitSet region( pc.points.size() );
        for ( int i = 0; i < n; i += 7 )
            region.set( VertId( i ) );
        for ( const VertBitSet * r : { (const VertBitSet *)nullptr, (const VertBitSet *)&region } )
            for ( const Vector3f & dir : { Vector3f( 1, 0, 0 ), Vector3f( -1, 0, 0 ), Vector3f( 0, 1, 0 ), Vector3f( 0, -1, 0 ),
                Vector3f( 0, 0, 1 ), Vector3f( 0, 0, -1 ), Vector3f( 1, 1, 0 ), Vector3f( 0, -1, 1 ) } )
            {
                float maxProj = -FLT_MAX;
                for ( auto v : r ? *r : pc.validPoints )
                    maxProj = std::max( maxProj, dot( pc.points[v], dir ) );
                const auto v = findDirMax( dir, tree, r );
                ASSERT_TRUE( v.valid() );
                EXPECT_TRUE( !r || r->test( v ) );
                EXPECT_EQ( dot( pc.points[v], dir ), maxProj );
            }
        // any point of the region is the furthest one in the zero direction
        const auto v = findDirMax( Vector3f(), tree, &region );
        ASSERT_TRUE( v.valid() );
        EXPECT_TRUE( region.test( v ) );
    }
}

TEST( MRMesh, AABBTreePointsNonFiniteQueries )
{
    PointCloud pc;
    pc.points = randomPoints( 3000, 3 );
    pc.validPoints.resize( pc.points.size(), true );
    const auto & tree = pc.getAABBTree();
    // the unused slots of a node refer to 0, the root, and must never be visited
    bool hasUnusedSlot = false;
    for ( const auto & n : tree.simdNodes() )
        hasUnusedSlot = hasUnusedSlot || n.child[AABBTreePoints::MaxChildren - 1] == 0;
    ASSERT_TRUE( hasUnusedSlot );

    const float nan = std::numeric_limits<float>::quiet_NaN();
    for ( const Vector3f pt : { Vector3f( nan, 0, 0 ), Vector3f( 0, 0, nan ), Vector3f::diagonal( nan ) } )
    {
        EXPECT_FALSE( findProjectionOnPoints( pt, tree ).vId.valid() );
        FewSmallest<PointsProjectionResult> few( 5 );
        findFewClosestPoints( pt, pc, few );
        EXPECT_TRUE( few.empty() );
    }

    const float inf = std::numeric_limits<float>::infinity();
    const AffineXf3f xf( Matrix3f::rotation( Vector3f( 1, 2, 3 ).normalized(), 0.7f ), Vector3f( 0.1f, -0.2f, 0.3f ) );
    for ( const AffineXf3f * pxf : { (const AffineXf3f *)nullptr, &xf } )
    {
        size_t num = 0;
        findPointsInBox( tree, Box3f( Vector3f::diagonal( -inf ), Vector3f::diagonal( inf ) ), [&] ( VertId, const Vector3f & ) { ++num; }, pxf );
        EXPECT_EQ( num, pc.points.size() );
    }
}

} // namespace MR
