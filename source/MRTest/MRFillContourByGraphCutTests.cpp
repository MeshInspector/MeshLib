#include <MRMesh/MRFillContourByGraphCut.h>
#include <MRMesh/MRMesh.h>
#include <MRMesh/MRCube.h>
#include <MRMesh/MRBitSet.h>
#include <MRMesh/MRConstants.h>
#include <MRMesh/MREdgeIterator.h>
#include <gtest/gtest.h>

namespace MR
{

// open tube with radius 0.5 + |z|, so its narrowest ring is at z = 0; optionally without the triangles of the last column
static Mesh makeNeckTube( int numSegments, bool gap, int numRings = 9 )
{
    VertCoords points;
    Triangulation t;
    for ( int k = 0; k < numRings; ++k )
    {
        const float z = -1 + 2.0f * k / ( numRings - 1 );
        const float r = 0.5f + std::abs( z );
        for ( int j = 0; j < numSegments; ++j )
        {
            const float a = 2 * PI_F * j / numSegments;
            points.push_back( { r * std::cos( a ), r * std::sin( a ), z } );
            if ( k + 1 == numRings || ( gap && j + 1 == numSegments ) )
                continue;
            const VertId v00( k * numSegments + j ), v01( k * numSegments + ( j + 1 ) % numSegments );
            const VertId v10 = v00 + numSegments, v11 = v01 + numSegments;
            t.push_back( { v00, v01, v11 } );
            t.push_back( { v00, v11, v10 } );
        }
    }
    return Mesh::fromTriangles( std::move( points ), t );
}

static bool findCut( const Mesh& mesh, const FaceBitSet& region, UndirectedEdgeBitSet& cut )
{
    return findMinCutBetweenRegionBoundaries( mesh, region, [&] ( UndirectedEdgeId ue ) { cut.autoResizeSet( ue ); } );
}

// the faces of the tube between z = -0.5 and z = 0.5
static FaceBitSet middleFaces( const Mesh& mesh )
{
    FaceBitSet res( mesh.topology.faceSize() );
    for ( auto f : mesh.topology.getValidFaces() )
        if ( std::abs( mesh.triCenter( f ).z ) < 0.5f )
            res.set( f );
    return res;
}

TEST( MRMesh, FindMinCutBetweenRegionBoundaries )
{
    constexpr int numSegments = 16;
    auto checkNeckCut = [] ( const Mesh& mesh, const UndirectedEdgeBitSet& cut, size_t expectedCount )
    {
        EXPECT_EQ( cut.count(), expectedCount );
        for ( auto ue : cut )
        {
            EXPECT_EQ( mesh.orgPnt( ue ).z, 0.0f );
            EXPECT_EQ( mesh.destPnt( ue ).z, 0.0f );
        }
    };

    // the middle of the tube is bounded by two loops of not-region faces
    const auto tube = makeNeckTube( numSegments, false );
    UndirectedEdgeBitSet cut;
    EXPECT_TRUE( findCut( tube, middleFaces( tube ), cut ) );
    checkNeckCut( tube, cut, numSegments );

    // the whole tube is bounded only by holes
    UndirectedEdgeBitSet wholeCut;
    EXPECT_FALSE( findCut( tube, tube.topology.getValidFaces(), wholeCut ) );
    EXPECT_EQ( wholeCut.count(), 0 );

    // with a gap along the tube, the region is bounded by two paths of not-region faces separated by the gap's hole
    const auto gapTube = makeNeckTube( numSegments, true );
    UndirectedEdgeBitSet gapCut;
    EXPECT_TRUE( findCut( gapTube, middleFaces( gapTube ), gapCut ) );
    checkNeckCut( gapTube, gapCut, numSegments - 1 );

    // closed mesh has no boundaries
    const auto cube = makeCube();
    UndirectedEdgeBitSet cubeCut;
    EXPECT_FALSE( findCut( cube, cube.topology.getValidFaces(), cubeCut ) );
    EXPECT_EQ( cubeCut.count(), 0 );
}

TEST( MRMesh, SegmentByGraphCutLongPaths )
{
    // long tube with the seeds on its ends, where augmenting paths are long
    constexpr int numSegments = 32;
    const auto mesh = makeNeckTube( numSegments, false, 301 );
    const auto& topology = mesh.topology;
    FaceBitSet lo( topology.faceSize() ), hi( topology.faceSize() );
    for ( auto f : topology.getValidFaces() )
    {
        const auto z = mesh.triCenter( f ).z;
        lo.set( f, z < -0.98f );
        hi.set( f, z > 0.98f );
    }
    // edge lengths with pseudo-random factors in [1,2)
    const EdgeMetric metric = [&] ( EdgeId e )
    {
        const auto ue = e.undirected();
        return mesh.edgeLength( ue ) * ( 1 + ( ( unsigned( ue ) * 2654435761u ) >> 16 ) % 16 / 16.0f );
    };
    auto cutCost = [&] ( const FaceBitSet& fs )
    {
        double res = 0;
        for ( auto ue : undirectedEdges( topology ) )
        {
            const auto l = topology.left( ue ), r = topology.right( ue );
            if ( l && r && fs.test( l ) != fs.test( r ) )
                res += metric( ue );
        }
        return res;
    };

    const auto fromLo = segmentByGraphCut( topology, lo, hi, metric );
    EXPECT_TRUE( lo.is_subset_of( fromLo ) );
    EXPECT_FALSE( hi.intersects( fromLo ) );
    // minimal cut has the same cost in the opposite direction
    const auto fromHi = segmentByGraphCut( topology, hi, lo, metric );
    EXPECT_TRUE( hi.is_subset_of( fromHi ) );
    EXPECT_FALSE( lo.intersects( fromHi ) );
    const auto cost = cutCost( fromLo );
    EXPECT_NEAR( cost, cutCost( fromHi ), 1e-4 * cost );

    // and not larger cost than of any cut along one ring
    double minRingCost = DBL_MAX;
    for ( float z = -0.9f; z < 0.95f; z += 0.1f )
    {
        FaceBitSet below( topology.faceSize() );
        for ( auto f : topology.getValidFaces() )
            below.set( f, mesh.triCenter( f ).z < z );
        minRingCost = std::min( minRingCost, cutCost( below ) );
    }
    EXPECT_LE( cost, minRingCost * ( 1 + 1e-4 ) );
    EXPECT_GT( cost, 0.5 * minRingCost );
}

} //namespace MR
