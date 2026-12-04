#include <MRMesh/MRFillContourByGraphCut.h>
#include <MRMesh/MRMesh.h>
#include <MRMesh/MRCube.h>
#include <MRMesh/MRBitSet.h>
#include <MRMesh/MRConstants.h>
#include <MRMesh/MREdgeMetric.h>
#include <gtest/gtest.h>

namespace MR
{

// open tube with radius 0.5 + |z|, so its narrowest ring is at z = 0; optionally without the triangles of the last column
static Mesh makeNeckTube( int numSegments, bool gap )
{
    constexpr int numRings = 9;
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

TEST( MRMesh, GraphCutSegmentation )
{
    const auto tube = makeNeckTube( 16, false );
    const auto& topology = tube.topology;
    const auto metric = edgeLengthMetric( tube );
    auto band = [&] ( float z0, float z1 )
    {
        FaceBitSet res( topology.faceSize() );
        for ( auto f : topology.getValidFaces() )
            if ( const auto z = tube.triCenter( f ).z; z0 < z && z < z1 )
                res.set( f );
        return res;
    };
    const auto bottom = band( -1, -0.75f ), lower = band( -0.5f, -0.25f ), upper = band( 0.25f, 0.5f ), top = band( 0.75f, 1 );
    const FaceBitSet none;

    GraphCutSegmentation segmentation( topology, metric );
    segmentation.addSeeds( bottom, top );
    auto res = segmentation.segment();
    ASSERT_TRUE( res.has_value() );
    // the narrowest ring at z = 0 separates the sides
    for ( auto f : topology.getValidFaces() )
        EXPECT_EQ( res->test( f ), tube.triCenter( f ).z < 0 );

    // a source band above the neck
    segmentation.addSeeds( upper, none );
    res = segmentation.segment();
    ASSERT_TRUE( res.has_value() );
    EXPECT_EQ( *res, segmentByGraphCut( topology, bottom | upper, top, metric ) );
    EXPECT_TRUE( ( upper - *res ).none() );

    // a sink band below the neck, which was on source side
    segmentation.addSeeds( none, lower );
    res = segmentation.segment();
    ASSERT_TRUE( res.has_value() );
    EXPECT_EQ( *res, segmentByGraphCut( topology, bottom | upper, top | lower, metric ) );
    EXPECT_FALSE( res->intersects( lower ) );
}

} //namespace MR
