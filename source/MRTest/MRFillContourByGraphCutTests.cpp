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

// edge lengths with pseudo-random factors in [1,2), which make the minimal cut unique
static EdgeMetric randomLengthMetric( const Mesh& mesh )
{
    return [&mesh] ( EdgeId e )
    {
        const auto ue = e.undirected();
        return mesh.edgeLength( ue ) * ( 1 + ( ( unsigned( ue ) * 2654435761u ) >> 16 ) % 16 / 16.0f );
    };
}

// the tests below have the seeds on the ends of a long tube, where augmenting paths are long and push-relabel takes over
constexpr int cLongTubeSegments = 32;
constexpr int cLongTubeRings = 301;

// the sum of the metric over the edges between the faces in and out of fs, except for the edges in skip
static double cutCost( const MeshTopology& topology, const EdgeMetric& metric, const FaceBitSet& fs, const UndirectedEdgeBitSet& skip = {} )
{
    double res = 0;
    for ( auto ue : undirectedEdges( topology ) )
    {
        const auto l = topology.left( ue ), r = topology.right( ue );
        if ( l && r && fs.test( l ) != fs.test( r ) && !skip.test( ue ) )
            res += metric( ue );
    }
    return res;
}

// the minimal cost of the cuts of the tube along one ring
static double minRingCutCost( const Mesh& mesh, const EdgeMetric& metric )
{
    double res = DBL_MAX;
    for ( float z = -0.9f; z < 0.95f; z += 0.1f )
    {
        FaceBitSet below( mesh.topology.faceSize() );
        for ( auto f : mesh.topology.getValidFaces() )
            below.set( f, mesh.triCenter( f ).z < z );
        res = std::min( res, cutCost( mesh.topology, metric, below ) );
    }
    return res;
}

TEST( MRMesh, SegmentByGraphCutLongPaths )
{
    const auto mesh = makeNeckTube( cLongTubeSegments, false, cLongTubeRings );
    const auto& topology = mesh.topology;
    FaceBitSet lo( topology.faceSize() ), hi( topology.faceSize() );
    for ( auto f : topology.getValidFaces() )
    {
        const auto z = mesh.triCenter( f ).z;
        lo.set( f, z < -0.98f );
        hi.set( f, z > 0.98f );
    }
    const auto metric = randomLengthMetric( mesh );

    const auto fromLo = segmentByGraphCut( topology, lo, hi, metric );
    EXPECT_TRUE( lo.is_subset_of( fromLo ) );
    EXPECT_FALSE( hi.intersects( fromLo ) );
    // the same minimal cut is found in the opposite direction
    const auto fromHi = segmentByGraphCut( topology, hi, lo, metric );
    EXPECT_EQ( fromLo, topology.getValidFaces() - fromHi );

    // and not larger cost than of any cut along one ring
    const auto cost = cutCost( topology, metric, fromLo );
    const auto minRingCost = minRingCutCost( mesh, metric );
    EXPECT_LE( cost, minRingCost * ( 1 + 1e-4 ) );
    EXPECT_GT( cost, 0.5 * minRingCost );

    // with FLT_MAX metric of every third edge, the cut is the same from both ends and passes none of these edges
    const EdgeMetric sparseMetric = [&] ( EdgeId e ) { return unsigned( e.undirected() ) % 3 == 0 ? FLT_MAX : metric( e ); };
    const auto sparseLo = segmentByGraphCut( topology, lo, hi, sparseMetric );
    EXPECT_EQ( sparseLo, topology.getValidFaces() - segmentByGraphCut( topology, hi, lo, sparseMetric ) );
    const auto sparseCost = cutCost( topology, sparseMetric, sparseLo );
    EXPECT_GT( sparseCost, cost );
    EXPECT_LT( sparseCost, 10 * cost );
}

TEST( MRMesh, FillContourLeftByGraphCutLongPaths )
{
    const auto mesh = makeNeckTube( cLongTubeSegments, false, cLongTubeRings );
    const auto& topology = mesh.topology;
    // two rings near the ends of the tube, both with the upper faces on the left, so the flow goes between them along the tube
    std::vector<EdgePath> contours;
    FaceBitSet lefts( topology.faceSize() ), rights( topology.faceSize() );
    UndirectedEdgeBitSet contourEdges( topology.undirectedEdgeSize() );
    for ( int k : { 3, cLongTubeRings - 4 } )
    {
        auto& contour = contours.emplace_back();
        for ( int j = 0; j < cLongTubeSegments; ++j )
        {
            const auto e = topology.findEdge( VertId( k * cLongTubeSegments + j ), VertId( k * cLongTubeSegments + ( j + 1 ) % cLongTubeSegments ) );
            ASSERT_TRUE( e.valid() );
            contour.push_back( e );
            contourEdges.set( e.undirected() );
            lefts.set( topology.left( e ) );
            rights.set( topology.right( e ) );
        }
    }
    const auto metric = randomLengthMetric( mesh );
    const auto filled = fillContourLeftByGraphCut( topology, contours, metric );
    EXPECT_TRUE( lefts.is_subset_of( filled ) );
    EXPECT_FALSE( rights.intersects( filled ) );

    // the cut between the rings costs not more than any cut along one ring
    const auto cost = cutCost( topology, metric, filled, contourEdges );
    const auto minRingCost = minRingCutCost( mesh, metric );
    EXPECT_LE( cost, minRingCost * ( 1 + 1e-4 ) );
    EXPECT_GT( cost, 0.5 * minRingCost );
}

} //namespace MR
