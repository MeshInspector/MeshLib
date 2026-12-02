#include <MRMesh/MRMeshSegmenter.h>
#include <MRMesh/MRUnionFind.h>
#include <MRMesh/MRColor.h>
#include <MRMesh/MRNarrowNeckSegmentPolicy.h>
#include <MRMesh/MRMesh.h>
#include <MRMesh/MRCube.h>
#include <MRMesh/MRMakePlane.h>
#include <MRMesh/MREdgeIterator.h>
#include <MRMesh/MREdgeMetric.h>
#include <MRMesh/MRSegmentMesh.h>
#include <MRMesh/MRMakeSphereMesh.h>
#include <MRMesh/MRCylinder.h>
#include <MRMesh/MRMeshBoolean.h>
#include <MRMesh/MRAffineXf3.h>
#include <MRMesh/MRBox.h>
#include <MRMesh/MRMeshSubdivide.h>
#include <MRMesh/MRTorus.h>
#include <gtest/gtest.h>

namespace MR
{

TEST( MRMesh, SegmentMesh )
{
    const Mesh cube = makeCube();
    const auto order = segmentMesh( cube, edgeDihedralAngleMetric( cube ) );
    ASSERT_TRUE( order.has_value() );
    EXPECT_EQ( order->size(), 11 );
    // first the two triangles of every cube side are merged
    const auto roots = findSegmentRoots( cube.topology, *order, 6 );
    ASSERT_EQ( roots.size(), cube.topology.faceSize() );
    EXPECT_EQ( findSegmentBoundaries( cube.topology, roots ).count(), 12 );
    const auto [regions, numRegions] = getUniqueRootIds( roots, cube.topology.getValidFaces() );
    ASSERT_EQ( numRegions, 6 );
    std::vector<int> regionSizes( 6 );
    for ( auto f : cube.topology.getValidFaces() )
        ++regionSizes[regions[f]];
    EXPECT_EQ( regionSizes, std::vector<int>( 6, 2 ) );

    const auto colors = getSegmentColors( cube.topology, roots );
    ASSERT_EQ( colors.size(), cube.topology.faceSize() );
    std::vector<Color> regionColors( 6 );
    for ( auto f : cube.topology.getValidFaces() )
        regionColors[regions[f]] = colors[f];
    for ( auto f : cube.topology.getValidFaces() )
        EXPECT_EQ( colors[f], regionColors[regions[f]] );
    for ( int i = 0; i < 6; ++i )
        for ( int j = i + 1; j < 6; ++j )
            EXPECT_NE( regionColors[i], regionColors[j] );
}

TEST( MRMesh, MeshSegmenter )
{
    const Mesh cube = makeCube();

    // never merge over sharp edges
    struct Policy
    {
        const Mesh& mesh;

        struct SegmentData
        {
            int numFaces = 0;
            SegmentData& operator +=( const SegmentData& r ) { numFaces += r.numFaces; return *this; }
        };
        struct SegmentBdData
        {
            bool sharp = false;
            SegmentBdData& operator +=( const SegmentBdData& r ) { sharp = sharp || r.sharp; return *this; }
        };

        SegmentData segmentFromTri( FaceId ) const { return { .numFaces = 1 }; }
        SegmentBdData bdFromEdge( UndirectedEdgeId ue ) const { return { .sharp = std::abs( mesh.dihedralAngle( ue ) ) > 0.1f }; }
        double mergePenalty( const SegmentData& a, const SegmentData& b, const SegmentBdData& bd ) const
        {
            return bd.sharp ? prohibitMergePenalty : double( a.numFaces + b.numFaces );
        }
    };

    const auto order = MeshSegmenter<Policy>::run( cube.topology, Policy{ cube } );
    ASSERT_TRUE( order.has_value() );
    EXPECT_EQ( order->size(), 6 );
    EXPECT_EQ( findSegmentBoundaries( cube.topology, findSegmentRoots( cube.topology, *order, 6 ) ).count(), 12 );
}

TEST( MRMesh, NarrowNeckSegmentPolicy )
{
    // without holes the result is the same as with SimpleSegmentPolicy
    const Mesh cube = makeCube();
    const auto curvMetric = edgeDihedralAngleMetric( cube );
    const auto simpleOrder = MeshSegmenter<SimpleSegmentPolicy>::run( cube.topology, { cube, curvMetric } );
    const auto narrowNeckOrder = MeshSegmenter<NarrowNeckSegmentPolicy>::run( cube.topology, { cube, curvMetric, 100 } );
    ASSERT_TRUE( simpleOrder.has_value() );
    ASSERT_TRUE( narrowNeckOrder.has_value() );
    EXPECT_EQ( *simpleOrder, *narrowNeckOrder );

    // two triangles, each with two boundary edges, sharing the diagonal
    const Mesh plane = makePlane();
    ASSERT_EQ( plane.topology.numValidFaces(), 2 );
    const EdgeMetric unitMetric = []( EdgeId ) { return 1.0f; };
    double diagonal = 0;
    for ( auto ue : undirectedEdges( plane.topology ) )
        if ( plane.topology.left( ue ) && plane.topology.right( ue ) )
            diagonal = plane.edgeLength( ue );
    ASSERT_GT( diagonal, 0 );

    const NarrowNeckSegmentPolicy policy{ plane, unitMetric };
    const auto d0 = policy.segmentFromTri( 0_f );
    EXPECT_NEAR( d0.holeBdLength, diagonal * std::sqrt( 2.0 ), 1e-6 );

    // the diagonal is not short: merge
    auto order = MeshSegmenter<NarrowNeckSegmentPolicy>::run( plane.topology, { plane, unitMetric, diagonal / 2 } );
    ASSERT_TRUE( order.has_value() );
    EXPECT_EQ( order->size(), 1 );

    // the diagonal is short, and shorter than the hole boundary of each triangle: no merge
    order = MeshSegmenter<NarrowNeckSegmentPolicy>::run( plane.topology, { plane, unitMetric, diagonal * 2 } );
    ASSERT_TRUE( order.has_value() );
    EXPECT_EQ( order->size(), 0 );

    auto largest = findLargestNarrowNeckSegment( cube, curvMetric, 100 );
    ASSERT_TRUE( largest.has_value() );
    EXPECT_EQ( largest->count(), 12 );

    largest = findLargestNarrowNeckSegment( plane, unitMetric, diagonal / 2 );
    ASSERT_TRUE( largest.has_value() );
    EXPECT_EQ( largest->count(), 2 );

    largest = findLargestNarrowNeckSegment( plane, unitMetric, diagonal * 2 );
    ASSERT_TRUE( largest.has_value() );
    EXPECT_EQ( largest->count(), 1 );
}


TEST( MRMesh, FindLargestSegmentByNarrowLoops )
{
    // dumbbell: two unit spheres joined by a thin cylinder (bar)
    auto makeDumbbell = []( Mesh bar )
    {
        auto spheres = makeUVSphere( 1.0f, 32, 32 );
        auto sphere1 = spheres;
        spheres.transform( AffineXf3f::translation( Vector3f( 0, 0, -2.5f ) ) );
        sphere1.transform( AffineXf3f::translation( Vector3f( 0, 0, 2.5f ) ) );
        spheres.addMesh( sphere1 );
        bar.transform( AffineXf3f::translation( -bar.computeBoundingBox().center() ) ); // from z = -2 to z = 2
        return boolean( spheres, bar, BooleanOperation::Union );
    };

    auto check = []( const Mesh& mesh )
    {
        const auto totalArea = mesh.area();
        const auto metric = edgeLengthMetric( mesh );

        // both neck ends are cut, and the largest part is one sphere without the bar
        auto largest = findLargestSegmentByNarrowLoops( mesh, metric, 2.0, 1.0 );
        ASSERT_TRUE( largest.has_value() );
        const auto largestArea = mesh.area( *largest );
        EXPECT_GT( largestArea, 0.4 * totalArea );
        EXPECT_LT( largestArea, 0.5 * totalArea );

        // too short neck length or too large side area: nothing is cut
        largest = findLargestSegmentByNarrowLoops( mesh, metric, 0.1, 1.0 );
        ASSERT_TRUE( largest.has_value() );
        EXPECT_EQ( largest->count(), mesh.topology.numValidFaces() );

        largest = findLargestSegmentByNarrowLoops( mesh, metric, 2.0, 0.5 * totalArea );
        ASSERT_TRUE( largest.has_value() );
        EXPECT_EQ( largest->count(), mesh.topology.numValidFaces() );
    };

    auto dumbbell = makeDumbbell( makeCylinder( 0.2f, 4.0f, 32 ) );
    ASSERT_TRUE( dumbbell.valid() );
    check( *dumbbell );

    // the bar with many length segments: axial edges (0.03..0.07) are shorter than circumferential ones (0.078)
    auto bar = makeCylinder( 0.2f, 4.0f, 16 );
    subdivideMesh( bar, { .maxEdgeLen = 0.07f, .maxEdgeSplits = 100000, .maxDeviationAfterFlip = 0 } );
    dumbbell = makeDumbbell( std::move( bar ) );
    ASSERT_TRUE( dumbbell.valid() );
    check( *dumbbell );

    // the loops not separating the mesh have infinite areas on both sides and are cut too:
    // a thin torus is cut along its meridians in 32 equal slices
    const auto torus = makeTorus( 1.0f, 0.1f, 32, 16 );
    const auto largest = findLargestSegmentByNarrowLoops( torus, edgeLengthMetric( torus ), 2.0, 0.01 );
    ASSERT_TRUE( largest.has_value() );
    EXPECT_EQ( largest->count(), torus.topology.numValidFaces() / 32 );
}

} //namespace MR
