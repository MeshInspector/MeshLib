#include <MRMesh/MRICP.h>
#include <MRMesh/MRTorus.h>
#include <MRMesh/MRCube.h>
#include <MRMesh/MRMesh.h>
#include <MRMesh/MRMeshSubdivide.h>
#include <MRMesh/MRAffineXf3.h>
#include <gtest/gtest.h>
#include <iostream>
#include <random>

namespace MR
{

TEST( MRMesh, ICPTorus )
{
    auto torusRef = makeTorus( 2.5f, 0.7f, 48, 48 );
    auto torusMove = torusRef;

    auto axis = Vector3f( 1, 0, 0 );
    auto trans = Vector3f( 0, 0.2f, 0.105f );

    const auto xf = AffineXf3f( Matrix3f::rotation( axis, 0.2f ), trans );

    auto run = [&] ( ICPMethod method, float eps )
    {
        ICP icp(
            torusMove, torusRef, xf, AffineXf3f(), torusMove.topology.getValidVerts(), torusRef.topology.getValidVerts()
        );
        ICPProperties props
        {
            .method = method,
            .iterLimit = 20
        };
        icp.setParams( props );
        auto newXf = icp.calculateTransformation();
        std::cout << icp.getStatusInfo() << '\n';

        EXPECT_LT( ( newXf.A - Matrix3f::identity() ).norm(), eps );
        EXPECT_LT( newXf.b.length(), eps );
    };

    std::cout << "running Point-to-Plane method\n";
    run( ICPMethod::PointToPlane, 1e-6f );

    std::cout << "running Point-to-Point method\n";
    run( ICPMethod::PointToPoint, 1e-3f );

    std::cout << "running Combined method\n";
    run( ICPMethod::Combined, 1e-6f );
}

TEST( MRMesh, ICPTorusWeightedSamples )
{
    const auto torus = makeTorus( 2.5f, 0.7f, 48, 48 );
    const auto xf = AffineXf3f( Matrix3f::rotation( Vector3f( 1, 0, 0 ), 0.2f ), Vector3f( 0, 0.2f, 0.105f ) );
    const ICPProperties props{ .method = ICPMethod::PointToPlane, .iterLimit = 20 };

    // with dblArea weights the result must match the constructor taking VertBitSet
    const auto & verts = torus.topology.getValidVerts();
    std::vector<WeightedVertexf> samples;
    for ( auto v : verts )
        samples.push_back( { v, torus.dblArea( v ) } );

    ICP icpBits( torus, torus, xf, AffineXf3f(), verts, verts );
    icpBits.setParams( props );
    const auto xfBits = icpBits.calculateTransformation();

    ICP icp( torus, torus, xf, AffineXf3f(), samples, samples );
    icp.setParams( props );
    const auto newXf = icp.calculateTransformation();
    EXPECT_EQ( newXf, xfBits );
    EXPECT_LT( ( newXf.A - Matrix3f::identity() ).norm(), 1e-6f );
    EXPECT_LT( newXf.b.length(), 1e-6f );

    // the weights are not changed by the algorithm
    const auto & pairs = icp.getFlt2RefPairs().vec;
    ASSERT_EQ( pairs.size(), samples.size() );
    for ( size_t i = 0; i < samples.size(); ++i )
    {
        EXPECT_EQ( pairs[i].srcVertId, samples[i].v );
        EXPECT_EQ( pairs[i].weight, samples[i].weight );
    }
}

TEST( MRMesh, ICPCubeBigTriangles )
{
    // the cube has 8 vertices only, so the samples must be taken inside its triangles
    const auto cube = makeCube();
    const auto xf = AffineXf3f( Matrix3f::rotation( Vector3f( 1, 1, 0 ).normalized(), 0.05f ), Vector3f( 0.02f, -0.03f, 0.01f ) );

    ICP icp( cube, cube, xf, AffineXf3f(), 0.1f );
    EXPECT_GT( icp.getFlt2RefPairs().vec.size(), 100 );
    EXPECT_GT( icp.getRef2FltPairs().vec.size(), 100 );

    const auto fltCloud = icp.getFltSamplesCloud();
    EXPECT_EQ( fltCloud.points.size(), icp.getFlt2RefPairs().vec.size() );
    EXPECT_EQ( fltCloud.normals.size(), fltCloud.points.size() );
    EXPECT_EQ( fltCloud.validPoints.count(), fltCloud.points.size() );
    for ( const auto & p : fltCloud.points ) // all samples are on the surface of the cube
        EXPECT_NEAR( std::max( { std::abs( p.x ), std::abs( p.y ), std::abs( p.z ) } ), 0.5f, 1e-6f );
    EXPECT_EQ( icp.getRefSamplesCloud().points.size(), icp.getRef2FltPairs().vec.size() );

    // only the vertices if non-vertex samples are not allowed
    ICP icpVerts( cube, cube, xf, AffineXf3f(), VertBitSet{}, VertBitSet{} );
    icpVerts.samplePoints( 0.1f, false );
    EXPECT_EQ( icpVerts.getFlt2RefPairs().vec.size(), 8 );
    EXPECT_EQ( icpVerts.getRef2FltPairs().vec.size(), 8 );
    EXPECT_EQ( icpVerts.getRefSamplesCloud().points.size(), 8 );

    icp.setParams( { .method = ICPMethod::PointToPlane, .iterLimit = 20 } );
    const auto newXf = icp.calculateTransformation();
    EXPECT_LT( ( newXf.A - Matrix3f::identity() ).norm(), 1e-5f );
    EXPECT_LT( newXf.b.length(), 1e-5f );
}

TEST( MRMesh, ICPSeparateFarPairs )
{
    // reference has the same box as floating object and two smaller ones far away, which form 10-17% of all pairs
    const Vector3f size( 1.0f, 0.8f, 0.6f );
    const auto flt = makeCube( size, -0.5f * size );
    auto ref = flt;
    ref.addMesh( makeCube( 0.8f * size, Vector3f( 5, 0, 0 ) ) );
    ref.addMesh( makeCube( 0.8f * size, Vector3f( 0, 5, 0 ) ) );
    const auto xf = AffineXf3f( Matrix3f::rotation( Vector3f( 1, 1, 0 ).normalized(), 0.1f ), Vector3f( 0.03f, -0.03f, 0.02f ) );

    auto run = [&] ( ICPMethod method, float eps )
    {
        ICP icp( flt, ref, xf, AffineXf3f(), 0.05f );
        icp.setParams( { .method = method, .distThresholdSq = 100, .iterLimit = 20 } );
        icp.updatePointPairs();
        EXPECT_GT( icp.getNumActivePairs(), 1000 );
        for ( const auto * pairs : { &icp.getFlt2RefPairs(), &icp.getRef2FltPairs() } )
            for ( auto i : pairs->active )
                EXPECT_LT( pairs->vec[i].distSq, 1 );

        const auto newXf = icp.calculateTransformation();
        EXPECT_LT( ( newXf.A - Matrix3f::identity() ).norm(), eps );
        EXPECT_LT( newXf.b.length(), eps );
    };
    run( ICPMethod::PointToPlane, 1e-4f );
    run( ICPMethod::PointToPoint, 1e-2f );
    run( ICPMethod::Combined, 1e-4f );
}

TEST( MRMesh, ICPShiftedSlab )
{
    // most of the pairs are on big faces and have very small distances, but only the pairs on small side faces show the shift
    const Vector3f size( 1.0f, 0.9f, 0.3f );
    const auto slab = makeCube( size, -0.5f * size );
    auto denseSlab = slab;
    subdivideMesh( denseSlab, { .maxEdgeLen = 0.05f, .maxEdgeSplits = 100000, .maxDeviationAfterFlip = 1e-4f } );
    const auto rotation = AffineXf3f::linear( Matrix3f::rotation( Vector3f( 1, 2, 3 ).normalized(), 1.0f ) );

    for ( float noise : { 0.0f, 1e-5f, 1e-3f } )
    {
        auto flt = denseSlab;
        std::mt19937 gen( 1 );
        std::uniform_real_distribution<float> distr( -noise, noise );
        for ( auto & p : flt.points )
            for ( int i = 0; i < 3; ++i )
                p[i] += distr( gen );
        for ( const auto & xf : { AffineXf3f(), rotation } )
        {
            for ( auto method : { ICPMethod::PointToPlane, ICPMethod::PointToPoint, ICPMethod::Combined } )
            {
                ICP icp( flt, slab, xf * AffineXf3f::translation( Vector3f( 0.05f, 0, 0 ) ), xf, 0.05f );
                icp.setParams( { .method = method, .farDistMin = 0.1f, .iterLimit = 40 } );
                const auto newXf = xf.inverse() * icp.calculateTransformation();
                EXPECT_LT( ( newXf.A - Matrix3f::identity() ).norm(), 5e-3f );
                EXPECT_LT( newXf.b.length(), 5e-3f );
            }
        }
    }
}

TEST( MRMesh, ICPLocalDefect )
{
    // floating box has a smooth bump on one face, lower than farDistMin of the first run, which must not affect the result of the second run much
    const Vector3f size( 1.0f, 0.8f, 0.6f );
    const auto ref = makeCube( size, -0.5f * size );
    auto flt = ref;
    subdivideMesh( flt, { .maxEdgeLen = 0.05f, .maxEdgeSplits = 100000, .maxDeviationAfterFlip = 1e-4f } );
    for ( auto & p : flt.points )
        if ( const auto rr = sqr( p.x - 0.2f ) + sqr( p.y ); p.z > 0.29f && rr < 0.09f )
            p.z += 0.04f * sqr( 1 - rr / 0.09f );
    const auto xf = AffineXf3f( Matrix3f::rotation( Vector3f( 1, 1, 0 ).normalized(), 0.05f ), Vector3f( 0.02f, -0.02f, 0.01f ) );

    for ( auto method : { ICPMethod::PointToPlane, ICPMethod::PointToPoint, ICPMethod::Combined } )
    {
        ICP icp( flt, ref, xf, AffineXf3f(), 0.05f );
        icp.setParams( { .method = method, .farDistMin = 0.07f, .iterLimit = 30 } );
        (void)icp.calculateTransformation();
        icp.setParams( { .method = method, .farDistMin = 0, .iterLimit = 30 } );
        const auto newXf = icp.calculateTransformation();
        EXPECT_LT( ( newXf.A - Matrix3f::identity() ).norm(), 1e-3f );
        EXPECT_LT( newXf.b.length(), 1e-3f );
    }
}

TEST( MRMesh, ICPFarDistPercentile )
{
    ICPProperties props{ .distThresholdSq = 100, .farDistFactor = 2 };
    EXPECT_EQ( props.farDistPercentile, 75.f );
    EXPECT_EQ( props.farDistMin, 0.f );
    auto limit = [&] ( Vector<float> distSqs ) { return findMaxPairDistSq( distSqs, props ); };

    EXPECT_EQ( limit( { 4, 1, 3, 2 } ), 16 );
    EXPECT_EQ( limit( { 50, 50, 50, 50 } ), 100 ); // not more than distThresholdSq
    EXPECT_EQ( limit( {} ), 100 );
    EXPECT_EQ( limit( { 0, 0, 0, 0, 1 } ), 100 ); // zero limit is never used
    props.farDistPercentile = 50;
    EXPECT_EQ( limit( { 4, 1, 3, 2 } ), 12 );
    props.farDistPercentile = 0;
    EXPECT_EQ( limit( { 4, 1, 3, 2 } ), 4 );
    props.farDistPercentile = 100;
    EXPECT_EQ( limit( { 4, 1, 3, 2 } ), 16 );

    props.farDistMin = 3;
    EXPECT_EQ( limit( { 4, 1, 3, 2 } ), 16 );
    EXPECT_EQ( limit( { 0, 0, 0, 0, 1 } ), 9 ); // not less than sqr( farDistMin )
    props.farDistMin = 20;
    EXPECT_EQ( limit( { 0, 0, 0, 0, 1 } ), 100 );
}

} //namespace MR
