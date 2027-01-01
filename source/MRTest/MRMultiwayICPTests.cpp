#include <MRMesh/MRMultiwayICP.h>
#include <MRMesh/MRTorus.h>
#include <MRMesh/MRMakeSphereMesh.h>
#include <MRMesh/MRCube.h>
#include <MRMesh/MRMeshSubdivide.h>
#include <MRMesh/MRMesh.h>
#include <MRMesh/MRAffineXf3.h>
#include <gtest/gtest.h>
#include <iostream>

namespace MR
{

TEST( MRMesh, MultiwayICPTorus )
{
    // all objects have same shape but different transformations;
    // the bump breaks the rotational symmetry of the torus, otherwise rotations about its axis are unconstrained
    const auto torus = [] ()
    {
        auto res = makeTorus( 2.5f, 0.7f, 40, 10 );
        auto bump = makeUVSphere( 0.3f, 8, 8 );
        bump.transform( AffineXf3f::translation( { 3.2f, 0, 0 } ) );
        res.addMesh( bump );
        return res;
    }();

    auto axis = Vector3f( 1, 0, 0 );
    auto trans = Vector3f( 0, 0.2f, 0.105f );

    const auto xf = AffineXf3f( Matrix3f::rotation( axis, 0.2f ), trans );

    auto run = [&] ( ICPMethod method, int maxGroupSize, float eps )
    {
        ICPObjects objs;
        objs.push_back( { torus, xf } );
        objs.push_back( { torus, xf.inverse() } );
        objs.push_back( { torus, AffineXf3f{} } );
        MultiwayICP icp( objs, MultiwayICPSamplingParameters{ .maxGroupSize = maxGroupSize } );

        ICPProperties props
        {
            .method = method,
            .iterLimit = 30
        };
        icp.setParams( props );
        auto newXfs = icp.calculateTransformations();
        EXPECT_EQ( newXfs[ObjId( 2 )], AffineXf3f{} );
        std::cout << icp.getStatusInfo() << '\n';

        auto newXf0 = newXfs[ObjId( 0 )];
        EXPECT_LT( ( newXf0.A - Matrix3f::identity() ).norm(), eps );
        EXPECT_LT( newXf0.b.length(), eps );

        auto newXf1 = newXfs[ObjId( 1 )];
        EXPECT_LT( ( newXf1.A - Matrix3f::identity() ).norm(), eps );
        EXPECT_LT( newXf1.b.length(), eps );
    };

    for ( int maxGroupSize : { 0, 1, 2 } )
    {
        std::cout << "running Point-to-Plane method, maxGroupSize=" << maxGroupSize << "\n";
        run( ICPMethod::PointToPlane, maxGroupSize, 1e-6f );

        std::cout << "running Point-to-Point method, maxGroupSize=" << maxGroupSize << "\n";
        run( ICPMethod::PointToPoint, maxGroupSize, 1e-3f );

        std::cout << "running Combined method, maxGroupSize=" << maxGroupSize << "\n";
        run( ICPMethod::Combined, maxGroupSize, 1e-6f );
    }
}

TEST( MRMesh, MultiwayICPSeparateFarPairs )
{
    // second object has the same box as the first one and two more boxes far away
    const Vector3f size( 1.0f, 0.8f, 0.6f );
    auto box = makeCube( size, -0.5f * size );
    auto boxes = box;
    boxes.addMesh( makeCube( size, Vector3f( 5, 0, 0 ) ) );
    boxes.addMesh( makeCube( size, Vector3f( 0, 5, 0 ) ) );
    // only vertices are sampled
    for ( auto * mesh : { &box, &boxes } )
        subdivideMesh( *mesh, { .maxEdgeLen = 0.05f, .maxEdgeSplits = 100000, .maxDeviationAfterFlip = 1e-4f } );
    const auto xf = AffineXf3f( Matrix3f::rotation( Vector3f( 1, 1, 0 ).normalized(), 0.1f ), Vector3f( 0.03f, -0.03f, 0.02f ) );

    for ( int maxGroupSize : { 0, 1 } )
    {
        for ( auto method : { ICPMethod::PointToPlane, ICPMethod::PointToPoint, ICPMethod::Combined } )
        {
            ICPObjects objs;
            objs.push_back( { box, xf } );
            objs.push_back( { boxes, AffineXf3f{} } );
            MultiwayICP icp( objs, MultiwayICPSamplingParameters{ .samplingVoxelSize = 0.05f, .maxGroupSize = maxGroupSize } );
            icp.setParams( { .method = method, .distThresholdSq = 100, .iterLimit = 40 } );
            const auto newXf = icp.calculateTransformations()[ObjId( 0 )];
            EXPECT_LT( ( newXf.A - Matrix3f::identity() ).norm(), 1e-3f );
            EXPECT_LT( newXf.b.length(), 1e-3f );
        }
    }
}

TEST( MRMesh, MultiwayICPShiftedSlab )
{
    // only the pairs on small side faces show the shift, see ICPShiftedSlab
    const Vector3f size( 1.0f, 0.9f, 0.3f );
    auto slab = makeCube( size, -0.5f * size );
    subdivideMesh( slab, { .maxEdgeLen = 0.05f, .maxEdgeSplits = 100000, .maxDeviationAfterFlip = 1e-4f } ); // only vertices are sampled
    const auto xf = AffineXf3f::linear( Matrix3f::rotation( Vector3f( 1, 2, 3 ).normalized(), 1.0f ) );

    for ( int maxGroupSize : { 0, 1, 2 } )
    {
        for ( auto method : { ICPMethod::PointToPlane, ICPMethod::PointToPoint, ICPMethod::Combined } )
        {
            ICPObjects objs;
            objs.push_back( { slab, xf * AffineXf3f::translation( Vector3f( 0.05f, 0, 0 ) ) } );
            objs.push_back( { slab, xf * AffineXf3f::translation( Vector3f( 0, 0.05f, 0 ) ) } );
            objs.push_back( { slab, xf } );
            MultiwayICP icp( objs, MultiwayICPSamplingParameters{ .samplingVoxelSize = 0.05f, .maxGroupSize = maxGroupSize } );
            icp.setParams( { .method = method, .farDistMin = 0.1f, .iterLimit = 60 } );
            const auto newXfs = icp.calculateTransformations();
            for ( ObjId i( 0 ); i < 2; ++i )
            {
                const auto newXf = xf.inverse() * newXfs[i];
                EXPECT_LT( ( newXf.A - Matrix3f::identity() ).norm(), 5e-3f );
                EXPECT_LT( newXf.b.length(), 5e-3f );
            }
        }
    }
}

} //namespace MR
