#include <MRIOExtras/MRNesting3mfExport.h>
#ifndef MRIOEXTRAS_NO_XML
#include <MRIOExtras/MR3mf.h>
#include <MRMesh/MRMesh.h>
#include <MRMesh/MRMeshProject.h>
#include <MRMesh/MRObjectLines.h>
#include <MRMesh/MRObjectMesh.h>
#include <MRMesh/MRObjectsAccess.h>
#include <MRMesh/MRPolyline.h>
#include <MRMesh/MRRegionBoundary.h>
#include <MRMesh/MRTorus.h>
#include <MRMesh/MRUniqueTemporaryFolder.h>
#include <gtest/gtest.h>

namespace MR
{

TEST( MRIOExtras, Nesting3mfSlices )
{
    const auto torus = makeTorus( 10.f, 2.f, 16, 8 );
    Nesting::Nesting3mfParams params;
    params.meshes = { { &torus, AffineXf3f{} } };

    UniqueTemporaryFolder folder;
    ASSERT_TRUE( bool( folder ) );
    const auto path = folder / "nest.3mf";
    for ( float maxError : { 0.f, 0.01f } ) // without and with slice decimation
    {
        SCOPED_TRACE( maxError );
        params.decimateMaxError = maxError;
        auto exported = Nesting::exportNesting3mf( path, params );
        ASSERT_TRUE( exported.has_value() ) << exported.error();
        auto loaded = deserializeObjectTreeFrom3mf( path );
        ASSERT_TRUE( loaded.has_value() ) << loaded.error();

        const auto slices = getAllObjectsInTree<ObjectLines>( *loaded->obj );
        ASSERT_EQ( slices.size(), 1 );
        // 4 slices of the torus, each has the inner and the outer circle
        EXPECT_EQ( slices[0]->polylinePtr()->contours().size(), 8 );
    }
}

TEST( MRIOExtras, Nesting3mfFullMeshes )
{
    const auto closed = makeTorus( 10.f, 2.f, 16, 8 );
    auto open = closed;
    open.deleteFaces( getIncidentFaces( open.topology, VertBitSet( 1, true ) ) ); // vertex 0 gets invalid
    const AffineXf3f rotXf( Matrix3f::rotation( Vector3f( 1, 1, 0 ).normalized(), 0.5f ), Vector3f( 30, 20, 5 ) );
    const AffineXf3f mirrorXf( Matrix3f::scale( -1, 1, 1 ), Vector3f( -30, 0, 0 ) );

    Nesting::Nesting3mfParams params;
    params.meshes = { { &closed, rotXf }, { &closed, mirrorXf }, { &open, rotXf } };
    params.fullMeshes = true;

    UniqueTemporaryFolder folder;
    ASSERT_TRUE( bool( folder ) );
    const auto path = folder / "nest.3mf";
    auto exported = Nesting::exportNesting3mf( path, params );
    ASSERT_TRUE( exported.has_value() ) << exported.error();
    auto loaded = deserializeObjectTreeFrom3mf( path );
    ASSERT_TRUE( loaded.has_value() ) << loaded.error();

    const auto objs = getAllObjectsInTree<ObjectMesh>( *loaded->obj );
    ASSERT_EQ( objs.size(), params.meshes.size() );
    for ( ObjId i( 0 ); i < params.meshes.size(); ++i )
    {
        const auto& src = *params.meshes[i].mesh;
        const auto& srcXf = params.meshes[i].xf;
        const auto& res = *objs[i]->meshPtr();
        const auto resXf = objs[i]->worldXf();
        EXPECT_EQ( res.topology.numValidFaces(), src.topology.numValidFaces() );
        ASSERT_EQ( res.topology.numValidVerts(), src.topology.numValidVerts() );
        VertId resV( 0 );
        for ( auto v : src.topology.getValidVerts() )
            EXPECT_LT( distance( resXf( res.points[resV++] ), srcXf( src.points[v] ) ), 1e-4f );
        EXPECT_NEAR( res.area(), src.area(), 1e-4 * src.area() );
        // triangles stay outward, also after the mirroring transform
        EXPECT_NEAR( res.volume(), src.volume(), 1e-4 * std::abs( src.volume() ) );
    }
}

// with decimation, the mesh is decimated instead of the slices, so the slices are its exact sections
TEST( MRIOExtras, Nesting3mfFullMeshesDecimated )
{
    const auto torus = makeTorus( 10.f, 2.f, 64, 32 );
    Nesting::Nesting3mfParams params;
    params.meshes = { { &torus, AffineXf3f{} } };
    params.decimateMaxError = 0.05f;
    params.fullMeshes = true;

    UniqueTemporaryFolder folder;
    ASSERT_TRUE( bool( folder ) );
    const auto path = folder / "nest.3mf";
    auto exported = Nesting::exportNesting3mf( path, params );
    ASSERT_TRUE( exported.has_value() ) << exported.error();
    auto loaded = deserializeObjectTreeFrom3mf( path );
    ASSERT_TRUE( loaded.has_value() ) << loaded.error();

    const auto meshes = getAllObjectsInTree<ObjectMesh>( *loaded->obj );
    const auto slices = getAllObjectsInTree<ObjectLines>( *loaded->obj );
    ASSERT_EQ( meshes.size(), 1 );
    ASSERT_EQ( slices.size(), 1 );
    const auto& mesh = *meshes[0]->meshPtr();
    EXPECT_LT( mesh.topology.numValidFaces(), torus.topology.numValidFaces() );
    const auto sliceToMesh = meshes[0]->worldXf().inverse() * slices[0]->worldXf();
    for ( const auto& p : slices[0]->polylinePtr()->points )
        EXPECT_LT( findProjection( sliceToMesh( p ), mesh ).distSq, sqr( 2e-3f ) ); // slice coordinates are rounded to 1e-3
}

} //namespace MR
#endif
