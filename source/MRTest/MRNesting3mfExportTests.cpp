#include <MRIOExtras/MRNesting3mfExport.h>
#ifndef MRIOEXTRAS_NO_XML
#include <MRIOExtras/MR3mf.h>
#include <MRMesh/MRMesh.h>
#include <MRMesh/MRObjectLines.h>
#include <MRMesh/MRObjectMesh.h>
#include <MRMesh/MRObjectsAccess.h>
#include <MRMesh/MRPolyline.h>
#include <MRMesh/MRRegionBoundary.h>
#include <MRMesh/MRTorus.h>
#include <MRMesh/MRUniqueTemporaryFolder.h>
#include <MRMesh/MRZip.h>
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
    std::vector<std::string> modelFiles; // except for slices
    auto unzipped = decompressZip( path, [&] ( const std::string& name, std::vector<char>&& ) -> Expected<void>
    {
        if ( name.ends_with( ".model" ) && !name.starts_with( "2D/" ) )
            modelFiles.push_back( name );
        return {};
    } );
    ASSERT_TRUE( unzipped.has_value() ) << unzipped.error();
    EXPECT_EQ( modelFiles, std::vector<std::string>{ "3D/3dmodel.model" } ); // all meshes are in one file
    auto loaded = deserializeObjectTreeFrom3mf( path );
    ASSERT_TRUE( loaded.has_value() ) << loaded.error();

    const auto objs = getAllObjectsInTree<ObjectMesh>( *loaded->obj );
    ASSERT_EQ( objs.size(), params.meshes.size() );
    // the tolerances below allow for coordinates saved with 3 decimals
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
            EXPECT_LT( distance( resXf( res.points[resV++] ), srcXf( src.points[v] ) ), 1e-3f );
        EXPECT_NEAR( res.area(), src.area(), 1e-3 * src.area() );
        // triangles stay outward, also after the mirroring transform
        EXPECT_NEAR( res.volume(), src.volume(), 1e-3 * std::abs( src.volume() ) );
    }
}

// with decimateFullMeshes, the saved meshes are decimated and the slices stay as without fullMeshes
TEST( MRIOExtras, Nesting3mfFullMeshesDecimated )
{
    const auto torus = makeTorus( 10.f, 2.f, 64, 32 );
    Nesting::Nesting3mfParams params;
    params.meshes = { { &torus, AffineXf3f{} }, { &torus, AffineXf3f::translation( Vector3f( 30, 0, 0 ) ) } };
    params.decimateMaxError = 0.05f;
    params.decimateFullMeshes = true;

    UniqueTemporaryFolder folder;
    ASSERT_TRUE( bool( folder ) );
    const auto exportAndLoad = [&] ( bool fullMeshes, const char* name )
    {
        params.fullMeshes = fullMeshes;
        const auto path = folder / name;
        auto exported = Nesting::exportNesting3mf( path, params );
        EXPECT_TRUE( exported.has_value() ) << exported.error();
        return deserializeObjectTreeFrom3mf( path );
    };
    auto box = exportAndLoad( false, "box.3mf" );
    auto full = exportAndLoad( true, "full.3mf" );
    ASSERT_TRUE( box.has_value() ) << box.error();
    ASSERT_TRUE( full.has_value() ) << full.error();

    const auto boxSlices = getAllObjectsInTree<ObjectLines>( *box->obj );
    const auto fullSlices = getAllObjectsInTree<ObjectLines>( *full->obj );
    ASSERT_EQ( boxSlices.size(), 2 );
    ASSERT_EQ( fullSlices.size(), 2 );
    for ( int i = 0; i < 2; ++i )
        EXPECT_EQ( fullSlices[i]->polylinePtr()->points, boxSlices[i]->polylinePtr()->points );

    const auto meshes = getAllObjectsInTree<ObjectMesh>( *full->obj );
    ASSERT_EQ( meshes.size(), 2 );
    for ( const auto& m : meshes )
    {
        EXPECT_LT( m->meshPtr()->topology.numValidFaces(), torus.topology.numValidFaces() );
        EXPECT_NEAR( m->meshPtr()->volume(), torus.volume(), 0.05 * torus.volume() );
    }
}

// with unscaleFullMeshes, the saved meshes have no scale and the slices stay scaled
TEST( MRIOExtras, Nesting3mfFullMeshesUnscaled )
{
    const auto torus = makeTorus( 10.f, 2.f, 16, 8 );
    const AffineXf3f xf( Matrix3f::rotation( Vector3f( 1, 1, 0 ).normalized(), 0.5f ), Vector3f( 30, 20, 5 ) );
    const auto expandedXf = AffineXf3f::xfAround( Matrix3f::scale( 1.1f, 1.2f, 1.3f ), torus.computeBoundingBox( &xf ).min ) * xf;
    Nesting::Nesting3mfParams params;
    params.meshes = { { &torus, expandedXf }, { &torus, expandedXf * AffineXf3f::linear( Matrix3f::scale( -2, 3, 1 ) ) } };
    params.fullMeshes = true;

    UniqueTemporaryFolder folder;
    ASSERT_TRUE( bool( folder ) );
    const auto path = folder / "nest.3mf";
    VertCoords slicePoints[2][2];
    for ( bool unscale : { false, true } )
    {
        SCOPED_TRACE( unscale );
        params.unscaleFullMeshes = unscale;
        auto exported = Nesting::exportNesting3mf( path, params );
        ASSERT_TRUE( exported.has_value() ) << exported.error();
        auto loaded = deserializeObjectTreeFrom3mf( path );
        ASSERT_TRUE( loaded.has_value() ) << loaded.error();

        const auto objs = getAllObjectsInTree<ObjectMesh>( *loaded->obj );
        const auto slices = getAllObjectsInTree<ObjectLines>( *loaded->obj );
        ASSERT_EQ( objs.size(), 2 );
        ASSERT_EQ( slices.size(), 2 );
        for ( int i = 0; i < 2; ++i )
            slicePoints[unscale][i] = slices[i]->polylinePtr()->points;
        if ( !unscale )
            continue;

        const auto resXf = objs[0]->worldXf();
        for ( auto v : torus.topology.getValidVerts() )
            EXPECT_LT( distance( resXf( objs[0]->meshPtr()->points[v] ), xf( torus.points[v] ) ), 1e-3f );
        // the scale and the mirroring of the part itself: the shape is of the original mesh
        EXPECT_NEAR( objs[1]->meshPtr()->area(), torus.area(), 1e-3 * torus.area() );
        EXPECT_NEAR( objs[1]->meshPtr()->volume(), torus.volume(), 1e-3 * torus.volume() );
        // and the slices are its horizontal sections: its z is proportional to z of the scaled mesh
        const auto& scaledXf = params.meshes.back().xf;
        const auto scaledBox = torus.computeBoundingBox( &scaledXf );
        const auto savedBox = objs[1]->meshPtr()->computeBoundingBox();
        const auto zRatio = scaledBox.size().z / savedBox.size().z;
        for ( auto v : torus.topology.getValidVerts() )
            EXPECT_NEAR( ( objs[1]->meshPtr()->points[v].z - savedBox.min.z ) * zRatio, scaledXf( torus.points[v] ).z - scaledBox.min.z, 5e-3f );
    }
    for ( int i = 0; i < 2; ++i )
    {
        EXPECT_FALSE( slicePoints[0][i].empty() );
        EXPECT_EQ( slicePoints[0][i], slicePoints[1][i] );
    }
}

// a null mesh is allowed with and without fullMeshes
TEST( MRIOExtras, Nesting3mfNullMesh )
{
    Nesting::Nesting3mfParams params;
    params.meshes.resize( 1 );
    UniqueTemporaryFolder folder;
    ASSERT_TRUE( bool( folder ) );
    for ( bool fullMeshes : { false, true } )
    {
        params.fullMeshes = params.decimateFullMeshes = fullMeshes;
        params.decimateMaxError = 0.01f;
        auto exported = Nesting::exportNesting3mf( folder / "nest.3mf", params );
        EXPECT_TRUE( exported.has_value() ) << exported.error();
    }
}

} //namespace MR
#endif
