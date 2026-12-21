#include <MRIOExtras/MRNesting3mfExport.h>
#ifndef MRIOEXTRAS_NO_XML
#include <MRIOExtras/MR3mf.h>
#include <MRMesh/MRMesh.h>
#include <MRMesh/MRObjectLines.h>
#include <MRMesh/MRObjectsAccess.h>
#include <MRMesh/MRPolyline.h>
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

} //namespace MR
#endif
