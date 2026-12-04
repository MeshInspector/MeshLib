#ifndef MESHLIB_NO_VOXELS
#include "MRVoxels/MRObjectVoxels.h"
#include "MRMesh/MRConstants.h"

#include <gtest/gtest.h>

namespace MR
{

TEST( MRVoxels, ObjectVoxelsChangeLengthUnits )
{
    SimpleVolumeMinMax vol;
    vol.dims = { 2, 2, 2 };
    vol.voxelSize = { 0.001f, 0.002f, 0.003f };
    vol.data = { 0, 1, 0, 1, 0, 1, 0, 1 };
    vol.min = 0;
    vol.max = 1;

    auto voxels = std::make_shared<ObjectVoxels>();
    voxels->construct( vol );
    const AffineXf3f xf( Matrix3f::rotation( Vector3f::plusZ(), PI2_F ), Vector3f( 0.01f, 0.02f, 0.03f ) );
    voxels->setXf( xf );

    auto child = std::make_shared<Object>();
    child->setXf( AffineXf3f::translation( Vector3f( 0.04f, 0, 0 ) ) );
    voxels->addChild( child );

    voxels->changeLengthUnits( 1000 );

    const auto voxelSize = voxels->vdbVolume().voxelSize;
    EXPECT_NEAR( voxelSize.x, 1, 1e-5f );
    EXPECT_NEAR( voxelSize.y, 2, 1e-5f );
    EXPECT_NEAR( voxelSize.z, 3, 1e-5f );
    EXPECT_EQ( voxels->xf().A, xf.A );
    EXPECT_NEAR( ( voxels->xf().b - Vector3f( 10, 20, 30 ) ).length(), 0, 1e-4f );
    EXPECT_NEAR( ( child->xf().b - Vector3f( 40, 0, 0 ) ).length(), 0, 1e-4f );
    EXPECT_EQ( child->xf().A, Matrix3f::scale( 1000 ) ); // plain object keeps its data in the old units
}

} //namespace MR

#endif //!MESHLIB_NO_VOXELS
