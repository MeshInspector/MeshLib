#include <MRViewer/MRViewport.h>
#include <MRMesh/MRCube.h>
#include <MRMesh/MRMesh.h>
#include <MRMesh/MRBitSet.h>
#include <MRMesh/MRConstants.h>
#include <gtest/gtest.h>

namespace MR
{

TEST( MRViewer, FindCameraLookingFaces )
{
    // the camera looks at the cube from its (+X,+Y,+Z) corner, and they are located on different sides of the world origin
    const Vector3f toCamera( 1, 1, 1 );
    const Vector3f center( -300, 0, 0 );
    Viewport viewport;
    viewport.cameraLookAlong( -toCamera, Vector3f( -1, -1, 2 ) );
    viewport.setCameraPoint( center + 100.f * toCamera );

    const Mesh cube = makeCube();
    for ( const auto& meshToWorld : {
        AffineXf3f::translation( center ),
        AffineXf3f::translation( center ) * AffineXf3f::linear( Matrix3f::rotation( Vector3f::plusX(), PI2_F ) * Matrix3f::scale( 1.f, 2.f, 3.f ) ) } )
    {
        // three sides of the cube are turned to the camera
        FaceBitSet expected( cube.topology.faceSize() );
        for ( auto f : cube.topology.getValidFaces() )
            if ( dot( meshToWorld.A * cube.normal( f ), toCamera ) > 0 )
                expected.set( f );
        EXPECT_EQ( expected.count(), 6u );

        for ( bool orthographic : { true, false } )
        {
            auto params = viewport.getParameters();
            params.orthographic = orthographic;
            viewport.setParameters( params );
            viewport.setupView();
            EXPECT_EQ( viewport.findCameraLookingFaces( cube, meshToWorld ), expected );
        }
    }
}

TEST( MRViewer, ProjectFarFromWorldOrigin )
{
    // typical georeferenced coordinates in meters, where the distance between neighbor float values is 0.25 along Y
    const Vector3f farCenter( 323142.875f, 3135387.f, 826.125f );
    for ( bool orthographic : { true, false } )
    {
        Viewport nearViewport, farViewport;
        for ( auto [viewport, center] : { std::pair( &nearViewport, Vector3f() ), std::pair( &farViewport, farCenter ) } )
        {
            viewport->setViewportRect( ViewportRectangle( { 0, 0 }, { 1000, 1000 } ) );
            viewport->cameraLookAlong( Vector3f( 1, 1, -1 ), Vector3f( 1, 1, 2 ) );
            auto params = viewport->getParameters();
            params.orthographic = orthographic;
            params.cameraZoom = 0.3f;
            params.cameraTranslation = -center;
            viewport->setParameters( params );
            viewport->setupView();
        }

        for ( const auto& shift : { Vector3f(), Vector3f( 1, 2, -1 ), Vector3f( -2, 0.25f, 3 ), Vector3f( 3, -1.75f, 0.5f ) } )
        {
            const auto nearPixel = nearViewport.projectToViewportSpace( shift );
            const auto farPixel = farViewport.projectToViewportSpace( farCenter + shift );
            EXPECT_LT( ( nearPixel - farPixel ).length(), 0.01f );
            EXPECT_LT( ( nearViewport.worldToCameraSpace( shift ) - farViewport.worldToCameraSpace( farCenter + shift ) ).length(), 1e-4f );
            EXPECT_LE( ( farViewport.unprojectFromViewportSpace( farPixel ) - ( farCenter + shift ) ).length(), 0.3f );
        }
        EXPECT_LE( ( farViewport.getCameraPoint() - farCenter - nearViewport.getCameraPoint() ).length(), 0.3f );
    }
}

} //namespace MR
