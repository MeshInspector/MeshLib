#include <MRViewer/MRViewport.h>
#include <MRViewer/MRSelectScreenLasso.h>
#include <MRMesh/MRCube.h>
#include <MRMesh/MRMesh.h>
#include <MRMesh/MRBitSet.h>
#include <MRMesh/MRConstants.h>
#include <MRMesh/MRLine3.h>
#include <MRMesh/MRObjectMesh.h>
#include <MRMesh/MRObjectPoints.h>
#include <MRMesh/MRPointCloud.h>
#include <MRMesh/MRUVSphere.h>
#include <gtest/gtest.h>

namespace MR
{

namespace
{

// typical georeferenced coordinates in meters, where the distance between neighbor float values is 0.25 along Y
const Vector3f farCenter( 323142.875f, 3135387.f, 826.125f );

constexpr float testZoom = 0.3f;

void setupTestCamera( Viewport& viewport, const Vector3f& center, bool orthographic )
{
    viewport.setViewportRect( ViewportRectangle( { 0, 0 }, { 1000, 1000 } ) );
    viewport.cameraLookAlong( Vector3f( 1, 1, -1 ), Vector3f( 1, 1, 2 ) );
    auto params = viewport.getParameters();
    params.orthographic = orthographic;
    params.cameraZoom = testZoom;
    params.cameraTranslation = -center;
    viewport.setParameters( params );
    viewport.setupView();
}

// keeps the clipping plane in the space of the object instead of drawing
class ClippingPlaneCatcher : public ObjectMesh
{
public:
    mutable Plane3d plane;
    bool render( const ModelRenderParams& params ) const override
    {
        plane = invTransformed( Plane3d( params.clipPlane ), AffineXf3d( AffineXf3f( params.modelMatrix ) ) );
        return true;
    }
};

} // anonymous namespace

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
    for ( bool orthographic : { true, false } )
    {
        Viewport nearViewport, farViewport;
        setupTestCamera( nearViewport, Vector3f(), orthographic );
        setupTestCamera( farViewport, farCenter, orthographic );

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

TEST( MRViewer, ClippingPlaneFarFromWorldOrigin )
{
    // the tilted plane must not move relative to the object, when the camera moves
    const auto plane = Plane3f::fromDirAndPt( Vector3f( 1, 2, 3 ).normalized(), farCenter );
    const auto expectedD = double( plane.d ) - dot( Vector3d( plane.n ), Vector3d( farCenter ) );
    const ClippingPlaneCatcher object;
    for ( int i = 0; i < 20; ++i )
    {
        Viewport viewport;
        setupTestCamera( viewport, farCenter + Vector3f( 0.7f * i, -1.25f * i, 0.3f * i ), true );
        viewport.setClippingPlane( plane );
        EXPECT_TRUE( viewport.draw( object, AffineXf3f::translation( farCenter ) ) );
        EXPECT_NEAR( object.plane.d, expectedD, 1e-5 );
    }
}

TEST( MRViewer, RotateAroundPivot )
{
    struct Case { Vector3f center; bool compensateRotation; float cameraEps; };
    // far from world origin camera translation is rounded to 0.25, and compensateRotation is not checked since the center of the empty scene is too far
    for ( const auto& [center, compensateRotation, cameraEps] : { Case{ {}, false, 1e-5f }, Case{ {}, true, 1e-5f }, Case{ farCenter, false, 0.3f * testZoom } } )
    {
        const auto pivot = center + Vector3f( 1, -2, 0.5f );
        for ( bool orthographic : { true, false } )
        {
            Viewport viewport;
            setupTestCamera( viewport, center, orthographic );
            const auto pivotInCamera = viewport.worldToCameraSpace( pivot );
            viewport.cameraRotateAround( Line3f( pivot, Vector3f( 1, 1, 1 ) ), 0.7f );
            viewport.setupView();
            EXPECT_LT( ( viewport.worldToCameraSpace( pivot ) - pivotInCamera ).length(), cameraEps );

            setupTestCamera( viewport, center, orthographic );
            auto params = viewport.getParameters();
            params.rotationMode = Viewport::Parameters::RotationCenterMode::Static;
            params.staticRotationPivot = pivot;
            params.compensateRotation = compensateRotation;
            viewport.setParameters( params );

            const auto pivotPixel = viewport.projectToViewportSpace( pivot );
            const auto distToSceneCenter = viewport.getCameraPoint().length();
            viewport.setRotation( true );
            for ( int i = 0; i < 5; ++i )
            {
                viewport.transformView( AffineXf3f::linear( Matrix3f::rotation( Vector3f( 1, 2, 3 ), 0.1f ) ) );
                viewport.setupView();
                if ( compensateRotation )
                {
                    // the pivot can move only along the view ray to keep the distance from the camera to scene center
                    const auto shift = viewport.projectToViewportSpace( pivot ) - pivotPixel;
                    EXPECT_LT( Vector2f( shift.x, shift.y ).length(), 0.05f );
                    EXPECT_NEAR( viewport.getCameraPoint().length(), distToSceneCenter, 1e-3f );
                }
                else
                {
                    EXPECT_LT( ( viewport.worldToCameraSpace( pivot ) - pivotInCamera ).length(), cameraEps );
                }
            }
        }
    }
}

TEST( MRViewer, LassoFarFromWorldOrigin )
{
    // sphere with outside normals, which is large enough to have the projections of neighbor points in different pixels
    const auto mesh = std::make_shared<Mesh>( makeUVSphere( 2.0f, 200, 200 ) );
    const auto cloud = std::make_shared<PointCloud>();
    cloud->points = mesh->points;
    cloud->validPoints = mesh->topology.getValidVerts();
    for ( auto v : cloud->validPoints )
        cloud->normals.autoResizeSet( v, mesh->normal( v ) );
    ObjectMesh objMesh;
    objMesh.setMesh( mesh );
    ObjectPoints objPoints;
    objPoints.setPointCloud( cloud );

    // select the square in the middle of the viewport
    BitSet pixels( 1000 * 1000 );
    for ( int y = 450; y < 550; ++y )
        for ( int x = 450; x < 550; ++x )
            pixels.set( x + 1000 * y );

    // the object is shifted from the point the camera looks at, and the shift is represented exactly near farCenter
    const Vector3f shift( 0.5f, -1, 0.25f );
    const auto rotation = Matrix3f::rotation( Vector3f( 1, 2, 3 ), 0.7f );

    for ( bool orthographic : { true, false } )
    {
        VertBitSet nearVerts;
        FaceBitSet nearFaces;
        for ( const auto& center : { Vector3f(), farCenter } )
        {
            Viewport viewport;
            setupTestCamera( viewport, center, orthographic );
            const AffineXf3f xf( rotation, center + shift );
            objMesh.setXf( xf );
            objPoints.setXf( xf );
            const auto verts = findVertsInViewportArea( viewport, pixels, objPoints, false );
            const auto faces = findIncidentFaces( viewport, pixels, objMesh, true, false );
            if ( center == Vector3f() )
            {
                nearVerts = verts;
                nearFaces = faces;
                EXPECT_GT( nearVerts.count(), 10u );
                EXPECT_GT( nearFaces.count(), 10u );
                // back side is not selected
                for ( auto v : nearVerts )
                {
                    const auto toCamera = orthographic ? viewport.getBackwardDirection() : viewport.getCameraPoint() - xf( cloud->points[v] );
                    EXPECT_GT( dot( rotation * cloud->normals[v], toCamera ), -1e-4f );
                }
            }
            else
            {
                EXPECT_EQ( verts, nearVerts );
                EXPECT_EQ( faces, nearFaces );
            }
        }
    }
}

TEST( MRViewer, LassoNonUniformScale )
{
    const auto mesh = std::make_shared<Mesh>( makeUVSphere( 1.0f, 50, 50 ) );
    ObjectMesh objMesh;
    objMesh.setMesh( mesh );
    objMesh.setXf( AffineXf3f::linear( Matrix3f::scale( 1.f, 1.f, 3.f ) ) );

    BitSet pixels( 1000 * 1000 );
    pixels.set();

    for ( bool orthographic : { true, false } )
    {
        Viewport viewport;
        setupTestCamera( viewport, Vector3f(), orthographic );
        const auto faces = findIncidentFaces( viewport, pixels, objMesh, false, false );
        EXPECT_GT( faces.count(), 10u );
        EXPECT_TRUE( ( faces - viewport.findCameraLookingFaces( *mesh, objMesh.worldXf() ) ).none() );
    }
}

TEST( MRViewer, LassoLargeTriangleBeyondFarPlane )
{
    Viewport viewport;
    setupTestCamera( viewport, Vector3f(), false );

    // makes the triangle from the points in camera space, where the near plane is at z=-1 and the far plane is at z=-100
    auto makeTriangle = [&]( const Vector3f& a, const Vector3f& b, const Vector3f& c )
    {
        VertCoords points;
        for ( const auto& p : { a, b, c } )
            points.push_back( viewport.getCameraPoint() + ( p.x * viewport.getRightDirection() + p.y * viewport.getUpDirection() + p.z * viewport.getBackwardDirection() ) / testZoom );
        auto res = std::make_shared<ObjectMesh>();
        res->setMesh( std::make_shared<Mesh>( Mesh::fromTriangles( std::move( points ), { { 0_v, 1_v, 2_v } } ) ) );
        return res;
    };

    // the square inside the projection of the near part of the first triangle
    BitSet pixels( 1000 * 1000 );
    for ( int y = 600; y < 650; ++y )
        for ( int x = 510; x < 560; ++x )
            pixels.set( x + 1000 * y );

    // all vertices are in front of the camera, two of them are beyond the far plane
    const auto inFront = makeTriangle( { 0, -0.5f, -3 }, { -60, -0.5f, -150 }, { 60, -0.5f, -150 } );
    EXPECT_EQ( findIncidentFaces( viewport, pixels, *inFront, false, true ).count(), 1u );

    // one vertex is behind the camera, the others are beyond the far plane
    pixels.set();
    const auto crossing = makeTriangle( { 0, -1, 50 }, { -300, -1, -150 }, { 300, -1, -150 } );
    EXPECT_EQ( findIncidentFaces( viewport, pixels, *crossing, false, true ).count(), 1u );

    // the triangles entirely beyond the far plane are not selected
    for ( bool orthographic : { true, false } )
    {
        setupTestCamera( viewport, Vector3f(), orthographic );
        const auto beforeFar = makeTriangle( { -50, -50, -90 }, { 50, -50, -90 }, { 0, 50, -90 } );
        EXPECT_EQ( findIncidentFaces( viewport, pixels, *beforeFar, false, true ).count(), 1u );
        const auto beyondFar = makeTriangle( { -50, -50, -150 }, { 50, -50, -150 }, { 0, 50, -150 } );
        EXPECT_EQ( findIncidentFaces( viewport, pixels, *beyondFar, false, true ).count(), 0u );
    }
}

TEST( MRViewer, LassoInsideObject )
{
    // the camera is in the center of the sphere
    const auto mesh = std::make_shared<Mesh>( makeUVSphere( 20.0f, 50, 50 ) );
    const auto cloud = std::make_shared<PointCloud>();
    cloud->points = mesh->points;
    cloud->validPoints = mesh->topology.getValidVerts();
    ObjectMesh objMesh;
    objMesh.setMesh( mesh );
    ObjectPoints objPoints;
    objPoints.setPointCloud( cloud );

    BitSet pixels( 1000 * 1000 );
    pixels.set();

    Viewport viewport;
    setupTestCamera( viewport, Vector3f(), false );
    viewport.setCameraPoint( Vector3f() );
    viewport.setupView();

    // nothing behind the camera is selected
    const auto verts = findVertsInViewportArea( viewport, pixels, objPoints, true );
    EXPECT_GT( verts.count(), 10u );
    for ( auto v : verts )
        EXPECT_LT( dot( cloud->points[v], viewport.getBackwardDirection() ), 0.0f );
    const auto faces = findIncidentFaces( viewport, pixels, objMesh, false, true );
    EXPECT_GT( faces.count(), 10u );
    for ( auto f : faces )
        EXPECT_LT( dot( mesh->triCenter( f ), viewport.getBackwardDirection() ), 0.0f );
}

} //namespace MR
