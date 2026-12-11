#include <MRMesh/MRFixSelfIntersections.h>
#include <MRMesh/MRMesh.h>
#include <MRMesh/MRTorus.h>
#include <MRMesh/MRBitSet.h>
#include <MRMesh/MRUVSphere.h>
#include <MRMesh/MRMeshComponents.h>
#include <MRMesh/MRAffineXf3.h>
#include <MRMesh/MRMeshCollide.h>
#include <MRMesh/MRConstants.h>
#include <MRMesh/MRVector2.h>
#include <gtest/gtest.h>

namespace MR
{

TEST( MRMesh, FixSelfIntersections )
{
    Mesh mesh = makeTorusWithSelfIntersections( 1.0f, 0.2f, 32, 16 );
    EXPECT_EQ( mesh.topology.getValidFaces().count(), 1024 );

    auto intersections = SelfIntersections::getFaces( mesh, false );
    EXPECT_TRUE( intersections.has_value() );
    EXPECT_EQ( intersections->count(), 128 );

    SelfIntersections::Settings settings;
    settings.method = SelfIntersections::Settings::Method::CutAndFill;
    settings.touchIsIntersection = false;
    EXPECT_TRUE( SelfIntersections::fix( mesh, settings ).has_value() );

    EXPECT_TRUE( mesh.topology.getValidFaces().count() == 1194
              || mesh.topology.getValidFaces().count() == 1196 ); //on some macOS Arm runners in Debug mode

    intersections = SelfIntersections::getFaces( mesh, false );
    EXPECT_TRUE( intersections.has_value() );
    EXPECT_EQ( intersections->count(), 0 );
}

// A sphere with the cap above z = 0.6 moved down through its bottom crosses itself along two closed curves. The largest part between them
// is the ring bounded by the band of the sphere and by the surface that the moved cap pulls inside it. Method::SelfBoolean keeps this part
// of the closed mesh, of the mesh with a hole away from the curves, which stays as it was, and of the mesh with a hole across them;
// another part of the mesh without self-intersections keeps its faces, and two parts that collide are united. With `perComponent`,
// two components are fixed in a new mesh, and another component that crosses one of them stays as it is. Of the parts of the moved cap
// the one with the largest volume is kept, not the one with the largest area, while of the parts of an open sheet folded into a closed box
// the sheet is kept, which has the largest area and almost no volume.
TEST( MRMesh, FixSelfIntersectionsSelfBoolean )
{
    auto closed = makeUVSphere( 1.0f, 32, 32 );
    for ( auto& p : closed.points )
        if ( p.z > 0.6f )
            p += Vector3f( 0.1f, 0.05f, -1.7f );
    closed.invalidateCaches();
    // without the faces with centers in the ball
    auto withHole = [&] ( const Vector3f& center, float radius )
    {
        auto mesh = closed;
        FaceBitSet hole( mesh.topology.faceSize() );
        for ( auto f : mesh.topology.getValidFaces() )
            if ( ( mesh.triCenter( f ) - center ).length() < radius )
                hole.set( f );
        mesh.deleteFaces( hole );
        return mesh;
    };
    SelfIntersections::Settings settings;
    settings.method = SelfIntersections::Settings::Method::SelfBoolean;
    const float ringVolume = 0.945f;
    FaceMap new2Old; // of the last fixAndCheck
    auto fixAndCheck = [&] ( Mesh& mesh )
    {
        const auto in = mesh;
        auto withMap = settings;
        withMap.new2Old = &new2Old;
        EXPECT_TRUE( SelfIntersections::getFaces( mesh, false )->any() );
        EXPECT_TRUE( SelfIntersections::fix( mesh, withMap ).has_value() );
        EXPECT_TRUE( SelfIntersections::getFaces( mesh, false )->none() );
        EXPECT_TRUE( mesh.topology.checkValidity() );
        // every face lies in the face of the input mesh that it is a part of
        ASSERT_EQ( new2Old.size(), mesh.topology.faceSize() );
        for ( auto f : mesh.topology.getValidFaces() )
        {
            const auto old = new2Old[f];
            ASSERT_TRUE( in.topology.hasFace( old ) );
            EXPECT_LT( std::abs( dot( in.normal( old ), mesh.triCenter( f ) - in.triCenter( old ) ) ), 1e-5f );
        }
    };

    auto mesh = closed;
    fixAndCheck( mesh );
    EXPECT_TRUE( mesh.topology.isClosed() );
    EXPECT_EQ( MeshComponents::getNumComponents( mesh ), 1 );
    EXPECT_NEAR( mesh.volume(), ringVolume, 1e-3f );

    const auto away = withHole( { -1, 0, 0 }, 0.15f );
    const auto awayHole = away.topology.findHoleRepresentiveEdges();
    ASSERT_EQ( awayHole.size(), 1 );
    mesh = away;
    fixAndCheck( mesh );
    const auto fixedHole = mesh.topology.findHoleRepresentiveEdges();
    ASSERT_EQ( fixedHole.size(), 1 );
    EXPECT_EQ( mesh.topology.findLeftBdEdges().count(), away.topology.findLeftBdEdges().count() );
    EXPECT_NEAR( mesh.holePerimeter( fixedHole[0] ), away.holePerimeter( awayHole[0] ), 1e-5f );
    EXPECT_EQ( MeshComponents::getNumComponents( mesh ), 1 );
    EXPECT_NEAR( mesh.volume(), ringVolume, 1e-2f );

    mesh = withHole( { 0.1f, 0.6f, -0.85f }, 0.3f );
    EXPECT_FALSE( mesh.topology.isClosed() );
    fixAndCheck( mesh );
    EXPECT_NEAR( mesh.volume(), ringVolume, 1e-2f );

    // a mesh without self-intersections stays as it is, and its faces map to themselves
    auto part = makeUVSphere( 0.5f, 16, 16 );
    part.transform( AffineXf3f::translation( { 5, 0, 0 } ) );
    mesh = part;
    settings.new2Old = &new2Old;
    EXPECT_TRUE( SelfIntersections::fix( mesh, settings ).has_value() );
    settings.new2Old = nullptr;
    EXPECT_TRUE( mesh == part );
    ASSERT_EQ( new2Old.size(), part.topology.faceSize() );
    for ( auto f : part.topology.getValidFaces() )
        ASSERT_EQ( new2Old[f], f );

    // as another part, it keeps its faces, and its vertices are only rounded by the cut
    mesh.addMesh( closed );
    fixAndCheck( mesh );
    EXPECT_EQ( MeshComponents::getNumComponents( mesh ), 2 );
    for ( auto f : part.topology.getValidFaces() )
    {
        ASSERT_TRUE( mesh.topology.hasFace( f ) );
        const auto fixedPoints = mesh.getTriPoints( f );
        const auto partPoints = part.getTriPoints( f );
        for ( int i = 0; i < 3; ++i )
            EXPECT_LT( ( fixedPoints[i] - partPoints[i] ).length(), 1e-6f );
    }

    // with perComponent, two components are fixed in a new mesh, without the ids of the deleted faces
    settings.perComponent = true;
    auto moved = closed; // crosses neither the closed mesh nor the part
    moved.transform( AffineXf3f::translation( { 0, 3, 0 } ) );
    mesh = closed;
    mesh.addMesh( moved );
    fixAndCheck( mesh );
    EXPECT_EQ( mesh.topology.faceSize(), mesh.topology.numValidFaces() );
    EXPECT_EQ( MeshComponents::getNumComponents( mesh ), 2 );
    EXPECT_NEAR( mesh.volume(), 2 * ringVolume, 2e-3f );

    // and another component, which crosses the band of the closed mesh, keeps its faces and points, and still crosses the fixed component
    part.transform( AffineXf3f::translation( { -4, 0, 0 } ) );
    mesh = part;
    mesh.addMesh( closed );
    mesh.addMesh( moved );
    fixAndCheck( mesh );
    EXPECT_EQ( MeshComponents::getNumComponents( mesh ), 3 );
    for ( auto f : part.topology.getValidFaces() )
    {
        ASSERT_TRUE( mesh.topology.hasFace( f ) );
        EXPECT_EQ( mesh.getTriPoints( f ), part.getTriPoints( f ) );
    }
    EXPECT_TRUE( findSelfCollidingTrianglesBS( mesh )->any() );
    EXPECT_NEAR( mesh.volume(), part.volume() + 2 * ringVolume, 1e-2f );
    // only the faces of the result map to faces of the input, not the ids of the deleted ones
    EXPECT_EQ( std::count_if( new2Old.begin(), new2Old.end(), [] ( FaceId f ) { return f.valid(); } ), mesh.topology.numValidFaces() );

    // the fix of a component reports its progress and can be canceled, which leaves the mesh as it was
    bool reported = false; // between the search for the self-intersections and the result
    settings.callback = [&] ( float p ) { reported = reported || ( p > 0.25f && p < 0.85f ); return p < 0.5f; };
    mesh = closed;
    EXPECT_FALSE( SelfIntersections::fix( mesh, settings ).has_value() );
    EXPECT_TRUE( reported );
    EXPECT_TRUE( mesh == closed );
    settings.callback = {};
    settings.perComponent = false;

    // two colliding spheres, none of which collides with itself: without the lens that two unit balls have in common
    const Vector3f shift( 0.9f, 0.3f, 0.1f );
    mesh = makeUVSphere( 1.0f, 32, 32 );
    const auto sphereVolume = mesh.volume();
    part = mesh;
    part.transform( AffineXf3f::translation( shift ) );
    mesh.addMesh( part );
    EXPECT_TRUE( SelfIntersections::getFaces( mesh, false )->none() );
    EXPECT_TRUE( SelfIntersections::fix( mesh, settings ).has_value() );
    EXPECT_TRUE( findSelfCollidingTrianglesBS( mesh )->none() );
    EXPECT_TRUE( mesh.topology.isClosed() );
    EXPECT_EQ( MeshComponents::getNumComponents( mesh ), 1 );
    const float d = shift.length();
    EXPECT_NEAR( mesh.volume(), 2 * sphereVolume - PI * ( 4 + d ) * ( 2 - d ) * ( 2 - d ) / 12, 0.05 );

    // with the cap above z = 0.4 moved down by 1.2, the part with the largest area (8.6) has volume 0.2, and another part with volume 0.85 is kept
    mesh = makeUVSphere( 1.0f, 32, 32 );
    for ( auto& p : mesh.points )
        if ( p.z > 0.4f )
            p += Vector3f( 0.1f, 0.05f, -1.2f );
    mesh.invalidateCaches();
    fixAndCheck( mesh );
    EXPECT_NEAR( mesh.volume(), 0.8515f, 1e-3f );

    // the open sheet z = 0 from r = 10 to 1 about the z axis, folded down into a box whose wall r = 2 goes up through the sheet to a hat z = 0.1
    const Vector2f profile[] = { { 10, 0 }, { 2.5f, 0 }, { 1, 0 }, { 1, -1 }, { 2, -1 }, { 2, 0.1f } }; // (r, z)
    const int n = 32, rings = int( std::size( profile ) );
    auto v = [&] ( int k, int j ) { return VertId( k < rings ? k * n + j % n : rings * n ); }; // the last vertex is on the axis
    VertCoords points;
    Triangulation t;
    for ( int k = 0; k < rings; ++k )
        for ( int j = 0; j < n; ++j )
        {
            const float a = 2 * PI_F * ( float( j ) + 0.29f * float( k ) ) / float( n ); // turned per ring: no edges cross at a point
            points.emplace_back( profile[k].x * std::cos( a ), profile[k].x * std::sin( a ), profile[k].y );
            t.push_back( { v( k, j ), v( k, j + 1 ), v( k + 1, j + 1 ) } );
            if ( k + 1 < rings )
                t.push_back( { v( k, j ), v( k + 1, j + 1 ), v( k + 1, j ) } );
        }
    points.emplace_back( 0, 0, 0.1f );
    const auto sheet = Mesh::fromTriangles( std::move( points ), t );
    for ( bool perComponent : { false, true } )
    {
        settings.perComponent = perComponent;
        mesh = sheet;
        fixAndCheck( mesh );
        EXPECT_EQ( mesh.topology.findNumHoles(), 1 );
        EXPECT_EQ( MeshComponents::getNumComponents( mesh ), 1 );
        EXPECT_NEAR( mesh.area(), 313.41f, 0.01f ); // the sheet with the hat, not the closed box (area 37.5, volume 9.4)
    }
}

} //namespace MR
