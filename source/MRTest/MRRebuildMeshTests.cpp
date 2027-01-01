#ifndef MESHLIB_NO_VOXELS
#include <MRMesh/MRAffineXf3.h>
#include <MRMesh/MRBitSet.h>
#include <MRMesh/MRCube.h>
#include <MRMesh/MRFastWindingNumber.h>
#include <MRMesh/MRMesh.h>
#include <MRMesh/MRMatrix3.h>
#include <MRMesh/MRMeshComponents.h>
#include <MRMesh/MRUVSphere.h>
#include <MRVoxels/MRRebuildMesh.h>
#include <gtest/gtest.h>

namespace MR
{

namespace
{

Mesh insideOut( Mesh mesh )
{
    mesh.topology.flipOrientation();
    return mesh;
}

} // anonymous namespace

TEST( MRMesh, RebuildMeshFwnFactory )
{
    Mesh mesh = makeCube();
    const int numFaces = mesh.topology.numValidFaces();

    int numCalls = 0, facesInCall = 0;
    RebuildMeshSettings settings;
    settings.voxelSize = 0.05f;
    settings.fwnFactory = [&] ( const Mesh& m )
    {
        ++numCalls;
        facesInCall = m.topology.numValidFaces();
        return std::make_shared<FastWindingNumber>( m );
    };

    // closed mesh without self-intersections needs no winding numbers
    auto res = rebuildMesh( mesh, settings );
    ASSERT_TRUE( res.has_value() );
    EXPECT_EQ( numCalls, 0 );

    // mesh with a hole: the factory receives the subdivided mesh
    mesh.topology.deleteFace( 0_f );
    mesh.invalidateCaches(); // the tree was built for the closed mesh
    res = rebuildMesh( mesh, settings );
    ASSERT_TRUE( res.has_value() );
    EXPECT_EQ( numCalls, 1 );
    EXPECT_GT( facesInCall, numFaces );
    EXPECT_TRUE( res->topology.isClosed() );
    EXPECT_NEAR( res->volume(), 1.0f, 0.05f );

    // and the input mesh if the subdivision is off
    settings.preSubdivide = false;
    res = rebuildMesh( mesh, settings );
    ASSERT_TRUE( res.has_value() );
    EXPECT_EQ( numCalls, 2 );
    EXPECT_EQ( facesInCall, numFaces - 1 );
}

TEST( MRMesh, RebuildMeshAutoSignMode )
{
    const auto cube = [] ( float size, const Vector3f& center )
    {
        return makeCube( Vector3f::diagonal( size ), center - Vector3f::diagonal( 0.5f * size ) );
    };
    const auto check = [] ( const char* name, const std::vector<Mesh>& parts, float volume, int numComponents, float smoothVoxelSize = 0.11f )
    {
        SCOPED_TRACE( name );
        Mesh mesh;
        for ( const auto& p : parts )
            mesh.addMesh( p );
        // the same mesh as a region of a larger mesh
        Mesh larger = mesh;
        const auto region = larger.topology.getValidFaces();
        larger.addMesh( makeCube( Vector3f::diagonal( 1 ), Vector3f::diagonal( 0.25f ) ) );
        for ( auto mode : { OffsetMode::Standard, OffsetMode::Smooth } )
        {
            for ( const auto& mp : { MeshPart( mesh ), MeshPart( larger, &region ) } )
            {
                if ( mp.region && mode != OffsetMode::Standard )
                    continue; // to save time
                SCOPED_TRACE( int( mode ) * 2 + ( mp.region ? 1 : 0 ) );
                RebuildMeshSettings settings;
                // with size 0.11 no voxels are exactly on hidden triangles, where the distance is zero and HoleWindingRule depends on rounding errors
                settings.voxelSize = mode == OffsetMode::Smooth ? smoothVoxelSize : 0.11f;
                settings.offsetMode = mode;
                settings.decimate = false;
                settings.preSubdivide = false;
                const auto res = rebuildMesh( mp, settings );
                ASSERT_TRUE( res.has_value() ) << res.error();
                EXPECT_TRUE( res->topology.isClosed() );
                EXPECT_NEAR( res->volume(), volume, 0.02f * volume );
                EXPECT_EQ( MeshComponents::getNumComponents( *res ), numComponents );
            }
        }
    };
    const Vector3f o, shift( 3, 0, 0 );
    check( "solid", { cube( 2, o ) }, 8, 1 );
    check( "separate", { cube( 2, o ), cube( 2, shift ) }, 16, 2 );
    check( "cavity", { cube( 2, o ), insideOut( cube( 1, o ) ) }, 7, 2 );
    check( "solid in cavity", { cube( 2, o ), insideOut( cube( 1.5f, o ) ), cube( 1, o ) }, 8 - 3.375f + 1, 3 );
    check( "solid in solid", { cube( 2, o ), cube( 1, o ) }, 8, 1, 0.125f );
    check( "touching", { cube( 2, o ), cube( 2, Vector3f( 2, 0, 0 ) ) }, 16, 1, 0.125f );
    check( "touching inside-out", { cube( 2, o ), insideOut( cube( 2, Vector3f( 2, 0, 0 ) ) ) }, 16, 1, 0.125f );
    check( "overlapping", { cube( 2, o ), cube( 2, Vector3f( 1.03f, 0.3f, 0.3f ) ) }, 16 - 0.97f * 1.7f * 1.7f, 1 );
    check( "inside-out", { insideOut( cube( 2, o ) ) }, 8, 1 );
    check( "inside-out with cavity", { insideOut( cube( 2, o ) ), cube( 1, o ) }, 7, 2 );
    check( "one part inside-out", { cube( 2, o ), insideOut( cube( 2, shift ) ) }, 16, 2 );
    check( "overlapping cavities", { cube( 2, o ), insideOut( cube( 1, o ) ), insideOut( cube( 0.5f, Vector3f( 0.4f, 0.03f, 0.03f ) ) ) }, 7 - 0.15f * 0.25f, 2 );
    check( "cavity with channel", { cube( 2, o ), insideOut( cube( 1.2f, o ) ),
        insideOut( makeCube( Vector3f( 0.5f, 0.5f, 1 ), Vector3f( -0.25f, -0.25f, 0.47f ) ) ) }, 8 - 1.728f - 0.4f * 0.25f, 1 );
    check( "inside-out and overlapping", { cube( 2, o ), cube( 2, Vector3f( 1.03f, 0.3f, 0.3f ) ), insideOut( cube( 2, Vector3f( 0, 4, 0 ) ) ) },
        24 - 0.97f * 1.7f * 1.7f, 2 );

    // the inside-out component is in contact with the others over most of its area
    std::vector<Mesh> grid, plates;
    for ( int x = 0; x < 3; ++x )
        for ( int y = 0; y < 3; ++y )
        {
            auto c = cube( 1, Vector3f( float( x ), float( y ), 0 ) );
            grid.push_back( x == 1 && y == 1 ? insideOut( std::move( c ) ) : std::move( c ) );
        }
    check( "3x3 cubes", grid, 9, 1 );
    for ( int z = 0; z < 3; ++z )
    {
        auto plate = makeCube( Vector3f( 2, 2, 0.5f ), Vector3f( 0, 0, 0.5f * z ) );
        plates.push_back( z == 1 ? insideOut( std::move( plate ) ) : std::move( plate ) );
    }
    check( "plates", plates, 6, 1 );

    const auto sphere = makeUVSphere( 1, 32, 32 );
    check( "sphere and its inside-out copy", { sphere, insideOut( sphere ) }, float( sphere.volume() ), 1 );

    // the inside-out component is in contact with two solids at once
    check( "inside-out on overlapping boxes", { makeCube( Vector3f( 2, 2, 2 ), o ), makeCube( Vector3f( 2, 2, 2 ), Vector3f( 1, 0.5f, 0 ) ),
        insideOut( makeCube( Vector3f( 0.8f, 1.1f, 1 ), Vector3f( 1.1f, 0.7f, 2 ) ) ) }, 13.88f, 1 );
    check( "inside-out on identical cubes", { cube( 2, o ), cube( 2, o ), insideOut( cube( 1, Vector3f( 0, 0, 1.5f ) ) ) }, 9, 1 );

    auto selfCrossing = makeUVSphere( 1, 16, 16 );
    selfCrossing.points[0_v] *= -1.05f;
    check( "self-crossing inside-out", { insideOut( selfCrossing ), cube( 2, shift ) }, 8 + float( selfCrossing.volume() ), 2 );
}

// the neighbors of degenerate triangles lie on one another, but it must not switch to slow HoleWindingRule
TEST( MRMesh, RebuildMeshDegenerateTriangles )
{
    const auto selectedMode = [] ( const Mesh& mesh )
    {
        auto res = SignDetectionMode::Unsigned;
        RebuildMeshSettings settings;
        settings.voxelSize = 0.1f;
        settings.decimate = false;
        settings.preSubdivide = false;
        settings.onSignDetectionModeSelected = [&] ( SignDetectionMode mode ) { res = mode; };
        const auto rebuilt = rebuildMesh( mesh, settings );
        EXPECT_TRUE( rebuilt.has_value() );
        if ( rebuilt )
        {
            EXPECT_NEAR( rebuilt->volume(), mesh.volume(), 0.03f * mesh.volume() );
        }
        return res;
    };

    Mesh mesh = makeUVSphere( 1, 32, 32 );
    EXPECT_EQ( selectedMode( mesh ), SignDetectionMode::ProjectionNormal );
    for ( FaceId f : { 100_f, 700_f, 701_f } )
    {
        const auto e = mesh.topology.edgeWithLeft( f );
        mesh.splitEdge( e, mesh.orgPnt( e ) ); // two triangles with coinciding vertices
    }
    mesh.invalidateCaches();
    EXPECT_EQ( selectedMode( mesh ), SignDetectionMode::ProjectionNormal );

    Mesh separate = mesh;
    separate.addMesh( makeCube( Vector3f::diagonal( 1 ), Vector3f( 2, 0, 0 ) ) );
    EXPECT_EQ( selectedMode( separate ), SignDetectionMode::ProjectionNormal );

    // a component of zero size outside and inside the sphere
    const auto withPoint = [&] ( const Vector3f& p )
    {
        Mesh res = mesh;
        res.addMesh( Mesh::fromTriangles( { p, p, p, p }, { { 0_v, 2_v, 1_v }, { 0_v, 3_v, 2_v }, { 0_v, 1_v, 3_v }, { 1_v, 2_v, 3_v } } ) );
        return res;
    };
    EXPECT_EQ( selectedMode( withPoint( { 2, 0, 0 } ) ), SignDetectionMode::ProjectionNormal );
    EXPECT_EQ( selectedMode( withPoint( { 0.21f, 0.12f, 0.03f } ) ), SignDetectionMode::HoleWindingRule );

    // real contacts are still found
    Mesh touching = makeCube();
    touching.addMesh( makeCube( Vector3f::diagonal( 1 ), Vector3f( 0.5f, -0.5f, -0.5f ) ) );
    touching.splitEdge( 0_e, touching.orgPnt( 0_e ) );
    touching.invalidateCaches();
    EXPECT_EQ( selectedMode( touching ), SignDetectionMode::HoleWindingRule );
    // the vertex of a pyramid is inside a very thin triangle of the cube
    Mesh thin = makeCube();
    for ( auto f : thin.topology.getValidFaces() )
    {
        const auto c = thin.triCenter( f );
        if ( c.z > 0.49f && c.y < 0 )
        {
            thin.splitFace( f, Vector3f( 0, -0.4991f, 0.5f ) );
            break;
        }
    }
    thin.invalidateCaches();
    EXPECT_EQ( selectedMode( thin ), SignDetectionMode::ProjectionNormal );
    const Vector3f apex( 0, -0.4996f, 0.5f );
    thin.addMesh( Mesh::fromTriangles( { apex, apex + Vector3f( 1, 0, 1 ), apex + Vector3f( -1, 1, 1 ), apex + Vector3f( -1, -1, 1 ) },
        { { 0_v, 2_v, 1_v }, { 0_v, 3_v, 2_v }, { 0_v, 1_v, 3_v }, { 1_v, 2_v, 3_v } } ) );
    EXPECT_EQ( selectedMode( thin ), SignDetectionMode::HoleWindingRule );
    Mesh farTouching = mesh;
    farTouching.addMesh( makeCube( Vector3f::diagonal( 0.2f ), Vector3f( 2, 0, 0 ) ) );
    farTouching.addMesh( makeCube( Vector3f::diagonal( 0.2f ), Vector3f( 2, 0, 0.2f ) ) );
    EXPECT_EQ( selectedMode( farTouching ), SignDetectionMode::HoleWindingRule );
}

// rounding errors make the cavity colliding or not colliding with the top of the box, depending on the rotation
TEST( MRMesh, RebuildMeshCavityInContact )
{
    Mesh mesh = makeCube( Vector3f( 4, 4, 2 ), Vector3f() );
    mesh.addMesh( insideOut( makeCube( Vector3f( 3, 3, 1 ), Vector3f( 0.5f, 0.5f, 1 ) ) ) );
    RebuildMeshSettings settings;
    settings.voxelSize = 0.2f;
    settings.decimate = false;
    settings.preSubdivide = false;
    for ( int i = 40; i < 60; ++i )
    {
        SCOPED_TRACE( i );
        Mesh rotated = mesh;
        rotated.transform( AffineXf3f::linear( Matrix3f::rotation( Vector3f( 1, 0.1f * i, 2 ), 0.3f + 0.07f * i ) ) );
        const auto res = rebuildMesh( rotated, settings );
        ASSERT_TRUE( res.has_value() ) << res.error();
        EXPECT_NEAR( res->volume(), 23, 1 );
    }
}

// the copy of the region and/or with flipped components made in Auto mode is subdivided in place
TEST( MRMesh, RebuildMeshSubdivideCorrected )
{
    Mesh mesh = insideOut( makeCube() );
    const auto region = mesh.topology.getValidFaces();
    RebuildMeshSettings settings;
    settings.voxelSize = 0.03f;
    auto res = rebuildMesh( mesh, settings );
    ASSERT_TRUE( res.has_value() ) << res.error();
    EXPECT_NEAR( res->volume(), 1, 0.02f );
    EXPECT_LT( mesh.volume(), 0 ); // the input is not changed
    EXPECT_EQ( mesh.topology.numValidFaces(), 12 );

    mesh.addMesh( makeCube( Vector3f::diagonal( 1 ), Vector3f() ) );
    res = rebuildMesh( MeshPart( mesh, &region ), settings );
    ASSERT_TRUE( res.has_value() ) << res.error();
    EXPECT_NEAR( res->volume(), 1, 0.02f );
}

// an open region of a closed mesh must keep its orientation
TEST( MRMesh, RebuildMeshOpenRegion )
{
    const Mesh mesh = insideOut( makeCube() );
    auto region = mesh.topology.getValidFaces();
    region.reset( 0_f );

    RebuildMeshSettings settings;
    settings.voxelSize = 0.05f;
    const auto res = rebuildMesh( MeshPart( mesh, &region ), settings );
    ASSERT_TRUE( res.has_value() ) << res.error();
    EXPECT_GT( dot( res->dirArea(), mesh.dirArea( &region ) ), 0 );
}

TEST( MRMesh, RebuildMeshRegionWithDeletedFaces )
{
    Mesh mesh = makeCube();
    for ( int i = 1; i < 3; ++i )
        mesh.addMesh( makeCube( Vector3f::diagonal( 1 ), Vector3f( 2.0f * i, 0, 0 ) ) );
    const auto region = mesh.topology.getValidFaces();
    mesh.deleteFaces( MeshComponents::getComponent( mesh, 0_f ) );

    RebuildMeshSettings settings;
    settings.voxelSize = 0.11f;
    settings.decimate = false;
    const auto res = rebuildMesh( MeshPart( mesh, &region ), settings );
    ASSERT_TRUE( res.has_value() ) << res.error();
    EXPECT_NEAR( res->volume(), 2, 0.05 );
}

} //namespace MR
#endif
