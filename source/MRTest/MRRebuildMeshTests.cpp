#ifndef MESHLIB_NO_VOXELS
#include <MRMesh/MRAffineXf3.h>
#include <MRMesh/MRBitSet.h>
#include <MRMesh/MRCube.h>
#include <MRMesh/MRFastWindingNumber.h>
#include <MRMesh/MRMesh.h>
#include <MRMesh/MRMeshComponents.h>
#include <MRVoxels/MRRebuildMesh.h>
#include <gtest/gtest.h>
#include <algorithm>

namespace MR
{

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
    const auto cube = [] ( float size, const Vector3f& center, bool flip = false )
    {
        auto res = makeCube( Vector3f::diagonal( size ), center - Vector3f::diagonal( 0.5f * size ) );
        if ( flip )
            res.topology.flipOrientation();
        return res;
    };
    const auto check = [] ( const char* name, std::initializer_list<Mesh> parts, float volume, int numComponents, float smoothVoxelSize = 0.11f )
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
    check( "cavity", { cube( 2, o ), cube( 1, o, true ) }, 7, 2 );
    check( "solid in cavity", { cube( 2, o ), cube( 1.5f, o, true ), cube( 1, o ) }, 8 - 3.375f + 1, 3 );
    check( "solid in solid", { cube( 2, o ), cube( 1, o ) }, 8, 1, 0.125f );
    check( "touching", { cube( 2, o ), cube( 2, Vector3f( 2, 0, 0 ) ) }, 16, 1, 0.125f );
    check( "touching inside-out", { cube( 2, o ), cube( 2, Vector3f( 2, 0, 0 ), true ) }, 16, 1, 0.125f );
    check( "overlapping", { cube( 2, o ), cube( 2, Vector3f( 1.03f, 0.3f, 0.3f ) ) }, 16 - 0.97f * 1.7f * 1.7f, 1 );
    check( "inside-out", { cube( 2, o, true ) }, 8, 1 );
    check( "inside-out with cavity", { cube( 2, o, true ), cube( 1, o ) }, 7, 2 );
    check( "one part inside-out", { cube( 2, o ), cube( 2, shift, true ) }, 16, 2 );
    check( "overlapping cavities", { cube( 2, o ), cube( 1, o, true ), cube( 0.5f, Vector3f( 0.4f, 0.03f, 0.03f ), true ) }, 7 - 0.15f * 0.25f, 2 );
    const auto channel = makeCube( Vector3f( 0.5f, 0.5f, 1 ), Vector3f( -0.25f, -0.25f, 0.47f ) );
    auto flippedChannel = channel;
    flippedChannel.topology.flipOrientation();
    check( "cavity with channel", { cube( 2, o ), cube( 1.2f, o, true ), flippedChannel }, 8 - 1.728f - 0.4f * 0.25f, 1 );
    check( "inside-out and overlapping", { cube( 2, o ), cube( 2, Vector3f( 1.03f, 0.3f, 0.3f ) ), cube( 2, Vector3f( 0, 4, 0 ), true ) },
        24 - 0.97f * 1.7f * 1.7f, 2 );
}

// an open region of a closed mesh must keep its orientation
TEST( MRMesh, RebuildMeshOpenRegion )
{
    auto mesh = makeCube( Vector3f::diagonal( 2 ), Vector3f::diagonal( -1 ) );
    auto cavity = makeCube( Vector3f::diagonal( 1 ), Vector3f::diagonal( -0.5f ) );
    cavity.topology.flipOrientation();
    mesh.addMesh( cavity );
    // the cavity without its upper side
    FaceBitSet region( mesh.topology.faceSize() );
    for ( auto f : mesh.topology.getValidFaces() )
    {
        const auto c = mesh.triCenter( f );
        if ( std::max( { std::abs( c.x ), std::abs( c.y ), std::abs( c.z ) } ) < 0.6f && c.z < 0.49f )
            region.set( f );
    }
    ASSERT_EQ( region.count(), 10 );

    RebuildMeshSettings settings;
    settings.voxelSize = 0.11f;
    settings.decimate = false;
    settings.preSubdivide = false;
    const auto res = rebuildMesh( MeshPart( mesh, &region ), settings );
    ASSERT_TRUE( res.has_value() ) << res.error();
    // the normals of the bottom look inside the cavity
    float bottomDirArea = 0;
    for ( auto f : res->topology.getValidFaces() )
        if ( res->triCenter( f ).z < -0.4f )
            bottomDirArea += res->dirDblArea( f ).z;
    EXPECT_GT( bottomDirArea, 1.0f );
}

} //namespace MR
#endif
