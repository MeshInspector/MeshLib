#ifndef MESHLIB_NO_VOXELS
#include <MRMesh/MRBitSet.h>
#include <MRMesh/MRConstants.h>
#include <MRMesh/MRCube.h>
#include <MRMesh/MRMesh.h>
#include <MRMesh/MRMeshComponents.h>
#include <MRMesh/MRUVSphere.h>
#include <MRVoxels/MROffset.h>
#include <MRVoxels/MROffsetSignMode.h>
#include <gtest/gtest.h>

namespace MR
{

namespace
{

Mesh box( const Vector3f& size, const Vector3f& center, bool insideOut = false )
{
    auto res = makeCube( size, center - 0.5f * size );
    if ( insideOut )
        res.topology.flipOrientation();
    return res;
}

/// the volume of the points not further than given distance from the box
float expandedBoxVolume( const Vector3f& s, float d )
{
    return s.x * s.y * s.z + 2 * d * ( s.x * s.y + s.y * s.z + s.z * s.x ) + PI_F * d * d * ( s.x + s.y + s.z ) + 4 * PI_F / 3 * d * d * d;
}

Expected<Mesh> offsetWithSelectedMode( const MeshPart& mp, float offset, OffsetMode mode )
{
    auto selected = selectOffsetSignMode( mp, mode );
    if ( !selected )
        return unexpected( std::move( selected.error() ) );
    GeneralOffsetParameters params;
    params.voxelSize = 0.11f;
    params.mode = mode;
    params.signDetectionMode = selected->mode;
    return generalOffsetMesh( selected->mesh ? MeshPart( *selected->mesh ) : mp, offset, params );
}

} // anonymous namespace

TEST( MRMesh, OffsetWithSelectedSignMode )
{
    constexpr float offset = 0.3f;
    const auto check = [&] ( const char* name, const std::vector<Mesh>& parts, float volume, int numComponents )
    {
        SCOPED_TRACE( name );
        Mesh mesh;
        for ( const auto& p : parts )
            mesh.addMesh( p );
        // the same mesh as a region of a larger mesh
        Mesh larger = mesh;
        const auto region = larger.topology.getValidFaces();
        larger.addMesh( box( Vector3f::diagonal( 1 ), Vector3f::diagonal( 1 ) ) );
        for ( auto mode : { OffsetMode::Standard, OffsetMode::Smooth } )
            for ( const auto& mp : { MeshPart( mesh ), MeshPart( larger, &region ) } )
            {
                if ( mp.region && mode != OffsetMode::Standard )
                    continue; // to save time
                SCOPED_TRACE( int( mode ) * 2 + ( mp.region ? 1 : 0 ) );
                const auto res = offsetWithSelectedMode( mp, offset, mode );
                ASSERT_TRUE( res.has_value() ) << res.error();
                EXPECT_NEAR( res->volume(), volume, 0.02f * volume );
                EXPECT_EQ( MeshComponents::getNumComponents( *res ), numComponents );
            }
    };
    const Vector3f o, two = Vector3f::diagonal( 2 );
    const float cubeVolume = expandedBoxVolume( two, offset );
    check( "solid", { box( two, o ) }, cubeVolume, 1 );
    check( "inside-out", { box( two, o, true ) }, cubeVolume, 1 );
    check( "separate, one inside-out", { box( two, o ), box( two, { 4, 0, 0 }, true ) }, 2 * cubeVolume, 2 );
    check( "touching", { box( two, o ), box( two, { 2, 0, 0 } ) }, expandedBoxVolume( { 4, 2, 2 }, offset ), 1 );
    check( "overlapping", { box( two, o ), box( two, { 1, 0.01f, 0.01f } ) }, expandedBoxVolume( { 3, 2, 2 }, offset ), 1 );
    check( "solid in solid", { box( two, o ), box( Vector3f::diagonal( 1 ), o ) }, cubeVolume, 1 );
    check( "cavity", { box( { 3, 3, 3 }, o ), box( two, o, true ) }, expandedBoxVolume( { 3, 3, 3 }, offset ) - 1.4f * 1.4f * 1.4f, 2 );
}

// all triangles of the inner solid are very narrow
TEST( MRMesh, OffsetNarrowSolidInSolidWithSelectedSignMode )
{
    const Vector3f size( 4, 4, 12 );
    Mesh mesh = box( size, {} );
    const float r = 0.001f, h = 5;
    mesh.addMesh( Mesh::fromTriangles( { { r, 0, 0 }, { -r, r, 0 }, { -r, -r, 0 }, { 0, 0, h }, { 0, 0, -h } },
        { { 0_v, 1_v, 3_v }, { 1_v, 2_v, 3_v }, { 2_v, 0_v, 3_v }, { 1_v, 0_v, 4_v }, { 2_v, 1_v, 4_v }, { 0_v, 2_v, 4_v } } ) );
    const auto selected = selectOffsetSignMode( mesh, OffsetMode::Standard );
    ASSERT_TRUE( selected.has_value() );
    EXPECT_EQ( selected->mode, SignDetectionMode::HoleWindingRule );
    const auto res = offsetWithSelectedMode( mesh, 0.3f, OffsetMode::Standard );
    ASSERT_TRUE( res.has_value() ) << res.error();
    EXPECT_EQ( MeshComponents::getNumComponents( *res ), 1 );
    const float volume = expandedBoxVolume( size, 0.3f );
    EXPECT_NEAR( res->volume(), volume, 0.01f * volume );
}

// OpenVDB does not support open surfaces
TEST( MRMesh, OffsetOpenRegionWithSelectedSignMode )
{
    const Mesh sphere = makeUVSphere( 1, 32, 32 );
    FaceBitSet region = sphere.topology.getValidFaces();
    for ( auto f : sphere.topology.getValidFaces() )
        if ( sphere.triCenter( f ).z < -0.8f )
            region.reset( f );
    Mesh separate;
    separate.addMeshPart( { sphere, &region } );
    const auto ofRegion = offsetWithSelectedMode( { sphere, &region }, 0.2f, OffsetMode::Smooth );
    const auto ofSeparate = offsetWithSelectedMode( separate, 0.2f, OffsetMode::Smooth );
    ASSERT_TRUE( ofRegion.has_value() ) << ofRegion.error();
    ASSERT_TRUE( ofSeparate.has_value() ) << ofSeparate.error();
    EXPECT_GT( ofSeparate->volume(), 6.5f );
    EXPECT_NEAR( ofRegion->volume(), ofSeparate->volume(), 0.01f );
}

TEST( MRMesh, SelectOffsetSignMode )
{
    Mesh mesh = makeCube();
    for ( auto mode : { OffsetMode::Standard, OffsetMode::Smooth, OffsetMode::Sharpening } )
    {
        const auto res = selectOffsetSignMode( mesh, mode );
        ASSERT_TRUE( res.has_value() );
        EXPECT_EQ( res->mode, mode == OffsetMode::Smooth ? SignDetectionMode::OpenVDB : SignDetectionMode::ProjectionNormal );
        EXPECT_FALSE( res->mesh );
    }

    // a mesh with a hole, and the same mesh as a region
    mesh.deleteFaces( FaceBitSet( 1, true ) );
    auto res = selectOffsetSignMode( mesh, OffsetMode::Standard );
    ASSERT_TRUE( res.has_value() );
    EXPECT_EQ( res->mode, SignDetectionMode::HoleWindingRule );
    EXPECT_FALSE( res->mesh );

    const auto numFaces = mesh.topology.numValidFaces();
    const FaceBitSet region( mesh.topology.faceSize(), true ); // includes the deleted face
    mesh.addMesh( makeCube( Vector3f::diagonal( 1 ), Vector3f::diagonal( 2 ) ) );
    res = selectOffsetSignMode( { mesh, &region }, OffsetMode::Standard );
    ASSERT_TRUE( res.has_value() );
    EXPECT_EQ( res->mode, SignDetectionMode::HoleWindingRule );
    ASSERT_TRUE( res->mesh );
    EXPECT_EQ( res->mesh->topology.numValidFaces(), numFaces );

    // a closed region with deleted faces: its copy must be returned with any mode
    mesh = makeCube();
    mesh.addMesh( makeCube( Vector3f::diagonal( 1 ), Vector3f::diagonal( 2 ) ) );
    mesh.addMesh( makeCube( Vector3f::diagonal( 1 ), Vector3f::diagonal( 4 ) ) );
    FaceBitSet deleted( mesh.topology.faceSize() );
    deleted.set( 12_f, 12, true );
    mesh.deleteFaces( deleted );
    const FaceBitSet two( 24, true );
    for ( auto mode : { OffsetMode::Standard, OffsetMode::Smooth } )
    {
        SCOPED_TRACE( int( mode ) );
        res = selectOffsetSignMode( { mesh, &two }, mode );
        ASSERT_TRUE( res.has_value() );
        EXPECT_NE( res->mode, SignDetectionMode::HoleWindingRule );
        ASSERT_TRUE( res->mesh );
        EXPECT_EQ( res->mesh->topology.numValidFaces(), 12 );
        const auto offset = offsetWithSelectedMode( { mesh, &two }, 0.3f, mode );
        ASSERT_TRUE( offset.has_value() ) << offset.error();
        const float volume = expandedBoxVolume( Vector3f::diagonal( 1 ), 0.3f );
        EXPECT_NEAR( offset->volume(), volume, 0.03f * volume );
    }
}

} //namespace MR
#endif
