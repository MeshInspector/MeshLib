#include <MRMesh/MRMeshCollide.h>
#include <MRMesh/MRMesh.h>
#include <MRMesh/MRTorus.h>
#include <MRMesh/MRAffineXf3.h>
#include <MRMesh/MRBitSet.h>
#include <MRMesh/MRAABBTree.h>
#include <algorithm>
#include <array>
#include <gtest/gtest.h>

namespace MR
{

TEST( MRMesh, findSelfCollidingTriangles )
{
    Triangulation tris
    {
        { 0_v, 1_v, 2_v },
        { 0_v, 2_v, 3_v }
    };
    VertCoords ps
    {
        { 0.f, 0.f, 0.f }, // 0_v
        { 1.f, 1.f, 0.f }, // 1_v
        { 0.f, 1.f, 0.f }, // 2_v
        {-1.f, 0.f, 0.f }  // 3_v
    };
    Mesh mesh = Mesh::fromTriangles( std::move( ps ), tris );
    // co-planar triangles with same orientation
    auto maybeColl = findSelfCollidingTriangles( mesh, nullptr, ProgressCallback{}, nullptr, true );
    EXPECT_TRUE( maybeColl.has_value() );
    EXPECT_FALSE( *maybeColl );

    // not co-planar triangles
    mesh.points[3_v] = Vector3f{ 1.f, 0.f, 1.f };
    mesh.invalidateCaches();
    maybeColl = findSelfCollidingTriangles( mesh, nullptr, ProgressCallback{}, nullptr, true );
    EXPECT_TRUE( maybeColl.has_value() );
    EXPECT_FALSE( *maybeColl );

    // co-planar triangles with opposite orientation
    mesh.points[3_v] = Vector3f{ 1.f, 0.f, 0.f };
    mesh.invalidateCaches();

    maybeColl = findSelfCollidingTriangles( mesh, nullptr, ProgressCallback{}, nullptr, false );
    EXPECT_TRUE( maybeColl.has_value() );
    EXPECT_FALSE( *maybeColl );

    maybeColl = findSelfCollidingTriangles( mesh, nullptr, ProgressCallback{}, nullptr, true );
    EXPECT_TRUE( maybeColl.has_value() );
    EXPECT_TRUE( *maybeColl );
}

TEST( MRMesh, hasSelfCollisionsOrTouches )
{
    // an open mesh: two coplanar triangles
    Mesh mesh = Mesh::fromTriangles( { { 0.f, 0.f, 0.f }, { 1.f, 1.f, 0.f }, { 0.f, 1.f, 0.f }, { -1.f, 0.f, 0.f } },
        { { 0_v, 1_v, 2_v }, { 0_v, 2_v, 3_v } } );
    EXPECT_FALSE( hasSelfCollisionsOrTouches( mesh ).value() );

    // two triangles with coinciding vertices between them
    const auto e = mesh.topology.findEdge( 0_v, 2_v );
    ASSERT_TRUE( e );
    mesh.splitEdge( e, mesh.orgPnt( e ) );
    mesh.invalidateCaches();
    EXPECT_TRUE( findSelfCollidingTriangles( mesh, nullptr, {}, nullptr, true ).value() );
    EXPECT_FALSE( hasSelfCollisionsOrTouches( mesh ).value() );

    // other parts touching or crossing the first triangle
    for ( float z : { 0.f, -0.5f } )
    {
        SCOPED_TRACE( z );
        Mesh two = mesh;
        two.addMesh( Mesh::fromTriangles( { { 0.3f, 0.7f, z }, { 0.3f, 0.8f, 1.f }, { 0.4f, 0.7f, 1.f } }, { { 0_v, 1_v, 2_v } } ) );
        EXPECT_TRUE( hasSelfCollisionsOrTouches( two ).value() );
        EXPECT_FALSE( hasSelfCollisionsOrTouches( { two, &mesh.topology.getValidFaces() } ).value() );
    }

    // two triangles lying on one another with opposite orientations, also with a degenerate triangle on their common edge
    Mesh fin = Mesh::fromTriangles( { { 0.f, 0.f, 0.f }, { 1.f, 0.f, 0.f }, { 0.4f, 1.f, 0.f }, { 0.4f, 1.f, 0.f } },
        { { 0_v, 1_v, 2_v }, { 1_v, 0_v, 3_v } } );
    EXPECT_TRUE( hasSelfCollisionsOrTouches( fin ).value() );
    const auto finEdge = fin.topology.findEdge( 0_v, 1_v );
    ASSERT_TRUE( finEdge );
    fin.splitEdge( finEdge, fin.orgPnt( finEdge ) );
    fin.invalidateCaches();
    EXPECT_TRUE( hasSelfCollisionsOrTouches( fin ).value() );

    // cancellation
    EXPECT_FALSE( hasSelfCollisionsOrTouches( mesh, [] ( float ) { return false; } ).has_value() );
}

// the self-collisions take the vertices of the triangles from the tree of the mesh, which keeps them in the order of getTriVerts,
// also after the flip of the orientation
TEST( MRMesh, findSelfCollidingTrianglesFlipped )
{
    Mesh mesh = makeTorus( 1.0f, 0.3f, 64, 32 );
    Mesh other = mesh;
    other.transform( AffineXf3f::translation( { 0.5f, 0.2f, 0.1f } ) );
    mesh.addMesh( other );

    auto treeHasTriVerts = [&]
    {
        const auto & tree = mesh.getAABBTree();
        for ( const auto & lt : tree.leafTris() )
            if ( lt.face && lt.verts != mesh.topology.getTriVerts( lt.face ) )
                return false;
        return true;
    };
    auto collisions = [&]
    {
        std::vector<FaceFace> pairs;
        EXPECT_TRUE( findSelfCollidingTriangles( mesh, &pairs ).has_value() );
        std::sort( pairs.begin(), pairs.end(), []( const FaceFace & x, const FaceFace & y )
            { return std::make_pair( x.aFace, x.bFace ) < std::make_pair( y.aFace, y.bFace ); } );
        return pairs;
    };

    EXPECT_TRUE( treeHasTriVerts() );
    const auto before = collisions();
    EXPECT_FALSE( before.empty() );

    mesh.flipOrientation(); // flips the tree too
    EXPECT_TRUE( treeHasTriVerts() );
    const auto flipped = collisions();
    mesh.invalidateCaches();
    const auto rebuilt = collisions();
    ASSERT_EQ( flipped.size(), rebuilt.size() );
    for ( size_t i = 0; i < flipped.size(); ++i )
    {
        EXPECT_EQ( flipped[i].aFace, rebuilt[i].aFace );
        EXPECT_EQ( flipped[i].bFace, rebuilt[i].bFace );
    }
    EXPECT_EQ( flipped.size(), before.size() );
}

TEST( MRMesh, findSelfCollidingTrianglesBS )
{
    Mesh mesh = makeTorus( 1.0f, 0.3f, 32, 16 );
    Mesh other = mesh;
    other.transform( AffineXf3f::translation( { 0.5f, 0.2f, 0.1f } ) );
    mesh.addMesh( other );

    const auto pairs = findSelfCollidingTriangles( mesh );
    ASSERT_TRUE( pairs.has_value() );
    FaceBitSet facesOfPairs( mesh.topology.faceSize() );
    for ( const auto& ff : *pairs )
    {
        facesOfPairs.set( ff.aFace );
        facesOfPairs.set( ff.bFace );
    }
    EXPECT_TRUE( facesOfPairs.any() );

    const auto faces = findSelfCollidingTrianglesBS( mesh );
    ASSERT_TRUE( faces.has_value() );
    EXPECT_EQ( *faces, facesOfPairs );

    auto cancelDuringSearch = []( float p ) { return p < 0.5f; };
    EXPECT_FALSE( findSelfCollidingTrianglesBS( mesh, cancelDuringSearch ).has_value() );
}

TEST( MRMesh, findCollidingTrianglesFirstOnly )
{
    const Mesh a = makeTorus( 2, 1, 32, 32 );
    const Mesh b = makeTorus( 2, 1, 24, 24 );
    FaceBitSet aHalf( a.topology.faceSize() );
    for ( auto f : a.topology.getValidFaces() )
        if ( a.triCenter( f ).x > 0 )
            aHalf.set( f );

    int numColliding = 0;
    for ( float shift : { 0.0f, 0.5f, 1.9f, 3.0f, 5.9f, 6.1f, 10.0f } )
    {
        const auto xf = AffineXf3f::translation( { shift, 0.3f, 0.2f } );
        for ( const FaceBitSet* region : std::array<const FaceBitSet*, 2>{ nullptr, &aHalf } )
        {
            const MeshPart aPart( a, region );
            const auto all = findCollidingTriangles( aPart, b, &xf );
            const auto first = findCollidingTriangles( aPart, b, &xf, true );
            ASSERT_EQ( first.size(), all.empty() ? size_t( 0 ) : size_t( 1 ) );
            if ( first.empty() )
                continue;
            ++numColliding;
            EXPECT_TRUE( std::any_of( all.begin(), all.end(), [&] ( const FaceFace& ff )
                { return ff.aFace == first[0].aFace && ff.bFace == first[0].bFace; } ) );
            const auto again = findCollidingTriangles( aPart, b, &xf, true );
            ASSERT_EQ( again.size(), size_t( 1 ) );
            EXPECT_EQ( again[0].aFace, first[0].aFace );
            EXPECT_EQ( again[0].bFace, first[0].bFace );
        }
    }
    EXPECT_GT( numColliding, 0 );
}

} //namespace MR
