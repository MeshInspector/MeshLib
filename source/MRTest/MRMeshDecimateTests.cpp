#include <gtest/gtest.h>
#include <MRMesh/MRMeshDecimate.h>
#include <MRMesh/MRCylinder.h>
#include <MRMesh/MRMakeSphereMesh.h>
#include <MRMesh/MRCube.h>
#include <MRMesh/MRTorus.h>
#include <MRMesh/MREdgeIterator.h>
#include <MRMesh/MRMesh.h>
#include <MRMesh/MRBuffer.h>
#include <MRMesh/MRMeshDelone.h>
#include <MRMesh/MRMeshLoad.h>
#include <MRMesh/MRObjectMeshData.h>
#include <MRMesh/MRMeshProject.h>
#include <MRMesh/MRBitSet.h>
#include <MRMesh/MRBox.h>
#include <MRMesh/MRRegionBoundary.h>
#include <MRMesh/MRQuadraticForm.h>
#include <MRPch/MRTBB.h>
#include <map>
#include <atomic>
#include <cfloat>
#include <random>
#include <tuple>
#include <sstream>

namespace MR
{

// check if Decimator updates region
TEST( MRMesh, MeshDecimate )
{
    Mesh meshCylinder = makeCylinderAdvanced(0.5f, 0.5f, 0.0f, 20.0f / 180.0f * PI_F, 1.0f, 16);

    // select all faces
    MR::FaceBitSet regionForDecimation = meshCylinder.topology.getValidFaces();
    MR::FaceBitSet regionSaved(regionForDecimation);

    // setup and run decimator
    DecimateSettings decimateSettings;
    decimateSettings.maxError = 0.001f;
    decimateSettings.region = &regionForDecimation;
    decimateSettings.maxTriangleAspectRatio = 80.0f;

    auto decimateResults = decimateMesh(meshCylinder, decimateSettings);

    // compare regions and deleted vertices and faces
    ASSERT_NE(regionSaved, regionForDecimation);
    ASSERT_GT(decimateResults.vertsDeleted, 0);
    ASSERT_GT(decimateResults.facesDeleted, 0);

    ASSERT_TRUE(meshCylinder.topology.checkValidity());
    meshCylinder.packOptimally();
    ASSERT_TRUE(meshCylinder.topology.checkValidity());
}

TEST( MRMesh, MeshDecimateParallel )
{
    const int cNumVerts = 400;
    for ( bool preventNormalFlips : { true, false } )
    {
        auto mesh = makeSphere( { .numMeshVertices = cNumVerts } );
        mesh.packOptimally();
        DecimateSettings settings
        {
            .maxError = 1000000, // no actual limit
            .preventNormalFlips = preventNormalFlips,
            .maxDeletedVertices = cNumVerts - 3,
            .subdivideParts = 8
        };
        decimateMesh( mesh, settings );
        // the last tetrahedron is not collapsed in two triangles lying on each other, and its removal would exceed the limit
        EXPECT_EQ( mesh.topology.numValidFaces(), 4 ) << preventNormalFlips;
        EXPECT_EQ( mesh.topology.numValidVerts(), 4 ) << preventNormalFlips;

        // without the limit, the tetrahedron is removed completely
        decimateMesh( mesh, { .maxError = 1000000, .preventNormalFlips = preventNormalFlips } );
        EXPECT_EQ( mesh.topology.numValidFaces(), 0 ) << preventNormalFlips;
        EXPECT_EQ( mesh.topology.numValidVerts(), 0 ) << preventNormalFlips;
    }
}

// the elements waiting for the queue are updated in parallel if there are at least 2^22 of them, as here in the first updates;
// with CollapsePosition::BetterEnd all queue elements have not-zero operation CollapseEnd, and a vertex moved from its original position
// reveals an operation lost in the update; too slow for Debug
#ifdef NDEBUG
TEST( MRMesh, MeshDecimateLargeQueue )
{
    const int cNumVerts = 2000000;
    const int cNumDeleted = 600000;
    auto mesh = makeSphere( { .numMeshVertices = cNumVerts } );
    const auto points = mesh.points;
    const auto res = decimateMesh( mesh, { .maxError = 1000000, .collapsePosition = CollapsePosition::BetterEnd, .maxDeletedVertices = cNumDeleted } );
    EXPECT_EQ( res.vertsDeleted, cNumDeleted );
    EXPECT_EQ( res.facesDeleted, 2 * cNumDeleted );
    // 1.085e-5 on x64, the tolerance is for other floating-point arithmetic
    EXPECT_NEAR( res.errorIntroduced, 1.085e-5f, 0.05e-5f );
    EXPECT_TRUE( mesh.topology.checkValidity() );
    size_t numMoved = 0;
    for ( auto v : mesh.topology.getValidVerts() )
        if ( mesh.points[v] != points[v] )
            ++numMoved;
    EXPECT_EQ( numMoved, 0 );
}

// the threads collect the initial elements in arbitrary order, and the result must not depend on it;
// at least 2^22 elements wait for the queue, as in the test above
#if !defined( __EMSCRIPTEN__ ) || defined( __EMSCRIPTEN_PTHREADS__ ) // one thread and not enough memory (2 GB) otherwise
TEST( MRMesh, MeshDecimateLargeQueueThreads )
{
    const auto sphere = makeSphere( { .numMeshVertices = 2000000 } );
    const DecimateSettings settings{ .maxError = 1000000, .maxDeletedVertices = 600000 };
    auto mesh1 = sphere;
    tbb::task_arena( 1 ).execute( [&] { decimateMesh( mesh1, settings ); } );
    auto mesh = sphere;
    decimateMesh( mesh, settings );
    EXPECT_TRUE( mesh == mesh1 );
}
#endif
#endif

// each part has more elements than its queue takes at once
TEST( MRMesh, MeshDecimatePartsRefillQueue )
{
    const auto torus = makeTorus( 1, 0.3f, 192, 192 );
    for ( auto strategy : { DecimateStrategy::MinimizeError, DecimateStrategy::ShortestEdgeFirst } )
    {
        for ( int parts : { 1, 5 } )
        {
            const DecimateSettings settings{ .strategy = strategy, .maxError = 1000000, .maxDeletedFaces = 56000, .subdivideParts = parts };
            auto mesh1 = torus;
            DecimateResult res1;
            tbb::task_arena( 1 ).execute( [&] { res1 = decimateMesh( mesh1, settings ); } );
            auto mesh = torus;
            const auto res = decimateMesh( mesh, settings );

            EXPECT_GE( res.facesDeleted, settings.maxDeletedFaces );
            EXPECT_TRUE( mesh.topology.checkValidity() );
            // the result does not depend on the number of threads
            EXPECT_EQ( res.vertsDeleted, res1.vertsDeleted );
            EXPECT_EQ( res.facesDeleted, res1.facesDeleted );
            EXPECT_EQ( res.errorIntroduced, res1.errorIntroduced );
            EXPECT_TRUE( mesh == mesh1 );
        }
    }
}

// with many lone edges, the outdated edges are few compared with the blocks in the bit sets of all edges when the queue is refilled,
// and with the lone edges in the middle they are also far from each other; the lone edges must not change the result
TEST( MRMesh, MeshDecimateManyLoneEdges )
{
    const auto torus = makeTorus( 1, 0.3f, 96, 32 );
    auto run = [&]( int numLoneInMiddle, int numLoneAtEnd )
    {
        auto mesh = torus;
        (void)mesh.topology.makeEdges( numLoneInMiddle );
        mesh.addMesh( torus );
        (void)mesh.topology.makeEdges( numLoneAtEnd );
        const auto points = mesh.points;
        const auto res = decimateMesh( mesh, { .maxError = 1000000, .collapsePosition = CollapsePosition::BetterEnd, .maxDeletedFaces = 8000 } );
        EXPECT_GE( res.facesDeleted, 8000 );
        // a moved vertex reveals an operation lost in the refill
        EXPECT_TRUE( mesh.points == points );
        return mesh.topology.getTriangulation();
    };
    const auto tris = run( 0, 0 );
    EXPECT_TRUE( run( 0, 1000000 ) == tris );
    EXPECT_TRUE( run( 1000000, 0 ) == tris );
}

// several parts change the bits of their edges in the same blocks of notFlippable and edgesToCollapse
TEST( MRMesh, MeshDecimatePartsSharedEdgeSets )
{
    // with random order of triangles, the edges with close ids are in different parts
    const auto torus = makeTorus( 1, 0.3f, 128, 64 );
    auto tris = torus.topology.getTriangulation();
    std::mt19937 gen( 5 );
    std::shuffle( begin( tris ), end( tris ), gen );
    const auto shuffled = Mesh::fromTriangles( torus.points, tris );

    auto run = [&]( UndirectedEdgeBitSet & notFlippable, UndirectedEdgeBitSet & edgesToCollapse )
    {
        auto mesh = shuffled;
        // partial sets: a deleted edge often passes its bit to a remaining edge without it
        notFlippable = edgesToCollapse = mesh.topology.findNotLoneUndirectedEdges();
        for ( auto ue : notFlippable )
        {
            if ( ue % 3 != 0 )
                notFlippable.reset( ue );
            if ( ue % 5 == 0 )
                edgesToCollapse.reset( ue );
        }
        decimateMesh( mesh, { .maxError = 1000000, .maxDeletedFaces = 14000, .notFlippable = &notFlippable, .collapseNearNotFlippable = true,
            .edgesToCollapse = &edgesToCollapse, .subdivideParts = 64, .partsMode = DecimatePartsMode::AABBTree } );
        return mesh;
    };
    UndirectedEdgeBitSet notFlippable1, edgesToCollapse1;
    Mesh mesh1;
    tbb::task_arena( 1 ).execute( [&] { mesh1 = run( notFlippable1, edgesToCollapse1 ); } );
    EXPECT_LE( mesh1.topology.numValidFaces(), shuffled.topology.numValidFaces() - 10000 );
    const auto edges1 = mesh1.topology.findNotLoneUndirectedEdges();
    // deleted edges are not in the sets
    EXPECT_TRUE( ( notFlippable1 - edges1 ).none() );
    EXPECT_TRUE( ( edgesToCollapse1 - edges1 ).none() );
    for ( int i = 0; i < 10; ++i )
    {
        UndirectedEdgeBitSet notFlippable, edgesToCollapse;
        const auto mesh = run( notFlippable, edgesToCollapse );
        EXPECT_EQ( ( notFlippable ^ notFlippable1 ).count(), 0 );
        EXPECT_EQ( ( edgesToCollapse ^ edgesToCollapse1 ).count(), 0 );
        EXPECT_TRUE( mesh == mesh1 );
    }
}

// an empty edgesToCollapse permits no collapses
TEST( MRMesh, MeshDecimateEmptyEdgesToCollapse )
{
    const auto torus = makeTorus( 1, 0.3f, 64, 32 );
    for ( int parts : { 1, 8 } )
    {
        for ( size_t size : { size_t( 0 ), torus.topology.undirectedEdgeSize() } )
        {
            UndirectedEdgeBitSet edgesToCollapse( size );
            auto mesh = torus;
            const auto res = decimateMesh( mesh, { .maxError = 1000000, .maxDeletedFaces = 3000, .edgesToCollapse = &edgesToCollapse, .subdivideParts = parts } );
            EXPECT_EQ( res.vertsDeleted, 0 );
            EXPECT_FALSE( res.cancelled );
            EXPECT_TRUE( mesh == torus );
        }
    }
}

// the bit sets can be shorter than the number of edges in the mesh
TEST( MRMesh, MeshDecimateShortEdgeSets )
{
    const auto torus = makeTorus( 1, 0.3f, 64, 32 );
    const auto shortSize = torus.topology.undirectedEdgeSize() / 2;
    for ( int parts : { 1, 8 } )
    {
        auto run = [&]( UndirectedEdgeBitSet & notFlippable )
        {
            auto mesh = torus;
            decimateMesh( mesh, { .maxError = 1000000, .maxDeletedFaces = 3000, .notFlippable = &notFlippable, .collapseNearNotFlippable = true, .subdivideParts = parts } );
            return mesh;
        };
        UndirectedEdgeBitSet shortSet( shortSize );
        shortSet.set();
        auto fullSet = shortSet;
        fullSet.resize( torus.topology.undirectedEdgeSize() );
        EXPECT_TRUE( run( shortSet ) == run( fullSet ) );
        EXPECT_EQ( shortSet, fullSet );
        EXPECT_GE( shortSet.find_last(), UndirectedEdgeId( shortSize ) ); // some bits moved beyond the original size

        UndirectedEdgeBitSet emptySet;
        (void)run( emptySet );
        EXPECT_EQ( emptySet.size(), 0 );
    }
}

// a closed tetrahedron is removed completely if its four vertices can be collapsed in one point within maxError, otherwise it is kept whole
TEST( MRMesh, MeshDecimateTetrahedron )
{
    std::mt19937 gen( 1 );
    auto rnd = [&] { return float( gen() % 2001 ) / 1000 - 1; };
    int removed = 0, keptWithSmallEdge = 0;
    for ( int i = 0; i < 200; ++i )
    {
        VertCoords pts;
        for ( int k = 0; k < 4; ++k )
        {
            const float x = rnd(), y = rnd(), z = rnd();
            pts.push_back( { x, y, z } );
        }
        if ( dot( pts[1_v] - pts[0_v], cross( pts[2_v] - pts[0_v], pts[3_v] - pts[0_v] ) ) < 0 )
            std::swap( pts[1_v], pts[2_v] );
        Mesh mesh = Mesh::fromTriangles( pts, { { 0_v, 2_v, 1_v }, { 0_v, 1_v, 3_v }, { 0_v, 3_v, 2_v }, { 1_v, 2_v, 3_v } } );
        const DecimateSettings settings{ .maxError = 0.03f * ( 1 + i % 10 ) };
        const auto forms = computeFormsAtVertices( mesh, settings.stabilizer, settings.angleWeightedDistToPlane );
        auto collapse = [&]( int a, int b ) { return sum( forms[VertId( a )], pts[VertId( a )], forms[VertId( b )], pts[VertId( b )] ); };
        const auto [q01, p01] = collapse( 0, 1 );
        const auto [q23, p23] = collapse( 2, 3 );
        const float errSq = sum( q01, p01, q23, p23 ).first.c, maxErrSq = sqr( settings.maxError );
        if ( std::abs( errSq - maxErrSq ) <= 1e-3f * maxErrSq )
            continue; // the decimator may sum the forms in another order, so the rounding can decide such case
        const bool small = errSq <= maxErrSq;
        bool smallEdge = false;
        for ( int a = 0; a < 4; ++a )
            for ( int b = a + 1; b < 4; ++b )
                smallEdge = smallEdge || collapse( a, b ).first.c <= sqr( settings.maxError );

        decimateMesh( mesh, settings );
        EXPECT_EQ( mesh.topology.numValidFaces(), small ? 0 : 4 ) << i;
        removed += small;
        keptWithSmallEdge += !small && smallEdge;
    }
    EXPECT_GT( removed, 0 );
    EXPECT_GT( keptWithSmallEdge, 0 ); // one of their edges alone could be collapsed within maxError
}

// a small tetrahedron is kept whole if the settings do not permit its removal
TEST( MRMesh, MeshDecimateTetrahedronKept )
{
    const Mesh tetra = Mesh::fromTriangles( { { 0, 0, 0 }, { 1, 0, 0 }, { 0, 1, 0 }, { 0, 0, 1 } },
        { { 0_v, 2_v, 1_v }, { 0_v, 1_v, 3_v }, { 0_v, 3_v, 2_v }, { 1_v, 2_v, 3_v } } );
    const auto e12 = tetra.topology.findEdge( 1_v, 2_v ).undirected();
    auto facesLeft = [&]( const DecimateSettings & settings )
    {
        Mesh mesh = tetra;
        decimateMesh( mesh, settings );
        return mesh.topology.numValidFaces();
    };
    EXPECT_EQ( facesLeft( { .maxError = 10 } ), 0 );
    EXPECT_EQ( facesLeft( { .maxError = 10, .maxDeletedFaces = 3 } ), 4 );

    FaceBitSet region( 4, true );
    region.reset( 3_f );
    EXPECT_EQ( facesLeft( { .maxError = 10, .region = &region } ), 4 );

    UndirectedEdgeBitSet notFlippable( 6 );
    notFlippable.set( e12 );
    EXPECT_EQ( facesLeft( { .maxError = 10, .notFlippable = &notFlippable } ), 4 );

    UndirectedEdgeBitSet edgesToCollapse( 6, true );
    edgesToCollapse.reset( e12 );
    EXPECT_EQ( facesLeft( { .maxError = 10, .edgesToCollapse = &edgesToCollapse } ), 4 );

    VertBitSet bdVerts( 4 );
    bdVerts.set( 3_v );
    EXPECT_EQ( facesLeft( { .maxError = 10, .touchBdVerts = false, .bdVerts = &bdVerts } ), 4 );

    EXPECT_EQ( facesLeft( { .maxError = 10, .preCollapse = []( EdgeId, const Vector3f & ) { return false; } } ), 4 );

    // preCollapse is called only right before the removal, since it may update vertex attributes
    int preCollapseCalls = 0;
    auto countCalls = [&]( EdgeId, const Vector3f & ) { ++preCollapseCalls; return true; };
    EXPECT_EQ( facesLeft( { .maxError = 10, .maxDeletedFaces = 3, .preCollapse = countCalls } ), 4 );
    EXPECT_EQ( preCollapseCalls, 0 );
    EXPECT_EQ( facesLeft( { .maxError = 10, .preCollapse = countCalls } ), 0 );
    EXPECT_EQ( preCollapseCalls, 1 );

    // maxCollapsibleEdgeLen limits the length of the removed edges, and the longest one is sqrt(2)
    for ( auto strategy : { DecimateStrategy::MinimizeError, DecimateStrategy::ShortestEdgeFirst } )
    {
        EXPECT_EQ( facesLeft( { .strategy = strategy, .maxError = 10, .maxCollapsibleEdgeLen = 1.2f } ), 4 );
        EXPECT_EQ( facesLeft( { .strategy = strategy, .maxError = 10, .maxCollapsibleEdgeLen = 1.5f } ), 0 );
    }
}

TEST( MRMesh, MeshDecimateMaxCollapsibleEdgeLen )
{
    // the edges of the cube are 1 and sqrt(2) long
    for ( auto strategy : { DecimateStrategy::MinimizeError, DecimateStrategy::ShortestEdgeFirst } )
    {
        SCOPED_TRACE( testing::Message() << "strategy " << int( strategy ) );
        Mesh cube = makeCube();
        EXPECT_EQ( decimateMesh( cube, { .strategy = strategy, .maxError = 10, .maxCollapsibleEdgeLen = 0.9f } ).vertsDeleted, 0 );
        cube = makeCube();
        EXPECT_GT( decimateMesh( cube, { .strategy = strategy, .maxError = 10, .maxCollapsibleEdgeLen = 1.1f } ).vertsDeleted, 0 );
    }
}

// all parts modes decimate a region of the mesh in parallel and keep the sets from the settings consistent with the mesh
TEST( MRMesh, MeshDecimatePartsModes )
{
    for ( auto mode : { DecimatePartsMode::PackedMesh, DecimatePartsMode::AABBTree } )
    {
        auto mesh = makeSphere( { .numMeshVertices = 2000 } );
        FaceBitSet region( mesh.topology.faceSize() );
        for ( auto f : mesh.topology.getValidFaces() )
            if ( mesh.triCenter( f ).z > 0 )
                region.set( f );
        const auto numRegionFaces = int( region.count() );
        auto notFlippable = findRegionBoundaryUndirectedEdgesInsideMesh( mesh.topology, region );
        Vector<QuadraticForm3f, VertId> vertForms;

        DecimateSettings settings;
        settings.maxError = FLT_MAX;
        settings.maxDeletedFaces = numRegionFaces / 2;
        settings.region = &region;
        settings.notFlippable = &notFlippable;
        settings.vertForms = &vertForms;
        settings.subdivideParts = 8;
        settings.partsMode = mode;
        const auto res = decimateMesh( mesh, settings );

        EXPECT_GE( res.facesDeleted, numRegionFaces / 2 );
        EXPECT_LE( res.facesDeleted, numRegionFaces / 2 + 1 );
        EXPECT_TRUE( mesh.topology.checkValidity() );
        EXPECT_LT( int( region.count() ), numRegionFaces * 3 / 4 );
        EXPECT_EQ( vertForms.size(), mesh.topology.vertSize() );
        for ( auto f : region )
        {
            EXPECT_TRUE( mesh.topology.hasFace( f ) );
            EXPECT_GT( mesh.triCenter( f ).z, -0.1f ); // the region still covers the upper half of the sphere
        }
        for ( auto ue : notFlippable )
            EXPECT_FALSE( mesh.topology.isLoneEdge( ue ) );
    }
}

TEST( MRMesh, MeshDecimateWithoutQualityChecks )
{
    for ( int parts : { 1, 8 } )
    {
        auto mesh = makeSphere( { .numMeshVertices = 2000 } );
        mesh.packOptimally( false );
        const auto numFaces = mesh.topology.numValidFaces();
        DecimateSettings settings;
        settings.maxError = FLT_MAX;
        settings.maxDeletedFaces = numFaces / 2;
        settings.maxTriangleAspectRatio = FLT_MAX;
        settings.preventNormalFlips = false;
        settings.subdivideParts = parts;
        const auto res = decimateMesh( mesh, settings );
        EXPECT_EQ( res.facesDeleted, numFaces / 2 );
        EXPECT_EQ( mesh.topology.numValidFaces(), numFaces - numFaces / 2 );
        EXPECT_TRUE( mesh.topology.checkValidity() );
    }
}

TEST( MRMesh, MeshDecimateMultipleEdgeResolve )
{
    //          2               /
    //         /|\              /
    //       // 5 \\            /
    //     / / / \ \ \          /
    //   /  //     \\  \        /
    //  3---6-------4---1       /
    //    \  \     /  /         /
    //       \ \ / /            /
    //          0               /

    // this test checks scenario where 46 cannot collapse due to creating multiple edge
    // but flipping 26->35 and 24->15 allows the collapse of 46
    VertCoords points( 7 );
    points[0_v] = Vector3f();
    points[1_v] = Vector3f( 3, 2, 0 );
    points[2_v] = Vector3f( 0, 6, 0 );
    points[3_v] = Vector3f( -3, 2, 0 );
    points[4_v] = Vector3f( 0, 2, 0 );
    points[5_v] = Vector3f( 0, 4, 0 );
    points[6_v] = Vector3f( 0, 2, 0 );
    // 46 is degenerate

    Triangulation t( 8 );
    t[0_f] = { 0_v,1_v,4_v };
    t[1_f] = { 0_v,4_v,6_v };
    t[2_f] = { 0_v,6_v,3_v };
    t[3_f] = { 4_v,1_v,2_v };
    t[4_f] = { 4_v,2_v,5_v };
    t[5_f] = { 4_v,5_v,6_v };
    t[6_f] = { 6_v,5_v,2_v };
    t[7_f] = { 6_v,2_v,3_v };
    Mesh mesh = Mesh::fromTriangles( points, t );

    DecimateSettings dsettings
    {
        .strategy = DecimateStrategy::ShortestEdgeFirst,
        .maxEdgeLenAfterCollapse = 0.1f,
        .criticalTriAspectRatio = 1e4f,
        .tinyEdgeLength = 0.025f,
        .collapsePosition = CollapsePosition::BetterEnd, // this decreases probability of normal inversion near mesh degenerations
        .maxAngleChange = PI_F / 3
    };
    // only allow collapsing 46 edge
    dsettings.preCollapse = [&mesh] ( EdgeId e, const Vector3f )->bool
    {
        auto l = mesh.topology.left( e );
        auto r = mesh.topology.right( e );
        return ( l == 1_f && r == 5_f ) || ( l == 5_f && r == 1_f );
    };
    auto res = decimateMesh( mesh, dsettings );
    EXPECT_EQ( res.vertsDeleted, 1 );

    // rotate triangulation in a way that 46 edge is further from beginning than 26 and 24 (to change decimation queue order)
    std::swap( t[1_f], t[7_f] );
    std::swap( t[5_f], t[6_f] );
    mesh = Mesh::fromTriangles( points, t ); // reversed
    // only allow to collapse 46 edge
    dsettings.preCollapse = [&mesh] ( EdgeId e, const Vector3f )->bool
    {
        auto l = mesh.topology.left( e );
        auto r = mesh.topology.right( e );
        return ( l == 6_f && r == 7_f ) || ( l == 7_f && r == 6_f );
    };
    res = decimateMesh( mesh, dsettings );
    EXPECT_EQ( res.vertsDeleted, 1 );
}

static void testResolveDegen( const char * offMesh, float maxError, int vertsDeleted, int facesDeleted )
{
    std::istringstream s( offMesh );
    auto maybeMesh = MeshLoad::fromOff( s );
    EXPECT_TRUE( maybeMesh );

    DecimateSettings dsettings
    {
        .strategy = DecimateStrategy::ShortestEdgeFirst,
        .maxCollapsibleEdgeLen = maxError,
        .criticalTriAspectRatio = 1000,
        .tinyEdgeLength = 0.1f * maxError,
        .stabilizer = 1e-6f,
        .collapsePosition = CollapsePosition::BetterEnd,
        .maxAngleChange = PI_F / 3
    };

    auto res = decimateMesh( *maybeMesh, dsettings );
    EXPECT_EQ( res.vertsDeleted, vertsDeleted );
    EXPECT_EQ( res.facesDeleted, facesDeleted );
}

TEST( MRMesh, MeshDecimateResolveDegen )
{
    // this case failed before special treatment of pockets in checkDeloneQuadrangle
    testResolveDegen
    (
        "OFF\n"
        "8 8 0\n"
        "\n"
        "0.25991842 0.11936638 0.40698087\n"
        "0.22987929 0.1279805 0.40149236\n"
        "0.25991842 0.11936638 0.4017116\n"
        "0.25991842 0.11936644 0.40171158\n"
        "0.25831458 0.113773495 0.395957\n"
        "0.25991842 0.11936644 0.39124623\n"
        "0.22980908 0.1280007 0.37024236\n"
        "0.25991842 0.11936638 0.37573087\n"
        "\n"
        "3 0 1 2\n"
        "3 3 4 0\n"
        "3 5 2 1\n"
        "3 6 7 5\n"
        "3 7 3 0\n"
        "3 7 4 3\n"
        "3 5 0 2\n"
        "3 0 5 7\n", 8e-6f, 1, 2
    );

    // this case failed before special treatment of pockets in checkDeloneQuadrangle
    testResolveDegen
    (
        "OFF\n"
        "9 8 0\n"
        "\n"
        "0.25991842 0.11936644 0.4636269\n"
        "0.23033604 0.12784958 0.46399236\n"
        "0.25991842 0.11936638 0.45374623\n"
        "0.25991842 0.11936638 0.46948087\n"
        "0.2422457 0.12443432 0.47700337\n"
        "0.25991842 0.11936638 0.4642116\n"
        "0.25991842 0.11936644 0.46421158\n"
        "0.25985792 0.11915526 0.46666718\n"
        "0.25979832 0.118947595 0.4617465\n"
        "\n"
        "3 0 1 2\n"
        "3 3 4 5\n"
        "3 0 5 4\n"
        "3 2 6 3\n"
        "3 7 3 6\n"
        "3 8 6 2\n"
        "3 0 3 5\n"
        "3 2 3 0\n", 8e-6f, 1, 2
    );

    // this case failed before special treatment of MultipleEdge error in MeshDecimate
    testResolveDegen
    (
        "OFF\n"
        "13 18 0\n"
        "\n"
        "0.36842522 -0.004279927 -0.0077246428\n"
        "0.36842522 -0.0042799567 -0.0077246446\n"
        "0.36842522 -0.004279927 -0.0077246428\n"
        "0.36411813 -0.019299522 -0.023349643\n"
        "0.36842522 -0.004279927 -0.0077246428\n"
        "0.3727323 0.010739669 -0.023349643\n"
        "0.36411813 -0.019299552 -0.023349643\n"
        "0.36842522 -0.004279927 -0.013974667\n"
        "0.3598111 -0.034319118 -0.0077246428\n"
        "0.36842522 -0.0042799567 -0.0077246428\n"
        "0.37273225 0.010739639 -0.023349643\n"
        "0.37273225 0.010739639 0.007900357\n"
        "0.36411813 -0.019299552 0.007900357\n"
        "\n"
        "3 0 1 2\n"
        "3 3 2 1\n"
        "3 4 1 5\n"
        "3 1 4 3\n"
        "3 0 5 1\n"
        "3 8 9 6\n"
        "3 10 9 11\n"
        "3 9 12 11\n"
        "3 4 0 7\n"
        "3 0 4 5\n"
        "3 7 0 9\n"
        "3 7 9 10\n"
        "3 9 2 6\n"
        "3 2 9 0\n"
        "3 2 7 6\n"
        "3 7 2 4\n"
        "3 4 2 3\n"
        "3 9 8 12\n", 3e-5f, 6, 12
    );
}

// a flip element becomes a collapse with the cost increased by adjustCollapse and returns in the queue, then the collapse fails,
// and the retry in the other end became the same flip again, endlessly
TEST( MRMesh, MeshDecimateFlipRetryAdjusted )
{
    Mesh mesh = makeTorus( 1.0f, 0.3f, 64, 32 );
    std::mt19937 gen( 5 );
    const float len = mesh.averageEdgeLength();
    for ( auto & p : mesh.points )
        for ( int i = 0; i < 3; ++i )
            p[i] += 0.5f * len * ( float( gen() ) / float( 0xFFFFFFFFu ) - 0.5f );
    // an endless loop is stopped after many calls of adjustCollapse by too large cost, which drops the element
    constexpr int maxCalls = 1'000'000;
    std::atomic<int> numCalls{ 0 }; // adjustCollapse is called from several threads during queue updates
    const auto res = decimateMesh( mesh, { .maxError = 0.01f * mesh.computeBoundingBox().diagonal(), .maxAngleChange = PI_F / 3,
        .adjustCollapse = [&]( UndirectedEdgeId, float & errorSq, Vector3f & ) { errorSq = ++numCalls < maxCalls ? 1.5f * errorSq : FLT_MAX; } } );
    EXPECT_LT( numCalls.load(), maxCalls );
    EXPECT_GT( res.facesDeleted, 0 );
}

TEST( MRMesh, MeshDecimateOtherEnd )
{
    // prism of height 2 whose side has a tiny stair step: wall b-c, strip c-a 0.014 wide, wall a-e;
    // edge c-a is the cheapest to collapse, its optimal position and keeping c make too thin triangles, but keeping a removes the step
    const VertCoords points
    {
        { -0.2f, 1.1f, 2 }, { 0, 0.165f, 2 }, { 0, 0, 2 }, { 0.014f, 0, 2 }, { 0.6f, -10, 2 }, { 20, -10, 2 }, { 20, 40, 2 }, { -0.2f, 40, 2 }, // k b c a e f g h
        { -0.2f, 1.1f, 0 }, { 0, 0.165f, 0 }, { 0, 0, 0 }, { 0.6f, -10, 0 }, { 20, -10, 0 }, { 20, 40, 0 }, { -0.2f, 40, 0 }               // k0 b0 c0 e0 f0 g0 h0
    };
    const Triangulation t
    {
        { 2_v, 3_v, 1_v }, { 6_v, 1_v, 3_v }, { 4_v, 6_v, 3_v }, { 1_v, 6_v, 0_v }, { 4_v, 5_v, 6_v }, { 0_v, 6_v, 7_v },      // top
        { 9_v, 2_v, 1_v }, { 9_v, 10_v, 2_v }, { 2_v, 10_v, 3_v }, { 10_v, 4_v, 3_v }, { 10_v, 11_v, 4_v },                // b-c, strip c-a, a-e
        { 8_v, 9_v, 0_v }, { 0_v, 9_v, 1_v }, { 11_v, 12_v, 5_v }, { 11_v, 5_v, 4_v }, { 12_v, 13_v, 6_v }, { 12_v, 6_v, 5_v },  // k-b, e-f, f-g
        { 13_v, 14_v, 7_v }, { 13_v, 7_v, 6_v }, { 14_v, 8_v, 0_v }, { 14_v, 0_v, 7_v },                                    // g-h, h-k
        { 13_v, 9_v, 8_v }, { 13_v, 10_v, 9_v }, { 13_v, 11_v, 10_v }, { 13_v, 12_v, 11_v }, { 13_v, 8_v, 14_v }            // bottom
    };
    Mesh mesh = Mesh::fromTriangles( points, t );
    const auto res = decimateMesh( mesh, { .maxError = 0.03f, .stabilizer = 1e-5f } );
    EXPECT_EQ( res.vertsDeleted, 1 );
    EXPECT_FALSE( mesh.topology.hasVert( 2_v ) );
    EXPECT_EQ( mesh.points[3_v], points[3_v] );
}

TEST( MRMesh, MeshDecimateFlipRetry )
{
    // on this noisy torus a flip element becomes a collapse in the cheaper end, which fails,
    // and the retry in the other end becomes the same flip again; decimation used to repeat it forever
    Mesh mesh = makeTorus( 1.0f, 0.3f, 32, 16 );
    std::mt19937 gen( 5 );
    const float len = mesh.averageEdgeLength();
    for ( auto & p : mesh.points )
        for ( int i = 0; i < 3; ++i )
            p[i] += 0.5f * len * ( float( gen() ) / float( 0xFFFFFFFFu ) - 0.5f );
    const auto res = decimateMesh( mesh, { .maxError = 0.01f * mesh.computeBoundingBox().diagonal(), .maxAngleChange = PI_F / 3 } );
    EXPECT_GT( res.facesDeleted, 0 );
}

static Mesh makeNoisyTorus( float noise ) // in average edge lengths
{
    Mesh torus = makeTorus( 1.0f, 0.3f, 256, 128 );
    std::mt19937 gen( 5 );
    const float len = torus.averageEdgeLength();
    for ( auto & p : torus.points )
        for ( int i = 0; i < 3; ++i )
            p[i] += noise * len * ( float( gen() ) / float( 0xFFFFFFFFu ) - 0.5f );
    return torus;
}

// edge flips near the vertices shared by several parts must not depend on the changes made by other threads
TEST( MRMesh, MeshDecimatePartsFlips )
{
    const auto torus = makeNoisyTorus( 0.3f );
    const DecimateSettings settings{ .maxError = 1000000, .maxDeletedFaces = 59000, .maxAngleChange = PI_F / 3, .subdivideParts = 64 };
    auto mesh1 = torus;
    tbb::task_arena( 1 ).execute( [&] { decimateMesh( mesh1, settings ); } );
    for ( int i = 0; i < 3; ++i )
    {
        auto mesh = torus;
        decimateMesh( mesh, settings );
        EXPECT_TRUE( mesh.topology.checkValidity() );
        EXPECT_TRUE( mesh == mesh1 );
    }
}

// the flips postponed in the parts are made after the parts are united
TEST( MRMesh, MeshDecimatePartsAllFlips )
{
    const auto torus = makeNoisyTorus( 0.8f );
    auto numEdgesToFlip = []( const Mesh & mesh, const DecimateSettings & settings )
    {
        const DeloneSettings ds{ .maxAngleChange = settings.maxAngleChange, .criticalTriAspectRatio = settings.criticalTriAspectRatio };
        int res = 0;
        for ( auto ue : undirectedEdges( mesh.topology ) )
            if ( !checkDeloneQuadrangleInMesh( mesh, ue, ds ) )
                ++res;
        return res;
    };
    for ( int parts : { 1, 2, 64 } )
    {
        // no edge is short enough for a collapse, so there are only flips
        const DecimateSettings settings{ .maxError = 1000000, .maxCollapsibleEdgeLen = 0, .maxAngleChange = PI_F / 3, .subdivideParts = parts };
        auto mesh = torus;
        EXPECT_GT( numEdgesToFlip( mesh, settings ), 1000 );
        EXPECT_EQ( decimateMesh( mesh, settings ).facesDeleted, 0 );
        // 0 on x64, the tolerance is for other floating-point arithmetic; more than 10 edges remain if the postponed flips are lost
        EXPECT_LE( numEdgesToFlip( mesh, settings ), 3 ) << parts;
    }
}

TEST( MRMesh, DecimateFixedBoundary )
{
    // half of a torus, whose two boundary circles shall stay unchanged
    const Mesh mesh0 = []
    {
        Mesh m = makeTorus( 1.0f, 0.3f, 64, 16 );
        FaceBitSet half( m.topology.faceSize() );
        for ( auto f : m.topology.getValidFaces() )
            if ( m.triCenter( f ).x < 0 )
                half.set( f );
        m.topology.deleteFaces( half );
        return m;
    }();
    auto bdVerts = getBoundaryVerts( mesh0.topology );
    const auto len = mesh0.averageEdgeLength();
    auto expectFixed = [&]( const Mesh & mesh, const VertBitSet & fixed )
    {
        int changed = 0;
        for ( auto v : fixed )
            if ( !mesh.topology.hasVert( v ) || mesh.points[v] != mesh0.points[v] )
                ++changed;
        EXPECT_EQ( changed, 0 );
    };

    Mesh mesh = mesh0;
    remesh( mesh, { .targetEdgeLen = 3 * len, .frozenBoundary = true } );
    expectFixed( mesh, bdVerts );

    // not-flippable edges near the boundary
    mesh = mesh0;
    auto notFlippable = getIncidentEdges( mesh0.topology, getIncidentFaces( mesh0.topology, bdVerts ) );
    remesh( mesh, { .targetEdgeLen = 3 * len, .frozenBoundary = true, .notFlippable = &notFlippable } );
    expectFixed( mesh, bdVerts );

    // the boundary of the region is fixed as well
    mesh = mesh0;
    FaceBitSet region( mesh0.topology.faceSize() );
    for ( auto f : mesh0.topology.getValidFaces() )
        if ( mesh0.triCenter( f ).y > 0 )
            region.set( f );
    const auto regionBd = getBoundaryVerts( mesh0.topology, &region );
    remesh( mesh, { .targetEdgeLen = 3 * len, .frozenBoundary = true, .region = &region } );
    expectFixed( mesh, regionBd );

    for ( auto [strategy, maxError, maxCollapsibleEdgeLen] : { std::tuple{ DecimateStrategy::MinimizeError, 0.01f, FLT_MAX },
        std::tuple{ DecimateStrategy::MinimizeError, FLT_MAX, FLT_MAX }, std::tuple{ DecimateStrategy::ShortestEdgeFirst, FLT_MAX, 3 * len } } )
        for ( bool touchNearBdEdges : { true, false } )
            for ( int parts : { 1, 8 } )
                for ( auto givenBd : { (VertBitSet*)nullptr, &bdVerts } )
                {
                    SCOPED_TRACE( testing::Message() << "strategy " << int( strategy ) << ", maxError " << maxError << ", maxCollapsibleEdgeLen " << maxCollapsibleEdgeLen
                        << ", touchNearBdEdges " << touchNearBdEdges << ", parts " << parts << ", bdVerts " << ( givenBd != nullptr ) );
                    mesh = mesh0;
                    const auto res = decimateMesh( mesh, { .strategy = strategy, .maxError = maxError, .maxCollapsibleEdgeLen = maxCollapsibleEdgeLen, .maxDeletedFaces = mesh0.topology.numValidFaces() / 2,
                        .touchNearBdEdges = touchNearBdEdges, .touchBdVerts = false, .bdVerts = givenBd, .subdivideParts = parts } );
                    EXPECT_GT( res.vertsDeleted, 0 );
                    expectFixed( mesh, bdVerts );
                }

    // an edge that touches the boundary after its flip must not be collapsed later, moving or deleting a boundary vertex
    Mesh noisy = mesh0;
    std::mt19937 gen( 1 );
    for ( auto v : noisy.topology.getValidVerts() )
        if ( !bdVerts.test( v ) )
            for ( int i = 0; i < 3; ++i )
                noisy.points[v][i] += 0.6f * len * ( float( gen() ) / float( 0xFFFFFFFFu ) - 0.5f );
    for ( int parts : { 1, 8 } )
    {
        SCOPED_TRACE( testing::Message() << "flips, parts " << parts );
        mesh = noisy;
        const auto res = decimateMesh( mesh, { .maxError = FLT_MAX, .maxDeletedFaces = mesh0.topology.numValidFaces() * 9 / 10,
            .touchNearBdEdges = false, .maxAngleChange = PI_F / 3, .subdivideParts = parts } );
        EXPECT_GT( res.vertsDeleted, 0 );
        expectFixed( mesh, bdVerts );
    }

    // adjustCollapse does not move a fixed vertex
    mesh = mesh0;
    decimateMesh( mesh, { .maxError = FLT_MAX, .maxDeletedFaces = mesh0.topology.numValidFaces() / 2, .touchBdVerts = false,
        .adjustCollapse = []( UndirectedEdgeId, float &, Vector3f & pos ) { pos.z += 0.001f; } } );
    expectFixed( mesh, bdVerts );

    // a zero-length edge of a fixed vertex: a fan of 6 triangles around vertex 0, which coincides with boundary vertex 1;
    // the triangle ( 1, 0, 6 ) is first to orient the edge from vertex 1
    VertCoords fanPoints( 7 );
    Triangulation fanTris{ { 1_v, 0_v, 6_v } };
    for ( int i = 0; i < 6; ++i )
    {
        fanPoints[VertId( i + 1 )] = Vector3f( std::cos( i * PI_F / 3 ), std::sin( i * PI_F / 3 ), 0 );
        if ( i < 5 )
            fanTris.push_back( { 0_v, VertId( i + 1 ), VertId( i + 2 ) } );
    }
    fanPoints[0_v] = fanPoints[1_v];
    Mesh fan = Mesh::fromTriangles( fanPoints, fanTris );
    EXPECT_EQ( decimateMesh( fan, { .maxError = 1e-4f, .touchBdVerts = false } ).vertsDeleted, 1 );
    EXPECT_TRUE( fan.topology.hasVert( 1_v ) );
}

TEST( MRMesh, DecimateTinyEdgeFixedVertex )
{
    // tiny edge 0-1 cannot collapse, because both its ends are connected with vertex 3;
    // so vertex 2 of degree 3 inside triangle 0-1-3 is deleted instead, unless it is fixed or its edges cannot be collapsed
    const Mesh mesh0 = Mesh::fromTriangles( { { 0, 0, 0 }, { 0.01f, 0, 0 }, { 0.005f, 0.3f, 0 }, { 0.005f, 1, 0 }, { 0.005f, -1, 0 } },
        { { 0_v, 1_v, 2_v }, { 1_v, 3_v, 2_v }, { 3_v, 0_v, 2_v }, { 1_v, 0_v, 4_v } } );
    auto keeps2 = [&]( DecimateSettings settings )
    {
        Mesh mesh = mesh0;
        settings.strategy = DecimateStrategy::ShortestEdgeFirst;
        settings.maxCollapsibleEdgeLen = 0.05f;
        settings.tinyEdgeLength = 0.02f;
        settings.collapsePosition = CollapsePosition::BetterEnd;
        decimateMesh( mesh, settings );
        return mesh.topology.hasVert( 2_v );
    };
    EXPECT_FALSE( keeps2( {} ) );

    VertBitSet fixed( 5 );
    fixed.set( 2_v );
    EXPECT_TRUE( keeps2( { .touchBdVerts = false, .bdVerts = &fixed } ) );

    UndirectedEdgeBitSet edges( mesh0.topology.undirectedEdgeSize() );
    edges.set( mesh0.topology.findEdge( 0_v, 1_v ).undirected() );
    EXPECT_TRUE( keeps2( { .edgesToCollapse = &edges } ) );
}

TEST( MRMesh, DecimateObjectMeshDataShortAttributes )
{
    const Mesh original = makeSphere( { .numMeshVertices = 400 } );
    ObjectMeshData data;
    data.mesh = std::make_shared<Mesh>( original );
    // gaps in face ids, so that packing moves faces
    FaceBitSet del( original.topology.faceSize() );
    for ( FaceId f( 0 ); f < 20; ++f )
        del.set( f );
    data.mesh->deleteFaces( del );
    const auto & t = data.mesh->topology;

    // no color and texture for the last face, and no uv for the last vertex
    data.faceColors.resize( size_t( t.lastValidFace() ) );
    for ( FaceId f( 0 ); f < data.faceColors.size(); ++f )
        data.faceColors[f] = Color( int( f ) % 256, int( f ) / 256, 0 );
    data.uvCoordinates.resize( size_t( t.lastValidVert() ) );
    for ( VertId v( 0 ); v < data.uvCoordinates.size(); ++v )
        data.uvCoordinates[v] = { float( v ), 0.0f };
    data.texturePerFace.resize( size_t( t.lastValidFace() ) );
    for ( FaceId f( 0 ); f < data.texturePerFace.size(); ++f )
        data.texturePerFace[f] = TextureId( int( f ) % 3 + 1 );
    const auto before = data.clone();
    std::map<std::tuple<float, float, float>, VertId> vertAt;
    for ( auto v : t.getValidVerts() )
    {
        const auto p = data.mesh->points[v];
        vertAt[{ p.x, p.y, p.z }] = v;
    }

    decimateObjectMeshData( data, { .maxDeletedVertices = 0, .packMesh = true } );

    // only the packing has happened, and old elements kept their attributes
    ASSERT_EQ( t.numValidFaces(), before.mesh->topology.numValidFaces() );
    EXPECT_EQ( data.faceColors.size(), t.faceSize() );
    EXPECT_EQ( data.texturePerFace.size(), t.faceSize() );
    EXPECT_EQ( data.uvCoordinates.size(), t.vertSize() );
    for ( auto f : t.getValidFaces() )
    {
        const auto pf = findProjection( data.mesh->triCenter( f ), *before.mesh ).proj.face;
        if ( pf < before.faceColors.size() )
        {
            EXPECT_EQ( data.faceColors[f], before.faceColors[pf] );
            EXPECT_EQ( data.texturePerFace[f], before.texturePerFace[pf] );
        }
        else
        {
            // the face without texture gets the first one, not an invalid id
            EXPECT_EQ( data.texturePerFace[f], TextureId( 0 ) );
        }
    }
    for ( auto v : t.getValidVerts() )
    {
        const auto p = data.mesh->points[v];
        const auto pv = vertAt.at( { p.x, p.y, p.z } );
        if ( pv < before.uvCoordinates.size() )
        {
            EXPECT_EQ( data.uvCoordinates[v], before.uvCoordinates[pv] );
        }
    }
}

TEST( MRMesh, RemeshTargetTriCountBeyondInt )
{
    // area / targetTriArea ~ 2e13 does not fit in int: nothing to decimate, and no overflow
    Mesh sphere = makeUVSphere( 1000.f, 8, 8 );
    const auto numFaces = sphere.topology.numValidFaces();
    RemeshSettings rs;
    rs.maxEdgeSplits = 100;
    EXPECT_TRUE( remesh( sphere, rs ) );
    EXPECT_TRUE( sphere.topology.checkValidity() );
    EXPECT_GT( sphere.topology.numValidFaces(), numFaces );
}

TEST( MRMesh, RemeshKeepsSharpEdges )
{
    // edge flips across the cube's edges used to be limited only by the absolute deviation 1, losing 1/3 of the volume
    const Mesh cube = makeCube();
    Mesh mesh = cube;
    RemeshSettings rs;
    rs.targetEdgeLen = 0.05f;
    rs.maxAngleChangeAfterFlip = PI_F;
    EXPECT_TRUE( remesh( mesh, rs ) );
    EXPECT_TRUE( mesh.topology.checkValidity() );
    EXPECT_GT( mesh.topology.numValidFaces(), 1000 );
    EXPECT_NEAR( mesh.volume(), 1.0, 0.01 );
    float maxDist = 0;
    for ( auto v : mesh.topology.getValidVerts() )
        maxDist = std::max( maxDist, std::sqrt( findProjection( mesh.points[v], cube ).distSq ) );
    EXPECT_LT( maxDist, rs.targetEdgeLen );

    // decimation used to cut the corners off, deleting the vertex of each corner
    for ( auto v : cube.topology.getValidVerts() )
        EXPECT_LT( findProjection( cube.points[v], mesh ).distSq, 1e-12f );
}

TEST( MRMesh, MeshDecimateNoFold )
{
    // box [0,1]x[0,1]x[0,2] with tiny top triangle (c,a,b) at the corner (0,0,2);
    // moving b onto a deletes it, side triangle (b0,c,b) turns by almost 90 degrees and folds onto its new neighbour (c0,a,c)
    const float d = 0.01f, h = 0.2f;
    const VertCoords points
    {
        { 0, 0, 2 }, { d, 0.001f, 2 }, { 0, h, 2 }, { 1, 0, 2 }, { 1, 1, 2 }, { 0, 1, 2 }, // c, a, b, top corners
        { 0, 0, 0 }, { d, 0, 0 }, { 0, h, 0 }, { 1, 0, 0 }, { 1, 1, 0 }, { 0, 1, 0 }        // c0, a0, b0, bottom corners
    };
    const Triangulation t
    {
        { 0_v, 1_v, 2_v }, { 1_v, 3_v, 4_v }, { 1_v, 4_v, 2_v }, { 2_v, 4_v, 5_v },      // top
        { 6_v, 7_v, 1_v }, { 6_v, 1_v, 0_v }, { 7_v, 9_v, 3_v }, { 7_v, 3_v, 1_v },      // y = 0
        { 8_v, 0_v, 2_v }, { 6_v, 0_v, 8_v }, { 8_v, 2_v, 5_v }, { 8_v, 5_v, 11_v },     // x = 0
        { 9_v, 10_v, 4_v }, { 9_v, 4_v, 3_v }, { 10_v, 11_v, 5_v }, { 10_v, 5_v, 4_v },  // x = 1, y = 1
        { 10_v, 9_v, 7_v }, { 10_v, 7_v, 6_v }, { 10_v, 6_v, 8_v }, { 10_v, 8_v, 11_v }  // bottom
    };
    Mesh mesh = Mesh::fromTriangles( points, t );
    ASSERT_TRUE( mesh.topology.isClosed() );

    UndirectedEdgeBitSet edgesToCollapse( mesh.topology.undirectedEdgeSize() );
    edgesToCollapse.set( mesh.topology.findEdge( 1_v, 2_v ).undirected() );
    DecimateSettings settings
    {
        .maxError = 0.05f, // allows moving b onto a, but not a onto b
        .maxTriangleAspectRatio = FLT_MAX,
        .collapsePosition = CollapsePosition::BetterEnd,
        .edgesToCollapse = &edgesToCollapse
    };
    decimateMesh( mesh, settings );
    for ( auto ue : undirectedEdges( mesh.topology ) )
        EXPECT_GT( dot( mesh.normal( mesh.topology.left( ue ) ), mesh.normal( mesh.topology.right( ue ) ) ), -0.5f );
}

// without stabilizer all collapses on a plane have zero error
TEST( MRMesh, MeshDecimatePlaneNoStabilizer )
{
    constexpr int n = 60;
    VertCoords points;
    Triangulation t;
    for ( int j = 0; j <= n; ++j )
        for ( int i = 0; i <= n; ++i )
            points.push_back( { float( i ), float( j ), 0 } );
    auto id = []( int i, int j ) { return VertId( j * ( n + 1 ) + i ); };
    for ( int j = 0; j < n; ++j )
        for ( int i = 0; i < n; ++i )
        {
            t.push_back( { id( i, j ), id( i + 1, j ), id( i + 1, j + 1 ) } );
            t.push_back( { id( i, j ), id( i + 1, j + 1 ), id( i, j + 1 ) } );
        }
    Mesh mesh = Mesh::fromTriangles( std::move( points ), t );
    const int numVerts = mesh.topology.numValidVerts();
    const auto res = decimateMesh( mesh, { .maxError = 0, .stabilizer = 0, .maxDeletedVertices = numVerts * 9 / 10 } );
    EXPECT_EQ( res.vertsDeleted, numVerts * 9 / 10 );
    EXPECT_EQ( res.errorIntroduced, 0 );
    for ( auto v : mesh.topology.getValidVerts() )
        EXPECT_EQ( mesh.points[v].z, 0 );
}

// if only zero-length edges can be collapsed, then the decimation does not compute quadratic forms, and the result is the same as with them
TEST( MRMesh, MeshDecimateZeroLengthEdges )
{
    auto mesh = makeUVSphere( 1, 32, 32 );
    int numZeroEdges = 0;
    for ( auto ue : undirectedEdges( mesh.topology ) )
    {
        if ( ue % 7 == 0 )
        {
            mesh.points[mesh.topology.dest( ue )] = mesh.orgPnt( ue );
        }
    }
    for ( auto ue : undirectedEdges( mesh.topology ) )
        numZeroEdges += mesh.orgPnt( ue ) == mesh.destPnt( ue );
    EXPECT_GT( numZeroEdges, 100 );

    DecimateSettings settings
    {
        .strategy = DecimateStrategy::ShortestEdgeFirst,
        .maxCollapsibleEdgeLen = 0,
        .maxTriangleAspectRatio = FLT_MAX,
        .preventNormalFlips = false,
        .collapsePosition = CollapsePosition::BetterEnd
    };
    auto mesh1 = mesh;
    auto mesh2 = mesh;
    const auto res = decimateMesh( mesh, settings );
    EXPECT_GT( res.vertsDeleted, 100 );
    EXPECT_TRUE( mesh.topology.checkValidity() );

    auto forms = computeFormsAtVertices( mesh1, settings.stabilizer, settings.angleWeightedDistToPlane );
    settings.vertForms = &forms;
    const auto res1 = decimateMesh( mesh1, settings );
    EXPECT_EQ( res.vertsDeleted, res1.vertsDeleted );
    EXPECT_EQ( res.facesDeleted, res1.facesDeleted );
    EXPECT_EQ( mesh, mesh1 );

    // these collapses have no error, so even the strictest limit does not change anything, with the computed forms and without them
    settings.maxError = 0;
    auto mesh3 = mesh2;
    forms.clear(); // to be computed again
    decimateMesh( mesh2, settings );
    EXPECT_EQ( mesh, mesh2 );
    settings.vertForms = nullptr;
    decimateMesh( mesh3, settings );
    EXPECT_EQ( mesh, mesh3 );
}

// canFlip can prohibit flips, and preFlip is called before every flip; and CollapsePosition::AnyEnd keeps the limits
TEST( MRMesh, MeshDecimateFlipCallbacks )
{
    auto mesh = makeUVSphere( 1, 32, 32 );
    const auto topology0 = mesh.topology;
    UndirectedEdgeBitSet flipped( topology0.undirectedEdgeSize() );
    const float maxLen = 0.05f;
    DecimateSettings settings
    {
        .strategy = DecimateStrategy::ShortestEdgeFirst,
        .maxCollapsibleEdgeLen = maxLen,
        .collapsePosition = CollapsePosition::AnyEnd,
        .maxAngleChange = PI_F / 3,
        .preCollapse = [&] ( EdgeId e, const Vector3f& pos )
        {
            EXPECT_LE( mesh.edgeLength( e ), maxLen );
            EXPECT_TRUE( pos == mesh.orgPnt( e ) ); // one of the ends remains
            return true;
        },
        .preFlip = [&] ( UndirectedEdgeId ue )
        {
            EXPECT_TRUE( mesh.topology.isInnerEdge( ue ) );
            flipped.set( ue );
        }
    };
    const auto res = decimateMesh( mesh, settings );
    EXPECT_GT( res.vertsDeleted, 0 );
    EXPECT_TRUE( mesh.topology.checkValidity() );
    EXPECT_TRUE( flipped.any() );

    // without collapses only the flipped edges change their ends
    mesh = makeUVSphere( 1, 32, 32 );
    flipped.reset();
    settings.preCollapse = [] ( EdgeId, const Vector3f& ) { return false; };
    decimateMesh( mesh, settings );
    EXPECT_TRUE( flipped.any() );
    for ( auto ue : undirectedEdges( topology0 ) )
    {
        if ( !flipped.test( ue ) )
        {
            EXPECT_EQ( topology0.org( ue ), mesh.topology.org( ue ) );
            EXPECT_EQ( topology0.dest( ue ), mesh.topology.dest( ue ) );
        }
    }

    // only permitted edges are flipped
    mesh = makeUVSphere( 1, 32, 32 );
    flipped.reset();
    settings.canFlip = [] ( UndirectedEdgeId ue ) { return ue % 2 == 0; };
    decimateMesh( mesh, settings );
    EXPECT_TRUE( flipped.any() );
    for ( auto ue : flipped )
    {
        EXPECT_EQ( ue % 2, 0 );
    }

    // nothing changes if all flips and collapses are prohibited
    mesh = makeUVSphere( 1, 32, 32 );
    flipped.reset();
    std::atomic<int> numAsked{ 0 };
    settings.canFlip = [&] ( UndirectedEdgeId ) { ++numAsked; return false; };
    decimateMesh( mesh, settings );
    EXPECT_GT( numAsked, 0 );
    EXPECT_TRUE( flipped.none() );
    EXPECT_EQ( mesh.topology, topology0 );
}

} //namespace MR
