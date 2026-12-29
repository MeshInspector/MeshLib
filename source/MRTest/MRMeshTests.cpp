#include <MRMesh/MRMesh.h>
#include <MRMesh/MRMeshBuilder.h>
#include <MRMesh/MRBitSet.h>
#include <MRMesh/MRCube.h>
#include <gtest/gtest.h>
#include <MRMesh/MRBitSetParallelFor.h>
#include <MRMesh/MRPartMappingAdapters.h>
#include <MRMesh/MRMakeSphereMesh.h>
#include <MRMesh/MRAABBTree.h>
#include <MRMesh/MRDipole.h>
#include <MRMesh/MRBuffer.h>
#include <MRMesh/MRMapOrHashMap.h>
#include <atomic>

namespace MR
{

TEST(MRMesh, FindSharpEdges)
{
    Mesh mesh = makeCube();
    EXPECT_EQ( mesh.topology.undirectedEdgeSize(), 18 ); // 12 cube edges and 6 diagonals of its sides

    // cube edges have the cosine 0, the diagonals have the cosine 1
    EXPECT_EQ( mesh.findSharpEdges( -0.5f, 0.5f ).count(), 12 );
    EXPECT_EQ( mesh.findSharpEdges( 0.5f, 1.0f ).count(), 6 );
    EXPECT_EQ( mesh.findSharpEdges( -1.0f, 1.0f ).count(), 18 );
    EXPECT_EQ( mesh.findSharpEdges( 0.1f, 0.5f ).count(), 0 );

    EXPECT_EQ( mesh.findCreaseEdges( 0.1f ), mesh.findSharpEdges( -1.0f, std::cos( 0.1f ) ) );
    EXPECT_EQ( mesh.findCreaseEdges( 0.1f ).count(), 12 );
    EXPECT_EQ( mesh.findCreaseEdges( 2.0f ).count(), 0 );
}

TEST( MRMesh, AddOwnPoint )
{
    Mesh mesh = makeCube();
    mesh.topology.vertResize( 100000 );
    mesh.points.resize( 100000 );
    const auto p = mesh.points[5_v];
    auto ownPoint = [&]() -> const Vector3f &
    {
        mesh.points.vec.shrink_to_fit(); // so the new point moves all others
        return mesh.points[5_v];
    };

    const auto v = mesh.addPoint( ownPoint() );
    EXPECT_EQ( mesh.points[v], p );
    mesh.splitEdge( 0_e, ownPoint() );
    EXPECT_EQ( mesh.orgPnt( 0_e ), p );
    const auto fv = mesh.splitFace( 0_f, ownPoint() );
    EXPECT_EQ( mesh.points[fv], p );
}

TEST(MRMesh, Pack)
{
    Triangulation t{
        { 0_v, 1_v, 2_v },
        { 0_v, 2_v, 3_v }
    };
    Mesh mesh;
    EXPECT_TRUE( mesh.topology.checkValidity() );

    mesh.topology = MeshBuilder::fromTriangles( t );
    mesh.points.emplace_back( 0.f, 0.f, 0.f );
    mesh.points.emplace_back( 1.f, 0.f, 0.f );
    mesh.points.emplace_back( 1.f, 1.f, 0.f );
    mesh.points.emplace_back( 0.f, 1.f, 0.f );

    EXPECT_TRUE( mesh.topology.checkValidity() );
    EXPECT_EQ( mesh.points.size(), 4 );
    EXPECT_EQ( mesh.topology.edgePerVertex().size(), 4 );
    EXPECT_EQ( mesh.topology.edgePerFace().size(), 2 );
    EXPECT_EQ( mesh.topology.lastNotLoneEdge(), EdgeId(9) ); // 5*2 = 10 half-edges in total

    Mesh dbl = mesh;
    dbl.addMesh( mesh );
    EXPECT_TRUE( dbl.topology.checkValidity() );
    EXPECT_EQ( dbl.points.size(), 8 );
    EXPECT_EQ( dbl.topology.numValidVerts(), 8 );
    EXPECT_EQ( dbl.topology.numValidFaces(), 4 );
    EXPECT_EQ( dbl.topology.lastNotLoneEdge(), EdgeId(19) ); // 10*2 = 20 half-edges in total

    mesh.topology.deleteFace( 1_f );
    EXPECT_TRUE( mesh.topology.checkValidity() );
    EXPECT_EQ( mesh.points.size(), 4 );
    EXPECT_EQ( mesh.topology.edgePerVertex().size(), 4 );
    EXPECT_EQ( mesh.topology.edgePerFace().size(), 2 );

    mesh.pack();
    EXPECT_TRUE( mesh.topology.checkValidity() );
    EXPECT_EQ( mesh.points.size(), 3 );
    EXPECT_EQ( mesh.topology.edgePerVertex().size(), 3 );
    EXPECT_EQ( mesh.topology.numValidVerts(), 3 );
    EXPECT_EQ( mesh.topology.edgePerFace().size(), 1 );
    EXPECT_EQ( mesh.topology.numValidFaces(), 1 );
    EXPECT_EQ( mesh.topology.lastNotLoneEdge(), EdgeId(5) ); // 3*2 = 6 half-edges in total

    mesh.topology.deleteFace( FaceId( 0 ) );
    EXPECT_TRUE( mesh.topology.checkValidity() );
    EXPECT_EQ( mesh.points.size(), 3 );
    EXPECT_EQ( mesh.topology.edgePerVertex().size(), 3 );
    EXPECT_EQ( mesh.topology.edgePerFace().size(), 1 );

    mesh.pack();
    EXPECT_TRUE( mesh.topology.checkValidity() );
    EXPECT_EQ( mesh.points.size(), 0 );
    EXPECT_EQ( mesh.topology.edgePerVertex().size(), 0 );
    EXPECT_EQ( mesh.topology.edgePerFace().size(), 0 );
    EXPECT_EQ( mesh.topology.lastNotLoneEdge(), EdgeId() );
}

TEST(MRMesh, Pack2)
{
    auto mesh = makeCube();
    mesh.topology.deleteFace( 2_f );
    mesh.topology.deleteFace( 5_f );
    mesh.invalidateCaches();
    EXPECT_EQ( mesh.topology.faceSize(), 12 );
    EXPECT_EQ( mesh.topology.vertSize(), 8 );
    EXPECT_EQ( mesh.topology.undirectedEdgeSize(), 18 );

    auto fs = mesh.topology.getValidFaces();

    FaceMap packedToOrgFace;
    mesh.pack( Tgt2SrcMaps( &packedToOrgFace, nullptr, nullptr ) );
    EXPECT_EQ( mesh.topology.faceSize(), 10 );
    EXPECT_EQ( mesh.topology.vertSize(), 8 );
    EXPECT_EQ( mesh.topology.undirectedEdgeSize(), 17 );

    FaceBitSet fsAfterPack( mesh.topology.numValidFaces(), false );
    BitSetParallelForAll( fsAfterPack, [&]( FaceId f )
    {
        if ( fs.test( packedToOrgFace[f] ) )
            fsAfterPack.set( f );
    });
    EXPECT_EQ( fsAfterPack, mesh.topology.getValidFaces() );
}

TEST(MRMesh, AddPartByMask) 
{
    Triangulation t{
        { 0_v, 1_v, 2_v },
        { 0_v, 2_v, 3_v }
    };
    Mesh mesh;
    mesh.topology = MeshBuilder::fromTriangles( t );
    mesh.points.emplace_back( 0.f, 0.f, 0.f );
    mesh.points.emplace_back( 1.f, 0.f, 0.f );
    mesh.points.emplace_back( 1.f, 1.f, 0.f );
    mesh.points.emplace_back( 0.f, 1.f, 0.f );

    EXPECT_EQ( mesh.points.size(), 4 );
    EXPECT_EQ( mesh.topology.edgePerVertex().size(), 4 );
    EXPECT_EQ( mesh.topology.numValidVerts(), 4 );
    EXPECT_EQ( mesh.topology.edgePerFace().size(), 2 );
    EXPECT_EQ( mesh.topology.numValidFaces(), 2 );
    EXPECT_EQ( mesh.topology.lastNotLoneEdge(), 9_e ); // 5*2 = 10 half-edges in total

    Mesh mesh2 = mesh;
    FaceBitSet faces( 2 );
    faces.set( 1_f );

    auto meshIntoMesh2 = FaceMapOrHashMap::createHashMap();
    FaceMapOrHashMap mesh2IntoMesh;
    PartMapping mapping;
    mapping.src2tgtFaces = &meshIntoMesh2;
    mapping.tgt2srcFaces = &mesh2IntoMesh;

    mesh.addMeshPart( { mesh2, &faces }, mapping );
    EXPECT_TRUE( meshIntoMesh2.getHashMap() != nullptr );
    for ( auto [f, f2] : *meshIntoMesh2.getHashMap() )
        EXPECT_EQ( getAt( mesh2IntoMesh, f2 ), f );

    faces.set( 0_f ); // set an id without mapping
    auto added = faces.getMapping( *meshIntoMesh2.getHashMap() );

    EXPECT_EQ( mesh.points.size(), 7 );
    EXPECT_EQ( mesh.topology.edgePerVertex().size(), 7 );
    EXPECT_EQ( mesh.topology.numValidVerts(), 7 );
    EXPECT_EQ( mesh.topology.edgePerFace().size(), 3 );
    EXPECT_EQ( mesh.topology.numValidFaces(), 3 );
    EXPECT_EQ( mesh.topology.lastNotLoneEdge(), 15_e ); // 8*2 = 16 half-edges in total

    faces.set( 0_f );
    faces.reset( 1_f );
    mesh.addMeshPart( { mesh2, &faces } );

    EXPECT_EQ( mesh.points.size(), 10 );
    EXPECT_EQ( mesh.topology.edgePerVertex().size(), 10 );
    EXPECT_EQ( mesh.topology.numValidVerts(), 10 );
    EXPECT_EQ( mesh.topology.edgePerFace().size(), 4 );
    EXPECT_EQ( mesh.topology.numValidFaces(), 4 );
    EXPECT_EQ( mesh.topology.lastNotLoneEdge(), 21_e ); // 11*2 = 22 half-edges in total
}

TEST(MRMesh, AddPartByMaskOnVacantElements)
{
    auto cube = makeCube();

    // mesh1 has two cube components
    Mesh mesh1;
    mesh1.addMesh( cube );
    FaceBitSet fs = mesh1.topology.getValidFaces();
    mesh1.addMesh( cube );

    // mesh2 has the first cube component deleted
    Mesh mesh2 = mesh1;
    EXPECT_EQ( mesh1, mesh2 );
    auto vacant = mesh2.deleteFacesFindVacant( fs );
    EXPECT_EQ( vacant.faces, fs );
    EXPECT_EQ( vacant.edges.count(), cube.topology.computeNotLoneUndirectedEdges() );
    EXPECT_EQ( vacant.verts.count(), cube.topology.numValidVerts() );

    // mesh3 = mesh2 + first cube from mesh1
    Mesh mesh3 = mesh2;
    EXPECT_EQ( mesh3, mesh2 );
    mesh3.addMeshPart( { mesh1, &fs } );
    EXPECT_EQ( mesh3.topology.numValidFaces(), mesh1.topology.numValidFaces() );
    EXPECT_NE( mesh1.topology.getValidFaces(), mesh2.topology.getValidFaces() );
    EXPECT_NE( mesh1.topology.getValidVerts(), mesh2.topology.getValidVerts() );

    // put first cube from mesh1 in vacant space of mesh2
    mesh2.addMeshPart( { mesh1, &fs }, {}, &vacant );
    EXPECT_EQ( vacant.edges.count(), 0 );
    EXPECT_EQ( vacant.verts.count(), 0 );
    EXPECT_EQ( vacant.faces.count(), 0 );
    EXPECT_EQ( mesh2, mesh1 );
}

TEST(MRMesh, AddPartByMaskAndStitch) 
{
    Triangulation t{ { 0_v, 1_v, 2_v } };
    auto topology0 = MeshBuilder::fromTriangles( t );
    auto topology1 = topology0;

    // stitch along open contour
    std::vector<EdgePath> c0 = { { topology0.findEdge( 1_v, 0_v ) } };
    std::vector<EdgePath> c1 = { { topology1.findEdge( 0_v, 1_v ) } };
    auto topologyRes = topology0;
    EXPECT_TRUE( topologyRes.addPartByMask( topology1, topology1.getValidFaces(), false, c0, c1 ) );
    EXPECT_TRUE( topologyRes.checkValidity() );
    EXPECT_EQ( topologyRes.numValidVerts(), 4 );
    EXPECT_EQ( topologyRes.numValidFaces(), 2 );
    EXPECT_EQ( topologyRes.lastNotLoneEdge(), 9_e ); // 5*2 = 10 half-edges in total

    // stitch along closed contour
    c0 = { { topology0.findEdge( 1_v, 0_v ) }, { topology0.findEdge( 0_v, 2_v ) }, { topology0.findEdge( 2_v, 1_v ) } };
    c1 = { { topology1.findEdge( 0_v, 1_v ) }, { topology1.findEdge( 1_v, 2_v ) }, { topology1.findEdge( 2_v, 0_v ) } };
    topologyRes = topology0;
    EXPECT_TRUE( topologyRes.addPartByMask( topology1, topology1.getValidFaces(), false, c0, c1 ) );
    EXPECT_TRUE( topologyRes.checkValidity() );
    EXPECT_EQ( topologyRes.numValidVerts(), 3 );
    EXPECT_EQ( topologyRes.numValidFaces(), 2 );
    EXPECT_EQ( topologyRes.lastNotLoneEdge(), 5_e ); // 3*2 = 6 half-edges in total
}

TEST(MRMesh, AddPartByMaskAndStitchBadInput)
{
    Triangulation t{ { 0_v, 1_v, 2_v } };
    const auto topology0 = MeshBuilder::fromTriangles( t );
    const auto topology1 = topology0;
    const EdgePath good0 = { topology0.findEdge( 1_v, 0_v ) }; // no left face here
    const EdgePath good1 = { topology1.findEdge( 0_v, 1_v ) }; // no right face here

    auto topologyRes = topology0;
    EXPECT_TRUE( topologyRes.addPartByMask( topology1, topology1.getValidFaces(), false, { good0 }, { good1 } ) );
    EXPECT_TRUE( topologyRes.checkValidity() );

    // each bad input must be rejected leaving the target topology intact
    auto rejected = [&]( const std::vector<EdgePath> & c0, const std::vector<EdgePath> & c1, bool flipOrientation = false )
    {
        auto tgt = topology0;
        const bool res = tgt.addPartByMask( topology1, topology1.getValidFaces(), flipOrientation, c0, c1 );
        EXPECT_TRUE( tgt == topology0 );
        EXPECT_TRUE( tgt.checkValidity() );
        return res;
    };

    EXPECT_FALSE( rejected( { good0 }, {} ) );                                                    // different number of contours
    EXPECT_FALSE( rejected( { good0 }, { { good1[0], topology1.findEdge( 1_v, 2_v ) } } ) );       // different contour sizes
    EXPECT_FALSE( rejected( { { topology0.findEdge( 0_v, 1_v ) } }, { good1 } ) );                 // this edge has left face
    EXPECT_FALSE( rejected( { good0 }, { good0 } ) );                                             // from edge is free on the stitched side
    EXPECT_FALSE( rejected( { good0 }, { good1 }, true ) );                                       // flipOrientation swaps the sides required
    EXPECT_FALSE( rejected( { good0, good0 }, { good1, { topology1.findEdge( 1_v, 2_v ) } } ) );   // this edge is stitched twice
    EXPECT_FALSE( rejected( { good0, { topology0.findEdge( 0_v, 2_v ) } }, { good1, good1 } ) );   // from edge is stitched twice
}

// The classic sandclock: two triangles joined at one shared vertex. Its single hole loop passes that
// vertex twice, and stitching a mirrored copy of the same topology along the loop would close each
// lobe into its own pillow, leaving the shared vertex with two disjoint edge rings. addPartByMask
// must detect this and reject the call keeping the target topology intact.
TEST(MRMesh, AddPartByMaskAndStitchPinched)
{
    Triangulation t{ { 0_v, 2_v, 1_v }, { 2_v, 4_v, 3_v } };
    const auto topology0 = MeshBuilder::fromTriangles( t );
    ASSERT_EQ( topology0.numValidVerts(), 5 );
    ASSERT_EQ( topology0.numValidFaces(), 2 );
    ASSERT_TRUE( topology0.checkValidity() );

    // the only hole boundary loop, visiting the shared vertex 2_v twice
    const std::vector<EdgePath> contours = { {
        topology0.findEdge( 2_v, 0_v ), topology0.findEdge( 0_v, 1_v ), topology0.findEdge( 1_v, 2_v ),
        topology0.findEdge( 2_v, 3_v ), topology0.findEdge( 3_v, 4_v ), topology0.findEdge( 4_v, 2_v ) } };

    // a mirrored copy of the same topology pairs the two lobes with themselves: rejected
    auto topologyRes = topology0;
    EXPECT_FALSE( topologyRes.addPartByMask( topology0, topology0.getValidFaces(), true, contours, contours ) );
    EXPECT_TRUE( topologyRes == topology0 );
    EXPECT_TRUE( topologyRes.checkValidity() );

    // while a fan patch reaching the pinch through two distinct vertices bridges the lobes: accepted
    Triangulation ft{ { 0_v, 2_v, 1_v }, { 0_v, 3_v, 2_v }, { 0_v, 4_v, 3_v }, { 0_v, 5_v, 4_v } };
    const auto fan = MeshBuilder::fromTriangles( ft ); // a hexagon fan around 0_v: boundary 0-1-2-3-4-5, hole on the left
    ASSERT_TRUE( fan.checkValidity() );
    const std::vector<EdgePath> fanContours = { {
        fan.findEdge( 0_v, 1_v ), fan.findEdge( 1_v, 2_v ), fan.findEdge( 2_v, 3_v ),
        fan.findEdge( 3_v, 4_v ), fan.findEdge( 4_v, 5_v ), fan.findEdge( 5_v, 0_v ) } };
    topologyRes = topology0;
    EXPECT_TRUE( topologyRes.addPartByMask( fan, fan.getValidFaces(), true, contours, fanContours ) );
    EXPECT_EQ( topologyRes.numValidVerts(), 5 ); // two fan verts land in the pinch vertex
    EXPECT_EQ( topologyRes.numValidFaces(), 6 );
    EXPECT_EQ( topologyRes.findHoleRepresentiveEdges().size(), size_t( 0 ) );
    EXPECT_TRUE( topologyRes.checkValidity() );
}

TEST(MRMesh, AddMesh)
{
    auto cube = makeCube();
    cube.topology.deleteFace( 0_f );
    cube.topology.deleteFace( 1_f );
    cube.invalidateCaches();

    Mesh tgt;
    tgt.addMesh( cube );
    const auto nf = tgt.topology.faceSize();
    const auto nv = tgt.topology.vertSize();
    const auto ne = tgt.topology.undirectedEdgeSize();
    EXPECT_EQ( nf, 10 );
    EXPECT_EQ( nv, 8 );
    EXPECT_EQ( ne, 17 );

    auto faceMap = FaceMapOrHashMap::createMap();
    auto vertMap = VertMapOrHashMap::createMap();
    auto edgeMap = WholeEdgeMapOrHashMap::createMap();

    auto faceHashMap = FaceMapOrHashMap::createHashMap();
    auto vertHashMap = VertMapOrHashMap::createHashMap();
    auto edgeHashMap = WholeEdgeMapOrHashMap::createHashMap();

    tgt.addMesh( cube,
    {
        .src2tgtFaces = &faceMap,
        .src2tgtVerts = &vertMap,
        .src2tgtEdges = &edgeMap,
        .tgt2srcFaces = &faceHashMap,
        .tgt2srcVerts = &vertHashMap,
        .tgt2srcEdges = &edgeHashMap
    } );
    EXPECT_EQ( 2 * nf, tgt.topology.faceSize() );
    EXPECT_EQ( 2 * nv, tgt.topology.vertSize() );
    EXPECT_EQ( 2 * ne, tgt.topology.undirectedEdgeSize() );
    EXPECT_EQ( faceMap.getMap()->size(), 12 );
    EXPECT_EQ( vertMap.getMap()->size(), 8 );
    EXPECT_EQ( edgeMap.getMap()->size(), 18 );
    EXPECT_EQ( faceHashMap.getHashMap()->size(), nf );
    EXPECT_EQ( vertHashMap.getHashMap()->size(), nv );
    EXPECT_EQ( edgeHashMap.getHashMap()->size(), ne );

    faceMap.clear();
    vertMap.clear();
    edgeMap.clear();

    faceHashMap.clear();
    vertHashMap.clear();
    edgeHashMap.clear();

    tgt.addMesh( cube,
    {
        .src2tgtFaces = &faceHashMap,
        .src2tgtVerts = &vertHashMap,
        .src2tgtEdges = &edgeHashMap,
        .tgt2srcFaces = &faceMap,
        .tgt2srcVerts = &vertMap,
        .tgt2srcEdges = &edgeMap
    } );
    EXPECT_EQ( 3 * nf, tgt.topology.faceSize() );
    EXPECT_EQ( 3 * nv, tgt.topology.vertSize() );
    EXPECT_EQ( 3 * ne, tgt.topology.undirectedEdgeSize() );
    EXPECT_EQ( faceMap.getMap()->size(), 3 * nf );
    EXPECT_EQ( vertMap.getMap()->size(), 3 * nv );
    EXPECT_EQ( edgeMap.getMap()->size(), 3 * ne );
    EXPECT_EQ( faceHashMap.getHashMap()->size(), nf );
    EXPECT_EQ( vertHashMap.getHashMap()->size(), nv );
    EXPECT_EQ( edgeHashMap.getHashMap()->size(), ne );
}

TEST(MRMesh, AddMeshPart)
{
    const auto cube = makeCube();
    FaceBitSet fs( cube.topology.faceSize(), true );
    fs.reset( 0_f );
    fs.reset( 1_f );
    const MeshPart cubePart( cube, &fs );

    Mesh tgt;
    tgt.addMeshPart( cubePart );
    const auto nf = tgt.topology.faceSize();
    const auto nv = tgt.topology.vertSize();
    const auto ne = tgt.topology.undirectedEdgeSize();
    EXPECT_EQ( nf, 10 );
    EXPECT_EQ( nv, 8 );
    EXPECT_EQ( ne, 17 );

    auto faceMap = FaceMapOrHashMap::createMap();
    auto vertMap = VertMapOrHashMap::createMap();
    auto edgeMap = WholeEdgeMapOrHashMap::createMap();

    auto faceHashMap = FaceMapOrHashMap::createHashMap();
    auto vertHashMap = VertMapOrHashMap::createHashMap();
    auto edgeHashMap = WholeEdgeMapOrHashMap::createHashMap();

    tgt.addMeshPart( cubePart,
    {
        .src2tgtFaces = &faceMap,
        .src2tgtVerts = &vertMap,
        .src2tgtEdges = &edgeMap,
        .tgt2srcFaces = &faceHashMap,
        .tgt2srcVerts = &vertHashMap,
        .tgt2srcEdges = &edgeHashMap
    } );
    EXPECT_EQ( 2 * nf, tgt.topology.faceSize() );
    EXPECT_EQ( 2 * nv, tgt.topology.vertSize() );
    EXPECT_EQ( 2 * ne, tgt.topology.undirectedEdgeSize() );
    EXPECT_EQ( faceMap.getMap()->size(), 12 );
    EXPECT_EQ( vertMap.getMap()->size(), 8 );
    EXPECT_EQ( edgeMap.getMap()->size(), 18 );
    EXPECT_EQ( faceHashMap.getHashMap()->size(), nf );
    EXPECT_EQ( vertHashMap.getHashMap()->size(), nv );
    EXPECT_EQ( edgeHashMap.getHashMap()->size(), ne );

    faceMap.clear();
    vertMap.clear();
    edgeMap.clear();

    faceHashMap.clear();
    vertHashMap.clear();
    edgeHashMap.clear();

    tgt.addMeshPart( cubePart,
    {
        .src2tgtFaces = &faceHashMap,
        .src2tgtVerts = &vertHashMap,
        .src2tgtEdges = &edgeHashMap,
        .tgt2srcFaces = &faceMap,
        .tgt2srcVerts = &vertMap,
        .tgt2srcEdges = &edgeMap
    } );
    EXPECT_EQ( 3 * nf, tgt.topology.faceSize() );
    EXPECT_EQ( 3 * nv, tgt.topology.vertSize() );
    EXPECT_EQ( 3 * ne, tgt.topology.undirectedEdgeSize() );
    EXPECT_EQ( faceMap.getMap()->size(), 3 * nf );
    EXPECT_EQ( vertMap.getMap()->size(), 3 * nv );
    EXPECT_EQ( edgeMap.getMap()->size(), 3 * ne );
    EXPECT_EQ( faceHashMap.getHashMap()->size(), nf );
    EXPECT_EQ( vertHashMap.getHashMap()->size(), nv );
    EXPECT_EQ( edgeHashMap.getHashMap()->size(), ne );
}

TEST( MRMesh, MapOrHashMapForEachParallel )
{
    constexpr int n = 100000;
    for ( bool hash : { false, true } )
    {
        auto map = hash ? VertMapOrHashMap::createHashMap() : VertMapOrHashMap::createMap( n );
        for ( int i = 0; i < n; i += 3 )
            setAt( map, VertId( i ), VertId( n - i ) );
        if ( auto h = map.getHashMap() )
            for ( int i = 0; i < n; i += 9 )
                h->erase( VertId( i ) ); // deleted slots
        std::vector<std::atomic<int>> visits( n );
        map.forEachParallel( [&] ( VertId key, VertId val )
        {
            EXPECT_EQ( val, VertId( n - key ) );
            ++visits[key];
        } );
        int numVisited = 0;
        for ( int i = 0; i < n; ++i )
        {
            const int expected = i % 3 == 0 && !( hash && i % 9 == 0 ) ? 1 : 0;
            EXPECT_EQ( visits[i], expected ) << i;
            numVisited += visits[i];
        }
        EXPECT_EQ( numVisited, hash ? n / 3 + 1 - ( n / 9 + 1 ) : n / 3 + 1 );
    }
}

TEST( MRMesh, BasicExport )
{
    Mesh mesh = makeCube();

    const Vector<ThreeVertIds> triangles = mesh.topology.getAllTriVerts();

    const VertCoords & points = mesh.points;
    const int * vertexTripples = reinterpret_cast<const int*>( triangles.data() );

    (void)points;
    (void)vertexTripples;
}

TEST(MRMesh, SplitEdge)
{
    Triangulation t{
        { VertId{0}, VertId{1}, VertId{2} },
        { VertId{0}, VertId{2}, VertId{3} }
    };
    Mesh mesh;
    mesh.topology = MeshBuilder::fromTriangles( t );
    mesh.points.emplace_back( 0.f, 0.f, 0.f );
    mesh.points.emplace_back( 1.f, 0.f, 0.f );
    mesh.points.emplace_back( 1.f, 1.f, 0.f );
    mesh.points.emplace_back( 0.f, 1.f, 0.f );

    EXPECT_EQ( mesh.topology.numValidVerts(), 4 );
    EXPECT_EQ( mesh.points.size(), 4 );
    EXPECT_EQ( mesh.topology.numValidFaces(), 2 );
    EXPECT_EQ( mesh.topology.lastNotLoneEdge(), EdgeId(9) ); // 5*2 = 10 half-edges in total

    FaceBitSet region( 2 );
    region.set( 0_f );

    auto e02 = mesh.topology.findEdge( VertId{0}, VertId{2} );
    EXPECT_TRUE( e02.valid() );
    auto ex = mesh.splitEdge( e02, &region );
    VertId v02 = mesh.topology.org( e02 );
    EXPECT_EQ( mesh.topology.dest( ex ), v02 );
    EXPECT_EQ( mesh.topology.numValidVerts(), 5 );
    EXPECT_EQ( mesh.points.size(), 5 );
    EXPECT_EQ( mesh.topology.numValidFaces(), 4 );
    EXPECT_EQ( mesh.topology.lastNotLoneEdge(), EdgeId(15) ); // 8*2 = 16 half-edges in total
    EXPECT_EQ( mesh.points[v02], ( Vector3f(.5f, .5f, 0.f) ) );
    EXPECT_EQ( region.count(), 2 );

    auto e01 = mesh.topology.findEdge( VertId{0}, VertId{1} );
    EXPECT_TRUE( e01.valid() );
    auto ey = mesh.splitEdge( e01, &region );
    VertId v01 =  mesh.topology.org( e01 );
    EXPECT_EQ( mesh.topology.dest( ey ), v01 );
    EXPECT_EQ( mesh.topology.numValidVerts(), 6 );
    EXPECT_EQ( mesh.points.size(), 6 );
    EXPECT_EQ( mesh.topology.numValidFaces(), 5 );
    EXPECT_EQ( mesh.topology.lastNotLoneEdge(), EdgeId(19) ); // 10*2 = 20 half-edges in total
    EXPECT_EQ( mesh.points[v01], ( Vector3f(.5f, 0.f, 0.f) ) );
    EXPECT_EQ( region.count(), 3 );
}

TEST(MRMesh, SplitEdge1)
{
    Mesh mesh;
    const auto e01 = mesh.topology.makeEdge();
    mesh.topology.setOrg( e01, mesh.topology.addVertId() );
    mesh.topology.setOrg( e01.sym(), mesh.topology.addVertId() );
    mesh.points.emplace_back( 0.f, 0.f, 0.f );
    mesh.points.emplace_back( 1.f, 0.f, 0.f );

    EXPECT_EQ( mesh.topology.numValidVerts(), 2 );
    EXPECT_EQ( mesh.points.size(), 2 );
    EXPECT_EQ( mesh.topology.lastNotLoneEdge(), EdgeId(1) ); // 1*2 = 2 half-edges in total

    auto ey = mesh.splitEdge( e01 );
    VertId v01 =  mesh.topology.org( e01 );
    EXPECT_EQ( mesh.topology.dest( ey ), v01 );
    EXPECT_EQ( mesh.topology.numValidVerts(), 3 );
    EXPECT_EQ( mesh.points.size(), 3 );
    EXPECT_EQ( mesh.topology.lastNotLoneEdge(), EdgeId(3) ); // 2*2 = 4 half-edges in total
    EXPECT_EQ( mesh.points[v01], ( Vector3f( .5f, 0.f, 0.f ) ) );
}

TEST(MRMesh, SplitFace)
{
    Triangulation t{
        { VertId{0}, VertId{1}, VertId{2} }
    };
    Mesh mesh;
    mesh.topology = MeshBuilder::fromTriangles( t );
    mesh.points.emplace_back( 0.f, 0.f, 0.f );
    mesh.points.emplace_back( 0.f, 0.f, 1.f );
    mesh.points.emplace_back( 0.f, 1.f, 0.f );

    EXPECT_EQ( mesh.topology.numValidVerts(), 3 );
    EXPECT_EQ( mesh.points.size(), 3 );
    EXPECT_EQ( mesh.topology.numValidFaces(), 1 );
    EXPECT_EQ( mesh.topology.lastNotLoneEdge(), EdgeId(5) ); // 3*2 = 6 half-edges in total

    mesh.splitFace( 0_f );
    EXPECT_EQ( mesh.topology.numValidVerts(), 4 );
    EXPECT_EQ( mesh.points.size(), 4 );
    EXPECT_EQ( mesh.topology.numValidFaces(), 3 );
    EXPECT_EQ( mesh.topology.lastNotLoneEdge(), EdgeId(11) ); // 6*2 = 12 half-edges in total
}

TEST( MRMesh, isOutside )
{
    Mesh mesh = makeCube();
    EXPECT_TRUE( mesh.isOutside( Vector3f( 2, 0, 0 ) ) );
    EXPECT_FALSE( mesh.isOutside( Vector3f( 0, 0, 0 ) ) );
}

// packOptimally( false ) orders faces by an already constructed tree, as packOptimally( true ) does, and drops the tree
TEST( MRMesh, PackOptimallyWithCachedTree )
{
    const auto src = makeSphere( { .numMeshVertices = 1000 } );
    Mesh a = src, b = src;
    (void)a.getAABBTree();
    (void)b.getAABBTree();
    a.packOptimally( false );
    b.packOptimally( true );
    EXPECT_FALSE( a.getAABBTreeNotCreate() );
    EXPECT_TRUE( b.getAABBTreeNotCreate() );
    EXPECT_EQ( a.points, b.points );
    EXPECT_EQ( a.topology, b.topology );
    EXPECT_TRUE( a.topology.checkValidity() );
}

// packOptimally( false ) drops the dipoles with the tree: a refit tree and the one rebuilt after packing differ
TEST( MRMesh, PackOptimallyDropsDipoles )
{
    Mesh mesh = makeSphere( { .numMeshVertices = 1000 } );
    (void)mesh.getAABBTree();
    VertBitSet moved( mesh.topology.vertSize() );
    for ( auto v : mesh.topology.getValidVerts() )
    {
        if ( mesh.points[v].x > 0 )
        {
            mesh.points[v].y += 2; // changes the order of the boxes along y
            moved.set( v );
        }
    }
    mesh.updateCaches( &moved ); // refits the tree
    (void)mesh.getDipoles();
    mesh.packOptimally( false );
    const auto & cached = mesh.getDipoles();
    const auto fresh = calcDipoles( mesh.getAABBTree(), mesh );
    ASSERT_EQ( cached.size(), fresh.size() );
    int differ = 0;
    for ( NodeId n( 0 ); n < fresh.size(); ++n )
        if ( cached[n].pos != fresh[n].pos || cached[n].dirArea != fresh[n].dirArea || cached[n].rr != fresh[n].rr )
            ++differ;
    EXPECT_EQ( differ, 0 );
}

} //namespace MR
