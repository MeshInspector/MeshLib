#include <MRMesh/MRTunnelDetector.h>
#include <MRMesh/MRMakeSphereMesh.h>
#include <MRMesh/MRMesh.h>
#include <MRMesh/MRTorus.h>
#include <MRMesh/MRUnionFind.h>
#include <MRMesh/MRBitSet.h>
#include <MRMesh/MREdgeMetric.h>
#include <MRMesh/MRInTreePathBuilder.h>
#include <MRMesh/MREdgePaths.h>
#include <MRMesh/MRCube.h>
#include <MRMesh/MRMeshComponents.h>
#include <MRMesh/MRConstants.h>
#include <MRMesh/MRRingIterator.h>
#include <cfloat>
#include <gtest/gtest.h>

namespace MR
{

TEST( MRMesh, FindMultiBoundaryNeighborhoods )
{
    // tube circumference is 2*pi*0.1, so a neighborhood of radius 0.5 wraps around it, and one of radius 0.2 does not
    const auto torus = makeTorus( 1.0f, 0.1f, 64, 16 );
    const auto all = findMultiBoundaryNeighborhoods( torus );
    ASSERT_TRUE( all.has_value() );
    EXPECT_EQ( *all, torus.topology.getValidFaces() );

    const auto none = findMultiBoundaryNeighborhoods( torus, { .radius = 0.2f } );
    ASSERT_TRUE( none.has_value() );
    EXPECT_TRUE( none->none() );

    const auto sphere = makeUVSphere( 1.0f, 32, 32 );
    const auto sphereRes = findMultiBoundaryNeighborhoods( sphere );
    ASSERT_TRUE( sphereRes.has_value() );
    EXPECT_TRUE( sphereRes->none() );

    // by default, the neighborhoods surrounding the hole have two boundaries
    auto holed = makeUVSphere( 1.0f, 32, 32 );
    FaceBitSet cap( holed.topology.faceSize() );
    for ( auto f : holed.topology.getValidFaces() )
        if ( holed.triCenter( f ).z > 0.99f )
            cap.set( f );
    holed.topology.deleteFaces( cap );
    ASSERT_EQ( holed.topology.findHoleRepresentiveEdges().size(), 1 );
    const auto holedRes = findMultiBoundaryNeighborhoods( holed, { .radius = 1.0f } );
    ASSERT_TRUE( holedRes.has_value() );
    EXPECT_TRUE( holedRes->any() );

    // if the hole is not a boundary, then the neighborhoods around it or touching it have only one boundary
    const auto holedIgnoreRes = findMultiBoundaryNeighborhoods( holed, { .radius = 1.0f, .ignoreHoleBoundaries = true } );
    ASSERT_TRUE( holedIgnoreRes.has_value() );
    EXPECT_TRUE( holedIgnoreRes->none() );

    // a strip of width 0.2: a neighborhood across it has two boundary paths between the holes on its sides,
    // but only one boundary loop if the holes are not ignored
    constexpr int nx = 100, ny = 2;
    VertCoords points;
    for ( int y = 0; y <= ny; ++y )
        for ( int x = 0; x <= nx; ++x )
            points.push_back( Vector3f( 0.1f * x, 0.1f * y, 0.0f ) );
    Triangulation t;
    const auto id = [&]( int x, int y ) { return VertId( y * ( nx + 1 ) + x ); };
    for ( int y = 0; y < ny; ++y )
        for ( int x = 0; x < nx; ++x )
        {
            t.push_back( { id( x, y ), id( x + 1, y ), id( x + 1, y + 1 ) } );
            t.push_back( { id( x, y ), id( x + 1, y + 1 ), id( x, y + 1 ) } );
        }
    const auto strip = Mesh::fromTriangles( points, t );
    const auto stripLoopsRes = findMultiBoundaryNeighborhoods( strip );
    ASSERT_TRUE( stripLoopsRes.has_value() );
    EXPECT_TRUE( stripLoopsRes->none() );
    const auto stripRes = findMultiBoundaryNeighborhoods( strip, { .ignoreHoleBoundaries = true } );
    ASSERT_TRUE( stripRes.has_value() );
    // near the ends of the strip, a neighborhood has a boundary only on one side
    for ( auto f : strip.topology.getValidFaces() )
    {
        if ( const auto x = strip.triCenter( f ).x; x > 0.5f && x < 0.1f * nx - 0.5f )
        {
            EXPECT_TRUE( stripRes->test( f ) );
        }
    }

    // with a smaller minimum, more triangles near the ends of the strip are selected; no triangle is in that many neighborhoods
    const auto stripRes1 = findMultiBoundaryNeighborhoods( strip, { .minNeighborhoods = 1, .ignoreHoleBoundaries = true } );
    ASSERT_TRUE( stripRes1.has_value() );
    EXPECT_TRUE( stripRes->is_subset_of( *stripRes1 ) );
    const auto stripResMany = findMultiBoundaryNeighborhoods( strip, { .minNeighborhoods = strip.topology.numValidVerts(), .ignoreHoleBoundaries = true } );
    ASSERT_TRUE( stripResMany.has_value() );
    EXPECT_TRUE( stripResMany->none() );
}

TEST( MRMesh, FindMinimalSpanningTree )
{
    const auto torus = makeTorus( 1.0f, 0.1f, 64, 16 );
    const auto tree = findMinimalSpanningTree( torus, false, edgeLengthMetric( torus ) );
    ASSERT_TRUE( tree.has_value() );

    // spanning tree of a connected mesh has exactly (numVerts - 1) edges, and they form no cycle
    EXPECT_EQ( tree->count() + 1, torus.topology.numValidVerts() );
    UnionFind<VertId> uf( torus.topology.vertSize() );
    for ( UndirectedEdgeId ue : *tree )
        EXPECT_TRUE( uf.unite( torus.topology.org( ue ), torus.topology.dest( ue ) ).second );

    // closed genus-1 surface has exactly two basis tunnel loops
    const auto loops = detectBasisTunnels( torus );
    ASSERT_TRUE( loops.has_value() );
    EXPECT_EQ( loops->size(), 2 );
}

namespace
{

// brute force: cuts the mesh along the loop of edge e and returns the area of the part to the left of the loop,
// or FLT_MAX if the loop does not separate the mesh with its holes filled (or without filling if !fillHoles)
float bruteForceLoopLeftArea( const Mesh & mesh, const InTreePathBuilder & builder, EdgeId e, bool fillHoles = true )
{
    const auto & topology = mesh.topology;
    auto loop = builder.build( topology.dest( e ), topology.org( e ) );
    if ( loop.empty() )
        return FLT_MAX;
    loop.push_back( e );

    UndirectedEdgeBitSet cut( topology.undirectedEdgeSize() );
    for ( auto le : loop )
        cut.set( le.undirected() );
    const auto [parts, numParts] = MeshComponents::getAllComponentsMap( mesh, MeshComponents::FaceIncidence::PerEdge, &cut );

    // every hole is filled by a node after the parts, joined with the parts along its edges not on the loop
    Vector<int, EdgeId> edge2node( topology.edgeSize(), -1 );
    int numNodes = numParts;
    for ( auto e0 : fillHoles ? topology.findHoleRepresentiveEdges() : std::vector<EdgeId>{} )
    {
        const int hole = numNodes++;
        for ( auto he : leftRing( topology, e0 ) )
            edge2node[he] = hole;
    }
    UnionFind<FaceId> nodes( numNodes );
    for ( EdgeId he{ 0 }; he < topology.edgeSize(); ++he )
        if ( edge2node[he] >= 0 && !cut.test( he.undirected() ) )
            nodes.unite( FaceId( edge2node[he] ), FaceId( (int)parts[topology.right( he )] ) );
    auto leftNode = [&]( EdgeId le ) // -1 for an unfilled hole
    {
        const int n = topology.left( le ) ? (int)parts[topology.left( le )] : edge2node[le];
        return n < 0 ? -1 : (int)nodes.find( FaceId( n ) );
    };

    // the loop can split the mesh in more than two parts, each part is either to the left or to the right of the loop
    BitSet leftNodes( numNodes ), rightNodes( numNodes );
    for ( auto le : loop )
    {
        if ( auto n = leftNode( le ); n >= 0 )
            leftNodes.set( n );
        if ( auto n = leftNode( le.sym() ); n >= 0 )
            rightNodes.set( n );
    }
    if ( leftNodes.intersects( rightNodes ) )
        return FLT_MAX; // both sides of the loop are connected

    double res = 0;
    for ( auto f : topology.getValidFaces() )
        if ( leftNodes.test( nodes.find( FaceId( (int)parts[f] ) ) ) )
            res += mesh.area( f );
    return float( res );
}

struct LoopCounts
{
    int separating = 0;
    int notSeparating = 0;
    int withoutLoop = 0; // the ends of the edge are in different trees of the forest
    int separatingOnlyWithHoles = 0; // not separating the mesh with its holes filled, but separating the mesh itself
};

// compares computeTreeLoopLeftAreas for given tree (forest) with brute force for every edge of the mesh
LoopCounts checkLoopLeftAreas( const Mesh & mesh, const UndirectedEdgeBitSet & tree )
{
    LoopCounts res;
    const auto leftArea = computeTreeLoopLeftAreas( mesh, tree );
    const InTreePathBuilder builder( mesh.topology, tree );
    const float totalArea = (float)mesh.area();
    for ( EdgeId e{ 0 }; e < mesh.topology.edgeSize(); ++e )
    {
        if ( mesh.topology.isLoneEdge( e ) )
            continue;
        if ( tree.test( e.undirected() ) )
        {
            EXPECT_EQ( leftArea[e], 0.0f );
            continue;
        }
        if ( builder.build( mesh.topology.dest( e ), mesh.topology.org( e ) ).empty() )
        {
            EXPECT_EQ( leftArea[e], FLT_MAX );
            ++res.withoutLoop;
            continue;
        }
        const auto expected = bruteForceLoopLeftArea( mesh, builder, e );
        if ( expected == FLT_MAX )
        {
            EXPECT_EQ( leftArea[e], FLT_MAX );
            ++res.notSeparating;
            if ( bruteForceLoopLeftArea( mesh, builder, e, false ) != FLT_MAX )
                ++res.separatingOnlyWithHoles;
        }
        else
        {
            EXPECT_NEAR( leftArea[e], expected, 1e-4f * totalArea );
            ++res.separating;
        }
    }
    return res;
}

// the same for the minimal spanning tree of the mesh
LoopCounts checkLoopLeftAreas( const Mesh & mesh )
{
    const auto tree = findMinimalSpanningTree( mesh, false, edgeLengthMetric( mesh ) );
    EXPECT_TRUE( tree.has_value() );
    return tree ? checkLoopLeftAreas( mesh, *tree ) : LoopCounts{};
}

} //anonymous namespace

TEST( MRMesh, ComputeTreeLoopLeftAreas )
{
    // genus 0: every loop separates
    auto c = checkLoopLeftAreas( makeUVSphere( 1.0f, 16, 16 ) );
    EXPECT_GT( c.separating, 0 );
    EXPECT_EQ( c.notSeparating, 0 );
    EXPECT_EQ( c.withoutLoop, 0 );

    // genus 1: some loops do not separate
    c = checkLoopLeftAreas( makeTorus( 1.0f, 0.3f, 16, 8 ) );
    EXPECT_GT( c.separating, 0 );
    EXPECT_GT( c.notSeparating, 0 );
    EXPECT_EQ( c.withoutLoop, 0 );

    // sphere with two holes (an open tube): every loop separates, including the ones around the tube
    auto makeTube = []( bool simpleBoundaries )
    {
        auto tube = makeUVSphere( 1.0f, 16, 16 );
        FaceBitSet polar( tube.topology.faceSize() );
        for ( auto f : tube.topology.getValidFaces() )
        {
            VertId vs[3];
            tube.topology.getTriVerts( f, vs );
            const bool inCap = simpleBoundaries ?
                // all vertices are in polar caps
                std::abs( tube.points[vs[0]].z ) > 0.8f && std::abs( tube.points[vs[1]].z ) > 0.8f && std::abs( tube.points[vs[2]].z ) > 0.8f :
                // the center is in polar caps, which leaves triangles with a vertex not connected to the tree by inner edges
                std::abs( tube.triCenter( f ).z ) > 0.8f;
            if ( inCap )
                polar.set( f );
        }
        tube.topology.deleteFaces( polar );
        return tube;
    };

    const auto tube = makeTube( true );
    EXPECT_EQ( tube.topology.findHoleRepresentiveEdges().size(), 2 );
    c = checkLoopLeftAreas( tube );
    EXPECT_GT( c.separating, 0 );
    EXPECT_EQ( c.notSeparating, 0 );
    EXPECT_EQ( c.withoutLoop, 0 );

    // edges of the triangles hanging on the holes have no loops, but all other loops separate
    const auto tube2 = makeTube( false );
    EXPECT_EQ( tube2.topology.findHoleRepresentiveEdges().size(), 2 );
    c = checkLoopLeftAreas( tube2 );
    EXPECT_GT( c.separating, 0 );
    EXPECT_EQ( c.notSeparating, 0 );
    EXPECT_GT( c.withoutLoop, 0 );

    // a forest of two trees on a closed mesh: the edges between the trees have no loops,
    // and the triangles on both sides of them are merged
    {
        const auto sphere = makeUVSphere( 1.0f, 16, 16 );
        auto forest = *findMinimalSpanningTree( sphere, false, edgeLengthMetric( sphere ) );
        forest.reset( forest.find_first() );
        c = checkLoopLeftAreas( sphere, forest );
        EXPECT_GT( c.separating, 0 );
        EXPECT_EQ( c.notSeparating, 0 );
        EXPECT_GT( c.withoutLoop, 0 );
    }

    // two connected components of different areas
    auto two = makeUVSphere( 1.0f, 16, 16 );
    two.addMesh( makeTorus( 1.0f, 0.3f, 16, 8 ) );
    c = checkLoopLeftAreas( two );
    EXPECT_GT( c.separating, 0 );
    EXPECT_GT( c.notSeparating, 0 );
    EXPECT_EQ( c.withoutLoop, 0 );
}

TEST( MRMesh, ComputeTreeLoopLeftAreasPinchedHole )
{
    // a 3x3 grid of quads with corner (0,0) glued to (3,3) as v and corner (3,0) glued to (0,3) as u:
    // the only hole passes v, u, v, u, and filling it gives a torus;
    // a loop through v with the hole's corners at v on its opposite sides separates the mesh in two parts sharing only u,
    // but it does not separate the mesh with its hole filled, so the result is FLT_MAX
    constexpr int n = 3;
    VertCoords points;
    VertId ids[n + 1][n + 1];
    for ( int y = 0; y <= n; ++y )
        for ( int x = 0; x <= n; ++x )
        {
            if ( x == n && y == n )
                ids[x][y] = ids[0][0];
            else if ( x == 0 && y == n )
                ids[x][y] = ids[n][0];
            else
            {
                ids[x][y] = points.endId();
                points.push_back( Vector3f( float( x ), float( y ), 0.0f ) );
            }
        }
    Triangulation t;
    for ( int y = 0; y < n; ++y )
        for ( int x = 0; x < n; ++x )
        {
            t.push_back( { ids[x][y], ids[x + 1][y], ids[x + 1][y + 1] } );
            t.push_back( { ids[x][y], ids[x + 1][y + 1], ids[x][y + 1] } );
        }
    const auto mesh = Mesh::fromTriangles( points, t );
    ASSERT_EQ( mesh.topology.numValidVerts(), 14 );
    ASSERT_EQ( mesh.topology.numValidFaces(), 18 );
    ASSERT_EQ( mesh.topology.findHoleRepresentiveEdges().size(), 1 );

    const auto c = checkLoopLeftAreas( mesh );
    EXPECT_GT( c.separating, 0 );
    EXPECT_GT( c.notSeparating, 0 );
    EXPECT_GT( c.separatingOnlyWithHoles, 0 );
}

TEST( MRMesh, ComputeTreeLoopLeftAreasVertexTouching )
{
    // two hexagonal fans sharing one ring vertex: one hole goes around both of them
    VertCoords points;
    Triangulation t;
    auto addFan = [&]( Vector3f center, VertId shared, int sharedIndex )
    {
        const VertId c = points.endId();
        points.push_back( center );
        VertId ring[6];
        for ( int i = 0; i < 6; ++i )
        {
            if ( i == sharedIndex )
                ring[i] = shared;
            else
            {
                ring[i] = points.endId();
                const float a = float( i * PI / 3 );
                points.push_back( center + Vector3f( std::cos( a ), std::sin( a ), 0.0f ) );
            }
        }
        for ( int i = 0; i < 6; ++i )
            t.push_back( { c, ring[i], ring[( i + 1 ) % 6] } );
        return ring[0];
    };
    const auto shared = addFan( Vector3f(), VertId(), -1 ); // ring vertex (1,0,0)
    addFan( Vector3f( 2.0f, 0.0f, 0.0f ), shared, 3 );      // its ring vertex #3 is (1,0,0) as well
    const auto mesh = Mesh::fromTriangles( points, t );
    ASSERT_EQ( mesh.topology.numValidVerts(), 13 );
    ASSERT_EQ( mesh.topology.findHoleRepresentiveEdges().size(), 1 );

    const auto tree = findMinimalSpanningTree( mesh, false, edgeLengthMetric( mesh ) );
    ASSERT_TRUE( tree.has_value() );
    EXPECT_EQ( tree->count() + 1, mesh.topology.numValidVerts() );
    const auto leftArea = computeTreeLoopLeftAreas( mesh, *tree );

    // both fans are counted in every loop, so the areas of the two sides sum to the total area;
    // the tree consists of the spokes, so every loop goes around one triangle, and the side with that triangle has exactly its area
    const float totalArea = (float)mesh.area();
    int numChecked = 0;
    for ( EdgeId e{ 0 }; e < mesh.topology.edgeSize(); e += 2 )
    {
        if ( mesh.topology.isLoneEdge( e ) || tree->test( e.undirected() ) )
            continue;
        ASSERT_NE( leftArea[e], FLT_MAX );
        ASSERT_NE( leftArea[e.sym()], FLT_MAX );
        EXPECT_GT( leftArea[e], 0.0f );
        EXPECT_GT( leftArea[e.sym()], 0.0f );
        EXPECT_NEAR( leftArea[e] + leftArea[e.sym()], totalArea, 1e-5f * totalArea );
        const EdgeId withFace = mesh.topology.left( e ) ? e : e.sym();
        EXPECT_NEAR( leftArea[withFace], mesh.area( mesh.topology.left( withFace ) ), 1e-5f * totalArea );
        ++numChecked;
    }
    EXPECT_EQ( numChecked, 12 ); // all ring edges
}

TEST( MRMesh, FindMinimalSpanningTreeWithBoundary )
{
    // sphere with deleted polar caps: some remaining triangles hang on the holes,
    // and their apex vertices have only boundary edges
    auto tube = makeUVSphere( 1.0f, 16, 16 );
    FaceBitSet polar( tube.topology.faceSize() );
    for ( auto f : tube.topology.getValidFaces() )
        if ( std::abs( tube.triCenter( f ).z ) > 0.8f )
            polar.set( f );
    tube.topology.deleteFaces( polar );
    tube.pack();
    const int numVerts = tube.topology.numValidVerts();

    auto checkForest = [&]( const UndirectedEdgeBitSet & tree )
    {
        UnionFind<VertId> uf( tube.topology.vertSize() );
        for ( UndirectedEdgeId ue : tree )
            EXPECT_TRUE( uf.unite( tube.topology.org( ue ), tube.topology.dest( ue ) ).second );
    };

    // inner edges only: the apex vertices are not connected to the tree
    const auto innerTree = findMinimalSpanningTree( tube, false, edgeLengthMetric( tube ) );
    ASSERT_TRUE( innerTree.has_value() );
    checkForest( *innerTree );
    for ( UndirectedEdgeId ue : *innerTree )
        EXPECT_FALSE( tube.topology.isBdEdge( ue ) );
    EXPECT_LT( innerTree->count() + 1, numVerts );

    // with boundary edges: the tree spans all vertices
    const auto fullTree = findMinimalSpanningTree( tube, true, edgeLengthMetric( tube ) );
    ASSERT_TRUE( fullTree.has_value() );
    checkForest( *fullTree );
    EXPECT_EQ( fullTree->count() + 1, numVerts );
}

TEST( MRMesh, InTreePathBuilder )
{
    // two cubes: spanning forest consists of two trees
    auto mesh = makeCube();
    const auto numCubeVerts = mesh.topology.numValidVerts();
    mesh.addMesh( makeCube( Vector3f::diagonal( 1.0f ), Vector3f::diagonal( 2.0f ) ) );
    const auto tree = findMinimalSpanningTree( mesh, false, edgeLengthMetric( mesh ) );
    ASSERT_TRUE( tree.has_value() );
    EXPECT_EQ( tree->count() + 2, mesh.topology.numValidVerts() );

    const InTreePathBuilder builder( mesh.topology, *tree );
    const VertId a( 0 ), b( numCubeVerts - 1 ), c( numCubeVerts );

    const auto path = builder.build( a, b );
    ASSERT_FALSE( path.empty() );
    EXPECT_TRUE( isEdgePath( mesh.topology, path ) );
    EXPECT_EQ( mesh.topology.org( path.front() ), a );
    EXPECT_EQ( mesh.topology.dest( path.back() ), b );
    for ( auto e : path )
        EXPECT_TRUE( tree->test( e.undirected() ) );

    EXPECT_TRUE( builder.build( a, a ).empty() );
    EXPECT_TRUE( builder.build( a, c ).empty() ); // different trees

    // direction-dependent metric to check that the edges are taken in the direction of the path
    const EdgeMetric metric = [&]( EdgeId e ) { return mesh.edgeLength( e.undirected() ) + ( e.odd() ? 1.0f : 0.0f ); };
    EXPECT_EQ( builder.calcPathMetric( a, a, metric ), 0.0 );
    EXPECT_EQ( builder.calcPathMetric( a, c, metric ), DBL_MAX );
    for ( auto u : mesh.topology.getValidVerts() )
        for ( auto v : mesh.topology.getValidVerts() )
        {
            const auto p = builder.build( u, v );
            const double expected = p.empty() && u != v ? DBL_MAX : calcPathMetric( p, metric );
            EXPECT_NEAR( builder.calcPathMetric( u, v, metric ), expected, 1e-6 );
            if ( expected == DBL_MAX )
                continue;
            EXPECT_NEAR( builder.calcPathMetric( u, v, metric, expected + 1e-3 ), expected, 1e-6 );
            if ( expected > 0 )
            {
                EXPECT_GT( builder.calcPathMetric( u, v, metric, expected / 2 ), expected / 2 );
            }
        }
}

} //namespace MR
