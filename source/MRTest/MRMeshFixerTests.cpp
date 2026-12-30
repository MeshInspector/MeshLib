#include <MRMesh/MRMeshFixer.h>
#include <MRMesh/MRMesh.h>
#include <MRMesh/MRMeshBuilder.h>
#include <MRMesh/MRObjectMeshData.h>
#include <MRMesh/MRMeshSubdivide.h>
#include <MRMesh/MRMeshBoolean.h>
#include <MRMesh/MRMeshProject.h>
#include <MRMesh/MRCube.h>
#include <MRMesh/MRCylinder.h>
#include <MRMesh/MRAffineXf3.h>
#include <MRMesh/MRBitSet.h>
#include <MRMesh/MRLineSegm.h>
#include <MRMesh/MRMapEdge.h>
#include <MRMesh/MRRingIterator.h>
#include <MRMesh/MRphmap.h>
#include <gtest/gtest.h>
#include <algorithm>
#include <cfloat>
#include <cmath>

namespace MR
{

namespace
{

const Color cStock( 150, 60, 60 );
const Color cTool( 0, 255, 0 );
const Vector3f cToolAxis( 20, 0, 0 );

// a stock box with a cylindrical pocket, the faces from the cylinder have the tool color
ObjectMeshData makeColoredCut()
{
    auto stock = makeCube( Vector3f( 100, 100, 52 ), Vector3f( -50, -50, -50 ) );
    subdivideMesh( stock, { .maxEdgeLen = 4.0f, .maxEdgeSplits = 10'000'000 } );
    const auto tool = makeCylinder( 5.0f, 10.0f, 32 );
    const auto xf = AffineXf3f::translation( cToolAxis + Vector3f( 0, 0, -4 ) );
    BooleanResultMapper mapper;
    auto res = boolean( stock, tool, BooleanOperation::DifferenceAB, &xf, &mapper );
    EXPECT_TRUE( res.valid() );
    ObjectMeshData c;
    c.mesh = std::make_shared<Mesh>( std::move( res.mesh ) );
    c.faceColors.resize( c.mesh->topology.faceSize(), cStock );
    for ( auto f : mapper.map( tool.topology.getValidFaces(), BooleanResultMapper::MapObject::B ) )
        c.faceColors[f] = cTool;
    return c;
}

void copyNewColors( FaceColors & colors, const FaceHashMap & new2Old, size_t faceSize )
{
    colors.resize( faceSize );
    for ( const auto & [nf, of] : new2Old )
        colors[nf] = colors[of];
}

// directed edges with a stock face on the left and a tool face on the right,
// ordered by the angle of their middles around the tool axis (and not by the edge ids, which depend on the Boolean)
std::vector<EdgeId> borderEdges( const Mesh & mesh, const FaceColors & colors )
{
    const auto & t = mesh.topology;
    std::vector<std::pair<float, EdgeId>> res;
    for ( EdgeId e( 0 ); e < t.edgeSize(); ++e )
    {
        const auto l = t.left( e ), r = t.right( e );
        if ( l && r && colors[l] == cStock && colors[r] == cTool )
        {
            const auto mid = mesh.edgeCenter( e ) - cToolAxis;
            res.emplace_back( std::atan2( mid.y, mid.x ), e );
        }
    }
    std::sort( res.begin(), res.end() );
    std::vector<EdgeId> edges;
    for ( const auto & x : res )
        edges.push_back( x.second );
    return edges;
}

// duplicates edge (eb): splits its left face and flips the new edge going to the vertex opposite to (eb)
void addMultipleEdge( Mesh & mesh, EdgeId eb )
{
    auto & t = mesh.topology;
    const auto c = t.dest( t.next( eb ) );
    const auto v = mesh.splitFace( t.left( eb ) );
    auto e = t.edgeWithOrg( v );
    while ( t.dest( e ) != c )
        e = t.next( e );
    t.flipEdge( e );
    mesh.invalidateCaches();
}

Vector3f lerpD( const Vector3f & p, const Vector3f & q, double t )
{
    return Vector3f( Vector3d( p ) + ( Vector3d( q ) - Vector3d( p ) ) * t );
}

// splits the left face of each given edge at the point (height) of the way from the edge's middle to the face's center
void addCaps( Mesh & mesh, FaceColors & colors, const std::vector<EdgeId> & edges, double height )
{
    auto & t = mesh.topology;
    FaceHashMap n2o;
    FaceBitSet split;
    for ( auto e : edges )
    {
        const auto f = t.left( e );
        if ( split.test( f ) )
            continue;
        split.autoResizeSet( f );
        const auto mid = lerpD( mesh.orgPnt( e ), mesh.destPnt( e ), 0.5 );
        mesh.splitFace( f, lerpD( mid, mesh.triCenter( f ), height ), nullptr, &n2o );
    }
    copyNewColors( colors, n2o, t.faceSize() );
}

// needle slivers and cap slivers on the color border
void addDefects( Mesh & mesh, FaceColors & colors )
{
    const auto be = borderEdges( mesh, colors );
    ASSERT_GE( be.size(), 36 );
    FaceHashMap n2o;
    for ( size_t i = 5; i < 15; ++i )
        mesh.splitEdge( be[i], lerpD( mesh.orgPnt( be[i] ), mesh.destPnt( be[i] ), 1e-6 ), nullptr, &n2o );
    copyNewColors( colors, n2o, mesh.topology.faceSize() );

    addCaps( mesh, colors, { be.begin() + 20, be.begin() + 30 }, 1e-7 );
    // these are too high to be fixed within small deviation
    addCaps( mesh, colors, { be.begin() + 32, be.begin() + 36 }, 1e-4 );
    mesh.invalidateCaches();
}

// the colored cut with the defects and all attributes: texture ids and face selection following the colors,
// the color borders as creases, uv and vertex colors from the positions
ObjectMeshData makeDefectCase()
{
    auto data = makeColoredCut();
    addDefects( *data.mesh, data.faceColors );
    const auto & t = data.mesh->topology;
    data.texturePerFace.resize( t.faceSize() );
    for ( auto f : t.getValidFaces() )
    {
        const bool tool = data.faceColors[f] == cTool;
        data.texturePerFace[f] = TextureId( tool ? 1 : 0 );
        if ( tool )
            data.selectedFaces.autoResizeSet( f );
    }
    data.creases = edgesBetweenDifferentColors( t, data.faceColors );
    data.uvCoordinates.resize( t.vertSize() );
    data.vertColors.resize( t.vertSize() );
    for ( auto v : t.getValidVerts() )
    {
        const auto pos = data.mesh->points[v];
        data.uvCoordinates[v] = { pos.x, pos.y };
        data.vertColors[v] = Color( Vector3f( 0.5f, 0.5f, 0.5f ) + pos / 200.0f );
    }
    return data;
}

// checks that the attributes of the defect case are consistent with the mesh and with each other after the fixing
void checkAttributes( const ObjectMeshData & data, FixMeshDegeneraciesParams::Mode mode )
{
    const auto & t = data.mesh->topology;
    EXPECT_EQ( data.faceColors.size(), t.faceSize() );
    EXPECT_EQ( data.texturePerFace.size(), t.faceSize() );
    EXPECT_EQ( data.uvCoordinates.size(), t.vertSize() );
    EXPECT_EQ( data.vertColors.size(), t.vertSize() );
    EXPECT_TRUE( data.selectedFaces.is_subset_of( t.getValidFaces() ) );
    EXPECT_TRUE( data.creases.any() );
    for ( auto ue : data.creases )
        EXPECT_FALSE( t.isLoneEdge( ue ) );

    // the face attributes are copied together, and not blended
    for ( auto f : t.getValidFaces() )
    {
        const bool tool = data.faceColors[f] == cTool;
        EXPECT_TRUE( tool || data.faceColors[f] == cStock );
        EXPECT_EQ( data.texturePerFace[f], TextureId( tool ? 1 : 0 ) );
        EXPECT_EQ( data.selectedFaces.test( f ), tool );
    }

    // the vertices from edge splits get interpolated uv, and the vertices of a patch the uv of the removed surface nearby
    const float uvTolerance = mode == FixMeshDegeneraciesParams::Mode::RemeshPatch ? 2.0f : 1e-3f;
    for ( auto v : t.getValidVerts() )
    {
        const auto pos = data.mesh->points[v];
        EXPECT_LT( ( data.uvCoordinates[v] - Vector2f( pos.x, pos.y ) ).length(), uvTolerance );
    }
}

// total area of the faces with another color than the original surface at their centers;
// a center equally close to original triangles of several colors (findProjection returns any of them) matches each of these colors
float wrongColorArea( const ObjectMeshData & data, const ObjectMeshData & original )
{
    std::vector<std::pair<Color, FaceBitSet>> byColor;
    for ( auto f : original.mesh->topology.getValidFaces() )
    {
        const auto c = original.faceColors[f];
        auto it = std::find_if( byColor.begin(), byColor.end(), [c]( const auto & x ) { return x.first == c; } );
        if ( it == byColor.end() )
            it = byColor.insert( byColor.end(), { c, FaceBitSet( original.mesh->topology.faceSize() ) } );
        it->second.set( f );
    }
    float res = 0;
    for ( auto f : data.mesh->topology.getValidFaces() )
    {
        const auto p = data.mesh->triCenter( f );
        const auto it = std::find_if( byColor.begin(), byColor.end(), [&]( const auto & x ) { return x.first == data.faceColors[f]; } );
        if ( it == byColor.end() || findProjection( p, { *original.mesh, &it->second } ).distSq > findProjection( p, *original.mesh ).distSq )
            res += data.mesh->area( f );
    }
    return res;
}

const FixMeshDegeneraciesParams cFixParams[] =
{
    { .maxDeviation = 1e-3f, .tinyEdgeLength = 1e-4f },
    // the highest caps remain after the decimation and the subdivision, and Mode::RemeshPatch patches them
    { .maxDeviation = 1e-6f, .tinyEdgeLength = 1e-6f },
    // the subdivision splits the thin triangles remaining after the decimation
    { .maxDeviation = 1e-3f, .tinyEdgeLength = 1e-4f, .criticalTriAspectRatio = 100 }
};

std::string traceName( const FixMeshDegeneraciesParams & p )
{
    return "maxDeviation=" + std::to_string( p.maxDeviation ) + " criticalTriAspectRatio=" + std::to_string( p.criticalTriAspectRatio ) + " mode=" + std::to_string( int( p.mode ) );
}

constexpr FixMeshDegeneraciesParams::Mode cModes[] =
{
    FixMeshDegeneraciesParams::Mode::Decimate,
    FixMeshDegeneraciesParams::Mode::Remesh,
    FixMeshDegeneraciesParams::Mode::RemeshPatch
};

} // namespace

TEST( MRMesh, FixMultipleEdgesNew2Old )
{
    Mesh mesh = makeCube();
    subdivideMesh( mesh, { .maxEdgeLen = 0.3f, .maxEdgeSplits = 1000 } );
    for ( auto p : { Vector3f( 0.6f, 0.1f, 0.1f ), Vector3f( -0.6f, -0.1f, 0.1f ) } )
        addMultipleEdge( mesh, mesh.topology.edgeWithLeft( findProjection( p, mesh ).proj.face ) );
    const auto multipleEdges = findMultipleEdges( mesh.topology ).value();
    ASSERT_EQ( multipleEdges.size(), 2 );

    const auto faceSize0 = mesh.topology.faceSize();
    const auto vertSize0 = mesh.topology.vertSize();
    Mesh ref = mesh;
    fixMultipleEdges( ref, multipleEdges );
    FaceHashMap new2Old;
    fixMultipleEdges( mesh, multipleEdges, &new2Old );
    EXPECT_TRUE( mesh == ref );
    EXPECT_FALSE( hasMultipleEdges( mesh.topology ) );

    const auto & t = mesh.topology;
    for ( FaceId f( faceSize0 ); f < t.faceSize(); ++f )
        EXPECT_EQ( t.hasFace( f ), new2Old.contains( f ) );
    EXPECT_EQ( new2Old.size(), 4 );
    for ( const auto & [nf, of] : new2Old )
    {
        EXPECT_LT( of, faceSize0 );
        EXPECT_TRUE( t.hasFace( of ) );
        // a new face is a part of the old one, and they share an edge incident to the new vertex
        bool sharesNewEdge = false;
        for ( auto e : leftRing( t, nf ) )
            if ( t.right( e ) == of && ( t.org( e ) >= vertSize0 || t.dest( e ) >= vertSize0 ) )
                sharesNewEdge = true;
        EXPECT_TRUE( sharesNewEdge );
    }
}

// a vertex with more than 32 greater neighbors, which findMultipleEdges checks by sorting them
TEST( MRMesh, FindMultipleEdgesHighDegree )
{
    const int n = 100;
    Triangulation t;
    VertCoords points( n + 1 );
    for ( int i = 0; i < n; ++i )
    {
        t.push_back( { 0_v, VertId( 1 + i ), VertId( 1 + ( i + 1 ) % n ) } );
        points[VertId( 1 + i )] = Vector3f( std::cos( 2 * PI_F * i / n ), std::sin( 2 * PI_F * i / n ), 0 );
    }
    Mesh mesh = Mesh::fromTriangles( std::move( points ), t );
    // a double edge 0-40 and a triple edge 0-50: from either end of the ring of 0, more than 32 neighbors come before a repeated one
    for ( VertId x : { 40_v, 50_v, 50_v } )
        for ( auto e : orgRing( mesh.topology, 0_v ) )
            if ( mesh.topology.dest( e ) == x )
            {
                addMultipleEdge( mesh, e );
                break;
            }
    EXPECT_EQ( findMultipleEdges( mesh.topology ).value(), std::vector<MultipleEdge>( { { 0_v, 40_v }, { 0_v, 50_v } } ) );
}

TEST( MRMesh, FixMeshDataDegeneraciesWithoutProtection )
{
    const auto c = makeDefectCase();
    ASSERT_GT( findDegenerateFaces( *c.mesh, 1e4f ).value().count(), 0 );
    for ( auto p : cFixParams )
    for ( auto mode : cModes )
    {
        p.mode = mode;
        p.protectAttributeBorders = false;
        SCOPED_TRACE( traceName( p ) );
        Mesh ref = *c.mesh;
        EXPECT_TRUE( fixMeshDegeneracies( ref, p ).has_value() );

        // the same mesh as from fixMeshDegeneracies
        auto data = c.clone();
        EXPECT_TRUE( fixMeshDataDegeneracies( data, p ).has_value() );
        EXPECT_TRUE( *data.mesh == ref );
        checkAttributes( data, mode );
    }
}

TEST( MRMesh, FixMeshDataDegeneracies )
{
    const auto original = makeColoredCut();
    std::vector<LineSegm3f> border;
    for ( auto ue : edgesBetweenDifferentColors( original.mesh->topology, original.faceColors ) )
        border.emplace_back( original.mesh->orgPnt( ue ), original.mesh->destPnt( ue ) );
    auto distToBorder = [&] ( const Vector3f & p )
    {
        float res = FLT_MAX;
        for ( const auto & s : border )
            res = std::min( res, ( closestPointOnLineSegm( p, s ) - p ).length() );
        return res;
    };

    const auto c = makeDefectCase();
    for ( auto p : cFixParams )
    for ( auto mode : cModes )
    {
        p.mode = mode;
        SCOPED_TRACE( traceName( p ) );
        auto data = c.clone();
        EXPECT_TRUE( fixMeshDataDegeneracies( data, p ).has_value() );
        checkAttributes( data, mode );
        const auto & t = data.mesh->topology;
        if ( p.criticalTriAspectRatio >= 1e4f )
        {
            EXPECT_LT( t.numValidFaces(), 1.1 * c.mesh->topology.numValidFaces() );
        }

        // only the degenerate triangles with the longest edge on the color border can remain, if they are too high to collapse
        // (and the thin triangles without short edges in Mode::Decimate, since it only collapses and flips edges)
        const auto degenerateFaces = findDegenerateFaces( *data.mesh, p.criticalTriAspectRatio ).value();
        for ( auto f : degenerateFaces )
        {
            EXPECT_NE( mode, FixMeshDegeneraciesParams::Mode::RemeshPatch );
            if ( mode == FixMeshDegeneraciesParams::Mode::Decimate && p.criticalTriAspectRatio < 1e4f )
                continue;
            EdgeId longest = t.edgeWithLeft( f );
            for ( auto e : leftRing( t, f ) )
                if ( data.mesh->edgeLengthSq( e ) > data.mesh->edgeLengthSq( longest ) )
                    longest = e;
            EXPECT_NE( data.faceColors[t.left( longest )], data.faceColors[t.right( longest )] );
        }

        // no face changes its color, and the creases stay on the color border
        EXPECT_LT( wrongColorArea( data, original ), 1e-4f );
        for ( auto ue : data.creases )
        {
            EXPECT_LT( distToBorder( data.mesh->orgPnt( ue ) ), 1e-2f );
            EXPECT_LT( distToBorder( data.mesh->destPnt( ue ) ), 1e-2f );
        }
    }
}

// two triangles with the same vertices glued along all three edges (a pillow) are eliminated with all their edges and vertices,
// only if asked
TEST( MRMesh, EliminateDoubleTrisPillow )
{
    auto t = MeshBuilder::fromTriangles( { { 0_v, 1_v, 2_v }, { 0_v, 2_v, 1_v } } );
    FaceBitSet region = t.getValidFaces();
    for ( auto e : leftRing( t, 0_f ) )
    {
        EXPECT_TRUE( isEdgeBetweenDoubleTris( t, e ) );
        EXPECT_FALSE( eliminateDoubleTris( t, e, &region ) );
    }
    EXPECT_EQ( t.numValidFaces(), 2 );

    const auto e = t.edgeWithLeft( 0_f );
    EXPECT_EQ( eliminateDoubleTris( t, e, &region, true ), e );
    EXPECT_EQ( t.numValidFaces(), 0 );
    EXPECT_EQ( t.numValidVerts(), 0 );
    EXPECT_EQ( t.computeNotLoneUndirectedEdges(), 0 );
    EXPECT_TRUE( region.none() );
    EXPECT_TRUE( t.checkValidity() );

    // a lone triangle has the same topology with a hole of three edges instead of the other triangle: it is kept
    auto lone = MeshBuilder::fromTriangles( { { 0_v, 1_v, 2_v } } );
    for ( auto le : leftRing( lone, 0_f ) )
        for ( auto x : { le, le.sym() } )
            EXPECT_FALSE( eliminateDoubleTris( lone, x, nullptr, true ) );
    EXPECT_EQ( lone.numValidFaces(), 1 );
    EXPECT_EQ( lone.numValidVerts(), 3 );
}

// a few last digits of the coordinates of makeCube()
constexpr float tiny = FLT_EPSILON;

TEST( MRMesh, TinyDegeneraciesCollapse )
{
    const auto cube = makeCube();

    // split an edge very close to its origin
    auto mesh0 = cube;
    const EdgeId e0( 0 );
    const auto v0 = mesh0.topology.org( e0 );
    const auto p = mesh0.orgPnt( e0 );
    const auto dir = mesh0.destPnt( e0 ) - p;
    const auto shortEdge = mesh0.splitEdge( e0, p + 0.8f * tiny * dir );
    ASSERT_GT( mesh0.edgeLength( shortEdge ), 0 );
    ASSERT_LE( mesh0.edgeLength( shortEdge ), tiny );
    const auto newVert = mesh0.topology.org( shortEdge ) == v0 ? mesh0.topology.dest( shortEdge ) : mesh0.topology.org( shortEdge );

    // the edge is short, but not of zero length
    auto mesh = mesh0;
    EXPECT_FALSE( eliminateTinyDegeneracies( mesh ).changed() );
    EXPECT_EQ( mesh, mesh0 );

    // the edge is out of the region
    VertBitSet region( mesh.topology.vertSize() );
    for ( auto v : cube.topology.getValidVerts() )
    {
        if ( v != v0 )
        {
            region.set( v );
        }
    }
    EXPECT_FALSE( eliminateTinyDegeneracies( mesh, { .maxEdgeLen = tiny, .region = &region } ).changed() );
    EXPECT_EQ( mesh, mesh0 );

    region.reset();
    region.set( v0 );
    const auto res = eliminateTinyDegeneracies( mesh, { .maxEdgeLen = tiny, .region = &region } );
    EXPECT_TRUE( res.changed() );
    EXPECT_TRUE( mesh.topology.checkValidity() );
    EXPECT_EQ( mesh.topology.numValidVerts(), 8 );
    EXPECT_EQ( mesh.topology.numValidFaces(), 12 );
    ASSERT_EQ( res.vertMap.size(), 1 );
    const auto [deleted, remaining] = *res.vertMap.begin();
    EXPECT_TRUE( ( deleted == newVert && remaining == v0 ) || ( deleted == v0 && remaining == newVert ) );
    EXPECT_TRUE( mesh.topology.hasVert( remaining ) );
    EXPECT_TRUE( res.faceMap.empty() );
    EXPECT_EQ( res.edgeMap.size(), 3 ); // the collapsed edge and one edge from each of two deleted triangles
    EXPECT_FALSE( mapEdge( res.edgeMap, shortEdge ) );
    EXPECT_FALSE( mapEdge( res.edgeMap, shortEdge.sym() ) );
    auto newVertId = [&, d = deleted, r = remaining] ( VertId v ) { return v == d ? r : v; };
    for ( const auto& [ue, e] : res.edgeMap )
    {
        EXPECT_TRUE( mesh.topology.isLoneEdge( ue ) );
        if ( e )
        {
            EXPECT_EQ( mesh.topology.org( e ), newVertId( mesh0.topology.org( ue ) ) );
            EXPECT_EQ( mesh.topology.dest( e ), newVertId( mesh0.topology.dest( ue ) ) );
        }
    }
}

TEST( MRMesh, TinyDegeneraciesFlip )
{
    const auto cube = makeCube();

    // split a face very close to the middle of its edge
    auto mesh0 = cube;
    const EdgeId e( 0 );
    const auto f = mesh0.topology.left( e );
    mesh0.splitFace( f, mesh0.edgeCenter( e ) + 0.8f * tiny * ( mesh0.triCenter( f ) - mesh0.edgeCenter( e ) ) );
    const auto needle = mesh0.topology.left( e );
    const auto other = mesh0.topology.right( e );

    // flips are off or prohibited
    auto mesh = mesh0;
    EXPECT_FALSE( eliminateTinyDegeneracies( mesh, { .maxEdgeLen = tiny } ).changed() );
    UndirectedEdgeBitSet notFlippable( mesh.topology.undirectedEdgeSize() );
    notFlippable.set( e.undirected() );
    EXPECT_FALSE( eliminateTinyDegeneracies( mesh, { .maxNeedleHeight = tiny, .notFlippable = &notFlippable } ).changed() );
    EXPECT_EQ( mesh, mesh0 );

    const auto res = eliminateTinyDegeneracies( mesh, { .maxEdgeLen = -1, .maxNeedleHeight = tiny } );
    EXPECT_TRUE( mesh.topology.checkValidity() );
    EXPECT_EQ( mesh.topology.numValidVerts(), 9 );
    EXPECT_EQ( mesh.topology.numValidFaces(), 14 );
    EXPECT_TRUE( res.vertMap.empty() );
    ASSERT_EQ( res.edgeMap.size(), 1 );
    EXPECT_EQ( res.edgeMap.begin()->first, e.undirected() );
    EXPECT_FALSE( res.edgeMap.begin()->second );
    ASSERT_EQ( res.faceMap.size(), 2 );
    EXPECT_EQ( getAt( res.faceMap, needle ), other );
    EXPECT_EQ( getAt( res.faceMap, other ), other );
    EXPECT_NEAR( mesh.area( needle ), 0.25, 1e-6 );
    EXPECT_NEAR( mesh.area( other ), 0.25, 1e-6 );
}

TEST( MRMesh, TinyDegeneraciesTetrahedron )
{
    // four edges have the length 0.985, and two opposite ones have the length 1.2
    const VertCoords points{ Vector3f( -0.6f, 0, 0 ), Vector3f( 0, -0.6f, 0.5f ), Vector3f( 0.6f, 0, 0 ), Vector3f( 0, 0.6f, 0.5f ) };
    const Triangulation t{ { 0_v, 2_v, 1_v }, { 0_v, 1_v, 3_v }, { 1_v, 2_v, 3_v }, { 2_v, 0_v, 3_v } };
    const auto mesh0 = Mesh::fromTriangles( points, t );
    ASSERT_EQ( mesh0.topology.numValidFaces(), 4 );
    ASSERT_TRUE( mesh0.topology.isClosed() );

    // not all edges are short enough
    auto mesh = mesh0;
    EXPECT_FALSE( eliminateTinyDegeneracies( mesh, { .maxEdgeLen = 1, .maxNeedleHeight = 1.3f } ).changed() );
    EXPECT_EQ( mesh, mesh0 );

    EXPECT_TRUE( eliminateTinyDegeneracies( mesh, { .maxEdgeLen = 1.3f, .maxNeedleHeight = 1.3f } ).changed() );
    EXPECT_EQ( mesh.topology.numValidFaces(), 0 );
    EXPECT_EQ( mesh.topology.numValidVerts(), 0 );
}

} //namespace MR
