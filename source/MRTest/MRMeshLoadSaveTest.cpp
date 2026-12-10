#include <MRMesh/MRGcodeLoad.h>
#include <MRMesh/MRGcodeSave.h>
#include <MRMesh/MRMeshLoad.h>
#include <MRMesh/MRMeshLoadObj.h>
#include <MRMesh/MRMeshSave.h>
#include <MRMesh/MRFaceSoup.h>
#include <MRMesh/MRConstants.h>
#include <MRMesh/MRMesh.h>
#include <MRMesh/MRAffineXf3.h>
#include <MRMesh/MRMatrix3.h>
#include <MRMesh/MRTriMesh.h>
#include <MRMesh/MRBitCast.h>
#include <MRMesh/MRBox.h>
#include <MRMesh/MRColor.h>
#include <MRMesh/MRImage.h>
#include <MRMesh/MRImageLoad.h>
#include <MRMesh/MRImageSave.h>
#include <MRMesh/MRIOFormatsRegistry.h>
#include <MRMesh/MRObjectGcode.h>
#include <MRMesh/MRObjectMesh.h>
#include <MRMesh/MRObjectPoints.h>
#include <MRMesh/MRPointCloud.h>
#include <MRMesh/MRPointsLoad.h>
#include <MRMesh/MRObjectLoad.h>
#include <MRMesh/MRObjectSave.h>
#include <MRMesh/MRObjectsAccess.h>
#include <MRMesh/MRStringConvert.h>
#include <MRMesh/MRUniqueTemporaryFolder.h>
#include <MRMesh/MRphmap.h>
#include <MRPch/MRFmt.h>
#include <gtest/gtest.h>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace MR
{

TEST( MRMesh, LoadBinaryOff )
{
    std::string file = "OFF BINARY\n";
    auto put = [&] ( auto x )
    {
        const auto u = bit_cast<std::uint32_t>( x );
        for ( int shift = 24; shift >= 0; shift -= 8 )
            file.push_back( char( ( u >> shift ) & 0xFF ) );
    };
    put( 5 ); put( 6 ); put( 0 );
    for ( float c : { 0.f, 0.f, 1.f,   1.f, 0.f, 0.f,   0.f, 1.f, 0.f,   -1.f, 0.f, 0.f,   0.f, -1.f, 0.f } )
        put( c );
    const int tris[6][3] = { { 0, 1, 2 }, { 0, 2, 3 }, { 0, 3, 4 }, { 0, 4, 1 }, { 1, 3, 2 }, { 1, 4, 3 } };
    for ( int f = 0; f < 6; ++f )
    {
        put( 3 );
        for ( int v : tris[f] )
            put( v );
        // the first face has a color to be skipped
        if ( f == 0 )
        {
            put( 3 ); put( 1.f ); put( 0.5f ); put( 0.f );
        }
        else
            put( 0 );
    }

    std::istringstream in( file );
    auto loadRes = MeshLoad::fromOff( in );
    ASSERT_TRUE( loadRes.has_value() ) << loadRes.error();
    EXPECT_EQ( loadRes->points.size(), 5 );
    EXPECT_EQ( loadRes->topology.numValidVerts(), 5 );
    EXPECT_EQ( loadRes->topology.numValidFaces(), 6 );
    EXPECT_EQ( loadRes->computeBoundingBox(), Box3f( Vector3f( -1, -1, 0 ), Vector3f( 1, 1, 1 ) ) );

    std::istringstream truncated( file.substr( 0, file.size() - 4 ) );
    EXPECT_FALSE( MeshLoad::fromOff( truncated ).has_value() );

    // the last vertex id of the last triangle is out of range
    for ( int badId : { -1, 5 } )
    {
        auto bad = file;
        const auto u = bit_cast<std::uint32_t>( badId );
        for ( int i = 0; i < 4; ++i )
            bad[bad.size() - 8 + i] = char( ( u >> ( 24 - 8 * i ) ) & 0xFF );
        std::istringstream badIn( bad );
        EXPECT_FALSE( MeshLoad::fromOffAsFaceSoup( badIn ).has_value() ) << badId;
    }
}

TEST(MRMesh, LoadSave) 
{
    std::string file = 
        "OFF\n"
        "5 6 0\n"

        "0 0 1\n"
        "1 0 0\n"
        "0 1 0\n"
        "-1 0 0\n"
        "0 -1 0\n"

        "3 0 1 2\n"
        "3 0 2 3\n"
        "3 0 3 4\n"
        "3 0 4 1\n"
        "3 1 3 2\n"
        "3 1 4 3\n";
     
    std::istringstream in( file );

    auto loadRes = MeshLoad::fromOff( in );
    EXPECT_TRUE( loadRes.has_value() );

    EXPECT_EQ( loadRes->points.size(), 5 );
    EXPECT_EQ( loadRes->topology.numValidVerts(), 5 );
    EXPECT_EQ( loadRes->topology.numValidFaces(), 6 );

    auto box = loadRes->computeBoundingBox();
    EXPECT_EQ( box, Box3f( Vector3f(-1, -1, 0), Vector3f(1, 1, 1) ) );
    EXPECT_TRUE ( box.contains( Vector3f(0, 0, 0) ) );
    EXPECT_FALSE( box.contains( Vector3f(-1, -1, -1) ) );

    std::stringstream ss;
    auto saveRes = MeshSave::toOff( *loadRes, ss );
    EXPECT_TRUE( saveRes.has_value() );

    loadRes = MeshLoad::fromOff( ss );
    EXPECT_TRUE( loadRes.has_value() );

    EXPECT_EQ( loadRes->points.size(), 5 );
    EXPECT_EQ( loadRes->topology.numValidVerts(), 5 );
    EXPECT_EQ( loadRes->topology.numValidFaces(), 6 );
    
    // save/load to internal format
    ss = std::stringstream{};
    saveRes = MeshSave::toMrmesh( *loadRes, ss );
    EXPECT_TRUE( saveRes.has_value() );

    loadRes = MeshLoad::fromMrmesh( ss );
    EXPECT_TRUE( loadRes.has_value() );

    EXPECT_EQ( loadRes->points.size(), 5 );
    EXPECT_EQ( loadRes->topology.numValidVerts(), 5 );
    EXPECT_EQ( loadRes->topology.numValidFaces(), 6 );

    // save/load to binary STL format
    ss = std::stringstream{};
    saveRes = MeshSave::toBinaryStl( *loadRes, ss );
    EXPECT_TRUE( saveRes.has_value() );

    loadRes = MeshLoad::fromBinaryStl( ss );
    EXPECT_TRUE( loadRes.has_value() );

    EXPECT_EQ( loadRes->points.size(), 5 );
    EXPECT_EQ( loadRes->topology.numValidVerts(), 5 );
    EXPECT_EQ( loadRes->topology.numValidFaces(), 6 );
}

TEST(MRMesh, TriMeshSavePly)
{
    TriMesh triMesh;
    triMesh.tris = Triangulation{
        { 0_v, 1_v, 2_v },
        { 0_v, 2_v, 3_v },
        { 0_v, 3_v, 4_v },
        { 0_v, 4_v, 1_v },
        { 1_v, 3_v, 2_v },
        { 1_v, 4_v, 3_v }
    };
    triMesh.points.emplace_back( 0.f, 0.f, 1.f );
    triMesh.points.emplace_back( 1.f, 0.f, 0.f );
    triMesh.points.emplace_back( 0.f, 1.f, 0.f );
    triMesh.points.emplace_back( -1.f, 0.f, 0.f );
    triMesh.points.emplace_back( 0.f, -1.f, 0.f );

    std::ostringstream outTriMesh;
    EXPECT_TRUE( MeshSave::toPly( triMesh, outTriMesh ).has_value() );

    // the same bytes must be saved for TriMesh and for equivalent Mesh
    const auto mesh = Mesh::fromTriMesh( TriMesh( triMesh ) );
    std::ostringstream outMesh;
    EXPECT_TRUE( MeshSave::toPly( mesh, outMesh ).has_value() );
    EXPECT_EQ( outTriMesh.str(), outMesh.str() );

    std::istringstream in( outTriMesh.str() );
    auto loadRes = MeshLoad::fromPly( in );
    ASSERT_TRUE( loadRes.has_value() );
    EXPECT_EQ( loadRes->points.size(), 5 );
    EXPECT_EQ( loadRes->topology.numValidVerts(), 5 );
    EXPECT_EQ( loadRes->topology.numValidFaces(), 6 );
}

TEST(MRMesh, TriMeshSaveAllFormats)
{
    TriMesh triMesh;
    triMesh.tris = Triangulation{
        { 0_v, 1_v, 2_v },
        { 0_v, 2_v, 3_v },
        { 0_v, 3_v, 4_v },
        { 0_v, 4_v, 1_v },
        { 1_v, 3_v, 2_v },
        { 1_v, 4_v, 3_v }
    };
    triMesh.points.emplace_back( 0.f, 0.f, 1.f );
    triMesh.points.emplace_back( 1.f, 0.f, 0.f );
    triMesh.points.emplace_back( 0.f, 1.f, 0.f );
    triMesh.points.emplace_back( -1.f, 0.f, 0.f );
    triMesh.points.emplace_back( 0.f, -1.f, 0.f );
    const auto mesh = Mesh::fromTriMesh( TriMesh( triMesh ) );

    VertColors colors;
    for ( int i = 0; i < 5; ++i )
        colors.push_back( Color( 50 * i, 0, 0 ) );
    const AffineXf3d xf( Matrix3d::scale( 2.0 ), Vector3d( 1, 2, 3 ) );
    const SaveSettings settings{ .colors = &colors, .xf = &xf };

    // TriMesh region and the Mesh with all other triangles deleted, which also deletes vertex #4
    const FaceBitSet region = FaceBitSet( 6 ).set( 0_f ).set( 1_f ).set( 4_f );
    auto meshPart = mesh;
    meshPart.deleteFaces( FaceBitSet( 6, true ) - region );
    ASSERT_EQ( meshPart.topology.numValidVerts(), 4 );

    // the same bytes must be saved for TriMesh and for equivalent Mesh
    auto check = [&]( auto saver, const char * name )
    {
        SCOPED_TRACE( name );
        for ( bool onlyValidPoints : { true, false } )
        {
            for ( bool packPrimitives : { true, false } )
            {
                auto s = settings;
                s.onlyValidPoints = onlyValidPoints;
                s.packPrimitives = packPrimitives;
                std::ostringstream outTriMesh, outMesh, outTriMeshRegion, outMeshPart;
                EXPECT_TRUE( saver( triMesh, outTriMesh, s ).has_value() );
                EXPECT_TRUE( saver( mesh, outMesh, s ).has_value() );
                EXPECT_FALSE( outTriMesh.str().empty() );
                EXPECT_EQ( outTriMesh.str(), outMesh.str() );

                EXPECT_TRUE( saver( triMesh, outTriMeshRegion, s, &region ).has_value() );
                EXPECT_TRUE( saver( meshPart, outMeshPart, s ).has_value() );
                EXPECT_EQ( outTriMeshRegion.str(), outMeshPart.str() );
                EXPECT_NE( outTriMeshRegion.str(), outTriMesh.str() );
            }
        }
    };
    check( []( const auto & m, std::ostream & out, const SaveSettings & s, auto... r ) { return MeshSave::toOff( m, out, s, r... ); }, "off" );
    check( []( const auto & m, std::ostream & out, const SaveSettings & s, auto... r ) { return MeshSave::toObj( m, out, s, r... ); }, "obj" );
    check( []( const auto & m, std::ostream & out, const SaveSettings & s, auto... r ) { return MeshSave::toObj( m, out, s, 10, r... ); }, "obj firstVertId" );
    check( []( const auto & m, std::ostream & out, const SaveSettings & s, auto... r ) { return MeshSave::toBinaryStl( m, out, s, r... ); }, "binary stl" );
    check( []( const auto & m, std::ostream & out, const SaveSettings & s, auto... r ) { return MeshSave::toAsciiStl( m, out, s, r... ); }, "ascii stl" );
    check( []( const auto & m, std::ostream & out, const SaveSettings & s, auto... r ) { return MeshSave::toPly( m, out, s, r... ); }, "ply" );
    check( []( const auto & m, std::ostream & out, const SaveSettings & s, auto... r ) { return MeshSave::toModel3mf( m, out, s, r... ); }, "model" );

    UniqueTemporaryFolder dir;
    ASSERT_TRUE( dir );
    EXPECT_TRUE( MeshSave::to3mf( triMesh, dir / "tri.3mf" ).has_value() );
    EXPECT_GT( std::filesystem::file_size( dir / "tri.3mf" ), 0 );
    EXPECT_TRUE( MeshSave::to3mf( triMesh, dir / "region.3mf", {}, &region ).has_value() );
    EXPECT_GT( std::filesystem::file_size( dir / "region.3mf" ), 0 );
}

TEST(MRMesh, SaveScene3mf)
{
    const auto mesh = Mesh::fromTriangles(
        VertCoords{ { 0, 0, 0 }, { 1, 0, 0 }, { 1, 1, 0 }, { 0, 1, 0 } },
        Triangulation{ { 0_v, 1_v, 2_v }, { 0_v, 2_v, 3_v } } );

    Object root;
    EXPECT_FALSE( serializeObjectTreeTo3mf( root, "empty.3mf" ).has_value() );

    auto a = std::make_shared<ObjectMesh>();
    a->setName( "A <&> \"a\"" );
    a->setMesh( std::make_shared<Mesh>( mesh ) );
    a->setFrontColor( Color( 10, 20, 30 ), false );
    // rotation with non-uniform scaling, which does not commute with the translation of the child
    a->setXf( AffineXf3f( Matrix3f( { 0, -2, 0 }, { 1, 0, 0 }, { 0, 0, 3 } ), { 1, 2, 3 } ) );
    root.addChild( a );

    auto b = std::make_shared<ObjectMesh>();
    b->setName( "B" );
    b->setMesh( std::make_shared<Mesh>( mesh ) );
    b->setFacesColorMap( FaceColors{ Color( 255, 0, 0 ), Color( 0, 255, 0 ) } );
    b->setColoringType( ColoringType::FacesColorMap );
    b->setXf( AffineXf3f::translation( { 4, 0, 5 } ) );
    a->addChild( b );

    auto c = std::make_shared<ObjectMesh>();
    c->setName( "C" );
    c->setMesh( std::make_shared<Mesh>( mesh ) );
    c->setVertsColorMap( VertColors{ Color( 255, 0, 0 ), Color( 0, 255, 0 ), Color( 0, 0, 255 ), Color( 255, 255, 0 ) } );
    c->setColoringType( ColoringType::VertsColorMap );
    root.addChild( c );

    // the object without triangles is not saved
    auto empty = std::make_shared<ObjectMesh>();
    empty->setName( "Empty" );
    empty->setMesh( std::make_shared<Mesh>() );
    root.addChild( empty );

    UniqueTemporaryFolder dir;
    ASSERT_TRUE( dir );
    const auto file = dir / "scene.3mf";
    ASSERT_TRUE( SceneSave::getSceneSaver( "*.3mf" ) );
    const auto saved = ObjectSave::toAnySupportedSceneFormat( root, file, { { .lengthUnit = LengthUnit::inches } } );
    ASSERT_TRUE( saved.has_value() ) << saved.error();

    const auto loader = SceneLoad::getSceneLoader( "*.3mf" );
    if ( !loader )
        return; // built without XML support
    const auto loaded = loader( file, {} );
    ASSERT_TRUE( loaded.has_value() ) << loaded.error();
    EXPECT_EQ( loaded->lengthUnit, LengthUnit::inches );
    const auto objs = getAllObjectsInTree<ObjectMesh>( *loaded->obj );
    ASSERT_EQ( objs.size(), 3 );

    EXPECT_EQ( objs[0]->name(), a->name() );
    EXPECT_EQ( objs[0]->xf(), a->worldXf() );
    EXPECT_EQ( objs[0]->getFrontColor( false ), a->getFrontColor( false ) );
    EXPECT_EQ( objs[0]->meshPtr()->points, mesh.points );
    EXPECT_EQ( objs[0]->meshPtr()->topology.getTriangulation(), mesh.topology.getTriangulation() );

    EXPECT_EQ( objs[1]->name(), b->name() );
    EXPECT_EQ( objs[1]->xf(), b->worldXf() );
    EXPECT_EQ( objs[1]->getColoringType(), ColoringType::FacesColorMap );
    EXPECT_EQ( objs[1]->getFacesColorMap(), b->getFacesColorMap() );
    EXPECT_EQ( objs[1]->meshPtr()->topology.getTriangulation(), mesh.topology.getTriangulation() );

    EXPECT_EQ( objs[2]->name(), c->name() );
    EXPECT_EQ( objs[2]->xf(), c->worldXf() );
    EXPECT_EQ( objs[2]->getColoringType(), ColoringType::VertsColorMap );
    EXPECT_EQ( objs[2]->getVertsColorMap(), c->getVertsColorMap() );
}

TEST(MRMesh, LoadPlyDuplicatingNonManifoldVertices)
{
    // two closed triangle fans sharing only the central vertex #0
    TriMesh triMesh;
    triMesh.tris = Triangulation{
        { 0_v, 1_v, 2_v },
        { 0_v, 2_v, 3_v },
        { 0_v, 3_v, 1_v },
        { 0_v, 4_v, 5_v },
        { 0_v, 5_v, 6_v },
        { 0_v, 6_v, 4_v }
    };
    triMesh.points.emplace_back( 0.f, 0.f, 0.f );
    triMesh.points.emplace_back( 1.f, 0.f, 0.f );
    triMesh.points.emplace_back( 0.f, 1.f, 0.f );
    triMesh.points.emplace_back( 0.f, 0.f, 1.f );
    triMesh.points.emplace_back( -1.f, 0.f, 0.f );
    triMesh.points.emplace_back( 0.f, -1.f, 0.f );
    triMesh.points.emplace_back( 0.f, 0.f, -1.f );

    VertColors colors;
    for ( int i = 0; i < 7; ++i )
        colors.push_back( Color( i, 0, 0 ) );

    std::ostringstream out;
    ASSERT_TRUE( MeshSave::toPly( triMesh, out, { .colors = &colors } ).has_value() );

    VertColors loadedColors;
    int dupCount = 0;
    std::istringstream in( out.str() );
    auto loadRes = MeshLoad::fromPly( in, { .colors = &loadedColors, .duplicatedVertexCount = &dupCount } );
    ASSERT_TRUE( loadRes.has_value() );
    EXPECT_EQ( dupCount, 1 );
    EXPECT_EQ( loadRes->points.size(), 8 );
    EXPECT_EQ( loadRes->topology.numValidVerts(), 8 );
    EXPECT_EQ( loadRes->topology.numValidFaces(), 6 );
    EXPECT_EQ( loadRes->points[7_v], triMesh.points[0_v] );
    ASSERT_EQ( loadedColors.size(), 8 );
    EXPECT_EQ( loadedColors[7_v], colors[0_v] );
}

TEST(MRMesh, LoadPlyPointCloud)
{
    // PLY point cloud with a face element having zero faces must keep all its points
    std::string file =
        "ply\n"
        "format ascii 1.0\n"
        "element vertex 2\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "element face 0\n"
        "property list uchar int vertex_indices\n"
        "end_header\n"
        "0 0 0\n"
        "1 0 0\n";

    std::istringstream in( file );
    auto loadRes = MeshLoad::fromPly( in );
    ASSERT_TRUE( loadRes.has_value() );
    EXPECT_EQ( loadRes->points.size(), 2 );
    EXPECT_EQ( loadRes->topology.numValidFaces(), 0 );
}

TEST(MRMesh, LoadPlyDoubleCoordsWithXf)
{
    // a square with side 10.01 far from the origin, stored as doubles
    const Vector3d ps[4] = { { 1000000, 2000000, 0 }, { 1000010.01, 2000000, 0 }, { 1000010.01, 2000010.01, 0 }, { 1000000, 2000010.01, 0 } };
    std::string file = "ply\nformat ascii 1.0\nelement vertex 4\nproperty double x\nproperty double y\nproperty double z\n"
        "element face 1\nproperty list uchar int vertex_indices\nend_header\n";
    for ( const auto & p : ps )
        file += fmt::format( "{} {} {}\n", p.x, p.y, p.z );
    file += "4 0 1 2 3\n";

    auto checkPoints = [&] ( const VertCoords & points, const AffineXf3f & xf )
    {
        ASSERT_EQ( points.size(), 4 );
        EXPECT_NE( xf, AffineXf3f{} );
        for ( VertId v( 0 ); v < 4; ++v )
            EXPECT_LT( ( Vector3d( xf.b ) + Vector3d( points[v] ) - ps[v] ).length(), 1e-5 );
    };

    AffineXf3f xf;
    std::istringstream meshIn( file );
    auto mesh = MeshLoad::fromPly( meshIn, { .xf = &xf } );
    ASSERT_TRUE( mesh.has_value() );
    EXPECT_NEAR( mesh->area(), 10.01 * 10.01, 1e-4 );
    checkPoints( mesh->points, xf );

    AffineXf3f pointsXf;
    std::istringstream pointsIn( file );
    auto cloud = PointsLoad::fromPly( pointsIn, { .outXf = &pointsXf } );
    ASSERT_TRUE( cloud.has_value() );
    checkPoints( cloud->points, pointsXf );
}

TEST(MRMesh, LoadAsTriMeshAllFormats)
{
    // two closed triangle fans sharing only the central vertex #0
    TriMesh triMesh;
    triMesh.tris = Triangulation{
        { 0_v, 1_v, 2_v },
        { 0_v, 2_v, 3_v },
        { 0_v, 3_v, 1_v },
        { 0_v, 4_v, 5_v },
        { 0_v, 5_v, 6_v },
        { 0_v, 6_v, 4_v }
    };
    triMesh.points.emplace_back( 0.f, 0.f, 0.f );
    triMesh.points.emplace_back( 1.f, 0.f, 0.f );
    triMesh.points.emplace_back( 0.f, 1.f, 0.f );
    triMesh.points.emplace_back( 0.f, 0.f, 1.f );
    triMesh.points.emplace_back( -1.f, 0.f, 0.f );
    triMesh.points.emplace_back( 0.f, -1.f, 0.f );
    triMesh.points.emplace_back( 0.f, 0.f, -1.f );

    VertColors colors;
    for ( int i = 0; i < 7; ++i )
        colors.push_back( Color( 10 * i, 0, 0 ) );

    std::string dxf = "0\nSECTION\n2\nENTITIES\n";
    for ( const auto & t : triMesh.tris )
    {
        dxf += "0\n3DFACE\n8\n0\n";
        for ( int i = 0; i < 4; ++i )
            for ( int c = 0; c < 3; ++c )
                dxf += fmt::format( "{}\n{}\n", 10 * ( c + 1 ) + i, triMesh.points[t[std::min( i, 2 )]][c] );
    }
    dxf += "0\nENDSEC\n0\nEOF\n";

    using TriMeshLoader = Expected<TriMesh>( * )( std::istream &, const MeshLoadSettings & );
    using MeshLoader = Expected<Mesh>( * )( std::istream &, const MeshLoadSettings & );
    struct Format
    {
        std::string ext;
        std::string data;
        TriMeshLoader loadTriMesh;
        MeshLoader loadMesh;
        bool hasColors = false;
    };
    auto save = [&] ( auto saver )
    {
        std::ostringstream out;
        EXPECT_TRUE( saver( out ).has_value() );
        return out.str();
    };
    const std::vector<Format> formats =
    {
        { ".obj", save( [&] ( std::ostream & out ) { return MeshSave::toObj( triMesh, out, { .colors = &colors } ); } ), MeshLoad::fromObjAsTriMesh, MeshLoad::fromObj, true },
        { ".stl", save( [&] ( std::ostream & out ) { return MeshSave::toBinaryStl( triMesh, out ); } ), MeshLoad::fromBinaryStlAsTriMesh, MeshLoad::fromBinaryStl },
        { ".stl", save( [&] ( std::ostream & out ) { return MeshSave::toBinaryStl( triMesh, out ); } ), MeshLoad::fromAnyStlAsTriMesh, MeshLoad::fromAnyStl },
        { ".stl", save( [&] ( std::ostream & out ) { return MeshSave::toAsciiStl( triMesh, out ); } ), MeshLoad::fromASCIIStlAsTriMesh, MeshLoad::fromASCIIStl },
        { ".stl", save( [&] ( std::ostream & out ) { return MeshSave::toAsciiStl( triMesh, out ); } ), MeshLoad::fromAnyStlAsTriMesh, MeshLoad::fromAnyStl },
        { ".ply", save( [&] ( std::ostream & out ) { return MeshSave::toPly( triMesh, out, { .colors = &colors } ); } ), MeshLoad::fromPlyAsTriMesh, MeshLoad::fromPly, true },
        { ".dxf", dxf, MeshLoad::fromDxfAsTriMesh, MeshLoad::fromDxf },
    };

    UniqueTemporaryFolder folder;
    ASSERT_TRUE( folder );
    for ( const auto & format : formats )
    {
        SCOPED_TRACE( format.ext );
        VertColors loadedColors;
        std::istringstream triIn( format.data );
        auto loadedTriMesh = format.loadTriMesh( triIn, { .colors = &loadedColors } );
        ASSERT_TRUE( loadedTriMesh.has_value() ) << loadedTriMesh.error();
        // no vertex is duplicated
        EXPECT_EQ( loadedTriMesh->points.size(), 7 );
        EXPECT_EQ( loadedTriMesh->tris.size(), 6 );
        if ( format.hasColors )
        {
            EXPECT_EQ( loadedColors, colors );
        }

        VertColors meshColors;
        int dupCount = 0;
        std::istringstream meshIn( format.data );
        auto loadedMesh = format.loadMesh( meshIn, { .colors = &meshColors, .duplicatedVertexCount = &dupCount } );
        ASSERT_TRUE( loadedMesh.has_value() ) << loadedMesh.error();
        EXPECT_EQ( dupCount, 1 );
        EXPECT_EQ( loadedMesh->points.size(), 8 );
        EXPECT_EQ( loadedMesh->topology.numValidFaces(), 6 );
        auto expectedMesh = Mesh::fromTriMeshDuplicatingNonManifoldVertices( TriMesh( *loadedTriMesh ) );
        EXPECT_TRUE( *loadedMesh == expectedMesh );
        if ( format.hasColors )
        {
            ASSERT_EQ( meshColors.size(), 8 );
            EXPECT_EQ( meshColors[7_v], colors[0_v] );
        }

        // the same from a file
        const auto path = folder / fmt::format( "trimesh{}", format.ext );
        {
            std::ofstream f( path, std::ios::binary );
            f << format.data;
        }
        std::istringstream again( format.data );
        auto fromStream = format.loadTriMesh( again, {} );
        ASSERT_TRUE( fromStream.has_value() );
        auto fromFile = format.ext == ".obj" ? MeshLoad::fromObjAsTriMesh( path )
            : format.ext == ".stl" ? MeshLoad::fromAnyStlAsTriMesh( path )
            : format.ext == ".ply" ? MeshLoad::fromPlyAsTriMesh( path )
            : MeshLoad::fromDxfAsTriMesh( path );
        ASSERT_TRUE( fromFile.has_value() ) << fromFile.error();
        EXPECT_EQ( fromFile->points, fromStream->points );
        EXPECT_EQ( fromFile->tris, fromStream->tris );
    }

    EXPECT_FALSE( MeshLoad::fromBinaryStlAsTriMesh( folder / "trimesh.stl" ).has_value() ); // the last .stl file is ASCII
    EXPECT_TRUE( MeshLoad::fromASCIIStlAsTriMesh( folder / "trimesh.stl" ).has_value() );
}

TEST(MRMesh, LoadPlyNegativeVertexId)
{
    const std::string ply =
        "ply\nformat ascii 1.0\n"
        "element vertex 4\nproperty float x\nproperty float y\nproperty float z\n"
        "element face 3\nproperty list uchar int vertex_indices\nend_header\n"
        "0 0 0\n1 0 0\n0 1 0\n0 0 1\n"
        "3 0 1 2\n3 0 2 -5\n3 0 3 1\n";

    std::istringstream triIn( ply );
    auto triMesh = MeshLoad::fromPlyAsTriMesh( triIn );
    ASSERT_TRUE( triMesh.has_value() ) << triMesh.error();
    ASSERT_EQ( triMesh->tris.size(), 3 );
    EXPECT_EQ( triMesh->tris[1_f], ThreeVertIds{} );
    EXPECT_EQ( triMesh->tris[2_f], ( ThreeVertIds{ 0_v, 3_v, 1_v } ) );

    int skipped = 0;
    std::istringstream meshIn( ply );
    auto mesh = MeshLoad::fromPly( meshIn, { .skippedFaceCount = &skipped } );
    ASSERT_TRUE( mesh.has_value() ) << mesh.error();
    EXPECT_EQ( mesh->topology.numValidFaces(), 2 );
    EXPECT_EQ( skipped, 1 );
}

TEST(MRMesh, LoadKeepsUnfilledAttributes)
{
    // two closed triangle fans sharing only the central vertex #0, so one vertex is duplicated
    TriMesh triMesh;
    triMesh.tris = Triangulation{
        { 0_v, 1_v, 2_v }, { 0_v, 2_v, 3_v }, { 0_v, 3_v, 1_v },
        { 0_v, 4_v, 5_v }, { 0_v, 5_v, 6_v }, { 0_v, 6_v, 4_v } };
    triMesh.points = VertCoords{ { 0.f, 0.f, 0.f }, { 1.f, 0.f, 0.f }, { 0.f, 1.f, 0.f }, { 0.f, 0.f, 1.f },
        { -1.f, 0.f, 0.f }, { 0.f, -1.f, 0.f }, { 0.f, 0.f, -1.f } };
    std::ostringstream out;
    ASSERT_TRUE( MeshSave::toBinaryStl( triMesh, out ).has_value() );

    // the vectors left from some previous loading must not be touched, because STL has no vertex attributes
    VertColors colors( 3, Color::red() );
    std::istringstream in( out.str() );
    auto mesh = MeshLoad::fromBinaryStl( in, { .colors = &colors } );
    ASSERT_TRUE( mesh.has_value() ) << mesh.error();
    EXPECT_EQ( mesh->points.size(), 8 );
    EXPECT_EQ( colors, VertColors( 3, Color::red() ) );
}

TEST(MRMesh, LoadOffAsFaceSoup)
{
    // a triangle, a quad, a non-convex pentagon and a 20-gon on a plane, then a quad with a repeated vertex
    VertCoords points;
    Vector<VertId> verts;
    Vector<MeshBuilder::VertSpan, FaceId> faces;
    auto addPolygon = [&] ( std::vector<Vector3f> ps )
    {
        const int first = (int)verts.size();
        for ( const auto & p : ps )
        {
            verts.push_back( points.endId() );
            points.push_back( p );
        }
        faces.push_back( { first, (int)verts.size() } );
    };
    addPolygon( { { 0, 0, 0 }, { 1, 0, 0 }, { 0, 1, 0 } } );
    addPolygon( { { 2, 0, 0 }, { 3, 0, 0 }, { 3.2f, 1, 0 }, { 2, 1.1f, 0 } } );
    addPolygon( { { 4, 0, 0 }, { 6, 0, 0 }, { 6, 2, 0 }, { 5.2f, 0.3f, 0 }, { 4, 2, 0 } } );
    std::vector<Vector3f> star;
    for ( int i = 0; i < 20; ++i )
    {
        const float a = 2 * PI_F * i / 20, r = i % 2 ? 1.0f : 0.4f;
        star.push_back( { 10 + r * std::cos( a ), r * std::sin( a ), 0 } );
    }
    addPolygon( star );
    const int firstBad = (int)verts.size();
    for ( int v : { 0, 1, 0, 2 } )
        verts.push_back( VertId( v ) );
    faces.push_back( { firstBad, (int)verts.size() } );

    std::string off = fmt::format( "OFF\n{} {} 0\n", points.size(), faces.size() );
    for ( const auto & p : points )
        off += fmt::format( "{} {} {}\n", p.x, p.y, p.z );
    for ( const auto & f : faces )
    {
        off += fmt::format( "{}", f.lastVertex - f.firstVertex );
        for ( int i = f.firstVertex; i < f.lastVertex; ++i )
            off += fmt::format( " {}", int( verts[i] ) );
        off += "\n";
    }

    auto checkSoup = [&] ( const Expected<FaceSoup> & soup )
    {
        ASSERT_TRUE( soup.has_value() ) << soup.error();
        EXPECT_EQ( soup->points, points );
        EXPECT_EQ( soup->verts, verts );
        ASSERT_EQ( soup->faces.size(), faces.size() );
        for ( auto f = 0_f; f < faces.endId(); ++f )
        {
            EXPECT_EQ( soup->faces[f].firstVertex, faces[f].firstVertex );
            EXPECT_EQ( soup->faces[f].lastVertex, faces[f].lastVertex );
        }
    };
    std::istringstream soupIn( off );
    checkSoup( MeshLoad::fromOffAsFaceSoup( soupIn ) );

    UniqueTemporaryFolder folder;
    ASSERT_TRUE( folder );
    const auto path = folder / "polygons.off";
    {
        std::ofstream f( path, std::ios::binary );
        f << off;
    }
    checkSoup( MeshLoad::fromOffAsFaceSoup( path ) );

    std::istringstream meshIn( off );
    auto mesh = MeshLoad::fromOff( meshIn );
    ASSERT_TRUE( mesh.has_value() ) << mesh.error();
    EXPECT_TRUE( *mesh == Mesh::fromFaceSoup( { points, verts, faces } ) );
}

TEST(MRMesh, SaveObjectTreeAsPoints)
{
    // the points of every point cloud object in the tree are saved, in world coordinates
    Object root;
    for ( int i = 0; i < 2; ++i )
    {
        auto pointCloud = std::make_shared<PointCloud>();
        pointCloud->addPoint( Vector3f( float( i ), 0, 0 ) );
        pointCloud->addPoint( Vector3f( float( i ), 1, 0 ) );
        auto objPoints = std::make_shared<ObjectPoints>();
        objPoints->setPointCloud( pointCloud );
        objPoints->setXf( AffineXf3f::translation( Vector3f( 0, 0, float( i + 1 ) ) ) );
        root.addChild( objPoints );
    }

    UniqueTemporaryFolder dir;
    ASSERT_TRUE( ObjectSave::toAnySupportedFormat( root, dir / "points.xyz" ).has_value() );
    auto loaded = PointsLoad::fromAnySupportedFormat( dir / "points.xyz" );
    ASSERT_TRUE( loaded.has_value() );
    ASSERT_EQ( loaded->points.size(), 4 );
    EXPECT_EQ( loaded->points[0_v], Vector3f( 0, 0, 1 ) );
    EXPECT_EQ( loaded->points[1_v], Vector3f( 0, 1, 1 ) );
    EXPECT_EQ( loaded->points[2_v], Vector3f( 1, 0, 2 ) );
    EXPECT_EQ( loaded->points[3_v], Vector3f( 1, 1, 2 ) );
}

TEST(MRMesh, SaveStlSolidColor)
{
    // object color in the header by Materialise Magics convention, and in every triangle by both Magics and VisCAM conventions
    auto mesh = Mesh::fromTriangles( { Vector3f( 0, 0, 0 ), Vector3f( 1, 0, 0 ), Vector3f( 0, 1, 0 ) }, { { 0_v, 1_v, 2_v } } );
    std::ostringstream out;
    ASSERT_TRUE( MeshSave::toBinaryStl( mesh, out, { .solidColor = Color( 10, 20, 30, 40 ) } ).has_value() );
    const auto s = out.str();
    ASSERT_EQ( s.size(), 80 + 4 + 50 );
    EXPECT_EQ( s.substr( 0, 28 ), std::string( "MeshInspector.com COLOR=\x0A\x14\x1E\x28" ) );
    EXPECT_EQ( s.substr( 132, 2 ), std::string( "\x43\x84" ) ); // 0x8000 | 1 << 10 | 2 << 5 | 3

    std::optional<Color> loadedColor;
    std::istringstream in( s );
    ASSERT_TRUE( MeshLoad::fromBinaryStl( in, { .solidColor = &loadedColor } ).has_value() );
    EXPECT_EQ( loadedColor, Color( 10, 20, 30, 40 ) );

    // the loaded object gets the color both selected and not
    UniqueTemporaryFolder dir;
    ASSERT_TRUE( MeshSave::toBinaryStl( mesh, dir / "model.stl", { .solidColor = Color( 10, 20, 30, 40 ) } ).has_value() );
    auto obj = makeObjectFromMeshFile( dir / "model.stl" );
    ASSERT_TRUE( obj.has_value() );
    auto objMesh = std::dynamic_pointer_cast<ObjectMesh>( obj->obj );
    ASSERT_TRUE( objMesh );
    EXPECT_EQ( objMesh->getFrontColor( true ), Color( 10, 20, 30, 40 ) );
    EXPECT_EQ( objMesh->getFrontColor( false ), Color( 10, 20, 30, 40 ) );
}

TEST(MRMesh, StlLoadAsTriMesh)
{
    TriMesh triMesh;
    triMesh.tris = Triangulation{
        { 0_v, 1_v, 2_v },
        { 0_v, 2_v, 3_v },
        { 0_v, 3_v, 4_v },
        { 0_v, 4_v, 1_v },
        { 1_v, 3_v, 2_v },
        { 1_v, 4_v, 3_v }
    };
    triMesh.points.emplace_back( 0.f, 0.f, 1.f );
    triMesh.points.emplace_back( 1.f, 0.f, 0.f );
    triMesh.points.emplace_back( 0.f, 1.f, 0.f );
    triMesh.points.emplace_back( -1.f, 0.f, 0.f );
    triMesh.points.emplace_back( 0.f, -1.f, 0.f );
    const auto mesh = Mesh::fromTriMesh( TriMesh( triMesh ) );

    std::stringstream binStream;
    EXPECT_TRUE( MeshSave::toBinaryStl( mesh, binStream ).has_value() );
    auto binTriMesh = loadBinaryStlAsTriMesh( binStream );
    ASSERT_TRUE( binTriMesh.has_value() );
    EXPECT_EQ( binTriMesh->tris.size(), 6 );
    EXPECT_EQ( binTriMesh->points.size(), 5 );

    // mesh made from loaded TriMesh must be equal to directly loaded mesh
    binStream.clear();
    binStream.seekg( 0 );
    auto binMesh = loadBinaryStl( binStream );
    ASSERT_TRUE( binMesh.has_value() );
    EXPECT_EQ( Mesh::fromTriMesh( std::move( *binTriMesh ) ), *binMesh );

    std::stringstream ascStream;
    EXPECT_TRUE( MeshSave::toAsciiStl( mesh, ascStream ).has_value() );
    auto ascTriMesh = loadASCIIStlAsTriMesh( ascStream );
    ASSERT_TRUE( ascTriMesh.has_value() );
    EXPECT_EQ( ascTriMesh->tris.size(), 6 );
    EXPECT_EQ( ascTriMesh->points.size(), 5 );

    ascStream.clear();
    ascStream.seekg( 0 );
    auto ascMesh = loadASCIIStl( ascStream );
    ASSERT_TRUE( ascMesh.has_value() );
    EXPECT_EQ( Mesh::fromTriMesh( std::move( *ascTriMesh ) ), *ascMesh );

    const auto file = std::filesystem::temp_directory_path() / "MRStlLoadAsTriMesh.stl";
    EXPECT_TRUE( MeshSave::toAsciiStl( mesh, file ).has_value() );
    auto fileTriMesh = loadASCIIStlAsTriMesh( file );
    std::filesystem::remove( file );
    ASSERT_TRUE( fileTriMesh.has_value() );
    EXPECT_EQ( fileTriMesh->tris.size(), 6 );
    EXPECT_EQ( fileTriMesh->points.size(), 5 );
}

TEST(MRMesh, LoadAsciiStlTooFewVertices)
{
    std::string file =
        "solid Name\n"
        "facet normal 0 0 1\n"
        "outer loop\n"
        "vertex 0 0 0\n"
        "vertex 1 0 0\n"
        "endloop\n"
        "endfacet\n"
        "endsolid Name\n";

    std::istringstream in( file );
    auto loadRes = MeshLoad::fromASCIIStl( in );
    EXPECT_FALSE( loadRes.has_value() );
}

TEST(MRMesh, LoadObjTabIndented)
{
    // some exporters (e.g. 3ds Max guruware OBJ exporter) indent lines with tabs
    const auto dir = std::filesystem::temp_directory_path();
    const auto mtlPath = dir / "MRLoadObjTabIndented.mtl";
    {
        std::ofstream mtl( mtlPath, std::ios::binary );
        mtl <<
            "newmtl Mat1\n"
            "\tKd 0.5880 0.5880 0.5880\n"
            "\tmap_Kd tex1.jpg\n";
    }

    std::string file =
        "mtllib MRLoadObjTabIndented.mtl\n"
        "v 0 0 0\n"
        "\tv 1 0 0\n"
        "v 0 1 0\n"
        "vt 0 0\n"
        "vt 1 0\n"
        "vt 0 1\n"
        "\tusemtl Mat1\n"
        "f 1/1 2/2 3/3\n";

    HashMap<std::filesystem::path, std::string> mtlErrors;
    auto res = MeshLoad::fromSceneObjFile( file.data(), file.size(), false, dir, { .mtlErrors = &mtlErrors } );
    std::filesystem::remove( mtlPath );
    ASSERT_TRUE( res.has_value() );
    ASSERT_EQ( res->size(), 1 );
    const auto& named = res->front();
    EXPECT_EQ( named.mesh.topology.numValidFaces(), 1 );
    ASSERT_EQ( named.textureFiles.size(), 1 );
    EXPECT_EQ( named.textureFiles.front().filename(), "tex1.jpg" );
    ASSERT_TRUE( named.diffuseColor.has_value() );
    EXPECT_TRUE( mtlErrors.empty() );
}

namespace
{

// two closed tetrahedra (no holes, so no warnings about them) with uv-coordinates,
// the first one with material Mat1 and the second one with `material2`, from the given library
std::string twoTetrahedraObj( const std::string& mtlFile, const std::string& material2 = "Mat1" )
{
    return
        "mtllib " + mtlFile + "\n"
        "usemtl Mat1\n"
        "o Tetrahedron1\n"
        "v 0 0 0\n"
        "v 1 0 0\n"
        "v 0 1 0\n"
        "v 0 0 1\n"
        "vt 0 0\n"
        "vt 1 0\n"
        "vt 0 1\n"
        "vt 1 1\n"
        "f 1/1 3/3 2/2\n"
        "f 1/1 2/2 4/4\n"
        "f 1/1 4/4 3/3\n"
        "f 2/2 3/3 4/4\n"
        "o Tetrahedron2\n"
        "v 2 0 0\n"
        "v 3 0 0\n"
        "v 2 1 0\n"
        "v 2 0 1\n"
        "vt 0 0\n"
        "vt 1 0\n"
        "vt 0 1\n"
        "vt 1 1\n"
        "usemtl " + material2 + "\n"
        "f 5/5 7/7 6/6\n"
        "f 5/5 6/6 8/8\n"
        "f 5/5 8/8 7/7\n"
        "f 6/6 7/7 8/8\n";
}

void writeTextFile( const std::filesystem::path& path, const std::string& text )
{
    std::ofstream out( path, std::ios::binary );
    out << text;
}

// the color of a loaded mesh object, from its materials
Color frontColor( const std::shared_ptr<Object>& obj )
{
    auto objMesh = std::dynamic_pointer_cast<ObjectMesh>( obj );
    return objMesh ? objMesh->getFrontColor( false ) : Color();
}

// added after the warnings about missing files
#ifdef __EMSCRIPTEN__
const std::string cWebAdvice = "To load textures in the web app, open a ZIP archive containing the .obj file together with its .mtl and texture files, or use the desktop app.\n";
#else
const std::string cWebAdvice;
#endif

} //anonymous namespace

TEST(MRMesh, LoadObjWithoutMaterials)
{
    const std::string tetrahedron =
        "v 0 0 0\n"
        "v 1 0 0\n"
        "v 0 1 0\n"
        "v 0 0 1\n"
        "f 1 3 2\n"
        "f 1 2 4\n"
        "f 1 4 3\n"
        "f 2 3 4\n";
    UniqueTemporaryFolder dir;
    // no material is lost, so nothing is reported: no library is referenced, even for usemtl,
    // or the missing library is not used, also for "(null)", which Blender writes for the faces without a material
    for ( const std::string prefix : { "", "usemtl default\n", "mtllib model.mtl\n", "mtllib model.mtl\nusemtl (null)\n" } )
    {
        writeTextFile( dir / "model.obj", prefix + tetrahedron );
        auto res = MeshLoad::loadObjectFromObj( dir / "model.obj" );
        ASSERT_TRUE( res.has_value() );
        EXPECT_EQ( res->objs.size(), 1 );
        EXPECT_EQ( res->warnings, "" );
    }
}

TEST(MRMesh, LoadObjMissingMtl)
{
    UniqueTemporaryFolder dir;
    writeTextFile( dir / "model.obj", twoTetrahedraObj( "model.mtl" ) );

    HashMap<std::filesystem::path, std::string> mtlErrors;
    auto meshes = MeshLoad::fromSceneObjFile( dir / "model.obj", false, { .mtlErrors = &mtlErrors } );
    ASSERT_TRUE( meshes.has_value() );
    EXPECT_EQ( meshes->size(), 2 );
    ASSERT_EQ( mtlErrors.size(), 1 );
    EXPECT_EQ( mtlErrors.begin()->first, dir / "model.mtl" );

    auto res = MeshLoad::loadObjectFromObj( dir / "model.obj" );
    ASSERT_TRUE( res.has_value() );
    EXPECT_EQ( res->objs.size(), 2 );
    // reported once for both objects
    EXPECT_EQ( res->warnings, "Material file model.mtl was not found, so its textures and colors were not loaded.\n" + cWebAdvice );
}

TEST(MRMesh, LoadObjEmptyMtl)
{
    // some exporters write an empty .mtl file
    UniqueTemporaryFolder dir;
    writeTextFile( dir / "model.obj",
        "mtllib model.mtl\n"
        "v 0 0 0\n"
        "v 1 0 0\n"
        "v 0 1 0\n"
        "v 0 0 1\n"
        "f 1 3 2\n"
        "f 1 2 4\n"
        "f 1 4 3\n"
        "f 2 3 4\n" );
    writeTextFile( dir / "model.mtl", "" );

    auto res = MeshLoad::loadObjectFromObj( dir / "model.obj" );
    ASSERT_TRUE( res.has_value() );
    EXPECT_EQ( res->warnings, "" );
}

TEST(MRMesh, LoadObjBrokenMtl)
{
    UniqueTemporaryFolder dir;
    writeTextFile( dir / "model.obj", twoTetrahedraObj( "model.mtl" ) );
    writeTextFile( dir / "model.mtl", "newmtl Mat1\nKd red\n" );

    auto res = MeshLoad::loadObjectFromObj( dir / "model.obj" );
    ASSERT_TRUE( res.has_value() );
    // no web advice: the library is found
    EXPECT_EQ( res->warnings, "Material file model.mtl could not be loaded (Failed to parse color in MTL-file), so its textures and colors were not loaded.\n" );
}

TEST(MRMesh, LoadObjSeveralMtl)
{
    UniqueTemporaryFolder dir;
    writeTextFile( dir / "a.mtl", "newmtl Mat1\nKd 1 0 0\n" );
    writeTextFile( dir / "b.mtl", "newmtl Mat2\nKd 0 1 0\n" );
    const std::string objs[] = {
        twoTetrahedraObj( "a.mtl b.mtl", "Mat2" ), // several libraries in one line, as the format allows
        twoTetrahedraObj( "a.mtl\nmtllib b.mtl", "Mat2" ), // in consecutive lines
        twoTetrahedraObj( "a.mtl", "Mat2" ) + "mtllib b.mtl\n", // or in separate lines
    };
    for ( const auto& obj : objs )
    {
        writeTextFile( dir / "model.obj", obj );
        auto res = MeshLoad::loadObjectFromObj( dir / "model.obj" );
        ASSERT_TRUE( res.has_value() );
        EXPECT_EQ( res->warnings, "" );
        ASSERT_EQ( res->objs.size(), 2 );
        EXPECT_EQ( frontColor( res->objs[0] ), Color::red() );
        EXPECT_EQ( frontColor( res->objs[1] ), Color::green() );
    }

    // the materials from the other library are kept
    std::filesystem::remove( dir / "b.mtl" );
    writeTextFile( dir / "model.obj", twoTetrahedraObj( "a.mtl b.mtl", "Mat2" ) );
    auto res = MeshLoad::loadObjectFromObj( dir / "model.obj" );
    ASSERT_TRUE( res.has_value() );
    EXPECT_EQ( res->warnings, "Material file b.mtl was not found, so its textures and colors were not loaded.\n" + cWebAdvice );
    ASSERT_EQ( res->objs.size(), 2 );
    EXPECT_EQ( frontColor( res->objs[0] ), Color::red() );

    // each library is reported, in the order of the hash map (it depends on the full paths)
    std::filesystem::remove( dir / "a.mtl" );
    res = MeshLoad::loadObjectFromObj( dir / "model.obj" );
    ASSERT_TRUE( res.has_value() );
    const std::string aMissing = "Material file a.mtl was not found, so its textures and colors were not loaded.\n";
    const std::string bMissing = "Material file b.mtl was not found, so its textures and colors were not loaded.\n";
    EXPECT_TRUE( res->warnings == aMissing + bMissing + cWebAdvice || res->warnings == bMissing + aMissing + cWebAdvice ) << res->warnings;
}

TEST(MRMesh, LoadObjRepeatedMtl)
{
    // a repeated library takes its last place, since a later library replaces the materials with the same names
    UniqueTemporaryFolder dir;
    writeTextFile( dir / "a.mtl", "newmtl Mat1\nKd 1 0 0\n" );
    writeTextFile( dir / "b.mtl", "newmtl Mat1\nKd 0 1 0\n" );
    writeTextFile( dir / "model.obj", twoTetrahedraObj( "a.mtl\nmtllib b.mtl\nmtllib a.mtl" ) );

    auto res = MeshLoad::loadObjectFromObj( dir / "model.obj" );
    ASSERT_TRUE( res.has_value() );
    EXPECT_EQ( res->warnings, "" );
    ASSERT_EQ( res->objs.size(), 2 );
    EXPECT_EQ( frontColor( res->objs[0] ), Color::red() );
}

TEST(MRMesh, LoadObjMtlNameWithSpaces)
{
    // MeshSave::toObj names the library after the saved file, e.g. "my model.mtl" for "my model.obj"
    UniqueTemporaryFolder dir;
    writeTextFile( dir / "my model.obj", twoTetrahedraObj( "my model.mtl" ) );

    // named as one file, also if a file named as its last part exists
    writeTextFile( dir / "model.mtl", "newmtl Mat1\nKd 0 1 0\n" );
    auto res = MeshLoad::loadObjectFromObj( dir / "my model.obj" );
    ASSERT_TRUE( res.has_value() );
    EXPECT_EQ( res->warnings, "Material file my model.mtl was not found, so its textures and colors were not loaded.\n" + cWebAdvice );

    writeTextFile( dir / "my model.mtl", "newmtl Mat1\nKd 1 0 0\n" );
    res = MeshLoad::loadObjectFromObj( dir / "my model.obj" );
    ASSERT_TRUE( res.has_value() );
    EXPECT_EQ( res->warnings, "" );
    ASSERT_EQ( res->objs.size(), 2 );
    EXPECT_EQ( frontColor( res->objs[0] ), Color::red() );
}

TEST(MRMesh, SaveObjSolidColor)
{
#ifdef __EMSCRIPTEN__
    GTEST_SKIP() << ".mtl files are not saved in this build";
#endif
    // object color is saved in Kd of the material
    UniqueTemporaryFolder dir;
    auto mesh = Mesh::fromTriangles( { Vector3f( 0, 0, 0 ), Vector3f( 1, 0, 0 ), Vector3f( 0, 1, 0 ) }, { { 0_v, 1_v, 2_v } } );
    const Color solid( 255, 51, 0 );
    ASSERT_TRUE( MeshSave::toObj( mesh, dir / "model.obj", { .materialName = "model", .solidColor = solid } ).has_value() );

    auto res = MeshLoad::loadObjectFromObj( dir / "model.obj" );
    ASSERT_TRUE( res.has_value() );
    ASSERT_EQ( res->objs.size(), 1 );
    EXPECT_EQ( frontColor( res->objs[0] ), solid );
}

// libpng reports an error in the data by longjmp, and aborts the program if it is not ready for that
TEST(MRMesh, LoadSaveBadPng)
{
    if ( !ImageSave::getImageSaver( "*.png" ) || !ImageLoad::getImageLoader( "*.png" ) )
    {
        GTEST_SKIP() << "PNG format is not supported in this build";
    }

    UniqueTemporaryFolder dir;
    const Image image{ .pixels = { Color::red(), Color::green(), Color::blue(), Color::white() }, .resolution = { 2, 2 } };
    ASSERT_TRUE( ImageSave::toAnySupportedFormat( image, dir / "good.png" ).has_value() );
    std::string good;
    {
        std::ifstream in( dir / "good.png", std::ios::binary );
        good.assign( std::istreambuf_iterator<char>( in ), std::istreambuf_iterator<char>() );
    }
    ASSERT_GT( good.size(), size_t( 8 + 25 + 12 + 12 ) ); // signature, IHDR, IDAT, IEND

    auto load = [&]( const std::string& data )
    {
        {
            std::ofstream out( dir / "test.png", std::ios::binary );
            out << data;
        }
        return ImageLoad::fromAnySupportedFormat( dir / "test.png" );
    };

    auto res = load( good );
    ASSERT_TRUE( res.has_value() );
    EXPECT_EQ( res->resolution, image.resolution );
    EXPECT_EQ( res->pixels, image.pixels );

    // several times each: a failed loading must leave nothing behind

    // cut inside the header chunk, and inside the pixel data
    for ( size_t size : { size_t( 20 ), good.size() - 20, size_t( 20 ) } )
    {
        EXPECT_FALSE( load( good.substr( 0, size ) ).has_value() ) << size;
    }

    // wrong checksum of the header chunk, and wrong compressed pixels
    for ( size_t pos : { size_t( 30 ), good.size() - 20, size_t( 30 ) } )
    {
        auto bad = good;
        bad[pos] = char( bad[pos] ^ 0x55 );
        EXPECT_FALSE( load( bad ).has_value() ) << pos;
    }

    res = load( good );
    EXPECT_TRUE( res.has_value() );

    // libpng does not write images with zero size
    for ( int i = 0; i < 2; ++i )
    {
        EXPECT_FALSE( ImageSave::toAnySupportedFormat( Image{}, dir / "empty.png" ).has_value() );
    }
    EXPECT_TRUE( ImageSave::toAnySupportedFormat( image, dir / "good2.png" ).has_value() );
}

TEST(MRMesh, LoadObjWithTexture)
{
    if ( !ImageSave::getImageSaver( "*.png" ) || !ImageLoad::getImageLoader( "*.png" ) )
    {
        GTEST_SKIP() << "PNG format is not supported in this build";
    }

    UniqueTemporaryFolder dir;
    writeTextFile( dir / "model.obj", twoTetrahedraObj( "model.mtl" ) );
    writeTextFile( dir / "model.mtl", "newmtl Mat1\nKd 1 0 0\nmap_Kd texture.png\n" );
    const Image texture{ .pixels = { Color::red(), Color::green(), Color::blue(), Color::white() }, .resolution = { 2, 2 } };
    ASSERT_TRUE( ImageSave::toAnySupportedFormat( texture, dir / "texture.png" ).has_value() );

    auto res = MeshLoad::loadObjectFromObj( dir / "model.obj" );
    ASSERT_TRUE( res.has_value() );
    EXPECT_EQ( res->warnings, "" );
    ASSERT_EQ( res->objs.size(), 2 );
    for ( const auto& obj : res->objs )
    {
        auto objMesh = std::dynamic_pointer_cast<ObjectMesh>( obj );
        ASSERT_TRUE( objMesh );
        EXPECT_EQ( objMesh->getTextures().size(), 1 );
        EXPECT_EQ( objMesh->getFrontColor( false ), Color::red() );
    }
}

TEST(MRMesh, LoadObjSharedTextures)
{
    if ( !ImageSave::getImageSaver( "*.png" ) || !ImageLoad::getImageLoader( "*.png" ) )
    {
        GTEST_SKIP() << "PNG format is not supported in this build";
    }

    // the first object uses textures a.png and b.png, the second one uses b.png too
    UniqueTemporaryFolder dir;
    auto text = twoTetrahedraObj( "model.mtl", "Mat2" );
    text.insert( text.find( "f 2/2 3/3 4/4\n" ), "usemtl Mat2\n" ); // the last face of the first object
    writeTextFile( dir / "model.obj", text );
    writeTextFile( dir / "model.mtl", "newmtl Mat1\nmap_Kd a.png\nnewmtl Mat2\nmap_Kd b.png\n" );
    const Image imageA{ .pixels = { Color::red(), Color::green(), Color::blue(), Color::white() }, .resolution = { 2, 2 } };
    const Image imageB{ .pixels = { Color::white(), Color::blue(), Color::green(), Color::red() }, .resolution = { 2, 2 } };
    ASSERT_TRUE( ImageSave::toAnySupportedFormat( imageA, dir / "a.png" ).has_value() );
    ASSERT_TRUE( ImageSave::toAnySupportedFormat( imageB, dir / "b.png" ).has_value() );
    const auto textureA = ImageLoad::fromAnySupportedFormat( dir / "a.png" );
    const auto textureB = ImageLoad::fromAnySupportedFormat( dir / "b.png" );
    ASSERT_TRUE( textureA.has_value() && textureB.has_value() );

    auto res = MeshLoad::loadObjectFromObj( dir / "model.obj" );
    ASSERT_TRUE( res.has_value() );
    EXPECT_EQ( res->warnings, "" );
    ASSERT_EQ( res->objs.size(), 2 );
    auto objMesh1 = std::dynamic_pointer_cast<ObjectMesh>( res->objs[0] );
    auto objMesh2 = std::dynamic_pointer_cast<ObjectMesh>( res->objs[1] );
    ASSERT_TRUE( objMesh1 && objMesh2 );
    const auto& textures1 = objMesh1->getTextures();
    ASSERT_EQ( textures1.size(), 2 );
    EXPECT_EQ( textures1[TextureId( 0 )].pixels, textureA->pixels );
    EXPECT_EQ( textures1[TextureId( 1 )].pixels, textureB->pixels );
    EXPECT_EQ( objMesh1->getTexturePerFace(), ( TexturePerFace{ TextureId( 0 ), TextureId( 0 ), TextureId( 0 ), TextureId( 1 ) } ) );
    const auto& textures2 = objMesh2->getTextures();
    ASSERT_EQ( textures2.size(), 1 );
    EXPECT_EQ( textures2[TextureId( 0 )].pixels, textureB->pixels );
}

TEST(MRMesh, LoadObjMissingTexture)
{
    UniqueTemporaryFolder dir;
    writeTextFile( dir / "model.obj", twoTetrahedraObj( "model.mtl" ) );
    writeTextFile( dir / "model.mtl", "newmtl Mat1\nmap_Kd texture.png\n" );

    auto res = MeshLoad::loadObjectFromObj( dir / "model.obj" );
    ASSERT_TRUE( res.has_value() );
    // reported once although both objects use this texture
    EXPECT_EQ( res->warnings, "Texture file texture.png was not found.\n" + cWebAdvice );
    ASSERT_EQ( res->objs.size(), 2 );
    for ( const auto& obj : res->objs )
    {
        auto objMesh = std::dynamic_pointer_cast<ObjectMesh>( obj );
        ASSERT_TRUE( objMesh );
        EXPECT_TRUE( objMesh->getTextures().empty() );
    }
}

TEST(MRMesh, LoadObjUnsupportedTexture)
{
    UniqueTemporaryFolder dir;
    writeTextFile( dir / "model.obj", twoTetrahedraObj( "model.mtl" ) );
    writeTextFile( dir / "model.mtl", "newmtl Mat1\nmap_Kd texture.txt\n" );
    writeTextFile( dir / "texture.txt", "not an image" );

    auto res = MeshLoad::loadObjectFromObj( dir / "model.obj" );
    ASSERT_TRUE( res.has_value() );
    // no web advice: opening the files from a ZIP archive would not help
    EXPECT_EQ( res->warnings, "Texture file texture.txt could not be loaded (" + stringUnsupportedFileExtension() + ").\n" );
}

TEST(MRMesh, LoadObjPartialTextures)
{
    if ( !ImageSave::getImageSaver( "*.png" ) || !ImageLoad::getImageLoader( "*.png" ) )
    {
        GTEST_SKIP() << "PNG format is not supported in this build";
    }

    // one tetrahedron: a face with a missing material, two faces with a texture and a face with a material without one
    UniqueTemporaryFolder dir;
    writeTextFile( dir / "model.obj",
        "mtllib model.mtl\n"
        "v 0 0 0\n"
        "v 1 0 0\n"
        "v 0 1 0\n"
        "v 0 0 1\n"
        "vt 0 0\n"
        "vt 1 0\n"
        "vt 0 1\n"
        "vt 1 1\n"
        "usemtl Missing\n"
        "f 1/1 3/3 2/2\n"
        "usemtl Textured\n"
        "f 1/1 2/2 4/4\n"
        "f 1/1 4/4 3/3\n"
        "usemtl Plain\n"
        "f 2/2 3/3 4/4\n" );
    writeTextFile( dir / "model.mtl", "newmtl Textured\nmap_Kd texture.png\nnewmtl Plain\nKd 0 0 1\n" );
    const Image image{ .pixels = { Color::red(), Color::green(), Color::blue(), Color::white() }, .resolution = { 2, 2 } };
    ASSERT_TRUE( ImageSave::toAnySupportedFormat( image, dir / "texture.png" ).has_value() );
    const auto texture = ImageLoad::fromAnySupportedFormat( dir / "texture.png" );
    ASSERT_TRUE( texture.has_value() );

    auto res = MeshLoad::loadObjectFromObj( dir / "model.obj" );
    ASSERT_TRUE( res.has_value() );
    EXPECT_EQ( res->warnings, "" ); // a material missing from a loaded library is not reported
    ASSERT_EQ( res->objs.size(), 1 );
    auto objMesh = std::dynamic_pointer_cast<ObjectMesh>( res->objs.front() );
    ASSERT_TRUE( objMesh );

    // the faces without a texture get a transparent one of the same size, so that the object color is shown
    const auto& textures = objMesh->getTextures();
    ASSERT_EQ( textures.size(), 2 );
    EXPECT_EQ( textures[TextureId( 0 )].pixels, std::vector<Color>( 4, Color( 0, 0, 0, 0 ) ) );
    EXPECT_EQ( textures[TextureId( 1 )].pixels, texture->pixels );
    EXPECT_EQ( objMesh->getTexturePerFace(), ( TexturePerFace{ TextureId( 0 ), TextureId( 1 ), TextureId( 1 ), TextureId( 0 ) } ) );
    EXPECT_TRUE( objMesh->getVisualizeProperty( MeshVisualizePropertyType::Texture, ViewportMask::any() ) );

    // MeshLoad::fromObj loads the first texture file
    MeshTexture meshTexture;
    auto mesh = MeshLoad::fromObj( dir / "model.obj", { .texture = &meshTexture } );
    ASSERT_TRUE( mesh.has_value() );
    EXPECT_EQ( meshTexture.pixels, texture->pixels );
}

TEST(MRMesh, LoadObjConsecutiveUsemtl)
{
    if ( !ImageSave::getImageSaver( "*.png" ) || !ImageLoad::getImageLoader( "*.png" ) )
    {
        GTEST_SKIP() << "PNG format is not supported in this build";
    }

    // the last of consecutive usemtl lines is used, and the later material changes of the object are kept
    UniqueTemporaryFolder dir;
    writeTextFile( dir / "model.obj",
        "mtllib model.mtl\n"
        "v 0 0 0\n"
        "v 1 0 0\n"
        "v 0 1 0\n"
        "v 0 0 1\n"
        "vt 0 0\n"
        "vt 1 0\n"
        "vt 0 1\n"
        "vt 1 1\n"
        "usemtl Textured\n"
        "usemtl Plain\n"
        "f 1/1 3/3 2/2\n"
        "f 1/1 2/2 4/4\n"
        "usemtl Textured\n"
        "f 1/1 4/4 3/3\n"
        "usemtl Plain\n"
        "f 2/2 3/3 4/4\n" );
    // both materials have a color, since a material without one resets the object color as contradicting
    writeTextFile( dir / "model.mtl", "newmtl Textured\nKd 0 0 1\nmap_Kd texture.png\nnewmtl Plain\nKd 0 0 1\n" );
    const Image image{ .pixels = { Color::red(), Color::green(), Color::blue(), Color::white() }, .resolution = { 2, 2 } };
    ASSERT_TRUE( ImageSave::toAnySupportedFormat( image, dir / "texture.png" ).has_value() );
    const auto texture = ImageLoad::fromAnySupportedFormat( dir / "texture.png" );
    ASSERT_TRUE( texture.has_value() );

    auto res = MeshLoad::loadObjectFromObj( dir / "model.obj" );
    ASSERT_TRUE( res.has_value() );
    EXPECT_EQ( res->warnings, "" );
    ASSERT_EQ( res->objs.size(), 1 );
    auto objMesh = std::dynamic_pointer_cast<ObjectMesh>( res->objs.front() );
    ASSERT_TRUE( objMesh );
    const auto& textures = objMesh->getTextures();
    ASSERT_EQ( textures.size(), 2 );
    EXPECT_EQ( textures[TextureId( 0 )].pixels, std::vector<Color>( 4, Color( 0, 0, 0, 0 ) ) );
    EXPECT_EQ( textures[TextureId( 1 )].pixels, texture->pixels );
    EXPECT_EQ( objMesh->getTexturePerFace(), ( TexturePerFace{ TextureId( 0 ), TextureId( 0 ), TextureId( 1 ), TextureId( 0 ) } ) );
    EXPECT_EQ( objMesh->getFrontColor( false ), Color::blue() );
}

TEST(MRMesh, LoadObjFacesBeforeFirstMaterial)
{
    if ( !ImageSave::getImageSaver( "*.png" ) || !ImageLoad::getImageLoader( "*.png" ) )
    {
        GTEST_SKIP() << "PNG format is not supported in this build";
    }

    // the faces before the first usemtl line have no material, not the first material of the file
    UniqueTemporaryFolder dir;
    writeTextFile( dir / "model.obj",
        "mtllib model.mtl\n"
        "v 0 0 0\n"
        "v 1 0 0\n"
        "v 0 1 0\n"
        "v 0 0 1\n"
        "vt 0 0\n"
        "vt 1 0\n"
        "vt 0 1\n"
        "vt 1 1\n"
        "f 1/1 3/3 2/2\n"
        "f 1/1 2/2 4/4\n"
        "usemtl Textured\n"
        "f 1/1 4/4 3/3\n"
        "f 2/2 3/3 4/4\n" );
    writeTextFile( dir / "model.mtl", "newmtl Textured\nKd 0 0 1\nmap_Kd texture.png\n" );
    const Image image{ .pixels = { Color::red(), Color::green(), Color::blue(), Color::white() }, .resolution = { 2, 2 } };
    ASSERT_TRUE( ImageSave::toAnySupportedFormat( image, dir / "texture.png" ).has_value() );
    const auto texture = ImageLoad::fromAnySupportedFormat( dir / "texture.png" );
    ASSERT_TRUE( texture.has_value() );

    auto res = MeshLoad::loadObjectFromObj( dir / "model.obj" );
    ASSERT_TRUE( res.has_value() );
    EXPECT_EQ( res->warnings, "" );
    ASSERT_EQ( res->objs.size(), 1 );
    auto objMesh = std::dynamic_pointer_cast<ObjectMesh>( res->objs.front() );
    ASSERT_TRUE( objMesh );
    // the faces without a material get the transparent texture and don't change the object color
    const auto& textures = objMesh->getTextures();
    ASSERT_EQ( textures.size(), 2 );
    EXPECT_EQ( textures[TextureId( 0 )].pixels, std::vector<Color>( 4, Color( 0, 0, 0, 0 ) ) );
    EXPECT_EQ( textures[TextureId( 1 )].pixels, texture->pixels );
    EXPECT_EQ( objMesh->getTexturePerFace(), ( TexturePerFace{ TextureId( 0 ), TextureId( 0 ), TextureId( 1 ), TextureId( 1 ) } ) );
    EXPECT_EQ( objMesh->getFrontColor( false ), Color::blue() );

    // MeshLoad::fromObj skips the transparent texture and loads the texture file
    MeshTexture meshTexture;
    auto mesh = MeshLoad::fromObj( dir / "model.obj", { .texture = &meshTexture } );
    ASSERT_TRUE( mesh.has_value() );
    EXPECT_EQ( meshTexture.pixels, texture->pixels );
}

TEST(MRMesh, LoadObjUnusedMaterialName)
{
    // b.mtl is missing and a.mtl has no Mat2, but no face uses Mat2: no material is lost, so nothing is reported
    UniqueTemporaryFolder dir;
    writeTextFile( dir / "a.mtl", "newmtl Mat1\nKd 1 0 0\n" );
    auto replaced = twoTetrahedraObj( "a.mtl b.mtl" );
    replaced.insert( replaced.find( "usemtl Mat1\n" ), "usemtl Mat2\n" );
    const std::string objs[] = {
        replaced, // followed by another usemtl line
        twoTetrahedraObj( "a.mtl b.mtl" ) + "usemtl Mat2\n", // after the last face
    };
    for ( const auto& obj : objs )
    {
        writeTextFile( dir / "model.obj", obj );
        auto res = MeshLoad::loadObjectFromObj( dir / "model.obj" );
        ASSERT_TRUE( res.has_value() );
        EXPECT_EQ( res->warnings, "" );
        ASSERT_EQ( res->objs.size(), 2 );
        EXPECT_EQ( frontColor( res->objs[0] ), Color::red() );
        EXPECT_EQ( frontColor( res->objs[1] ), Color::red() );
    }
}

TEST(MRMesh, LoadObjMaterialPerObject)
{
    if ( !ImageSave::getImageSaver( "*.png" ) || !ImageLoad::getImageLoader( "*.png" ) )
    {
        GTEST_SKIP() << "PNG format is not supported in this build";
    }

    // usemtl of the second object comes right before its faces, as usual: only its own material is used
    UniqueTemporaryFolder dir;
    writeTextFile( dir / "model.obj", twoTetrahedraObj( "model.mtl", "Mat2" ) );
    writeTextFile( dir / "model.mtl", "newmtl Mat1\nKd 0 0 1\nnewmtl Mat2\nKd 1 0 0\nmap_Kd texture.png\n" );
    const Image image{ .pixels = { Color::red(), Color::green(), Color::blue(), Color::white() }, .resolution = { 2, 2 } };
    ASSERT_TRUE( ImageSave::toAnySupportedFormat( image, dir / "texture.png" ).has_value() );

    auto res = MeshLoad::loadObjectFromObj( dir / "model.obj" );
    ASSERT_TRUE( res.has_value() );
    EXPECT_EQ( res->warnings, "" );
    ASSERT_EQ( res->objs.size(), 2 );
    auto objMesh1 = std::dynamic_pointer_cast<ObjectMesh>( res->objs[0] );
    auto objMesh2 = std::dynamic_pointer_cast<ObjectMesh>( res->objs[1] );
    ASSERT_TRUE( objMesh1 && objMesh2 );
    EXPECT_EQ( objMesh1->getFrontColor( false ), Color::blue() );
    EXPECT_TRUE( objMesh1->getTextures().empty() );
    EXPECT_EQ( objMesh2->getFrontColor( false ), Color::red() );
    EXPECT_EQ( objMesh2->getTextures().size(), 1 );
}

TEST(MRMesh, LoadObjUtf8MtlName)
{
    const std::string mtlFile = "\xd0\xbc\xd0\xbe\xd0\xb4\xd0\xb5\xd0\xbb\xd1\x8c.mtl"; // non-ASCII name in UTF-8
    UniqueTemporaryFolder dir;
    writeTextFile( dir / "model.obj", twoTetrahedraObj( mtlFile ) );
    writeTextFile( dir / asU8String( mtlFile ), "newmtl Mat1\nKd 1 0 0\n" );

    auto res = MeshLoad::loadObjectFromObj( dir / "model.obj" );
    ASSERT_TRUE( res.has_value() );
    EXPECT_EQ( res->warnings, "" );
    ASSERT_EQ( res->objs.size(), 2 );
    auto objMesh = std::dynamic_pointer_cast<ObjectMesh>( res->objs.front() );
    ASSERT_TRUE( objMesh );
    EXPECT_EQ( objMesh->getFrontColor( false ), Color::red() );
}

namespace
{

// a closed tetrahedron, whose vertices follow the first `numPrevVerts` vertices of the file
std::string tetrahedronObj( int numPrevVerts )
{
    const auto face = [numPrevVerts] ( int a, int b, int c )
    {
        return "f " + std::to_string( numPrevVerts + a ) + " " + std::to_string( numPrevVerts + b ) + " " + std::to_string( numPrevVerts + c ) + "\n";
    };
    return "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\n" + face( 1, 3, 2 ) + face( 1, 2, 4 ) + face( 1, 4, 3 ) + face( 2, 3, 4 );
}

using NamedFaceCounts = std::vector<std::pair<std::string, int>>;

// the name and the number of faces of each loaded mesh
NamedFaceCounts namedFaceCounts( const std::vector<MeshLoad::NamedMesh>& meshes )
{
    NamedFaceCounts res;
    for ( const auto& m : meshes )
        res.emplace_back( m.name, m.mesh.topology.numValidFaces() );
    return res;
}

} //anonymous namespace

TEST(MRMesh, LoadObjFacesBeforeFirstObject)
{
    // the faces before the first o line form an object without a name
    const std::pair<std::string, NamedFaceCounts> cases[] = {
        { tetrahedronObj( 0 ) + "o A\n" + tetrahedronObj( 4 ) + "o B\n" + tetrahedronObj( 8 ), { { "", 4 }, { "A", 4 }, { "B", 4 } } },
        { tetrahedronObj( 0 ) + "o A\n" + tetrahedronObj( 4 ), { { "", 4 }, { "A", 4 } } }, // also with a single o line
    };
    UniqueTemporaryFolder dir;
    for ( const auto& [obj, expected] : cases )
    {
        writeTextFile( dir / "model.obj", obj );
        auto res = MeshLoad::fromSceneObjFile( dir / "model.obj", false );
        ASSERT_TRUE( res.has_value() ) << res.error();
        EXPECT_EQ( namedFaceCounts( *res ), expected );
    }

    // which gets the name of the file
    writeTextFile( dir / "model.obj", tetrahedronObj( 0 ) + "o A\n" + tetrahedronObj( 4 ) );
    auto res = MeshLoad::loadObjectFromObj( dir / "model.obj" );
    ASSERT_TRUE( res.has_value() );
    ASSERT_EQ( res->objs.size(), 2 );
    EXPECT_EQ( res->objs[0]->name(), "model" );
    EXPECT_EQ( res->objs[1]->name(), "A" );
}

TEST(MRMesh, LoadObjObjectWithoutFaces)
{
    // an object without faces, e.g. with only lines, is skipped wherever it is
    const std::pair<std::string, NamedFaceCounts> cases[] = {
        { "o A\n" + tetrahedronObj( 0 ) + "o Lines\nl 1 2 3 4\no B\n" + tetrahedronObj( 4 ), { { "A", 4 }, { "B", 4 } } },
        { "o A\n" + tetrahedronObj( 0 ) + "o B\n" + tetrahedronObj( 4 ) + "o Lines\nl 1 2 3 4\n", { { "A", 4 }, { "B", 4 } } },
        { "o Lines\nl 1 2 3 4\no A\n" + tetrahedronObj( 0 ), { { "A", 4 } } },
        { "o A\n" + tetrahedronObj( 0 ) + "o Lines\nl 1 2 3 4\n", { { "A", 4 } } },
    };
    UniqueTemporaryFolder dir;
    for ( const auto& [obj, expected] : cases )
    {
        writeTextFile( dir / "model.obj", obj );
        auto res = MeshLoad::fromSceneObjFile( dir / "model.obj", false );
        ASSERT_TRUE( res.has_value() ) << res.error();
        EXPECT_EQ( namedFaceCounts( *res ), expected );
    }
}

TEST(MRMesh, LoadObjConsecutiveObjectNames)
{
    // of consecutive o lines, the last one names the faces after them
    const std::pair<std::string, NamedFaceCounts> cases[] = {
        { "o Empty\no A\n" + tetrahedronObj( 0 ), { { "A", 4 } } },
        { "o Empty\no A\n" + tetrahedronObj( 0 ) + "o Empty\no B\n" + tetrahedronObj( 4 ), { { "A", 4 }, { "B", 4 } } },
    };
    UniqueTemporaryFolder dir;
    for ( const auto& [obj, expected] : cases )
    {
        writeTextFile( dir / "model.obj", obj );
        auto res = MeshLoad::fromSceneObjFile( dir / "model.obj", false );
        ASSERT_TRUE( res.has_value() ) << res.error();
        EXPECT_EQ( namedFaceCounts( *res ), expected );
    }
}

TEST(MRMesh, GcodeSaveLoad)
{
    // exportToolPathToGCode keeps line ends, GcodeLoad strips them
    const GcodeSource src{ "G0 X1 Y2 Z3\n", "G1 X4 F500" };
    const GcodeSource expected{ "G0 X1 Y2 Z3", "G1 X4 F500" };

    std::stringstream ss;
    ASSERT_TRUE( GcodeSave::toAnySupportedFormat( src, ss, "*.gcode" ) );
    EXPECT_EQ( ss.str(), "G0 X1 Y2 Z3\nG1 X4 F500\n" );

    UniqueTemporaryFolder dir;
    ObjectGcode obj;
    obj.setGcodeSource( std::make_shared<GcodeSource>( src ) );
    for ( const char* name : { "path.gcode", "path.NC", "path.txt" } )
    {
        ASSERT_TRUE( ObjectSave::toAnySupportedFormat( obj, dir / name ) );
        auto res = GcodeLoad::fromAnySupportedFormat( dir / name );
        ASSERT_TRUE( res ) << res.error();
        EXPECT_EQ( *res, expected );
    }
}

#ifndef __EMSCRIPTEN__ // material and texture files are not written there
TEST(MRMesh, SaveObjManyTextures)
{
    if ( !ImageSave::getImageSaver( "*.png" ) || !ImageLoad::getImageLoader( "*.png" ) )
    {
        GTEST_SKIP() << "PNG format is not supported in this build";
    }

    // three triangles, the first and the last with the same texture
    const auto mesh = Mesh::fromTriangles(
        { { 0, 0, 0 }, { 1, 0, 0 }, { 1, 1, 0 }, { 0, 1, 0 }, { 2, 0, 0 } },
        { { VertId( 0 ), VertId( 1 ), VertId( 2 ) }, { VertId( 0 ), VertId( 2 ), VertId( 3 ) }, { VertId( 1 ), VertId( 4 ), VertId( 2 ) } } );
    const VertUVCoords uvCoords{ { 0, 0 }, { 1, 0 }, { 1, 1 }, { 0, 1 }, { 0, 0 } };
    Vector<MeshTexture, TextureId> textures( 2 );
    textures[TextureId( 0 )].pixels = { Color::red() };
    textures[TextureId( 0 )].resolution = { 1, 1 };
    textures[TextureId( 1 )].pixels = { Color::blue(), Color::green() };
    textures[TextureId( 1 )].resolution = { 2, 1 };
    const TexturePerFace texturePerFace{ TextureId( 1 ), TextureId( 0 ), TextureId( 1 ) };

    UniqueTemporaryFolder dir;
    SaveSettings settings;
    settings.uvMap = &uvCoords;
    settings.texture = &textures.front();
    settings.textures = &textures;
    settings.texturePerFace = &texturePerFace;
    settings.materialName = "model";
    ASSERT_TRUE( MeshSave::toObj( mesh, dir / "model.obj", settings ).has_value() );

    const auto countUsemtl = [&]( const std::filesystem::path& path )
    {
        std::ifstream obj( path );
        int numUsemtl = 0;
        for ( std::string line; std::getline( obj, line ); )
            if ( line.starts_with( "usemtl " ) )
                ++numUsemtl;
        return numUsemtl;
    };
    // faces are grouped by texture: one usemtl per material
    EXPECT_EQ( countUsemtl( dir / "model.obj" ), 2 );

    auto res = MeshLoad::loadObjectFromObj( dir / "model.obj" );
    ASSERT_TRUE( res.has_value() );
    ASSERT_EQ( res->objs.size(), 1 );
    auto objMesh = std::dynamic_pointer_cast<ObjectMesh>( res->objs.front() );
    ASSERT_TRUE( objMesh );
    const auto& loadedMesh = *objMesh->meshPtr();
    ASSERT_EQ( loadedMesh.topology.numValidFaces(), 3 );

    // faces are reordered, so find each original face by its center and compare the pixels of its texture
    const auto& loadedTextures = objMesh->getTextures();
    const auto& loadedTexturePerFace = objMesh->getTexturePerFace();
    ASSERT_EQ( loadedTextures.size(), 2 );
    ASSERT_EQ( loadedTexturePerFace.size(), 3 );
    for ( FaceId lf{ 0 }; lf < 3; ++lf )
    {
        const auto c = loadedMesh.triCenter( lf );
        FaceId f{ 0 };
        while ( f < 3 && ( mesh.triCenter( f ) - c ).lengthSq() > 1e-6f )
            ++f;
        ASSERT_LT( f, 3 );
        EXPECT_EQ( loadedTextures[loadedTexturePerFace[lf]].pixels, textures[texturePerFace[f]].pixels );
    }

    // without packPrimitives the order of faces is kept, and usemtl is written at each change of texture
    settings.packPrimitives = false;
    ASSERT_TRUE( MeshSave::toObj( mesh, dir / "ordered.obj", settings ).has_value() );
    settings.packPrimitives = true;
    EXPECT_EQ( countUsemtl( dir / "ordered.obj" ), 3 );
    {
        auto ordered = MeshLoad::loadObjectFromObj( dir / "ordered.obj" );
        ASSERT_TRUE( ordered.has_value() );
        ASSERT_EQ( ordered->objs.size(), 1 );
        auto orderedMesh = std::dynamic_pointer_cast<ObjectMesh>( ordered->objs.front() );
        ASSERT_TRUE( orderedMesh );
        ASSERT_EQ( orderedMesh->getTexturePerFace().size(), 3 );
        for ( FaceId f{ 0 }; f < 3; ++f )
        {
            EXPECT_EQ( ( orderedMesh->meshPtr()->triCenter( f ) - mesh.triCenter( f ) ).lengthSq(), 0.0f );
            EXPECT_EQ( orderedMesh->getTextures()[orderedMesh->getTexturePerFace()[f]].pixels, textures[texturePerFace[f]].pixels );
        }
    }

    // one texture is saved as before
    settings.textures = nullptr;
    settings.texturePerFace = nullptr;
    ASSERT_TRUE( MeshSave::toObj( mesh, dir / "single.obj", settings ).has_value() );
    res = MeshLoad::loadObjectFromObj( dir / "single.obj" );
    ASSERT_TRUE( res.has_value() );
    ASSERT_EQ( res->objs.size(), 1 );
    objMesh = std::dynamic_pointer_cast<ObjectMesh>( res->objs.front() );
    ASSERT_TRUE( objMesh );
    EXPECT_EQ( objMesh->getTexture().pixels, textures.front().pixels );

    // the solid color is written in every material
    settings.textures = &textures;
    settings.texturePerFace = &texturePerFace;
    settings.solidColor = Color( 255, 51, 0 );
    ASSERT_TRUE( MeshSave::toObj( mesh, dir / "model.obj", settings ).has_value() );
    std::ifstream mtl( dir / "model.mtl" );
    int numKd = 0;
    for ( std::string line; std::getline( mtl, line ); )
        if ( line.starts_with( "Kd 1 " ) )
            ++numKd;
    EXPECT_EQ( numKd, 2 );
}
#endif

} //namespace MR
