#ifndef MESHLIB_NO_CAD
#include "MRCad/MRObjectCAD.h"
#include "MRMesh/MRConstants.h"
#include "MRMesh/MRFittedBSplineSurface.h"
#include "MRMesh/MRMesh.h"
#include "MRMesh/MRObjectLoad.h"
#include "MRMesh/MRObjectSave.h"
#include "MRMesh/MRUniqueTemporaryFolder.h"
#include "MRPch/MRSuppressWarning.h"
#include <gtest/gtest.h>
#include <algorithm>

MR_SUPPRESS_WARNING_PUSH
MR_SUPPRESS_WARNING( "-Wdeprecated-declarations", 4996 )
MR_SUPPRESS_WARNING( "-Wpedantic", 4996 )
#ifdef __clang__
#pragma clang diagnostic ignored "-Wdeprecated-copy-with-user-provided-dtor"
#endif
#if !defined( __GNUC__ ) || defined( __clang__ ) || __GNUC__ >= 11
MR_SUPPRESS_WARNING( "-Wdeprecated-enum-enum-conversion", 5054 )
#endif
#ifdef _MSC_VER
#pragma warning( disable: 4266 ) // no override available for virtual member function from base '...'; function is hidden
#pragma warning( disable: 5220 ) // a non-static data member with a volatile qualified type no longer implies that compiler generated copy/move constructors and copy/move assignment operators are not trivial
#if _MSC_VER >= 1937 // Visual Studio 2022 version 17.7
#pragma warning( disable: 5267 ) // definition of implicit copy constructor is deprecated because it has a user-provided destructor
#endif
#endif
#include <BRepAdaptor_Surface.hxx>
#include <BRepBndLib.hxx>
#include <BRepBuilderAPI_MakeFace.hxx>
#include <BRep_Builder.hxx>
#include <Bnd_Box.hxx>
#include <Geom_BSplineSurface.hxx>
#include <Precision.hxx>
#include <TColStd_Array2OfReal.hxx>
#include <TColgp_Array2OfPnt.hxx>
#include <TopExp.hxx>
#include <TopLoc_Location.hxx>
#include <TopTools_IndexedMapOfShape.hxx>
#include <TopoDS.hxx>
#include <TopoDS_Compound.hxx>
#include <gp_Ax1.hxx>
#include <gp_Cone.hxx>
#include <gp_Cylinder.hxx>
#include <gp_Pln.hxx>
#include <gp_Sphere.hxx>
#include <gp_Torus.hxx>
#include <gp_Trsf.hxx>
#include <gp_Vec.hxx>
MR_SUPPRESS_WARNING_POP

namespace MR
{

namespace
{

/// CAD faces 0-6: faces on a plane, cylinder, cone, sphere, torus, B-spline surface and rational B-spline surface (fitted) side by side;
/// 7-9: moved copies of the plane, cylinder and B-spline faces; 10-12: their moved reversed copies; and the plane face again, which is the same CAD face;
/// 13: a closed face on a B-spline surface periodic in u
std::shared_ptr<const TopoDS_Shape> makeShape()
{
    const auto axis = [] ( double x ) { return gp_Ax3( gp_Pnt( x, 0, 0 ), gp_Dir( 0, 0, 1 ) ); };

    TColgp_Array2OfPnt poles( 1, 3, 1, 3 ), rationalPoles( 1, 3, 1, 3 );
    TColStd_Array2OfReal weights( 1, 3, 1, 3 );
    for ( int i = 1; i <= 3; ++i )
        for ( int j = 1; j <= 3; ++j )
        {
            const double z = i == 2 && j == 2 ? 1 : 0;
            poles( i, j ) = gp_Pnt( 16 + i, j, z );
            rationalPoles( i, j ) = gp_Pnt( 20 + i, j, z );
            weights( i, j ) = 1 + 3 * z;
        }
    TColStd_Array1OfReal knots( 1, 2 );
    knots( 1 ) = 0;
    knots( 2 ) = 1;
    TColStd_Array1OfInteger mults( 1, 2 );
    mults.Init( 3 );
    Handle( Geom_BSplineSurface ) bspline = new Geom_BSplineSurface( poles, knots, knots, mults, mults, 2, 2 );
    Handle( Geom_BSplineSurface ) rational = new Geom_BSplineSurface( rationalPoles, weights, knots, knots, mults, mults, 2, 2 );

    const TopoDS_Face plane = BRepBuilderAPI_MakeFace( gp_Pln( axis( 0 ) ), -1, 1, -1, 1 ).Face();
    const TopoDS_Face cylinder = BRepBuilderAPI_MakeFace( gp_Cylinder( axis( 3 ), 1 ), 0, 2 * PI, 0, 2 ).Face();
    const TopoDS_Face bsplineFace = BRepBuilderAPI_MakeFace( bspline, Precision::Confusion() ).Face();
    BRep_Builder builder;
    TopoDS_Compound res;
    builder.MakeCompound( res );
    builder.Add( res, plane );
    builder.Add( res, cylinder );
    builder.Add( res, BRepBuilderAPI_MakeFace( gp_Cone( axis( 6 ), 0.3, 1 ), 0, 2 * PI, 0, 1 ).Face() );
    builder.Add( res, BRepBuilderAPI_MakeFace( gp_Sphere( axis( 9 ), 1 ), 0, 2 * PI, -PI / 2, PI / 2 ).Face() );
    builder.Add( res, BRepBuilderAPI_MakeFace( gp_Torus( axis( 13 ), 2, 0.5 ), 0, 2 * PI, 0, 2 * PI ).Face() );
    builder.Add( res, bsplineFace );
    builder.Add( res, BRepBuilderAPI_MakeFace( rational, Precision::Confusion() ).Face() );

    // rotations about the x-axis keep the faces in their places along it
    const auto location = [] ( double angle, double y )
    {
        gp_Trsf xf;
        xf.SetRotation( gp_Ax1( gp_Pnt( 0, 0, 0 ), gp_Dir( 1, 0, 0 ) ), angle );
        xf.SetTranslationPart( gp_Vec( 0, y, 0 ) );
        return TopLoc_Location( xf );
    };
    for ( const auto& face : { plane, cylinder, bsplineFace } )
        builder.Add( res, face.Moved( location( 0.5, 10 ) ) );
    for ( const auto& face : { plane, cylinder, bsplineFace } )
        builder.Add( res, face.Moved( location( 2.5, -10 ) ).Reversed() );
    builder.Add( res, plane );

    // a tube along the z-axis, periodic in u around it
    TColgp_Array2OfPnt tubePoles( 1, 8, 1, 3 );
    TColStd_Array1OfReal tubeKnots( 1, 9 );
    TColStd_Array1OfInteger tubeMults( 1, 9 );
    tubeMults.Init( 1 );
    for ( int i = 1; i <= 9; ++i )
        tubeKnots( i ) = i;
    for ( int i = 1; i <= 8; ++i )
        for ( int j = 1; j <= 3; ++j )
            tubePoles( i, j ) = gp_Pnt( 26 + 0.5 * std::cos( PI / 4 * i ), 0.5 * std::sin( PI / 4 * i ), 0.5 * j );
    Handle( Geom_BSplineSurface ) tube = new Geom_BSplineSurface( tubePoles, tubeKnots, knots, tubeMults, mults, 3, 2, true );
    builder.Add( res, BRepBuilderAPI_MakeFace( tube, Precision::Confusion() ).Face() );
    return std::make_shared<TopoDS_Shape>( res );
}

using BSpline = std::shared_ptr<const FittedBSplineSurface>;

} // anonymous namespace

// the mesh faces know their CAD faces, numbered as in TopExp::MapShapes, whose surfaces are taken from the shape or fitted to the triangles
TEST( MRCad, ObjectCADTessellation )
{
    ObjectCAD obj;
    obj.setShape( makeShape() );
    const double linearDeflection = 0.01;
    ASSERT_TRUE( obj.setTessellationParams( { .angularDeflection = 0.3, .linearDeflection = linearDeflection } ) );
    const auto& surfaces = obj.surfaces();
    ASSERT_EQ( surfaces.size(), 14 ); // the plane face added twice is one CAD face
    EXPECT_TRUE( std::holds_alternative<Plane3d>( surfaces[CadFaceId( 0 )] ) );
    EXPECT_DOUBLE_EQ( std::get<Cylinder3d>( surfaces[CadFaceId( 1 )] ).radius, 1 );
    EXPECT_NEAR( std::get<Cylinder3d>( surfaces[CadFaceId( 1 )] ).length, 2, 1e-6 );
    EXPECT_DOUBLE_EQ( std::get<Cone3d>( surfaces[CadFaceId( 2 )] ).angle, 0.3 );
    EXPECT_DOUBLE_EQ( std::get<Sphere3d>( surfaces[CadFaceId( 3 )] ).radius, 1 );
    EXPECT_DOUBLE_EQ( std::get<Torus3d>( surfaces[CadFaceId( 4 )] ).minorRadius, 0.5 );
    EXPECT_EQ( std::get<BSpline>( surfaces[CadFaceId( 5 )] )->surface.degreeU, 2 );
    const CadFaceId fitted( 6 );
    EXPECT_TRUE( std::holds_alternative<BSpline>( surfaces[fitted] ) );

    // the surface types and the bounding boxes of the faces of the shape in the order of TopExp::MapShapes
    TopTools_IndexedMapOfShape faces;
    TopExp::MapShapes( *obj.shape(), TopAbs_FACE, faces );
    ASSERT_EQ( faces.Extent(), int( surfaces.size() ) );
    Vector<Bnd_Box, CadFaceId> boxes( surfaces.size() );
    for ( auto id = surfaces.beginId(); id < surfaces.endId(); ++id )
    {
        const auto& face = TopoDS::Face( faces( int( id ) + 1 ) );
        // the analytic types are in the same order in GeomAbs_SurfaceType and SmoothSurface, followed by B-spline surface
        EXPECT_EQ( surfaces[id].index(), std::min( size_t( BRepAdaptor_Surface( face ).GetType() ), size_t( 5 ) ) );
        BRepBndLib::Add( face, boxes[id] );
        boxes[id].Enlarge( 1e-3 );
    }

    const auto& mesh = *obj.meshPtr();
    ASSERT_EQ( obj.faceMap().size(), mesh.topology.faceSize() );
    for ( auto f : mesh.topology.getValidFaces() )
    {
        const auto id = obj.faceMap()[f];
        const auto& s = surfaces[id];
        // the vertices are on the surfaces, and the fitted one is within the linear deflection
        for ( auto v : mesh.topology.getTriVerts( f ) )
        {
            const Vector3d p( mesh.points[v] );
            EXPECT_LT( std::abs( signedDistance( s, p ) ), id == fitted ? linearDeflection : 1e-4 );
            EXPECT_FALSE( boxes[id].IsOut( gp_Pnt( p.x, p.y, p.z ) ) );
        }
        // planes and B-spline surfaces are directed as the triangles
        if ( std::holds_alternative<Plane3d>( s ) || std::holds_alternative<BSpline>( s ) )
        {
            EXPECT_GT( dot( surfaceNormal( s, Vector3d( mesh.triCenter( f ) ) ), Vector3d( mesh.normal( f ) ) ), 0.5 );
        }
    }
    // the plane face added twice has its triangles once, as when it is tessellated alone
    ObjectCAD plane;
    plane.setShape( std::make_shared<TopoDS_Shape>( faces( 1 ) ) );
    ASSERT_TRUE( plane.setTessellationParams( obj.tessellationParams() ) );
    EXPECT_EQ( std::count( obj.faceMap().begin(), obj.faceMap().end(), CadFaceId( 0 ) ), plane.meshPtr()->topology.numValidFaces() );
}

// with relative deflection, the face on rational B-spline surface gets a B-spline surface within the deflection of the face in OpenCASCADE,
// which for this face alone is half of the relative one times the largest side of its box
TEST( MRCad, ObjectCADRelativeDeflection )
{
    TopTools_IndexedMapOfShape faces;
    TopExp::MapShapes( *makeShape(), TopAbs_FACE, faces );
    const auto& face = faces( 7 ); // CAD face 6
    ObjectCAD obj;
    obj.setShape( std::make_shared<TopoDS_Shape>( face ) );
    const double linearDeflection = 0.01;
    ASSERT_TRUE( obj.setTessellationParams( { .angularDeflection = 0.3, .linearDeflection = linearDeflection, .relative = true } ) );
    const auto& surface = obj.surfaces()[CadFaceId( 0 )];
    ASSERT_TRUE( std::holds_alternative<BSpline>( surface ) );

    Bnd_Box box;
    BRepBndLib::Add( face, box, false );
    double x0, y0, z0, x1, y1, z1;
    box.Get( x0, y0, z0, x1, y1, z1 );
    const double deflection = 0.5 * linearDeflection * std::max( { x1 - x0, y1 - y0, z1 - z0 } );
    const auto& mesh = *obj.meshPtr();
    for ( auto v : mesh.topology.getValidVerts() )
        EXPECT_LT( std::abs( signedDistance( surface, Vector3d( mesh.points[v] ) ) ), deflection );
}

// the shape, the tessellation parameters, the CAD faces and their surfaces survive saving and loading a scene, also with a shared model
TEST( MRCad, SerializeObjectCAD )
{
    Object root;
    root.setName( "root" );
    auto obj = std::make_shared<ObjectCAD>();
    obj->setName( "cad" );
    obj->setShape( makeShape() );
    ASSERT_TRUE( obj->setTessellationParams( { .angularDeflection = 0.3, .linearDeflection = 0.05 } ) );
    root.addChild( obj );
    root.addChild( obj->shallowClone() );

    UniqueTemporaryFolder f;
    auto s = serializeObjectTree( root, f / "cad.mru" );
    ASSERT_TRUE( s.has_value() ) << s.error();
    auto l = loadSceneFromAnySupportedFormat( f / "cad.mru" );
    ASSERT_TRUE( l.has_value() ) << l.error();
    ASSERT_EQ( l->obj->children().size(), 2 );
    auto loaded = l->obj->children()[0]->asType<ObjectCAD>();
    ASSERT_TRUE( loaded && loaded->shape() && loaded->meshPtr() );
    auto loadedClone = l->obj->children()[1]->asType<ObjectCAD>();
    ASSERT_TRUE( loadedClone && loadedClone->meshPtr() == loaded->meshPtr() );
    EXPECT_EQ( loadedClone->shape(), loaded->shape() );

    EXPECT_EQ( loaded->tessellationParams().linearDeflection, 0.05 );
    EXPECT_EQ( loaded->faceMap(), obj->faceMap() );
    ASSERT_EQ( loaded->surfaces().size(), obj->surfaces().size() );
    for ( auto i = obj->surfaces().beginId(); i < obj->surfaces().endId(); ++i )
    {
        const auto& surface = obj->surfaces()[i];
        const auto& loadedSurface = loaded->surfaces()[i];
        const auto bspline = std::get_if<BSpline>( &surface );
        if ( !bspline )
        {
            EXPECT_TRUE( loadedSurface == surface );
            continue;
        }
        const auto loadedBSpline = std::get_if<BSpline>( &loadedSurface );
        ASSERT_TRUE( loadedBSpline );
        EXPECT_EQ( ( *loadedBSpline )->surface.degreeU, ( *bspline )->surface.degreeU );
        EXPECT_EQ( ( *loadedBSpline )->surface.degreeV, ( *bspline )->surface.degreeV );
        EXPECT_EQ( ( *loadedBSpline )->surface.knotsU, ( *bspline )->surface.knotsU );
        EXPECT_EQ( ( *loadedBSpline )->surface.knotsV, ( *bspline )->surface.knotsV );
        EXPECT_EQ( ( *loadedBSpline )->surface.controlPoints, ( *bspline )->surface.controlPoints );
    }

    // the restored shape has the same CAD faces on the same surface types; .brep keeps 15 digits, so its triangles may differ slightly
    auto t = loaded->tessellate( loaded->tessellationParams() );
    ASSERT_TRUE( t.has_value() ) << t.error();
    ASSERT_EQ( t->surfaces.size(), obj->surfaces().size() );
    for ( auto id = obj->surfaces().beginId(); id < obj->surfaces().endId(); ++id )
        EXPECT_EQ( t->surfaces[id].index(), obj->surfaces()[id].index() );
}

// the shape and the surfaces are scaled with the mesh
TEST( MRCad, ObjectCADScale )
{
    ObjectCAD obj;
    obj.setShape( makeShape() );
    ASSERT_TRUE( obj.setTessellationParams( { .angularDeflection = 0.3, .linearDeflection = 0.05 } ) );
    const auto box = obj.meshPtr()->computeBoundingBox();
    const auto surfaces = obj.surfaces();
    const auto clone = std::dynamic_pointer_cast<ObjectCAD>( obj.shallowClone() );
    obj.applyScale( 2 );
    EXPECT_EQ( obj.tessellationParams().linearDeflection, 0.1 );
    // the mesh shared with the clone, whose shape and surfaces are not scaled, stays as is
    EXPECT_EQ( clone->meshPtr()->computeBoundingBox(), box );

    // the vertices keep their distances to the surfaces, scaled
    const auto& mesh = *obj.meshPtr();
    for ( auto f : mesh.topology.getValidFaces() )
    {
        const auto id = obj.faceMap()[f];
        for ( auto v : mesh.topology.getTriVerts( f ) )
        {
            const Vector3d p( mesh.points[v] );
            EXPECT_NEAR( signedDistance( obj.surfaces()[id], p ), 2 * signedDistance( surfaces[id], p / 2.0 ), 1e-9 );
        }
    }

    // the scaled shape gives the scaled mesh with the same CAD faces
    ASSERT_TRUE( obj.setTessellationParams( obj.tessellationParams() ) );
    const auto scaledBox = obj.meshPtr()->computeBoundingBox();
    const auto tolerance = float( obj.tessellationParams().linearDeflection );
    EXPECT_LT( ( scaledBox.min - 2.f * box.min ).length(), tolerance );
    EXPECT_LT( ( scaledBox.max - 2.f * box.max ).length(), tolerance );
    ASSERT_EQ( obj.surfaces().size(), surfaces.size() );
    for ( auto id = surfaces.beginId(); id < surfaces.endId(); ++id )
        EXPECT_EQ( obj.surfaces()[id].index(), surfaces[id].index() );
}

} // namespace MR
#endif
