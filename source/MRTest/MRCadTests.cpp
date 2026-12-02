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
#include <BRepBuilderAPI_MakeFace.hxx>
#include <BRep_Builder.hxx>
#include <Geom_BSplineSurface.hxx>
#include <Precision.hxx>
#include <TColgp_Array2OfPnt.hxx>
#include <TopoDS_Compound.hxx>
#include <gp_Cone.hxx>
#include <gp_Cylinder.hxx>
#include <gp_Pln.hxx>
#include <gp_Sphere.hxx>
#include <gp_Torus.hxx>
MR_SUPPRESS_WARNING_POP

namespace MR
{

namespace
{

/// faces on a plane, cylinder, cone, sphere, torus and B-spline surface, side by side
std::shared_ptr<const TopoDS_Shape> makeShape()
{
    const auto axis = [] ( double x ) { return gp_Ax3( gp_Pnt( x, 0, 0 ), gp_Dir( 0, 0, 1 ) ); };

    TColgp_Array2OfPnt poles( 1, 3, 1, 3 );
    for ( int i = 1; i <= 3; ++i )
        for ( int j = 1; j <= 3; ++j )
            poles( i, j ) = gp_Pnt( 16 + i, j, i == 2 && j == 2 ? 1 : 0 );
    TColStd_Array1OfReal knots( 1, 2 );
    knots( 1 ) = 0;
    knots( 2 ) = 1;
    TColStd_Array1OfInteger mults( 1, 2 );
    mults.Init( 3 );
    Handle( Geom_BSplineSurface ) bspline = new Geom_BSplineSurface( poles, knots, knots, mults, mults, 2, 2 );

    BRep_Builder builder;
    TopoDS_Compound res;
    builder.MakeCompound( res );
    builder.Add( res, BRepBuilderAPI_MakeFace( gp_Pln( axis( 0 ) ), -1, 1, -1, 1 ).Face() );
    builder.Add( res, BRepBuilderAPI_MakeFace( gp_Cylinder( axis( 3 ), 1 ), 0, 2 * PI, 0, 2 ).Face() );
    builder.Add( res, BRepBuilderAPI_MakeFace( gp_Cone( axis( 6 ), 0.3, 1 ), 0, 2 * PI, 0, 1 ).Face() );
    builder.Add( res, BRepBuilderAPI_MakeFace( gp_Sphere( axis( 9 ), 1 ), 0, 2 * PI, -PI / 2, PI / 2 ).Face() );
    builder.Add( res, BRepBuilderAPI_MakeFace( gp_Torus( axis( 13 ), 2, 0.5 ), 0, 2 * PI, 0, 2 * PI ).Face() );
    builder.Add( res, BRepBuilderAPI_MakeFace( bspline, Precision::Confusion() ).Face() );
    return std::make_shared<TopoDS_Shape>( res );
}

using BSpline = std::shared_ptr<const FittedBSplineSurface>;

} // anonymous namespace

// the mesh faces know their CAD faces, whose surfaces are taken from the shape
TEST( MRCad, ObjectCADTessellation )
{
    ObjectCAD obj;
    obj.setShape( makeShape() );
    ASSERT_TRUE( obj.setTessellationParams( { .linearDeflection = 0.01 } ) );
    const auto& surfaces = obj.surfaces();
    ASSERT_EQ( surfaces.size(), 6 );
    EXPECT_TRUE( std::holds_alternative<Plane3d>( surfaces[CadFaceId( 0 )] ) );
    EXPECT_DOUBLE_EQ( std::get<Cylinder3d>( surfaces[CadFaceId( 1 )] ).radius, 1 );
    EXPECT_NEAR( std::get<Cylinder3d>( surfaces[CadFaceId( 1 )] ).length, 2, 1e-6 );
    EXPECT_DOUBLE_EQ( std::get<Cone3d>( surfaces[CadFaceId( 2 )] ).angle, 0.3 );
    EXPECT_DOUBLE_EQ( std::get<Sphere3d>( surfaces[CadFaceId( 3 )] ).radius, 1 );
    EXPECT_DOUBLE_EQ( std::get<Torus3d>( surfaces[CadFaceId( 4 )] ).minorRadius, 0.5 );
    EXPECT_EQ( std::get<BSpline>( surfaces[CadFaceId( 5 )] )->surface.degreeU, 2 );

    const auto& mesh = *obj.meshPtr();
    ASSERT_EQ( obj.faceMap().size(), mesh.topology.faceSize() );
    for ( auto f : mesh.topology.getValidFaces() )
        for ( auto v : mesh.topology.getTriVerts( f ) )
            EXPECT_LT( std::abs( signedDistance( surfaces[obj.faceMap()[f]], Vector3d( mesh.points[v] ) ) ), 1e-4 );
}

// the shape, the tessellation parameters, the CAD faces and their surfaces survive saving and loading a scene
TEST( MRCad, SerializeObjectCAD )
{
    Object root;
    root.setName( "root" );
    auto obj = std::make_shared<ObjectCAD>();
    obj->setName( "cad" );
    obj->setShape( makeShape() );
    ASSERT_TRUE( obj->setTessellationParams( { .linearDeflection = 0.05 } ) );
    root.addChild( obj );

    UniqueTemporaryFolder f;
    auto s = serializeObjectTree( root, f / "cad.mru" );
    ASSERT_TRUE( s.has_value() ) << s.error();
    auto l = loadSceneFromAnySupportedFormat( f / "cad.mru" );
    ASSERT_TRUE( l.has_value() ) << l.error();
    ASSERT_EQ( l->obj->children().size(), 1 );
    auto loaded = l->obj->children()[0]->asType<ObjectCAD>();
    ASSERT_TRUE( loaded && loaded->shape() && loaded->meshPtr() );
    EXPECT_EQ( loaded->tessellationParams().linearDeflection, 0.05 );
    EXPECT_EQ( loaded->faceMap(), obj->faceMap() );
    ASSERT_EQ( loaded->surfaces().size(), obj->surfaces().size() );
    for ( auto i = obj->surfaces().beginId(); i + 1 < obj->surfaces().endId(); ++i )
        EXPECT_TRUE( loaded->surfaces()[i] == obj->surfaces()[i] );
    const auto& bspline = std::get<BSpline>( obj->surfaces().back() )->surface;
    const auto& loadedBSpline = std::get<BSpline>( loaded->surfaces().back() )->surface;
    EXPECT_EQ( loadedBSpline.knotsU, bspline.knotsU );
    EXPECT_EQ( loadedBSpline.knotsV, bspline.knotsV );
    EXPECT_EQ( loadedBSpline.controlPoints, bspline.controlPoints );

    // the restored shape gives the same tessellation
    auto t = loaded->tessellate( loaded->tessellationParams() );
    ASSERT_TRUE( t.has_value() ) << t.error();
    EXPECT_EQ( t->faceMap, obj->faceMap() );
}

} // namespace MR
#endif
