#include "MRObjectCAD.h"
#include "MRMesh/MRBase64.h"
#include "MRMesh/MRBox.h"
#include "MRMesh/MRFittedBSplineSurface.h"
#include "MRMesh/MRMesh.h"
#include "MRMesh/MRObjectFactory.h"
#include "MRMesh/MRStringConvert.h"
#include "MRMesh/MRTimer.h"
#include "MRPch/MRHashMap.h"
#include "MRPch/MRJson.h"
#include "MRPch/MRSuppressWarning.h"
#include <cstring>
#include <fstream>
#include <span>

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
#include <BRepBuilderAPI_Copy.hxx>
#include <BRepBuilderAPI_Transform.hxx>
#include <BRepMesh_IncrementalMesh.hxx>
#include <BRepTools.hxx>
#include <BRep_Builder.hxx>
#include <BRep_Tool.hxx>
#include <Geom_BSplineSurface.hxx>
#include <Standard_Version.hxx>
#include <TopExp.hxx>
#include <TopTools_IndexedMapOfShape.hxx>
#include <TopoDS.hxx>
#include <gp_Cone.hxx>
#include <gp_Cylinder.hxx>
#include <gp_Pln.hxx>
#include <gp_Pnt.hxx>
#include <gp_Sphere.hxx>
#include <gp_Torus.hxx>
#include <gp_Trsf.hxx>
#if OCC_VERSION_HEX >= 0x070600
#include <TopTools_FormatVersion.hxx>
#endif
MR_SUPPRESS_WARNING_POP

namespace MR
{

MR_ADD_CLASS_FACTORY( ObjectCAD )

namespace
{

Vector3d toVector( const gp_XYZ& xyz )
{
    return { xyz.X(), xyz.Y(), xyz.Z() };
}

/// the surface of the face in the coordinates of its triangles, directed and bounded as in fitSmoothSurfaces;
/// nullopt for the surface types that SmoothSurface does not represent exactly
std::optional<SmoothSurface> toSmoothSurface( const TopoDS_Face& face, std::span<const Triangle3f> tris )
{
    const BRepAdaptor_Surface s( face );
    // the coordinates of the vertices along the axis
    const auto axisRange = [tris] ( const gp_Pnt& o, const Vector3d& d )
    {
        MinMaxd res;
        for ( const auto& t : tris )
            for ( const auto& p : t )
                res.include( dot( Vector3d( p ) - toVector( o.XYZ() ), d ) );
        return res;
    };
    switch ( s.GetType() )
    {
    case GeomAbs_Plane:
    {
        auto n = toVector( s.Plane().Axis().Direction().XYZ() );
        Vector3f trisNormal;
        for ( const auto& t : tris )
            trisNormal += cross( t[1] - t[0], t[2] - t[0] );
        if ( dot( n, Vector3d( trisNormal ) ) < 0 )
            n = -n;
        return Plane3d::fromDirAndPt( n, toVector( s.Plane().Location().XYZ() ) );
    }
    case GeomAbs_Cylinder:
    {
        const auto& c = s.Cylinder();
        const auto d = toVector( c.Axis().Direction().XYZ() );
        const auto range = axisRange( c.Location(), d );
        return Cylinder3d( toVector( c.Location().XYZ() ) + range.center() * d, d, c.Radius(), range.size() );
    }
    case GeomAbs_Cone:
    {
        const auto& c = s.Cone();
        auto d = toVector( c.Axis().Direction().XYZ() );
        auto range = axisRange( c.Apex(), d );
        if ( range.center() < 0 )
        {
            d = -d;
            range = { -range.max, -range.min };
        }
        return Cone3d( Line3d( toVector( c.Apex().XYZ() ), d ), std::abs( c.SemiAngle() ), range.max );
    }
    case GeomAbs_Sphere:
        return Sphere3d( toVector( s.Sphere().Location().XYZ() ), s.Sphere().Radius() );
    case GeomAbs_Torus:
        return Torus3d( toVector( s.Torus().Location().XYZ() ), toVector( s.Torus().Axis().Direction().XYZ() ),
            s.Torus().MajorRadius(), s.Torus().MinorRadius() );
    case GeomAbs_BSplineSurface:
    {
        if ( s.IsURational() || s.IsVRational() || s.UDegree() > 7 || s.VDegree() > 7 )
            return {};
        const auto bs = s.BSpline(); // a transformed copy
        bs->SetUNotPeriodic();
        bs->SetVNotPeriodic();
        // the normal cross( du, dv ) is directed as the triangles, which are reversed with the face
        if ( face.Orientation() == TopAbs_REVERSED )
            bs->ExchangeUV();
        auto res = std::make_shared<FittedBSplineSurface>();
        res->surface.degreeU = bs->UDegree();
        res->surface.degreeV = bs->VDegree();
        for ( int i = 1; i <= bs->NbUKnots(); ++i )
            for ( int m = 0; m < bs->UMultiplicity( i ); ++m )
                res->surface.knotsU.push_back( bs->UKnot( i ) );
        for ( int i = 1; i <= bs->NbVKnots(); ++i )
            for ( int m = 0; m < bs->VMultiplicity( i ); ++m )
                res->surface.knotsV.push_back( bs->VKnot( i ) );
        for ( int i = 1; i <= bs->NbUPoles(); ++i )
            for ( int j = 1; j <= bs->NbVPoles(); ++j )
                res->surface.controlPoints.push_back( toVector( bs->Pole( i, j ).XYZ() ) );
        res->buildGrid();
        return res;
    }
    default:
        return {};
    }
}

/// the surface scaled about the origin by given positive factor
SmoothSurface scaled( SmoothSurface s, double k )
{
    std::visit( overloaded{
        [k] ( Plane3d& p ) { p.d *= k; },
        [k] ( Cylinder3d& c )
        {
            c.mainAxis.p *= k;
            c.radius *= k;
            c.length *= k;
        },
        [k] ( Cone3d& c )
        {
            c.axis.p *= k;
            c.height *= k;
        },
        [k] ( Sphere3d& sphere )
        {
            sphere.center *= k;
            sphere.radius *= k;
        },
        [k] ( Torus3d& t )
        {
            t.center *= k;
            t.majorRadius *= k;
            t.minorRadius *= k;
        },
        [k] ( std::shared_ptr<const FittedBSplineSurface>& b )
        {
            // a new surface, since the old one can be shared; its grid is scaled as the surface
            auto res = std::make_shared<FittedBSplineSurface>( *b );
            for ( auto& p : res->surface.controlPoints )
                p *= k;
            for ( auto& p : res->grid )
                p *= k;
            res->maxError *= k;
            b = std::move( res );
        }
    }, s );
    return s;
}

/// the file of the shape next to the mesh file, with another stem not to be taken for the mesh by findPathWithExtension
std::filesystem::path shapePath( std::filesystem::path path )
{
    return path += ".cad.brep";
}

/// saves the elements as bytes in base64, as the attribute vectors in MRSerializer.cpp
template <typename T, typename I>
void serializeVector( const Vector<T, I>& vec, Json::Value& root )
{
    root["Size"] = Json::UInt64( vec.size() );
    root["Data"] = encode64( ( const std::uint8_t* )vec.data(), vec.size() * sizeof( T ) );
}

template <typename T, typename I>
void deserializeVector( const Json::Value& root, Vector<T, I>& vec )
{
    const auto bin = decode64( root["Data"].asString() );
    vec.resize( std::min<size_t>( root["Size"].asUInt64(), bin.size() / sizeof( T ) ) );
    std::memcpy( ( void* )vec.data(), bin.data(), vec.size() * sizeof( T ) );
}

void writeVector3d( const Vector3d& v, Json::Value& root )
{
    root["x"] = v.x;
    root["y"] = v.y;
    root["z"] = v.z;
}

Vector3d readVector3d( const Json::Value& root )
{
    return { root["x"].asDouble(), root["y"].asDouble(), root["z"].asDouble() };
}

void serializeSurface( const SmoothSurface& surface, Json::Value& root )
{
    std::visit( overloaded{
        [&] ( const Plane3d& p )
        {
            root["Type"] = "Plane";
            writeVector3d( p.n, root["Normal"] );
            root["Distance"] = p.d;
        },
        [&] ( const Cylinder3d& c )
        {
            root["Type"] = "Cylinder";
            writeVector3d( c.mainAxis.p, root["Center"] );
            writeVector3d( c.mainAxis.d, root["Direction"] );
            root["Radius"] = c.radius;
            root["Length"] = c.length;
        },
        [&] ( const Cone3d& c )
        {
            root["Type"] = "Cone";
            writeVector3d( c.axis.p, root["Apex"] );
            writeVector3d( c.axis.d, root["Direction"] );
            root["Angle"] = c.angle;
            root["Height"] = c.height;
        },
        [&] ( const Sphere3d& s )
        {
            root["Type"] = "Sphere";
            writeVector3d( s.center, root["Center"] );
            root["Radius"] = s.radius;
        },
        [&] ( const Torus3d& t )
        {
            root["Type"] = "Torus";
            writeVector3d( t.center, root["Center"] );
            writeVector3d( t.axis, root["Direction"] );
            root["MajorRadius"] = t.majorRadius;
            root["MinorRadius"] = t.minorRadius;
        },
        [&] ( const std::shared_ptr<const FittedBSplineSurface>& b )
        {
            root["Type"] = "BSpline";
            root["DegreeU"] = b->surface.degreeU;
            root["DegreeV"] = b->surface.degreeV;
            serializeVector( b->surface.knotsU, root["KnotsU"] );
            serializeVector( b->surface.knotsV, root["KnotsV"] );
            serializeVector( b->surface.controlPoints, root["ControlPoints"] );
            root["MaxError"] = b->maxError;
            root["GridSize"] = b->gridSize;
        }
    }, surface );
}

SmoothSurface deserializeSurface( const Json::Value& root )
{
    const auto type = root["Type"].asString();
    if ( type == "Cylinder" )
        return Cylinder3d( readVector3d( root["Center"] ), readVector3d( root["Direction"] ), root["Radius"].asDouble(), root["Length"].asDouble() );
    if ( type == "Cone" )
        return Cone3d( Line3d( readVector3d( root["Apex"] ), readVector3d( root["Direction"] ) ), root["Angle"].asDouble(), root["Height"].asDouble() );
    if ( type == "Sphere" )
        return Sphere3d( readVector3d( root["Center"] ), root["Radius"].asDouble() );
    if ( type == "Torus" )
        return Torus3d( readVector3d( root["Center"] ), readVector3d( root["Direction"] ), root["MajorRadius"].asDouble(), root["MinorRadius"].asDouble() );
    if ( type == "BSpline" )
    {
        auto b = std::make_shared<FittedBSplineSurface>();
        b->surface.degreeU = root["DegreeU"].asInt();
        b->surface.degreeV = root["DegreeV"].asInt();
        deserializeVector( root["KnotsU"], b->surface.knotsU );
        deserializeVector( root["KnotsV"], b->surface.knotsV );
        deserializeVector( root["ControlPoints"], b->surface.controlPoints );
        b->maxError = root["MaxError"].asDouble();
        if ( b->surface.valid() && root["GridSize"].asInt() >= 2 )
            b->buildGrid( root["GridSize"].asInt() );
        return b;
    }
    // an unknown type gets a plane with zero normal, as a region without faces in fitSmoothSurfaces
    return Plane3d( readVector3d( root["Normal"] ), root["Distance"].asDouble() );
}

} // anonymous namespace

std::shared_ptr<Object> ObjectCAD::clone() const
{
    auto res = std::make_shared<ObjectCAD>( ProtectedStruct{}, *this );
    if ( data_.mesh )
        res->data_.mesh = std::make_shared<Mesh>( *data_.mesh );
    return res;
}

std::shared_ptr<Object> ObjectCAD::shallowClone() const
{
    return std::make_shared<ObjectCAD>( ProtectedStruct{}, *this );
}

void ObjectCAD::setShape( std::shared_ptr<const TopoDS_Shape> shape )
{
    shape_ = std::move( shape );
}

Expected<void> ObjectCAD::setTessellationParams( const CadTessellationParams& params, const ProgressCallback& cb )
{
    return tessellate( params, cb ).transform( [this] ( CadTessellation&& t ) { updateTessellation( std::move( t ) ); } );
}

Expected<CadTessellation> ObjectCAD::tessellate( const CadTessellationParams& params, const ProgressCallback& cb ) const
{
    MR_TIMER;
    if ( !shape_ )
        return unexpected( "No CAD shape" );

    // triangulate a copy, since the triangulation is stored in the faces of the shape
    BRepBuilderAPI_Copy copier;
    copier.Perform( *shape_, true, false );
    const auto shape = copier.Shape();
    IMeshTools_Parameters meshParams;
    meshParams.Angle = params.angularDeflection;
    meshParams.Deflection = params.linearDeflection;
    meshParams.Relative = params.relative;
    meshParams.InParallel = true;
    BRepMesh_IncrementalMesh( shape, meshParams );
    if ( !reportProgress( cb, 0.5f ) )
        return unexpectedOperationCanceled();

    // the copy has the faces of the original shape in the same order, so they have the same indices in the map
    TopTools_IndexedMapOfShape faces;
    TopExp::MapShapes( shape, TopAbs_FACE, faces );
    CadTessellation res{ .params = params };
    res.surfaces.resize( faces.Extent() );
    std::vector<Triangle3f> triples;
    std::vector<CadFaceId> toFit; // the CAD faces whose surfaces are fitted to their triangles
    Face2RegionMap face2region; // the region of the triangles of these faces is their CAD face
    // the smallest linear deflection of these faces: OpenCASCADE gives a face at least half of a relative deflection times the largest side
    // of the box of the face (BRepMesh_Deflection::ComputeDeflection), and the box of its triangles is within it
    double minDeflection = std::numeric_limits<double>::max();
    for ( CadFaceId id( 0 ); id < res.surfaces.endId(); ++id )
    {
        const auto& face = TopoDS::Face( faces( int( id ) + 1 ) );
        TopLoc_Location location;
        const auto& tri = BRep_Tool::Triangulation( face, location );
        if ( tri.IsNull() || tri->NbTriangles() == 0 )
            continue;
        const auto& xf = location.Transformation();
        const auto first = triples.size();
        for ( int i = 1; i <= tri->NbTriangles(); ++i )
        {
            int vs[3];
            tri->Triangle( i ).Get( vs[0], vs[1], vs[2] );
            if ( face.Orientation() == TopAbs_REVERSED )
                std::swap( vs[1], vs[2] );
            Triangle3f t;
            for ( int j = 0; j < 3; ++j )
                t[j] = Vector3f( toVector( tri->Node( vs[j] ).Transformed( xf ).XYZ() ) );
            triples.push_back( t );
        }
        const auto faceTris = std::span( triples ).subspan( first );
        if ( auto surface = toSmoothSurface( face, faceTris ) )
            res.surfaces[id] = std::move( *surface );
        else
        {
            toFit.push_back( id );
            face2region.resize( first );
            face2region.resize( triples.size(), RegionId( int( id ) ) );
            double size = 1;
            if ( params.relative )
            {
                Box3f box;
                for ( const auto& t : faceTris )
                    for ( const auto& p : t )
                        box.include( p );
                const auto d = box.size();
                size = std::max( { d.x, d.y, d.z } ) / 2.;
            }
            minDeflection = std::min( minDeflection, size * params.linearDeflection );
        }
        res.faceMap.resize( triples.size(), id );
    }
    res.mesh = std::make_shared<Mesh>( Mesh::fromPointTriples( triples, true ) );
    if ( !toFit.empty() )
    {
        // B-spline surfaces are fitted to the vertices, which lie on the CAD surfaces, within 3 times the threshold, i.e. the smallest linear deflection
        auto fits = fitSmoothSurfaces( *res.mesh, face2region, { .bsplineThreshold = float( minDeflection / 3 ) }, subprogress( cb, 0.5f, 1.0f ) );
        if ( !fits )
            return unexpected( std::move( fits.error() ) );
        // a face whose triangles are all degenerate can be past the end of the result, and gets a plane with zero normal
        for ( auto id : toFit )
            res.surfaces[id] = getAt( *fits, RegionId( int( id ) ) ).surface;
    }
    if ( !reportProgress( cb, 1.0f ) )
        return unexpectedOperationCanceled();
    return res;
}

CadTessellation ObjectCAD::updateTessellation( CadTessellation tessellation )
{
    std::swap( params_, tessellation.params );
    std::swap( data_.mesh, tessellation.mesh );
    std::swap( faceMap_, tessellation.faceMap );
    std::swap( surfaces_, tessellation.surfaces );
    selectFaces( {} );
    selectEdges( {} );
    setCreases( {} );
    setDirtyFlags( DIRTY_ALL );
    return tessellation;
}

void ObjectCAD::applyScale( float scaleFactor )
{
    // the mesh can be shared with other objects, whose shapes and surfaces are not scaled
    if ( data_.mesh )
        data_.mesh = std::make_shared<Mesh>( *data_.mesh );
    ObjectMeshHolder::applyScale( scaleFactor );
    if ( shape_ )
    {
        gp_Trsf trsf;
        trsf.SetScale( gp_Pnt( 0, 0, 0 ), scaleFactor );
        shape_ = std::make_shared<const TopoDS_Shape>( BRepBuilderAPI_Transform( *shape_, trsf, true ).Shape() );
    }
    if ( !params_.relative )
        params_.linearDeflection *= scaleFactor;
    for ( auto& s : surfaces_ )
        s = scaled( std::move( s ), scaleFactor );
}

std::vector<std::string> ObjectCAD::getInfoLines() const
{
    auto res = ObjectMeshHolder::getInfoLines();
    res.push_back( "CAD faces: " + std::to_string( surfaces_.size() ) );
    return res;
}

size_t ObjectCAD::heapBytes() const
{
    auto res = ObjectMeshHolder::heapBytes() + faceMap_.heapBytes() + surfaces_.heapBytes();
    for ( const auto& s : surfaces_ )
        if ( auto b = std::get_if<std::shared_ptr<const FittedBSplineSurface>>( &s ) )
            res += sizeof( FittedBSplineSurface ) + ( *b )->surface.knotsU.heapBytes() + ( *b )->surface.knotsV.heapBytes()
                + ( *b )->surface.controlPoints.heapBytes() + ( *b )->grid.heapBytes();
    return res;
}

size_t ObjectCAD::getModelHash() const
{
    return phmap::HashState::combine( ObjectMeshHolder::getModelHash(), shape_.get() );
}

bool ObjectCAD::sameModels( const Object& other ) const
{
    const auto otherCad = other.asType<ObjectCAD>();
    return otherCad && shape_ == otherCad->shape_ && ObjectMeshHolder::sameModels( other );
}

void ObjectCAD::swapBase_( Object& other )
{
    if ( auto otherCad = other.asType<ObjectCAD>() )
        std::swap( *this, *otherCad );
    else
        assert( false );
}

void ObjectCAD::serializeFields_( Json::Value& root ) const
{
    ObjectMeshHolder::serializeFields_( root );
    root["AngularDeflection"] = params_.angularDeflection;
    root["LinearDeflection"] = params_.linearDeflection;
    root["RelativeDeflection"] = params_.relative;
    serializeVector( faceMap_, root["CadFaceMap"] );
    auto& surfaces = root["CadSurfaces"];
    for ( const auto& s : surfaces_ )
        serializeSurface( s, surfaces.append( Json::objectValue ) );
    root["Type"].append( ObjectCAD::StaticTypeName() );
}

void ObjectCAD::deserializeFields_( const Json::Value& root )
{
    ObjectMeshHolder::deserializeFields_( root );
    params_.angularDeflection = root.get( "AngularDeflection", params_.angularDeflection ).asDouble();
    params_.linearDeflection = root.get( "LinearDeflection", params_.linearDeflection ).asDouble();
    params_.relative = root.get( "RelativeDeflection", params_.relative ).asBool();
    deserializeVector( root["CadFaceMap"], faceMap_ );
    for ( const auto& s : root["CadSurfaces"] )
        surfaces_.push_back( deserializeSurface( s ) );
}

Expected<void> ObjectCAD::deserializeModel_( const std::filesystem::path& path, ProgressCallback progressCb )
{
    if ( auto res = ObjectMeshHolder::deserializeModel_( path, progressCb ); !res )
        return res;
    std::ifstream in( shapePath( path ), std::ios::binary );
    if ( !in )
        return {}; // saved without the shape
    auto shape = std::make_shared<TopoDS_Shape>();
    BRepTools::Read( *shape, in, BRep_Builder() );
    if ( shape->IsNull() )
        return unexpected( "Cannot read " + utf8string( shapePath( path ) ) );
    shape_ = std::move( shape );
    return {};
}

Expected<std::future<Expected<void>>> ObjectCAD::serializeModel_( const std::filesystem::path& path ) const
{
    if ( shape_ && !ancillary_ )
    {
        std::ofstream out( shapePath( path ), std::ios::binary );
#if OCC_VERSION_HEX >= 0x070600
        // the version that OpenCASCADE 7.5 reads, without triangulations
        BRepTools::Write( *shape_, out, false, false, TopTools_FormatVersion_VERSION_2 );
#else
        BRepTools::Write( *shape_, out );
#endif
        if ( !out )
            return unexpected( "Cannot write " + utf8string( shapePath( path ) ) );
    }
    return ObjectMeshHolder::serializeModel_( path );
}

Expected<void> ObjectCAD::setSharedModel_( const Object& other )
{
    if ( auto res = ObjectMeshHolder::setSharedModel_( other ); !res )
        return res;
    if ( auto otherCad = other.asType<ObjectCAD>() )
        shape_ = otherCad->shape_;
    return {};
}

} // namespace MR
