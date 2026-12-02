#include "MRObjectCAD.h"
#include "MRBase64.h"
#include "MRFittedBSplineSurface.h"
#include "MRMesh.h"
#include "MRObjectFactory.h"
#include "MRPch/MRJson.h"
#include <cstring>

namespace MR
{

MR_ADD_CLASS_FACTORY( ObjectCAD )

namespace
{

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

void ObjectCAD::setCad( std::shared_ptr<Mesh> mesh, Face2CadFaceMap faceMap, Vector<SmoothSurface, CadFaceId> surfaces )
{
    assert( mesh && faceMap.size() == mesh->topology.faceSize() );
    data_.mesh = std::move( mesh );
    faceMap_ = std::move( faceMap );
    surfaces_ = std::move( surfaces );
    setDirtyFlags( DIRTY_ALL );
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
    serializeVector( faceMap_, root["CadFaceMap"] );
    auto& surfaces = root["CadSurfaces"];
    for ( const auto& s : surfaces_ )
        serializeSurface( s, surfaces.append( Json::objectValue ) );
    root["Type"].append( ObjectCAD::StaticTypeName() );
}

void ObjectCAD::deserializeFields_( const Json::Value& root )
{
    ObjectMeshHolder::deserializeFields_( root );
    deserializeVector( root["CadFaceMap"], faceMap_ );
    for ( const auto& s : root["CadSurfaces"] )
        surfaces_.push_back( deserializeSurface( s ) );
}

} // namespace MR
