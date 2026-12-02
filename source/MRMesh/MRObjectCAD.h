#pragma once

#include "MRObjectMeshHolder.h"
#include "MRMeshSmoothSurfaces.h"

namespace MR
{

/// mesh object of a CAD model: the mesh tessellates the faces of the model,
/// every mesh face knows its CAD face, and every CAD face has its surface
/// \ingroup DataModelGroup
class MRMESH_CLASS ObjectCAD : public ObjectMeshHolder
{
public:
    ObjectCAD() = default;
    ObjectCAD( ObjectCAD&& ) noexcept = default;
    ObjectCAD& operator = ( ObjectCAD&& ) noexcept = default;
    virtual ~ObjectCAD() = default;

    /// \note this ctor is public only for std::make_shared used inside clone()
    ObjectCAD( ProtectedStruct, const ObjectCAD& obj ) : ObjectCAD( obj ) {}

    constexpr static const char* StaticTypeName() noexcept { return "ObjectCAD"; }
    virtual const char* typeName() const override { return StaticTypeName(); }

    constexpr static const char* StaticClassName() noexcept { return _t( "CAD Model" ); }
    virtual std::string className() const override { return StaticClassName(); }

    constexpr static const char* StaticClassNameInPlural() noexcept { return _t( "CAD Models" ); }
    virtual std::string classNameInPlural() const override { return StaticClassNameInPlural(); }

    MRMESH_API virtual std::shared_ptr<Object> clone() const override;
    MRMESH_API virtual std::shared_ptr<Object> shallowClone() const override;

    /// sets the mesh, the CAD face of every mesh face (one element per face id of the mesh), and the surface of every CAD face
    MRMESH_API void setCad( std::shared_ptr<Mesh> mesh, Face2CadFaceMap faceMap, Vector<SmoothSurface, CadFaceId> surfaces );

    /// the CAD face of every mesh face
    [[nodiscard]] const Face2CadFaceMap& faceMap() const { return faceMap_; }

    /// the surface of every CAD face
    [[nodiscard]] const Vector<SmoothSurface, CadFaceId>& surfaces() const { return surfaces_; }

    MRMESH_API virtual std::vector<std::string> getInfoLines() const override;

    /// returns the amount of memory this object occupies on heap
    [[nodiscard]] MRMESH_API virtual size_t heapBytes() const override;

protected:
    ObjectCAD( const ObjectCAD& other ) = default;

    /// swaps this object with other
    MRMESH_API virtual void swapBase_( Object& other ) override;

    MRMESH_API virtual void serializeFields_( Json::Value& root ) const override;

    MRMESH_API void deserializeFields_( const Json::Value& root ) override;

private:
    Face2CadFaceMap faceMap_;
    Vector<SmoothSurface, CadFaceId> surfaces_;
};

} // namespace MR
