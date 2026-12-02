#pragma once

#include "MRCadFwd.h"
#include "MRMesh/MRObjectMeshHolder.h"
#include "MRMesh/MRMeshSmoothSurfaces.h"

namespace MR
{

/// parameters of the tessellation of CAD faces
struct CadTessellationParams
{
    /// maximum angle between the normals of the surface and of its triangles, in radians
    double angularDeflection = 0.1;
    /// maximum distance between the surface and its triangles
    double linearDeflection = 0.5;
    /// whether the linear deflection is relative to the size of edges
    bool relative = false;
};

/// the triangles of the faces of a CAD model
struct CadTessellation
{
    CadTessellationParams params;
    std::shared_ptr<Mesh> mesh;
    /// the CAD face of every mesh face
    Face2CadFaceMap faceMap;
    /// the surface of every CAD face
    Vector<SmoothSurface, CadFaceId> surfaces;
};

/// object of a CAD model: keeps its boundary representation and the tessellation of its faces as the mesh,
/// with the CAD face of every mesh face and the surface of every CAD face
/// \ingroup DataModelGroup
class MRCAD_CLASS ObjectCAD : public ObjectMeshHolder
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

    MRCAD_API virtual std::shared_ptr<Object> clone() const override;
    MRCAD_API virtual std::shared_ptr<Object> shallowClone() const override;

    /// sets the boundary representation of the model (OpenCASCADE shape); call setTessellationParams to tessellate it
    MRCAD_API void setShape( std::shared_ptr<const TopoDS_Shape> shape );
    [[nodiscard]] const std::shared_ptr<const TopoDS_Shape>& shape() const { return shape_; }

    /// tessellates the shape with given parameters and sets the result
    MRCAD_API Expected<void> setTessellationParams( const CadTessellationParams& params, const ProgressCallback& cb = {} );
    [[nodiscard]] const CadTessellationParams& tessellationParams() const { return params_; }

    /// tessellates the shape with given parameters without changing this object, so it can run in another thread
    [[nodiscard]] MRCAD_API Expected<CadTessellation> tessellate( const CadTessellationParams& params, const ProgressCallback& cb = {} ) const;

    /// sets given tessellation, and returns the previous one
    MRCAD_API CadTessellation updateTessellation( CadTessellation tessellation );

    /// the CAD face of every mesh face
    [[nodiscard]] const Face2CadFaceMap& faceMap() const { return faceMap_; }

    /// the surface of every CAD face
    [[nodiscard]] const Vector<SmoothSurface, CadFaceId>& surfaces() const { return surfaces_; }

    MRCAD_API virtual std::vector<std::string> getInfoLines() const override;

    /// returns the amount of memory this object occupies on heap
    [[nodiscard]] MRCAD_API virtual size_t heapBytes() const override;

protected:
    ObjectCAD( const ObjectCAD& other ) = default;

    /// swaps this object with other
    MRCAD_API virtual void swapBase_( Object& other ) override;

    MRCAD_API virtual void serializeFields_( Json::Value& root ) const override;

    MRCAD_API void deserializeFields_( const Json::Value& root ) override;

    MRCAD_API Expected<void> deserializeModel_( const std::filesystem::path& path, ProgressCallback progressCb = {} ) override;

    MRCAD_API virtual Expected<std::future<Expected<void>>> serializeModel_( const std::filesystem::path& path ) const override;

private:
    std::shared_ptr<const TopoDS_Shape> shape_;
    CadTessellationParams params_;
    Face2CadFaceMap faceMap_;
    Vector<SmoothSurface, CadFaceId> surfaces_;
};

} // namespace MR
