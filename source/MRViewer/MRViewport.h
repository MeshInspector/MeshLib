#pragma once

#include "MRViewerFwd.h"
#include "MRFitData.h"
#include "MRMesh/MRIRenderObject.h"
#include <MRMesh/MRVector3.h>
#include <MRMesh/MRPlane3.h>
#include <MRMesh/MRPointOnObject.h>
#include <MRMesh/MRViewportId.h>
#include <MRMesh/MRQuaternion.h>
#include <MRMesh/MRMatrix4.h>
#include <MRMesh/MRColor.h>
#include <MRMesh/MRBox.h>
#include <MRMesh/MRMeshTexture.h>
#include <MRMesh/MRUniquePtr.h>
#include <MRMesh/MRVector4.h>
#include "MRImGui.h"
#include <memory>
#include <functional>
#include <unordered_map>
#include <optional>
#include <span>
#include <vector>

namespace MR
{

// colors of segment ends
struct SegmEndColors
{
    Vector4f a, b;

    friend bool operator==( const SegmEndColors& a, const SegmEndColors& b ) { return a.a == b.a && a.b == b.b; }
};

// stores points and corresponding colors (sizes of vectors should be the same)
struct ViewportPointsWithColors
{
    std::vector<Vector3f> points;
    std::vector<Vector4f> colors;

    friend bool operator==( const ViewportPointsWithColors& a, const ViewportPointsWithColors& b ) { return a.points == b.points && a.colors == b.colors; }
};

inline ImVec2 position( const ViewportRectangle& rect )
{
    return { rect.min.x, rect.min.y };
}

inline ImVec2 size( const ViewportRectangle& rect )
{
    return { width( rect ), height( rect ) };
}

// Conversion to Vector4 type, where:
// x, y: min.x and min.y
// z, w: width and height
template<typename T>
inline Vector4<T> toVec4( const ViewportRectangle& rect )
{
    return Vector4<T>{T( rect.min.x ), T( rect.min.y ), T( MR::width( rect ) ), T( MR::height( rect ) )};
}

// Viewport is a rectangular area, in which the objects of interest are going to be rendered.
// An application can have a number of viewports each with its own ID.
class Viewport
{
public:
    using ViewportRectangle = MR::ViewportRectangle;

    /// Return the current viewport, or the viewport corresponding to a given unique identifier from ViewerInstance()
    /// \param viewportId unique identifier corresponding to the desired viewport (current viewport if 0)
    MRVIEWER_API static Viewport& get( ViewportId viewportId = {} );

    MRVIEWER_API Viewport();
    MRVIEWER_API ~Viewport();

private: //hide copying from the user to avoid silly mistakes (copies are necessary only inside this project)
    MRVIEWER_API Viewport( const Viewport & );
    MRVIEWER_API Viewport & operator = ( const Viewport & );
public:
    [[nodiscard]] Viewport clone() const { return Viewport( *this ); }
    MRVIEWER_API Viewport( Viewport && ) noexcept;
    MRVIEWER_API Viewport & operator = ( Viewport && ) noexcept;

    // Initialization
    MRVIEWER_API void init();

    // positive pixelXoffset -> offset from the left border
    // negative pixelXoffset -> offset from the right border
    // positive pixelYoffset -> offset from the top border
    // negative pixelYoffset -> offset from the bottom border
    // axisPixSize -> length of each axes arrows in pixels
    // For example: default values -> right bottom corner with 100 offsets for the base point and 80 pixels each axis length
    MRVIEWER_API void setAxesPos( const int pixelXoffset = -100, const int pixelYoffset = -100 );
    MRVIEWER_API void setAxesSize( const int axisPixSize = 80 );

    /// returns position of basis axes in viewport space
    MRVIEWER_API const Vector2f& getAxesPosition() const;
    MRVIEWER_API float getAxesSize() const;

    /// returns projection matrix that is used for basis axes and view controller rendering
    [[deprecated("Use (draw/getBaseRenderParams/getModelRenderParams)OrthoFixedPos functions instead of using this value")]] 
    const Matrix4f& getAxesProjectionMatrix() const { return axesProjMat_; }

    // Shutdown
    MRVIEWER_API void shut();

    // ------------------- Drawing functions

    // Clear the frame buffers
    MRVIEWER_API void clearFramebuffers();

    /// Immediate draw of given object tree
    MRVIEWER_API void recursiveDraw( const Object& obj,
        DepthFunction depthFunc = DepthFunction::Default, const AffineXf3f& rootXf = {}, RenderModelPassMask renderType = RenderModelPassMask::All,
        const TransparencyMode& transparentMode = {}, int* numDraws = nullptr ) const;

    /// Immediate draw of given object with transformation to world taken from object's scene
    /// Returns true if something was drawn.
    MRVIEWER_API bool draw( const VisualObject& obj,
        DepthFunction depthFunc = DepthFunction::Default, RenderModelPassMask pass = RenderModelPassMask::All, const TransparencyMode& transparentMode = {} ) const;

    /// Immediate draw of given object with given transformation to world
    /// Returns true if something was drawn.
    MRVIEWER_API bool draw( const VisualObject& obj, const AffineXf3f& xf,
        DepthFunction depthFunc = DepthFunction::Default, RenderModelPassMask pass = RenderModelPassMask::All, const TransparencyMode& transparentMode = {} ) const;

    /// Immediate draw of given object with given transformation to world and given projection matrix
    /// Returns true if something was drawn.
    MRVIEWER_API bool draw( const VisualObject& obj, const AffineXf3f& xf, const Matrix4f & projM,
        DepthFunction depthFunc = DepthFunction::Default, RenderModelPassMask pass = RenderModelPassMask::All, const TransparencyMode& transparentMode = {} ) const;

    /// Immediate draw of given object with given transformation to world, orthographic proj matrix and rotation component of view matrix
    /// Returns true if something was drawn.
    MRVIEWER_API bool drawOrthoFixedPos( const VisualObject& obj, const AffineXf3f& xf,
        DepthFunction depthFunc = DepthFunction::Default, RenderModelPassMask pass = RenderModelPassMask::All, const TransparencyMode& transparentMode = {} ) const;

    /// Rendering parameters for immediate drawing of lines and points
    struct LinePointImmediateRenderParams : BaseRenderParams
    {
        float width{1.0f};
        bool depthTest{ true };
    };

    /// Draw lines immediately
    MRVIEWER_API void drawLines( const std::vector<LineSegm3f>& lines, const std::vector<SegmEndColors>& colors, const LinePointImmediateRenderParams & params );
    void drawLines( const std::vector<LineSegm3f>& lines, const std::vector<SegmEndColors>& colors, float width = 1, bool depthTest = true )
        { drawLines( lines, colors, { getBaseRenderParams(), width, depthTest } ); }

    /// Draw points immediately
    MRVIEWER_API void drawPoints( std::span<const Vector3f> points, std::span<const Vector4f> colors, const LinePointImmediateRenderParams & params );
    void drawPoints( std::span<const Vector3f> points, std::span<const Vector4f> colors, float width = 1, bool depthTest = true )
        { drawPoints( points, colors, { getBaseRenderParams(), width, depthTest } ); }

    struct TriCornerColors
    {
        Vector4f a, b, c;
    };

    /// Draw triangles immediately (flat shaded)
    MRVIEWER_API void drawTris( const std::vector<Triangle3f>& tris, const std::vector<TriCornerColors>& colors, const ModelRenderParams& params, bool depthTest = true );
    MRVIEWER_API void drawTris( const std::vector<Triangle3f>& tris, const std::vector<TriCornerColors>& colors, const Matrix4f& modelM = {}, bool depthTest = true );

    /// Prepares base rendering parameters for this viewport
    [[nodiscard]] BaseRenderParams getBaseRenderParams() const { return getBaseRenderParams( projM_ ); }

    /// Prepares base rendering parameters for this viewport with custom projection matrix
    [[nodiscard]] BaseRenderParams getBaseRenderParams( const Matrix4f & projM ) const
        { return { viewM_, projM, id, toVec4<int>( viewportRect_ ) }; }

    /// Prepares base rendering parameters for this viewport with orthographic proj matrix and rotation component of view matrix
    [[nodiscard]] BaseRenderParams getBaseRenderParamsOrthoFixedPos() const
        { return { axesViewMat_, axesProjMat_, id, toVec4<int>( viewportRect_ ) }; }

    /// Prepares rendering parameters to draw a model with given transformation in this viewport
    [[nodiscard]] ModelRenderParams getModelRenderParams(
         const Matrix4f & modelM, ///< model to world transformation, this matrix will be referenced in the result
         Matrix4f * normM, ///< if not null, this matrix of normals transformation will be computed and referenced in the result
         DepthFunction depthFunc = DepthFunction::Default,
         RenderModelPassMask pass = RenderModelPassMask::All,
         const TransparencyMode& transparentMode = {} ///< determines how to draw transparent objects
    ) const
    { return getModelRenderParams( modelM, getBaseRenderParams(projM_), normM, depthFunc, pass, transparentMode ); }

    /// Prepares rendering parameters to draw a model with orthographic proj matrix and rotation component of view matrix
    [[nodiscard]] ModelRenderParams getModelRenderParamsOrthoFixedPos(
         const Matrix4f & modelM, ///< model to world transformation, this matrix will be referenced in the result
         Matrix4f * normM, ///< if not null, this matrix of normals transformation will be computed and referenced in the result
         DepthFunction depthFunc = DepthFunction::Default,
         RenderModelPassMask pass = RenderModelPassMask::All,
         const TransparencyMode& transparentMode = {} ///< determines how to draw transparent objects
    ) const
    { return getModelRenderParams( modelM, getBaseRenderParamsOrthoFixedPos(), normM, depthFunc, pass, transparentMode ); }

    /// Prepares rendering parameters to draw a model with given transformation in this viewport with custom BaseRenderParams
    [[nodiscard]] MRVIEWER_API ModelRenderParams getModelRenderParams( const Matrix4f & modelM, const BaseRenderParams& baseParams,
         Matrix4f * normM, ///< if not null, this matrix of normals transformation will be computed and referenced in the result
         DepthFunction depthFunc = DepthFunction::Default,
         RenderModelPassMask pass = RenderModelPassMask::All,
         const TransparencyMode& transparentMode = {} ///< determines how to draw transparent objects
    ) const;

    // Predicate to additionally filter objects that should be treated as pickable.
    using PickRenderObjectPredicate = std::function<bool ( const VisualObject*, ViewportMask )>;
    // Point picking parameters.
    struct PickRenderObjectParams
    {
        // If specified, this is the target screen point. Otherwise use the mouse pos in viewport coordinates.
        std::optional<Vector2f> point;

        // Predicate to additionally filter objects that should be treated as pickable.
        PickRenderObjectPredicate predicate;

        // Radius (in pixels) of a picking area.
        // <0 defaults to `getViewerInstance().glPickRadius`.
        int pickRadius = -1;
        // Usually, from several objects that fall into the peak, the closest one along the ray is selected. However,
        // if exactPickFirst = true, then the object in which the pick exactly fell (for example, a point in point cloud)
        // will be returned as the result, even if there are others within the radius, including closer objects.
        bool exactPickFirst = true;

        // if not nullptr it can override render params for picker
        const BaseRenderParams* baseRenderParams{ nullptr };

        // This will always return `{}`. We need the functions because `= {}`
        //   can't be used directly inside default arguments in the same class.
        // You don't have to use this function.
        static PickRenderObjectParams defaults()
        {
            return {};
        }
    };
    // This function allows to pick point in scene by GL with given parameters.
    // This overload uses all objects in the scene (possibly filtered by a predicate).
    MRVIEWER_API ObjAndPick pickRenderObject( const PickRenderObjectParams& params = PickRenderObjectParams::defaults() ) const;
    // This overload uses objects from the list (possibly filtered by a predicate).
    MRVIEWER_API ObjAndPick pickRenderObject( std::span<VisualObject* const> objects, const PickRenderObjectParams& params = PickRenderObjectParams::defaults() ) const;
    // This overload uses const objects from the list (possibly filtered by a predicate). Sadly need a different name to avoid over resolution issues.
    MRVIEWER_API ConstObjAndPick pickRenderObjectConst( std::span<const VisualObject* const> objects, const PickRenderObjectParams& params = PickRenderObjectParams::defaults() ) const;

    // This function allows to pick point in scene by GL
    // use default pick radius
    // comfortable usage:
    //     auto [obj,pick] = pick_render_object();
    // pick all visible and pickable objects
    // picks objects from current mouse pose by default
    // [[deprecated("Use `pickRenderObject()`")]] // Should eventually deprecate this?
    MRVIEWER_API ObjAndPick pick_render_object() const;
    [[deprecated("Use `pickRenderObject()`")]]
    MRVIEWER_API ObjAndPick pick_render_object( uint16_t pickRadius ) const;
    // This function allows to pick point in scene by GL
    // use default pick radius
    // comfortable usage:
    //     auto [obj,pick] = pick_render_object( objects );
    // pick objects from input
    [[deprecated("Use `pickRenderObject( objects } )`")]] // NOTE! If your list is hardcoded, use `.objects = std::array{ a, b, c }`.
    MRVIEWER_API ObjAndPick pick_render_object( const std::vector<VisualObject*>& objects ) const;
    // This function allows to pick point in scene by GL with a given peak radius.
    // usually, from several objects that fall into the peak, the closest one along the ray is selected.However
    // if exactPickFirst = true, then the object in which the pick exactly fell( for example, a point in point cloud )
    // will be returned as the result, even if there are others within the radius, including closer objects.
    [[deprecated("Use `pickRenderObject( ... )`")]]
    MRVIEWER_API ObjAndPick pick_render_object( const std::vector<VisualObject*>& objects, uint16_t pickRadius, bool exactPickFirst = true ) const;
    // This function allows to pick point in scene by GL with default pick radius, but with specified exactPickFirst parameter (see description upper).
    [[deprecated("Use `pickRenderObject( { .exactPickFirst = ... } )`")]]
    MRVIEWER_API ObjAndPick pick_render_object( bool exactPickFirst ) const;
    // This function allows to pick point in scene by GL
    // comfortable usage:
    //     auto [obj,pick] = pick_render_object( objects );
    // pick all visible and pickable objects
    // picks objects from custom viewport point
    [[deprecated("Use `pickRenderObject( { .point = ... } )`")]]
    MRVIEWER_API ObjAndPick pick_render_object( const Vector2f& viewportPoint ) const;
    // This function allows to pick point in scene by GL
    // comfortable usage:
    //     auto [obj,pick] = pick_render_object( objects );
    // picks objects from custom viewport point
    [[deprecated("Use `multiPickObjects( objects, { .point = ... } )`")]]
    MRVIEWER_API ObjAndPick pick_render_object( const std::vector<VisualObject*>& objects, const Vector2f& viewportPoint ) const;

    // This function allows to pick several custom viewport space points by GL
    // returns vector of pairs [obj,pick]
    // To hardcode the list of `objects`, use `{{ a, b, c }}`.
    MRVIEWER_API std::vector<ObjAndPick> multiPickObjects( std::span<VisualObject* const> objects, const std::vector<Vector2f>& viewportPoints, const BaseRenderParams* overrideRenderParams = nullptr ) const;

    // This function finds all visible objects in given rect (max excluded) in viewport space,
    // maxRenderResolutionSide - this parameter limits render resolution to improve performance
    //                           if it is too small, little objects can be lost
    // viewport space: X [0,viewport_width], Y [0,viewport_height] - (0,0) is upper left of viewport
    MRVIEWER_API std::vector<std::shared_ptr<VisualObject>> findObjectsInRect( const Box2i& rect,
                                                                               int maxRenderResolutionSide = 512 ) const;

    // This functions finds all visible faces in given includePixBs in viewport space,
    // maxRenderResolutionSide - this parameter limits render resolution to improve performance
    //                           if it is too small, little faces can be lost
    // viewport space: X [0,viewport_width], Y [0,viewport_height] - (0,0) is upper left of viewport
    MRVIEWER_API std::unordered_map<std::shared_ptr<ObjectMesh>, FaceBitSet> findVisibleFaces( const BitSet& includePixBs,
        int maxRenderResolutionSide = 512 ) const;

    /// finds all triangles of a mesh that having normals oriented toward the camera in this viewport
    [[nodiscard]] MRVIEWER_API FaceBitSet findCameraLookingFaces( const Mesh& mesh, const AffineXf3f& meshToWorld ) const;


    // This function allows to pick point in scene by GL
    // comfortable usage:
    //     const auto [obj,pick] = pick_render_object();
    // pick all visible and pickable objects
    // picks objects from current mouse pose by default
    [[deprecated("Use `pickRenderObject()`.")]]
    MRVIEWER_API ConstObjAndPick const_pick_render_object() const;
    // This function allows to pick point in scene by GL
    // comfortable usage:
    //      const auto [obj,pick] = pick_render_object( objects );
    // pick objects from input
    [[deprecated("Use `pickRenderObject( objects )`.")]]
    MRVIEWER_API ConstObjAndPick const_pick_render_object( const std::vector<const VisualObject*>& objects ) const;
    // This function allows to pick several custom viewport space points by GL
    // returns vector of pairs [obj,pick]
    MRVIEWER_API std::vector<ConstObjAndPick> constMultiPickObjects( const std::vector<const VisualObject*>& objects, const std::vector<Vector2f>& viewportPoints ) const;

    // multiplies view-matrix on given transformation from the _right_;
    // so if you at the same time multiplies model transformation from the _left_ on xf.inverse()
    // and call transformView( xf ), then the user will see exactly the same picture
    MRVIEWER_API void transformView( const AffineXf3f & xf );

    /// returns true if the viewport has to be redrawn; it stays true while the camera is animated
    bool getRedrawFlag() const { return needRedraw_ || cameraAnimation_; }
    void resetRedrawFlag() { needRedraw_ = false; }

    // Unique identifier
    ViewportId id{ 1};

    struct Parameters
    {
        Color backgroundColor = Color( Vector3f{0.3f, 0.3f, 0.5f} );
        Vector3f lightPosition{0.0f, 0.3f, 0.0f};// x y z - position, w - factor

        Quaternionf cameraTrackballAngle;
        Vector3f cameraTranslation;
        float cameraZoom{1.0f};
        float cameraViewAngle{45.0f};
        float cameraDnear{1.0f};
        float cameraDfar{100.0f};

        bool depthTest{true};
        bool orthographic{true};

        enum class GlobalBasisScaleMode
        {
            Auto, // uses current scene size
            Fixed // uses global basis object internal size (one can change it with globalBasisAxes->setXf( AffineXf3f::linear( Matrix3f::scale( size ) ) ) )
        } globalBasisScaleMode{ GlobalBasisScaleMode::Auto };

        // Caches the two-norm between the min/max point of the bounding box
        float objectScale{1.0f};

        Color borderColor;

        std::string label;

        Plane3f clippingPlane{Vector3f::plusX(), 0.0f};

        enum class RotationCenterMode
        {
            Static, // scene is always rotated around its center or another manually set point
            DynamicStatic, // scene is rotated around picked point on object, or around center, if miss pick
            Dynamic, // scene is rotated around picked point on object, or around last rotation pivot, if miss pick
            DynamicNearest // scene is rotated around picked point on object, or around visible point closest to the cursor on screen, if miss pick,
                           // or around last rotation pivot, if nothing is visible
        } rotationMode{ RotationCenterMode::DynamicNearest };

        // in Static RotationMode, this world space point is used as rotation pivot
        // if it is not set, scene box center is used instead
        std::optional<Vector3f> staticRotationPivot;

        // if it is true, while rotation is enabled camera can be moved along forward axis
        // in order to keep constant distance to scene center
        bool compensateRotation{ true };

        // this flag allows viewport to be selected by user
        bool selectable{true};

        friend bool operator==( const Viewport::Parameters& a, const Viewport::Parameters& b ) = default;
    };

    /// texture drawn over the background color and below the scene
    struct BackgroundTexture
    {
        MeshTexture texture; ///< image (its first row is the bottom one) with its filter and wrap types; WrapType::Clamp draws nothing outside the image
        Vector2f startPos; ///< position of the image's upper-left corner in viewport space, in framebuffer pixels: (0,0) is upper left of viewport, Y goes down
        Vector2f scaling{ 1.f, 1.f }; ///< size of one image pixel in framebuffer pixels

        /// how the image size follows the viewport size; all modes except None ignore startPos and scaling
        enum class StretchMode
        {
            None, ///< placed by startPos and scaling
            Stretch, ///< covers the viewport exactly, the aspect ratio is not kept
            Fit, ///< the whole image is visible in the viewport center, the aspect ratio is kept
            Fill ///< covers the viewport, centered and cropped, the aspect ratio is kept
        } stretchMode = StretchMode::None;
    };

    /// starts (true) or stops (false) rotation; the calls nest, so with two input devices
    /// rotating at once (e.g. mouse and touchpad) it ends only when the last of them stops
    MRVIEWER_API void setRotation( bool state );

    // Note, Y is up for this box.
    MRVIEWER_API const ViewportRectangle& getViewportRect() const;

    // Finds length between near pixels on zNear plane. Only good in the orthographic projection.
    MRVIEWER_API float getPixelSize() const;

    // Finds the pixel scale at a specific world point. This works in both perspective and orthographic projection.
    // The UI scale is NOT baked into this. You have to multiply by the scale manually if you need that.
    MRVIEWER_API float getPixelSizeAtPoint( const Vector3f& worldPoint ) const;

    // Sets position and size of viewport:
    // rect is given as OpenGL coordinates: (0,0) is lower left corner
    MRVIEWER_API void setViewportRect( const ViewportRectangle& rect );

private:
    // Save the OpenGL transformation matrices used for the previous rendering pass
    Matrix4f viewM_;
    Matrix4f projM_;

    // objects are drawn and points are projected relative to localOrigin_, the point the camera looks at, because float matrices
    // with large translations round every point (near 3e6 to a multiple of 0.25): viewM_( p ) == localViewM_( p - localOrigin_ );
    // it is stored because params_.cameraTranslation can be changed before the next setupView()
    Vector3f localOrigin_;
    Matrix4f localViewM_;

public:
    /// returns orthonormal matrix with translation
    [[nodiscard]] MRVIEWER_API AffineXf3f getUnscaledViewXf() const;

    /// converts directly from the view matrix
    [[nodiscard]] AffineXf3f getViewXf() const { return AffineXf3f( viewM_ ); }

    /// returns unit vector in world space corresponding to up-direction in camera space
    [[nodiscard]] Vector3f getUpDirection() const { return Vector3f( viewM_.y.x, viewM_.y.y, viewM_.y.z ).normalized(); } // assume that viewM is orthogonal and inverse=transpose

    /// returns unit vector in world space corresponding to right-direction in camera space
    [[nodiscard]] Vector3f getRightDirection() const { return Vector3f( viewM_.x.x, viewM_.x.y, viewM_.x.z ).normalized(); } // assume that viewM is orthogonal and inverse=transpose

    /// returns unit vector in world space corresponding to direction toward camera in camera space
    [[nodiscard]] Vector3f getBackwardDirection() const { return Vector3f( viewM_.z.x, viewM_.z.y, viewM_.z.z ).normalized(); } // assume that viewM is orthogonal and inverse=transpose

    // returns the line from Dnear to Dfar planes for the current pixel
    // viewport space: X [0,viewport_width], Y [0,viewport_height] - (0,0) is upper left of viewport
    // Z [0.f,1.f] - 0.f is Dnear, 1.f is Dfar
    MRVIEWER_API Line3f unprojectPixelRay( const Vector2f& viewportPoint ) const;

    // convert point(s) to camera space by applying view matrix
    MRVIEWER_API Vector3f worldToCameraSpace( const Vector3f& p ) const;
    MRVIEWER_API std::vector<Vector3f> worldToCameraSpace( const std::vector<Vector3f>& p ) const;

    // projects point(s) to clip space. (rather, to normalized device coordinates, as it includes perspective division)
    // clip space: XYZ [-1.f, 1.f], X axis from left(-1.f) to right(1.f), Y axis from bottom(-1.f) to top(1.f),
    // Z axis from Dnear(-1.f) to Dfar(1.f)
    MRVIEWER_API Vector3f projectToClipSpace( const Vector3f& worldPoint ) const;
    MRVIEWER_API std::vector<Vector3f> projectToClipSpace( const std::vector<Vector3f>& worldPoints ) const;
    MRVIEWER_API Vector3f unprojectFromClipSpace( const Vector3f& clipPoint ) const;
    MRVIEWER_API std::vector<Vector3f> unprojectFromClipSpace( const std::vector<Vector3f>& clipPoints ) const;

    // project point and convert coordinates to viewport space
    // viewport space: X [0,viewport_width], Y [0,viewport_height] - (0,0) is upper left of viewport
    // Z [0.f,1.f] - 0.f is Dnear, 1.f is Dfar
    MRVIEWER_API Vector3f projectToViewportSpace( const Vector3f& worldPoint ) const;
    MRVIEWER_API std::vector<Vector3f> projectToViewportSpace( const std::vector<Vector3f>& worldPoints ) const;
    // unproject coordinates from viewport space
    // viewport space: X [0,viewport_width], Y [0,viewport_height] - (0,0) is upper left of viewport
    // Z [0.f,1.f] - 0.f is Dnear, 1.f is Dfar
    MRVIEWER_API Vector3f unprojectFromViewportSpace( const Vector3f& viewportPoint ) const;
    MRVIEWER_API std::vector<Vector3f> unprojectFromViewportSpace( const std::vector<Vector3f>& viewportPoints ) const;

    // Far from world origin (e.g. in georeferenced data) points in world space are rounded (near 3e6 to a multiple of 0.25).
    // To project the points of an object precisely, convert them not in world space but in local space:
    // it is world space shifted to have the point the camera looked at during last setupView() in the origin

    /// given transformation from object space to world space, returns the transformation from object space to local space
    [[nodiscard]] AffineXf3f getLocalXf( const AffineXf3f& objectToWorldXf ) const { return { objectToWorldXf.A, objectToWorldXf.b - localOrigin_ }; }
    /// same as getCameraPoint(), but in local space
    [[nodiscard]] MRVIEWER_API Vector3f getLocalCameraPoint() const;
    /// returns the clipping plane in local space
    [[nodiscard]] Plane3f getLocalClippingPlane() const // computed in double not to move the plane when localOrigin_ changes
        { return { params_.clippingPlane.n, float( -Plane3d( params_.clippingPlane ).distance( Vector3d( localOrigin_ ) ) ) }; }
    /// same as projectToClipSpace, but for the point in local space
    [[nodiscard]] MRVIEWER_API Vector3f projectLocalToClipSpace( const Vector3f& localPoint ) const;
    /// same as projectToViewportSpace, but for the point in local space
    [[nodiscard]] MRVIEWER_API Vector3f projectLocalToViewportSpace( const Vector3f& localPoint ) const;

    // conversations between clip space and viewport space
    // clip space: XYZ [-1.f, 1.f], X axis from left(-1.f) to right(1.f), Y axis from bottom(-1.f) to top(1.f),
    // Z axis from Dnear(-1.f) to Dfar(1.f)
    // viewport space: X [0,viewport_width], Y [0,viewport_height] - (0,0) is upper left of viewport
    // Z [0.f,1.f] - 0.f is Dnear, 1.f is Dfar
    MRVIEWER_API Vector3f clipSpaceToViewportSpace( const Vector3f& p ) const;
    MRVIEWER_API std::vector<Vector3f> clipSpaceToViewportSpace( const std::vector<Vector3f>& p ) const;
    MRVIEWER_API Vector3f viewportSpaceToClipSpace( const Vector3f& p ) const;
    MRVIEWER_API std::vector<Vector3f> viewportSpaceToClipSpace( const std::vector<Vector3f>& p ) const;

    // updates view and projection matrices due to camera parameters (called each frame)
    MRVIEWER_API void setupView();
    // draws viewport primitives:
    //   lines: if depth test is on
    //   points: if depth test is on
    //   rotation center
    //   global basis
    void preDraw();
    // draws viewport primitives:
    //   lines: if depth test is off
    //   points: if depth test is off
    //   viewport border
    //   overlay basis
    void postDraw() const;

    // fit camera to the scene box (note: scene box does not include ancillary objects)
    // fill = 1.0 parameter means that scene will be approximately 0.5 of screen
    // snapView - to snap camera angle to closest canonical quaternion
    MRVIEWER_API void fitData( float fill = 1.0f, bool snapView = true );

    // set scene box by given one and fit camera to it
    // fill = 1.0 parameter means that box diagonal will be approximately 0.5 of the viewport
    // snapView - to snap camera angle to closest canonical quaternion
    MRVIEWER_API void fitBox( const Box3f& newSceneBox, float fill = 1.0f, bool snapView = true );

    /// returns the parameters that fitData would set if this viewport had given camera parameters, this viewport is not changed;
    /// only the orientation (cameraTrackballAngle) and the projection settings of camera matter,
    /// the translation, zoom, view angle and object scale are computed (the same for other calc...Parameters functions);
    /// the fitted camera looks at the center of the fitted box, so -cameraTranslation of the result is the rotation pivot that the fit sets,
    /// unless staticRotationPivot is set or there is nothing to fit;
    /// if there is nothing to fit (empty scene or selection), camera is returned unchanged except the snapped orientation
    [[nodiscard]] MRVIEWER_API Parameters calcFitDataParameters( const Parameters& camera, float fill = 1.0f, bool snapView = true ) const;

    /// returns the parameters that fitBox would set if this viewport had given camera parameters, see calcFitDataParameters
    [[nodiscard]] MRVIEWER_API Parameters calcFitBoxParameters( const Parameters& camera, const Box3f& box, float fill = 1.0f, bool snapView = true ) const;

    using FitMode = MR::FitMode;
    using BaseFitParams = MR::BaseFitParams;
    using FitDataParams = MR::FitDataParams;
    using FitBoxParams = MR::FitBoxParams;

    // fit view and proj matrices to match the screen size with given box
    MRVIEWER_API void preciseFitBoxToScreenBorder( const FitBoxParams& params );
    // fit view and proj matrices to match the screen size with given objects
    MRVIEWER_API void preciseFitDataToScreenBorder( const FitDataParams& params = {} );

    /// returns the parameters that preciseFitBoxToScreenBorder would set if this viewport had given camera parameters, see calcFitDataParameters;
    /// sceneBox - optional output: the box that the fit would store as the scene box (see getSceneBox)
    [[nodiscard]] MRVIEWER_API Parameters calcPreciseFitBoxParameters( const Parameters& camera, const FitBoxParams& params, Box3f* sceneBox = nullptr ) const;

    /// returns the parameters that preciseFitDataToScreenBorder would set if this viewport had given camera parameters, see calcFitDataParameters;
    /// sceneBox - optional output: the box that the fit would store as the scene box (see getSceneBox)
    [[nodiscard]] MRVIEWER_API Parameters calcPreciseFitDataParameters( const Parameters& camera, const FitDataParams& params = {}, Box3f* sceneBox = nullptr ) const;

    // returns viewport width/height ratio
    MRVIEWER_API float getRatio() const;

    // returns true if all models are fully projected inside the viewport rectangle
    MRVIEWER_API bool allModelsInsideViewportRectangle() const;

    MRVIEWER_API const Box3f& getSceneBox() const;

    const Parameters& getParameters() const { return params_; }

    // returns camera world location for the current view
    MRVIEWER_API Vector3f getCameraPoint() const;
    // sets camera world location for the current view
    MRVIEWER_API void setCameraPoint( const Vector3f& cameraWorldPos );

    MRVIEWER_API void setCameraTrackballAngle( const Quaternionf& rot );

    MRVIEWER_API void setCameraTranslation( const Vector3f& translation );

    MRVIEWER_API void setCameraViewAngle( float newViewAngle );

    MRVIEWER_API void setCameraZoom( float zoom );

    MRVIEWER_API void setOrthographic( bool orthographic );

    MRVIEWER_API void setBackgroundColor( const Color& color );

    /// sets the texture drawn over the background color, std::nullopt removes it
    MRVIEWER_API void setBackgroundTexture( std::optional<BackgroundTexture> texture );
    [[nodiscard]] const std::optional<BackgroundTexture>& getBackgroundTexture() const { return backgroundTexture_; }

    MRVIEWER_API void setClippingPlane( const Plane3f& plane );

    MRVIEWER_API void setLabel( std::string s );

    void setSelectable( bool on ) { params_.selectable = on; }

    MRVIEWER_API void showAxes( bool on );
    MRVIEWER_API void showClippingPlane( bool on );
    MRVIEWER_API void showRotationCenter( bool on );
    MRVIEWER_API void showGlobalBasis( bool on );
    MRVIEWER_API void rotationCenterMode( Parameters::RotationCenterMode mode );

    MRVIEWER_API void setParameters( const Viewport::Parameters& params );

    /// smoothly changes the camera from the current parameters to the target ones during given time:
    /// rotation, translation, zoom and view angle are interpolated, other parameters are set at once;
    /// it starts and stops smoothly; a call during an animation keeps the current rotation speed toward the new target
    /// (so a turn back starts from rest);
    /// any other change of these camera parameters during the animation stops it;
    /// seconds <= 0 sets all target parameters at once;
    /// the rotation pivot moves at once to the center of the target view (-target.cameraTranslation)
    /// or to target.staticRotationPivot, as the fit functions set it, unless a rotation is in progress;
    /// sceneBox - if valid (e.g. from calcPreciseFit...Parameters), it becomes the scene box at once (see getSceneBox),
    /// as after the fit, so with the parameters and the box of a calc...Parameters function this applies that fit smoothly
    /// onEnd - if given, called once in the main thread when the animation has finished or was stopped (also by the next call of this function),
    /// or before this function returns if there is nothing to animate; not called if the viewport is destroyed before that
    MRVIEWER_API void animateCamera( const Parameters& target, float seconds, const Box3f& sceneBox = {}, std::function<void()> onEnd = {} );

    /// returns the target parameters of the camera animation in progress, or nullptr if the camera is not animated;
    /// the pointer is valid only until the next setupView (next frame) or animateCamera call, do not keep it
    [[nodiscard]] const Parameters* getCameraAnimationTarget() const { return cameraAnimation_ ? &cameraAnimation_->target : nullptr; }

    // Set camera look direction and up direction (they should be perpendicular)
    // this function changes camera position and do not change camera spot (0,0,0) by default
    // to change camera position use setCameraTranslation after this function
    MRVIEWER_API void cameraLookAlong( const Vector3f& dir, const Vector3f& up );

    // Rotates camera around axis +direction applied to axis point
    // note: this can make camera clip objects (as far as distance to scene center is not fixed)
    MRVIEWER_API void cameraRotateAround( const Line3f& axis, float angle );

    /// returns current rotation pivot in world space, which should appear static on a screen during rotation by the user
    Vector3f getRotationPivot() const { return rotationPivot_; }

    /// sets world point to be used as rotation pivot in static mode
    /// this should appear static on a screen during rotation by the user
    /// if nullopt - scene box center is used
    /// please note that this point should be set *before rotation starts*
    MRVIEWER_API void resetStaticRotationPivot( const std::optional<Vector3f>& pivot = std::nullopt );
private:
    /// sets current rotation pivot in world space, which should appear static on a screen during rotation by the user
    /// caller of this function should respect `params_.rotationMode` and `params_.staticRotationPivot`;
    /// the pivot is drawn during rotation, so its change requires redraw
    void setRotationPivot_( const Vector3f& point ) { needRedraw_ |= rotationPivot_ != point; rotationPivot_ = point; }
    /// finds world point of pickable objects visible in the viewport, which is the closest to the mouse cursor in viewport space
    std::optional<Vector3f> findVisiblePointClosestToMouse_() const;
    // computes viewM_, localViewM_ and localOrigin_ from current camera parameters
    void setupViewMatrix_();

    // initializes proj matrix based on camera angle and viewport rectangle size
    void setupProjMatrix_();
    // initializes view and proj matrix for static view objects (like corner axes)
    void setupAxesViewProjMatrix_();

    // use this matrix to convert 3d point relative to localOrigin_ to clip point
    // clip space: XYZ [-1.f, 1.f], X axis from left(-1.f) to right(1.f), X axis from bottom(-1.f) to top(1.f),
    // Z axis from Dnear(-1.f) to Dfar(1.f)
    Matrix4f getLocalViewportMatrix_() const { return projM_ * localViewM_; }
    Matrix4f getLocalViewportInversedMatrix_() const;

    // same as getBaseRenderParams, but for drawing relative to localOrigin_
    BaseRenderParams getLocalBaseRenderParams_( const Matrix4f& projM ) const
        { return { localViewM_, projM, id, toVec4<int>( viewportRect_ ) }; }
    // converts the point from viewport space to the space of the object with given transformation to world space
    Vector3f unprojectToObjectSpace_( const Vector3f& viewportPoint, const AffineXf3f& objectToWorldXf ) const;

    ViewportRectangle viewportRect_;

    UniquePtr<ViewportGL> viewportGL_; // not copied with the viewport, see init()

    bool previewLinesDepthTest_ = false;
    bool previewPointsDepthTest_ = false;

    void draw_border() const;
    void draw_rotation_center() const;
    void draw_clipping_plane() const;
    void drawGlobalBasis() const;

    // init basis axis in the corner
    void initBaseAxes();
    // Drawing basis axes and view controller cube in the corner
    void drawAxesAndViewController() const;

    // This matrix should be used for a static objects
    // For example, basis axes in the corner
    Matrix4f axesViewMat_;
    Matrix4f axesProjMat_;
    Vector2f basisAxesPos_;
    float basisAxesSize_;

    // basis axis params
    int pixelXoffset_{ -100 };
    int pixelYoffset_{ -128 };
    int axisPixSize_{ 70 };

    // returns world bounding box of scene objects visible in this viewport, see sceneBox_
    [[nodiscard]] Box3f calcSceneBox_() const;
    void updateSceneBox_() { sceneBox_ = calcSceneBox_(); }
    void rotateView_();

    enum class Space
    {
        World,              // (x, y, z) in world space
        CameraOrthographic, // (x, y, z) in camera space
        CameraPerspective   // (x/z, y/z, z), where (x, y, z) in camera space
    };

    /**
     * @brief finds the bounding box of given visible objects in given space
     * @param selectedPrimitives use only selected primitives of objects in calculation
     */
    Box3f calcBox_( const std::vector<std::shared_ptr<VisualObject>>& objs, Space space, const AffineXf3f& viewXf, bool selectedPrimitives = false ) const;

    /**
     * @brief find minimum FOV angle allows to keep box given by getBoxFn visible inside the screen with given camera parameters
     * The box is either in CameraOrthographic or CameraPerspective, depending on params.orthographic
     * @returns true if all models are inside the projection volume
     */
    std::pair<float, bool> getZoomFOVtoScreen_( const Parameters& params, const std::function<Box3f()>& getBoxFn ) const;
    // returns camera parameters, which fit given ones to match the screen size with boxes returned by getBoxFn
    // getBoxFn( space, viewXf, globalBasis ) - box in given space, viewXf - world to camera space transformation
    // getBoxFn/globalBasis - if true then getBoxFn should return box of global basis object (separately, not to interfere with actual scene size)
    Parameters preciseFitToScreenBorder_( Parameters params, const std::function<Box3f( Space space, const AffineXf3f& viewXf, bool globalBasis )>& getBoxFn,
        const BaseFitParams& fitParams, Box3f* sceneBox ) const;
    // sets the result of calcPreciseFit...Parameters together with the scene box and the rotation pivot
    void applyPreciseFit_( const Parameters& params, const Box3f& sceneBox );

    int rotationDepth_{ 0 }; // rotation is in progress while it is positive, see setRotation
    Vector3f rotationPivot_;
    Vector3f static_point_;
    Vector2f static_viewport_point;
    float distToSceneCenter_;

    bool needRedraw_{false};

    // world bounding box of scene objects visible in this viewport
    Box3f sceneBox_;

    Parameters params_;

    // makes the next step of the camera animation, if any
    void updateCameraAnimation_();

    struct CameraAnimation
    {
        Parameters start, target;
        Parameters current; // animated fields as the last step set them, to detect camera changes by somebody else
        double startTime = 0; // seconds of a steady clock
        double stepTime = 0; // when the last step set the camera
        float seconds = 0;
        float startSpeed = 0; // speed at the start in units of this animation: 0 for a smooth start, > 0 to continue a rotation
        std::function<void()> onEnd;
    };
    // stops the animation and calls its onEnd
    void endCameraAnimation_();
    std::optional<CameraAnimation> cameraAnimation_;

    std::optional<BackgroundTexture> backgroundTexture_;
    bool backgroundTextureChanged_{ false }; // the image has to be uploaded to GL
};

} //namespace MR
