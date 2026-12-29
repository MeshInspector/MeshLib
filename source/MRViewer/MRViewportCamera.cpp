#include "MRMesh/MRAtan2.h"
#include "MRMesh/MRFeatureObject.h"
#include "MRMesh/MRMeasurementObject.h"
#include "MRViewport.h"
#include "MRViewer.h"
#include <MRMesh/MRMesh.h>
#include "MRMesh/MRObjectsAccess.h"
#include "MRMesh/MRBitSetParallelFor.h"
#include "MRMesh/MRVisualObject.h"
#include "MRMesh/MRObjectMesh.h"
#include "MRMesh/MRObjectLinesHolder.h"
#include "MRSymbolMesh/MRObjectLabel.h"
#include "MRObjectImGuiLabel.h"
#include "MRMesh/MRObjectPoints.h"
#include "MRMesh/MRLine3.h"
#include "MRMesh/MRRegionBoundary.h"
#include "MRMesh/MRSceneRoot.h"
#include "MRMesh/MRPointCloud.h"
#include "MRMesh/MRPolyline.h"
#include "MRPch/MRTBB.h"
#include "MRViewportGlobalBasis.h"
#include <chrono>

#ifndef MRVIEWER_NO_VOXELS
#include "MRVoxels/MRObjectVoxels.h"
#endif

namespace MR
{

namespace
{

constexpr Vector3f cameraEye{0.0f,0.0f,5.0f};
constexpr Vector3f cameraUp{0.0f,1.0f,0.0f};
constexpr Vector3f cameraCenter;
const AffineXf3f cXf = lookAt( cameraCenter, cameraEye, cameraUp );

// transformation to camera space from world space shifted to have the point the camera looks at in the origin
AffineXf3f calcLocalViewXf( const Viewport::Parameters& params )
{
    return cXf * AffineXf3f::linear( Matrix3f( params.cameraTrackballAngle ) * Matrix3f::scale( params.cameraZoom ) );
}

// world space to camera space transformation for given camera parameters
AffineXf3f calcViewXf( const Viewport::Parameters& params )
{
    return calcLocalViewXf( params ) * AffineXf3f::translation( params.cameraTranslation );
}

}

Vector3f Viewport::getCameraPoint() const
{
    return localOrigin_ + getLocalCameraPoint();
}

Vector3f Viewport::getLocalCameraPoint() const
{
    return AffineXf3f( localViewM_ ).inverse().b;
}

void Viewport::setCameraPoint( const Vector3f& cameraWorldPos )
{
    params_.cameraTranslation = calcLocalViewXf( params_ ).inverse().b - cameraWorldPos;
    needRedraw_ = true;
}

void Viewport::setupViewMatrix_()
{
    viewM_ = calcViewXf( params_ );
    localOrigin_ = -params_.cameraTranslation;
    localViewM_ = calcLocalViewXf( params_ );
}

void Viewport::setupProjMatrix_()
{
    if ( params_.orthographic )
    {
        // setup orthographic matrix
        float angle = 0.5f * params_.cameraViewAngle / 180.0f * PI_F;
        float h = tan( angle );
        float d = h * width( viewportRect_ ) / height( viewportRect_ );
        projM_( 0, 0 ) = 1.f / d; projM_( 0, 1 ) = 0.f; projM_( 0, 2 ) = 0.f; projM_( 0, 3 ) = 0.f;
        projM_( 1, 0 ) = 0.f; projM_( 1, 1 ) = 1.f / h; projM_( 1, 2 ) = 0.f; projM_( 1, 3 ) = 0.f;
        projM_( 2, 0 ) = 0.f; projM_( 2, 1 ) = 0.f;
        projM_( 2, 2 ) = -2.f / ( params_.cameraDfar - params_.cameraDnear );
        projM_( 2, 3 ) = -( params_.cameraDfar + params_.cameraDnear ) / ( params_.cameraDfar - params_.cameraDnear );
        projM_( 3, 0 ) = 0.f; projM_( 3, 1 ) = 0.f; projM_( 3, 2 ) = 0.f; projM_( 3, 3 ) = 1.f;
    }
    else
    {
        // setup perspective matrix
        float angle = 0.5f * params_.cameraViewAngle / 180.0f * PI_F;
        float h = tan( angle ) * params_.cameraDnear;
        float d = h * width( viewportRect_ ) / height( viewportRect_ );
        projM_( 0, 0 ) = params_.cameraDnear / d; projM_( 0, 1 ) = 0.f; projM_( 0, 2 ) = 0.f; projM_( 0, 3 ) = 0.f;
        projM_( 1, 0 ) = 0.f; projM_( 1, 1 ) = params_.cameraDnear / h; projM_( 1, 2 ) = 0.f; projM_( 1, 3 ) = 0.f;
        projM_( 2, 0 ) = 0.f; projM_( 2, 1 ) = 0.f;
        projM_( 2, 2 ) = ( params_.cameraDfar + params_.cameraDnear ) / ( params_.cameraDnear - params_.cameraDfar );
        projM_( 2, 3 ) = -2.f * ( params_.cameraDfar * params_.cameraDnear ) / ( params_.cameraDfar - params_.cameraDnear );
        projM_( 3, 0 ) = 0.f; projM_( 3, 1 ) = 0.f; projM_( 3, 2 ) = -1.f; projM_( 3, 3 ) = 0.f;
    }
}

void Viewport::setupAxesViewProjMatrix_()
{
    float h = 1.0f;// ( cameraEye - cameraCenter ).length();
    float d = h * width( viewportRect_ ) / height( viewportRect_ );
    axesProjMat_( 0, 0 ) = 1.f / d; axesProjMat_( 0, 1 ) = 0.f; axesProjMat_( 0, 2 ) = 0.f; axesProjMat_( 0, 3 ) = 0.f;
    axesProjMat_( 1, 0 ) = 0.f; axesProjMat_( 1, 1 ) = 1.f / h; axesProjMat_( 1, 2 ) = 0.f; axesProjMat_( 1, 3 ) = 0.f;
    axesProjMat_( 2, 0 ) = 0.f; axesProjMat_( 2, 1 ) = 0.f;
    axesProjMat_( 2, 2 ) = -2.f / (params_.cameraDfar - params_.cameraDnear);
    axesProjMat_( 2, 3 ) = -(params_.cameraDfar + params_.cameraDnear) / (params_.cameraDfar - params_.cameraDnear);
    axesProjMat_( 3, 0 ) = 0.f; axesProjMat_( 3, 1 ) = 0.f; axesProjMat_( 3, 2 ) = 0.f; axesProjMat_( 3, 3 ) = 1.f;
    
    axesViewMat_ = cXf * AffineXf3f::linear( params_.cameraTrackballAngle );
}

// ================================================================
// move camera part

void Viewport::setRotation( bool state )
{
    if ( !state )
    {
        if ( rotationDepth_ > 0 && --rotationDepth_ == 0 )
            needRedraw_ = true;
        return;
    }
    if ( rotationDepth_++ > 0 )
        return; // rotation is already in progress, keep its pivot

    needRedraw_ = true;

    bool boxUpdated = false;
    if ( !sceneBox_.valid() )
    {
        boxUpdated = true;
        updateSceneBox_();
    }

    using RCM = Parameters::RotationCenterMode;
    bool pickedSuccessfuly_{ false };
    if ( params_.rotationMode != RCM::Static )
    {
        auto [obj, pick] = pick_render_object();
        pickedSuccessfuly_ = obj && pick.face.valid();
        if ( pickedSuccessfuly_ )
            setRotationPivot_( obj->worldXf()( pick.point ) );
        else if ( params_.rotationMode == RCM::DynamicNearest )
        {
            if ( auto point = findVisiblePointClosestToMouse_() )
                setRotationPivot_( *point );
        }
    }
    if ( ( params_.rotationMode == RCM::Static || params_.rotationMode == RCM::DynamicStatic ) && !pickedSuccessfuly_ )
    {
        if ( !boxUpdated )
            updateSceneBox_(); // need update here anyway, but under flag, not to update twice
        auto sceneCenter = sceneBox_.valid() ? sceneBox_.center() : Vector3f();
        setRotationPivot_( params_.staticRotationPivot ? *params_.staticRotationPivot : sceneCenter );
    }

    auto sceneCenter = sceneBox_.valid() ? sceneBox_.center() : Vector3f();
    distToSceneCenter_ = ( getCameraPoint() - sceneCenter ).length();

    Vector3f coord = projectToViewportSpace( rotationPivot_ );
    static_viewport_point = Vector2f( coord[0], coord[1] );
    static_point_ = worldToCameraSpace( rotationPivot_ );
}

void Viewport::rotateView_()
{
    // changing translation should not really be here, meanwhile it is because we need to keep distance(camera, scene center) static

    // the translation that keeps the pivot in static_point_ of camera space
    params_.cameraTranslation = AffineXf3f( localViewM_ ).inverse()( static_point_ ) - rotationPivot_;
    setupViewMatrix_();

    if ( params_.compensateRotation )
    {
        auto line = unprojectPixelRay( static_viewport_point );
        line.d = line.d.normalized();

        auto sceneCenter = sceneBox_.valid() ? sceneBox_.center() : Vector3f();

        auto dir = sceneCenter - getCameraPoint();
        auto dirOnMoveProjLength = dot( dir, line.d );

        auto hLengthSq = dir.lengthSq() - sqr( dirOnMoveProjLength );
        auto distHDiffSq = sqr( distToSceneCenter_ ) - hLengthSq;
        // distHDiffSq > 0.0f prevents view matrix degeneration in case of bad rotation center
        auto moveLength = ( distHDiffSq > 0.0f ) ? ( std::sqrt( distHDiffSq ) - dirOnMoveProjLength ) : 0.0f;

        params_.cameraTranslation += moveLength * line.d;
        setupViewMatrix_();
    }
    assert( !std::isnan( params_.cameraTranslation.x ) );
}

void Viewport::transformView( const AffineXf3f & xf )
{
    auto newAngle = params_.cameraTrackballAngle * Quaternionf( xf.A );
    auto newTrans = xf.A.inverse() * ( params_.cameraTranslation + xf.b );
    if ( params_.cameraTrackballAngle == newAngle &&
         params_.cameraTranslation == newTrans )
        return;
    params_.cameraTrackballAngle = newAngle;
    params_.cameraTranslation = newTrans;

    needRedraw_ = true;
}

float Viewport::getPixelSize() const
{
    return ( tan( params_.cameraViewAngle * MR::PI_F / 360.0f ) * params_.cameraDnear * 2.0f ) / ( height( viewportRect_ ) * params_.cameraZoom );
}

float Viewport::getPixelSizeAtPoint( const Vector3f& worldPoint ) const
{
    const auto p = worldPoint - localOrigin_;
    Vector4f clipVec = getLocalViewportMatrix_() * Vector4f( p.x, p.y, p.z, 1 );
    return clipVec.w / projM_.y.y / params_.cameraZoom / ( viewportRect_.max.y - viewportRect_.min.y ) * 2.0f;
}


// ================================================================
// projection part

AffineXf3f Viewport::getUnscaledViewXf() const
{
    // TODO. Try to find better normalize way
    AffineXf3f res( viewM_ );
    res.A.x = res.A.x.normalized();
    res.A.y = res.A.y.normalized();
    res.A.z = res.A.z.normalized();
    return res;
}

Matrix4f Viewport::getLocalViewportInversedMatrix_() const
{
    // compute inverse in double precision to avoid NaN for very small scales
    return Matrix4f( ( Matrix4d( projM_ ) * Matrix4d( localViewM_ ) ).inverse() );
}

Line3f Viewport::unprojectPixelRay( const Vector2f& viewportPoint ) const
{
    auto M = getLocalViewportInversedMatrix_();
    Vector3f clipNear = viewportSpaceToClipSpace( Vector3f( viewportPoint.x, viewportPoint.y, 0.0f ) );
    auto clipFar = clipNear;
    clipFar.z = 1.0f;
    auto p = M( clipNear );
    auto d = M( clipFar ) - p;
    assert ( !std::isnan( d.x ) );
    return Line3f( localOrigin_ + p, d );
}

Vector3f Viewport::worldToCameraSpace( const Vector3f& p ) const
{
    return localViewM_( p - localOrigin_ );
}

std::vector<Vector3f> Viewport::worldToCameraSpace( const std::vector<Vector3f>& points ) const
{
    std::vector<Vector3f> res( points.size() );
    const AffineXf3f xf( localViewM_ );
    for( int i = 0; i < points.size(); i++ )
    {
        res[i] = xf( points[i] - localOrigin_ );
    }
    return res;
}

Vector3f Viewport::projectToClipSpace( const Vector3f& worldPoint ) const
{
    return projectLocalToClipSpace( worldPoint - localOrigin_ );
}

Vector3f Viewport::projectLocalToClipSpace( const Vector3f& localPoint ) const
{
    return getLocalViewportMatrix_()( localPoint );
}

Vector3f Viewport::unprojectFromClipSpace( const Vector3f& clipPoint ) const
{
    return localOrigin_ + getLocalViewportInversedMatrix_()( clipPoint );
}

std::vector<Vector3f> Viewport::projectToClipSpace( const std::vector<Vector3f>& worldPoints ) const
{
    std::vector<Vector3f> res(worldPoints.size());
    auto M = getLocalViewportMatrix_();
    for( int i = 0; i < worldPoints.size(); i++ )
    {
        res[i] = M( worldPoints[i] - localOrigin_ );
    }
    return res;
}
std::vector<Vector3f> Viewport::unprojectFromClipSpace( const std::vector<Vector3f>& clipPoints ) const
{
    std::vector<Vector3f> res( clipPoints.size() );
    auto M = getLocalViewportInversedMatrix_();
    for( int i = 0; i < clipPoints.size(); i++ )
    {
        res[i] = localOrigin_ + M( clipPoints[i] );
    }
    return res;
}

Vector3f Viewport::projectToViewportSpace( const Vector3f& worldPoint ) const
{
    return projectLocalToViewportSpace( worldPoint - localOrigin_ );
}

Vector3f Viewport::projectLocalToViewportSpace( const Vector3f& localPoint ) const
{
    return clipSpaceToViewportSpace( projectLocalToClipSpace( localPoint ) );
}

Vector3f Viewport::unprojectFromViewportSpace( const Vector3f& viewportPoint ) const
{
    auto clipPoint = viewportSpaceToClipSpace( viewportPoint );
    return unprojectFromClipSpace( clipPoint );
}

Vector3f Viewport::unprojectToObjectSpace_( const Vector3f& viewportPoint, const AffineXf3f& objectToWorldXf ) const
{
    return getLocalXf( objectToWorldXf ).inverse()( getLocalViewportInversedMatrix_()( viewportSpaceToClipSpace( viewportPoint ) ) );
}

std::vector<Vector3f> Viewport::projectToViewportSpace( const std::vector<Vector3f>& worldPoints ) const
{
    std::vector<Vector3f> res( worldPoints.size() );
    auto M = getLocalViewportMatrix_();
    for( int i = 0; i < worldPoints.size(); i++ )
    {
        res[i] = clipSpaceToViewportSpace( M( worldPoints[i] - localOrigin_ ) );
    }
    return res;
}
std::vector<Vector3f> Viewport::unprojectFromViewportSpace( const std::vector<Vector3f>& worldPoints ) const
{
    std::vector<Vector3f> res(worldPoints.size());
    auto M = getLocalViewportInversedMatrix_();
    for( int i = 0; i < worldPoints.size(); i++ )
    {
        auto clipPoint = viewportSpaceToClipSpace( worldPoints[i] );
        res[i] = localOrigin_ + M( clipPoint );
    }
    return res;
}

Vector3f Viewport::clipSpaceToViewportSpace( const Vector3f& p ) const
{
    auto x = ( p.x / 2.f + 0.5f ) * width( viewportRect_ );
    auto y = ( -p.y / 2.f + 0.5f ) * height( viewportRect_ );
    auto z = p.z / 2.f + 0.5f;
    return Vector3f( x, y, z );
}

std::vector<Vector3f> Viewport::clipSpaceToViewportSpace( const std::vector<Vector3f>& points ) const
{
    std::vector<Vector3f> res( points.size() );
    for( int i = 0; i < points.size(); i++ )
    {
        const auto& p = points[i];
        res[i] = clipSpaceToViewportSpace( p );
    }
    return res;
}

Vector3f Viewport::viewportSpaceToClipSpace( const Vector3f& p ) const
{
    auto x = 2.f * p.x / width( viewportRect_ ) - 1.f;
    auto y = -2.f * p.y / height( viewportRect_ ) + 1.f;
    auto z = 2.f * p.z - 1.f;
    return Vector3f( x, y, z );
}

std::vector<Vector3f> Viewport::viewportSpaceToClipSpace( const std::vector<Vector3f>& points ) const
{
    std::vector<Vector3f> res( points.size() );
    for( int i = 0; i < points.size(); i++ )
    {
        const auto& p = points[i];
        res[i] = viewportSpaceToClipSpace( p );
    }
    return res;
}

// ================================================================
// fit data part

void Viewport::preciseFitBoxToScreenBorder( const FitBoxParams& fitParams )
{
    Box3f sceneBox;
    auto params = calcPreciseFitBoxParameters( params_, fitParams, &sceneBox );
    applyPreciseFit_( params, sceneBox );
}

Viewport::Parameters Viewport::calcPreciseFitBoxParameters( const Parameters& camera, const FitBoxParams& fitParams, Box3f* sceneBox ) const
{
    return preciseFitToScreenBorder_( camera, [&] ( Space space, const AffineXf3f& viewXf, bool globalBasis )->Box3f
    {
        if ( globalBasis )
            return {}; // do not take global basis into account for box fitting (only fit given box)
        if ( space == Space::World )
            return fitParams.worldBox;
        else if ( space == Space::CameraOrthographic )
            return transformed( fitParams.worldBox, viewXf );
        else
        {
            assert( space == Space::CameraPerspective );
            Box3f res;
            for ( const auto& p : getCorners( fitParams.worldBox ) )
            {
                auto v = viewXf( p );
                if ( v.z == 0 )
                    continue;
                res.include( Vector3f( v.x / v.z, v.y / v.z, v.z ) );
            }
            return res;
        }
    }, fitParams, sceneBox );
}

void Viewport::preciseFitDataToScreenBorder( const FitDataParams& fitParams )
{
    Box3f sceneBox;
    auto params = calcPreciseFitDataParameters( params_, fitParams, &sceneBox );
    applyPreciseFit_( params, sceneBox );
}

Viewport::Parameters Viewport::calcPreciseFitDataParameters( const Parameters& camera, const FitDataParams& fitParams, Box3f* sceneBox ) const
{
    std::vector<std::shared_ptr<VisualObject>> allObj;
    if ( fitParams.mode == FitMode::CustomObjectsList )
    {
        allObj = fitParams.objsList;
    }
    else
    {
        ObjectSelectivityType type = ObjectSelectivityType::Any;
        if ( fitParams.mode == FitMode::SelectedObjects )
        {
            type = ObjectSelectivityType::Selected;
        }
        else if ( fitParams.mode == FitMode::SelectableObjects )
        {
            type = ObjectSelectivityType::Selectable;
        }

        allObj = getAllObjectsInTree<VisualObject>( &SceneRoot::get(), type );
    }

    return preciseFitToScreenBorder_( camera, [&] ( Space space, const AffineXf3f& viewXf, bool globalBasis )
    {
        if ( !globalBasis )
            return calcBox_( allObj, space, viewXf, fitParams.mode == FitMode::SelectedPrimitives );
        else
            return calcBox_( getViewerInstance().globalBasis->axesChildren(), space, viewXf, fitParams.mode == FitMode::SelectedPrimitives );
    }, fitParams, sceneBox );
}

void Viewport::applyPreciseFit_( const Parameters& params, const Box3f& sceneBox )
{
    if ( sceneBox.valid() )
        sceneBox_ = sceneBox;
    // the fitted camera looks at the scene center = -params.cameraTranslation
    setRotationPivot_( params.staticRotationPivot ? *params.staticRotationPivot : sceneBox.valid() ? -params.cameraTranslation : Vector3f() );
    setParameters( params );
}

Viewport::Parameters Viewport::preciseFitToScreenBorder_( Parameters params, const std::function<Box3f( Space space, const AffineXf3f& viewXf, bool globalBasis )>& getBoxFn,
    const BaseFitParams& fitParams, Box3f* sceneBox ) const
{
    if ( fitParams.snapView )
        params.cameraTrackballAngle = getClosestCanonicalQuaternion( params.cameraTrackballAngle );

    const auto safeZoom = params.cameraZoom;
    params.cameraZoom = 1;

    const bool withGlobalBasis = getViewerInstance().globalBasis && getViewerInstance().globalBasis->isVisible( id );
    // zoomFov = true - always camera space (respecting projection)
    // zoomFov = false - if orthographic - camera space, otherwise - world space
    const auto getBox = [&] ( bool zoomFov, bool globalBasis )
    {
        Space space = Space::CameraOrthographic;
        if ( !params.orthographic )
            space = zoomFov ? Space::CameraPerspective : Space::World;
        return getBoxFn( space, calcViewXf( params ), globalBasis );
    };

    Box3f sceneObjsBox = getBox( false, false );
    Box3f unitedBox;
    if ( withGlobalBasis )
        unitedBox = getBox( false, true ); // calculate box of global basis separately, not to interfere with actual scene size
    unitedBox.include( sceneObjsBox );

    if ( !unitedBox.valid() )
    {
        params.cameraZoom = safeZoom;
        return params;
    }

    if ( unitedBox.diagonal() == 0.0f )
        unitedBox = unitedBox.expanded( Vector3f::diagonal( 0.5f ) );

    const auto viewXfInv = calcViewXf( params ).inverse();
    if ( sceneBox )
        *sceneBox = params.orthographic ? transformed( unitedBox, viewXfInv ) : unitedBox;
    Vector3f sceneCenter = params.orthographic ? viewXfInv( unitedBox.center() ) : unitedBox.center();

    params.cameraTranslation = -sceneCenter; // the camera looks at the scene center, applyPreciseFit_ takes it as the rotation pivot
    params.cameraViewAngle = 45.0f;
    params.objectScale = sceneObjsBox.valid() ? sceneObjsBox.diagonal() : 1.0f; // we should not take global basis into account here
    if ( params.objectScale == 0.0f )
        params.objectScale = 1.0f;

    auto unitedSceneScale = unitedBox.diagonal();

    if ( params.orthographic )
    {
        auto factor = 1.f / ( cameraEye - cameraCenter ).length();
        auto tanFOV = tan( 0.5f * params.cameraViewAngle / 180.f * PI_F );
        params.cameraZoom = factor / ( unitedSceneScale * tanFOV );

        const auto winRatio = getRatio();
        auto dX = ( unitedBox.max.x - unitedBox.min.x ) / 2.f / winRatio;
        auto dY = ( unitedBox.max.y - unitedBox.min.y ) / 2.f;
        float maxD = std::max( dX, dY );

        if ( maxD == 0.0f )
            maxD = 1.0f;

        params.cameraViewAngle = ( 2.f * MR::atan2( maxD * params.cameraZoom, params.cameraDnear ) ) / PI_F * 180.f / fitParams.factor;
    }
    else
    {
        auto tanFOV = tan( 0.5f * params.cameraViewAngle / 180.f * PI_F );
        params.cameraZoom = 1 / ( unitedSceneScale * tanFOV );

        auto res = getZoomFOVtoScreen_( params, [&] ()
        {
            auto localSceneObjBox = getBox( true, false );
            Box3f localUnitedBox;
            if ( withGlobalBasis )
                localUnitedBox = getBox( true, true );
            localUnitedBox.include( localSceneObjBox );
            return localUnitedBox;
        } );
        if ( res.first == 0.0f )
            res.first = 1.0f;
        params.cameraViewAngle = res.first / fitParams.factor;
    }
    return params;
}

using ObjectToCameraFunc = std::function<bool ( Vector3f& )>;

class LimitCalc
{
public:
    LimitCalc( const VertCoords & points, const VertBitSet & vregion, const ObjectToCameraFunc& obj2cam )
        : points_( points ), vregion_( vregion ), obj2cam_( obj2cam ) { }
    LimitCalc( LimitCalc& x, tbb::split )
        : points_( x.points_ ), vregion_( x.vregion_ ), obj2cam_( x.obj2cam_ ) { }
    void join( const LimitCalc& y ) { box_.include( y.box_ ); }

    const Box3f& box() const { return box_; }

    void operator ()( const tbb::blocked_range<VertId>& r )
    {
        for ( auto v = r.begin(); v < r.end(); ++v )
        {
            if ( !vregion_.test( v ) )
                continue;
            auto pt = points_[v];
            if ( obj2cam_( pt ) )
                box_.include( pt );
        }
    }

private:
    const VertCoords & points_;
    const VertBitSet & vregion_;
    const ObjectToCameraFunc& obj2cam_;
    Box3f box_;
};

bool Viewport::allModelsInsideViewportRectangle() const
{
    auto res = getZoomFOVtoScreen_( params_, [&] ()
    {
        return calcBox_( getAllObjectsInTree<VisualObject>( &SceneRoot::get(), ObjectSelectivityType::Any ), params_.orthographic ? Space::CameraOrthographic : Space::CameraPerspective, calcViewXf( params_ ) );
    } );
    return res.second && params_.cameraViewAngle > res.first;
}

Box3f Viewport::calcBox_( const std::vector<std::shared_ptr<VisualObject>>& objs, Space space, const AffineXf3f& viewXf, bool selectedPrimitives /*= false*/ ) const
{
    Box3f box;

    // object space to camera space
    const auto makeObj2Cam = [space, xfV = viewXf] ( const AffineXf3f& xfObj ) -> ObjectToCameraFunc
    {
        switch ( space )
        {
        case Space::World:
            return [xf = xfObj] ( Vector3f& p )
            {
                p = xf( p );
                return true;
            };
        case Space::CameraOrthographic:
            return [xf = xfV * xfObj] ( Vector3f& p )
            {
                p = xf( p );
                return true;
            };
        case Space::CameraPerspective:
            return [xf = xfV * xfObj] ( Vector3f& p )
            {
                auto v = xf( p );
                if ( v.z == 0 )
                    return false;
                p = Vector3f( v.x / v.z, v.y / v.z, v.z );
                return true;
            };
        }
        MR_UNREACHABLE
    };

    const auto expandBox = [&box] ( const VertCoords& coords, const VertBitSet& region, const ObjectToCameraFunc& obj2cam )
    {
        LimitCalc calc( coords, region, obj2cam );
        parallel_reduce( tbb::blocked_range( region.find_first(), region.find_last() + 1 ), calc );
        box.include( calc.box() );
    };

    for ( const auto& obj : objs )
    {
        if ( !obj->globalVisibility( id ) )
            continue;

        const auto xf = obj->worldXf( id );
        const auto obj2cam = makeObj2Cam( xf );

        if ( selectedPrimitives )
        {
            if ( auto* objMesh = obj->asType<ObjectMeshHolder>() )
            {
                if ( !objMesh->meshPtr() )
                    continue;

                const auto& mesh = *objMesh->meshPtr();
                const auto region =
                    getIncidentVerts( mesh.topology, objMesh->getSelectedEdges() )
                    | getIncidentVerts( mesh.topology, objMesh->getSelectedFaces() );
                if ( region.any() )
                    expandBox( mesh.points, region, obj2cam );
            }

            continue;
        }

#ifndef MRVIEWER_NO_VOXELS
        if ( auto* objVox = obj->asType<ObjectVoxels>(); objVox && objVox->isVolumeRenderingEnabled() )
        {
            if ( !objVox->grid() )
                continue;

            const auto& vdbVolume = objVox->vdbVolume();
            Box3f voxBox;
            voxBox.include( Vector3f() );
            voxBox.include( mult( Vector3f( vdbVolume.dims ), vdbVolume.voxelSize ) );

            for ( auto p : getCorners( voxBox ) )
                if ( obj2cam( p ) )
                    box.include( p );
        }
        else
#endif
        if ( auto* objMesh = obj->asType<ObjectMeshHolder>() )
        {
            if ( !objMesh->meshPtr() )
                continue;

            const auto& mesh = *objMesh->meshPtr();
            expandBox( mesh.points, mesh.topology.getValidVerts(), obj2cam );
        }
        else if ( auto* objLines = obj->asType<ObjectLinesHolder>() )
        {
            if ( !objLines->polylinePtr() )
                continue;

            const auto& polyline = *objLines->polylinePtr();
            expandBox( polyline.points, polyline.topology.getValidVerts(), obj2cam );
        }
        else if ( auto objPoints = obj->asType<ObjectPointsHolder>() )
        {
            if ( !objPoints->pointCloudPtr() )
                continue;

            const auto& pointCloud = *objPoints->pointCloudPtr();
            expandBox( pointCloud.points, pointCloud.validPoints, obj2cam );
        }
        else if ( const auto objBox = obj->getBoundingBox(); objBox.valid() )
        {
            for ( auto p : getCorners( objBox ) )
                if ( obj2cam( p ) )
                    box.include( p );
        }
    }
    return box;
}

std::pair<float, bool> Viewport::getZoomFOVtoScreen_( const Parameters& params, const std::function<Box3f()>& getBoxFn ) const
{
    const auto box = getBoxFn();
    if ( !box.valid() )
        return std::make_pair( params.cameraViewAngle, true );

    // z points from scene to camera
    bool allInside = (-box.max.z < params.cameraDfar) && (-box.min.z > params.cameraDnear);

    const auto winRatio = getRatio();
    auto maxX = std::max( box.max.x, -box.min.x ) / winRatio;
    auto maxY = std::max( box.max.y, -box.min.y );
    if ( params.orthographic )
        return std::make_pair( ( 2.f * MR::atan2( std::max( maxX, maxY ), params.cameraDnear ) ) / PI_F * 180.f, allInside );
    else
        return std::make_pair( (2.f * atan( std::max( maxX, maxY ) ) ) / PI_F * 180.f, allInside );
}

void Viewport::fitBox( const Box3f& newSceneBox, float fill /*= 1.0f*/, bool snapView /*= true */ )
{
    sceneBox_ = newSceneBox;
    setRotationPivot_( params_.staticRotationPivot ? *params_.staticRotationPivot : newSceneBox.valid() ? newSceneBox.center() : Vector3f() );
    setParameters( calcFitBoxParameters( params_, newSceneBox, fill, snapView ) );
}

Viewport::Parameters Viewport::calcFitBoxParameters( const Parameters& camera, const Box3f& box, float fill, bool snapView ) const
{
    auto params = camera;
    if ( snapView )
        params.cameraTrackballAngle = getClosestCanonicalQuaternion( params.cameraTrackballAngle );
    if ( !box.valid() )
        return params;
    params.cameraTranslation = -box.center();
    params.cameraViewAngle = 45.0f;
    params.objectScale = box.diagonal();
    if ( params.objectScale == 0.0f )
        params.objectScale = 1.0f;

    auto tanFOV = tan( 0.5f * params.cameraViewAngle / 180.f * PI_F );
    auto factor = params.orthographic ? 1.f / ( cameraEye - cameraCenter ).length() : 1.f;
    params.cameraZoom = factor * fill / ( params.objectScale * tanFOV );
    return params;
}

void Viewport::fitData( float fill, bool snapView )
{
    updateSceneBox_();
    fitBox( sceneBox_, fill, snapView );
}

Viewport::Parameters Viewport::calcFitDataParameters( const Parameters& camera, float fill, bool snapView ) const
{
    return calcFitBoxParameters( camera, calcSceneBox_(), fill, snapView );
}

// ================================================================
// set-get parameters part

float Viewport::getRatio() const
{
    // tan([left-right] / 2) / tan([up-down] / 2)
    return width( viewportRect_ ) / height( viewportRect_ );
}

void Viewport::setCameraTrackballAngle( const Quaternionf& rot )
{
    if ( params_.cameraTrackballAngle == rot )
        return;
    params_.cameraTrackballAngle = rot;
    needRedraw_ = true;
}

void Viewport::setCameraTranslation( const Vector3f& translation )
{
    if ( params_.cameraTranslation == translation )
        return;
    params_.cameraTranslation = translation;

    needRedraw_ = true;
}

void Viewport::setCameraViewAngle( float newViewAngle )
{
    if ( params_.cameraViewAngle == newViewAngle )
        return;
    params_.cameraViewAngle = newViewAngle;
    needRedraw_ = true;
}

void Viewport::setCameraZoom( float zoom )
{
    if ( params_.cameraZoom == zoom )
        return;
    params_.cameraZoom = zoom;
    needRedraw_ = true;
}

void Viewport::setOrthographic( bool orthographic )
{
    if ( params_.orthographic == orthographic )
        return;

    params_.orthographic = orthographic;
    preciseFitDataToScreenBorder( { 0.9f } );
    needRedraw_ = true;
}

void Viewport::cameraLookAlong( const Vector3f& newDir, const Vector3f& up )
{
    assert( std::abs( dot( newDir.normalized(), up.normalized() ) ) < 1e-6f );

    Vector3f lookDir = cameraCenter - cameraEye;
    auto rotLook = Matrix3f::rotation( newDir, lookDir );

    auto upVec = rotLook.inverse() * cameraUp;
    float sign = 1.0f;
    if ( dot( cross( up, upVec ), newDir ) < 0.0f )
        sign = -1.0f;

    auto rotUp = Matrix3f::rotation( newDir, sign * angle( up, upVec ) );

    params_.cameraTrackballAngle = rotLook;
    params_.cameraTrackballAngle = params_.cameraTrackballAngle * Quaternionf( rotUp );

    needRedraw_ = true;
}

void Viewport::cameraRotateAround( const Line3f& axis, float angle )
{
    // store pivot in camera space
    Vector3f pivot = worldToCameraSpace( axis.p );

    // find rotation around camera center
    params_.cameraTrackballAngle = params_.cameraTrackballAngle * Quaternionf( axis.d.normalized(), -angle );

    // keep the pivot in the same point of camera space
    params_.cameraTranslation = calcLocalViewXf( params_ ).inverse()( pivot ) - axis.p;

    needRedraw_ = true;
}

// ================================================================
// camera animation part

namespace
{

// copies the camera parameters interpolated by Viewport::animateCamera
void copyAnimatedCamera( const Viewport::Parameters& from, Viewport::Parameters& to )
{
    to.cameraTrackballAngle = from.cameraTrackballAngle;
    to.cameraTranslation = from.cameraTranslation;
    to.cameraZoom = from.cameraZoom;
    to.cameraViewAngle = from.cameraViewAngle;
}

bool sameAnimatedCamera( const Viewport::Parameters& a, const Viewport::Parameters& b )
{
    return a.cameraTrackballAngle == b.cameraTrackballAngle && a.cameraTranslation == b.cameraTranslation
        && a.cameraZoom == b.cameraZoom && a.cameraViewAngle == b.cameraViewAngle;
}

double steadyClockSeconds()
{
    return std::chrono::duration<double>( std::chrono::steady_clock::now().time_since_epoch() ).count();
}

// interpolates positive values with the same relative change for the same change of t
float geomLerp( float a, float b, float t )
{
    return a * std::pow( b / a, t );
}

// cubic with s(0) = 0, s'(0) = v0, s(1) = 1, s'(1) = 0, monotonic for v0 in [0, 3]; the smoothstep for v0 = 0
float easeCubic( float t, float v0 )
{
    return t * ( v0 + t * ( 3 - 2 * v0 + t * ( v0 - 2 ) ) );
}

// derivative of easeCubic by t
float easeCubicSpeed( float t, float v0 )
{
    return v0 + t * ( 2 * ( 3 - 2 * v0 ) + t * 3 * ( v0 - 2 ) );
}

// rotation vector (axis times angle) of the shortest turn from orientation a to b in the frame of a: Quaternionf::slerp( a, b, s )
// turns around it, and so does any later slerp starting on that path, so the vectors of two such turns can be compared
Vector3f turnVector( const Quaternionf& a, const Quaternionf& b )
{
    auto d = a.inverse() * b;
    if ( d.a < 0 )
        d = -d;
    const auto im = d.im();
    const float sinHalf = im.length();
    return sinHalf > 0 ? ( 2 * MR::atan2( sinHalf, d.a ) / sinHalf ) * im : Vector3f{};
}

}

void Viewport::animateCamera( const Parameters& target, float seconds, const Box3f& sceneBox, std::function<void()> onEnd )
{
    // a call during another animation continues from the moment of its last step, which set the current camera,
    // and keeps its rotation speed toward the new target
    double startTime = steadyClockSeconds();
    float startSpeed = 0;
    if ( cameraAnimation_ && seconds > 0 )
    {
        const auto& old = *cameraAnimation_;
        startTime = old.stepTime;
        const float oldT = std::clamp( float( ( startTime - old.startTime ) / old.seconds ), 0.f, 1.f );
        const auto turn = turnVector( params_.cameraTrackballAngle, target.cameraTrackballAngle );
        if ( const float turnSq = turn.lengthSq(); turnSq > 1e-6f )
            startSpeed = std::clamp( easeCubicSpeed( oldT, old.startSpeed ) * ( seconds / old.seconds )
                * dot( turnVector( old.start.cameraTrackballAngle, old.target.cameraTrackballAngle ), turn ) / turnSq, 0.f, 3.f );
    }
    // called at the end, since it may start another animation
    auto oldOnEnd = cameraAnimation_ ? std::move( cameraAnimation_->onEnd ) : std::function<void()>{};
    cameraAnimation_.reset();
    if ( sceneBox.valid() )
        sceneBox_ = sceneBox;
    // as after a fit: rotate around the point in the center of the target view, but not move the pivot of a rotation in progress
    if ( rotationDepth_ <= 0 )
        setRotationPivot_( target.staticRotationPivot ? *target.staticRotationPivot : -target.cameraTranslation );
    if ( seconds <= 0 || !getViewerInstance().isGLInitialized() ) // without GL frames are not drawn, so the animation would never finish
    {
        setParameters( target );
        if ( oldOnEnd )
            oldOnEnd();
        if ( onEnd )
            onEnd();
        return;
    }
    auto params = target;
    copyAnimatedCamera( params_, params );
    setParameters( params ); // parameters other than the animated camera are set at once
    cameraAnimation_ = CameraAnimation{ .start = params_, .target = target, .current = params_, .startTime = startTime, .stepTime = startTime, .seconds = seconds, .startSpeed = startSpeed, .onEnd = std::move( onEnd ) };
    if ( oldOnEnd )
        oldOnEnd();
}

void Viewport::endCameraAnimation_()
{
    const auto onEnd = std::move( cameraAnimation_->onEnd );
    cameraAnimation_.reset();
    if ( onEnd )
        onEnd();
}

void Viewport::updateCameraAnimation_()
{
    if ( !cameraAnimation_ )
        return;
    auto& anim = *cameraAnimation_;
    if ( !sameAnimatedCamera( params_, anim.current ) )
    {
        endCameraAnimation_(); // somebody else has changed the camera
        return;
    }

    needRedraw_ = true;
    anim.stepTime = steadyClockSeconds();
    const float t = float( ( anim.stepTime - anim.startTime ) / anim.seconds );
    if ( t >= 1 )
    {
        copyAnimatedCamera( anim.target, params_ );
        endCameraAnimation_();
        return;
    }
    const float s = easeCubic( t, anim.startSpeed );
    const auto& a = anim.start;
    const auto& b = anim.target;
    params_.cameraTrackballAngle = Quaternionf::slerp( a.cameraTrackballAngle, b.cameraTrackballAngle, s );
    params_.cameraTranslation = lerp( a.cameraTranslation, b.cameraTranslation, s );
    // the scale on screen is proportional to zoom / tan( viewAngle / 2 ), so both factors change geometrically to keep it monotonic
    params_.cameraZoom = geomLerp( a.cameraZoom, b.cameraZoom, s );
    const float degToHalfRad = PI_F / 360;
    params_.cameraViewAngle = std::atan( geomLerp( std::tan( a.cameraViewAngle * degToHalfRad ), std::tan( b.cameraViewAngle * degToHalfRad ), s ) ) / degToHalfRad;
    copyAnimatedCamera( params_, anim.current );
}

void Viewport::draw_rotation_center() const
{
    if ( rotationDepth_ <= 0 || !Viewer::constInstance()->rotationSphere->isVisible( id ) )
        return;

    auto factor = params_.orthographic ? 0.1f / (cameraEye - cameraCenter).length() : 0.1f;
    Viewer::constInstance()->rotationSphere->setXf( AffineXf3f::translation( rotationPivot_ ) *
        AffineXf3f::linear( Matrix3f::scale(factor * tan( params_.cameraViewAngle / 360.0f * PI_F ) / params_.cameraZoom ) ) );

    draw( *Viewer::constInstance()->rotationSphere, Viewer::constInstance()->rotationSphere->worldXf() );
}

}
