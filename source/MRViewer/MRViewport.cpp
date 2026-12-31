#include "MRViewport.h"
#include "MRViewportGL.h"
#include "MRViewer.h"
#include "ImGuiMenu.h"
#include "MRGLMacro.h"
#include "MRGLStaticHolder.h"
#include "MRMouseController.h"
#include "MRViewer/MRUIStyle.h"
#include "MRViewportCornerController.h"
#include "MRViewportGlobalBasis.h"
#include <MRMesh/MRMesh.h>
#include <MRMesh/MRArrow.h>
#include <MRMesh/MRMakeSphereMesh.h>
#include <MRMesh/MRToFromEigen.h>
#include <MRMesh/MRClosestPointInTriangle.h>
#include <MRMesh/MRTimer.h>
#include "MRMesh/MRObjectsAccess.h"
#include "MRMesh/MRObjectMesh.h"
#include "MRMesh/MRObjectPoints.h"
#include "MRMesh/MRObjectLines.h"
#include "MRMesh/MRPolylineProject.h"
#include "MRMesh/MR2to3.h"
#include "MRMesh/MRBitSetParallelFor.h"
#include "MRMesh/MRSceneRoot.h"
#include "MRMesh/MRPointCloud.h"
#include "MRMesh/MRPolyline.h"
#include "MRPch/MRSuppressWarning.h"
#include "MRPch/MRTBB.h"

#ifndef MRVIEWER_NO_VOXELS
#include "MRVoxels/MRObjectVoxels.h"
#endif

using VisualObjectTreeDataVector = std::vector<MR::VisualObject*>;

namespace
{

using namespace MR;

void getPickerDataVector( Object& obj, ViewportMask id, VisualObjectTreeDataVector& outVector )
{
    if ( !obj.isVisible( id ) )
        return;
    if ( auto visobj = obj.asType<VisualObject>() )
        if ( visobj->isPickable( id ) )
            outVector.push_back( {visobj} );
    for ( const auto& child : obj.children() )
        getPickerDataVector( *child, id, outVector );
}

void getPickerDataVector( Object& obj, ViewportMask id, const Viewport::PickRenderObjectPredicate& predicate, VisualObjectTreeDataVector& outVector )
{
    if ( !obj.isVisible( id ) )
        return;

    if ( auto visObj = obj.asType<VisualObject>() )
        if ( visObj->isPickable( id ) && predicate( visObj, id ) )
            outVector.emplace_back( visObj );

    for ( const auto& child : obj.children() )
        getPickerDataVector( *child, id, predicate, outVector );
}

}

namespace MR
{

Viewport& Viewport::get( ViewportId viewportId )
{
    return getViewerInstance().viewport( viewportId );
}

Viewport::Viewport()
{
    viewportGL_ = std::make_unique<ViewportGL>();
    cameraLookAlong( Vector3f( -1.f, -1.f, -1.f ), Vector3f( -1, -1, 2 ) );
}

Viewport::~Viewport()
{
}

Viewport::Viewport( const Viewport& other ) : Viewport() // own fresh ViewportGL, see UniquePtr
{
    *this = other;
    if ( cameraAnimation_ )
        cameraAnimation_->onEnd = {}; // only the original calls it
}
Viewport& Viewport::operator =( const Viewport& ) = default;
Viewport::Viewport( Viewport&& ) noexcept = default;
Viewport& Viewport::operator =( Viewport&& ) noexcept = default;

void Viewport::init()
{
    viewportGL_ = std::make_unique<ViewportGL>();
    initBaseAxes();
    updateSceneBox_();
    auto sceneCenter = sceneBox_.valid() ? sceneBox_.center() : Vector3f();
    setRotationPivot_( params_.staticRotationPivot ? *params_.staticRotationPivot : sceneCenter );
    setupProjMatrix_();
    setupAxesViewProjMatrix_();
}

void Viewport::shut()
{
    if ( cameraAnimation_ )
        endCameraAnimation_();
    viewportGL_->free();
}

void Viewport::clearFramebuffers()
{
    if ( !viewportGL_->checkInit() )
        viewportGL_->init();
    viewportGL_->fillViewport( viewportRect_, params_.backgroundColor );
    if ( !backgroundTexture_ || backgroundTexture_->texture.resolution.x <= 0 || backgroundTexture_->texture.resolution.y <= 0 )
    {
        viewportGL_->freeBackgroundTexture(); // nothing to draw, also frees a removed image
        return;
    }
    const auto& bg = *backgroundTexture_;
    const Vector2f imageSize( bg.texture.resolution );
    auto startPos = bg.startPos;
    auto scaling = bg.scaling;
    if ( bg.stretchMode != BackgroundTexture::StretchMode::None )
    {
        const Vector2f viewportSize( width( viewportRect_ ), height( viewportRect_ ) );
        scaling = div( viewportSize, imageSize );
        if ( bg.stretchMode == BackgroundTexture::StretchMode::Fit )
            scaling = Vector2f::diagonal( std::min( scaling.x, scaling.y ) );
        else if ( bg.stretchMode == BackgroundTexture::StretchMode::Fill )
            scaling = Vector2f::diagonal( std::max( scaling.x, scaling.y ) );
        startPos = ( viewportSize - mult( imageSize, scaling ) ) / 2.f;
    }
    const auto size = mult( imageSize, scaling );
    const Vector2f min( viewportRect_.min.x + startPos.x, viewportRect_.max.y - startPos.y - size.y );
    viewportGL_->drawBackgroundTexture( viewportRect_, bg.texture, { min, min + size }, std::exchange( backgroundTextureChanged_, false ) );
}

static ObjAndPick pickRenderObjectImpl( const Viewport& v, std::span<VisualObject* const> objects, const Viewport::PickRenderObjectParams& params )
{
    auto& viewer = getViewerInstance();

    // Maybe block pick by the ImGuiMenu.
    if ( auto menu = viewer.getMenuPlugin(); menu && menu->anyImGuiWindowIsHovered() )
        return {};
    if ( auto menu = viewer.getMenuPlugin(); menu && menu->anyUiObjectIsHovered() )
        return {};

    const auto& mousePos = viewer.mouseController().getMousePos();
    Vector2f vp;
    if ( params.point )
    {
        vp.x = params.point->x;
        vp.y = params.point->y;
    }
    else
    {
        auto vec3 = viewer.screenToViewport( Vector3f( float( mousePos.x ), float( mousePos.y ), 0.f ), v.id );
        vp.x = vec3.x;
        vp.y = vec3.y;
    }

    int radius = params.pickRadius >= 0 ? params.pickRadius : viewer.glPickRadius;

    if ( radius == 0 )
        return v.multiPickObjects( objects, { vp }, params.baseRenderParams ).front();
    else
    {
        std::vector<Vector2f> pixels;
        pixels.reserve( sqr( 2 * radius + 1 ) );
        pixels.push_back( vp );
        for ( int i = -int( radius ); i <= int( radius ); i++ )
        for ( int j = -int( radius ); j <= int( radius ); j++ )
        {
            if ( i == 0 && j == 0 )
                continue;
            if ( i * i + j * j <= radius * radius + 1 )
                pixels.push_back( Vector2f( vp.x + i, vp.y + j ) );
        }
        auto res = v.multiPickObjects( objects, pixels, params.baseRenderParams );
        if ( res.empty() )
            return {};
        if ( params.exactPickFirst && bool( res.front().first ) )
            return res.front();
        int minIndex = int( res.size() );
        float minZ = FLT_MAX;
        for ( int i = 0; i < res.size(); ++i )
        {
            const auto& [obj, pick] = res[i];
            if ( !obj )
                continue;
            if ( pick.zBuffer < minZ )
            {
                minZ = pick.zBuffer;
                minIndex = i;
            }
        }
        if ( minIndex < res.size() )
            return res[minIndex];
        return {};
    }
}

ObjAndPick Viewport::pickRenderObject( const PickRenderObjectParams& params ) const
{
    std::vector<VisualObject*> objects;
    if ( params.predicate )
        getPickerDataVector( SceneRoot::get(), id, params.predicate, objects );
    else
        getPickerDataVector( SceneRoot::get(), id, objects );

    return pickRenderObjectImpl( *this, objects, params );
}
ObjAndPick Viewport::pickRenderObject( std::span<VisualObject* const> objects, const PickRenderObjectParams& params ) const
{
    if ( !params.predicate )
    {
        return pickRenderObjectImpl( *this, objects, params );
    }
    else
    {
        std::vector<VisualObject*> objectsFiltered( objects.begin(), objects.end() );
        std::erase_if( objectsFiltered, [&]( const VisualObject* v ){ return params.predicate( v, id ); } );
        return pickRenderObjectImpl( *this, objectsFiltered, params );
    }
}
ConstObjAndPick Viewport::pickRenderObjectConst( std::span<const VisualObject* const> objects, const PickRenderObjectParams& params ) const
{
    return pickRenderObject( std::span<VisualObject* const>( const_cast<VisualObject**>( objects.data() ), objects.size() ), params );
}

ObjAndPick Viewport::pick_render_object( uint16_t pickRadius ) const
{
    VisualObjectTreeDataVector renderVector;
    getPickerDataVector( SceneRoot::get(), id, renderVector );

    return pickRenderObject( renderVector, { .pickRadius = pickRadius } );
}

ObjAndPick Viewport::pick_render_object() const
{
    VisualObjectTreeDataVector renderVector;
    getPickerDataVector( SceneRoot::get(), id, renderVector );

    return pickRenderObject( renderVector );
}

ObjAndPick Viewport::pick_render_object( const Vector2f& viewportPoint ) const
{
    VisualObjectTreeDataVector renderVector;
    getPickerDataVector( SceneRoot::get(), id, renderVector );
    return pickRenderObject( renderVector, { .point = viewportPoint } );
}

ObjAndPick Viewport::pick_render_object( const std::vector<VisualObject*>& renderVector ) const
{
    return pickRenderObject( renderVector );
}

ObjAndPick Viewport::pick_render_object( bool exactPickFirst ) const
{
    VisualObjectTreeDataVector renderVector;
    getPickerDataVector( SceneRoot::get(), id, renderVector );
    return pickRenderObject( renderVector, { .exactPickFirst = exactPickFirst } );
}

ObjAndPick Viewport::pick_render_object( const std::vector<VisualObject*>& renderVector, uint16_t pickRadius, bool exactPickFirst /* = true */ ) const
{
    return pickRenderObject( renderVector, { .pickRadius = pickRadius, .exactPickFirst = exactPickFirst } );
}

ObjAndPick Viewport::pick_render_object( const std::vector<VisualObject*>& renderVector, const Vector2f& viewportPoint ) const
{
    return multiPickObjects( renderVector, {viewportPoint} ).front();
}

std::vector<ObjAndPick> Viewport::multiPickObjects( std::span<VisualObject* const> renderVector, const std::vector<Vector2f>& viewportPoints, const BaseRenderParams* overrideRenderParams ) const
{
    MR_TIMER;
    if ( viewportPoints.empty() )
        return {};
    std::vector<Vector2i> picks( viewportPoints.size() );
    const auto params = overrideRenderParams
        ? ViewportGL::PickParameters{ renderVector, *overrideRenderParams, params_.clippingPlane }
        : ViewportGL::PickParameters{ renderVector, getLocalBaseRenderParams_( projM_ ), getLocalClippingPlane(), localOrigin_ };

    for ( int i = 0; i < viewportPoints.size(); ++i )
        picks[i] = Vector2i( viewportPoints[i] );

    std::vector<ObjAndPick> result( picks.size() );

    if ( width( viewportRect_ ) == 0 || height( viewportRect_ ) == 0 )
        return result;

    bool needBindSceneTexture = getViewerInstance().isSceneTextureBound();
    auto pickResult = viewportGL_->pickObjects( params, picks );
    if ( needBindSceneTexture )
        getViewerInstance().bindSceneTexture( true );

    for ( int i = 0; i < pickResult.size(); ++i )
    {
        auto& pickRes = pickResult[i];
        if ( pickRes.geomId == -1 || pickRes.primId == -1 )
            continue;

        PointOnObject res;
        res.primId = int( pickRes.primId );
        res.zBuffer = pickRes.zBuffer;
#ifndef MRVIEWER_NO_VOXELS
        auto voxObj = renderVector[pickRes.geomId]->asType<ObjectVoxels>();
        if ( voxObj && voxObj->isVolumeRenderingEnabled() )
        {
            res.point = unprojectToObjectSpace_( Vector3f( viewportPoints[i].x, viewportPoints[i].y, pickRes.zBuffer ), renderVector[pickRes.geomId]->worldXf( id ) );
            // TODO: support VoxelId
        }
        else
#endif
        if ( auto pointObj = renderVector[pickRes.geomId]->asType<ObjectPointsHolder>() )
        {
            res.primId = int( pickRes.primId ) * pointObj->getRenderDiscretization();
            if ( auto pc = pointObj->pointCloudPtr() )
            {
                VertId vid( res.primId );
                if ( pc->validPoints.test( vid ) )
                    res.point = pc->points[vid];
                else
                    res.primId = -1;
            }
            else
            {
                res.point = unprojectToObjectSpace_( Vector3f( viewportPoints[i].x, viewportPoints[i].y, pickRes.zBuffer ), renderVector[pickRes.geomId]->worldXf( id ) );
            }
        }
        else if ( auto linesObj = renderVector[pickRes.geomId]->asType<ObjectLinesHolder>() )
        {
            res.point = unprojectToObjectSpace_( Vector3f( viewportPoints[i].x, viewportPoints[i].y, pickRes.zBuffer ), renderVector[pickRes.geomId]->worldXf( id ) );
            UndirectedEdgeId ue{ int( pickRes.primId ) };
            if ( auto pl = linesObj->polylinePtr() )
                res.point = closestPointOnLineSegm( res.point, pl->edgeSegment( ue ) );
        }
        else if ( auto meshObj = renderVector[pickRes.geomId]->asType<ObjectMeshHolder>() )
        {
            if ( res.face.valid() )
            {
                const auto* mesh = meshObj->meshPtr();
                if ( mesh && !mesh->topology.hasFace( res.face ) )
                {
                    assert( false );
                    continue;
                }

                res.point = unprojectToObjectSpace_( Vector3f( viewportPoints[i].x, viewportPoints[i].y, pickRes.zBuffer ), renderVector[pickRes.geomId]->worldXf( id ) );
                if ( mesh )
                {
                    Vector3f a, b, c;
                    mesh->getTriPoints( res.face, a, b, c );
                    // in double-precision, because float is not enough for thin triangles
                    res.point = Vector3f( closestPointInTriangle( Vector3d( res.point ), Vector3d( a ), Vector3d( b ), Vector3d( c ) ).first );
                }
            }
        }
        else
        {
            res.point = unprojectToObjectSpace_( Vector3f( viewportPoints[i].x, viewportPoints[i].y, pickRes.zBuffer ), renderVector[pickRes.geomId]->worldXf( id ) );
        }
        result[i] = { std::dynamic_pointer_cast<VisualObject>( renderVector[pickRes.geomId]->getSharedPtr() ),res };
    }
    return result;
}

std::vector<std::shared_ptr<MR::VisualObject>> Viewport::findObjectsInRect( const Box2i& rect,
                                                                            int maxRenderResolutionSide ) const
{
    MR_TIMER;

    VisualObjectTreeDataVector renderVector;
    getPickerDataVector( SceneRoot::get(), id, renderVector );

    ViewportGL::PickParameters params{ renderVector, getLocalBaseRenderParams_( projM_ ), getLocalClippingPlane(), localOrigin_ };

    auto viewportRect = Box2i( Vector2i( 0, 0 ), Vector2i( int( width( viewportRect_ ) ), int( height( viewportRect_ ) ) ) );
    auto pickResult = viewportGL_->findUniqueObjectsInRect( params, rect.intersection( viewportRect ), maxRenderResolutionSide );
    std::vector<std::shared_ptr<VisualObject>> result( pickResult.size() );
    for ( int i = 0; i < pickResult.size(); ++i )
    {
        result[i] = std::dynamic_pointer_cast<VisualObject>( renderVector[pickResult[i]]->getSharedPtr() );
    }

    return result;
}

std::optional<Vector3f> Viewport::findVisiblePointClosestToMouse_() const
{
    MR_TIMER;
    const Vector2i size( int( width( viewportRect_ ) ), int( height( viewportRect_ ) ) );
    if ( size.x <= 0 || size.y <= 0 )
        return {};

    VisualObjectTreeDataVector renderVector;
    getPickerDataVector( SceneRoot::get(), id, renderVector );
    ViewportGL::PickParameters params{ renderVector, getLocalBaseRenderParams_( projM_ ), getLocalClippingPlane(), localOrigin_ };

    auto& viewer = getViewerInstance();
    bool needBindSceneTexture = viewer.isSceneTextureBound();
    // downscaled rendering is precise enough for a rotation pivot
    const auto [pickResult, rect] = viewportGL_->pickObjectsInRect( params, Box2i( {}, size - Vector2i::diagonal( 1 ) ), 512 );
    if ( needBindSceneTexture )
        viewer.bindSceneTexture( true );

    const auto& mousePos = viewer.mouseController().getMousePos();
    const auto mouse = to2dim( viewer.screenToViewport( Vector3f( float( mousePos.x ), float( mousePos.y ), 0.f ), id ) );
    // pick results go row by row from the bottom of the rect
    const Vector2i rectSize = rect.size() + Vector2i::diagonal( 1 );
    const auto scale = div( Vector2f( size ), Vector2f( rectSize ) );
    float minDistSq = FLT_MAX;
    std::optional<Vector3f> res;
    for ( int i = 0; i < pickResult.size(); ++i )
    {
        if ( pickResult[i].geomId == unsigned( -1 ) )
            continue;
        const auto p = mult( Vector2f( i % rectSize.x + 0.5f, rectSize.y - i / rectSize.x - 0.5f ), scale );
        if ( const auto distSq = ( p - mouse ).lengthSq(); distSq < minDistSq )
        {
            minDistSq = distSq;
            res = Vector3f( p.x, p.y, pickResult[i].zBuffer );
        }
    }
    if ( res )
        res = unprojectFromViewportSpace( *res );
    return res;
}

std::unordered_map<std::shared_ptr<MR::ObjectMesh>, MR::FaceBitSet> Viewport::findVisibleFaces( const BitSet& includePixBs,
    int maxRenderResolutionSide /*= 512 */ ) const
{
    MR_TIMER;

    VisualObjectTreeDataVector renderVector;
    getPickerDataVector( SceneRoot::get(), id, renderVector );

    ViewportGL::PickParameters params{ renderVector, getLocalBaseRenderParams_( projM_ ), getLocalClippingPlane(), localOrigin_ };

    int width = int( MR::width( viewportRect_ ) );
    int height = int( MR::height( viewportRect_ ) );
    tbb::enumerable_thread_specific<Box2i> tlBoxes;
    BitSetParallelFor( includePixBs, [&] ( size_t i )
    {
        auto& localBox = tlBoxes.local();
        localBox.include( Vector2i( int( i ) % width, int( i ) / width ) );
    } );
    Box2i rect;
    for ( const auto& box : tlBoxes )
        rect.include( box );


    bool needBindSceneTexture = getViewerInstance().isSceneTextureBound();
    auto viewportRect = Box2i( Vector2i( 0, 0 ), Vector2i( width, height ) );
    auto realRect = rect.intersection( viewportRect );
    auto [pickResult, updatedBox] = viewportGL_->pickObjectsInRect( params, realRect, maxRenderResolutionSide );
    if ( needBindSceneTexture )
        getViewerInstance().bindSceneTexture( true );

    std::unordered_map<std::shared_ptr<MR::ObjectMesh>, MR::FaceBitSet> resMap;

    for ( int i = 0; i < pickResult.size(); ++i )
    {
        Vector2f downscaledPosRatio;
        downscaledPosRatio.x = std::clamp( float( i % ( MR::width( updatedBox ) + 1 ) ) / float( MR::width( updatedBox ) + 1 ), 0.0f, 1.0f );
        downscaledPosRatio.y = std::clamp( 1.0f - float( i / ( MR::width( updatedBox ) + 1 ) ) / float( MR::height( updatedBox ) + 1 ), 0.0f, 1.0f );

        Vector2i coord = realRect.min + Vector2i( mult( downscaledPosRatio, Vector2f( realRect.size() ) ) );
        assert( coord.x < width );
        assert( coord.y < height );

        int realId = coord.x + coord.y * width;
        if ( !includePixBs.test( realId ) )
            continue;

        auto gId = pickResult[i].geomId;
        if ( gId == unsigned( -1 ) )
            continue;

        auto pId = pickResult[i].primId;
        if ( pId == unsigned( -1 ) )
            continue;

        std::shared_ptr<ObjectMesh> meshObj;
        if ( auto parent = renderVector[gId]->parent() )
        {
            for ( auto& child : parent->children() )
            {
                if ( child.get() == renderVector[gId] )
                {
                    meshObj = std::dynamic_pointer_cast< ObjectMesh >( child );
                    break;
                }
            }
        }
        if ( !meshObj )
            continue;

        auto& fbs = resMap[meshObj];
        if ( fbs.empty() )
            fbs.resize( meshObj->meshPtr()->topology.lastValidFace() + 1 );
        fbs.set( FaceId( int( pId ) ) );
    }
    return resMap;
}

FaceBitSet Viewport::findCameraLookingFaces( const Mesh& mesh, const AffineXf3f& meshToWorld ) const
{
    // the test is done in mesh space, where face normals need no transformation
    const auto worldToMesh = meshToWorld.inverse();
    const auto backwardDir = worldToMesh.A * getBackwardDirection();
    const auto cameraPos = worldToMesh( getCameraPoint() );

    FaceBitSet faces( mesh.topology.faceSize() );
    BitSetParallelFor( mesh.topology.getValidFaces(), [&]( FaceId f )
    {
        // all view rays are parallel in orthographic mode
        const auto toCamera = params_.orthographic ? backwardDir : cameraPos - mesh.triCenter( f );
        if ( dot( mesh.dirDblArea( f ), toCamera ) > 0 )
            faces.set( f );
    } );
    return faces;
}

ConstObjAndPick Viewport::const_pick_render_object() const
{
    return pick_render_object();
}

ConstObjAndPick Viewport::const_pick_render_object( const std::vector<const VisualObject*>& objects ) const
{
    return pickRenderObjectConst( objects );
}

std::vector<ConstObjAndPick> Viewport::constMultiPickObjects( const std::vector<const VisualObject*>& objects, const std::vector<Vector2f>& viewportPoints ) const
{
    auto pickRes = multiPickObjects( reinterpret_cast<const std::vector<VisualObject*>&> ( objects ), viewportPoints );
    std::vector<ConstObjAndPick> res( pickRes.size() );
    for ( int i = 0; i < res.size(); ++i )
        res[i] = pickRes[i];
    return res;
}

void Viewport::setupView()
{
    updateCameraAnimation_();
    setupViewMatrix_();
    if ( rotationDepth_ > 0 )
        rotateView_();
    setupProjMatrix_();
    setupAxesViewProjMatrix_();
}

void Viewport::preDraw()
{
    if ( !viewportGL_->checkInit() )
        viewportGL_->init();
    draw_rotation_center();
    drawGlobalBasis();
}

void Viewport::postDraw() const
{
    draw_border();
    draw_clipping_plane();

    // important to be last
    drawAxesAndViewController();
}

Box3f Viewport::calcSceneBox_() const
{
    return SceneRoot::get().getWorldTreeBox( id );
}

void Viewport::setViewportRect( const ViewportRectangle& rect )
{
    if ( rect == viewportRect_ )
        return;
    needRedraw_ = true;
    viewportRect_ = rect;
    initBaseAxes();
}

const ViewportRectangle& Viewport::getViewportRect() const
{
    return viewportRect_;
}

// ================================================================
// projection part

const Box3f& Viewport::getSceneBox() const
{
    return sceneBox_;
}

void Viewport::setBackgroundColor( const Color& color )
{
    if ( params_.backgroundColor == color )
        return;
    params_.backgroundColor = color;
    needRedraw_ = true;
}

void Viewport::setBackgroundTexture( std::optional<BackgroundTexture> texture )
{
    // upload the image again only if it changed, not on new placement, filter or wrap type
    backgroundTextureChanged_ |= texture && ( !backgroundTexture_
        || backgroundTexture_->texture.resolution != texture->texture.resolution
        || backgroundTexture_->texture.pixels != texture->texture.pixels );
    backgroundTexture_ = std::move( texture );
    needRedraw_ = true;
}

void Viewport::setClippingPlane( const Plane3f& plane )
{
    if ( params_.clippingPlane == plane )
        return;
    params_.clippingPlane = plane;
    needRedraw_ = true;
}

void Viewport::setLabel( std::string s )
{
    params_.label = std::move( s );
    needRedraw_ = true;
}

void Viewport::showAxes( bool on )
{
    if ( !Viewer::constInstance()->basisAxes )
        return;
    Viewer::constInstance()->basisAxes->setVisible( on, id );
    needRedraw_ |= Viewer::constInstance()->basisAxes->getRedrawFlag( id );
    Viewer::constInstance()->basisAxes->resetRedrawFlag();
}

void Viewport::showClippingPlane( bool on )
{
    if ( !Viewer::constInstance()->clippingPlaneObject )
        return;
    Viewer::constInstance()->clippingPlaneObject->setVisible( on, id );
    needRedraw_ |= Viewer::constInstance()->clippingPlaneObject->getRedrawFlag( id );
    Viewer::constInstance()->clippingPlaneObject->resetRedrawFlag();
}

void Viewport::showRotationCenter( bool on )
{
    if ( !Viewer::constInstance()->rotationSphere )
        return;
    Viewer::constInstance()->rotationSphere->setVisible( on, id );
}

void Viewport::rotationCenterMode( Parameters::RotationCenterMode mode )
{
    if ( mode == params_.rotationMode )
        return;
    params_.rotationMode = mode;
    needRedraw_ = true;
}

void Viewport::showGlobalBasis( bool on )
{
    if ( !Viewer::constInstance()->globalBasis )
        return;
    Viewer::constInstance()->globalBasis->setVisible( on, id );
    needRedraw_ |= Viewer::constInstance()->globalBasis->getRedrawFlag( id );
    Viewer::constInstance()->globalBasis->resetRedrawFlag();
}

void Viewport::setParameters( const Viewport::Parameters& params )
{
    if ( params == params_ )
        return;
    params_ = params;
    needRedraw_ = true;
}

void Viewport::resetStaticRotationPivot( const std::optional<Vector3f>& pivot /*= std::nullopt */ )
{
    // no need to set `needRedraw_` here, cause this parameter does not update current frame
    params_.staticRotationPivot = pivot;
}

void Viewport::setAxesSize( const int axisPixSize )
{
    if ( axisPixSize == axisPixSize_ )
        return;
    needRedraw_ = true;
    axisPixSize_ = axisPixSize;
    initBaseAxes();
}

const Vector2f& Viewport::getAxesPosition() const
{
    return basisAxesPos_;
}

float Viewport::getAxesSize() const
{
    return basisAxesSize_;
}

void Viewport::setAxesPos( const int pixelXoffset, const int pixelYoffset )
{
    if ( pixelXoffset_ == pixelXoffset &&
         pixelYoffset_ == pixelYoffset )
        return;
    needRedraw_ = true;
    pixelXoffset_ = pixelXoffset;
    pixelYoffset_ = pixelYoffset;
    initBaseAxes();
}

// ================================================================
// GL functions part

void Viewport::draw_border() const
{
    viewportGL_->drawBorder( viewportRect_, params_.borderColor );
}

// ================================================================
// additional elements

void Viewport::initBaseAxes()
{
    // find relative points for axes
    auto scaling = 1.0f;
    if ( auto menu = getViewerInstance().getMenuPlugin() )
    {
        menu->updateScaling(); // TODO rework it. Scaling update added here because this method is called before the normal scaling setup
        scaling = UI::scale();
    }

    float axesX, axesY;
    if(pixelXoffset_ < 0)
        axesX = width( viewportRect_ ) + pixelXoffset_ * scaling;
    else
        axesX = float( pixelXoffset_ * scaling );
    if(pixelYoffset_ < 0)
        axesY = height( viewportRect_ ) + pixelYoffset_ * scaling;
    else
        axesY = float( pixelYoffset_ * scaling );
    const float pixSize = float( axisPixSize_ * scaling ) / sqrtf( 2 );
    basisAxesPos_ = { axesX, axesY };
    basisAxesSize_ = pixSize;
}

void Viewport::drawAxesAndViewController() const
{
    bool basisVisible = getViewerInstance().basisAxes->isVisible( id );
    if ( basisVisible || getViewerInstance().basisViewController )
    {
        // compute inverse in double precision to avoid NaN for very small scales
        auto fullInversedM = Matrix4f( ( Matrix4d( axesProjMat_ ) * Matrix4d( axesViewMat_ ) ).inverse() );
        auto pos = to3dim( basisAxesPos_ ); pos.z = 0.5f;
        auto transBase = fullInversedM( viewportSpaceToClipSpace( pos ) );
        auto transSide = fullInversedM( viewportSpaceToClipSpace( pos + to3dim( Vector2f::diagonal( basisAxesSize_ ) ) ) );

        auto invRot = AffineXf3f::linear( Matrix3f( params_.cameraTrackballAngle ) ).inverse();

        float scale = ( transSide - transBase ).length();
        const auto basisAxesXf = AffineXf3f( Matrix3f::scale( scale ), transBase );
        if ( basisVisible )
        {
            getViewerInstance().basisAxes->setXf( basisAxesXf, id );
            drawOrthoFixedPos( *getViewerInstance().basisAxes, basisAxesXf, DepthFunction::Always );
            for ( const auto& child : getViewerInstance().basisAxes->children() )
            {
                if ( auto visualChild = child->asType<VisualObject>() )
                    drawOrthoFixedPos( *visualChild, basisAxesXf, DepthFunction::Always );
            }
        }
        if ( getViewerInstance().basisViewController )
        {
            getViewerInstance().basisViewController->draw( *this, basisAxesXf, invRot );
        }
        if ( basisVisible )
        {
            drawOrthoFixedPos( *getViewerInstance().basisAxes, basisAxesXf );
            for ( const auto& child : getViewerInstance().basisAxes->children() )
            {
                if ( auto visualChild = child->asType<VisualObject>() )
                    drawOrthoFixedPos( *visualChild, basisAxesXf );
            }
        }
    }
}

void Viewport::draw_clipping_plane() const
{
    const auto& v = Viewer::constInstance();
    if ( !v->clippingPlaneObject->isVisible( id ) )
        return;

    AffineXf3f transform = AffineXf3f::linear( Matrix3f::rotation( Vector3f::plusZ(), params_.clippingPlane.n ) );
    transform = AffineXf3f::linear( Matrix3f::scale( params_.cameraDfar - params_.cameraDnear )/ params_.cameraZoom ) * transform;
    transform.b = params_.clippingPlane.n * params_.clippingPlane.d;
    draw( *Viewer::constInstance()->clippingPlaneObject, transform );
}

void Viewport::drawGlobalBasis() const
{
    auto& viewer = getViewerInstance();
    if ( !viewer.globalBasis || !viewer.globalBasis->isVisible( id ) )
        return;

    auto length = viewer.globalBasis->getAxesLength( id );
    if ( params_.globalBasisScaleMode == Parameters::GlobalBasisScaleMode::Auto )
        length = params_.objectScale * 0.5f;

    viewer.globalBasis->setAxesProps( length, UI::scale() * getPixelSizeAtPoint( Vector3f() ) * 2.0f, id );
    viewer.globalBasis->draw( *this );
}

}
