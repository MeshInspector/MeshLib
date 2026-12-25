#include "MRSelectScreenLasso.h"
#include "MRViewport.h"
#include "MRViewer/MRViewer.h"
#include "MRMesh/MRVector3.h"
#include "MRMesh/MRObjectMesh.h"
#include "MRMesh/MRObjectPoints.h"
#include "MRMesh/MRMesh.h"
#include "MRMesh/MRBitSetParallelFor.h"
#include "MRMesh/MRRegionBoundary.h"
#include "MRMesh/MRMeshIntersect.h"
#include "MRMesh/MRLine3.h"
#include "MRMesh/MRVector2.h"
#include "MRMesh/MR2to3.h"
#include "MRMesh/MRParallelFor.h"
#include "MRMesh/MRPolyline.h"
#include "MRMesh/MRPolyline2Intersect.h"
#include "MRMesh/MRPolylineProject.h"
#include "MRMesh/MRPointCloud.h"

namespace MR
{

namespace
{

// returns the function giving the (not normalized) direction toward the camera from the object's point, both in object space,
// where normals need no transformation
auto makeDirToCamera( const Viewport& viewport, const AffineXf3f& localXf )
{
    const auto localToObj = localXf.inverse();
    return [orthographic = viewport.getParameters().orthographic,
        backwards = localToObj.A * viewport.getBackwardDirection(), cameraPoint = localToObj( viewport.getLocalCameraPoint() )] ( const Vector3f& objPoint )
    {
        return orthographic ? backwards : cameraPoint - objPoint;
    };
}

} // anonymous namespace

BitSet calculateSelectedPixelsInsidePolygon( const Contour2f & screenPoints )
{
    if ( screenPoints.empty() )
        return {};

    Viewer& viewer = getViewerInstance();

    const auto& vpRect = viewer.viewport().getViewportRect();

    // convert polygon
    Contour2f contour( screenPoints.size() + 1 );
    
    auto viewportId = viewer.viewport().id;
    for ( int i = 0; i < screenPoints.size(); i++ )
        contour[i] = to2dim( viewer.screenToViewport( { screenPoints[i].x, screenPoints[i].y, 0.f }, viewportId ) );
    contour.back() = contour.front();

    Polyline2 polygon( { std::move( contour ) } );
    auto width = int( MR::width( vpRect ) );
    auto height = int( MR::height( vpRect ) );

    // mark all pixels in the polygon
    return findGridPointsInsidePolyline( polygon, { width, height } );
}

BitSet calculateSelectedPixelsNearPolygon( const Contour2f & screenPoints, float radiusPix )
{
    if ( screenPoints.empty() )
        return {};

    Viewer& viewer = getViewerInstance();

    const auto& vpRect = viewer.viewport().getViewportRect();

    // convert polygon
    Contour2f contour( screenPoints.size() );

    auto viewportId = viewer.viewport().id;
    for ( int i = 0; i < screenPoints.size(); i++ )
        contour[i] = to2dim( viewer.screenToViewport( { screenPoints[i].x, screenPoints[i].y,0.f }, viewportId ) );
    if ( contour.size() == 1 )
        contour.emplace_back( contour.front() );

    Polyline2 polygon;
    polygon.addFromPoints( contour.data(), contour.size(), false );
    polygon.getAABBTree(); // create tree first

    auto width = int( MR::width( vpRect ) );
    auto height = int( MR::height( vpRect ) );
    BitSet resBS( width * height );

    auto radSq = radiusPix * radiusPix;
    // mark all pixels in the polygon
    BitSetParallelForAll( resBS, [&] ( size_t i )
    {
        Vector2i coord( int( i ) % width, int( i ) / width );
        auto projRes = findProjectionOnPolyline2( Vector2f( coord ), polygon, radSq );
        if ( projRes.line.valid() )
            resBS.set( i );
    } );

    return resBS;
}

FaceBitSet findIncidentFaces( const Viewport& viewport, const BitSet& pixBs, const ObjectMesh& obj,
                              bool onlyVisible, bool includeBackfaces, const std::vector<ObjectMesh*> * occludingMeshes )
{
    if ( pixBs.none() )
        return {};

    const auto* mesh = obj.meshPtr();
    const auto& vpRect = viewport.getViewportRect();
    // not in world space, where the points far from its origin are rounded
    const auto localXf = viewport.getLocalXf( obj.worldXf() );
    const auto dirToCamera = makeDirToCamera( viewport, localXf );

    auto toClipSpace = [&]( const Vector3f & meshPoint )
    {
        return viewport.projectLocalToClipSpace( localXf( meshPoint ) );
    };

    auto width = MR::width( vpRect );
    auto height = MR::height( vpRect );

    auto inSelectedArea = [&]( const Vector3f & clipSpacePoint )
    {
        if ( clipSpacePoint[0] < -1.f || clipSpacePoint[0] > 1.f || clipSpacePoint[1] < -1.f || clipSpacePoint[1] > 1.f )
            return false;
        if ( clipSpacePoint[2] > 1.f ) // beyond the far plane, or behind the camera in perspective mode
            return false;
        auto y = std::clamp( std::lround( ( -clipSpacePoint[1] / 2.f + 0.5f ) * height ), long( 0 ), long( height )-1 );
        auto x = std::clamp( std::lround( ( clipSpacePoint[0] / 2.f + 0.5f ) * width ), long( 0 ), long( width ) - 1 );
        return pixBs.test( x + long( width ) * y );
    };

    // find all verts inside
    auto verts = mesh->topology.getValidVerts();
    BitSetParallelFor( verts, [&] ( VertId i )
    {
        if ( !inSelectedArea( toClipSpace( mesh->points[i] ) ) )
            verts.set( i, false );
    } );

    struct Fragment 
    {
        Vector3f p;
        FaceId f;
    };

    // all points are considered to be in front of the camera in orthographic mode
    auto isBehindCamera = [&localXf, orthographic = viewport.getParameters().orthographic,
        backwards = viewport.getBackwardDirection(), cameraPoint = viewport.getLocalCameraPoint()] ( const Vector3f& meshPoint )
    {
        return !orthographic && dot( backwards, localXf( meshPoint ) - cameraPoint ) >= 0;
    };

    const Box2f clipArea( { -1.f, -1.f }, { 1.f, 1.f } );
    tbb::enumerable_thread_specific<std::vector<Fragment>> tlsFragments;
    BitSetParallelFor( mesh->topology.getValidFaces(), [&]( FaceId f )
    {
        Vector3f v[3];
        mesh->getTriPoints( f, v );
        if ( !includeBackfaces )
        {
            const auto n = cross( v[1] - v[0], v[2] - v[0] );
            if ( dot( n, dirToCamera( mesh->triCenter( f ) ) ) < 0 )
                return;
        }
        Vector3f clip[3];
        Box2f triClipBox;
        int numBehind = 0;
        for ( int i = 0; i < 3; ++i )
        {
            clip[i] = toClipSpace( v[i] );
            triClipBox.include( Vector2f{ clip[i].x, clip[i].y } );
            if ( isBehindCamera( v[i] ) )
                ++numBehind;
        }
        if ( numBehind == 3 )
            return;
        // the projections of the vertices located on both sides of the camera cannot be interpolated
        const bool projectSamples = numBehind > 0;
        if ( projectSamples )
            triClipBox = clipArea;
        triClipBox.intersect( clipArea );
        if ( !triClipBox.valid() )
            return;
        const int maxPixelSpan = ( int ) std::lround( std::max( triClipBox.size().x * width, triClipBox.size().y * height ) / 2 );
        if ( maxPixelSpan < 6 ) // subdivide only triangles larger than 6 pixels in one of dimensions
            return;
        const int steps = std::min( maxPixelSpan / 2, 64 ); // sample over every second pixel
        const float rsteps = 1.0f / steps;
        // no samples on edges
        auto & fragments = tlsFragments.local();
        for ( int ia = 1; ia < steps; ++ia )
            for ( int ib = 1; ia + ib < steps; ++ib )
            {
                int ic = steps - ia - ib;
                const Vector3f p = ia * rsteps * v[0] + ib * rsteps * v[1] + ic * rsteps * v[2];
                const Vector3f cl = projectSamples ? toClipSpace( p ) : ia * rsteps * clip[0] + ib * rsteps * clip[1] + ic * rsteps * clip[2];
                if ( !inSelectedArea( cl ) )
                    continue;
                fragments.push_back( { .p = p, .f = f } );
            }
    } );

    std::vector<Fragment> largeTriFragments;
    size_t totalFrags = 0;
    for ( auto & fragments : tlsFragments )
        totalFrags += fragments.size();
    largeTriFragments.reserve( totalFrags );
    for ( auto & fragments : tlsFragments )
        largeTriFragments.insert( largeTriFragments.end(), fragments.begin(), fragments.end() );

    if ( onlyVisible )
    {
        std::vector<AffineXf3f> xfMeshToOccMesh;
        std::vector<Vector3f> cameraEyes; //relative to mesh
        std::vector<Line3fMesh> lineMeshes;
        xfMeshToOccMesh.emplace_back();
        const auto localCameraPoint = viewport.getLocalCameraPoint();
        cameraEyes.push_back( localXf.inverse()( localCameraPoint ) );
        (void)mesh->getAABBTree(); // build the tree of the rays before the parallel region
        lineMeshes.push_back( Line3fMesh{ .mesh = mesh } );
        if ( occludingMeshes )
        {
            for ( const auto * occ : *occludingMeshes )
            {
                if ( !occ || occ == &obj )
                    continue;
                const auto localToOccMesh = viewport.getLocalXf( occ->worldXf() ).inverse();
                xfMeshToOccMesh.push_back( localToOccMesh * localXf );
                cameraEyes.push_back( localToOccMesh( localCameraPoint ) );
                const auto * occmesh = occ->meshPtr();
                (void)occmesh->getAABBTree();
                lineMeshes.push_back( Line3fMesh{ .mesh = occmesh } );
            }
        }

        tbb::enumerable_thread_specific<std::vector<Line3fMesh>> tlsLineMeshes( std::cref( lineMeshes ) );
        const auto clippingPlane = viewport.getLocalClippingPlane();
        const bool useClipping = obj.globalClippedByPlane( viewport.id );

        auto isPointHidden = [&]( const Vector3f& point ) -> bool
        {
            if ( useClipping && clippingPlane.distance( localXf( point ) ) > 0 )
                return true;

            auto & myLineMeshes = tlsLineMeshes.local();
            assert( myLineMeshes.size() == cameraEyes.size() );
            for ( int i = 0; i < myLineMeshes.size(); ++i )
            {
                auto pointInOcc = xfMeshToOccMesh[i]( point );
                myLineMeshes[i].line = Line3f{ pointInOcc, cameraEyes[i] - pointInOcc };
            }
            return (bool)rayMultiMeshAnyIntersect( myLineMeshes, 0.0f, FLT_MAX );
        };

        BitSetParallelFor( verts, [&] ( VertId vid )
        {
            if ( isPointHidden( mesh->points[vid] ) )
                verts.set( vid, false );
        } );

        ParallelFor( largeTriFragments, [&] ( size_t i )
        {
            auto & frag = largeTriFragments[i];
            if ( isPointHidden( frag.p ) )
                frag.f = FaceId{}; //invalidate
        } );
    }

    auto res = getIncidentFaces( mesh->topology, verts );
    if ( !includeBackfaces )
    {
        BitSetParallelFor( res, [&] ( FaceId f )
        {
            const auto& n = mesh->dirDblArea( f ); // non-unit norm (unnormalized)
            if ( dot( n, dirToCamera( mesh->triCenter( f ) ) ) < 0.f )
                res.set( f, false );
        } );
    }
    for ( auto & frag : largeTriFragments )
        if ( frag.f )
            res.set( frag.f );

    return res;
}

void appendGPUVisibleFaces( const Viewport& viewport, const BitSet& pixBs, 
    const std::vector<std::shared_ptr<ObjectMesh>>& objects, 
    std::vector<FaceBitSet>& visibleFaces, bool includeBackfaces /*= true */ )
{
    auto gpuPickerVisibleFaces = viewport.findVisibleFaces( pixBs );
    for ( int i = 0; i < objects.size(); ++i )
    {
        const auto& selMesh = objects[i];
        auto it = gpuPickerVisibleFaces.find( selMesh );
        if ( it == gpuPickerVisibleFaces.end() )
            continue;
        if ( !includeBackfaces )
        {
            const auto localXf = viewport.getLocalXf( selMesh->worldXf() );
            const auto dirToCamera = makeDirToCamera( viewport, localXf );
            BitSetParallelFor( it->second, [&] ( FaceId f )
            {
                auto n = selMesh->meshPtr()->dirDblArea( f );
                if ( dot( n, dirToCamera( selMesh->meshPtr()->triCenter( f ) ) ) < 0 )
                    it->second.set( f, false );
            } );
        }
        visibleFaces[i] |= it->second;
    }
}

VertBitSet findVertsInViewportArea( const Viewport& viewport, const BitSet& pixBs, const ObjectPoints& obj,
                                    bool includeBackfaces /*= true */, bool onlyVisible /*= false */ )
{
    if ( pixBs.none() )
        return {};

    const auto* pointCloud = obj.pointCloudPtr();
    const auto& vpRect = viewport.getViewportRect();
    // not in world space, where the points far from its origin are rounded
    const auto localXf = viewport.getLocalXf( obj.worldXf() );
    const auto dirToCamera = makeDirToCamera( viewport, localXf );

    auto toClipSpace = [&]( const Vector3f& objPoint )
    {
        return viewport.projectLocalToClipSpace( localXf( objPoint ) );
    };

    auto width = MR::width( vpRect );
    auto height = MR::height( vpRect );

    auto inSelectedArea = [&]( const Vector3f& clipSpacePoint )
    {
        if ( clipSpacePoint[0] < -1.f || clipSpacePoint[0] > 1.f || clipSpacePoint[1] < -1.f || clipSpacePoint[1] > 1.f )
            return false;
        if ( clipSpacePoint[2] > 1.f ) // beyond the far plane, or behind the camera in perspective mode
            return false;
        auto x = std::lround( ( clipSpacePoint[0] / 2.f + 0.5f ) * width );
        auto y = std::lround( ( -clipSpacePoint[1] / 2.f + 0.5f ) * height );
        return pixBs.test( x + y * long( width ) );
    };

    // find all verts inside
    auto verts = pointCloud->validPoints;
    const auto& normals = pointCloud->normals;
    const bool excludeBackface = !includeBackfaces && normals.size() >= pointCloud->points.size();
    const auto clippingPlane = viewport.getLocalClippingPlane();
    BitSetParallelFor( verts, [&]( VertId i )
    {
        if ( !inSelectedArea( toClipSpace( pointCloud->points[i] ) ) )
            verts.set( i, false );
        else if ( excludeBackface )
        {
            if ( dot( normals[i], dirToCamera( pointCloud->points[i] ) ) < 0 )
                verts.set( i, false );
        }
        if ( onlyVisible && obj.globalClippedByPlane( viewport.id ) &&
            clippingPlane.distance( localXf( pointCloud->points[i] ) ) > 0 )
        {
            verts.set( i, false );
        }
    } );

    return verts;
}

}
