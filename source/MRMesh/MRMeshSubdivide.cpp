#include "MRMeshSubdivide.h"
#include "MRMesh.h"
#include "MREdgeIterator.h"
#include "MRRingIterator.h"
#include "MRMeshDelone.h"
#include "MRBitSet.h"
#include "MRTimer.h"
#include "MRMeshBuilder.h"
#include "MRTriMath.h"
#include "MRPositionVertsSmoothly.h"
#include "MRRegionBoundary.h"
#include "MRBitSetParallelFor.h"
#include "MRParallelFor.h"
#include "MRBuffer.h"
#include "MRObjectMesh.h"
#include "MRMeshSubdivideCallbacks.h"
#include <queue>
#include "MRMeshNormals.h"

namespace MR
{

struct EdgeLength
{
    UndirectedEdgeId edge;
    float lenSq; // at the moment the edge was put in the queue
    EdgeLength( UndirectedEdgeId edge = {}, float lenSq = 0 ) : edge( edge ), lenSq( lenSq ) {}
    EdgeLength( NoInit ) : edge( noInit ) {}
    explicit operator bool() const { return edge.valid(); }
    friend bool operator < ( const EdgeLength & a, const EdgeLength & b ) { return std::tie( a.lenSq, a.edge ) < std::tie( b.lenSq, b.edge ); }
};

int subdivideMesh( Mesh & mesh, const SubdivideSettings & settings )
{
    MR_TIMER;
    assert( !settings.onlyNearNotFlippable || settings.notFlippable );
    const float maxEdgeLenSq = sqr( settings.maxEdgeLen );
    Mesh original;
    if ( settings.projectOnOriginalMesh )
        original = mesh;

    // region is changed during subdivision,
    // so if it has invalid faces (they can become valid later) some collisions can occur
    // better to filter valid faces in first step
    if ( settings.region )
        *settings.region &= mesh.topology.getValidFaces();

    FaceBitSet aboveMaxTriAspectRatio, aboveMaxSplittableTriAspectRatio;
    if ( settings.maxTriAspectRatio >= 1 )
        aboveMaxTriAspectRatio.resize( mesh.topology.faceSize(), false );
    if ( settings.maxSplittableTriAspectRatio < FLT_MAX )
        aboveMaxSplittableTriAspectRatio.resize( mesh.topology.faceSize(), false );

    if ( !aboveMaxTriAspectRatio.empty() || !aboveMaxSplittableTriAspectRatio.empty() )
    {
        BitSetParallelFor( mesh.topology.getFaceIds( settings.region ), [&]( FaceId f )
        {
            const auto a = mesh.triangleAspectRatio( f );
            if ( !aboveMaxTriAspectRatio.empty() && a > settings.maxTriAspectRatio )
                aboveMaxTriAspectRatio.set( f );
            if ( !aboveMaxSplittableTriAspectRatio.empty() && a > settings.maxSplittableTriAspectRatio )
                aboveMaxSplittableTriAspectRatio.set( f );
        } );
    }
    auto numAboveMax = aboveMaxTriAspectRatio.count();

    VertNormals ns;
    if ( settings.curvaturePriority > 0 )
        ns = computePerVertPseudoNormals( mesh );

    auto calcEdgeLenSq = [&]( UndirectedEdgeId ue )
    {
        EdgeId e( ue );
        auto o = mesh.topology.org( e );
        auto d = mesh.topology.dest( e );
        float lenSq = distanceSq( mesh.points[o], mesh.points[d] );
        if ( settings.curvaturePriority > 0 )
            lenSq *= 1 + settings.curvaturePriority * distanceSq( ns[o], ns[d] );
        return lenSq;
    };

    // vertices incident to notFlippable edges, updated on their splits (notFlippable edges are never flipped)
    VertBitSet notFlippableEnds;
    if ( settings.onlyNearNotFlippable && settings.notFlippable )
        notFlippableEnds = getIncidentVerts( mesh.topology, *settings.notFlippable );

    auto isNearNotFlippable = [&]( EdgeId e )
    {
        const auto & t = mesh.topology;
        if ( notFlippableEnds.test( t.org( e ) ) || notFlippableEnds.test( t.dest( e ) ) )
            return true;
        if ( t.left( e ) && notFlippableEnds.test( t.dest( t.next( e ) ) ) )
            return true;
        if ( t.right( e ) && notFlippableEnds.test( t.dest( t.prev( e ) ) ) )
            return true;
        return false;
    };

    auto getQueueElem = [&]( UndirectedEdgeId ue )
    {
        EdgeLength x;
        EdgeId e( ue );
        if ( settings.subdivideBorder ? !mesh.topology.isInnerOrBdEdge( e, settings.region )
                                      : !mesh.topology.isInnerEdge( e, settings.region ) )
            return x;
        if ( settings.onlyNearNotFlippable && !isNearNotFlippable( e ) )
            return x;
        const float lenSq = calcEdgeLenSq( ue );
        if ( lenSq < maxEdgeLenSq )
            return x;
        if ( !aboveMaxSplittableTriAspectRatio.empty() )
        {
            if ( auto f = mesh.topology.left( e ); f && aboveMaxSplittableTriAspectRatio.test( f ) )
                return x;
            if ( auto f = mesh.topology.right( e ); f && aboveMaxSplittableTriAspectRatio.test( f ) )
                return x;
        }
        x.edge = ue;
        x.lenSq = lenSq;
        return x;
    };

    Vector<EdgeLength, UndirectedEdgeId> evec;
    evec.resizeNoInit( mesh.topology.undirectedEdgeSize() );
    ParallelFor( evec, [&]( UndirectedEdgeId ue )
    {
        EdgeLength x;
        if ( !mesh.topology.isLoneEdge( ue ) )
            x = getQueueElem( ue );
        evec[ue] = x;
    } );
    erase_if( evec, []( const EdgeLength & x ) { return !x; } );
    std::priority_queue<EdgeLength, decltype( evec )::StdVector> queue( std::less<EdgeLength>(), std::move( evec.vec ) );

    if ( settings.progressCallback && !settings.progressCallback( 0.25f ) )
        return 0;

    mesh.invalidateCaches();

    int splitsDone = 0;
    int lastProgressSplitsDone = 0;
    VertBitSet newVerts;
    ProgressCallback notSmoothProgress = subprogress( settings.progressCallback, 0.25f, settings.smoothMode ? 0.75f : 1.0f );
    ProgressCallback whileProgress  =  subprogress( notSmoothProgress, 0.0f, settings.projectOnOriginalMesh ? 0.75f : 1.0f );
    while ( splitsDone < settings.maxEdgeSplits && !queue.empty() )
    {
        if ( settings.maxTriAspectRatio >= 1 && numAboveMax <= 0 )
            break;
        if ( settings.progressCallback && splitsDone >= 1000 + lastProgressSplitsDone )
        {
            if ( !whileProgress( float( splitsDone ) / settings.maxEdgeSplits ) )
                return 0;
            lastProgressSplitsDone = splitsDone;
        }

        const auto el = queue.top();
        const EdgeId e = el.edge;
        queue.pop();

        if ( el.lenSq != calcEdgeLenSq( el.edge ) )
            continue; // outdated record in the queue

        if ( settings.onlyNearNotFlippable && !isNearNotFlippable( e ) )
            continue; // flips could move the edge away from notFlippable edges

        if ( settings.beforeEdgeSplit && !settings.beforeEdgeSplit( e ) )
            continue;

        const auto e1 = mesh.splitEdge( e, mesh.edgeCenter( e ), settings.region );
        const auto newVertId = mesh.topology.org( e );
        if ( settings.curvaturePriority > 0 )
            ns.autoResizeSet( newVertId, ( ns[mesh.topology.org( e1 )] + ns[mesh.topology.dest( e )] ).normalized() );

        // in smooth mode remember all new inner vertices to reposition them at the end
        if ( ( settings.smoothMode || settings.projectOnOriginalMesh ) && mesh.topology.left( e ) && mesh.topology.right( e ) )
            newVerts.autoResizeSet( newVertId );

        if ( settings.newVerts )
            settings.newVerts->autoResizeSet( newVertId );
        if ( settings.onVertCreated )
            settings.onVertCreated( newVertId );
        if ( settings.onEdgeSplit )
            settings.onEdgeSplit( e1, e );
        if ( settings.maintainRegion )
        {
            if ( contains( *settings.maintainRegion, mesh.topology.left( e ) ) )
                settings.maintainRegion->autoResizeSet( mesh.topology.left( e1 ) );
            if ( contains( *settings.maintainRegion, mesh.topology.right( e ) ) )
                settings.maintainRegion->autoResizeSet( mesh.topology.right( e1 ) );
        }
        bool splitNotFlippable = false;
        if ( settings.notFlippable && settings.notFlippable->test( e.undirected() ) )
        {
            settings.notFlippable->autoResizeSet( e1.undirected() );
            splitNotFlippable = true;
            if ( settings.onlyNearNotFlippable )
                notFlippableEnds.autoResizeSet( newVertId );
        }
        ++splitsDone;
        makeDeloneOriginRing( mesh, e, {
            .maxDeviationAfterFlip = settings.maxDeviationAfterFlip,
            .maxAngleChange = settings.maxAngleChangeAfterFlip,
            .criticalTriAspectRatio = settings.criticalAspectRatioFlip,
            .region = settings.region,
            .notFlippable = settings.notFlippable } );

        if ( !aboveMaxTriAspectRatio.empty() || !aboveMaxSplittableTriAspectRatio.empty() )
        {
            for ( auto ei : orgRing( mesh.topology, e ) )
            {
                const auto f = mesh.topology.left( ei );
                if ( !MR::contains( settings.region, f ) )
                    continue;
                const auto a = mesh.triangleAspectRatio( f );
                if ( !aboveMaxTriAspectRatio.empty() )
                {
                    const bool v = a > settings.maxTriAspectRatio;
                    if ( v != aboveMaxTriAspectRatio.autoResizeTestSet( f, v ) )
                        v ? ++numAboveMax : --numAboveMax;
                }
                if ( !aboveMaxSplittableTriAspectRatio.empty() )
                {
                    const bool v = a > settings.maxSplittableTriAspectRatio;
                    if ( v != aboveMaxSplittableTriAspectRatio.autoResizeTestSet( f, v ) && !v )
                        if ( auto x = getQueueElem( mesh.topology.prev( ei.sym() ) ) )
                            queue.push( std::move( x ) );
                }
            }
        }

        for ( auto ei : orgRing( mesh.topology, e ) )
        {
            if ( auto x = getQueueElem( ei ) )
                queue.push( std::move( x ) );
            // the edges opposite to new vertex have just become near notFlippable
            if ( settings.onlyNearNotFlippable && splitNotFlippable && mesh.topology.left( ei ) )
                if ( auto x = getQueueElem( mesh.topology.prev( ei.sym() ) ) )
                    queue.push( std::move( x ) );
        }
    }

    if ( settings.projectOnOriginalMesh )
    {
        if ( !BitSetParallelFor( newVerts, [&]( VertId v )
        {
            mesh.points[v] = findProjection( mesh.points[v], original ).proj.point;
        }, subprogress( notSmoothProgress, 0.75f, 1.0f ) ) )
            return 0;
    }

    if ( settings.smoothMode )
    {
        if ( settings.progressCallback && !settings.progressCallback( 0.75f ) )
            return 0;
        if ( settings.minSharpDihedralAngle < PI )
        {
            const UndirectedEdgeBitSet creaseUEdges = mesh.findCreaseEdges( settings.minSharpDihedralAngle );
            if ( settings.progressCallback && !settings.progressCallback( 0.76f ) )
                return 0;
            const auto sharpVerts = getIncidentVerts( mesh.topology, creaseUEdges );
            if ( settings.progressCallback && !settings.progressCallback( 0.77f ) )
                return 0;
            positionVertsSmoothly( mesh, newVerts, EdgeWeights::Cotan, VertexMass::Unit, &sharpVerts );
        }
        else
            positionVertsSmoothly( mesh, newVerts, EdgeWeights::Cotan );
    }

    return splitsDone;
}

Expected<Mesh> copySubdividePackMesh( const MeshPart & mp, float voxelSize, const ProgressCallback & cb )
{
    MR_TIMER;
    Mesh subMesh;

    // copy mesh
    if ( mp.region )
        subMesh.addMeshPart( mp );
    else
        subMesh = mp.mesh;
    if ( !reportProgress( cb, 0.25f ) )
        return unexpectedOperationCanceled();

    if ( auto res = subdividePackMesh( subMesh, voxelSize, subprogress( cb, 0.25f, 1.0f ) ); !res )
        return unexpected( std::move( res.error() ) );
    return subMesh;
}

Expected<void> subdividePackMesh( Mesh & mesh, float voxelSize, const ProgressCallback & cb )
{
    MR_TIMER;

    // smaller edge lengths require too much space and time for subdivision,
    // larger edge lengths do not give significant benefits in AABB-tree optimized searches
    const float approxMaxEdgeLen = 5 * voxelSize;

    const auto [subdivideCb, packCb] = splitProgress( cb, 0.65f );
    SubdivideSettings subSettings
    {
        .maxEdgeLen = approxMaxEdgeLen,
        .maxEdgeSplits = int( mesh.area() / sqr( approxMaxEdgeLen ) ),
        // flips are necessary for good triangles in planar regions, but with a larger value here (0.1f)
        // they also happened between the facets of a cylinder, changing its volume by up to 0.5%
        .maxDeviationAfterFlip = 0.03f * voxelSize,
        .progressCallback = subdivideCb
    };
    subdivideMesh( mesh, subSettings );
    if ( !reportProgress( subdivideCb, 1.0f ) )
        return unexpectedOperationCanceled();

    mesh.packOptimally();
    if ( !reportProgress( packCb, 1.0f ) )
        return unexpectedOperationCanceled();

    return {};
}

int subdivideMesh( ObjectMeshData & data, const SubdivideSettings & settings )
{
    MR_TIMER;
    if ( !data.mesh )
    {
        assert( false );
        return 0;
    }

    MeshAttributesToUpdate meshParams;
    if ( !data.uvCoordinates.empty() )
        meshParams.uvCoords = &data.uvCoordinates;
    if ( !data.vertColors.empty() )
        meshParams.colorMap = &data.vertColors;
    if ( !data.texturePerFace.empty() )
        meshParams.texturePerFace = &data.texturePerFace;
    if ( !data.faceColors.empty() )
        meshParams.faceColors = &data.faceColors;

    auto updateAttributesCb = meshOnEdgeSplitAttribute( *data.mesh, meshParams );

    auto subs1 = settings;
    if ( data.selectedFaces.any() )
    {
        if ( subs1.region )
        {
            // given region must not include any face not from current face selection
            assert( subs1.region->is_subset_of( data.selectedFaces ) );
            assert( !subs1.maintainRegion );
            subs1.maintainRegion = &data.selectedFaces;
        }
        else // set face selection as subdivision region
            subs1.region = &data.selectedFaces;
    }

    subs1.onEdgeSplit = [&] ( EdgeId e1, EdgeId e )
    {
        // notFlippable is updated inside subdivideMesh( *data.mesh, subs1 )

        if ( data.selectedEdges.test( e.undirected() ) )
            data.selectedEdges.autoResizeSet( e1.undirected() );

        if ( data.creases.test( e.undirected() ) )
            data.creases.autoResizeSet( e1.undirected() );

        updateAttributesCb( e1, e );
        if ( settings.onEdgeSplit )
            settings.onEdgeSplit( e1, e );
    };

    auto notFlippable = data.selectedEdges | data.creases;
    if ( subs1.notFlippable )
        notFlippable |= *subs1.notFlippable;
    subs1.notFlippable = &notFlippable;

    return subdivideMesh( *data.mesh, subs1 );
}

ObjectMeshData makeSubdividedObjectMeshData( const ObjectMesh & obj, const SubdivideSettings& settings )
{
    MR_TIMER;

    ObjectMeshData data = obj.data();
    if ( !data.mesh )
    {
        assert( false );
        return data;
    }
    // clone mesh as well
    data.mesh = std::make_shared<Mesh>( *data.mesh );
    subdivideMesh( data, settings );
    return data;
}

} // namespace MR
