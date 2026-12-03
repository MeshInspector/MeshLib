#include "MRFixSelfIntersections.h"
#include "MRMesh.h"
#include "MRMeshCollide.h"
#include "MRExpandShrink.h"
#include "MRRegionBoundary.h"
#include "MRMeshFillHole.h"
#include "MRMeshFixer.h"
#include "MRMeshRelax.h"
#include "MRMeshComponents.h"
#include "MRMeshSubdivide.h"
#include "MRMeshBoolean.h"
#include "MRRingIterator.h"
#include "MRUnionFind.h"
#include "MRParallelFor.h"
#include "MRTimer.h"
#include "MRBox.h"
#include "MRMapOrHashMap.h"
#include "MRPch/MRSpdlog.h"
#include <algorithm>
#include <optional>

namespace MR
{
namespace SelfIntersections
{

Expected<FaceBitSet> getFaces( const Mesh& mesh, bool touchIsIntersection, ProgressCallback cb )
{
    auto [faceToRegionMap, componentsCount] = MeshComponents::getAllComponentsMap(
        { mesh }, MeshComponents::FaceIncidence::PerEdge );
    return findSelfCollidingTrianglesBS( mesh, cb, &faceToRegionMap, touchIsIntersection );
}

// Helper function to fix self-intersections on part of mesh
static Expected<void> doFix( Mesh& mesh, FaceBitSet& part, const Settings& settings,
    int expandSize,
    FaceBitSet& accumBadFaces,
    ProgressCallback cb );

// TODO: finish implementation
Expected<void> fixOld( Mesh& mesh, const Settings& settings )
{
    Settings currentSettings = settings;
    if ( currentSettings.subdivideEdgeLen <= 0.0f )
        currentSettings.subdivideEdgeLen = mesh.averageEdgeLength();

    // Examine current state
    float progress = 0.1f, endProgress = 0.9f;
    auto faceToRegionMap = MeshComponents::getAllComponentsMap( { mesh }, MeshComponents::FaceIncidence::PerEdge ).first;
    auto res = findSelfCollidingTrianglesBS( mesh,
        subprogress( settings.callback, 0.0f, progress ),
        &faceToRegionMap, currentSettings.touchIsIntersection );
    if ( !res.has_value() )
        return unexpected( res.error() );
    FaceBitSet badFaces = std::move( res.value() );

    // Split mesh into separate component and possibly separate areas
    FaceBitSet maxFaces = badFaces;
    expand( mesh.topology, maxFaces, currentSettings.maxExpand );
    std::vector<FaceBitSet> regions = MeshComponents::getAllComponents( { mesh, &maxFaces } );
    spdlog::info( "SelfIntersections::fix: working on {} regions", int( regions.size() ) );

    // Handle areas
    badFaces.reset();
    float progressStep = ( endProgress - progress ) / regions.size();
    for ( FaceBitSet &region : regions ) // Regions are updated in process
    {
        float progressSubStep = progressStep / currentSettings.maxExpand;
        for ( int expandSize = 1; expandSize <= currentSettings.maxExpand; expandSize++ )
        {
            region &= mesh.topology.getValidFaces(); // Ensure bit set is valid, just in case
            auto fixRes = doFix( mesh, region, currentSettings,
                         expandSize,
                         badFaces,
                         subprogress( settings.callback, progress, progress + progressSubStep ) );
            if ( true )
                return {};
            if ( !fixRes )
                return fixRes;
            progress += progressSubStep;
        }
    }

    // Handle global self-intersections (bridge-like between areas)
    if ( settings.method == Settings::Method::Relax )
        return {};
    faceToRegionMap = MeshComponents::getAllComponentsMap( { mesh }, MeshComponents::FaceIncidence::PerEdge ).first;
    res = findSelfCollidingTrianglesBS( mesh,
        subprogress( settings.callback, endProgress, 1.0f ),
        &faceToRegionMap, settings.touchIsIntersection );
    if ( !res.has_value() )
        return unexpected( res.error() );
    badFaces = res.value() - badFaces; // Exclude incurable faces
    expand( mesh.topology, badFaces, 1 );
    // Just clear regions and fill holes
    std::vector<EdgeLoop> boundary = findRightBoundary( mesh.topology, &badFaces );
    mesh.topology.deleteFaces( badFaces );
    for ( const EdgeLoop& loop : boundary )
    {
        if ( std::all_of( loop.begin(), loop.end(),
            [&] ( EdgeId e ) { return mesh.topology.isLeftInRegion( e ); } ) )
        {
            if ( mesh.topology.left( loop.front().sym() ) )
                // Invalid loop, ignoring
                continue;
            fillHole( mesh, loop.front().sym(), { .metric = getMinAreaMetric( mesh ) } );
        }
    }

    return {};
}

// fixes the self-intersections of the mesh by selfBoolean, which cuts only the contours not reaching a boundary: so the holes
// that they can reach are filled first, and the fill faces are removed after the cut; the connected components of the mesh
// with faces in one part of the result are taken as one, and of all parts of the result made of its faces only the one
// with the largest absolute volume is kept, measured with the fill faces, or the one with the largest area without them
// if holes are left in its parts
static Expected<void> fixBySelfBoolean( Mesh& mesh, const Settings& settings )
{
    MR_TIMER;
    auto bad = findSelfCollidingTrianglesBS( mesh, subprogress( settings.callback, 0.0f, 0.2f ) );
    if ( !bad )
        return unexpected( std::move( bad.error() ) );
    if ( bad->none() )
    {
        if ( settings.new2Old )
        {
            settings.new2Old->resize( mesh.topology.faceSize() );
            for ( auto f : mesh.topology.getValidFaces() )
                ( *settings.new2Old )[f] = f;
        }
        return {};
    }

    // only the holes with self-intersecting faces along them are filled, then the holes that the new fills reach, and so on;
    // a hole is filled with the triangles from its edges to a vertex away from it and from the faces along it (a fill towards them
    // would cut them off): where the intersecting parts of the mesh reach the holes,
    // the holes overlap or cross themselves, and such fills cross one another and themselves along lines, while the fills
    // in the surfaces of the holes would overlap; the holes are filled in a copy made at the first fill, so that the mesh
    // stays as it is on failure
    std::optional<Mesh> filled;
    FaceBitSet fill;
    for ( auto holes = mesh.topology.findHoleRepresentiveEdges(); !holes.empty(); )
    {
        const auto numHoles = holes.size();
        std::erase_if( holes, [&] ( EdgeId e )
        {
            const Mesh& m = filled ? *filled : mesh;
            bool reached = false;
            Vector3f away; // from the faces along the hole
            for ( auto x : leftRing( m.topology, e ) )
            {
                const auto r = m.topology.right( x );
                reached = reached || contains( *bad, r );
                away += m.edgeCenter( x ) - m.triCenter( r );
            }
            if ( reached )
            {
                // as far from the hole as the radius of a circle with its perimeter, on the side without the faces
                auto dir = m.holeDirArea( e );
                if ( dir.lengthSq() == 0 ) // e.g. two edges between the same vertices
                    dir = Vector3d( away );
                auto shift = Vector3f( dir.normalized() * ( m.holePerimeter( e ) / ( 2 * PI ) ) );
                if ( dot( shift, away ) < 0 )
                    shift = -shift;
                if ( !filled )
                    filled.emplace( mesh );
                filled->points[fillHoleTrivially( *filled, e, &fill )] += shift;
            }
            return reached;
        } );
        if ( holes.size() == numHoles )
            break;
        filled->invalidateCaches();
        bad = findSelfCollidingTrianglesBS( *filled, subprogress( settings.callback, 0.2f, 0.2f ) );
        if ( !bad )
            return unexpected( std::move( bad.error() ) );
    }

    const Mesh& cut = filled ? *filled : mesh;
    const auto [before, numBefore] = MeshComponents::getAllComponentsMap( cut );
    FaceMap new2Old;
    auto res = selfBoolean( cut, &new2Old );
    if ( !res )
        return unexpected( std::move( res.error() ) );
    if ( !reportProgress( settings.callback, 0.9f ) )
        return unexpectedOperationCanceled();
    const auto [after, numAfter] = MeshComponents::getAllComponentsMap( *res );
    const auto& valid = res->topology.getValidFaces();

    // a component of the mesh with faces in each part of the result, and the components with faces in one part united;
    // the areas of the parts without the fill faces, and their volumes (times 6) with them
    UnionFind<RegionId> joined( numBefore );
    Vector<RegionId, RegionId> origin( numAfter ), largest( numBefore );
    Vector<double, RegionId> areas( numAfter ), volumes( numAfter );
    for ( auto f : valid )
    {
        const auto a = after[f];
        if ( auto& o = origin[a]; o )
            joined.unite( o, before[new2Old[f]] );
        else
            o = before[new2Old[f]];
        if ( !fill.test( new2Old[f] ) )
            areas[a] += res->area( f );
        const auto [p0, p1, p2] = res->getTriPoints( f );
        volumes[a] += mixed( Vector3d( p0 ), Vector3d( p1 ), Vector3d( p2 ) );
    }
    RegionBitSet open( numBefore ); // the united components with holes: an open sheet has almost no volume, so their parts are compared by area
    for ( auto e : res->topology.findHoleRepresentiveEdges() )
        open.set( joined.find( origin[after[res->topology.right( e )]] ) );
    for ( RegionId a( 0 ); a < origin.endId(); ++a )
    {
        const auto j = joined.find( origin[a] );
        const auto& size = open.test( j ) ? areas : volumes;
        if ( auto& l = largest[j]; !l || std::abs( size[a] ) > std::abs( size[l] ) )
            l = a;
    }

    FaceBitSet del( res->topology.faceSize() );
    for ( auto f : valid )
        if ( fill.test( new2Old[f] ) || largest[joined.find( origin[after[f]] )] != after[f] )
            del.set( f );
    res->deleteFaces( del );
    mesh = std::move( *res );
    if ( settings.new2Old )
        *settings.new2Old = std::move( new2Old );
    reportProgress( settings.callback, 1.0f );
    return {};
}

// fixes every connected component with self-intersections in its own copy (see fixBySelfBoolean) and replaces it with the result;
// the collisions between different components stay
static Expected<void> fixComponentsBySelfBoolean( Mesh& mesh, const Settings& settings )
{
    MR_TIMER;
    const auto [compMap, numComps] = MeshComponents::getAllComponentsMap( mesh );
    auto bad = findSelfCollidingTrianglesBS( mesh, subprogress( settings.callback, 0.0f, 0.2f ), &compMap );
    if ( !bad )
        return unexpected( std::move( bad.error() ) );
    std::vector<RegionId> ids; // of the components with self-intersections
    RegionBitSet colliding( numComps );
    for ( auto f : *bad )
        if ( !colliding.test_set( compMap[f] ) )
            ids.push_back( compMap[f] );

    FaceMap new2Old; // the faces that are not fixed map to themselves
    if ( settings.new2Old )
    {
        new2Old.resize( mesh.topology.faceSize() );
        for ( auto f : mesh.topology.getValidFaces() )
            new2Old[f] = f;
    }
    if ( ids.empty() )
    {
        if ( settings.new2Old )
            *settings.new2Old = std::move( new2Old );
        return {};
    }

    FaceBitSet del( mesh.topology.faceSize() ); // the faces of these components
    for ( auto f : mesh.topology.getValidFaces() )
        if ( colliding.test( compMap[f] ) )
            del.set( f );
    const auto comps = MeshComponents::getAllComponentsFaces( compMap, numComps, del );
    std::vector<Mesh> fixed( ids.size() );
    std::vector<FaceMapOrHashMap> comp2orig( ids.size() );
    std::vector<FaceMap> fixed2comp( ids.size() );
    const auto sp = subprogress( settings.callback, 0.2f, 0.9f );
    TbbThreadMutex reporterMutex;
    std::atomic<bool> canceled{ false }, hadError{ false };
    std::atomic<size_t> finished{ 0 };
    std::string firstError;
    ParallelFor( fixed, [&] ( size_t i )
    {
        if ( canceled.load( std::memory_order_relaxed ) )
            return;
        const auto reporterLock = reporterMutex.tryLock(); // only the calling thread reports: the progress of its component and the finished ones
        const auto cb = [&] ( float p )
        {
            if ( reporterLock && !reportProgress( sp, ( float( finished.load( std::memory_order_relaxed ) ) + p ) / float( ids.size() ) ) )
                canceled.store( true, std::memory_order_relaxed );
            return !canceled.load( std::memory_order_relaxed );
        };
        FaceBitSet compFaces( mesh.topology.faceSize() );
        comps.setComponentBits( ids[i], compFaces );
        fixed[i] = mesh.cloneRegion( compFaces, false, { .tgt2srcFaces = settings.new2Old ? &comp2orig[i] : nullptr } );
        auto res = fixBySelfBoolean( fixed[i], { .method = Settings::Method::SelfBoolean, .callback = cb,
            .new2Old = settings.new2Old ? &fixed2comp[i] : nullptr } );
        finished.fetch_add( 1, std::memory_order_relaxed );
        if ( bool expected = false; !res && hadError.compare_exchange_strong( expected, true ) )
            firstError = std::move( res.error() );
    } );
    if ( canceled ) // before the errors: the canceled fixes return one too
        return unexpectedOperationCanceled();
    if ( hadError )
        return unexpected( std::move( firstError ) );

    if ( ids.size() == size_t( numComps ) )
        mesh = Mesh(); // no component stays, so the fixed ones are added from the first id
    else
        mesh.deleteFaces( del );
    for ( size_t i = 0; i < fixed.size(); ++i )
    {
        FaceMapOrHashMap fixed2new;
        mesh.addMesh( fixed[i], { .src2tgtFaces = &fixed2new } );
        if ( !settings.new2Old )
            continue;
        new2Old.resize( mesh.topology.faceSize() );
        for ( auto f : fixed[i].topology.getValidFaces() )
            new2Old[( *fixed2new.getMap() )[f]] = ( *comp2orig[i].getMap() )[fixed2comp[i][f]];
    }
    if ( settings.new2Old )
        *settings.new2Old = std::move( new2Old );
    reportProgress( settings.callback, 1.0f );
    return {};
}

Expected<void> fix( Mesh& mesh, const Settings& settings )
{
    MR_TIMER;

    if ( !reportProgress( settings.callback, 0.0f ) )
        return unexpectedOperationCanceled();

    if ( settings.method == Settings::Method::SelfBoolean )
        return settings.perComponent ? fixComponentsBySelfBoolean( mesh, settings ) : fixBySelfBoolean( mesh, settings );

    if ( settings.touchIsIntersection )
    {
        auto faceToRegionMap = MeshComponents::getAllComponentsMap( { mesh } ).first;
        auto res = findSelfCollidingTrianglesBS( mesh,
                                                 subprogress( settings.callback, 0.0f, 0.2f ),
                                                 &faceToRegionMap, settings.touchIsIntersection );

        if ( !res.has_value() )
            return unexpected( std::move( res.error() ) );
        if ( res->none() )
            return {};

        FixMeshDegeneraciesParams fdParams;
        fdParams.maxDeviation = mesh.getBoundingBox().diagonal() * 1e-4f;
        fdParams.tinyEdgeLength = fdParams.maxDeviation * 0.1f;

        // do not subdivide if it is explicitly forbidden by user
        fdParams.mode = FixMeshDegeneraciesParams::Mode::Decimate;
        if ( settings.subdivideEdgeLen < FLT_MAX )
            fdParams.mode = FixMeshDegeneraciesParams::Mode::Remesh;

        fdParams.cb = subprogress( settings.callback, 0.2f, 0.3f );
        auto fdRes = fixMeshDegeneracies( mesh, fdParams );
        if ( !fdRes.has_value() )
            return fdRes;
    }

    auto faceToRegionMap = MeshComponents::getAllComponentsMap( { mesh } ).first;

    if ( !reportProgress( settings.callback, 0.3f ) )
        return unexpectedOperationCanceled();

    auto res = findSelfCollidingTrianglesBS( mesh,
                                             subprogress( settings.callback, 0.3f, 0.5f ),
                                             &faceToRegionMap, settings.touchIsIntersection );
    if ( !res.has_value() )
        return unexpected( res.error() );

    if ( res->none() )
        return {};

    expand( mesh.topology, *res, std::max( settings.maxExpand, 1 ) );

    Settings currentSettings = settings;
    if ( currentSettings.subdivideEdgeLen < FLT_MAX )
    {
        auto box = mesh.computeBoundingBox( &res.value() );
        if ( currentSettings.subdivideEdgeLen <= 0.0f )
            currentSettings.subdivideEdgeLen = box.valid() ? box.diagonal() * 1e-2f : mesh.getBoundingBox().diagonal() * 1e-4f;

        SubdivideSettings ssettings;
        ssettings.region = &res.value();
        ssettings.maxEdgeLen = currentSettings.subdivideEdgeLen;
        ssettings.maxEdgeSplits = 1000;
        ssettings.maxDeviationAfterFlip = ssettings.maxEdgeLen;
        ssettings.criticalAspectRatioFlip = FLT_MAX;
        ssettings.progressCallback = subprogress( settings.callback, 0.5f, 0.6f );
        subdivideMesh( mesh, ssettings );
    }

    if ( !reportProgress( settings.callback, 0.6f ) )
        return unexpectedOperationCanceled();

    faceToRegionMap = MeshComponents::getAllComponentsMap( { mesh } ).first;

    if ( !reportProgress( settings.callback, 0.65f ) )
        return unexpectedOperationCanceled();

    res = findSelfCollidingTrianglesBS( MeshPart( mesh, &res.value() ),
                                        subprogress( settings.callback, 0.65f, 0.85f ),
                                        &faceToRegionMap,settings.touchIsIntersection );

    if ( !res.has_value() )
        return unexpected( res.error() );

    if ( settings.maxExpand > 0 )
        expand( mesh.topology, *res, settings.maxExpand );

    if ( settings.method == Settings::Method::Relax )
    {
        auto verts = getIncidentVerts( mesh.topology, *res );

        if ( !reportProgress( settings.callback, 0.85f ) )
            return unexpectedOperationCanceled();
        MeshRelaxParams params;
        params.iterations = settings.relaxIterations;
        params.region = &verts;
        if ( !relax( mesh, params, subprogress( settings.callback, 0.85f, 1.0f ) ) )
            return unexpectedOperationCanceled();
    }
    else
    {
        auto boundaryEdges = mesh.topology.findLeftBdEdges();
        Mesh patchRefMesh;
        if ( settings.mimicPatch )
            patchRefMesh.addMeshPart( { mesh,&*res } );
        mesh.topology.deleteFaces( *res );
        mesh.topology.deleteFaces( findHoleComplicatingFaces( mesh ) );
        mesh.invalidateCaches();
        auto holes = findRightBoundary( mesh.topology );

        if ( !reportProgress( settings.callback, 0.85f ) )
            return unexpectedOperationCanceled();

        auto sp = subprogress( settings.callback, 0.85f, 0.95f );
        for ( int i = 0; i < holes.size(); ++i )
        {
            bool outerBounds = false;
            for ( auto e : holes[i] )
            {
                if ( boundaryEdges.test( e ) )
                {
                    outerBounds = true;
                    break;
                }
            }
            if ( outerBounds )
                continue; // part of mesh boundary

            // Fill hole
            // MultipleEdgesResolveMode::Simple should be enough after deleting findHoleComplicatingFaces(...)
            // But if multiple edges appear often, could be changed to MultipleEdgesResolveMode::Strong
            FillHoleParams fhParams;
            if ( settings.mimicPatch )
            {
                fhParams.metric = mixMetrics(
                    getMinAreaMetric( mesh ), getCloseSurfaceFillMetric( mesh, patchRefMesh ),
                    [] ( double a, double b )->double
                    {
                        return a + 1000.0 * b;
                    } );
            }
            else
            {
                fhParams.metric = getMinAreaMetric( mesh );
            }
            fhParams.multipleEdgesResolveMode = FillHoleParams::MultipleEdgesResolveMode::Simple;
            fillHole( mesh, holes[i].front(), fhParams );

            if ( !reportProgress( sp, float( i + 1 ) / float( holes.size() ) ) )
                return unexpectedOperationCanceled();
        }

        if ( !reportProgress( settings.callback, 1.0f ) )
            return unexpectedOperationCanceled();
    }
    return {};
}

// Helper function to find own self-intersections on a mesh part
static Expected<FaceBitSet> findSelfCollidingTrianglesBSForPart( Mesh& mesh, const FaceBitSet& part, ProgressCallback cb, bool touchIsIntersection )
{
    FaceMapOrHashMap tgt2srcFaces;
    PartMapping mapping;
    mapping.tgt2srcFaces = &tgt2srcFaces;
    Mesh partMesh = mesh.cloneRegion( part, false, mapping );
    // Faster than searching in mesh part due to AABB tree rebuild
    auto res = findSelfCollidingTrianglesBS( { partMesh }, cb, nullptr, touchIsIntersection );
    if ( !res.has_value() )
        return unexpected( res.error() );
    FaceBitSet result( mesh.topology.lastValidFace() + 1 );
    if ( auto map = tgt2srcFaces.getMap() )
    {
        for ( FaceId f : *res )
            result.set( (*map)[f] );
    }
    else
        assert( false );
    return result;
}

static Expected<void> doFix( Mesh &mesh, FaceBitSet &part, const Settings & settings,
    int expandSize,
    FaceBitSet& accumBadFaces,
    ProgressCallback cb )
{
    // Find colliding triangles
    float progress = 0.1f, endProgress = 0.9f;
    auto res = findSelfCollidingTrianglesBSForPart( mesh, part, 
        subprogress( cb, 0.0f, progress ), settings.touchIsIntersection );
    if ( !res.has_value() )
        return unexpected( res.error() );
    // Get area around colliding triangles
    FaceBitSet facesAround = std::move( res.value() );
    if ( facesAround.empty() )
        return {};
    expand( mesh.topology, facesAround, expandSize );
    // Iterate through regions around colliding triangles
    std::vector<FaceBitSet> regions = MeshComponents::getAllComponents( { mesh, &facesAround } );
    float progressStep = ( endProgress - progress ) / regions.size();
    for ( const FaceBitSet &region : regions )
    {
        if ( !reportProgress( cb, progress ) )
            return unexpectedOperationCanceled();
        progress += progressStep;

        std::vector<EdgeLoop> boundary = findLeftBoundary( mesh.topology, &region );
        if ( boundary.empty() )
        {
            // Small separate component
            mesh.topology.deleteFaces( region );
            part &= mesh.topology.getValidFaces();
            mesh.invalidateCaches();
            continue;
        }
        bool isRegionOnBorder = std::any_of( boundary.begin(), boundary.end(),
            [&] ( EdgeLoop& loop )
            {
                // Check if loop touches mesh border (but exclude `region` inner holes)
                size_t countOnBorder = std::count_if( loop.begin(), loop.end(),
                        [&] ( EdgeId e ) { return !mesh.topology.isLeftInRegion( e.sym() ); } );
                return countOnBorder != 0 && countOnBorder != loop.size();
            } );
        if ( isRegionOnBorder || settings.method == Settings::Method::Relax )
        {
            // Region is on border, cannot use fillHole
            VertBitSet verts = getIncidentVerts( mesh.topology, region );
            // Do not touch mesh border
            for ( EdgeLoop &loop: boundary )
                for ( EdgeId e : loop )
                    if ( !mesh.topology.isLeftInRegion( e.sym() ) )
                    {
                        verts.reset( mesh.topology.org( e ) );
                        verts.reset( mesh.topology.dest( e ) );
                    }
            // Try fixing by relax
            relax( mesh, { { settings.relaxIterations, &verts } } );
        }
        else
        {
            // Inner region - fill hole
            mesh.topology.deleteFaces( region );
            part &= mesh.topology.getValidFaces();
            mesh.invalidateCaches();

            for ( EdgeLoop& loop : boundary )
            {
                if ( mesh.topology.left( loop.front().sym() ) )
                    // Invalid loop, ignoring
                    continue;
                FaceBitSet newFaces;
                fillHole( mesh, loop.front(), {
                    .metric = getMinAreaMetric( mesh ),
                    .outNewFaces = &newFaces } );

                VertBitSet newVerts;
                SubdivideSettings subdivideSettings;
                subdivideSettings.maxEdgeLen = settings.subdivideEdgeLen;
                subdivideSettings.maxEdgeSplits = 1000000;
                subdivideSettings.region = &newFaces;
                subdivideSettings.newVerts = &newVerts;
                subdivideMesh( mesh, subdivideSettings );
                part |= newFaces;

                relax( mesh, { { 3, &newVerts } } );
            }
        }
        mesh.invalidateCaches();
    }
    // Find resulting self-intersections
    res = findSelfCollidingTrianglesBSForPart( mesh, part,
        subprogress( cb, endProgress, 1.0 ), settings.touchIsIntersection );
    if ( !res.has_value() )
        return unexpected( res.error() );
    accumBadFaces |= res.value();
    return {};
}

}
}
