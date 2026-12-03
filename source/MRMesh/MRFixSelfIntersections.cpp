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
#include "MRParallelFor.h"
#include "MRTimer.h"
#include "MRBox.h"
#include "MRMapOrHashMap.h"
#include "MRPch/MRSpdlog.h"
#include <algorithm>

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

// fixes the self-intersections of one connected component by selfBoolean, which cuts only the contours not reaching a boundary: so the holes
// that they can reach are filled first, and the fill faces are removed after the cut; of the parts of the result only the one with
// the largest absolute volume is kept, measured with the fill faces, which close it; new2Old maps the faces of the result to the faces of comp
static Expected<Mesh> fixComponentBySelfBoolean( Mesh comp, FaceMap& new2Old )
{
    auto bad = findSelfCollidingTrianglesBS( comp );
    if ( !bad )
        return unexpected( std::move( bad.error() ) );

    // only the holes with self-intersecting faces along them are filled, then the holes that the new fills reach, and so on;
    // a hole is filled with the triangles from its edges to a vertex away from it and from the faces along it (a fill towards them
    // would cut them off): where the intersecting parts of the mesh reach the holes,
    // the holes overlap or cross themselves, and such fills cross one another and themselves along lines, while the fills
    // in the surfaces of the holes would overlap
    FaceBitSet fill;
    for ( auto holes = comp.topology.findHoleRepresentiveEdges(); !holes.empty(); )
    {
        const auto numHoles = holes.size();
        std::erase_if( holes, [&] ( EdgeId e )
        {
            bool reached = false;
            Vector3f away; // from the faces along the hole
            for ( auto x : leftRing( comp.topology, e ) )
            {
                const auto r = comp.topology.right( x );
                reached = reached || contains( *bad, r );
                away += comp.edgeCenter( x ) - comp.triCenter( r );
            }
            if ( reached )
            {
                // as far from the hole as the radius of a circle with its perimeter, on the side without the faces
                auto dir = comp.holeDirArea( e );
                if ( dir.lengthSq() == 0 ) // e.g. two edges between the same vertices
                    dir = Vector3d( away );
                auto shift = Vector3f( dir.normalized() * ( comp.holePerimeter( e ) / ( 2 * PI ) ) );
                if ( dot( shift, away ) < 0 )
                    shift = -shift;
                comp.points[fillHoleTrivially( comp, e, &fill )] += shift;
            }
            return reached;
        } );
        if ( holes.size() == numHoles )
            break;
        comp.invalidateCaches();
        bad = findSelfCollidingTrianglesBS( comp );
        if ( !bad )
            return unexpected( std::move( bad.error() ) );
    }

    auto res = selfBoolean( comp, &new2Old );
    if ( !res )
        return res;
    FaceBitSet largest;
    (void)MeshComponents::getLargestComponentVolume( *res, MeshComponents::VolumeSelection::Abs, MeshComponents::FaceIncidence::PerEdge, nullptr, &largest );
    FaceBitSet del = res->topology.getValidFaces() - largest;
    for ( auto f : largest )
        if ( fill.test( new2Old[f] ) )
            del.set( f );
    res->deleteFaces( del );
    return res;
}

// fixes every connected component with self-intersections in its own copy (see fixComponentBySelfBoolean) and replaces it with the result;
// the collisions between different components stay
static Expected<void> fixBySelfBoolean( Mesh& mesh, const Settings& settings )
{
    MR_TIMER;
    const auto [compMap, numComps] = MeshComponents::getAllComponentsMap( mesh );
    const auto bad = findSelfCollidingTrianglesBS( mesh, subprogress( settings.callback, 0.0f, 0.2f ), &compMap );
    if ( !bad )
        return unexpected( bad.error() );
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
    std::atomic<bool> hadError{ false };
    std::string firstError;
    const bool keepGoing = ParallelFor( fixed, [&] ( size_t i )
    {
        FaceBitSet compFaces( mesh.topology.faceSize() );
        comps.setComponentBits( ids[i], compFaces );
        auto res = fixComponentBySelfBoolean( mesh.cloneRegion( compFaces, false, { .tgt2srcFaces = &comp2orig[i] } ), fixed2comp[i] );
        if ( res )
            fixed[i] = std::move( *res );
        else if ( bool expected = false; hadError.compare_exchange_strong( expected, true ) )
            firstError = std::move( res.error() );
    }, subprogress( settings.callback, 0.2f, 0.9f ) );
    if ( !keepGoing )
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
        return fixBySelfBoolean( mesh, settings );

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
