#include "MRRebuildMesh.h"
#include "MROffset.h"
#include "MRMesh/MRMesh.h"
#include "MRMesh/MRClosedMeshAnalysis.h"
#include "MRMesh/MRMapEdge.h"
#include "MRMesh/MRMeshDecimate.h"
#include "MRMesh/MRMeshCollide.h"
#include "MRMesh/MRMeshFixer.h"
#include "MRMesh/MRRegionBoundary.h"
#include "MRMesh/MRTimer.h"
#include "MRMesh/MRUnionFind.h"
#include "MRMesh/MRMeshSubdivide.h"
#include "MRMesh/MRMeshTotalAngle.h"
#include <optional>

namespace MR
{

namespace
{

struct AutoSignMode
{
    SignDetectionMode mode = SignDetectionMode::HoleWindingRule;
    std::optional<Mesh> mesh; ///< if set, it must be used instead of the input: the copy of the region and/or the mesh with inside-out components flipped
};

/// whether some triangles cross or touch each other, not counting the contacts only near degenerate triangles:
/// such a triangle and its neighbors always lie on one another
Expected<bool> hasCollisionsOrTouches( const MeshPart& mp, const ProgressCallback& progress )
{
    MR_TIMER;
    auto colliding = findSelfCollidingTriangles( mp, nullptr, subprogress( progress, 0.0f, 0.4f ), nullptr, true );
    if ( !colliding || !*colliding )
        return colliding;

    const auto degenerate = findDegenerateFaces( mp, 1e5f, subprogress( progress, 0.4f, 0.45f ) );
    if ( !degenerate )
        return unexpected( std::move( degenerate.error() ) );
    if ( degenerate->none() )
        return true;

    colliding = findSelfCollidingTriangles( mp, nullptr, subprogress( progress, 0.45f, 0.7f ) );
    if ( !colliding || *colliding )
        return colliding;

    const auto pairs = findSelfCollidingTriangles( mp, subprogress( progress, 0.7f, 1.0f ), nullptr, true );
    if ( !pairs )
        return unexpected( std::move( pairs.error() ) );

    const auto& topology = mp.mesh.topology;
    UnionFind<VertId> clusters( topology.vertSize() ); // of the vertices of adjacent degenerate triangles
    VertBitSet clusterVerts( topology.vertSize() );
    for ( auto f : *degenerate )
    {
        const auto vs = topology.getTriVerts( f );
        clusters.unite( vs[0], vs[1] );
        clusters.unite( vs[0], vs[2] );
        for ( auto v : vs )
            clusterVerts.set( v );
    }
    const auto nearSameCluster = [&] ( const FaceFace& ff )
    {
        for ( auto a : topology.getTriVerts( ff.aFace ) )
            if ( clusterVerts.test( a ) )
                for ( auto b : topology.getTriVerts( ff.bFace ) )
                    if ( clusterVerts.test( b ) && clusters.united( a, b ) )
                        return true;
        return false;
    };
    for ( const auto& ff : *pairs )
        if ( !degenerate->test( ff.aFace ) && !degenerate->test( ff.bFace ) && !nearSameCluster( ff ) )
            return true;
    return false;
}

/// selects the fastest safe method for given closed mesh; the region must not include deleted faces
Expected<AutoSignMode> selectSignMode( const MeshPart& mp, OffsetMode offsetMode, const ProgressCallback& progress )
{
    MR_TIMER;

    AutoSignMode res;
    const bool smooth = offsetMode == OffsetMode::Smooth;
    const auto fastMode = smooth ? SignDetectionMode::OpenVDB : SignDetectionMode::ProjectionNormal;

    // the volume and the winding numbers of an open region have no meaning
    const bool closed = !mp.region || findLeftBoundary( mp.mesh.topology, *mp.region ).empty();

    // whether there is a cavity or an inside-out component
    const auto partInfo = closed ? getClosedPartInfo( mp ) : ClosedPartInfo{};

    // signs of ProjectionNormal are unreliable near touching triangles as well, and OpenVDB unites touching solids correctly
    const bool touchIsCollision = closed && ( !smooth || partInfo.anyNegativeVolume );
    const auto collisionProgress = subprogress( progress, 0.0f, 0.4f );
    const auto colliding = touchIsCollision ? hasCollisionsOrTouches( mp, collisionProgress ) : findSelfCollidingTriangles( mp, nullptr, collisionProgress );
    if ( !colliding )
        return unexpected( std::move( colliding.error() ) );

    if ( !partInfo.anyNegativeVolume && ( *colliding || smooth || partInfo.numComponents <= 1 ) )
    {
        if ( !*colliding )
            res.mode = fastMode;
        return res;
    }

    if ( mp.region )
        res.mesh.emplace().addMeshPart( mp );
    const auto placement = findComponentPlacement( res.mesh ? *res.mesh : mp.mesh, { .selfColliding = *colliding, .progress = subprogress( progress, 0.4f, 1.0f ) } );
    if ( !placement )
        return unexpected( std::move( placement.error() ) );

    const bool flip = placement->insideOutComponents.any();
    if ( flip )
    {
        if ( !res.mesh )
            res.mesh = mp.mesh;
        const auto flipEdges = getIncidentEdges( res.mesh->topology, placement->insideOutComponents );
        res.mesh->flipOrientation( &flipEdges );
    }

    if ( smooth )
    {
        // OpenVDB fills all cavities
        if ( !placement->crossing && !getClosedPartInfo( res.mesh ? *res.mesh : mp.mesh ).anyNegativeVolume )
            res.mode = fastMode;
    }
    // after flipping, some components can be inside the others
    else if ( !*colliding && !placement->hidden && !placement->touching && ( !flip || partInfo.numComponents <= 1 ) )
        res.mode = fastMode;
    return res;
}

} // anonymous namespace

Expected<Mesh> rebuildMesh( const MeshPart& inMp, const RebuildMeshSettings& settings )
{
    MR_TIMER;

    auto progress = settings.progress;
    MeshPart mp = inMp;
    FaceBitSet validRegion;
    if ( mp.region )
    {
        validRegion = *mp.region & mp.mesh.topology.getValidFaces(); // the region can include deleted faces
        mp.region = &validRegion;
    }
    std::optional<Mesh> autoModeMesh;

    GeneralOffsetParameters genOffsetParams;
    switch ( settings.signMode )
    {
    default:
        assert( false );
        [[fallthrough]];
    case SignDetectionModeShort::Auto:
        if ( mp.mesh.topology.isClosed( mp.region ) )
        {
            auto autoMode = selectSignMode( mp, settings.offsetMode, subprogress( progress, 0.0f, 0.1f ) );
            progress = subprogress( progress, 0.1f, 1.0f );
            if ( !autoMode )
                return unexpected( std::move( autoMode.error() ) );
            genOffsetParams.signDetectionMode = autoMode->mode;
            if ( autoMode->mesh )
            {
                autoModeMesh = std::move( autoMode->mesh );
                mp = MeshPart( *autoModeMesh );
            }
        }
        else
            genOffsetParams.signDetectionMode = SignDetectionMode::HoleWindingRule;
        break;

    case SignDetectionModeShort::HoleWindingNumber:
        genOffsetParams.signDetectionMode = SignDetectionMode::HoleWindingRule;
        break;

    case SignDetectionModeShort::ProjectionNormal:
        genOffsetParams.signDetectionMode = SignDetectionMode::ProjectionNormal;
        break;
    }
    if ( settings.onSignDetectionModeSelected )
        settings.onSignDetectionModeSelected( genOffsetParams.signDetectionMode );

    std::optional<Mesh> subMesh;
    if ( settings.preSubdivide && genOffsetParams.signDetectionMode != SignDetectionMode::OpenVDB ) // OpenVDB slows down with more input triangles
    {
        if ( auto maybeMesh = copySubdividePackMesh( mp, settings.voxelSize, subprogress( progress, 0.0f, 0.1f ) ) )
            subMesh = std::move( *maybeMesh );
        else
            return unexpected( std::move( maybeMesh.error() ) );
        progress = subprogress( progress, 0.1f, 1.0f );
    }
    else if ( mp.region && genOffsetParams.signDetectionMode == SignDetectionMode::HoleWindingRule )
        subMesh.emplace().addMeshPart( mp ); // otherwise the winding numbers would be computed for the whole mesh

    const float postprocessDuration =
        ( settings.decimate ? 0.3f : 0.0f ) +
        ( settings.reduceAngleNumIters > 0 ? 0.1f : 0.0f );
    const auto offsetProgress = subprogress( progress, 0.0f, 1 - postprocessDuration );
    const auto postprocessProgress = subprogress( progress, 1 - postprocessDuration, 1.0f );
        
    genOffsetParams.closeHolesInHoleWindingNumber = settings.closeHolesInHoleWindingNumber;
    genOffsetParams.voxelSize = settings.voxelSize;
    genOffsetParams.mode = settings.offsetMode;
    genOffsetParams.windingNumberThreshold = settings.windingNumberThreshold;
    genOffsetParams.windingNumberBeta = settings.windingNumberBeta;
    if ( settings.fwnFactory && genOffsetParams.signDetectionMode == SignDetectionMode::HoleWindingRule )
        genOffsetParams.fwn = settings.fwnFactory( subMesh ? *subMesh : mp.mesh );
    genOffsetParams.callBack = offsetProgress;

    UndirectedEdgeBitSet sharpEdges;
    genOffsetParams.outSharpEdges = &sharpEdges;

    auto resMesh = generalOffsetMesh( subMesh ? *subMesh : mp, 0.0f, genOffsetParams );
    if ( !resMesh.has_value() )
        return resMesh;

    auto maybeOk = postprocessMeshFromVoxels( *resMesh, MeshFromVoxelsPostProcessingParams
        {
            .voxelSize = genOffsetParams.voxelSize,
            .reduceAngleNumIters = settings.reduceAngleNumIters,
            .decimate = settings.decimate,
            .tinyEdgeLength = settings.tinyEdgeLength,
            .sharpEdges = sharpEdges.any() ? &sharpEdges : nullptr
        }, postprocessProgress );
    if ( !maybeOk )
        return unexpected( std::move( maybeOk.error() ) );

    if ( settings.outSharpEdges )
        *settings.outSharpEdges = std::move( sharpEdges );

    return resMesh;
}

Expected<void> postprocessMeshFromVoxels( Mesh& mesh, const MeshFromVoxelsPostProcessingParams& params, const ProgressCallback& progress )
{
    MR_TIMER;
    assert( params.voxelSize > 0 );
    if ( params.voxelSize <= 0 )
        return unexpected( "voxelize is not set" );

    ProgressCallback decimateProgress, postDecimateReduceAngleProgress;
    const auto notFlippable = params.sharpEdges && params.sharpEdges->any() ? params.sharpEdges : nullptr;
    ReduceTotalAngleParams reduceTotalAngleParams
    {
        .notFlippable = notFlippable
    };
    if ( params.reduceAngleNumIters > 0 )
    {
        reduceTotalAngleInMesh( mesh, params.reduceAngleNumIters, reduceTotalAngleParams, subprogress( progress, 0.0f, 0.1f ) );
        if ( !reportProgress( progress, 0.1f ) )
            return unexpectedOperationCanceled();
        decimateProgress = subprogress( progress, 0.1f, 0.95f );
        postDecimateReduceAngleProgress = subprogress( progress, 0.95f, 1.0f );
    }
    else
        decimateProgress = progress;

    if ( params.decimate && mesh.topology.numValidFaces() > 0 )
    {
        const auto map = mesh.packOptimally( false );
        if ( !reportProgress( decimateProgress, 0.1f ) )
            return unexpectedOperationCanceled();

        if ( params.sharpEdges )
            *params.sharpEdges = mapEdges( map.e, *params.sharpEdges );

        DecimateSettings decimSettings
        {
            .maxError = 0.25f * params.voxelSize,
            .tinyEdgeLength = params.tinyEdgeLength,
            .stabilizer = 1e-5f, // 1e-6 here resulted in a bit worse mesh
            .notFlippable = notFlippable,
            .packMesh = true,
            .progressCallback = subprogress( decimateProgress, 0.1f, 1.0f ),
            .subdivideParts = 64
        };
        if ( decimateMesh( mesh, decimSettings ).cancelled )
            return unexpectedOperationCanceled();

        if ( params.reduceAngleNumIters > 0 )
        {
            reduceTotalAngleInMesh( mesh, params.reduceAngleNumIters, reduceTotalAngleParams, postDecimateReduceAngleProgress );
            if ( !reportProgress( postDecimateReduceAngleProgress, 1.0f ) )
                return unexpectedOperationCanceled();
        }
    }

    return {};
}

} //namespace MR
