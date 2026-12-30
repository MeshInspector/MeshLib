#include "MRRebuildMesh.h"
#include "MROffset.h"
#include "MRMesh/MRMesh.h"
#include "MRMesh/MRAABBTree.h"
#include "MRMesh/MRBitSetParallelFor.h"
#include "MRMesh/MRBuffer.h"
#include "MRMesh/MRDipole.h"
#include "MRMesh/MRMapEdge.h"
#include "MRMesh/MRMeshDecimate.h"
#include "MRMesh/MRMeshCollide.h"
#include "MRMesh/MRMeshComponents.h"
#include "MRMesh/MRRegionBoundary.h"
#include "MRMesh/MRTimer.h"
#include "MRMesh/MRMeshSubdivide.h"
#include "MRMesh/MRMeshTotalAngle.h"
#include <algorithm>
#include <optional>

namespace MR
{

namespace
{

struct AutoSignMode
{
    SignDetectionMode mode = SignDetectionMode::HoleWindingRule;
    std::optional<Mesh> fixedMesh; ///< the copy of input mesh with inside-out components flipped, only if there are such components
};

/// selects the fastest safe method for given closed mesh
Expected<AutoSignMode> selectSignMode( const MeshPart& mp, OffsetMode offsetMode, const ProgressCallback& progress )
{
    MR_TIMER;

    AutoSignMode res;
    const bool smooth = offsetMode == OffsetMode::Smooth;
    const auto fastMode = smooth ? SignDetectionMode::OpenVDB : SignDetectionMode::ProjectionNormal;

    // the volume and the winding numbers of an open region have no meaning
    const bool closed = !mp.region || findLeftBoundary( mp.mesh.topology, *mp.region ).empty();

    // a cavity or an inside-out component
    int numOtherComps = 0;
    const bool anyNegative = closed && MeshComponents::getLargestComponentVolume( mp, MeshComponents::VolumeSelection::Negative,
        MeshComponents::FaceIncidence::PerEdge, nullptr, nullptr, &numOtherComps ) < 0;

    // signs of ProjectionNormal are unreliable near touching triangles as well, and OpenVDB unites touching solids correctly
    const bool touchIsCollision = closed && ( !smooth || anyNegative );
    const auto colliding = findSelfCollidingTriangles( mp, nullptr, subprogress( progress, 0.0f, 0.4f ), nullptr, touchIsCollision );
    if ( !colliding )
        return unexpected( std::move( colliding.error() ) );

    if ( !anyNegative && ( *colliding || smooth || !closed || numOtherComps <= 1 ) )
    {
        if ( !*colliding )
            res.mode = fastMode;
        return res;
    }

    Mesh part;
    if ( mp.region )
        part.addMeshPart( mp );
    const Mesh& mesh = mp.region ? part : mp.mesh;
    const auto [comps, numComps] = MeshComponents::getAllComponentsMap( mesh );

    bool anyCrossing = false; // not only touching
    RegionBitSet notFlippable( numComps );
    if ( *colliding )
    {
        const auto crossing = findSelfCollidingTrianglesBS( mesh, subprogress( progress, 0.4f, 0.7f ) );
        if ( !crossing )
            return unexpected( std::move( crossing.error() ) );
        anyCrossing = crossing->any();
        // an inside-out solid crossing other components cannot be distinguished from a channel in a solid, or from overlapping cavities
        if ( anyCrossing && MeshComponents::getLargestComponentVolume( mesh, MeshComponents::VolumeSelection::Positive ) > 0 )
            for ( auto f : *crossing )
                notFlippable.set( comps[f] );
    }

    FaceBitSet samples = mesh.topology.getValidFaces();
    if ( !*colliding )
    {
        // the winding numbers on two sides of a component are the same in all its triangles
        Vector<std::pair<float, FaceId>, RegionId> largest( numComps, { -1.0f, FaceId{} } );
        for ( auto f : samples )
            largest[comps[f]] = std::max( largest[comps[f]], { mesh.dblArea( f ), f } );
        samples.reset();
        for ( const auto& areaFace : largest )
            if ( areaFace.second )
                samples.set( areaFace.second );
    }

    // the average winding number of two sides of a triangle: 0.5 on the outer surface and in cavities, 1.5 or more in hidden triangles,
    // and -0.5 or less in inside-out triangles
    const auto& tree = mesh.getAABBTree();
    const auto& dipoles = mesh.getDipoles();
    Vector<float, FaceId> windings( mesh.topology.faceSize(), 0.5f );
    if ( !BitSetParallelFor( samples, [&] ( FaceId f )
    {
        windings[f] = calcFastWindingNumber( dipoles, tree, mesh, mesh.triCenter( f ), 2, f );
    }, subprogress( progress, 0.7f, 1.0f ) ) )
        return unexpectedOperationCanceled();

    bool hidden = false;
    Vector<double, RegionId> insideOutAreas( numComps, 0.0 ); // minus the areas of the other triangles
    for ( auto f : samples )
    {
        hidden = hidden || windings[f] > 1;
        const double area = mesh.dblArea( f );
        insideOutAreas[comps[f]] += windings[f] < 0 ? area : -area;
    }

    FaceBitSet flipFaces( mesh.topology.faceSize() );
    for ( auto f : mesh.topology.getValidFaces() )
        if ( insideOutAreas[comps[f]] > 0 && !notFlippable.test( comps[f] ) )
            flipFaces.set( f );
    if ( flipFaces.any() )
    {
        res.fixedMesh = mesh;
        const auto flipEdges = getIncidentEdges( mesh.topology, flipFaces );
        res.fixedMesh->topology.flipOrientation( &flipEdges );
        res.fixedMesh->invalidateCaches();
    }

    if ( smooth )
    {
        // OpenVDB fills all cavities
        const bool anyCavity = MeshComponents::getLargestComponentVolume( res.fixedMesh ? *res.fixedMesh : mesh, MeshComponents::VolumeSelection::Negative ) < 0;
        if ( !anyCrossing && !anyCavity )
            res.mode = fastMode;
    }
    // after flipping, some components can be inside the others
    else if ( !*colliding && !hidden && ( numComps <= 1 || flipFaces.none() ) )
        res.mode = fastMode;
    return res;
}

} // anonymous namespace

Expected<Mesh> rebuildMesh( const MeshPart& inMp, const RebuildMeshSettings& settings )
{
    MR_TIMER;

    auto progress = settings.progress;
    MeshPart mp = inMp;
    std::optional<Mesh> fixedMesh;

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
            if ( autoMode->fixedMesh )
            {
                fixedMesh = std::move( autoMode->fixedMesh );
                mp = MeshPart( *fixedMesh );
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
