#include "MROffset.h"
#include "MRCalcDims.h"
#include "MRFloatGrid.h"
#include "MRVDBConversions.h"
#include "MRMarchingCubes.h"
#include "MRMeshToDistanceVolume.h"
#include "MRMesh/MRMesh.h"
#include "MRMesh/MRBox.h"
#include "MRMesh/MRTimer.h"
#include "MRMesh/MRPolyline.h"
#include "MRMesh/MRMeshFillHole.h"
#include "MRMesh/MRRegionBoundary.h"
#include "MRMesh/MRSharpenMarchingCubesMesh.h"
#include "MRMesh/MRFastWindingNumber.h"
#include "MRMesh/MRVolumeIndexer.h"
#include "MRMesh/MRInnerShell.h"
#include "MRMesh/MRMeshFixer.h"
#include "MRMesh/MRBitSetParallelFor.h"
#include "MRMesh/MRRingIterator.h"
#include "MRMesh/MRTriMesh.h"
#include "MRMesh/MRBall.h"
#include "MRMesh/MRMeshProject.h"
#include "MRMesh/MRMeshTriPoint.h"
#include "MRMesh/MRParallelFor.h"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <optional>

namespace MR
{

float suggestVoxelSize( const MeshPart & mp, float approxNumVoxels )
{
    MR_TIMER;
    auto bb = mp.mesh.computeBoundingBox( mp.region );
    auto vol = bb.volume();
    return std::cbrt( vol / approxNumVoxels );
}

namespace
{

/// appends the next part to the volume, which last z-layer is repeated in the part;
/// invalid voxels are not supported, and volume.invalids remains empty to save memory
void appendIsoPart( IsoVolumePart& volume, const IsoVolumePart& part )
{
    MR_TIMER;
    const auto layerSize = size_t( part.dims.x ) * part.dims.y;
    const auto layerWords = ( layerSize + BitSet::bits_per_block - 1 ) / BitSet::bits_per_block;
    const auto zOffset = std::max( volume.dims.z - 1, 0 );
    const auto voxelOffset = layerSize * zOffset;
    volume.dims = part.dims + Vector3i( 0, 0, zOffset );
    volume.voxelSize = part.voxelSize;
    assert( std::all_of( part.invalids.begin(), part.invalids.end(), [] ( auto word ) { return word == 0; } ) );
    volume.lowerIso.resize( layerWords * zOffset );
    volume.lowerIso.insert( volume.lowerIso.end(), part.lowerIso.begin(), part.lowerIso.end() );

    // the part knows more crossings of the repeated layer
    auto& crossings = volume.crossings;
    while ( !crossings.empty() && crossings.back().voxel >= VoxelId( voxelOffset ) )
        crossings.pop_back();
    const auto oldSize = crossings.size();
    crossings.resizeNoInit( oldSize + part.crossings.size(), ReserveMode::Grow );
    ParallelFor( part.crossings, [&] ( size_t i )
    {
        auto& c = crossings[oldSize + i];
        c = part.crossings[i];
        c.voxel += voxelOffset;
    } );
}

/// returns the average number of narrow triangles, which bounding boxes are not farther from a point of the offset surface than the mesh itself,
/// so all of them are considered in the search for the closest triangle;
/// it is large if there are many long narrow triangles not parallel to coordinate axes
float findAvgCloseNarrowTriangles( const Mesh& mesh, float offset )
{
    MR_TIMER;
    // take the points approximately uniformly distributed over the area of the offset surface
    constexpr int cNumSamples = 256;
    Vector<double, FaceId> areas( mesh.topology.faceSize(), 0.0 );
    ParallelFor( areas, [&] ( FaceId f )
    {
        if ( !mesh.topology.hasFace( f ) )
            return;
        double area = mesh.dblArea( f );
        // the offset surface around a convex edge is a part of a cylinder, half of it is for each of two triangles
        for ( auto e : leftRing( mesh.topology, f ) )
            area += double( offset ) * mesh.edgeLength( e ) * std::max( mesh.dihedralAngle( e ), 0.0f );
        areas[f] = area;
    } );
    const double step = std::accumulate( begin( areas ), end( areas ), 0.0 ) / cNumSamples;
    if ( !( step > 0 ) )
        return 0;
    std::vector<Vector3f> samples;
    samples.reserve( cNumSamples );
    double sum = 0;
    for ( auto f = 0_f; f < areas.size(); ++f )
    {
        sum += areas[f];
        while ( samples.size() < cNumSamples && sum > step * ( samples.size() + 0.5 ) )
        {
            // quasi-random point, since a large triangle gets many of them
            float a = std::fmod( 0.7548777f * samples.size(), 1.0f ), b = std::fmod( 0.5698403f * samples.size(), 1.0f );
            if ( a + b > 1 )
            {
                a = 1 - a;
                b = 1 - b;
            }
            samples.push_back( mesh.triPoint( MeshTriPoint( mesh.topology.edgeWithLeft( f ), { a, b } ) ) + offset * mesh.normal( f ) );
        }
    }

    mesh.getAABBTree(); // before parallel region
    std::vector<int> counts( samples.size() );
    ParallelFor( samples, [&] ( size_t i )
    {
        int numVisited = 0;
        // the ball is slightly increased to have all boxes touching it, e.g. of the triangles in one plane parallel to coordinate axes
        const Ball3f ball( samples[i], 1.00002f * findProjection( samples[i], mesh ).distSq );
        findBoxedTrisInBall( mesh, ball, [&] ( FaceId f, Ball3f& )
        {
            const auto t = mesh.getTriPoints( f );
            const auto maxEdgeSq = std::max( { ( t[1] - t[0] ).lengthSq(), ( t[2] - t[1] ).lengthSq(), ( t[0] - t[2] ).lengthSq() } );
            if ( maxEdgeSq > 8 * mesh.dblArea( f ) ) // the height is less than 1/8 of the longest edge
                ++counts[i];
            return ++numVisited < 10000 ? Processing::Continue : Processing::Stop; // to limit the time
        } );
    } );
    return std::accumulate( counts.begin(), counts.end(), 0 ) / float( cNumSamples );
}

/// returns true if OpenVDB shall be used only for the signs of voxels, and the distances shall be computed only near the offset surface
bool useOpenVDBOnlyForSigns( const MeshPart& mp, float offset, float voxelSize )
{
    if ( offset <= 2 * voxelSize )
        return false;
    // the search for the closest triangle visits the tree of the whole mesh, and OpenVDB receives only the triangles of the region
    if ( mp.region )
        return false;
    // found experimentally: OpenVDB computes all distances faster if there are more such triangles, but its time grows with the offset
    return findAvgCloseNarrowTriangles( mp.mesh, offset ) < 50 + 4 * offset / voxelSize;
}

/// makes a grid for extraction of the iso-surface at given offset, where only the voxels near that iso-surface have exact distances;
/// signMode is used instead of params.signDetectionMode;
/// supports only SignDetectionMode::Unsigned, SignDetectionMode::HoleWindingRule, and (for offset > 2 voxels) SignDetectionMode::OpenVDB
Expected<FloatGrid> makeOffsetGrid( const MeshPart& mp, float offset, const OffsetParameters& params, SignDetectionMode signMode, const ProgressCallback& cb )
{
    MR_TIMER;
    const auto voxelSize = params.voxelSize;
    const auto box = mp.mesh.computeBoundingBox( mp.region ).expanded( Vector3f::diagonal( std::abs( offset ) + 2 * voxelSize ) );
    Vector3i minCoord, maxCoord;
    for ( int i = 0; i < 3; ++i )
    {
        minCoord[i] = 8 * int( std::floor( box.min[i] / ( 8 * voxelSize ) ) );
        maxCoord[i] = int( std::ceil( box.max[i] / voxelSize ) );
    }

    MeshToDistanceVolumeParams volParams;
    // SimpleVolume and VdbVolume are shifted on half voxel relative one another, see also VoxelsVolumeAccessor::shift()
    volParams.vol.origin = voxelSize * ( Vector3f( minCoord ) - Vector3f::diagonal( 0.5f ) );
    volParams.vol.voxelSize = Vector3f::diagonal( voxelSize );
    volParams.vol.dimensions = maxCoord - minCoord + Vector3i::diagonal( 1 );
    volParams.dist.minDist = offset - 1.001f * voxelSize;
    volParams.dist.maxDist = offset + 1.001f * voxelSize;
    volParams.dist.nullOutsideMinMax = false;
    volParams.dist.windingNumberThreshold = params.windingNumberThreshold;
    volParams.dist.windingNumberBeta = params.windingNumberBeta;
    volParams.dist.signMode = signMode;
    volParams.onlyIsoSurface = true;

    if ( const auto fwnByIsoParts = std::dynamic_pointer_cast<IFastWindingNumberByIsoParts>( params.fwn );
        fwnByIsoParts && signMode == SignDetectionMode::HoleWindingRule )
    {
        const AffineXf3f gridToMeshXf( Matrix3f::scale( voxelSize ), voxelSize * Vector3f( minCoord ) );
        IsoVolumePart volume;
        const auto addPart = [&volume] ( const IsoVolumePart& part ) -> Expected<void>
        {
            appendIsoPart( volume, part );
            return {};
        };
        if ( auto res = fwnByIsoParts->calcFromGridWithDistancesByIsoParts( addPart, offset, volParams.vol.voxelSize, volParams.vol.dimensions,
            gridToMeshXf, volParams.dist, subprogress( cb, 0.0f, 0.8f ) ); !res )
            return unexpected( std::move( res.error() ) );
        auto grid = isoVolumeToSparseGrid( volume,
        {
            .minCoord = minCoord,
            .scale = 1 / voxelSize,
            .lower = volParams.dist.minDist / voxelSize,
            .upper = volParams.dist.maxDist / voxelSize,
            .cb = subprogress( cb, 0.8f, 1.0f )
        } );
        if ( !grid )
            return unexpectedOperationCanceled();
        return grid;
    }

    std::function<bool( const Vector3i&, int )> sameInBlock;
    const float prepared = signMode == SignDetectionMode::OpenVDB ? 0.6f : 0.2f;
    const auto volume = meshToDistanceFunctionVolumeWithBlocks( mp, volParams, subprogress( cb, 0.0f, prepared ), sameInBlock );
    if ( !volume )
        return unexpected( volume.error() );
    const auto scale = 1 / voxelSize;
    auto grid = functionVolumeToSparseGrid( *volume,
    {
        .minCoord = minCoord,
        .scale = scale,
        .background = scale * std::sqrt( volParams.dist.maxDistSq() ), // exactly equal to the values far outside
        .sameInBlock = sameInBlock,
        .cb = subprogress( cb, prepared, 1.0f )
    } );
    if ( !grid )
        return unexpectedOperationCanceled();
    return grid;
}

/// returns a separate mesh with the triangles of the region only if it is better to offset it instead of the region:
/// the other triangles do not affect unsigned distances, but they make the search for the closest triangle much slower
std::optional<Mesh> copyRegionForOffset( const MeshPart& mp, const OffsetParameters& params )
{
    if ( !mp.region || params.signDetectionMode != SignDetectionMode::Unsigned )
        return {};
    const auto& validFaces = mp.mesh.topology.getValidFaces();
    const auto region = *mp.region & validFaces; // the region can include deleted faces, which are not supported in cloneRegion
    if ( region.count() == validFaces.count() )
        return {};
    return mp.mesh.cloneRegion( region );
}

} // anonymous namespace

Expected<Mesh> offsetMesh( const MeshPart & mp, float offset, const OffsetParameters& params /*= {} */ )
{
    MR_TIMER;
    assert( params.signDetectionMode == SignDetectionMode::Unsigned
        || params.signDetectionMode == SignDetectionMode::OpenVDB
        || params.signDetectionMode == SignDetectionMode::HoleWindingRule );

    if ( params.voxelSize <= 0 )
    {
        assert( false );
        return unexpected( "invalid voxelSize value" );
    }

    if ( !mp.mesh.computeBoundingBox( mp.region ).valid() )
        return Mesh{}; // no triangles, and OpenVDB does not support that in all its functions

    if ( const auto regionMesh = copyRegionForOffset( mp, params ) )
        return offsetMesh( *regionMesh, offset, params );

    float voxelSize = params.voxelSize;
    bool useShell = params.signDetectionMode == SignDetectionMode::Unsigned;
    // if params.fwn cannot compute the distances by parts, then its winding numbers are computed for all voxels after the distances
    bool signPostprocess = params.signDetectionMode == SignDetectionMode::HoleWindingRule &&
        ( ( params.fwn && !std::dynamic_pointer_cast<IFastWindingNumberByIsoParts>( params.fwn ) ) || mp.region );

    if ( useShell )
        offset = std::abs( offset );

    auto offsetInVoxels = offset / voxelSize;

    auto voxelSizeVector = Vector3f::diagonal( voxelSize );
    // Make grid
    FloatGrid grid;
    // the modes not supported here are processed as OpenVDB
    const auto signMode = useShell || params.signDetectionMode == SignDetectionMode::HoleWindingRule ? params.signDetectionMode : SignDetectionMode::OpenVDB;
    if ( !signPostprocess && ( signMode != SignDetectionMode::OpenVDB || useOpenVDBOnlyForSigns( mp, offset, voxelSize ) ) )
    {
        auto maybeGrid = makeOffsetGrid( mp, offset, params, signMode, subprogress( params.callBack, 0.0f, 0.5f ) );
        if ( !maybeGrid )
            return unexpected( std::move( maybeGrid.error() ) );
        grid = std::move( *maybeGrid );
        setLevelSetType( grid ); // to flip mesh normals
    }
    else if ( !signPostprocess )
    {
        // Compute signed distance grid
        grid = meshToLevelSet( mp, AffineXf3f(), voxelSizeVector, std::abs( offsetInVoxels ) + 2,
            subprogress( params.callBack, 0.0f, 0.5f ) );
    }
    else
    {
        // Compute unsigned distance grid
        grid = meshToDistanceField( mp, AffineXf3f(), voxelSizeVector, std::abs( offsetInVoxels ) + 2,
                        subprogress( params.callBack, 0.0f, 0.33f ) );
        setLevelSetType( grid ); // to flip mesh normals
    }

    if ( !grid )
        return unexpectedOperationCanceled();

    if ( signPostprocess )
    {
        auto signRes = makeSignedByWindingNumber( grid, Vector3f::diagonal( voxelSize ), mp.mesh,
        {
            .fwn = params.fwn,
            .windingNumberThreshold = params.windingNumberThreshold,
            .windingNumberBeta = params.windingNumberBeta,
            .progress = subprogress( params.callBack, 0.33f, 0.66f )
        } );
        if ( !signRes.has_value() )
            return unexpected( std::move( signRes.error() ) );
    }

    // Make offset mesh
    auto newMesh = gridToMesh( std::move( grid ), GridToMeshSettings{
        .voxelSize = voxelSizeVector,
        .isoValue = offsetInVoxels,
        .adaptivity = 0, // it does not work good, better use common decimation after offsetting
        .cb = subprogress( params.callBack, signPostprocess ? 0.66f : 0.5f, 1.0f )
    } );

    if ( !newMesh.has_value() )
        return unexpectedOperationCanceled();

    return newMesh;
}

Expected<Mesh> doubleOffsetMesh( const MeshPart& mp, float offsetA, float offsetB, const OffsetParameters& params /*= {} */ )
{
    assert ( params.signDetectionMode != SignDetectionMode::Unsigned );
    return doubleOffsetVdb( mp,
    {
        .voxelSize = params.voxelSize,
        .offsetA = offsetA,
        .offsetB = offsetB,
        .fwn = params.fwn,
        .windingNumberThreshold = params.windingNumberThreshold,
        .windingNumberBeta = params.windingNumberBeta,
        .progress = params.callBack
    } );
}

Expected<Mesh> mcOffsetMesh( const MeshPart& mp, float offset,
    const OffsetParameters& params, const McOffsetMeshOutputs& outputs )
{
    MR_TIMER;

    if ( params.voxelSize <= 0 )
    {
        assert( false );
        return unexpected( "invalid voxelSize value" );
    }

    if ( !mp.mesh.computeBoundingBox( mp.region ).valid() )
    {
        // no triangles
        if ( outputs.voxelPerFaceMap )
            outputs.voxelPerFaceMap->clear();
        if ( outputs.dims )
            *outputs.dims = {};
        if ( outputs.gridToMeshXf )
            *outputs.gridToMeshXf = {};
        return Mesh{};
    }

    if ( const auto regionMesh = copyRegionForOffset( mp, params ) )
        return mcOffsetMesh( *regionMesh, offset, params, outputs );

    const bool isOpenVDB = params.signDetectionMode == SignDetectionMode::OpenVDB;
    if ( isOpenVDB && !useOpenVDBOnlyForSigns( mp, offset, params.voxelSize ) )
    {
        auto offsetInVoxels = offset / params.voxelSize;
        auto voxelRes = meshToLevelSet(
            mp,
            AffineXf3f(),
            Vector3f::diagonal( params.voxelSize ),
            std::abs( offsetInVoxels ) + 2,
            subprogress( params.callBack, 0.0f, 0.4f )
        );
        if ( !voxelRes )
            return unexpectedOperationCanceled();

        VdbVolume volume = floatGridToVdbVolume( std::move( voxelRes ) );
        volume.voxelSize = Vector3f::diagonal( params.voxelSize );
        if ( outputs.dims )
            *outputs.dims = volume.dims;

        MarchingCubesParams vmParams;
        vmParams.iso = offsetInVoxels;
        vmParams.lessInside = true;
        vmParams.cb = subprogress( params.callBack, 0.4f, 1.0f );
        vmParams.outVoxelPerFaceMap = outputs.voxelPerFaceMap;
        vmParams.outGridToMeshXf = outputs.gridToMeshXf;
        vmParams.freeVolume = [&volume]
        {
            Timer t( "~FloatGrid" );
            volume.data.reset();
        };
        return marchingCubes( volume, vmParams );
    }

    const auto isHoleWindingRule = params.signDetectionMode == SignDetectionMode::HoleWindingRule;
    const auto isFuncVolume = isOpenVDB || ( params.memoryEfficient && !( isHoleWindingRule && params.fwn ) );

    const auto absOffset = std::abs( offset );
    const auto box = mp.mesh.computeBoundingBox( mp.region ).expanded( Vector3f::diagonal( absOffset ) );
    auto [origin, dimensions] = calcOriginAndDimensions( box, params.voxelSize );
    if ( isOpenVDB )
    {
        // the centers of the voxels must be in the same points as for the other offsets, where OpenVDB makes the whole volume
        for ( int i = 0; i < 3; ++i )
            origin[i] = params.voxelSize * ( std::floor( origin[i] / params.voxelSize ) - 0.5f );
        dimensions += Vector3i::diagonal( 1 );
    }
    if ( outputs.dims )
        *outputs.dims = dimensions;

    DistanceVolumeParams vol {
        .origin = origin,
        .cb = subprogress( params.callBack, 0.0f, 0.4f ),
        .voxelSize = Vector3f::diagonal( params.voxelSize ),
        .dimensions = dimensions,
    };

    DistanceToMeshOptions dist {
        // we multiply by 1.001f to be sure not to have rounding errors (which may lead to unexpected NaN values )
        .minDist = offset - 1.001f * params.voxelSize,
        .maxDist = offset + 1.001f * params.voxelSize,
        .nullOutsideMinMax = !isHoleWindingRule || !params.closeHolesInHoleWindingNumber,
        .windingNumberThreshold = params.windingNumberThreshold,
        .windingNumberBeta = params.windingNumberBeta,
    };

    MarchingCubesParams vmParams {
        .origin = origin,
        .cb = subprogress( params.callBack, 0.4f, 1.0f ),
        .iso = offset,
        .lessInside = true,
        .outVoxelPerFaceMap = outputs.voxelPerFaceMap,
        .outGridToMeshXf = outputs.gridToMeshXf,
    };

    if ( auto fwnByParts = std::dynamic_pointer_cast<IFastWindingNumberByParts>( params.fwn ); fwnByParts && isHoleWindingRule )
    {
        vol.cb = subprogress( params.callBack, 0.00f, 0.90f );
        vmParams.cb = {}; // to avoid jumping progress between calcFromGridWithDistancesByParts and MarchingCubesByParts
        // TODO: calcFromGridWithDistancesByParts passes subprogress into mesher.addPart

        assert( !mp.region ); // only whole mesh is supported for now

        const AffineXf3f basis { Matrix3f::scale( vol.voxelSize ), origin + 0.5f * vol.voxelSize };

        MarchingCubesByParts mesher( vol.dimensions, vmParams );
        const auto addPart = [&] ( VoxelScalars&& data, const Vector3i& dims, [[maybe_unused]] int zOffset )
        {
            assert( data.size() <= (size_t)dims.x * dims.y * dims.z );
            assert( zOffset == mesher.nextZ() );
            SimpleVolume res {
                .data = std::move( data ),
                .dims = dims,
                .voxelSize = vol.voxelSize,
            };
            auto maybe = mesher.addPart( res );
            data = std::move( res.data ); // give the buffer back to be reused for next parts
            return maybe;
        };
        const auto addIsoPart = [&mesher] ( const IsoVolumePart& part ) { return mesher.addIsoPart( part ); };
        const auto fwnByIsoParts = std::dynamic_pointer_cast<IFastWindingNumberByIsoParts>( params.fwn );
        const auto partsAdded = fwnByIsoParts
            ? fwnByIsoParts->calcFromGridWithDistancesByIsoParts( addIsoPart, vmParams.iso, vol.voxelSize, vol.dimensions, basis, dist, vol.cb )
            : fwnByParts->calcFromGridWithDistancesByParts( addPart, vol.dimensions, basis, dist, 1, vol.cb );
        return partsAdded
            .and_then( [&mesher] { return mesher.finalize(); } )
            .transform( [&] ( TriMesh&& mesh )
            {
                return Mesh::fromTriMesh( std::move( mesh ), {}, subprogress( params.callBack, 0.90f, 1.00f ) );
            } );
    }

    MeshToDistanceVolumeParams msParams { vol, { dist, params.signDetectionMode }, params.fwn, /*onlyIsoSurface=*/true };

    if ( isFuncVolume )
    {
        msParams.vol.cb = {};
        float prepared = 0; // stays zero if the preparation has nothing to report
        const auto prepareCb = subprogress( params.callBack, [&prepared, scale = isOpenVDB ? 0.5f : 0.1f] ( float v ) { return prepared = scale * v; } );
        return meshToDistanceFunctionVolumeWithProgress( mp, msParams, prepareCb ).and_then( [&] ( FunctionVolume&& volume )
        {
            vmParams.cb = subprogress( params.callBack, prepared, 1.0f );
            return marchingCubes( volume, vmParams );
        } );
    }

    return meshToDistanceVolume( mp, msParams ).and_then( [&vmParams] ( SimpleVolumeMinMax&& volume )
    {
        vmParams.freeVolume = [&volume]
        {
            Timer t( "~SimpleVolume" );
            volume = {};
        };
        return marchingCubes( volume, vmParams );
    } );
}

Expected<Mesh> mcShellMeshRegion( const Mesh& mesh, const FaceBitSet& region, float offset,
    const BaseShellParameters& params, Vector<VoxelId, FaceId> * outMap )
{
    MR_TIMER;

    DistanceVolumeParams dvParams;
    dvParams.cb = subprogress( params.callBack, 0.0f, 0.5f );
    auto absOffset = std::abs( offset );
    const auto box = mesh.computeBoundingBox( &region ).expanded( Vector3f::diagonal( absOffset ) );
    const auto [origin, dimensions] = calcOriginAndDimensions( box, params.voxelSize );
    dvParams.origin = origin;
    dvParams.voxelSize = Vector3f::diagonal( params.voxelSize );
    dvParams.dimensions = dimensions;

    auto volume = meshRegionToIndicatorVolume( mesh, region, offset, dvParams );
    if ( !volume )
        return unexpectedOperationCanceled();

    MarchingCubesParams vmParams;
    vmParams.origin = dvParams.origin;
    vmParams.iso = 0;
    vmParams.cb = subprogress( params.callBack, 0.5f, 1.0f );
    vmParams.lessInside = true;
    vmParams.outVoxelPerFaceMap = outMap;
    vmParams.freeVolume = [&volume]
    {
        Timer t( "~SimpleVolume" );
        volume = {};
    };
    return marchingCubes( *volume, vmParams );
}

Expected<Mesh> sharpOffsetMesh( const MeshPart& mp, float offset, const SharpOffsetParameters& params )
{
    MR_TIMER;
    if ( const auto regionMesh = copyRegionForOffset( mp, params ) ) // both for mcOffsetMesh and for sharpenMarchingCubesMesh
        return sharpOffsetMesh( *regionMesh, offset, params );

    OffsetParameters mcParams = params;
    mcParams.callBack = subprogress( params.callBack, 0.0f, 0.7f );
    Vector<VoxelId, FaceId> map;
    SharpenMarchingCubesMeshSettings sharpenParams;
    auto res = mcOffsetMesh( mp, offset, mcParams, {
        .voxelPerFaceMap = &map,
        .dims = &sharpenParams.dims,
        .gridToMeshXf = &sharpenParams.gridToMeshXf } );
    if ( !res.has_value() )
        return res;

    sharpenParams.minNewVertDev = params.voxelSize * params.minNewVertDev;
    sharpenParams.maxNewRank2VertDev = params.voxelSize * params.maxNewRank2VertDev;
    sharpenParams.maxNewRank3VertDev = params.voxelSize * params.maxNewRank3VertDev;
    sharpenParams.maxOldVertPosCorrection = params.voxelSize * params.maxOldVertPosCorrection;
    sharpenParams.offset = offset;
    sharpenParams.voxelClamp = params.voxelClamp;
    sharpenParams.maxDeletedComponentFaces = params.maxDeletedComponentFaces;
    sharpenParams.outSharpEdges = params.outSharpEdges;

    sharpenMarchingCubesMesh( mp, res.value(), map, sharpenParams );
    if ( !reportProgress( params.callBack, 0.99f ) )
        return unexpectedOperationCanceled();

    if ( params.outVoxelPerFace )
        *params.outVoxelPerFace = std::move( map );

    return res;
}

Expected<Mesh> generalOffsetMesh( const MeshPart& mp, float offset, const GeneralOffsetParameters& params )
{
    switch( params.mode )
    {
    default:
        assert( false );
        [[fallthrough]];
    case GeneralOffsetParameters::Mode::Smooth:
        return offsetMesh( mp, offset, params );
    case GeneralOffsetParameters::Mode::Standard:
        return mcOffsetMesh( mp, offset, params );
    case GeneralOffsetParameters::Mode::Sharpening:
        return sharpOffsetMesh( mp, offset, params );
    }
}

Expected<Mesh> thickenMesh( const Mesh& mesh, float offset, const GeneralOffsetParameters& params, const PartMapping & map )
{
    MR_TIMER;
    auto res = offsetOneDirection( mesh, offset, params );
    if ( !res )
        return res;

    auto & resMesh = res.value();

    if ( offset >= 0 )
    {
        // add original mesh to the result with flipping
        resMesh.addMeshPart( mesh, true, {}, {}, map ); // true = with flipping
    }
    else
    {
        resMesh.flipOrientation(); // flip to have inversed offset
        // add original mesh to the result without flipping
        resMesh.addMesh( mesh, map );
    }
    return res;
}

Expected<Mesh> offsetOneDirection( const MeshPart& mp, float offset, const GeneralOffsetParameters& params /*= {} */ )
{
    MR_TIMER;
    const bool unsignedOffset = params.signDetectionMode == SignDetectionMode::Unsigned;
    auto res = generalOffsetMesh( mp, unsignedOffset ? std::abs( offset ) : offset, params );
    if ( !res )
        return res;

    auto& resMesh = res.value();

    if ( unsignedOffset )
    {
        // delete shell faces from resMesh that project on wrong side of input mesh

        // do not trust degenerate faces with huge aspect ratios
        auto badFaces = findDegenerateFaces( mp, 1000 ).value();
        // do not trust only boundary degenerate faces (excluding touching the boundary only by short edge)
        BitSetParallelFor( badFaces, [&] ( FaceId f )
        {
            float perimeter = 0;
            float bdLen = 0;
            for ( EdgeId e : leftRing( mp.mesh.topology, f ) )
            {
                auto elen = mp.mesh.edgeLength( e );
                perimeter += elen;
                if ( mp.mesh.topology.isBdEdge( e, mp.region ) )
                    bdLen += elen;
            }
            if ( perimeter * 0.1f >= bdLen )
                badFaces.reset( f );
        } );
        const auto goodFaces = mp.mesh.topology.getFaceIds( mp.region ) - badFaces;

        // for open input mesh, let us find only necessary portion on the shell
        auto innerFaces = findInnerShellFacesWithSplits( MeshPart{ mp.mesh, &goodFaces }, resMesh,
            {
                .side = offset > 0 ? Side::Positive : Side::Negative
            } );
        resMesh.topology.deleteFaces( resMesh.topology.getValidFaces() - innerFaces );
        resMesh.pack();

        if ( offset < 0 )
            resMesh.flipOrientation();
    }

    return resMesh;
}

Expected<Mesh> offsetPolyline( const Polyline3& polyline, float offset, const OffsetParameters& params /*= {} */ )
{
    MR_TIMER;

    Mesh mesh;
    auto contours = polyline.topology.convertToContours<Vector3f>(
        [&points = polyline.points]( VertId v )
    {
        return points[v];
    } );

    std::vector<EdgeId> newHoles;
    newHoles.reserve( contours.size() );
    for ( auto& cont : contours )
    {
        if ( cont[0] != cont.back() )
            cont.insert( cont.end(), cont.rbegin(), cont.rend() );
        newHoles.push_back( mesh.addSeparateEdgeLoop( cont ) );
    }

    for ( auto h : newHoles )
        makeDegenerateBandAroundHole( mesh, h );

    // Type::Shell is more efficient in this case
    OffsetParameters p = params;
    p.signDetectionMode = SignDetectionMode::Unsigned;

    return offsetMesh( mesh, offset, p );
}

}
