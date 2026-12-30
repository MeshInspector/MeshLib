#include "MRMeshToDistanceVolume.h"
#include "MRVDBConversions.h"
#include "MRVDBFloatGrid.h"
#include "MRMesh/MRIsNaN.h"
#include "MRMesh/MRMesh.h"
#include "MRMesh/MRDipole.h"
#include "MRMesh/MRTimer.h"
#include "MRMesh/MRVolumeIndexer.h"
#include "MRMesh/MRFastWindingNumber.h"
#include "MRMesh/MRParallelMinMax.h"
#include "MRMesh/MRBitSetParallelFor.h"
#include "MRMesh/MRAABBTree.h"
#include "MRMesh/MRPointsToMeshProjector.h"
#include "MRMesh/MRMeshIntersect.h"
#include "MRMesh/MRParallelFor.h"
#include "MRMesh/MRLine.h"
#include "MRMesh/MRMeshProject.h"
#include "MRMesh/MRBox.h"
#include "MRPch/MROpenVDB.h"
#include "MRPch/MRTBB.h"
#include <algorithm>
#include <array>
#include <optional>
#include <tuple>

namespace MR
{

namespace
{

/// sets the bits of the voxels, which centers are inside the mesh according to given rule;
/// one ray along X through the voxel centers of each row; precise predicates in rayMeshIntersectAll( Line3d )
/// guarantee that every ray crosses a closed surface an even number of times with zero total winding;
/// each task processes 64 whole rows, which occupy whole blocks of the bit set, so no two tasks write in the same block
bool findVoxelsInside( const MeshPart& mp, const DistanceVolumeParams& params, InsideMeshRule rule, VoxelBitSet& res )
{
    const auto& dims = params.dimensions;
    res.clear();
    if ( dims.x <= 0 || dims.y <= 0 || dims.z <= 0 )
        return true;
    res.resize( VolumeIndexer( dims ).size(), false );

    mp.mesh.getAABBTree();
    struct Hit
    {
        float t;
        int winding; // +1 if the ray enters the mesh here, -1 if it leaves
    };
    const auto isInside = [rule] ( int numCrossings, int winding )
    {
        return rule == InsideMeshRule::OddCrossings ? numCrossings % 2 == 1 : winding > 0;
    };
    tbb::enumerable_thread_specific<std::vector<Hit>> hitsPerThread;
    const size_t numRows = size_t( dims.y ) * dims.z;
    return ParallelFor( size_t( 0 ), ( numRows + 63 ) / 64, hitsPerThread, [&] ( size_t chunk, std::vector<Hit> & hits )
    {
        for ( size_t row = chunk * 64; row < std::min( numRows, chunk * 64 + 64 ); ++row )
        {
            const auto y = int( row % dims.y );
            const auto z = int( row / dims.y );
            const Vector3d start( params.origin.x,
                params.origin.y + ( y + 0.5 ) * params.voxelSize.y,
                params.origin.z + ( z + 0.5 ) * params.voxelSize.z );
            hits.clear();
            rayMeshIntersectAll( mp, Line3d( start, Vector3d( 1, 0, 0 ) ), [&hits] ( const MeshIntersectionResult & isec, bool fromFront )
            {
                hits.push_back( { isec.distanceAlongLine, fromFront ? 1 : -1 } );
                return true;
            }, -DBL_MAX, DBL_MAX );
            std::sort( hits.begin(), hits.end(), [] ( const Hit & a, const Hit & b ) { return a.t < b.t; } );

            // walking the ray, set the voxels with centers between the hits where the rule switches to inside and back;
            // the crossings are counted from the voxel to +X infinity, which matters only for a mesh with holes (e.g. in SignDetectionMode::OddCrossings)
            const auto firstVoxel = [&] ( float t ) { return std::clamp( (int)std::ceil( t / params.voxelSize.x - 0.5 ), 0, dims.x ); };
            int numCrossings = int( hits.size() ), winding = 0, xBeg = 0;
            for ( const auto & hit : hits )
            {
                const bool wasInside = isInside( numCrossings, winding );
                --numCrossings;
                winding += hit.winding;
                const bool nowInside = isInside( numCrossings, winding );
                if ( !wasInside && nowInside )
                    xBeg = firstVoxel( hit.t );
                else if ( wasInside && !nowInside )
                {
                    const auto xEnd = firstVoxel( hit.t );
                    if ( xBeg < xEnd )
                        res.set( VoxelId( row * dims.x + xBeg ), xEnd - xBeg, true );
                }
            }
        }
    }, params.cb );
}

/// makes a grid with negative values in the voxels, which centers are inside the mesh according to OpenVDB:
/// separated from infinity by the surface, ignoring triangle orientation
FloatGrid makeInsideGrid( const MeshPart& mp, const DistanceVolumeParams& params )
{
    // SimpleVolume and VdbVolume are shifted on half voxel relative one another, see also VoxelsVolumeAccessor::shift()
    return meshToLevelSet( mp, AffineXf3f::translation( -params.origin - 0.5f * params.voxelSize ), params.voxelSize, 0.5f, params.cb );
}

/// the volume is divided on cubic blocks with this number of voxels along each side
constexpr int cBlockSize = 4;

/// the size of the largest blocks, which are subdivided only if necessary
constexpr int cTopBlockSize = 8 * cBlockSize;

/// what is known about all voxels of a block
enum class BlockState : char
{
    Skip,       ///< no voxel has the distance to mesh in the requested range
    TooClose,   ///< all voxels are closer to the mesh than the minimal distance, and their signs are not important
    Compute,    ///< nothing, both distance and sign must be found for each voxel
    Outside,    ///< all voxels are outside of the mesh
    Inside,     ///< all voxels are inside the mesh
    FarOutside, ///< all voxels are outside of the mesh, and their distances are not important: not less than the maximal distance, or see onlyIsoSurface
    FarInside   ///< all voxels are inside the mesh, and their distances are not important: not less than the maximal distance, or see onlyIsoSurface
};

/// most of top blocks have the same state everywhere, so the memory for the states of small blocks is allocated only in the others
struct BlockStates
{
    struct TopBlock
    {
        BlockState state = BlockState::Skip; ///< of the whole top block if parts is null
        std::unique_ptr<std::array<BlockState, 512>> parts;
    };
    VolumeIndexer indexer; ///< of top blocks
    Vector<TopBlock, VoxelId> tops;

    /// the index of the small block with given voxel in TopBlock::parts
    static int partIndex( const Vector3i& voxelPos )
    {
        const auto part = [] ( int c ) { return c % cTopBlockSize / cBlockSize; };
        return part( voxelPos.x ) + 8 * ( part( voxelPos.y ) + 8 * part( voxelPos.z ) );
    }

    const TopBlock& getTop( const Vector3i& voxelPos ) const { return tops[indexer.toVoxelId( voxelPos / cTopBlockSize )]; }

    BlockState get( const Vector3i& voxelPos ) const
    {
        const auto& top = getTop( voxelPos );
        return top.parts ? ( *top.parts )[partIndex( voxelPos )] : top.state;
    }
};

/// starts from large blocks, and subdivides only those where voxels can be in different states;
/// the signs of blocks are found only in SignDetectionMode::HoleWindingRule;
/// \param onlyIsoSurface see MeshToDistanceVolumeParams
/// \return std::nullopt if the operation was canceled by params.cb
std::optional<BlockStates> findBlockStates( const MeshPart& mp, const DistanceVolumeParams& params, const SignedDistanceToMeshOptions& dist, bool onlyIsoSurface )
{
    MR_TIMER;
    const auto& dims = params.dimensions;
    if ( dims.x <= 0 || dims.y <= 0 || dims.z <= 0 )
        return BlockStates{ .indexer = VolumeIndexer( Vector3i() ), .tops = {} };

    BlockStates res{ .indexer = VolumeIndexer( ( dims + Vector3i::diagonal( cTopBlockSize - 1 ) ) / cTopBlockSize ), .tops = {} };
    res.tops.resize( res.indexer.size() );

    const float minDist = std::sqrt( dist.minDistSq() );
    const float maxDist = std::sqrt( dist.maxDistSq() );
    const bool findSigns = dist.signMode == SignDetectionMode::HoleWindingRule;
    // the winding number of a closed mesh is the same in all points of a ball without triangles, so its value in the center is enough
    const bool closedMesh = findSigns && mp.mesh.topology.isClosed();
    const bool skipTooClose = dist.nullOutsideMinMax || onlyIsoSurface;
    const float maxVoxelSide = std::max( { params.voxelSize.x, params.voxelSize.y, params.voxelSize.z } );

    // to compensate rounding errors in voxel centers and in distances
    const Box3f box( params.origin, params.origin + mult( params.voxelSize, Vector3f( dims ) ) );
    const float tolerance = 1e-3f * params.voxelSize.length() + 1e-6f * std::max( box.min.length(), box.max.length() );

    // different top blocks are filled in different threads
    const auto fill = [&] ( const Vector3i& begin, int size, BlockState state )
    {
        auto& top = res.tops[res.indexer.toVoxelId( begin / cTopBlockSize )];
        if ( size == cTopBlockSize )
        {
            top.state = state;
            return;
        }
        if ( !top.parts )
        {
            top.parts = std::make_unique<std::array<BlockState, 512>>();
            top.parts->fill( BlockState::Skip );
        }
        for ( int z = 0; z < size; z += cBlockSize )
            for ( int y = 0; y < size; y += cBlockSize )
                for ( int x = 0; x < size; x += cBlockSize )
                    ( *top.parts )[BlockStates::partIndex( begin + Vector3i( x, y, z ) )] = state;
    };

    const auto processBlock = [&] ( const auto& self, const Vector3i& begin, int size, BlockState sign ) -> void
    {
        if ( begin.x >= dims.x || begin.y >= dims.y || begin.z >= dims.z )
            return;
        // the ball containing the centers of all voxels of the block
        const Vector3i end( std::min( begin.x + size, dims.x ), std::min( begin.y + size, dims.y ), std::min( begin.z + size, dims.z ) );
        const auto center = params.origin + mult( params.voxelSize, 0.5f * Vector3f( begin + end ) );
        const auto radius = 0.5f * mult( params.voxelSize, Vector3f( end - begin - Vector3i::diagonal( 1 ) ) ).length() + tolerance;

        const auto tooCloseSq = skipTooClose ? sqr( std::max( minDist - radius, 0.0f ) ) : 0.0f;
        const auto proj = findProjection( center, mp, dist.nullOutsideMinMax || !findSigns ? sqr( maxDist + radius ) : FLT_MAX, nullptr, tooCloseSq );
        if ( dist.nullOutsideMinMax && ( !proj || proj.distSq < tooCloseSq ) )
            return; // all voxels are too far from the mesh or too close to it
        if ( onlyIsoSurface && proj.distSq < tooCloseSq )
            return fill( begin, size, BlockState::TooClose );
        if ( !dist.nullOutsideMinMax && !findSigns && !proj )
            return fill( begin, size, BlockState::FarOutside );

        const auto centerDist = std::sqrt( proj.distSq );
        // returns the sign of all points in the ball or BlockState::Compute if they can be different
        const auto findSign = [&] ( float ballRadius )
        {
            if ( centerDist <= ( closedMesh ? 1 : 2 ) * ballRadius ) // closer to an open mesh the winding number usually changes too much
                return BlockState::Compute;
            const auto w = calcFastWindingNumberInBall( mp.mesh.getDipoles(), mp.mesh.getAABBTree(), mp.mesh,
                center, closedMesh ? 0 : ballRadius, centerDist, dist.windingNumberBeta );
            if ( !w.isSameSide( dist.windingNumberThreshold ) )
                return BlockState::Compute;
            return w.center > dist.windingNumberThreshold ? BlockState::Inside : BlockState::Outside;
        };
        if ( findSigns && sign == BlockState::Compute )
            sign = findSign( radius );
        if ( sign != BlockState::Compute )
        {
            const bool inside = sign == BlockState::Inside;
            const bool wrongSide = inside ? dist.minDist > 0 : dist.maxDist < 0; // all distances with this sign are out of range
            if ( dist.nullOutsideMinMax && wrongSide )
                return;
            if ( !dist.nullOutsideMinMax && ( centerDist >= maxDist + radius
                // the voxels adjacent to the block are on the same side of the iso-surface as well: either they have the same sign,
                // or (always in a closed mesh) they are across the surface and not farther from it than one voxel
                || ( onlyIsoSurface && wrongSide && ( closedMesh || findSign( radius + maxVoxelSide ) == sign ) ) ) )
                return fill( begin, size, inside ? BlockState::FarInside : BlockState::FarOutside );
        }

        if ( size == cBlockSize )
            return fill( begin, size, sign );
        const int half = size / 2;
        for ( int i = 0; i < 8; ++i )
            self( self, begin + half * Vector3i( i & 1, ( i >> 1 ) & 1, i >> 2 ), half, sign );
    };

    if ( !ParallelFor( 0_vox, res.indexer.endId(), [&] ( VoxelId i )
    {
        processBlock( processBlock, cTopBlockSize * res.indexer.toPos( i ), cTopBlockSize, BlockState::Compute );
    }, params.cb, 1 ) )
        return std::nullopt;
    return res;
}

} // anonymous namespace

Expected<SimpleVolumeMinMax> meshToDistanceVolume( const MeshPart& mp, const MeshToDistanceVolumeParams& params )
{
    MR_TIMER;
    if ( params.dist.signMode == SignDetectionMode::OpenVDB )
    {
        MeshToVolumeParams m2vPrams
        {
            .type = MeshToVolumeParams::Type::Signed,
            .voxelSize = params.vol.voxelSize,
            // SimpleVolume and VdbVolume are shifted on half voxel relative one another, see also VoxelsVolumeAccessor::shift()
            .worldXf = AffineXf3f::translation( -params.vol.origin - 0.5f * params.vol.voxelSize ),
            .cb = subprogress( params.vol.cb, 0.0f, 0.8f )
        };
        const auto maxDistSq = params.dist.maxDistSq();
        assert( maxDistSq < FLT_MAX ); // the amount of work is proportional to maximal distance
        if ( maxDistSq < FLT_MAX )
        {
            m2vPrams.surfaceOffset = std::sqrt( maxDistSq )
                / std::min( { params.vol.voxelSize.x, params.vol.voxelSize.y, params.vol.voxelSize.z } );
        }
        return meshToDistanceVdbVolume( mp, m2vPrams ).and_then(
            [&params]( VdbVolume && vdbVolume )
            {
                return vdbVolumeToSimpleVolume( vdbVolume, Box3i{ Vector3i( 0, 0, 0 ), params.vol.dimensions }, subprogress( params.vol.cb, 0.8f, 1.0f ) );
            } );
    }

    if ( params.dist.signMode == SignDetectionMode::HoleWindingRule && params.fwn )
    {
        SimpleVolumeMinMax res;
        res.voxelSize = params.vol.voxelSize;
        res.dims = params.vol.dimensions;
        VolumeIndexer indexer( res.dims );
        res.data.resize( indexer.size() );

        assert( !mp.region ); // only whole mesh is supported for now
        auto basis = AffineXf3f( Matrix3f::scale( params.vol.voxelSize ), params.vol.origin + 0.5f * params.vol.voxelSize );
        if ( auto d = params.fwn->calcFromGridWithDistances( res.data, res.dims, basis, params.dist, params.vol.cb ); !d )
        {
            return unexpected( std::move( d.error() ) );
        }
        std::tie( res.min, res.max ) = parallelMinMax( res.data );
        return res;
    }

    float prepared = 0; // stays zero if the preparation has nothing to report
    const auto prepareCb = subprogress( params.vol.cb, [&prepared] ( float v ) { return prepared = 0.2f * v; } );
    const auto func = meshToDistanceFunctionVolumeWithProgress( mp, params, prepareCb );
    if ( !func )
        return unexpected( func.error() );
    return functionVolumeToSimpleVolume( *func, subprogress( params.vol.cb, prepared, 1.0f ) );
}

FunctionVolume meshToDistanceFunctionVolume( const MeshPart& mp, const MeshToDistanceVolumeParams& params )
{
    return *meshToDistanceFunctionVolumeWithProgress( mp, params, {} ); // cannot fail without callback
}

Expected<FunctionVolume> meshToDistanceFunctionVolumeWithProgress( const MeshPart& mp, const MeshToDistanceVolumeParams& params, const ProgressCallback& prepareCb )
{
    std::function<bool( const Vector3i&, int )> sameInBlock;
    return meshToDistanceFunctionVolumeWithBlocks( mp, params, prepareCb, sameInBlock );
}

Expected<FunctionVolume> meshToDistanceFunctionVolumeWithBlocks( const MeshPart& mp, const MeshToDistanceVolumeParams& params,
    const ProgressCallback& prepareCb, std::function<bool( const Vector3i&, int )>& outSameInBlock )
{
    outSameInBlock = {};
    MR_TIMER;
    // prepare all trees before returned function will be called from parallel threads
    mp.mesh.getAABBTree();
    if ( params.dist.signMode == SignDetectionMode::HoleWindingRule )
    {
        assert( !mp.region ); // only whole mesh is supported for now
        mp.mesh.getDipoles();
    }

    const float blocksProgress = params.dist.signMode == SignDetectionMode::OpenVDB ? 0.9f : 0.0f; // when the signs of voxels are found
    // in OddCrossings mode (by one ray per row of voxels) and in OpenVDB mode, the signs of all voxels are found first, and then only unsigned distances are computed
    std::shared_ptr<VoxelBitSet> insideVoxels;
    FloatGrid insideGrid;
    auto distOp = params.dist;
    if ( distOp.signMode == SignDetectionMode::Unsigned )
        distOp.minDist = std::max( distOp.minDist, 0.0f ); // as in signedDistanceToMesh
    const bool limitedRange = distOp.nullOutsideMinMax && ( distOp.minDistSq() > 0 || distOp.maxDistSq() < FLT_MAX );
    if ( distOp.signMode == SignDetectionMode::OddCrossings || distOp.signMode == SignDetectionMode::OpenVDB )
    {
        auto volParams = params.vol;
        if ( distOp.signMode == SignDetectionMode::OddCrossings )
        {
            insideVoxels = std::make_shared<VoxelBitSet>();
            volParams.cb = {}; // the rays take little time compared to the distances, so they report no progress and cannot be canceled
            findVoxelsInside( mp, volParams, InsideMeshRule::OddCrossings, *insideVoxels );
        }
        else
        {
            volParams.cb = subprogress( prepareCb, 0.0f, blocksProgress );
            insideGrid = makeInsideGrid( mp, volParams );
            if ( !insideGrid )
                return unexpectedOperationCanceled();
        }
        distOp.signMode = SignDetectionMode::Unsigned;
        distOp.minDist = std::sqrt( params.dist.minDistSq() );
        distOp.maxDist = std::sqrt( params.dist.maxDistSq() );
    }

    // in HoleWindingRule mode, the blocks save time even if no voxel can be skipped, because the winding number is not computed in each voxel
    std::shared_ptr<const BlockStates> blocks;
    const bool onlyIsoSurface = params.onlyIsoSurface && !distOp.nullOutsideMinMax
        && ( params.dist.signMode == SignDetectionMode::HoleWindingRule || params.dist.signMode == SignDetectionMode::Unsigned || params.dist.signMode == SignDetectionMode::OpenVDB );
    // otherwise no iso-value is far enough from both limits
    assert( !onlyIsoSurface || params.dist.maxDist - params.dist.minDist >= 2 * std::max( { params.vol.voxelSize.x, params.vol.voxelSize.y, params.vol.voxelSize.z } ) );
    if ( limitedRange || onlyIsoSurface || distOp.signMode == SignDetectionMode::HoleWindingRule )
    {
        auto volParams = params.vol;
        volParams.cb = subprogress( prepareCb, blocksProgress, 1.0f );
        auto states = findBlockStates( mp, volParams, distOp, onlyIsoSurface );
        if ( !states )
            return unexpectedOperationCanceled();
        blocks = std::make_shared<BlockStates>( std::move( *states ) );
        outSameInBlock = [blocks] ( const Vector3i& minPos, int size )
        {
            static_assert( cTopBlockSize == 32 && 2 * cBlockSize == 8 );
            assert( size == 32 || size == 8 );
            const auto state = blocks->get( minPos );
            if ( state != BlockState::TooClose && state != BlockState::FarOutside && state != BlockState::FarInside )
                return false;
            if ( !blocks->getTop( minPos ).parts )
                return true;
            if ( size == cTopBlockSize )
                return false;
            for ( int i = 1; i < 8; ++i )
                if ( blocks->get( minPos + cBlockSize * Vector3i( i & 1, ( i >> 1 ) & 1, i >> 2 ) ) != state )
                    return false;
            return true;
        };
    }

    // to compute only the distances of the voxels with known signs
    auto unsignedOp = distOp;
    unsignedOp.signMode = SignDetectionMode::Unsigned;
    unsignedOp.minDist = std::sqrt( distOp.minDistSq() );
    unsignedOp.maxDist = std::sqrt( distOp.maxDistSq() );

    return FunctionVolume
    {
        .data = [params, distOp, unsignedOp, mp, insideVoxels, insideGrid, blocks, onlyIsoSurface, indexer = VolumeIndexer( params.vol.dimensions )] ( const Vector3i& pos ) -> float
        {
            assert( !insideVoxels || indexer.isInDims( pos ) ); // the signs are found only for the voxels of the volume
            const auto state = blocks && indexer.isInDims( pos ) ? blocks->get( pos ) : BlockState::Compute;
            if ( state == BlockState::Skip )
                return cQuietNan;
            if ( state == BlockState::TooClose )
                return unsignedOp.minDist;
            const auto isInsideGrid = [&] { return insideGrid->tree().getValue( openvdb::Coord( pos.x, pos.y, pos.z ) ) < 0; };
            if ( state == BlockState::FarOutside ) // the signs of blocks are unknown if there is insideGrid, but they are the same in the whole block
                return insideGrid && isInsideGrid() ? -unsignedOp.maxDist : unsignedOp.maxDist;
            if ( state == BlockState::FarInside )
                return -unsignedOp.maxDist;
            const bool signKnown = insideVoxels || insideGrid || state != BlockState::Compute;
            const bool inside = insideGrid ? isInsideGrid() : insideVoxels ? insideVoxels->test( indexer.toVoxelId( pos ) ) : state == BlockState::Inside;
            const auto& range = params.dist;
            if ( signKnown && range.nullOutsideMinMax && ( inside ? range.minDist > 0 : range.maxDist < 0 ) )
                return cQuietNan; // all distances with this sign are out of range
            if ( onlyIsoSurface && insideGrid && inside && range.minDist > 0 )
                return -unsignedOp.maxDist; // inner voxels are far from the iso-surface at a positive distance

            const auto coord = Vector3f( pos ) + Vector3f::diagonal( 0.5f );
            const auto voxelCenter = params.vol.origin + mult( params.vol.voxelSize, coord );
            const auto absDist = signedDistanceToMesh( mp, voxelCenter, signKnown || onlyIsoSurface ? unsignedOp : distOp );
            if ( !absDist )
                return cQuietNan;
            if ( onlyIsoSurface && !signKnown && distOp.signMode == SignDetectionMode::HoleWindingRule )
            {
                if ( *absDist <= unsignedOp.minDist )
                    return unsignedOp.minDist; // all neighbor voxels are also on the same side of the iso-surface independently of the signs
                return mp.mesh.isOutside( voxelCenter, distOp.windingNumberThreshold, distOp.windingNumberBeta ) ? *absDist : -*absDist;
            }
            const auto dist = inside ? -*absDist : *absDist;
            if ( signKnown && range.nullOutsideMinMax && ( dist < range.minDist || dist > range.maxDist ) )
                return cQuietNan;
            return dist;
        },
        .dims = params.vol.dimensions,
        .voxelSize = params.vol.voxelSize
    };
}

Expected<SimpleBinaryVolume> makeCloseToMeshVolume( const MeshPart& mp, const CloseToMeshVolumeParams& params )
{
    MR_TIMER;
    assert( params.closeDist >= 0 );
    SimpleBinaryVolume res;
    res.voxelSize = params.vol.voxelSize;
    res.dims = params.vol.dimensions;
    VolumeIndexer indexer( res.dims );
    res.data.resize( indexer.size(), false );

    mp.mesh.getAABBTree();
    if ( !BitSetParallelForAll( res.data, [&, closeDistSq = sqr( params.closeDist )] ( VoxelId i )
    {
        const auto pos = indexer.toPos( i );
        const auto coord = Vector3f( pos ) + Vector3f::diagonal( 0.5f );
        const auto voxelCenter = params.vol.origin + mult( params.vol.voxelSize, coord );
        const auto anythingWithinCloseDist = findProjection( voxelCenter, mp, closeDistSq, params.meshToWorld, closeDistSq );
        if ( anythingWithinCloseDist )
            res.data.set( i );
    }, params.vol.cb ) )
        return unexpectedOperationCanceled();

    return res;
}

Expected<SimpleBinaryVolume> makeInsideMeshVolume( const MeshPart& mp, const DistanceVolumeParams& params, InsideMeshRule rule )
{
    MR_TIMER;
    if ( !mp.mesh.topology.isClosed( mp.region ) )
        return unexpected( "Only closed mesh can be converted to inside volume" );

    SimpleBinaryVolume res;
    res.voxelSize = params.voxelSize;
    res.dims = params.dimensions;
    if ( !findVoxelsInside( mp, params, rule, res.data ) )
        return unexpectedOperationCanceled();

    return res;
}

Expected<SimpleBinaryVolume> makeInsideMeshVolumeVdb( const MeshPart& mp, const DistanceVolumeParams& params )
{
    MR_TIMER;
    if ( !mp.mesh.topology.isClosed( mp.region ) )
        return unexpected( "Only closed mesh can be converted to inside volume" );

    auto gridParams = params;
    gridParams.cb = subprogress( params.cb, 0.0f, 0.8f );
    const auto grid = makeInsideGrid( mp, gridParams );
    if ( !grid )
        return unexpectedOperationCanceled();

    SimpleBinaryVolume res;
    res.voxelSize = params.voxelSize;
    res.dims = params.dimensions;
    VolumeIndexer indexer( res.dims );
    res.data.resize( indexer.size(), false );

    tbb::enumerable_thread_specific accessorPerThread( grid->getConstAccessor() );
    if ( !BitSetParallelForAll( res.data, [&] ( VoxelId i )
    {
        const auto pos = indexer.toPos( i );
        if ( accessorPerThread.local().getValue( openvdb::Coord( pos.x, pos.y, pos.z ) ) < 0 )
            res.data.set( i );
    }, subprogress( params.cb, 0.8f, 1.0f ) ) )
        return unexpectedOperationCanceled();

    return res;
}

Expected<SimpleVolumeMinMax> meshRegionToIndicatorVolume( const Mesh& mesh, const FaceBitSet& region,
    float offset, const DistanceVolumeParams& params )
{
    MR_TIMER;
    if ( !region.any() )
    {
        assert( false );
        return unexpected( "empty region" );
    }

    SimpleVolumeMinMax res;
    res.voxelSize = params.voxelSize;
    res.dims = params.dimensions;
    VolumeIndexer indexer( res.dims );
    res.data.resize( indexer.size() );

    AABBTree regionTree( { mesh, &region } );
    const FaceBitSet notRegion = mesh.topology.getValidFaces() - region;
    //TODO: check that notRegion is not empty
    AABBTree notRegionTree( { mesh, &notRegion } );

    const auto voxelSize = std::max( { params.voxelSize.x, params.voxelSize.y, params.voxelSize.z } );

    if ( !ParallelFor( 0_vox, indexer.endId(), [&]( VoxelId i )
    {
        const auto coord = Vector3f( indexer.toPos( i ) ) + Vector3f::diagonal( 0.5f );
        auto voxelCenter = params.origin + mult( params.voxelSize, coord );

        // minimum of given offset distance parameter and the distance to not-region part of mesh
        const auto distToNotRegion = std::sqrt( findProjectionSubtree( voxelCenter, mesh, notRegionTree, sqr( offset ) ).distSq );

        const auto maxDistSq = sqr( distToNotRegion + voxelSize );
        const auto minDistSq = sqr( std::max( distToNotRegion - voxelSize, 0.0f ) );
        const auto distToRegion = std::sqrt( findProjectionSubtree( voxelCenter, mesh, regionTree, maxDistSq, nullptr, minDistSq ).distSq );

        res.data[i] = distToRegion - distToNotRegion;
    }, params.cb ) )
        return unexpectedOperationCanceled();

    std::tie( res.min, res.max ) = parallelMinMax( res.data );

    return res;
}

Expected<std::array<SimpleVolumeMinMax, 3>> meshToDirectionVolume( const MeshToDirectionVolumeParams& params )
{
    MR_TIMER;
    VolumeIndexer indexer( params.vol.dimensions );
    std::vector<MeshProjectionResult> projs;

    auto getPoint = [&indexer, &params] ( VoxelId i )
    {
        const auto c = Vector3f( indexer.toPos( i ) ) + Vector3f::diagonal( 0.5f );
        return params.vol.origin + mult( params.vol.voxelSize, c );
    };

    {
        VertCoords points( indexer.size() );
        for ( auto i = VoxelId( size_t( 0 ) ); i < indexer.size(); ++i )
        {
            points[VertId( size_t( i ) )] = getPoint( i );
        }
        params.projector->findProjections( projs, points );
    }

    std::array<SimpleVolumeMinMax, 3> res;
    for ( auto& v : res )
    {
        v.voxelSize = params.vol.voxelSize;
        v.dims = params.vol.dimensions;
        v.data.resize( indexer.size() );
    }

    for ( auto i = VoxelId( size_t( 0 ) ); i < indexer.size(); ++i )
    {
        const auto d = ( getPoint( i ) - projs[i].proj.point ).normalized();
        res[0].data[i] = d.x;
        res[1].data[i] = d.y;
        res[2].data[i] = d.z;
    }

    for ( auto& v : res )
    {
        std::tie( v.min, v.max ) = parallelMinMax( v.data );
    }

    return res;
}


} //namespace MR
