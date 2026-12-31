#pragma once

#include "MRDistanceVolumeParams.h"
#include "MRMesh/MRBox.h"
#include "MRMesh/MRParallelFor.h"
#include "MRMesh/MRTimer.h"
#include "MRMesh/MRVector.h"
#include "MRMesh/MRVolumeIndexer.h"
#include <algorithm>
#include <array>
#include <memory>
#include <optional>

namespace MR
{

/// the volume is divided on cubic blocks with this number of voxels along each side
constexpr int cBlockSize = 4;

/// the size of the largest blocks, which are subdivided only if necessary
constexpr int cTopBlockSize = 8 * cBlockSize;

/// what is known about all voxels of each block, State{} by default;
/// most of top blocks have the same state everywhere, so the memory for the states of small blocks is allocated only in the others
template <typename State>
struct VoxelBlockStates
{
    struct TopBlock
    {
        State state{}; ///< of the whole top block if parts is null
        std::unique_ptr<std::array<State, 512>> parts;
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

    State get( const Vector3i& voxelPos ) const
    {
        const auto& top = getTop( voxelPos );
        return top.parts ? ( *top.parts )[partIndex( voxelPos )] : top.state;
    }
};

/// starts from large blocks, and subdivides only those where voxels can be in different states;
/// \param topState the state given to findState for top blocks
/// \param findState ( const Vector3f& center, float radius, State& state ) -> bool, called from parallel threads;
/// gets the ball containing the centers of all voxels of a block, and the state of the larger block that was subdivided;
/// changes it to the state of this block, and returns true if there is no need to subdivide the block
/// \return std::nullopt if the operation was canceled by cb
template <typename State, typename FindState>
std::optional<VoxelBlockStates<State>> findVoxelBlockStates( const DistanceVolumeParams& params, State topState, const FindState& findState, const ProgressCallback& cb )
{
    MR_TIMER;
    const auto& dims = params.dimensions;
    if ( dims.x <= 0 || dims.y <= 0 || dims.z <= 0 )
        return VoxelBlockStates<State>{ .indexer = VolumeIndexer( Vector3i() ), .tops = {} };

    VoxelBlockStates<State> res{ .indexer = VolumeIndexer( ( dims + Vector3i::diagonal( cTopBlockSize - 1 ) ) / cTopBlockSize ), .tops = {} };
    res.tops.resize( res.indexer.size() );

    // to compensate rounding errors in voxel centers and in distances
    const Box3f box( params.origin, params.origin + mult( params.voxelSize, Vector3f( dims ) ) );
    const float tolerance = 1e-3f * params.voxelSize.length() + 1e-6f * std::max( box.min.length(), box.max.length() );

    // different top blocks are filled in different threads
    const auto fill = [&] ( const Vector3i& begin, int size, State state )
    {
        if ( state == State{} )
            return;
        auto& top = res.tops[res.indexer.toVoxelId( begin / cTopBlockSize )];
        if ( size == cTopBlockSize )
        {
            top.state = state;
            return;
        }
        if ( !top.parts )
            top.parts = std::make_unique<std::array<State, 512>>();
        for ( int z = 0; z < size; z += cBlockSize )
            for ( int y = 0; y < size; y += cBlockSize )
                for ( int x = 0; x < size; x += cBlockSize )
                    ( *top.parts )[res.partIndex( begin + Vector3i( x, y, z ) )] = state;
    };

    const auto processBlock = [&] ( const auto& self, const Vector3i& begin, int size, State state ) -> void
    {
        if ( begin.x >= dims.x || begin.y >= dims.y || begin.z >= dims.z )
            return;
        // the ball containing the centers of all voxels of the block
        const Vector3i end( std::min( begin.x + size, dims.x ), std::min( begin.y + size, dims.y ), std::min( begin.z + size, dims.z ) );
        const auto center = params.origin + mult( params.voxelSize, 0.5f * Vector3f( begin + end ) );
        const auto radius = 0.5f * mult( params.voxelSize, Vector3f( end - begin - Vector3i::diagonal( 1 ) ) ).length() + tolerance;

        if ( findState( center, radius, state ) || size == cBlockSize )
            return fill( begin, size, state );
        const int half = size / 2;
        for ( int i = 0; i < 8; ++i )
            self( self, begin + half * Vector3i( i & 1, ( i >> 1 ) & 1, i >> 2 ), half, state );
    };

    if ( !ParallelFor( 0_vox, res.indexer.endId(), [&] ( VoxelId i )
    {
        processBlock( processBlock, cTopBlockSize * res.indexer.toPos( i ), cTopBlockSize, topState );
    }, cb, 1 ) )
        return std::nullopt;
    return res;
}

} //namespace MR
