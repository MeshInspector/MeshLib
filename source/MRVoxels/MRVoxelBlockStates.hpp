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
constexpr int cVoxelBlockSize = 4;

/// the size of the largest blocks, which are subdivided only if necessary
constexpr int cTopVoxelBlockSize = 8 * cVoxelBlockSize;

/// what is known about all voxels of a block
enum class VoxelBlockState : char
{
    Skip,       ///< no voxel has a distance in the requested range
    TooClose,   ///< all voxels are closer to the mesh than the minimal distance, and their signs are not important
    Compute,    ///< nothing, both distance and sign must be found for each voxel
    Outside,    ///< all voxels are outside of the mesh
    Inside,     ///< all voxels are inside the mesh
    FarOutside, ///< all voxels are outside of the mesh, and their exact distances are not necessary
    FarInside   ///< all voxels are inside the mesh, and their exact distances are not necessary
};

/// most of top blocks have the same state everywhere, so the memory for the states of small blocks is allocated only in the others
struct VoxelBlockStates
{
    struct TopBlock
    {
        VoxelBlockState state = VoxelBlockState::Skip; ///< of the whole top block if parts is null
        std::unique_ptr<std::array<VoxelBlockState, 512>> parts;
    };
    VolumeIndexer indexer; ///< of top blocks
    Vector<TopBlock, VoxelId> tops;

    /// the index of the small block with given voxel in TopBlock::parts
    static int partIndex( const Vector3i& voxelPos )
    {
        const auto part = [] ( int c ) { return c % cTopVoxelBlockSize / cVoxelBlockSize; };
        return part( voxelPos.x ) + 8 * ( part( voxelPos.y ) + 8 * part( voxelPos.z ) );
    }

    const TopBlock& getTop( const Vector3i& voxelPos ) const { return tops[indexer.toVoxelId( voxelPos / cTopVoxelBlockSize )]; }

    VoxelBlockState get( const Vector3i& voxelPos ) const
    {
        const auto& top = getTop( voxelPos );
        return top.parts ? ( *top.parts )[partIndex( voxelPos )] : top.state;
    }
};

/// starts from large blocks, and subdivides only those where distances are still needed: in states Compute, Outside and Inside;
/// \param findState ( const Vector3f& center, float radius, VoxelBlockState sign ) -> VoxelBlockState, called from parallel threads,
/// returns the state of the block with the centers of all voxels in given ball; sign is the state of the larger block that was subdivided (Compute if none)
/// \return std::nullopt if the operation was canceled by cb
template <typename FindState>
std::optional<VoxelBlockStates> findVoxelBlockStates( const DistanceVolumeParams& params, const FindState& findState, const ProgressCallback& cb )
{
    MR_TIMER;
    const auto& dims = params.dimensions;
    if ( dims.x <= 0 || dims.y <= 0 || dims.z <= 0 )
        return VoxelBlockStates{ .indexer = VolumeIndexer( Vector3i() ), .tops = {} };

    VoxelBlockStates res{ .indexer = VolumeIndexer( ( dims + Vector3i::diagonal( cTopVoxelBlockSize - 1 ) ) / cTopVoxelBlockSize ), .tops = {} };
    res.tops.resize( res.indexer.size() );

    // to compensate rounding errors in voxel centers and in distances
    const Box3f box( params.origin, params.origin + mult( params.voxelSize, Vector3f( dims ) ) );
    const float tolerance = 1e-3f * params.voxelSize.length() + 1e-6f * std::max( box.min.length(), box.max.length() );

    // different top blocks are filled in different threads
    const auto fill = [&] ( const Vector3i& begin, int size, VoxelBlockState state )
    {
        if ( state == VoxelBlockState::Skip )
            return; // the default state
        auto& top = res.tops[res.indexer.toVoxelId( begin / cTopVoxelBlockSize )];
        if ( size == cTopVoxelBlockSize )
        {
            top.state = state;
            return;
        }
        if ( !top.parts )
        {
            top.parts = std::make_unique<std::array<VoxelBlockState, 512>>();
            top.parts->fill( VoxelBlockState::Skip );
        }
        for ( int z = 0; z < size; z += cVoxelBlockSize )
            for ( int y = 0; y < size; y += cVoxelBlockSize )
                for ( int x = 0; x < size; x += cVoxelBlockSize )
                    ( *top.parts )[VoxelBlockStates::partIndex( begin + Vector3i( x, y, z ) )] = state;
    };

    const auto processBlock = [&] ( const auto& self, const Vector3i& begin, int size, VoxelBlockState sign ) -> void
    {
        if ( begin.x >= dims.x || begin.y >= dims.y || begin.z >= dims.z )
            return;
        // the ball containing the centers of all voxels of the block
        const Vector3i end( std::min( begin.x + size, dims.x ), std::min( begin.y + size, dims.y ), std::min( begin.z + size, dims.z ) );
        const auto center = params.origin + mult( params.voxelSize, 0.5f * Vector3f( begin + end ) );
        const auto radius = 0.5f * mult( params.voxelSize, Vector3f( end - begin - Vector3i::diagonal( 1 ) ) ).length() + tolerance;

        const auto state = findState( center, radius, sign );
        const bool needDistances = state == VoxelBlockState::Compute || state == VoxelBlockState::Outside || state == VoxelBlockState::Inside;
        if ( !needDistances || size == cVoxelBlockSize )
            return fill( begin, size, state );
        const int half = size / 2;
        for ( int i = 0; i < 8; ++i )
            self( self, begin + half * Vector3i( i & 1, ( i >> 1 ) & 1, i >> 2 ), half, state );
    };

    if ( !ParallelFor( 0_vox, res.indexer.endId(), [&] ( VoxelId i )
    {
        processBlock( processBlock, cTopVoxelBlockSize * res.indexer.toPos( i ), cTopVoxelBlockSize, VoxelBlockState::Compute );
    }, cb, 1 ) )
        return std::nullopt;
    return res;
}

} //namespace MR
