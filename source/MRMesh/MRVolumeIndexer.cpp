#include "MRVolumeIndexer.h"
#include "MRBitSet.h"
#include "MRBitSetParallelFor.h"

namespace MR
{

void expandVoxelsMask( VoxelBitSet& mask, const VolumeIndexer& indexer, int expansion )
{
    if ( expansion <= 0 )
    {
        assert( false );
        return;
    }
    VoxelBitSet newBitSet( indexer.size() );
    for ( int iter = 0; iter < expansion; ++iter )
    {
        newBitSet.reset();
        BitSetParallelForAll( mask, [&] ( VoxelId vId )
        {
            if ( mask.test( vId ) )
                return;
            VoxelId edgeVid{};
            bool found = false;
            for ( int step = 0; step < int( OutEdge::Count ); ++step )
            {
                edgeVid = indexer.getNeighbor( vId, OutEdge( step ) );
                if ( edgeVid && mask.test( edgeVid ) )
                {
                    found = true;
                    break;
                }
            }
            if ( found )
                newBitSet.set( vId );
        } );
        mask |= newBitSet;
    }
}

void shrinkVoxelsMask( VoxelBitSet& mask, const VolumeIndexer& indexer, int shrinkage /*= 1 */ )
{
    if ( shrinkage <= 0 )
    {
        assert( false );
        return;
    }
    VoxelBitSet newBitSet( indexer.size() );
    for ( int iter = 0; iter < shrinkage; ++iter )
    {
        newBitSet.reset();
        BitSetParallelFor( mask, [&] ( VoxelId vId )
        {
            VoxelId edgeVid{};
            bool found = false;
            for ( int step = 0; step < int( OutEdge::Count ); ++step )
            {
                edgeVid = indexer.getNeighbor( vId, OutEdge( step ) );
                if ( !edgeVid || !mask.test( edgeVid ) )
                {
                    found = true;
                    break;
                }
            }
            if ( found )
                newBitSet.set( vId );
        } );
        mask -= newBitSet;
    }
}

} //namespace MR
