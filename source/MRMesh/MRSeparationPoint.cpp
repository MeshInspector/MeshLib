#include "MRSeparationPoint.h"
#include "MRParallelFor.h"
#include "MRTimer.h"

namespace MR
{

void SeparationPointStorage::resize( size_t blockCount, size_t blockSize )
{
    blockSize_ = blockSize;
    blocks_.resize( blockCount );
}

int SeparationPointStorage::makeUniqueVids()
{
    MR_TIMER;
    Vector<int> shiftChanges;
    shiftChanges.reserve( blocks_.size() );
    VertId lastShift{ 0 };
    for ( auto & b : blocks_ )
    {
        shiftChanges.push_back( lastShift - b.shift );
        b.shift = lastShift;
        lastShift = b.nextVid();
    }

    ParallelFor( size_t( 0 ), blocks_.size(), [&] ( size_t bi )
    {
        const auto shiftChange = shiftChanges[bi];
        if ( shiftChange == 0 )
            return;
        for ( auto& [_, set] : blocks_[bi].smap )
        {
            for ( auto& sepPoint : set )
                if ( sepPoint )
                    sepPoint += shiftChange;
        }
    } );
    return lastShift;
}

Triangulation SeparationPointStorage::getTriangulation( Vector<VoxelId, FaceId>* outVoxelPerFaceMap ) const
{
    MR_TIMER;
    size_t totalTris = 0;
    for ( const auto & b : blocks_ )
        totalTris += b.tris.size();

    Triangulation res;
    res.reserve( totalTris );
    if ( outVoxelPerFaceMap )
    {
        outVoxelPerFaceMap->clear();
        outVoxelPerFaceMap->reserve( totalTris );
    }
    for ( const auto & b : blocks_ )
    {
        res.insert( end( res ), begin( b.tris ), end( b.tris ) );
        if ( outVoxelPerFaceMap )
            outVoxelPerFaceMap->insert( end( *outVoxelPerFaceMap ),
                begin( b.faceMap ), end( b.faceMap ) );
    }
    return res;
}

void SeparationPointStorage::getPoints( VertCoords & points ) const
{
    MR_TIMER;
    points.resize( blocks_.empty() ? 0 : blocks_.back().nextVid() );
    ParallelFor( size_t( 0 ), blocks_.size(), [&] ( size_t bi )
    {
        VertId v = blocks_[bi].shift;
        for ( const auto & p : blocks_[bi].coords )
            points[v++] = p;
    } );
}

} //namespace MR
