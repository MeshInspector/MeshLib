#include "MRPointCloudRadius.h"
#include "MRPointCloud.h"
#include "MRBox.h"
#include "MRBitSetParallelFor.h"
#include "MRPointsInBall.h"
#include "MRParallelFor.h"
#include "MRPointsProject.h"
#include "MRFewSmallest.h"
#include "MRTimer.h"
#include <bit>
#include <numeric>

namespace MR
{

float findAvgPointsRadius( const PointCloud& pointCloud, int avgPoints, int samples )
{
    MR_TIMER;

    assert( avgPoints > 0 );
    assert( samples > 0 );
    const auto totalPoints = std::int64_t( pointCloud.validPoints.count() );
    const auto numSamples = std::min( std::int64_t( std::max( samples, 1 ) ), totalPoints );
    Vector<VertId> sampleIds;
    sampleIds.reserve( numSamples );
    std::int64_t rank = 0, nextSampleRank = 0;
    const auto & blocks = pointCloud.validPoints.bits();
    for ( size_t b = 0; b < blocks.size(); ++b )
    {
        const auto blockEndRank = rank + std::popcount( blocks[b] );
        if ( nextSampleRank < blockEndRank )
            for ( auto bits = blocks[b]; bits; bits &= bits - 1, ++rank )
                if ( rank == nextSampleRank )
                {
                    sampleIds.push_back( VertId( b * BitSet::bits_per_block + std::countr_zero( bits ) ) );
                    nextSampleRank = ( std::int64_t( sampleIds.size() ) * totalPoints + numSamples - 1 ) / numSamples;
                }
        rank = blockEndRank;
    }
    if ( sampleIds.empty() )
        return 0;

    tbb::enumerable_thread_specific<FewSmallest<PointsProjectionResult>> perThreadNeis( avgPoints + 1 );

    pointCloud.getAABBTree(); // to avoid multiple calls to tree construction from parallel region,
                      // which can result that two different vertices will start being processed by one thread

    Vector<float> radia( sampleIds.size() );

    ParallelFor( sampleIds, [&]( size_t i )
    {
        const VertId v = sampleIds[i];
        auto & neis = perThreadNeis.local();
        neis.clear();
        assert( neis.maxElms() == avgPoints + 1 );
        findFewClosestPoints( pointCloud.points[v], pointCloud, neis );
        radia[i] = neis.empty() ? 0.0f : std::sqrt( neis.top().distSq );
    } );

    return std::accumulate( radia.begin(), radia.end(), 0.0f ) / radia.size();
}

bool dilateRegion( const PointCloud& pointCloud, VertBitSet& region, float dilation, ProgressCallback cb, const AffineXf3f* xf )
{
    auto regionCopy = region;

    const auto res =  BitSetParallelForAll( region, [&, dilationSq = sqr( dilation )] ( VertId testVertex )
    {
        if ( regionCopy.test( testVertex ) )
            return;

        const Vector3f point = xf ? (*xf)( pointCloud.points[testVertex] ) : pointCloud.points[testVertex];

        findPointsInBall( pointCloud, { point, dilationSq }, [&] ( const PointsProjectionResult & found, const Vector3f&, Ball3f & )
        {
            if ( region.test( found.vId ) )
            {
                regionCopy.set( testVertex, true );
                return Processing::Stop;
            }
            return Processing::Continue;
        }, xf );
    }, cb );

    if ( !res )
        return false;

    region = regionCopy;
    return true;
}

bool erodeRegion( const PointCloud& pointCloud, VertBitSet& region, float erosion, ProgressCallback cb, const AffineXf3f* xf )
{
    auto regionCopy = region;

    const auto res =  BitSetParallelForAll( region, [&, erosionSq = sqr( erosion )] ( VertId testVertex )
    {
        if ( !regionCopy.test( testVertex ) )
            return;

        const Vector3f point = xf ? ( *xf )( pointCloud.points[testVertex] ) : pointCloud.points[testVertex];

        findPointsInBall( pointCloud, { point, erosionSq }, [&] ( const PointsProjectionResult & found, const Vector3f&, Ball3f & )
        {
            if ( !region.test( found.vId ) )
            {
                regionCopy.set( testVertex, false );
                return Processing::Stop;
            }
            return Processing::Continue;
        }, xf );
    }, cb );

    if ( !res )
        return false;

    region = regionCopy;
    return true;
}
}
