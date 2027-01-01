#include <MRMesh/MRPointCloudRadius.h>
#include <MRMesh/MRPointCloud.h>
#include <MRMesh/MRBitSet.h>
#include <MRMesh/MRVector.h>
#include <MRMesh/MRAffineXf3.h>
#include <gtest/gtest.h>
#include <algorithm>
#include <cfloat>

namespace MR
{

TEST( MRMesh, findAvgPointsRadius )
{
    // the distances between neighbor points grow along the line, so the average depends on the points in the sample
    PointCloud pc;
    Vector<float> xs; // of valid points
    for ( int i = 0; i < 1000; ++i )
    {
        const auto x = float( i * i );
        const auto v = pc.addPoint( Vector3f( x, 0, 0 ) );
        if ( i % 3 == 0 || ( i > 300 && i < 600 ) )
            pc.validPoints.reset( v );
        else
            xs.push_back( x );
    }

    const int n = int( xs.size() );
    for ( int samples : { 1, 10, 100, n, 1024, 10'000'000 } ) // n * 10'000'000 does not fit in int
    {
        const int numSamples = std::min( samples, n );
        float sum = 0;
        for ( int k = 0; k < numSamples; ++k )
        {
            const int i = ( k * n + numSamples - 1 ) / numSamples;
            const float prev = i > 0 ? xs[i] - xs[i - 1] : FLT_MAX;
            const float next = i + 1 < n ? xs[i + 1] - xs[i] : FLT_MAX;
            sum += std::min( prev, next );
        }
        EXPECT_FLOAT_EQ( findAvgPointsRadius( pc, 1, samples ), sum / numSamples );
    }
}

TEST( MRMesh, PointCloudDilateErodeRegion )
{
    // 10 points on a line with unit spacing
    PointCloud pc;
    for ( int i = 0; i < 10; ++i )
        pc.addPoint( Vector3f( float( i ), 0, 0 ) );

    auto range = []( int first, int last )
    {
        VertBitSet res( 10 );
        for ( int i = first; i <= last; ++i )
            res.set( VertId( i ) );
        return res;
    };

    auto region = range( 2, 7 );
    EXPECT_TRUE( erodeRegion( pc, region, 0.5f ) );
    EXPECT_EQ( region, range( 2, 7 ) );
    EXPECT_TRUE( erodeRegion( pc, region, 1.5f ) );
    EXPECT_EQ( region, range( 3, 6 ) );
    EXPECT_TRUE( dilateRegion( pc, region, 1.5f ) );
    EXPECT_EQ( region, range( 2, 7 ) );
    EXPECT_TRUE( dilateRegion( pc, region, 1.5f ) );
    EXPECT_EQ( region, range( 1, 8 ) );

    // nothing to erode from if all points are in the region
    region = range( 0, 9 );
    EXPECT_TRUE( erodeRegion( pc, region, 1.5f ) );
    EXPECT_EQ( region, range( 0, 9 ) );

    // distances are measured after transformation
    const auto xf = AffineXf3f::linear( Matrix3f::scale( 2.0f ) );
    region = range( 2, 7 );
    EXPECT_TRUE( erodeRegion( pc, region, 1.5f, {}, &xf ) );
    EXPECT_EQ( region, range( 2, 7 ) );
    EXPECT_TRUE( erodeRegion( pc, region, 2.5f, {}, &xf ) );
    EXPECT_EQ( region, range( 3, 6 ) );

    // removed points do not erode the region
    pc.validPoints.reset( VertId( 8 ) );
    pc.invalidateCaches();
    region = range( 2, 7 );
    EXPECT_TRUE( erodeRegion( pc, region, 1.5f ) );
    EXPECT_EQ( region, range( 3, 7 ) );
}

} //namespace MR
