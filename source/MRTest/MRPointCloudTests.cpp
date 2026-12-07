#include <MRMesh/MRPointCloud.h>
#include <gtest/gtest.h>
#include <tuple>

namespace MR
{

TEST( MRMesh, PointCloudLexicographicalOrder )
{
    // many coincident points, so that the parallel sort splits them between threads
    PointCloud cloud;
    for ( int i = 0; i < 10000; ++i )
        cloud.points.push_back( Vector3f( float( i % 3 ), 0.0f, float( i % 2 ) ) );
    cloud.validPoints.resize( cloud.points.size(), true );
    cloud.validPoints.reset( 5_v );

    const auto order = cloud.getLexicographicalOrder();
    ASSERT_EQ( order.size(), cloud.points.size() - 1 );
    for ( size_t i = 1; i < order.size(); ++i )
    {
        const auto & a = cloud.points[order[i - 1]];
        const auto & b = cloud.points[order[i]];
        EXPECT_TRUE( std::tuple( a.x, a.y, a.z, order[i - 1] ) < std::tuple( b.x, b.y, b.z, order[i] ) );
    }
}

} // namespace MR
