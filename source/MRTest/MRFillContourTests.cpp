#include <MRMesh/MRFillContour.h>
#include <MRMesh/MRMakeSphereMesh.h>
#include <MRMesh/MRMesh.h>
#include <MRMesh/MRRegionBoundary.h>
#include <gtest/gtest.h>

namespace MR
{

TEST( MRMesh, FillContourLeft )
{
    const auto mesh = makeUVSphere( 1.0f, 32, 32 );
    FaceBitSet cap( mesh.topology.faceSize() ), band( mesh.topology.faceSize() );
    for ( auto f : mesh.topology.getValidFaces() )
    {
        const auto z = mesh.triCenter( f ).z;
        if ( z > 0.5f )
            cap.set( f );
        if ( std::abs( z ) < 0.5f )
            band.set( f );
    }

    for ( const auto & [region, numLoops] : { std::pair{ cap, size_t( 1 ) }, std::pair{ band, size_t( 2 ) } } )
    {
        const auto bds = findLeftBoundary( mesh.topology, region );
        EXPECT_EQ( bds.size(), numLoops );
        auto filled = fillContourLeft( mesh.topology, bds );
        filled.resize( region.size() );
        EXPECT_EQ( filled, region );

        const double area = mesh.area( region );
        auto all = fillContourLeftUpToArea( mesh, bds, area * 1.01 );
        EXPECT_FALSE( all.exceeded );
        EXPECT_NEAR( all.area, area, area * 1e-6 );
        all.region.resize( region.size() );
        EXPECT_EQ( all.region, region );

        auto part = fillContourLeftUpToArea( mesh, bds, area * 0.5 );
        EXPECT_TRUE( part.exceeded );
        EXPECT_GT( part.area, area * 0.5 );
        EXPECT_LT( part.region.count(), region.count() );
        part.region.resize( region.size() );
        EXPECT_TRUE( part.region.is_subset_of( region ) );
    }

    const auto cut = findLeftBoundary( mesh.topology, cap );
    EXPECT_EQ( fillContourLeft( mesh.topology, cut[0] ).count(), cap.count() );
}

} //namespace MR
