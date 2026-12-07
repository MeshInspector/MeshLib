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
    FaceBitSet cap( mesh.topology.faceSize() ), band( mesh.topology.faceSize() ), scattered( mesh.topology.faceSize() );
    for ( auto f : mesh.topology.getValidFaces() )
    {
        const auto z = mesh.triCenter( f ).z;
        if ( z > 0.5f )
            cap.set( f );
        if ( std::abs( z ) < 0.5f )
            band.set( f );
        // isolated faces with 3 contour edges, pairs of faces with 2, and faces touching only by a vertex
        if ( int( f ) % 5 == 0 || int( f ) % 7 == 0 )
            scattered.set( f );
    }

    for ( const auto & [region, numLoops] : { std::pair{ cap, size_t( 1 ) }, std::pair{ band, size_t( 2 ) }, std::pair{ scattered, size_t( 0 ) } } )
    {
        const auto bds = findLeftBoundary( mesh.topology, region );
        if ( numLoops > 0 )
        {
            EXPECT_EQ( bds.size(), numLoops );
        }
        auto filled = fillContourLeft( mesh.topology, bds );
        filled.resize( region.size() );
        EXPECT_EQ( filled, region );

        const double area = mesh.area( region );
        FaceBitSet fill;
        const auto allArea = fillContourLeftUpToArea( mesh, bds, area * 1.01, fill );
        EXPECT_NEAR( allArea, area, area * 1e-6 );
        fill.resize( region.size() );
        EXPECT_EQ( fill, region );

        // the same bit set is reused: the faces filled before are discarded
        const auto partArea = fillContourLeftUpToArea( mesh, bds, area * 0.5, fill );
        EXPECT_GT( partArea, area * 0.5 );
        EXPECT_NEAR( partArea, mesh.area( fill ), area * 1e-6 );
        EXPECT_LT( fill.count(), region.count() );
        fill.resize( region.size() );
        EXPECT_TRUE( fill.is_subset_of( region ) );

        const auto oneArea = fillContourLeftUpToArea( mesh, bds, 0, fill );
        EXPECT_GT( oneArea, 0 );
        EXPECT_EQ( fill.count(), size_t( 1 ) );
        EXPECT_NEAR( oneArea, mesh.area( fill ), area * 1e-6 );
    }

    const auto cut = findLeftBoundary( mesh.topology, cap );
    EXPECT_EQ( fillContourLeft( mesh.topology, cut[0] ).count(), cap.count() );
    FaceBitSet capFill;
    const auto capFillArea = fillContourLeftUpToArea( mesh, cut[0], mesh.area( cap ) * 0.5, capFill );
    EXPECT_GT( capFillArea, mesh.area( cap ) * 0.5 );
    EXPECT_NEAR( capFillArea, mesh.area( capFill ), 1e-6 );

    // the filling does not enter the ignored faces and does not pass through them
    FaceBitSet ignored( mesh.topology.faceSize() ), belowIgnored( mesh.topology.faceSize() );
    for ( auto f : cap )
    {
        const auto z = mesh.triCenter( f ).z;
        if ( z > 0.7f && z < 0.8f )
            ignored.set( f );
        if ( z < 0.7f )
            belowIgnored.set( f );
    }
    FaceBitSet ignoringFill;
    EXPECT_LE( fillContourLeftUpToArea( mesh, cut[0], mesh.area( cap ), ignoringFill, &ignored ), mesh.area( cap ) );
    ignoringFill.resize( belowIgnored.size() );
    EXPECT_EQ( ignoringFill, belowIgnored );

    // a path followed by the same path in the opposite direction encloses nothing
    EdgePath backAndForth( cut[0].begin(), cut[0].begin() + 5 );
    for ( int i = 4; i >= 0; --i )
        backAndForth.push_back( cut[0][i].sym() );
    EXPECT_EQ( fillContourLeft( mesh.topology, backAndForth ).count(), size_t( 0 ) );
}

} //namespace MR
