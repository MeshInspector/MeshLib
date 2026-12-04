#include <MRMesh/MRFillContourByGraphCut.h>
#include <MRMesh/MRMesh.h>
#include <MRMesh/MRCube.h>
#include <MRMesh/MRBitSet.h>
#include <MRMesh/MRConstants.h>
#include <gtest/gtest.h>

namespace MR
{

TEST( MRMesh, FindMinCutBetweenRegionBoundaries )
{
    // open tube with radius 0.5 + |z|, so its narrowest ring is at z = 0
    constexpr int numSegments = 16;
    constexpr int numRings = 9;
    VertCoords points;
    Triangulation t;
    for ( int k = 0; k < numRings; ++k )
    {
        const float z = -1 + 2.0f * k / ( numRings - 1 );
        const float r = 0.5f + std::abs( z );
        for ( int j = 0; j < numSegments; ++j )
        {
            const float a = 2 * PI_F * j / numSegments;
            points.push_back( { r * std::cos( a ), r * std::sin( a ), z } );
            if ( k + 1 == numRings )
                continue;
            const VertId v00( k * numSegments + j ), v01( k * numSegments + ( j + 1 ) % numSegments );
            const VertId v10 = v00 + numSegments, v11 = v01 + numSegments;
            t.push_back( { v00, v01, v11 } );
            t.push_back( { v00, v11, v10 } );
        }
    }
    const auto mesh = Mesh::fromTriangles( std::move( points ), t );

    auto checkNeckCut = [&] ( const FaceBitSet& region )
    {
        const std::vector<FaceId> regionList( begin( region ), end( region ) );
        UndirectedEdgeBitSet cut;
        EXPECT_TRUE( findMinCutBetweenRegionBoundaries( mesh, region, regionList, cut ) );
        EXPECT_EQ( cut.count(), numSegments );
        for ( auto ue : cut )
        {
            EXPECT_EQ( mesh.orgPnt( ue ).z, 0.0f );
            EXPECT_EQ( mesh.destPnt( ue ).z, 0.0f );
        }
    };
    // the whole tube
    checkNeckCut( mesh.topology.getValidFaces() );

    // the middle of the tube, bounded by faces not in the region
    FaceBitSet middle( mesh.topology.faceSize() );
    for ( auto f : mesh.topology.getValidFaces() )
        if ( std::abs( mesh.triCenter( f ).z ) < 0.5f )
            middle.set( f );
    checkNeckCut( middle );

    // closed mesh has no boundary loops
    const auto cube = makeCube();
    const auto& cubeFaces = cube.topology.getValidFaces();
    const std::vector<FaceId> cubeList( begin( cubeFaces ), end( cubeFaces ) );
    UndirectedEdgeBitSet cubeCut;
    EXPECT_FALSE( findMinCutBetweenRegionBoundaries( cube, cubeFaces, cubeList, cubeCut ) );
    EXPECT_EQ( cubeCut.count(), 0 );
}

} //namespace MR
