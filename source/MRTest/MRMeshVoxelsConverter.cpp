#ifndef MESHLIB_NO_VOXELS

#include "MRVoxels/MRBoolean.h"
#include "MRVoxels/MRCalcDims.h"
#include "MRVoxels/MRMarchingCubes.h"
#include "MRVoxels/MRMeshToDistanceVolume.h"
#include "MRVoxels/MROffset.h"
#include "MRVoxels/MRPointsToDistanceVolume.h"
#include "MRVoxels/MRPolylineToVoxels.h"
#include "MRVoxels/MRVDBConversions.h"
#include "MRVoxels/MRVDBFloatGrid.h"
#include "MRVoxels/MRVoxelsVolume.h"
#include "MRVoxels/MRVoxelsLoad.h"
#include "MRVoxels/MRVoxelsSave.h"
#include "MRMesh/MRCube.h"
#include "MRMesh/MRMakeSphereMesh.h"
#include "MRMesh/MRVolumeIndexer.h"
#include "MRMesh/MRMeshDistance.h"
#include "MRMesh/MRDipole.h"
#include "MRMesh/MRMeshComponents.h"
#include "MRMesh/MRUVSphere.h"
#include "MRMesh/MRFastWindingNumber.h"
#include "MRMesh/MRAABBTree.h"
#include "MRMesh/MRMeshProject.h"
#include "MRMesh/MRTorus.h"
#include "MRMesh/MRCylinder.h"
#include "MRMesh/MRMesh.h"
#include "MRMesh/MRPolyline.h"
#include "MRMesh/MRParallelFor.h"
#include "MRMesh/MRPointCloud.h"
#include <gtest/gtest.h>
#include "MRPch/MRSpdlog.h"
#include "MRPch/MRTBB.h"
#include <openvdb/version.h>

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <climits>
#include <cmath>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace MR
{

// below test crashed on Fedora 40 and 41 because of incompatibility between VDB and TBB
TEST( MRMesh, VersionVDB )
{
#if defined TBB_VERSION_PATCH
    spdlog::info( "TBB version: {}.{}.{}", TBB_VERSION_MAJOR, TBB_VERSION_MINOR, TBB_VERSION_PATCH );
#else
    spdlog::info( "TBB version: {}.{}", TBB_VERSION_MAJOR, TBB_VERSION_MINOR );
#endif
    spdlog::info( "OpenVDB version: {}", OPENVDB_LIBRARY_VERSION_STRING );
}

TEST( MRMesh, MeshVoxelsConverterSelfIntersections )
{
    auto torus = makeTorusWithSelfIntersections( 2.f, 1.f, 10, 10 );
    MeshVoxelsConverter converter;
    converter.voxelSize = 0.1f;
    auto grid = converter( torus );
    torus = converter( grid );
    ASSERT_GT( torus.volume(), 0.f );
}

TEST( MRMesh, MakeInsideMeshVolume )
{
    const auto sphere = makeSphere( { .radius = 1.0f, .numMeshVertices = 10000 } );
    DistanceVolumeParams params;
    params.origin = Vector3f::diagonal( -1.5f );
    params.voxelSize = Vector3f::diagonal( 0.1f );
    params.dimensions = Vector3i::diagonal( 30 );
    using MakeInside = Expected<SimpleBinaryVolume>( * )( const MeshPart&, const DistanceVolumeParams& );
    for ( MakeInside makeInside : {
        MakeInside( [] ( const MeshPart& mp, const DistanceVolumeParams& p ) { return makeInsideMeshVolume( mp, p, InsideMeshRule::OddCrossings ); } ),
        MakeInside( [] ( const MeshPart& mp, const DistanceVolumeParams& p ) { return makeInsideMeshVolume( mp, p, InsideMeshRule::PositiveWinding ); } ),
        MakeInside( [] ( const MeshPart& mp, const DistanceVolumeParams& p ) { return makeInsideMeshVolumeVdb( mp, p ); } ) } )
    {
        const auto vol = makeInside( sphere, params );
        ASSERT_TRUE( vol.has_value() );
        EXPECT_EQ( vol->dims, params.dimensions );

        const VolumeIndexer indexer( vol->dims );
        int numChecked = 0;
        for ( size_t n = 0; n < indexer.size(); ++n )
        {
            const VoxelId i( n );
            const auto center = params.origin + mult( params.voxelSize, Vector3f( indexer.toPos( i ) ) + Vector3f::diagonal( 0.5f ) );
            const auto r = center.length();
            if ( std::abs( r - 1.0f ) < 0.02f )
                continue; // too close to the surface approximated by triangles
            EXPECT_EQ( vol->data.test( i ), r < 1.0f );
            ++numChecked;
        }
        EXPECT_GT( numChecked, 25000 );
    }
}

TEST( MRMesh, MakeInsideMeshVolumeRules )
{
    auto makeSphereAt = [] ( float radius, const Vector3f& center, bool flip )
    {
        auto res = makeSphere( { .radius = radius, .numMeshVertices = 3000 } );
        res.transform( AffineXf3f::translation( center ) );
        if ( flip )
            res.topology.flipOrientation();
        return res;
    };
    DistanceVolumeParams params;
    params.origin = Vector3f::diagonal( -2.5f );
    params.voxelSize = Vector3f::diagonal( 0.1f );
    params.dimensions = Vector3i::diagonal( 50 );
    const VolumeIndexer indexer( params.dimensions );

    // returns { odd crossings, positive winding, OpenVDB } inside-values of the voxel containing point p
    auto probe = [&] ( const Mesh& mesh, const Vector3f& p )
    {
        const auto vox = indexer.toVoxelId( Vector3i( div( p - params.origin, params.voxelSize ) ) );
        return std::array<bool, 3>{
            makeInsideMeshVolume( mesh, params, InsideMeshRule::OddCrossings )->data.test( vox ),
            makeInsideMeshVolume( mesh, params, InsideMeshRule::PositiveWinding )->data.test( vox ),
            makeInsideMeshVolumeVdb( mesh, params )->data.test( vox ) };
    };
    using B = std::array<bool, 3>;

    // two overlapping spheres, not united
    auto twoSpheres = makeSphereAt( 1, { -0.5f, 0, 0 }, false );
    twoSpheres.addMesh( makeSphereAt( 1, { 0.5f, 0, 0 }, false ) );
    EXPECT_EQ( probe( twoSpheres, { 0.05f, 0.05f, 0.05f } ), B( { false, true, true } ) ); // in both spheres
    EXPECT_EQ( probe( twoSpheres, { 1.15f, 0.05f, 0.05f } ), B( { true, true, true } ) ); // in one sphere
    EXPECT_EQ( probe( twoSpheres, { 2.05f, 0.05f, 0.05f } ), B( { false, false, false } ) ); // outside

    // hollow shell: the inner sphere looks inside the cavity, or wrongly outside
    for ( bool flipInner : { true, false } )
    {
        auto shell = makeSphereAt( 1.8f, {}, false );
        shell.addMesh( makeSphereAt( 1, {}, flipInner ) );
        EXPECT_EQ( probe( shell, { 0.05f, 0.05f, 0.05f } ), B( { false, !flipInner, true } ) ); // in the cavity
        EXPECT_EQ( probe( shell, { 1.45f, 0.05f, 0.05f } ), B( { true, true, true } ) ); // in the wall
    }
}

// the returned function must stay valid after polylineToFunctionVolume has returned
TEST( MRMesh, PolylineToFunctionVolume )
{
    const Polyline3 polyline( Contour3f{ { 0, 0, 0 }, { 1, 0, 0 }, { 1, 1, 0.5f } } );
    PolylineToVolumeParams params;
    params.vol.origin = Vector3f::diagonal( -0.5f );
    params.vol.voxelSize = Vector3f::diagonal( 0.2f );
    params.vol.dimensions = Vector3i::diagonal( 10 );
    const auto simple = polylineToSimpleVolume( polyline, params );
    ASSERT_TRUE( simple.has_value() );
    const auto func = polylineToFunctionVolume( polyline, params );
    ASSERT_TRUE( func.has_value() );
    const VolumeIndexer indexer( params.vol.dimensions );
    for ( auto i = 0_vox; i < indexer.endId(); ++i )
        EXPECT_EQ( func->data( indexer.toPos( i ) ), simple->data[i] );
}

TEST( MRMesh, MeshToDistanceVolumeOddCrossings )
{
    const auto torus = makeTorus( 1.0f, 0.4f, 64, 32 );
    MeshToDistanceVolumeParams params;
    params.vol.origin = Vector3f( -1.5f, -1.5f, -0.5f );
    params.vol.voxelSize = Vector3f::diagonal( 0.05f );
    params.vol.dimensions = Vector3i( 60, 60, 20 );
    params.dist.signMode = SignDetectionMode::OddCrossings;
    const auto vol = meshToDistanceVolume( torus, params );
    ASSERT_TRUE( vol.has_value() );

    auto unsignedOp = params.dist;
    unsignedOp.signMode = SignDetectionMode::Unsigned;
    const VolumeIndexer indexer( vol->dims );
    int numInside = 0, numChecked = 0;
    for ( size_t n = 0; n < indexer.size(); ++n )
    {
        const VoxelId i( n );
        const auto center = params.vol.origin + mult( params.vol.voxelSize, Vector3f( indexer.toPos( i ) ) + Vector3f::diagonal( 0.5f ) );
        const auto dist = signedDistanceToMesh( torus, center, unsignedOp );
        ASSERT_TRUE( dist.has_value() );
        EXPECT_EQ( std::abs( vol->data[i] ), *dist );

        // signed distance to the exact torus, from which the triangles deviate less than 0.005
        const auto torusDist = std::hypot( std::hypot( center.x, center.y ) - 1.0f, center.z ) - 0.4f;
        if ( std::abs( torusDist ) < 0.01f )
            continue;
        EXPECT_EQ( vol->data[i] < 0, torusDist < 0 );

        // the same as from the ray of signedDistanceToMesh for this voxel
        const auto signedDist = signedDistanceToMesh( torus, center, params.dist );
        ASSERT_TRUE( signedDist.has_value() );
        EXPECT_EQ( vol->data[i], *signedDist );
        ++numChecked;
        if ( torusDist < 0 )
            ++numInside;
    }
    EXPECT_GT( numInside, 5000 );
    EXPECT_GT( numChecked, 60000 );
}

// limiting signed distances must reject exactly the distances out of the range
TEST( MRMesh, SignedDistanceLimits )
{
    const auto torus = makeTorus( 1.0f, 0.4f, 32, 16 );
    MeshToDistanceVolumeParams params;
    params.vol.origin = Vector3f( -1.6f, -1.6f, -0.6f );
    params.vol.voxelSize = Vector3f::diagonal( 0.1f );
    params.vol.dimensions = Vector3i( 32, 32, 12 );
    const VolumeIndexer indexer( params.vol.dimensions );
    for ( auto signMode : { SignDetectionMode::Unsigned, SignDetectionMode::ProjectionNormal, SignDetectionMode::OddCrossings, SignDetectionMode::HoleWindingRule } )
    {
        params.dist = {};
        params.dist.signMode = signMode;
        const auto all = meshToDistanceVolume( torus, params );
        ASSERT_TRUE( all.has_value() );
        const auto allFunc = functionVolumeToSimpleVolume( meshToDistanceFunctionVolume( torus, params ) );
        ASSERT_TRUE( allFunc.has_value() );
        for ( auto [minDist, maxDist] : { std::pair( 0.1f, 0.2f ), std::pair( -0.2f, -0.1f ), std::pair( -0.05f, 0.15f ), std::pair( -0.15f, 0.05f ),
            std::pair( -FLT_MAX, 0.1f ), std::pair( -0.1f, FLT_MAX ), std::pair( -FLT_MAX, -0.1f ), std::pair( 0.1f, FLT_MAX ) } )
        {
            params.dist.minDist = minDist;
            params.dist.maxDist = maxDist;
            const auto vol = meshToDistanceVolume( torus, params );
            ASSERT_TRUE( vol.has_value() );
            const auto func = meshToDistanceFunctionVolume( torus, params );
            int numValid = 0, numDiff = 0;
            for ( auto i = 0_vox; i < indexer.endId(); ++i )
            {
                // the volume and the function can round voxel centers differently
                for ( auto [d, v] : { std::pair( all->data[i], vol->data[i] ), std::pair( allFunc->data[i], func.data( indexer.toPos( i ) ) ) } )
                {
                    const bool valid = d >= minDist && d <= maxDist;
                    if ( valid )
                        ++numValid;
                    if ( valid ? v != d : !std::isnan( v ) )
                        ++numDiff;
                }
            }
            EXPECT_EQ( numDiff, 0 );
            EXPECT_EQ( numValid > 0, signMode != SignDetectionMode::Unsigned || maxDist > 0 );
        }
    }
}

// skipping of voxels in large blocks must not change the distances
TEST( MRMesh, MeshToDistanceVolumeSkipBlocks )
{
    // two overlapping spheres, not united
    auto mesh = makeSphere( { .radius = 1, .numMeshVertices = 300 } );
    const auto firstSphere = mesh.topology.getValidFaces();
    auto second = mesh;
    second.transform( AffineXf3f::translation( { 1.2f, 0, 0 } ) );
    mesh.addMesh( second );

    // the volume is much longer than the mesh to have large blocks both too close and too far
    MeshToDistanceVolumeParams params;
    params.vol.origin = Vector3f( -1.6f, -1.55f, -1.5f );
    params.vol.voxelSize = Vector3f( 0.14f, 0.16f, 0.18f );
    params.vol.dimensions = Vector3i( 66, 20, 18 );
    const VolumeIndexer indexer( params.vol.dimensions );
    for ( const auto& mp : { MeshPart( mesh ), MeshPart( mesh, &firstSphere ) } )
    for ( auto signMode : { SignDetectionMode::Unsigned, SignDetectionMode::ProjectionNormal, SignDetectionMode::OddCrossings, SignDetectionMode::HoleWindingRule } )
    {
        if ( mp.region && signMode == SignDetectionMode::HoleWindingRule )
            continue; // regions are not supported
        params.dist = {};
        params.dist.signMode = signMode;
        const auto allFunc = meshToDistanceFunctionVolume( mp, params );
        const auto all = functionVolumeToSimpleVolume( allFunc );
        ASSERT_TRUE( all.has_value() );
        for ( auto [minDist, maxDist] : { std::pair( -0.1f, 0.1f ), std::pair( 0.2f, 0.4f ), std::pair( -0.4f, -0.2f ), std::pair( -FLT_MAX, 0.3f ), std::pair( 4.0f, FLT_MAX ) } )
        {
            if ( signMode == SignDetectionMode::Unsigned && maxDist < 0 )
                continue;
            params.dist.minDist = minDist;
            params.dist.maxDist = maxDist;
            const auto isSame = [minDist, maxDist] ( float d, float limited )
            {
                return d >= minDist && d <= maxDist ? limited == d : std::isnan( limited );
            };
            const auto func = meshToDistanceFunctionVolume( mp, params );
            const auto vol = functionVolumeToSimpleVolume( func );
            ASSERT_TRUE( vol.has_value() );
            int numValid = 0, numDiff = 0;
            for ( auto i = 0_vox; i < indexer.endId(); ++i )
            {
                if ( !isSame( all->data[i], vol->data[i] ) )
                    ++numDiff;
                if ( !std::isnan( vol->data[i] ) )
                    ++numValid;
            }
            EXPECT_EQ( numDiff, 0 );
            EXPECT_GT( numValid, 100 );
            EXPECT_LT( numValid, (int)indexer.size() / 2 );

            // the signs in OddCrossings mode are known only inside the volume
            if ( signMode != SignDetectionMode::OddCrossings )
            {
                for ( const auto& pos : { Vector3i( -50, 10, 9 ), Vector3i( 12, 60, 9 ), Vector3i( 12, 10, -40 ), Vector3i( 100, 10, 9 ) } )
                    EXPECT_TRUE( isSame( allFunc.data( pos ), func.data( pos ) ) );
            }
        }
    }

    // such dimensions are computed from the bounding box of an empty mesh
    params.vol.dimensions = Vector3i::diagonal( -INT_MAX );
    params.dist = {};
    params.dist.minDist = -0.1f;
    params.dist.maxDist = 0.1f;
    EXPECT_NO_THROW( meshToDistanceFunctionVolume( Mesh{}, params ) );
}

// skipping of voxels in the blocks without close points must not change the distances
TEST( MRMesh, PointsToDistanceVolumeSkipBlocks )
{
    // far from the origin, rounding errors are comparable with the size of a voxel
    for ( const bool farFromOrigin : { false, true } )
    {
        PointsToDistanceVolumeParams params;
        params.origin = Vector3f( farFromOrigin ? 65536.f : -4.f, 2, 1 );
        params.voxelSize = ( farFromOrigin ? 1.f / 128 : 1.f / 4 ) * Vector3f( 1, 1, 2 );
        params.dimensions = Vector3i( 70, 50, 43 );
        params.sigma = 1.2f * params.voxelSize.x;
        params.minWeight = 0.01f; // every voxel within 3 sigma from a point has a value

        // the points are only in a part of the volume to have large blocks without them
        PointCloud cloud;
        std::mt19937 gen;
        const auto random = [&gen] { return float( gen() % 1000 ) / 1000; };
        for ( int i = 0; i < 50; ++i )
        {
            const Vector3f relPos{ 0.4f * random(), random(), random() };
            const Vector3f dir{ random() - 0.5f, random() - 0.5f, random() + 0.1f };
            cloud.addPoint( params.origin + mult( mult( params.voxelSize, Vector3f( params.dimensions ) ), relPos ), dir.normalized() );
        }

        const auto func = pointsToDistanceFunctionVolume( cloud, params );
        auto noBlocksParams = params;
        noBlocksParams.dimensions = {};
        const auto noBlocksFunc = pointsToDistanceFunctionVolume( cloud, noBlocksParams );
        const auto margin = Vector3i::diagonal( 3 ); // the functions work outside of the volume as well
        const VolumeIndexer indexer( params.dimensions + 2 * margin );
        int numValid = 0, numDiff = 0;
        for ( auto i = 0_vox; i < indexer.endId(); ++i )
        {
            const auto pos = indexer.toPos( i ) - margin;
            const auto expected = noBlocksFunc.data( pos ), actual = func.data( pos );
            if ( !std::isnan( expected ) )
                ++numValid;
            if ( std::isnan( expected ) ? !std::isnan( actual ) : actual != expected )
                ++numDiff;
        }
        EXPECT_EQ( numDiff, 0 );
        EXPECT_GT( numValid, 1000 );
    }
}

// finding the signs for whole blocks of voxels must not change them
TEST( MRMesh, WindingNumberVolumeBlocks )
{
    // open surfaces close to one another make the winding number vary more than from 0 to 1
    auto part = makeSphere( { .radius = 1, .numMeshVertices = 300 } );
    FaceBitSet upper;
    for ( auto f : part.topology.getValidFaces() )
        if ( part.triCenter( f ).z > 0.2f )
            upper.autoResizeSet( f );
    part.deleteFaces( upper );
    auto stack = part;
    for ( int i = 1; i < 8; ++i )
    {
        auto next = part;
        next.transform( AffineXf3f::translation( { 0, 0, 0.01f * i } ) );
        stack.addMesh( next );
    }

    // the winding number of a closed mesh is a whole number: from 0 to 2 for overlapping spheres, and 0 in the cavity of the hollow sphere
    auto sphere = makeSphere( { .radius = 1, .numMeshVertices = 1000 } );
    auto overlapping = sphere;
    auto other = sphere;
    other.transform( AffineXf3f::translation( { 0.5f, 0.3f, 0.6f } ) );
    overlapping.addMesh( other );
    auto hollow = sphere;
    other = makeSphere( { .radius = 0.5f, .numMeshVertices = 500 } );
    other.topology.flipOrientation();
    hollow.addMesh( other );

    MeshToDistanceVolumeParams params;
    const std::pair<const Mesh*, float> meshThresholds[] =
    {
        { &part, 0.5f }, { &stack, 0.5f }, { &sphere, 0.5f }, { &overlapping, 0.5f }, { &hollow, 0.5f },
        { &hollow, 0.2f },
        { &overlapping, 1.5f }, // only the intersection of the spheres is inside
        { &sphere, 1.0f } // equal to the winding number inside, so the signs there depend on the errors of its approximation
    };
    for ( const auto& [mesh, threshold] : meshThresholds )
    for ( bool nullOutsideMinMax : { false, true } )
    for ( auto [minDist, maxDist] : { std::pair( -0.1f, 0.1f ), std::pair( 0.2f, 0.4f ), std::pair( -0.4f, -0.2f ), std::pair( -FLT_MAX, FLT_MAX ) } )
    {
        // smaller voxels for closed meshes to have whole blocks inside
        const bool closed = mesh->topology.isClosed();
        params.vol.origin = Vector3f::diagonal( closed ? -1.1f : -2.0f );
        params.vol.voxelSize = Vector3f::diagonal( closed ? 0.09f : 0.17f );
        params.vol.dimensions = closed ? Vector3i( 18, 19, 20 ) : Vector3i( 23, 24, 33 );
        const VolumeIndexer indexer( params.vol.dimensions );
        params.dist = {};
        params.dist.signMode = SignDetectionMode::HoleWindingRule;
        params.dist.nullOutsideMinMax = nullOutsideMinMax;
        params.dist.windingNumberThreshold = threshold;
        params.dist.minDist = minDist;
        params.dist.maxDist = maxDist;
        const auto vol = meshToDistanceVolume( *mesh, params );
        ASSERT_TRUE( vol.has_value() );
        std::atomic<int> numDiff{ 0 }, numInside{ 0 }, numOutside{ 0 };
        ParallelFor( vol->data, [&, mesh = mesh] ( VoxelId i )
        {
            const auto center = params.vol.origin + mult( params.vol.voxelSize, Vector3f( indexer.toPos( i ) ) + Vector3f::diagonal( 0.5f ) );
            const auto expected = signedDistanceToMesh( *mesh, center, params.dist );
            const auto d = vol->data[i];
            if ( expected ? *expected != d : !std::isnan( d ) )
                ++numDiff;
            if ( d < 0 )
                ++numInside;
            if ( d > 0 )
                ++numOutside;
        } );
        EXPECT_EQ( numDiff, 0 );
        if ( threshold != 1 )
        {
            EXPECT_EQ( numInside > 0, !nullOutsideMinMax || minDist < 0 );
        }
        EXPECT_EQ( numOutside > 0, !nullOutsideMinMax || maxDist > 0 );
    }
}

// with onlyIsoSurface, all voxels must be on the right side of the iso-surface, and the values near it must be exact
TEST( MRMesh, WindingNumberVolumeOnlyIsoSurface )
{
    auto closed = makeSphere( { .radius = 1, .numMeshVertices = 500 } );
    auto open = closed;
    FaceBitSet upper;
    for ( auto f : open.topology.getValidFaces() )
        if ( open.triCenter( f ).z > 0.2f )
            upper.autoResizeSet( f );
    open.deleteFaces( upper );
    // close layers make the winding number change fast near the hole
    auto stack = open;
    for ( int i = 1; i < 8; ++i )
    {
        auto next = open;
        next.transform( AffineXf3f::translation( { 0, 0, 0.01f * i } ) );
        stack.addMesh( next );
    }
    auto overlapping = closed;
    auto shifted = closed;
    shifted.transform( AffineXf3f::translation( { 0.5f, 0.3f, 0.1f } ) );
    overlapping.addMesh( shifted );

    struct Mode
    {
        const char* name;
        Vector3f voxelSize;
        float beta;
    };
    const Mode modes[] =
    {
        { "cubic voxels", Vector3f::diagonal( 0.1f ), 2.0f },
        { "non-cubic voxels", Vector3f( 0.1f, 0.12f, 0.11f ), 2.0f },
        { "small beta", Vector3f::diagonal( 0.1f ), 1.0f },
    };
    const std::pair<const char*, const Mesh*> meshes[] = { { "closed", &closed }, { "open", &open }, { "stack", &stack }, { "overlapping", &overlapping } };

    MeshToDistanceVolumeParams params;
    params.vol.origin = Vector3f( -1.7f, -1.7f, -1.7f );
    params.vol.dimensions = Vector3i( 29, 28, 35 );
    params.dist.signMode = SignDetectionMode::HoleWindingRule;
    params.dist.nullOutsideMinMax = false;
    const VolumeIndexer indexer( params.vol.dimensions );
    for ( const auto& mode : modes )
    for ( const auto& [meshName, mesh] : meshes )
    for ( float iso : { -0.4f, -0.12f, -0.03f, 0.0f, 0.03f, 0.12f, 0.4f } )
    {
        if ( &mode != modes && iso != -0.4f && iso != 0.12f )
            continue; // to save time
        SCOPED_TRACE( std::string( mode.name ) + ", " + meshName + " mesh, iso " + std::to_string( iso ) );
        const float maxVoxelSide = std::max( { mode.voxelSize.x, mode.voxelSize.y, mode.voxelSize.z } );
        params.vol.voxelSize = mode.voxelSize;
        params.dist.windingNumberBeta = mode.beta;
        params.dist.minDist = iso - 1.001f * maxVoxelSide;
        params.dist.maxDist = iso + 1.001f * maxVoxelSide;
        params.onlyIsoSurface = false;
        const auto expected = meshToDistanceVolume( *mesh, params );
        params.onlyIsoSurface = true;
        const auto vol = meshToDistanceVolume( *mesh, params );
        ASSERT_TRUE( expected.has_value() && vol.has_value() );

        int numWrongSide = 0, numWrongValue = 0, numCrossings = 0, numSkipped = 0;
        for ( auto i = 0_vox; i < indexer.endId(); ++i )
        {
            numWrongSide += ( expected->data[i] < iso ) != ( vol->data[i] < iso );
            numSkipped += expected->data[i] != vol->data[i];
            const auto pos = indexer.toPos( i );
            for ( int axis = 0; axis < 3; ++axis )
            {
                auto nextPos = pos;
                ++nextPos[axis];
                if ( !indexer.isInDims( nextPos ) )
                    continue;
                const auto j = indexer.toVoxelId( nextPos );
                if ( ( expected->data[i] < iso ) == ( expected->data[j] < iso ) )
                    continue;
                ++numCrossings;
                numWrongValue += expected->data[i] != vol->data[i] || expected->data[j] != vol->data[j];
            }
        }
        EXPECT_EQ( numWrongSide, 0 );
        EXPECT_EQ( numWrongValue, 0 );
        EXPECT_GT( numCrossings, 0 );
        EXPECT_EQ( numSkipped > 0, std::abs( iso ) > maxVoxelSide );
    }
}

// mcOffsetMesh computes only a part of the volume, but the mesh must be the same as from the whole volume
TEST( MRMesh, McOffsetMeshHoleWindingRule )
{
    const auto closed = makeSphere( { .radius = 1, .numMeshVertices = 1000 } );
    auto open = closed;
    FaceBitSet upper;
    for ( auto f : open.topology.getValidFaces() )
        if ( open.triCenter( f ).z > 0.2f )
            upper.autoResizeSet( f );
    open.deleteFaces( upper );

    OffsetParameters params;
    params.voxelSize = 0.08f;
    params.signDetectionMode = SignDetectionMode::HoleWindingRule;
    const std::pair<const char*, const Mesh*> meshes[] = { { "closed", &closed }, { "open", &open } };
    for ( const auto& [meshName, mesh] : meshes )
    for ( float offset : { -0.2f, -0.081f, 0.0f, 0.081f, 0.3f } ) // 0.081 is just enough to skip the blocks on the other side of the surface
    {
        SCOPED_TRACE( std::string( meshName ) + " mesh, offset " + std::to_string( offset ) );
        const auto box = mesh->computeBoundingBox().expanded( Vector3f::diagonal( std::abs( offset ) ) );
        const auto [origin, dimensions] = calcOriginAndDimensions( box, params.voxelSize );
        MeshToDistanceVolumeParams volParams;
        volParams.vol.origin = origin;
        volParams.vol.voxelSize = Vector3f::diagonal( params.voxelSize );
        volParams.vol.dimensions = dimensions;
        volParams.dist.signMode = params.signDetectionMode;
        volParams.dist.nullOutsideMinMax = false;
        // the location of the surface in the hole depends on these limits
        volParams.dist.minDist = offset - 1.001f * params.voxelSize;
        volParams.dist.maxDist = offset + 1.001f * params.voxelSize;
        const auto volume = meshToDistanceVolume( *mesh, volParams );
        ASSERT_TRUE( volume.has_value() );
        const auto expected = marchingCubes( *volume, { .origin = origin, .iso = offset, .lessInside = true } );
        ASSERT_TRUE( expected.has_value() );
        EXPECT_GT( expected->topology.numValidFaces(), 0 );
        for ( bool memoryEfficient : { false, true } )
        {
            params.memoryEfficient = memoryEfficient;
            const auto res = mcOffsetMesh( *mesh, offset, params );
            ASSERT_TRUE( res.has_value() );
            EXPECT_TRUE( res->points == expected->points );
            EXPECT_TRUE( res->topology == expected->topology );
        }
    }
}

TEST( MRMesh, FunctionVolumeToSparseGrid )
{
    FunctionVolume volume;
    volume.dims = Vector3i( 30, 16, 24 );
    volume.voxelSize = Vector3f::diagonal( 1.0f );
    // different constants meet at x = 16 exactly between two blocks, and one block has different values
    volume.data = [] ( const Vector3i& p ) { return p == Vector3i( 3, 12, 5 ) ? 0.5f : p.x < 16 ? -1.0f : 1.0f; };
    const Vector3i minCoord( -8, 16, 0 );
    FunctionVolumeToSparseGridParams params{ .minCoord = minCoord, .scale = 2, .background = 2 };
    const auto grid = functionVolumeToSparseGrid( volume, params );
    ASSERT_TRUE( grid );
    const auto accessor = grid->getConstAccessor();
    int numWrong = 0, numWrongActive = 0;
    for ( int z = -1; z <= volume.dims.z; ++z )
        for ( int y = -1; y <= volume.dims.y; ++y )
            for ( int x = -1; x <= volume.dims.x; ++x )
            {
                const Vector3i pos( x, y, z );
                const bool in = x >= 0 && y >= 0 && z >= 0 && x < volume.dims.x && y < volume.dims.y && z < volume.dims.z;
                const openvdb::Coord coord( x + minCoord.x, y + minCoord.y, z + minCoord.z );
                numWrong += accessor.getValue( coord ) != ( in ? 2 * volume.data( pos ) : 2.0f );
                // the values with x < 16 differ from the background
                numWrongActive += accessor.isValueOn( coord ) != ( in && x < 16 );
            }
    EXPECT_EQ( numWrong, 0 );
    EXPECT_EQ( numWrongActive, 0 );
    EXPECT_EQ( grid->tree().leafCount(), 1 );

    // the iso-surface passes between two blocks and between a block and the outside
    const auto mesh = gridToMesh( grid, { .voxelSize = volume.voxelSize } );
    ASSERT_TRUE( mesh.has_value() );
    EXPECT_TRUE( mesh->topology.isClosed() );
    EXPECT_NEAR( std::abs( mesh->volume() ), 16 * 16 * 24, 100 ); // the corners and the edges are cut

    // one voxel is computed in each block with the same value, and all voxels in the other blocks inside the volume
    std::atomic<int> numCalls{ 0 };
    volume.data = [&numCalls, data = volume.data] ( const Vector3i& p ) { ++numCalls; return data( p ); };
    params.sameInBlock = [] ( const Vector3i& p, int size ) { return size == 8 && p != Vector3i( 0, 8, 0 ); };
    const auto grid2 = functionVolumeToSparseGrid( volume, params );
    ASSERT_TRUE( grid2 );
    EXPECT_EQ( numCalls, 17 + 512 + 6 * ( 6 * 8 * 8 ) ); // 17 blocks, 1 block, and 6 blocks not completely inside
    EXPECT_TRUE( grid2->tree().hasSameTopology( grid->tree() ) );

    // large blocks: only one of two is equal to the background
    volume.dims = Vector3i( 64, 32, 32 );
    volume.data = [&numCalls] ( const Vector3i& p ) { ++numCalls; return p.x < 32 ? 1.0f : -1.0f; };
    params.sameInBlock = [] ( const Vector3i&, int ) { return true; };
    numCalls = 0;
    const auto grid3 = functionVolumeToSparseGrid( volume, params );
    ASSERT_TRUE( grid3 );
    EXPECT_EQ( numCalls, 2 + 64 );
    EXPECT_EQ( grid3->activeVoxelCount(), 32 * 32 * 32 );
    EXPECT_EQ( grid3->tree().leafCount(), 0 );

    volume.dims = Vector3i( 30, 0, 24 );
    const auto emptyGrid = functionVolumeToSparseGrid( volume, params );
    ASSERT_TRUE( emptyGrid );
    EXPECT_TRUE( emptyGrid->empty() );
}

TEST( MRMesh, IsoVolumeToSparseGrid )
{
    // a ball touching no border of the volume, which dimensions are not divisible by the size of a block
    const Vector3i dims( 45, 37, 29 );
    const float iso = 0.4f, scale = 2;
    const VolumeIndexer indexer( dims );
    // computed once, because the compiler can round the same expression differently in different places
    Vector<float, VoxelId> dists( indexer.size() );
    for ( auto v = 0_vox; v < indexer.endId(); ++v )
        dists[v] = ( Vector3f( indexer.toPos( v ) ) - Vector3f( 20.3f, 18.1f, 14.6f ) ).length() - 12;
    const auto dist = [&] ( const Vector3i& p ) { return dists[indexer.toVoxelId( p )]; };
    const auto layerWords = ( indexer.sizeXY() + 63 ) / 64;
    IsoVolumePart volume;
    volume.dims = dims;
    volume.voxelSize = Vector3f::diagonal( 1.0f );
    volume.invalids.resize( layerWords * dims.z );
    volume.lowerIso.resize( layerWords * dims.z );
    VoxelBitSet nearIso( indexer.size() ); // the voxels having the iso-surface on the edges to their neighbors
    for ( auto v = 0_vox; v < indexer.endId(); ++v )
    {
        const auto pos = indexer.toPos( v );
        VoxelCrossing c;
        c.voxel = v;
        c.value = dist( pos );
        const bool lower = c.value < iso;
        const auto inLayer = v % indexer.sizeXY();
        if ( lower )
            volume.lowerIso[layerWords * pos.z + inLayer / 64] |= uint64_t( 1 ) << ( inLayer % 64 );
        bool crossed = false;
        for ( int i = 0; i < 3; ++i )
        {
            auto next = pos;
            ++next[i];
            const bool found = next[i] < dims[i] && ( dist( next ) < iso ) != lower;
            c.next[i] = found ? dist( next ) : std::numeric_limits<float>::quiet_NaN();
            if ( found )
            {
                crossed = true;
                nearIso.set( v );
                nearIso.set( indexer.toVoxelId( next ) );
            }
        }
        if ( crossed )
            volume.crossings.push_back( c );
    }

    const Vector3i minCoord( -8, 16, 0 );
    IsoVolumeToSparseGridParams params{ .minCoord = minCoord, .scale = scale, .lower = -7, .upper = 7 };
    const auto grid = isoVolumeToSparseGrid( volume, params );
    ASSERT_TRUE( grid );
    EXPECT_LT( grid->tree().leafCount(), 6 * 5 * 4 ); // some blocks are stored as tiles
    const auto accessor = grid->getConstAccessor();
    int numWrong = 0;
    for ( int z = -1; z <= dims.z; ++z )
        for ( int y = -1; y <= dims.y; ++y )
            for ( int x = -1; x <= dims.x; ++x )
            {
                const Vector3i pos( x, y, z );
                float expected = params.upper;
                if ( indexer.isInDims( pos ) )
                    expected = nearIso.test( indexer.toVoxelId( pos ) ) ? scale * dist( pos ) : dist( pos ) < iso ? params.lower : params.upper;
                numWrong += accessor.getValue( { x + minCoord.x, y + minCoord.y, z + minCoord.z } ) != expected;
            }
    EXPECT_EQ( numWrong, 0 );

    const GridToMeshSettings toMesh{ .voxelSize = volume.voxelSize, .isoValue = scale * iso };
    const auto mesh = gridToMesh( grid, toMesh );
    ASSERT_TRUE( mesh.has_value() );
    FunctionVolume fullVolume;
    fullVolume.data = dist;
    fullVolume.dims = dims;
    fullVolume.voxelSize = volume.voxelSize;
    const auto fullGrid = functionVolumeToSparseGrid( fullVolume,
        { .minCoord = minCoord, .scale = scale, .background = 100 } );
    const auto expectedMesh = gridToMesh( fullGrid, toMesh );
    ASSERT_TRUE( expectedMesh.has_value() );
    EXPECT_TRUE( mesh->topology.isClosed() );
    EXPECT_TRUE( mesh->points == expectedMesh->points );
    EXPECT_TRUE( mesh->topology == expectedMesh->topology );

    params.cb = [] ( float ) { return false; };
    EXPECT_FALSE( isoVolumeToSparseGrid( volume, params ) );
    params.cb = {};
    volume = {};
    const auto emptyGrid = isoVolumeToSparseGrid( volume, params );
    ASSERT_TRUE( emptyGrid );
    EXPECT_TRUE( emptyGrid->empty() );

    // all voxels are lower than iso-value, and only one block is completely inside the volume
    volume.dims = Vector3i( 12, 10, 13 );
    volume.lowerIso.assign( 2 * volume.dims.z, ~uint64_t( 0 ) );
    const auto lowerGrid = isoVolumeToSparseGrid( volume, params );
    ASSERT_TRUE( lowerGrid );
    EXPECT_EQ( lowerGrid->tree().leafCount(), 7 );
    const auto lowerAccessor = lowerGrid->getConstAccessor();
    const VolumeIndexer lowerIndexer( volume.dims );
    numWrong = 0;
    for ( int z = -1; z <= 16; ++z )
        for ( int y = -1; y <= 16; ++y )
            for ( int x = -1; x <= 16; ++x )
            {
                const float expected = lowerIndexer.isInDims( Vector3i( x, y, z ) ) ? params.lower : params.upper;
                numWrong += lowerAccessor.getValue( { x + minCoord.x, y + minCoord.y, z + minCoord.z } ) != expected;
            }
    EXPECT_EQ( numWrong, 0 );
    const auto lowerMesh = gridToMesh( lowerGrid, { .voxelSize = Vector3f::diagonal( 1.0f ) } );
    ASSERT_TRUE( lowerMesh.has_value() );
    EXPECT_TRUE( lowerMesh->topology.isClosed() );
    // the surface is in the middle between the last voxels of the volume and the voxels outside of it
    const auto lowerSize = lowerMesh->computeBoundingBox().size();
    for ( int i = 0; i < 3; ++i )
    {
        EXPECT_NEAR( lowerSize[i], float( volume.dims[i] ), 1e-4f );
    }
}

#ifdef NDEBUG // there is an assert against these modes
TEST( MRMesh, SmoothOffsetNotSupportedModes )
{
    // two overlapping spheres
    auto mesh = makeSphere( { .radius = 1, .numMeshVertices = 1000 } );
    auto other = mesh;
    other.transform( AffineXf3f::translation( { 0.5f, 0.3f, 0.1f } ) );
    mesh.addMesh( other );
    OffsetParameters params;
    params.voxelSize = 0.1f;
    for ( float offset : { 0.15f, 0.35f } ) // OpenVDB mode works differently for the offsets larger than 2 voxels
    {
        params.signDetectionMode = SignDetectionMode::OpenVDB;
        const auto expected = offsetMesh( mesh, offset, params );
        ASSERT_TRUE( expected.has_value() );
        for ( auto mode : { SignDetectionMode::ProjectionNormal, SignDetectionMode::OddCrossings } )
        {
            params.signDetectionMode = mode;
            const auto res = offsetMesh( mesh, offset, params );
            ASSERT_TRUE( res.has_value() );
            EXPECT_TRUE( *res == *expected );
        }
    }
}
#endif

TEST( MRMesh, SmoothOffsetEmptyMesh )
{
    const auto sphere = makeSphere( { .radius = 1, .numMeshVertices = 100 } );
    const FaceBitSet noFaces;
    const Mesh empty;
    OffsetParameters params;
    params.voxelSize = 0.1f;
    for ( auto mode : { SignDetectionMode::Unsigned, SignDetectionMode::OpenVDB, SignDetectionMode::HoleWindingRule } )
    {
        params.signDetectionMode = mode;
        for ( const auto& mp : { MeshPart( empty ), MeshPart( sphere, &noFaces ) } )
        {
            const auto res = offsetMesh( mp, 0.2f, params );
            ASSERT_TRUE( res.has_value() );
            EXPECT_EQ( res->topology.numValidFaces(), 0 );
        }
    }
}

// with a small threshold, the inside of an open mesh continues through the hole up to the boundary of the volume, and must be closed there
TEST( MRMesh, SmoothOffsetSmallThreshold )
{
    const auto sphere = makeSphere( { .radius = 1, .numMeshVertices = 500 } );
    OffsetParameters params;
    params.voxelSize = 0.08f;
    params.signDetectionMode = SignDetectionMode::HoleWindingRule;
    params.windingNumberThreshold = 0.1f;
    for ( int axis = 0; axis < 3; ++axis )
        for ( float side : { -1.0f, 1.0f } )
        {
            auto mesh = sphere;
            FaceBitSet cap;
            for ( auto f : mesh.topology.getValidFaces() )
                if ( side * mesh.triCenter( f )[axis] > 0.1f )
                    cap.autoResizeSet( f );
            mesh.deleteFaces( cap );
            for ( float offset : { -0.12f, 0.0f, 0.12f } )
            {
                const auto res = offsetMesh( mesh, offset, params );
                ASSERT_TRUE( res.has_value() );
                EXPECT_GT( res->topology.numValidFaces(), 0 );
                EXPECT_TRUE( res->topology.isClosed() );
            }
        }
}

// the offset of an open mesh must be closed for any location of the hole relative to the blocks of voxels
TEST( MRMesh, SmoothOffsetOpenMesh )
{
    constexpr float cVoxelSize = 0.08f;
    for ( int shift = 0; shift < 8; ++shift )
    {
        auto mesh = makeSphere( { .radius = 1, .numMeshVertices = 1000 } );
        FaceBitSet upper;
        for ( auto f : mesh.topology.getValidFaces() )
            if ( mesh.triCenter( f ).z > 0.1f )
                upper.autoResizeSet( f );
        mesh.deleteFaces( upper );
        // to make the border flat
        for ( auto v : mesh.topology.findBdVerts() )
            mesh.points[v].z = 0.1f;
        mesh.transform( AffineXf3f::translation( { 0, 0, shift * cVoxelSize } ) );

        OffsetParameters params;
        params.voxelSize = cVoxelSize;
        for ( float offset : { -0.2f, 0.0f, 0.2f } )
        {
            params.signDetectionMode = SignDetectionMode::HoleWindingRule;
            params.fwn = {};
            const auto res = offsetMesh( mesh, offset, params );
            ASSERT_TRUE( res.has_value() );
            EXPECT_TRUE( res->topology.isClosed() );
            // with given fwn, the signs are computed for all voxels
            params.fwn = std::make_shared<FastWindingNumber>( mesh );
            const auto expected = offsetMesh( mesh, offset, params );
            ASSERT_TRUE( expected.has_value() );
            // the surface in the hole can be shifted within a voxel, because the distances far from the mesh are not computed
            EXPECT_NEAR( res->volume(), expected->volume(), 0.01 * expected->volume() );
        }

        params.signDetectionMode = SignDetectionMode::Unsigned;
        params.fwn = {};
        const auto shell = offsetMesh( mesh, 0.2f, params );
        const auto expectedShell = mcOffsetMesh( mesh, 0.2f, params );
        ASSERT_TRUE( shell.has_value() && expectedShell.has_value() );
        EXPECT_TRUE( shell->topology.isClosed() );
        EXPECT_NEAR( shell->volume(), expectedShell->volume(), 0.01 * expectedShell->volume() );
    }
}

// in Unsigned mode, the offset of a region must not depend on the other triangles of the mesh
TEST( MRMesh, UnsignedOffsetOfRegion )
{
    auto sphere = makeUVSphere( 1, 32, 32 );
    FaceBitSet region( sphere.topology.faceSize() );
    for ( auto f : sphere.topology.getValidFaces() )
        if ( sphere.triCenter( f ).x > 0.3f )
            region.set( f );
    const auto deleted = region.find_first();
    sphere.topology.deleteFace( deleted ); // it remains in the region
    ASSERT_TRUE( region.test( deleted ) );
    const MeshPart mp( sphere, &region );

    GeneralOffsetParameters params;
    params.signDetectionMode = SignDetectionMode::Unsigned;
    params.voxelSize = 0.05f;
    const float offset = 0.2f;
    for ( auto mode : { OffsetMode::Smooth, OffsetMode::Standard, OffsetMode::Sharpening } )
    {
        SCOPED_TRACE( int( mode ) );
        params.mode = mode;
        Vector<VoxelId, FaceId> voxelPerFace;
        params.outVoxelPerFace = &voxelPerFace;
        const auto res = generalOffsetMesh( mp, offset, params );
        ASSERT_TRUE( res.has_value() );
        EXPECT_GT( res->points.size(), 1000 );
        EXPECT_TRUE( res->topology.isClosed() );
        if ( mode == OffsetMode::Sharpening )
        {
            EXPECT_EQ( voxelPerFace.size(), res->topology.faceSize() );
        }
        float maxError = 0;
        for ( const auto& p : res->points )
            maxError = std::max( maxError, std::abs( std::sqrt( findProjection( p, mp ).distSq ) - offset ) );
        EXPECT_LT( maxError, 0.5f * params.voxelSize );

        FaceBitSet empty;
        const auto emptyRes = generalOffsetMesh( { sphere, &empty }, offset, params );
        ASSERT_TRUE( emptyRes.has_value() );
        EXPECT_EQ( emptyRes->topology.numValidFaces(), 0 );
        if ( mode == OffsetMode::Sharpening )
        {
            EXPECT_EQ( voxelPerFace.size(), 0 );
        }
    }

    Vector3i dims( 1, 2, 3 );
    auto xf = AffineXf3f::translation( Vector3f( 1, 2, 3 ) );
    ASSERT_TRUE( mcOffsetMesh( Mesh{}, offset, params, { .dims = &dims, .gridToMeshXf = &xf } ).has_value() );
    EXPECT_EQ( dims, Vector3i() );
    EXPECT_EQ( xf, AffineXf3f() );
}

// small beta makes winding numbers imprecise, but the signs found for whole blocks must be the same as in separate voxels
TEST( MRMesh, WindingNumberVolumeBlocksSmallBeta )
{
    const auto sphere = makeSphere( { .radius = 1, .numMeshVertices = 3000 } );
    auto open = sphere;
    FaceBitSet upper;
    for ( auto f : open.topology.getValidFaces() )
        if ( open.triCenter( f ).z > 0.2f )
            upper.autoResizeSet( f );
    open.deleteFaces( upper );
    const auto makeClosedLayers = [&] ( int num )
    {
        auto res = sphere;
        for ( int i = 1; i < num; ++i )
        {
            auto next = sphere;
            next.transform( AffineXf3f::translation( { 0, 0, 0.01f * i } ) );
            res.addMesh( next );
        }
        return res;
    };
    const auto closed2 = makeClosedLayers( 2 );
    const auto closed8 = makeClosedLayers( 8 );
    // the errors of winding numbers grow with the number of layers, so for 8 layers and beta = 1 even the signs in separate voxels are wrong
    const std::pair<const Mesh*, float> meshBetas[] =
    {
        { &open, 0.25f }, { &open, 1.0f }, { &open, 1.5f },
        { &closed2, 1.0f }, { &closed2, 1.5f }, { &closed8, 1.5f }
    };

    MeshToDistanceVolumeParams params;
    params.vol.origin = Vector3f( -1.1f, -1.1f, -1.1f );
    params.vol.voxelSize = Vector3f::diagonal( 0.035f );
    params.vol.dimensions = Vector3i( 63, 63, 40 );
    params.dist.signMode = SignDetectionMode::HoleWindingRule;
    params.dist.nullOutsideMinMax = false;
    params.dist.minDist = -0.1f;
    params.dist.maxDist = 0.1f;
    const VolumeIndexer indexer( params.vol.dimensions );
    for ( const auto& [mesh, beta] : meshBetas )
    {
        const bool closed = mesh->topology.isClosed();
        SCOPED_TRACE( std::string( closed ? "closed" : "open" ) + " mesh, beta " + std::to_string( beta ) );
        params.dist.windingNumberBeta = beta;

        // the winding numbers are too imprecise for 0.25 to find the sign of any block, but not for 1 and 1.5;
        // otherwise only the computations in separate voxels are tested below
        int numSigned = 0;
        const int blockSize = 4;
        const float radius = 0.5f * ( blockSize - 1 ) * params.vol.voxelSize.length();
        for ( int z = 0; z + blockSize <= params.vol.dimensions.z; z += blockSize )
        for ( int y = 0; y + blockSize <= params.vol.dimensions.y; y += blockSize )
        for ( int x = 0; x + blockSize <= params.vol.dimensions.x; x += blockSize )
        {
            const auto center = params.vol.origin + mult( params.vol.voxelSize, Vector3f( Vector3i( x, y, z ) ) + Vector3f::diagonal( 0.5f * blockSize ) );
            const auto dist = std::sqrt( findProjection( center, *mesh ).distSq );
            if ( dist > ( closed ? 1 : 2 ) * radius && calcFastWindingNumberInBall( mesh->getDipoles(), mesh->getAABBTree(), *mesh, center, closed ? 0 : radius, dist, beta )
                .isSameSide( params.dist.windingNumberThreshold ) )
                ++numSigned;
        }
        if ( beta < 1 )
        {
            EXPECT_EQ( numSigned, 0 );
        }
        else
        {
            EXPECT_GT( numSigned, 100 );
        }

        const auto vol = meshToDistanceVolume( *mesh, params );
        ASSERT_TRUE( vol.has_value() );
        std::atomic<int> numDiff{ 0 };
        ParallelFor( vol->data, [&, mesh = mesh] ( VoxelId i )
        {
            const auto center = params.vol.origin + mult( params.vol.voxelSize, Vector3f( indexer.toPos( i ) ) + Vector3f::diagonal( 0.5f ) );
            const auto expected = signedDistanceToMesh( *mesh, center, params.dist );
            if ( !expected || *expected != vol->data[i] )
                ++numDiff;
        } );
        EXPECT_EQ( numDiff, 0 );
    }
}

// progress must not jump at the beginning, whether the blocks of voxels are processed or not
TEST( MRMesh, MeshToDistanceVolumeProgress )
{
    const auto mesh = makeTorus( 1.0f, 0.4f, 32, 16 );
    MeshToDistanceVolumeParams params;
    params.vol.origin = Vector3f( -2.0f, -2.0f, -2.0f );
    params.vol.voxelSize = Vector3f::diagonal( 0.08f );
    params.vol.dimensions = Vector3i::diagonal( 50 );
    for ( auto signMode : { SignDetectionMode::ProjectionNormal, SignDetectionMode::HoleWindingRule } )
    {
        params.dist = {};
        params.dist.signMode = signMode;
        float first = -1, last = 0;
        bool monotonic = true;
        params.vol.cb = [&] ( float v )
        {
            if ( first < 0 )
                first = v;
            monotonic = monotonic && v >= last;
            last = v;
            return true;
        };
        // progress is reported only from the calling thread, so let it do all the work not to depend on the speed of other threads
        tbb::task_arena( 1 ).execute( [&] { EXPECT_TRUE( meshToDistanceVolume( mesh, params ).has_value() ); } );
        EXPECT_GE( first, 0.0f );
        EXPECT_LT( first, 0.15f );
        EXPECT_TRUE( monotonic );
        EXPECT_NEAR( last, 1.0f, 1e-3f );

        params.vol.cb = [] ( float ) { return false; };
        EXPECT_FALSE( meshToDistanceVolume( mesh, params ).has_value() );

        // the preparation of function volume can be canceled only if there is something to prepare
        const auto prepared = meshToDistanceFunctionVolumeWithProgress( mesh, params, params.vol.cb );
        EXPECT_EQ( prepared.has_value(), signMode == SignDetectionMode::ProjectionNormal );
    }
}

// the callback must be passed in both stages of memory efficient offset: the processing of blocks and marching cubes
TEST( MRMesh, McOffsetMeshMemoryEfficientProgress )
{
    const auto mesh = makeTorus( 1.0f, 0.4f, 32, 16 );
    OffsetParameters params;
    params.signDetectionMode = SignDetectionMode::HoleWindingRule;
    params.memoryEfficient = true;
    params.voxelSize = 0.08f;

    std::vector<float> reports;
    params.callBack = [&] ( float v ) { reports.push_back( v ); return true; };
    // progress is reported only from the calling thread, so let it do all the work not to depend on the speed of other threads
    tbb::task_arena( 1 ).execute( [&] { EXPECT_TRUE( mcOffsetMesh( mesh, 0.1f, params ).has_value() ); } );
    ASSERT_FALSE( reports.empty() );
    EXPECT_GE( reports.front(), 0.0f );
    EXPECT_LT( reports.front(), 0.1f );
    EXPECT_GT( std::count( reports.begin(), reports.end(), 0.1f ), 0 ); // reported after the last block
    EXPECT_GT( reports.back(), 0.5f );
    EXPECT_TRUE( std::is_sorted( reports.begin(), reports.end() ) );

    // cancel while the blocks are processed
    float last = 0;
    params.callBack = [&] ( float v ) { last = std::max( last, v ); return false; };
    tbb::task_arena( 1 ).execute( [&] { EXPECT_FALSE( mcOffsetMesh( mesh, 0.1f, params ).has_value() ); } );
    EXPECT_LE( last, 0.1f );

    // cancel in marching cubes
    params.callBack = [] ( float v ) { return v < 0.3f; };
    tbb::task_arena( 1 ).execute( [&] { EXPECT_FALSE( mcOffsetMesh( mesh, 0.1f, params ).has_value() ); } );
}

// ProjectionNormal finds wrong signs near self-intersections, which must not create false pieces of the offset surface
TEST( MRMesh, OffsetSelfIntersectingProjectionNormal )
{
    // two overlapping spheres, not united
    auto mesh = makeSphere( { .radius = 1, .numMeshVertices = 1000 } );
    auto second = mesh;
    second.transform( AffineXf3f::translation( { 1.2f, 0, 0 } ) );
    mesh.addMesh( second );

    OffsetParameters params;
    params.voxelSize = 0.03f;
    params.signDetectionMode = SignDetectionMode::ProjectionNormal;
    for ( bool memoryEfficient : { false, true } )
    {
        params.memoryEfficient = memoryEfficient;
        for ( float offset : { 0.1f, -0.1f } )
        {
            const auto res = mcOffsetMesh( mesh, offset, params );
            ASSERT_TRUE( res.has_value() );
            EXPECT_GT( res->topology.numValidFaces(), 1000 );
            float maxError = 0;
            for ( auto v : res->topology.getValidVerts() )
                maxError = std::max( maxError, std::abs( std::sqrt( findProjection( res->points[v], mesh ).distSq ) - std::abs( offset ) ) );
            EXPECT_LT( maxError, 0.5f * params.voxelSize );
        }
    }
}

// positive offsets larger than 2 voxels compute only the signs with OpenVDB
TEST( MRMesh, OffsetOpenVDB )
{
    const auto volumeOf = [] ( float radius ) { return 4 * PI_F / 3 * radius * radius * radius; };
    auto sphere = makeUVSphere( 1, 48, 48 );
    auto cavity = makeUVSphere( 0.5f, 24, 24 );
    cavity.topology.flipOrientation();
    auto hollow = sphere;
    hollow.addMesh( cavity );

    OffsetParameters params;
    params.signDetectionMode = SignDetectionMode::OpenVDB;
    params.voxelSize = 0.1f;
    for ( const Mesh* mesh : { &sphere, &hollow } )
    for ( float offset : { 0.1f, 0.199f, 0.201f, 0.4f } )
    {
        if ( mesh == &hollow && offset != 0.1f && offset != 0.4f )
            continue; // to save time
        float progress = 0;
        bool monotonic = true;
        params.callBack = [&] ( float v )
        {
            monotonic = monotonic && v >= progress && v <= 1;
            progress = v;
            return true;
        };
        Vector3i dims;
        const auto res = mcOffsetMesh( *mesh, offset, params, { .dims = &dims } );
        ASSERT_TRUE( res.has_value() );
        EXPECT_TRUE( monotonic );
        EXPECT_GT( dims.x, 2 * ( 1 + offset ) / params.voxelSize );
        EXPECT_TRUE( res->topology.isClosed() );
        EXPECT_EQ( MeshComponents::getNumComponents( *res ), 1 ); // the cavity is filled
        EXPECT_NEAR( res->volume(), volumeOf( 1 + offset ), 0.01f * volumeOf( 1 + offset ) );

        progress = 0;
        const auto smooth = offsetMesh( *mesh, offset, params );
        ASSERT_TRUE( smooth.has_value() );
        EXPECT_TRUE( monotonic );
        EXPECT_TRUE( smooth->topology.isClosed() );
        EXPECT_EQ( MeshComponents::getNumComponents( *smooth ), 1 );
        EXPECT_NEAR( smooth->volume(), volumeOf( 1 + offset ), 0.015f * volumeOf( 1 + offset ) );

        params.callBack = [] ( float v ) { return v < 0.1f; };
        EXPECT_FALSE( mcOffsetMesh( *mesh, offset, params ).has_value() );
        EXPECT_FALSE( offsetMesh( *mesh, offset, params ).has_value() );
    }
}

// all distances must be computed by OpenVDB as for small offsets if there are many long narrow triangles or only a mesh region is offset
TEST( MRMesh, OffsetAllDistancesFromOpenVDB )
{
    auto cylinder = makeCylinder( 0.5f, 1.5f, 500 );
    cylinder.transform( AffineXf3f::linear( Matrix3f::rotation( Vector3f( 1, 2, 3 ), 0.7f ) ) );
    auto farCylinders = cylinder;
    auto secondCylinder = cylinder;
    secondCylinder.transform( AffineXf3f::translation( Vector3f::diagonal( 2 ) ) );
    farCylinders.addMesh( secondCylinder );
    // most of the area is in the cube, but not most of the offset surface near narrow triangles
    auto cubeAndPins = makeCube();
    for ( int i = 0; i < 3; ++i )
    {
        auto pin = makeCylinder( 0.01f, 1, 256 );
        pin.transform( AffineXf3f( Matrix3f::rotation( Vector3f( 1, 2, 3 ), 0.7f ), Vector3f( 1.5f, 0.5f * i, 0 ) ) );
        cubeAndPins.addMesh( pin );
    }

    const auto sphere = makeUVSphere( 1, 32, 32 );
    FaceBitSet region( sphere.topology.faceSize() );
    for ( auto f : sphere.topology.getValidFaces() )
        if ( sphere.triCenter( f ).x > 0.3f )
            region.set( f );

    OffsetParameters params;
    params.signDetectionMode = SignDetectionMode::OpenVDB;
    params.voxelSize = 0.1f;
    const float offset = 0.25f, offsetInVoxels = offset / params.voxelSize;
    const auto voxelSize = Vector3f::diagonal( params.voxelSize );

    for ( const MeshPart& mp : { MeshPart( cylinder ), MeshPart( farCylinders ), MeshPart( cubeAndPins ), MeshPart( sphere, &region ) } )
    {
        const auto grid = meshToLevelSet( mp, AffineXf3f(), voxelSize, offsetInVoxels + 2 );
        const auto expectedSmooth = gridToMesh( grid, { .voxelSize = voxelSize, .isoValue = offsetInVoxels } );
        ASSERT_TRUE( expectedSmooth.has_value() );
        const auto smooth = offsetMesh( mp, offset, params );
        ASSERT_TRUE( smooth.has_value() );
        EXPECT_GT( smooth->points.size(), 0 );
        EXPECT_TRUE( smooth->points == expectedSmooth->points );

        auto volume = floatGridToVdbVolume( grid );
        volume.voxelSize = voxelSize;
        const auto expected = marchingCubes( volume, { .iso = offsetInVoxels, .lessInside = true } );
        ASSERT_TRUE( expected.has_value() );
        const auto res = mcOffsetMesh( mp, offset, params );
        ASSERT_TRUE( res.has_value() );
        EXPECT_GT( res->points.size(), 0 );
        EXPECT_TRUE( res->points == expected->points );
    }

    for ( const auto& empty : { offsetMesh( Mesh{}, offset, params ), mcOffsetMesh( Mesh{}, offset, params ) } )
    {
        ASSERT_TRUE( empty.has_value() );
        EXPECT_EQ( empty->topology.numValidFaces(), 0 );
    }
}

// if some voxels are left inactive, then parallel sign flipping loses the activation of random voxels, and the offset mesh gets holes there
TEST( MRMesh, MakeSignedByWindingNumberActivatesAllVoxels )
{
    auto mesh = makeSphere( { .radius = 1, .numMeshVertices = 1000 } );
    FaceBitSet top( mesh.topology.faceSize() );
    for ( auto f : mesh.topology.getValidFaces() )
        if ( mesh.triCenter( f ).z > 0 )
            top.set( f );
    mesh.topology.deleteFaces( top );

    const auto voxelSize = Vector3f::diagonal( 0.05f );
    auto grid = meshToDistanceField( mesh, {}, voxelSize, 2 );
    const auto activeBox = grid->evalActiveVoxelBoundingBox();
    EXPECT_LT( grid->activeVoxelCount(), activeBox.volume() );
    ASSERT_TRUE( makeSignedByWindingNumber( grid, voxelSize, mesh, {} ).has_value() );
    EXPECT_EQ( grid->evalActiveVoxelBoundingBox(), activeBox );
    EXPECT_EQ( grid->activeVoxelCount(), activeBox.volume() );
}

// links only if MRVoxels exports all three overloads
TEST( MRMesh, PutSimpleVolumeInDenseGrid )
{
    const SimpleVolume volume{ .data = { 1.f, 2.f }, .dims = { 2, 1, 1 } };
    FloatGrid grid = MakeFloatGrid( openvdb::FloatGrid::create( 0.f ) );
    // each overload fills its own row of the grid
    putSimpleVolumeInDenseGrid( grid, { 0, 0, 0 }, volume );
    openvdb::FloatGrid& vdbGrid = *grid;
    putSimpleVolumeInDenseGrid( vdbGrid, { 0, 1, 0 }, volume );
    auto accessor = vdbGrid.getAccessor();
    putSimpleVolumeInDenseGrid( accessor, { 0, 2, 0 }, volume );

    for ( int y = 0; y < 3; ++y )
    {
        EXPECT_EQ( vdbGrid.tree().getValue( openvdb::Coord( 0, y, 0 ) ), 1.f );
        EXPECT_EQ( vdbGrid.tree().getValue( openvdb::Coord( 1, y, 0 ) ), 2.f );
    }
}

#ifdef OPENVDB_USE_DELAYED_LOADING
TEST( MRMesh, GridsFromVdbLoadsAllLeaves )
{
    FloatGrid grid = MakeFloatGrid( openvdb::FloatGrid::create( 0.f ) );
    grid->tree().setValue( openvdb::Coord( 1, 2, 3 ), 5.f );
    std::stringstream ss;
    auto saveRes = VoxelsSave::gridToVdb( grid, ss );
    ASSERT_TRUE( saveRes.has_value() ) << saveRes.error();

    auto grids = VoxelsLoad::gridsFromVdb( ss );
    ASSERT_TRUE( grids.has_value() ) << grids.error();
    ASSERT_EQ( grids->size(), size_t( 1 ) );
    const auto& tree = ( *grids )[0]->tree();
    for ( auto leaf = tree.cbeginLeaf(); leaf; ++leaf )
        EXPECT_FALSE( leaf->buffer().isOutOfCore() );
    EXPECT_EQ( tree.getValue( openvdb::Coord( 1, 2, 3 ) ), 5.f );
}
#endif

} //namespace MR

#endif //!MESHLIB_NO_VOXELS
