#include <MRCuda/MRCudaPointsProject.h>
#include <MRCuda/MRCudaPointsToMeshProjector.h>
#include <MRMesh/MRCube.h>
#include <MRMesh/MRMesh.h>
#include <MRMesh/MRPointCloud.h>
#include <MRMesh/MRTorus.h>

#include <gtest/gtest.h>

#include <random>

using namespace MR;

#define ASSERT_EXPECTED( expr ) if ( auto res = ( expr ); !res ) { ASSERT_TRUE( ( (void)#expr, res ) ) << "Unexpected value: " << res.error(); }

TEST( MRCuda, PointsProjector )
{
    const auto cube = makeCube();
    const auto torus = makeTorus();

    PointCloud torusPoints;
    torusPoints.points = torus.points;
    torusPoints.validPoints.resize( torus.points.size(), true );
    torusPoints.invalidateCaches();

    std::vector<PointsProjectionResult> cpuResults;
    {
        PointsProjector cpuProjector;
        ASSERT_EXPECTED( cpuProjector.setPointCloud( torusPoints ) );
        ASSERT_EXPECTED( cpuProjector.findProjections( cpuResults, cube.points, {} ) );
    }
    ASSERT_EQ( cpuResults.size(), cube.points.size() );
    for ( auto i = 0; i < cube.points.size(); ++i )
        ASSERT_LT( cpuResults[i].distSq, FLT_MAX ) << "Incorrect result at index " << i;

    std::vector<PointsProjectionResult> cudaResults;
    {
        Cuda::PointsProjector cudaProjector;
        ASSERT_EXPECTED( cudaProjector.setPointCloud( torusPoints ) );
        ASSERT_EXPECTED( cudaProjector.findProjections( cudaResults, cube.points, {} ) );
    }
    ASSERT_EQ( cudaResults.size(), cube.points.size() );
    for ( auto i = 0; i < cube.points.size(); ++i )
    {
        ASSERT_NEAR( cudaResults[i].distSq, cpuResults[i].distSq, 1e-6f ) << "Incorrect result at index " << i;
        ASSERT_EQ( cudaResults[i].vId, cpuResults[i].vId ) << "Incorrect result at index " << i;
    }
}

TEST( MRCuda, PointsProjectorSkipSameIndex )
{
    // the order of points in the tree differs from the order of their ids
    PointCloud torusPoints;
    torusPoints.points = makeTorus().points;
    torusPoints.validPoints.resize( torusPoints.points.size(), true );
    torusPoints.invalidateCaches();

    FindProjectionOnPointsSettings settings;
    settings.skipSameIndex = true;

    std::vector<PointsProjectionResult> cpuResults;
    {
        PointsProjector cpuProjector;
        ASSERT_EXPECTED( cpuProjector.setPointCloud( torusPoints ) );
        ASSERT_EXPECTED( cpuProjector.findProjections( cpuResults, torusPoints.points, settings ) );
    }

    std::vector<PointsProjectionResult> cudaResults;
    {
        Cuda::PointsProjector cudaProjector;
        ASSERT_EXPECTED( cudaProjector.setPointCloud( torusPoints ) );
        ASSERT_EXPECTED( cudaProjector.findProjections( cudaResults, torusPoints.points, settings ) );
    }
    ASSERT_EQ( cudaResults.size(), torusPoints.points.size() );
    ASSERT_EQ( cudaResults.size(), cpuResults.size() );
    for ( auto i = 0; i < cudaResults.size(); ++i )
    {
        ASSERT_TRUE( cudaResults[i].vId.valid() ) << "No result at index " << i;
        ASSERT_NE( (int)cudaResults[i].vId, i ) << "The point is projected on itself at index " << i;
        // another point at the same distance is as good
        ASSERT_NEAR( cudaResults[i].distSq, cpuResults[i].distSq, 1e-6f ) << "Incorrect result at index " << i;
    }
}

// projections on needle triangles: all vertices are on one line or a few float steps from it, or two vertices coincide
TEST( MRCuda, MeshProjectorNeedleTriangles )
{
    std::mt19937 gen( 1 );
    auto rnd = [&gen] { return float( gen() >> 8 ) / ( 1 << 24 ); }; // in [0,1)

    // one triangle in each cell of the grid, so the other triangles do not hide a wrong projection
    constexpr int cGridSize = 16;
    VertCoords triPoints;
    Triangulation t;
    VertCoords queries;
    std::vector<float> lengths; // of the needle near each query
    for ( int i = 0; i < cGridSize * cGridSize * cGridSize; ++i )
    {
        const Vector3f a( i % cGridSize + 0.5f, i / cGridSize % cGridSize + 0.5f, i / ( cGridSize * cGridSize ) + 0.5f );
        const int power = gen() % 9;
        const float len = ( 1 + rnd() ) * float( 1 << power ) / 2048; // in [1/2048, 1/4)
        const bool collinear = i % 3 == 0; // along x
        Vector3f dir( 1, 0, 0 );
        if ( !collinear )
            dir.y = rnd();
        const Vector3f b = a + len * dir;
        Vector3f c = a + ( i % 4 == 0 ? 1e-5f : rnd() ) * ( b - a );
        const int numSteps = gen() % 10;
        if ( i % 10 == 0 )
            c = i % 20 == 0 ? a : b;
        else if ( !collinear )
            c.y += 1e-6f * numSteps;

        Vector3f tri[3] = { a, b, c };
        std::swap( tri[0], tri[gen() % 3] );
        std::swap( tri[1], tri[1 + gen() % 2] );
        const VertId v0( (int)triPoints.size() );
        for ( const auto& p : tri )
            triPoints.push_back( p );
        t.push_back( { v0, v0 + 1, v0 + 2 } );

        Vector3f offset;
        for ( int j = 0; j < 3; ++j )
            offset[j] = len * ( rnd() - 0.5f );
        const Vector3f center = ( a + b + c ) / 3.f;
        for ( const Vector3f& q : { center, center + offset / 1024.f, center + offset } )
        {
            queries.push_back( q );
            lengths.push_back( len );
        }
    }
    const auto mesh = Mesh::fromTriangles( std::move( triPoints ), t );
    ASSERT_EQ( mesh.topology.numValidFaces(), (int)t.size() );

    std::vector<MeshProjectionResult> cpuResults, cudaResults;
    PointsToMeshProjector cpuProjector;
    cpuProjector.updateMeshData( &mesh );
    cpuProjector.findProjections( cpuResults, queries, nullptr, nullptr, FLT_MAX, 0 );
    Cuda::PointsToMeshProjector cudaProjector;
    cudaProjector.updateMeshData( &mesh );
    cudaProjector.findProjections( cudaResults, queries, nullptr, nullptr, FLT_MAX, 0 );

    ASSERT_EQ( cpuResults.size(), queries.size() );
    ASSERT_EQ( cudaResults.size(), queries.size() );
    for ( int i = 0; i < (int)queries.size(); ++i )
    {
        const auto& res = cudaResults[i];
        ASSERT_TRUE( res.proj.face.valid() ) << i;
        ASSERT_GE( res.tp.a, 0 ) << i;
        ASSERT_GE( res.tp.b, 0 ) << i;
        ASSERT_LE( res.tp.a + res.tp.b, 1 + 4 * FLT_EPSILON ) << i;
        // the second term is for rounding errors of coordinates
        const float tolerance = 2e-3f * lengths[i] + 64 * FLT_EPSILON;
        ASSERT_NEAR( std::sqrt( res.distSq ), std::sqrt( cpuResults[i].distSq ), tolerance ) << i;
        ASSERT_NEAR( distance( res.proj.point, queries[VertId( i )] ), std::sqrt( res.distSq ), tolerance ) << i;
    }
}
