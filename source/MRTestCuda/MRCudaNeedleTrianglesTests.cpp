#include <MRCuda/MRCudaFastWindingNumber.h>
#include <MRCuda/MRCudaPointsToMeshProjector.h>
#include <MRMesh/MRAffineXf3.h>
#include <MRMesh/MRDistanceToMeshOptions.h>
#include <MRMesh/MRFastWindingNumber.h>
#include <MRMesh/MRMatrix3.h>
#include <MRMesh/MRMesh.h>
#include <MRMesh/MRMeshProject.h>
#include <MRMesh/MRVector.h>

#include <gtest/gtest.h>

#include <cfloat>
#include <cmath>
#include <random>

using namespace MR;

namespace
{

constexpr int cGridSize = 16;

struct Needles
{
    // one triangle in each cell of the grid, so the other triangles do not hide a wrong projection
    Mesh mesh;
    std::vector<float> lengths; // of each triangle
    VertCoords queries; // three points near each triangle
};

// all vertices of each triangle are on one line or a few float steps from it, or two vertices coincide
Needles makeNeedles()
{
    std::mt19937 gen( 1 );
    auto rnd = [&gen] { return float( gen() >> 8 ) / ( 1 << 24 ); }; // in [0,1)

    Needles res;
    VertCoords triPoints;
    Triangulation t;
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
        res.lengths.push_back( len );

        Vector3f offset;
        for ( int j = 0; j < 3; ++j )
            offset[j] = len * ( rnd() - 0.5f );
        const Vector3f center = ( a + b + c ) / 3.f;
        for ( const Vector3f& q : { center, center + offset / 1024.f, center + offset } )
            res.queries.push_back( q );
    }
    res.mesh = Mesh::fromTriangles( std::move( triPoints ), t );
    return res;
}

// the second term is for rounding errors of coordinates
float tolerance( float len ) { return 2e-3f * len + 64 * FLT_EPSILON; }

// xf is applied both to the points and to the mesh
void testProjections( const AffineXf3f* xf )
{
    const auto needles = makeNeedles();
    const auto& mesh = needles.mesh;
    const auto& queries = needles.queries;
    ASSERT_EQ( mesh.topology.numValidFaces(), (int)needles.lengths.size() );

    std::vector<MeshProjectionResult> cpuResults, cudaResults;
    PointsToMeshProjector cpuProjector;
    cpuProjector.updateMeshData( &mesh );
    cpuProjector.findProjections( cpuResults, queries, xf, xf, FLT_MAX, 0 );
    Cuda::PointsToMeshProjector cudaProjector;
    cudaProjector.updateMeshData( &mesh );
    cudaProjector.findProjections( cudaResults, queries, xf, xf, FLT_MAX, 0 );

    ASSERT_EQ( cpuResults.size(), queries.size() );
    ASSERT_EQ( cudaResults.size(), queries.size() );
    for ( int i = 0; i < (int)queries.size(); ++i )
    {
        const auto& res = cudaResults[i];
        ASSERT_TRUE( res.proj.face.valid() ) << i;
        ASSERT_GE( res.tp.a, 0 ) << i;
        ASSERT_GE( res.tp.b, 0 ) << i;
        ASSERT_LE( res.tp.a + res.tp.b, 1 + 4 * FLT_EPSILON ) << i;

        const float tol = tolerance( needles.lengths[i / 3] );
        ASSERT_NEAR( std::sqrt( res.distSq ), std::sqrt( cpuResults[i].distSq ), tol ) << i;

        const auto [v0, v1, v2] = mesh.topology.getTriVerts( res.proj.face );
        const auto tpPoint = res.tp.interpolate( mesh.points[v0], mesh.points[v1], mesh.points[v2] );
        ASSERT_LE( distance( tpPoint, res.proj.point ), tol ) << i;

        const auto& q = queries[VertId( i )];
        const float dist = xf ? distance( ( *xf )( res.proj.point ), ( *xf )( q ) ) : distance( res.proj.point, q );
        ASSERT_NEAR( dist, std::sqrt( res.distSq ), tol ) << i;
    }
}

} // namespace

TEST( MRCuda, MeshProjectorNeedleTriangles )
{
    testProjections( nullptr );
}

TEST( MRCuda, MeshProjectorNeedleTrianglesNonRigidXf )
{
    const AffineXf3f xf( Matrix3f( { 1.25f, 0.25f, 0.f }, { 0.f, 0.75f, 0.125f }, { 0.25f, 0.f, 1.f } ), Vector3f( 1.f, -2.f, 3.f ) );
    testProjections( &xf );
}

TEST( MRCuda, FastWindingNumberDistancesNeedleTriangles )
{
    const auto needles = makeNeedles();
    FastWindingNumber cpu( needles.mesh );
    Cuda::FastWindingNumber gpu( needles.mesh );

    // each grid has one point near each triangle
    const auto dims = Vector3i::diagonal( cGridSize );
    for ( int n = 0; n < 16; ++n )
    {
        const auto xf = AffineXf3f::translation( Vector3f( 0.5f + n / 128.f, 0.5f + n / 1024.f, 0.5f + n / 4096.f ) );
        VoxelScalars cpuDist, gpuDist;
        ASSERT_TRUE( cpu.calcFromGridWithDistances( cpuDist, dims, xf, {}, {} ) );
        const auto r = gpu.calcFromGridWithDistances( gpuDist, dims, xf, {}, {} );
        ASSERT_TRUE( r ) << r.error();
        ASSERT_EQ( cpuDist.size(), needles.lengths.size() );
        ASSERT_EQ( gpuDist.size(), needles.lengths.size() );
        // the signs are not compared, since only the distances depend on the projections
        for ( size_t i = 0; i < gpuDist.size(); ++i )
            ASSERT_NEAR( std::abs( gpuDist.vec[i] ), std::abs( cpuDist.vec[i] ), tolerance( needles.lengths[i] ) ) << "grid " << n << ", voxel " << i;
    }
}
