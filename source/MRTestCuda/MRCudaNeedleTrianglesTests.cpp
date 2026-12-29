#include <MRCuda/MRCudaFastWindingNumber.h>
#include <MRCuda/MRCudaPointsToMeshProjector.h>
#include <MRMesh/MRAffineXf3.h>
#include <MRMesh/MRCylinder.h>
#include <MRMesh/MRDistanceToMeshOptions.h>
#include <MRMesh/MRFastWindingNumber.h>
#include <MRMesh/MRMatrix3.h>
#include <MRMesh/MRMesh.h>
#include <MRMesh/MRMeshProject.h>
#include <MRMesh/MRParallelFor.h>
#include <MRMesh/MRVector.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <random>

using namespace MR;

namespace
{

constexpr int cGridSize = 16;
constexpr int cQueriesPerTriangle = 4;

struct TestMesh
{
    // one triangle in each cell of the grid, so the other triangles do not hide a wrong projection
    Mesh mesh;
    std::vector<float> lengths; // of each triangle
    VertCoords queries; // cQueriesPerTriangle points for each triangle, the last of them is far
};

class TestMeshBuilder
{
public:
    // xf is the transformation to be applied both to the mesh and to the queries
    explicit TestMeshBuilder( const AffineXf3f* xf )
    {
        if ( xf )
            normalXf_ = ( xf->A.transposed() * xf->A ).inverse();
    }

    std::mt19937 gen{ 1 };
    float rnd() { return float( gen() >> 8 ) / ( 1 << 24 ); } // in [0,1)
    Vector3f rndVec() // in [-0.5,0.5)^3
    {
        Vector3f res;
        for ( int j = 0; j < 3; ++j )
            res[j] = rnd() - 0.5f;
        return res;
    }
    float rndLength() // in [1/2048, 1/4)
    {
        const int power = gen() % 9;
        return ( 1 + rnd() ) * float( 1 << power ) / 2048;
    }

    static Vector3f cellCenter( int i )
    {
        return Vector3f( i % cGridSize + 0.5f, i / cGridSize % cGridSize + 0.5f, i / ( cGridSize * cGridSize ) + 0.5f );
    }

    // foot is the point near the triangle, and normal is the direction from it to the far query (before correction for xf)
    void add( const Vector3f& a, const Vector3f& b, const Vector3f& c, float len, const Vector3f& foot, const Vector3f& normal )
    {
        Vector3f tri[3] = { a, b, c };
        std::swap( tri[0], tri[gen() % 3] );
        std::swap( tri[1], tri[1 + gen() % 2] );
        const VertId v0( (int)points_.size() );
        for ( const auto& p : tri )
            points_.push_back( p );
        t_.push_back( { v0, v0 + 1, v0 + 2 } );
        res_.lengths.push_back( len );

        const Vector3f offset = len * rndVec();
        const Vector3f center = ( a + b + c ) / 3.f;
        // the direction becomes perpendicular to the triangle after xf
        const Vector3f farDir = ( normalXf_ * normal ).normalized();
        // 128 lengths, but not closer to the triangles in the other cells
        const Vector3f farQuery = foot + std::min( 128 * len, 0.25f ) * farDir;
        for ( const Vector3f& q : { center, center + offset / 1024.f, center + offset, farQuery } )
            res_.queries.push_back( q );
    }

    TestMesh finish()
    {
        res_.mesh = Mesh::fromTriangles( std::move( points_ ), t_ );
        return std::move( res_ );
    }

private:
    Matrix3f normalXf_;
    VertCoords points_;
    Triangulation t_;
    TestMesh res_;
};

// all vertices of each triangle are on one line or a few float steps from it, or two vertices coincide
TestMesh makeNeedles( const AffineXf3f* xf )
{
    TestMeshBuilder builder( xf );
    for ( int i = 0; i < cGridSize * cGridSize * cGridSize; ++i )
    {
        const Vector3f a = builder.cellCenter( i );
        const float len = builder.rndLength();
        const bool collinear = i % 3 == 0; // along x
        Vector3f dir( 1, 0, 0 );
        if ( !collinear )
            dir.y = builder.rnd();
        const Vector3f b = a + len * dir;
        Vector3f c = a + ( i % 4 == 0 ? 1e-5f : builder.rnd() ) * ( b - a );
        const int numSteps = builder.gen() % 10;
        if ( i % 10 == 0 )
            c = i % 20 == 0 ? a : b;
        else if ( !collinear )
            c.y += 1e-6f * numSteps;

        const Vector3f foot = a + builder.rnd() * ( b - a );
        const Vector3f normal = cross( dir, builder.rndVec() ).normalized();
        builder.add( a, b, c, len, foot, normal );
    }
    return builder.finish();
}

// ordinary triangles, and long ones on both sides of the limit where a triangle is considered a needle
TestMesh makeTriangles( const AffineXf3f* xf )
{
    TestMeshBuilder builder( xf );
    for ( int i = 0; i < cGridSize * cGridSize * cGridSize; ++i )
    {
        const Vector3f a = builder.cellCenter( i );
        const float len = builder.rndLength();
        const Vector3f dir = builder.rndVec().normalized();
        const Vector3f normal = cross( dir, builder.rndVec() ).normalized();
        const float r = builder.rnd();
        const float height = len * ( i % 2 == 0 ? 0.2f + 0.8f * r : 1 / ( 30 + 270 * r ) );
        const Vector3f b = a + len * dir;
        const Vector3f c = a + builder.rnd() * ( b - a ) + height * cross( normal, dir );

        const float s = builder.rnd();
        const float t = builder.rnd();
        const Vector3f foot = a + s * ( b - a ) + t * ( c - a );
        builder.add( a, b, c, len, foot, normal );
    }
    return builder.finish();
}

// the second term is for rounding errors of coordinates
float tolerance( float len ) { return 2e-3f * len + 64 * FLT_EPSILON; }

// xf is applied both to the points and to the mesh
void testProjections( const TestMesh& test, const AffineXf3f* xf )
{
    const auto& mesh = test.mesh;
    const auto& queries = test.queries;
    ASSERT_EQ( mesh.topology.numValidFaces(), (int)test.lengths.size() );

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

        const float tol = tolerance( test.lengths[i / cQueriesPerTriangle] );
        ASSERT_NEAR( std::sqrt( res.distSq ), std::sqrt( cpuResults[i].distSq ), tol ) << i;
        ASSERT_LE( distance( res.proj.point, cpuResults[i].proj.point ), tol ) << i;

        const auto [v0, v1, v2] = mesh.topology.getTriVerts( res.proj.face );
        const auto tpPoint = res.tp.interpolate( mesh.points[v0], mesh.points[v1], mesh.points[v2] );
        ASSERT_LE( distance( tpPoint, res.proj.point ), tol ) << i;

        const auto& q = queries[VertId( i )];
        const float dist = xf ? distance( ( *xf )( res.proj.point ), ( *xf )( q ) ) : distance( res.proj.point, q );
        ASSERT_NEAR( dist, std::sqrt( res.distSq ), tol ) << i;
    }
}

const AffineXf3f cNonRigidXf( Matrix3f( { 1.25f, 0.25f, 0.f }, { 0.f, 0.75f, 0.125f }, { 0.25f, 0.f, 1.f } ), Vector3f( 1.f, -2.f, 3.f ) );

} // namespace

TEST( MRCuda, MeshProjectorNeedleTriangles )
{
    testProjections( makeNeedles( nullptr ), nullptr );
}

TEST( MRCuda, MeshProjectorNeedleTrianglesNonRigidXf )
{
    testProjections( makeNeedles( &cNonRigidXf ), &cNonRigidXf );
}

TEST( MRCuda, MeshProjectorOrdinaryTriangles )
{
    testProjections( makeTriangles( nullptr ), nullptr );
}

TEST( MRCuda, MeshProjectorOrdinaryTrianglesNonRigidXf )
{
    testProjections( makeTriangles( &cNonRigidXf ), &cNonRigidXf );
}

// near the obtuse vertex of a thin triangle, the closest points on both short edges are almost equally far
TEST( MRCuda, MeshProjectorThinObtuseTriangles )
{
    constexpr int cQueries = 64; // per triangle
    // the scales are powers of 2, so only overflow and underflow can change the relative errors
    for ( float scale : { 1.f, float( 1 << 25 ), 1.f / ( 1 << 14 ) } )
    {
        SCOPED_TRACE( scale );
        TestMeshBuilder builder( nullptr );
        VertCoords points, queries;
        Triangulation t;
        std::vector<float> lengths;
        for ( int i = 0; i < cGridSize * cGridSize * cGridSize; ++i )
        {
            const float len = ( 1 + builder.rnd() ) / 8;
            const float height = len / ( 100 * std::pow( 30.f, builder.rnd() ) ); // proportions from 1:100 to 1:3000
            const Vector3f dir = builder.rndVec().normalized();
            const Vector3f up = cross( cross( dir, builder.rndVec() ), dir ).normalized();
            const Vector3f side = cross( dir, up );
            const Vector3f a = builder.cellCenter( i );
            const Vector3f obtuse = a + ( 0.1f + 0.8f * builder.rnd() ) * len * dir + height * up;
            const Vector3f tri[3] = { a, obtuse, a + len * dir };
            // every order of vertices
            const int first = i % 3, step = 1 + i / 3 % 2;
            const VertId v0( (int)points.size() );
            for ( int j = 0; j < 3; ++j )
                points.push_back( scale * tri[( first + j * step ) % 3] );
            t.push_back( { v0, v0 + 1, v0 + 2 } );
            lengths.push_back( scale * len );
            for ( int j = 0; j < cQueries; ++j )
            {
                // half of the points are just below the obtuse vertex
                const float shift = ( builder.rnd() - 0.5f ) * ( j % 2 == 0 ? 0.01f * height : len );
                queries.push_back( scale * ( obtuse + shift * dir - builder.rnd() * height * up + ( builder.rnd() - 0.5f ) * height * side ) );
            }
        }
        const auto mesh = Mesh::fromTriangles( std::move( points ), t );
        ASSERT_EQ( mesh.topology.numValidFaces(), (int)lengths.size() );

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
            const float tol = 2e-5f * lengths[i / cQueries] + 64 * FLT_EPSILON * scale;
            ASSERT_NEAR( std::sqrt( cudaResults[i].distSq ), std::sqrt( cpuResults[i].distSq ), tol ) << i;
        }
    }
}

TEST( MRCuda, FastWindingNumberDistancesNeedleTriangles )
{
    const auto needles = makeNeedles( nullptr );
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

// the sides of the cylinder consist of thin triangles with the proportions 1:570, and the voxels have unit size
TEST( MRCuda, SignedDistancesNearLongCylinder )
{
    constexpr float cRadius = 200, cLength = 2000;
    const auto cylinder = makeCylinder( cRadius, cLength, 360 );
    const auto dims = Vector3i::diagonal( 64 );
    // the normal of the surface in the center of the grid is along the diagonal of voxel blocks:
    // there the surface cuts only the corners of some blocks, so the errors in distances result in wrong signs of whole blocks
    const auto normal = Vector3f( 1, 1, 1 ).normalized();
    const auto u = Vector3f( 1, -1, 0 ).normalized();
    const auto v = cross( normal, u );
    for ( int n = 0; n < 4; ++n )
    {
        SCOPED_TRACE( n );
        const auto axis = std::cos( 0.1f * n ) * u + std::sin( 0.1f * n ) * v;
        auto mesh = cylinder;
        mesh.transform( AffineXf3f( Matrix3f::fromColumns( normal, cross( axis, normal ), axis ),
            0.5f * Vector3f( dims ) - ( cRadius + 0.05f * n ) * normal - 0.5f * cLength * axis ) );
        Cuda::FastWindingNumber gpu( mesh );
        std::vector<float> wn;
        auto r = gpu.calcFromGrid( wn, dims, {}, 2, {} );
        ASSERT_TRUE( r ) << r.error();
        DistanceToMeshOptions opts;
        opts.minDist = -FLT_MAX;
        opts.maxDist = FLT_MAX;
        opts.nullOutsideMinMax = false;
        VoxelScalars dist;
        r = gpu.calcFromGridWithDistances( dist, dims, {}, opts, {} );
        ASSERT_TRUE( r ) << r.error();
        ASSERT_EQ( dist.size(), wn.size() );
        std::vector<float> exact( wn.size() );
        ParallelFor( exact, [&] ( size_t i )
        {
            const Vector3i pos( int( i % dims.x ), int( i / dims.x % dims.y ), int( i / dims.x / dims.y ) );
            exact[i] = std::sqrt( findProjection( Vector3f( pos ), mesh ).distSq );
        } );
        for ( size_t i = 0; i < wn.size(); ++i )
        {
            ASSERT_NEAR( std::abs( dist.vec[i] ), exact[i], 2e-3f ) << "voxel " << i;
            if ( exact[i] > 1e-3f ) // on the surface the sign depends on rounding errors
            {
                ASSERT_EQ( std::signbit( dist.vec[i] ), wn[i] > 0.5f ) << "voxel " << i;
            }
        }
    }
}
