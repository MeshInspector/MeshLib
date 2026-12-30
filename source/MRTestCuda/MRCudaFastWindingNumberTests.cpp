#include <MRCuda/config.h>
#include <MRCuda/MRCudaBasic.h>
#include <MRCuda/MRCudaFastWindingNumber.h>
#include <MRMesh/MRAffineXf3.h>
#include <MRMesh/MRBox.h>
#include <MRMesh/MRDistanceToMeshOptions.h>
#include <MRMesh/MRExpected.h>
#include <MRMesh/MRFastWindingNumber.h>
#include <MRMesh/MRFinally.h>
#include <MRMesh/MRMakeSphereMesh.h>
#include <MRMesh/MRMatrix3.h>
#include <MRMesh/MRMesh.h>
#include <MRMesh/MRMeshProject.h>
#include <MRMesh/MRTorus.h>
#include <MRMesh/MRUVSphere.h>
#include <MRMesh/MRVector.h>
#ifndef MRCUDA_NO_VOXELS
#include <MRMesh/MRTriMesh.h>
#include <MRVoxels/MRMarchingCubes.h>
#include <MRVoxels/MROffset.h>
#include <MRVoxels/MRVoxelsVolume.h>
#endif

#include <gtest/gtest.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <string>
#include <vector>

using namespace MR;

namespace
{

AffineXf3f gridToMesh( const Box3f& box, const Vector3i& dims )
{
    const auto size = box.size();
    return AffineXf3f( Matrix3f::scale( size.x / ( dims.x - 1 ), size.y / ( dims.y - 1 ), size.z / ( dims.z - 1 ) ), box.min );
}

} // namespace

// the output vectors are empty on input and must be resized by the calls
TEST( MRCuda, FastWindingNumberFromGrid )
{
    const auto torus = makeTorus( 1.0f, 0.3f, 32, 16 );
    const Vector3i dims{ 24, 24, 12 };
    auto box = torus.computeBoundingBox();
    box.include( box.min - Vector3f::diagonal( 0.1f ) );
    box.include( box.max + Vector3f::diagonal( 0.1f ) );
    const auto xf = gridToMesh( box, dims );
    const auto numVoxels = size_t( dims.x ) * dims.y * dims.z;

    FastWindingNumber cpu( torus );
    Cuda::FastWindingNumber gpu( torus );

    std::vector<float> cpuWn;
    ASSERT_TRUE( cpu.calcFromGrid( cpuWn, dims, xf, 2, {} ) );
    for ( int numParts : { 1, 2 } )
    {
        // 7 of 12 layers fit in the memory in case of two parts
        const auto oldLimit = Cuda::setCudaMemoryLimit( numParts == 1 ? SIZE_MAX : dims.x * dims.y * sizeof( float ) * 15 / 2 );
        MR_FINALLY { Cuda::setCudaMemoryLimit( oldLimit ); };

        std::vector<float> gpuWn;
        auto r = gpu.calcFromGrid( gpuWn, dims, xf, 2, {} );
        ASSERT_TRUE( r ) << r.error();
        ASSERT_EQ( gpuWn.size(), numVoxels );
        for ( size_t i = 0; i < numVoxels; ++i )
            ASSERT_NEAR( gpuWn[i], cpuWn[i], 1e-3f ) << "voxel " << i;

        VoxelScalars parts;
        int partCount = 0;
        r = gpu.calcFromGridByParts( [&] ( VoxelScalars&& data, const Vector3i&, int zOffset ) -> Expected<void>
        {
            ++partCount;
            EXPECT_EQ( parts.size(), size_t( dims.x ) * dims.y * zOffset );
            parts.vec.insert( parts.vec.end(), data.begin(), data.end() );
            return {};
        }, dims, xf, 2, 0, {} );
        ASSERT_TRUE( r ) << r.error();
        EXPECT_EQ( partCount, numParts );
        ASSERT_EQ( parts.size(), numVoxels );
        for ( size_t i = 0; i < numVoxels; ++i )
            ASSERT_EQ( parts.vec[i], gpuWn[i] ) << "voxel " << i;
    }

    auto r = gpu.calcFromGridByParts( [] ( VoxelScalars&&, const Vector3i&, int ) -> Expected<void> { ADD_FAILURE(); return {}; },
        dims, xf, 2, 0, [] ( float v ) { return v < 0.7f; } ); // canceled right after the first part is computed
    EXPECT_FALSE( r );

    for ( auto [minDist, maxDist] : { std::pair( -0.2f, 0.2f ), std::pair( 0.05f, 0.2f ), std::pair( -0.2f, -0.05f ) } )
    {
        DistanceToMeshOptions opts;
        opts.minDist = minDist;
        opts.maxDist = maxDist;
        VoxelScalars cpuDist, gpuDist;
        ASSERT_TRUE( cpu.calcFromGridWithDistances( cpuDist, dims, xf, opts, {} ) );
        r = gpu.calcFromGridWithDistances( gpuDist, dims, xf, opts, {} );
        ASSERT_TRUE( r ) << r.error();
        ASSERT_EQ( gpuDist.size(), numVoxels );
        for ( size_t i = 0; i < numVoxels; ++i )
        {
            const float g = gpuDist.vec[i], c = cpuDist.vec[i];
            ASSERT_EQ( std::isnan( g ), std::isnan( c ) ) << "voxel " << i;
            if ( !std::isnan( c ) )
            {
                ASSERT_NEAR( g, c, 1e-5f ) << "voxel " << i;
            }
        }
    }
}

// the distances are computed by blocks of voxels, many of which get their signs or values at once;
// the result must be the same as if each voxel was computed separately
TEST( MRCuda, SignedDistancesByVoxelBlocks )
{
    const auto closedMesh = makeTorus( 1.0f, 0.7f, 32, 16 );
    ASSERT_TRUE( closedMesh.topology.isClosed() );
    auto openMesh = closedMesh;
    FaceBitSet toDelete;
    for ( auto f : openMesh.topology.getValidFaces() )
        if ( openMesh.triCenter( f ).x > 0.2f )
            toDelete.autoResizeSet( f );
    openMesh.deleteFaces( toDelete ); // the holes are wide, so the sign changes in them far from the mesh
    ASSERT_FALSE( openMesh.topology.isClosed() );

    const Vector3i dims{ 61, 58, 31 }; // not divisible by the size of a block
    const auto voxelSize = Vector3f( 0.05f, 0.055f, 0.045f );
    const auto rot = Matrix3f::rotation( Vector3f( 1, 2, 3 ), 0.4f );
    const auto center = 0.5f * mult( voxelSize, Vector3f( dims ) );
    const AffineXf3f simpleXf( Matrix3f::scale( voxelSize ), -center );
    const AffineXf3f rotXf( rot * Matrix3f::scale( voxelSize ), -( rot * center ) );
    const auto numVoxels = size_t( dims.x ) * dims.y * dims.z;

    // the winding number of a closed mesh is a whole number: from 0 to 2 for overlapping spheres, and 0 in the cavity of the hollow sphere
    const auto sphere = makeSphere( { .radius = 1, .numMeshVertices = 1000 } );
    auto overlapping = sphere;
    auto other = sphere;
    other.transform( AffineXf3f::translation( { 0.5f, 0.3f, 0.2f } ) );
    overlapping.addMesh( other );
    auto hollow = sphere;
    other = makeSphere( { .radius = 0.5f, .numMeshVertices = 500 } );
    other.topology.flipOrientation();
    hollow.addMesh( other );
    auto layers = makeSphere( { .radius = 1, .numMeshVertices = 3000 } );
    other = layers;
    other.transform( AffineXf3f::translation( { 0, 0, 0.01f } ) );
    layers.addMesh( other );

    struct Case
    {
        const char* name;
        const Mesh& mesh;
        float threshold = 0.5f;
        float beta = 2;
    };
    const Case cases[] =
    {
        { "open", openMesh },
        { "closed", closedMesh },
        { "overlapping", overlapping },
        { "overlapping", overlapping, 1.5f }, // only the intersection of the spheres is inside
        { "hollow", hollow, 0.2f },
        // the threshold is equal to the winding number inside, so the signs there depend on the errors of its approximation
        { "sphere", sphere, 1.0f },
        { "2 layers", layers, 2.0f, 1.0f } // small beta makes the errors larger
    };
    for ( const auto & c : cases )
    for ( const auto & xf : { simpleXf, rotXf } )
    {
        SCOPED_TRACE( std::string( c.name ) + ", threshold " + std::to_string( c.threshold ) + ", beta " + std::to_string( c.beta ) );
        const auto * mesh = &c.mesh;
        Cuda::FastWindingNumber gpu( *mesh );
        std::vector<float> wn;
        auto r = gpu.calcFromGrid( wn, dims, xf, c.beta, {} );
        ASSERT_TRUE( r ) << r.error();

        std::vector<float> dists( numVoxels );
        for ( size_t i = 0; i < numVoxels; ++i )
        {
            const Vector3i pos( int( i % dims.x ), int( i / dims.x % dims.y ), int( i / dims.x / dims.y ) );
            dists[i] = std::sqrt( findProjection( xf( Vector3f( pos ) ), *mesh ).distSq );
        }
        for ( auto [minDist, maxDist] : { std::pair( -0.05f, 0.05f ), std::pair( 0.15f, 0.25f ), std::pair( -0.2f, -0.1f ), std::pair( -FLT_MAX, FLT_MAX ) } )
        {
            for ( bool nullOutside : { false, true } )
            {
                DistanceToMeshOptions opts;
                opts.minDist = minDist;
                opts.maxDist = maxDist;
                opts.nullOutsideMinMax = nullOutside;
                opts.windingNumberThreshold = c.threshold;
                opts.windingNumberBeta = c.beta;
                VoxelScalars res;
                r = gpu.calcFromGridWithDistances( res, dims, xf, opts, {} );
                ASSERT_TRUE( r ) << r.error();
                ASSERT_EQ( res.size(), numVoxels );
                const auto absMin = std::sqrt( opts.minDistSq() );
                const auto absMax = std::sqrt( opts.maxDistSq() );
                int numValid = 0;
                for ( size_t i = 0; i < numVoxels; ++i )
                {
                    const auto g = res.vec[i];
                    const auto d = dists[i];
                    const bool inside = wn[i] > opts.windingNumberThreshold;
                    if ( nullOutside )
                    {
                        const auto sd = inside ? -d : d;
                        if ( std::abs( sd - minDist ) < 1e-5f || std::abs( sd - maxDist ) < 1e-5f )
                            continue; // rounding errors decide
                        ASSERT_EQ( std::isnan( g ), sd < minDist || sd > maxDist ) << "voxel " << i;
                    }
                    if ( std::isnan( g ) )
                    {
                        ASSERT_TRUE( nullOutside );
                        continue;
                    }
                    ++numValid;
                    ASSERT_EQ( std::signbit( g ), inside ) << "voxel " << i;
                    if ( d > absMin ) // otherwise the distance is approximate
                    {
                        ASSERT_NEAR( std::abs( g ), std::min( d, absMax ), 1e-5f ) << "voxel " << i;
                    }
                }
                if ( c.threshold != std::floor( c.threshold ) ) // otherwise too few voxels are inside
                {
                    ASSERT_GT( numValid, 100 );
                }
            }
        }
    }
}

// the parts of the grid may start and end inside the blocks of voxels, which must not change the distances
TEST( MRCuda, SignedDistancesByPartsNotAlignedToBlocks )
{
    const auto torus = makeTorus( 1.0f, 0.7f, 32, 16 );
    const Vector3i dims{ 61, 58, 31 };
    const auto layerSize = size_t( dims.x ) * dims.y;
    const auto voxelSize = Vector3f::diagonal( 0.06f );
    const AffineXf3f xf( Matrix3f::scale( voxelSize ), -0.5f * mult( voxelSize, Vector3f( dims ) ) );
    Cuda::FastWindingNumber gpu( torus );
    // in the wide range, some blocks get their signs at once for both values of nullOutside
    for ( auto [minDist, maxDist] : { std::pair( -0.15f, 0.1f ), std::pair( -0.6f, 0.5f ) } )
    {
        for ( bool nullOutside : { false, true } )
        {
            DistanceToMeshOptions opts;
            opts.minDist = minDist;
            opts.maxDist = maxDist;
            opts.nullOutsideMinMax = nullOutside;
            VoxelScalars whole;
            auto r = gpu.calcFromGridWithDistances( whole, dims, xf, opts, {} );
            ASSERT_TRUE( r ) << r.error();

            const auto sameAsWhole = [&] ( const VoxelScalars& part, size_t offset )
            {
                for ( size_t i = 0; i < part.size(); ++i )
                {
                    const auto a = part.vec[i], b = whole.vec[offset + i];
                    if ( a != b && !( std::isnan( a ) && std::isnan( b ) ) )
                        return false;
                }
                return true;
            };

            // about 7 layers fit in the memory
            const auto oldLimit = Cuda::setCudaMemoryLimit( layerSize * sizeof( float ) * 15 / 2 );
            MR_FINALLY { Cuda::setCudaMemoryLimit( oldLimit ); };

            VoxelScalars res;
            r = gpu.calcFromGridWithDistances( res, dims, xf, opts, {} );
            ASSERT_TRUE( r ) << r.error();
            ASSERT_EQ( res.size(), whole.size() );
            EXPECT_TRUE( sameAsWhole( res, 0 ) );

            for ( int overlap : { 0, 1, 2 } )
            {
                int numNotAligned = 0, zEnd = 0;
                r = gpu.calcFromGridWithDistancesByParts( [&] ( VoxelScalars&& part, const Vector3i& partDims, int zOffset ) -> Expected<void>
                {
                    numNotAligned += zOffset % 4 != 0;
                    zEnd = zOffset + partDims.z;
                    EXPECT_TRUE( sameAsWhole( part, layerSize * zOffset ) ) << "layer " << zOffset;
                    return {};
                }, dims, xf, opts, overlap, {} );
                ASSERT_TRUE( r ) << r.error();
                EXPECT_EQ( zEnd, dims.z );
                EXPECT_GT( numNotAligned, 1 );
            }
        }
    }
}

TEST( MRCuda, FastWindingNumberNotEnoughMemory )
{
    const auto torus = makeTorus( 1.0f, 0.3f, 32, 16 );
    const Vector3i dims{ 24, 24, 12 };
    const auto xf = gridToMesh( torus.computeBoundingBox(), dims );
    Cuda::FastWindingNumber gpu( torus );

    const auto oldLimit = Cuda::setCudaMemoryLimit( dims.x * dims.y * sizeof( float ) / 2 ); // a half of one layer
    MR_FINALLY { Cuda::setCudaMemoryLimit( oldLimit ); };

    std::vector<float> wn;
    EXPECT_FALSE( gpu.calcFromGrid( wn, dims, xf, 2, {} ) );
    VoxelScalars dist;
    EXPECT_FALSE( gpu.calcFromGridWithDistances( dist, dims, xf, {}, {} ) );
    const auto noPart = [] ( VoxelScalars&&, const Vector3i&, int ) -> Expected<void> { ADD_FAILURE(); return {}; };
    EXPECT_FALSE( gpu.calcFromGridByParts( noPart, dims, xf, 2, 0, {} ) );
    EXPECT_FALSE( gpu.calcFromGridWithDistancesByParts( noPart, dims, xf, {}, 0, {} ) );
}

#ifndef MRCUDA_NO_VOXELS
// the parts reduced on GPU, where only the voxels near the iso-surface have exact distances, must give the same mesh as the parts with all distances
TEST( MRCuda, SignedDistancesByIsoParts )
{
    const auto closedTorus = makeTorus( 1.0f, 0.5f, 32, 16 );
    auto openTorus = closedTorus;
    FaceBitSet toDelete;
    for ( auto f : openTorus.topology.getValidFaces() )
        if ( openTorus.triCenter( f ).x > 0.2f )
            toDelete.autoResizeSet( f );
    openTorus.deleteFaces( toDelete ); // the holes are wide, so the sign changes in them far from the mesh
    const auto sphere = makeUVSphere( 1.0f, 32, 32 );
    struct Case
    {
        const Mesh& mesh;
        Vector3f voxelSize;
        float iso = 0;
        float range = 0; // the distances from iso - range to iso + range are requested
    };
    std::vector<Case> cases;
    for ( float iso : { 0.0f, 0.1f, 0.4f, -0.2f, -0.4f } )
    {
        cases.push_back( { closedTorus, Vector3f::diagonal( 0.05f ), iso, 0.06f } );
        cases.push_back( { openTorus, Vector3f::diagonal( 0.05f ), iso, 0.06f } );
    }
    cases.push_back( { sphere, Vector3f::diagonal( 0.03f ), 0.4f, 0.04f } ); // large enough to have whole blocks inside at the requested distance
    cases.push_back( { closedTorus, Vector3f::diagonal( 0.05f ), 0.1f, 0.03f } ); // the range is too narrow to skip any computations
    cases.push_back( { closedTorus, Vector3f( 0.04f, 0.05f, 0.08f ), 0.1f, 0.06f } ); // the range is too narrow only for the largest side of a voxel
    cases.push_back( { closedTorus, Vector3f( 0.04f, 0.05f, 0.08f ), 0.1f, 0.09f } );

    for ( const auto& c : cases )
    for ( bool nullOutside : { false, true } )
    for ( bool manyParts : { false, true } )
    {
        const auto& voxelSize = c.voxelSize;
        const auto box = c.mesh.computeBoundingBox().expanded( Vector3f::diagonal( std::max( c.iso, 0.0f ) ) + 2.0f * voxelSize );
        const Vector3i dims( div( box.size(), voxelSize ) + Vector3f::diagonal( 1 ) );
        const auto layerSize = size_t( dims.x ) * dims.y;
        const MarchingCubesParams mcParams{ .origin = box.min, .iso = c.iso, .lessInside = true };
        const AffineXf3f xf( Matrix3f::scale( voxelSize ), mcParams.origin + 0.5f * voxelSize );
        const auto oldLimit = Cuda::setCudaMemoryLimit( manyParts ? layerSize * sizeof( float ) * 15 / 2 : SIZE_MAX );
        MR_FINALLY { Cuda::setCudaMemoryLimit( oldLimit ); };
        Cuda::FastWindingNumber fwn( c.mesh );
        DistanceToMeshOptions opts;
        opts.minDist = c.iso - c.range;
        opts.maxDist = c.iso + c.range;
        opts.nullOutsideMinMax = nullOutside;
        MarchingCubesByParts mesher( dims, mcParams ), isoMesher( dims, mcParams );
        ASSERT_TRUE( fwn.calcFromGridWithDistancesByParts( [&] ( VoxelScalars&& data, const Vector3i& partDims, int )
        {
            return mesher.addPart( { .data = std::move( data ), .dims = partDims, .voxelSize = voxelSize } );
        }, dims, xf, opts, 1, {} ) );
        ASSERT_TRUE( fwn.calcFromGridWithDistancesByIsoParts( [&] ( const IsoVolumePart& part ) { return isoMesher.addIsoPart( part ); },
            mcParams.iso, voxelSize, dims, xf, opts, {} ) );
        const auto mesh = mesher.finalize();
        const auto isoMesh = isoMesher.finalize();
        ASSERT_TRUE( mesh && isoMesh );
        EXPECT_GT( mesh->tris.size(), 0 );
        EXPECT_TRUE( mesh->tris == isoMesh->tris );
        ASSERT_EQ( mesh->points.size(), isoMesh->points.size() );
        for ( auto v = 0_v; v < mesh->points.size(); ++v )
            ASSERT_NEAR( distance( mesh->points[v], isoMesh->points[v] ), 0.f, 1e-5f );
    }
}

TEST( MRCuda, OffsetByWindingNumber )
{
    const auto torus = makeTorus( 1.0f, 0.3f, 32, 16 );
    OffsetParameters params;
    params.voxelSize = 0.05f;
    params.signDetectionMode = SignDetectionMode::HoleWindingRule;
    const auto cpuMesh = mcOffsetMesh( torus, 0.1f, params );
    ASSERT_TRUE( cpuMesh ) << cpuMesh.error();
    params.fwn = std::make_shared<Cuda::FastWindingNumber>( torus );
    const auto gpuMesh = mcOffsetMesh( torus, 0.1f, params );
    ASSERT_TRUE( gpuMesh ) << gpuMesh.error();

    EXPECT_GT( cpuMesh->volume(), torus.volume() );
    EXPECT_NEAR( gpuMesh->volume(), cpuMesh->volume(), 1e-3 );
}

TEST( MRCuda, SmoothOffsetByWindingNumber )
{
    const auto closedTorus = makeTorus( 1.0f, 0.5f, 32, 16 );
    auto openTorus = closedTorus;
    FaceBitSet toDelete;
    for ( auto f : openTorus.topology.getValidFaces() )
        if ( openTorus.triCenter( f ).x > 1.2f )
            toDelete.autoResizeSet( f );
    openTorus.deleteFaces( toDelete );
    OffsetParameters params;
    params.voxelSize = 0.05f;
    params.signDetectionMode = SignDetectionMode::HoleWindingRule;
    const Mesh * const srcMeshes[] = { &closedTorus, &openTorus };
    for ( const auto * srcMesh : srcMeshes )
    for ( float offset : { 0.0f, 0.2f, -0.2f } )
    {
        params.fwn = {};
        const auto cpuMesh = offsetMesh( *srcMesh, offset, params );
        ASSERT_TRUE( cpuMesh ) << cpuMesh.error();

        params.fwn = std::make_shared<Cuda::FastWindingNumber>( *srcMesh );
        const auto gpuMesh = offsetMesh( *srcMesh, offset, params );
        ASSERT_TRUE( gpuMesh ) << gpuMesh.error();
        EXPECT_TRUE( gpuMesh->topology.isClosed() );
        EXPECT_NEAR( gpuMesh->volume(), cpuMesh->volume(), 1e-3 * cpuMesh->volume() );

        // about 7 layers fit in the memory
        const auto box = srcMesh->computeBoundingBox().expanded( Vector3f::diagonal( std::abs( offset ) ) );
        const auto oldLimit = Cuda::setCudaMemoryLimit( size_t( 7 * sizeof( float ) * box.size().x * box.size().y / sqr( params.voxelSize ) ) * 3 / 2 );
        MR_FINALLY { Cuda::setCudaMemoryLimit( oldLimit ); };
        const auto byParts = offsetMesh( *srcMesh, offset, params );
        ASSERT_TRUE( byParts ) << byParts.error();
        EXPECT_TRUE( byParts->points == gpuMesh->points );
        EXPECT_TRUE( byParts->topology == gpuMesh->topology );
    }

    params.fwn = std::make_shared<Cuda::FastWindingNumber>( closedTorus );
    params.callBack = [] ( float v ) { return v < 0.45f; };
    const auto canceled = offsetMesh( closedTorus, 0.2f, params );
    ASSERT_FALSE( canceled );
    EXPECT_EQ( canceled.error(), stringOperationCanceled() );
}
#endif
