#ifndef MESHLIB_NO_VOXELS

#include "MRVoxels/MRVoxelsConversionsByParts.h"
#include "MRVoxels/MRVDBFloatGrid.h"
#include "MRVoxels/MRVoxelsVolume.h"
#include "MRVoxels/MRMarchingCubes.h"
#include "MRVoxels/MROffset.h"
#include <gtest/gtest.h>
#include "MRMesh/MRDistanceToMeshOptions.h"
#include "MRMesh/MRFastWindingNumber.h"
#include "MRMesh/MRIsNaN.h"
#include "MRMesh/MRMesh.h"
#include "MRMesh/MRSeparationPoint.h"
#include "MRMesh/MRVolumeIndexer.h"
#include "MRMesh/MRParallelFor.h"
#include "MRMesh/MRTriMesh.h"
#include "MRMesh/MRUVSphere.h"
#include <algorithm>

namespace MR
{

namespace
{

// reduces the part to the data necessary for Marching Cubes
IsoVolumePart toIsoPart( const SimpleVolume& part, float iso )
{
    IsoVolumePart res{ .dims = part.dims, .voxelSize = part.voxelSize };
    const VolumeIndexer indexer( part.dims );
    for ( auto v = 0_vox; v < indexer.endId(); )
    {
        BitSet invalids( indexer.sizeXY() ), lowerIso( indexer.sizeXY() );
        for ( size_t i = 0; i < indexer.sizeXY(); ++i, ++v )
        {
            const float value = part.data[v];
            invalids.set( i, isNanFast( value ) );
            lowerIso.set( i, value < iso );
            VoxelCrossing crossing;
            crossing.voxel = v;
            crossing.value = value;
            bool found = false;
            for ( int n = 0; n < 3; ++n )
            {
                auto nextPos = indexer.toPos( v );
                ++nextPos[n];
                const float next = indexer.isInDims( nextPos ) ? part.data[indexer.toVoxelId( nextPos )] : cQuietNan;
                const bool crossed = ( value < iso && next >= iso ) || ( value >= iso && next < iso );
                crossing.next[n] = crossed ? next : cQuietNan;
                found = found || crossed;
            }
            if ( found )
                res.crossings.push_back( crossing );
        }
        res.invalids.insert( res.invalids.end(), invalids.bits().begin(), invalids.bits().end() );
        res.lowerIso.insert( res.lowerIso.end(), lowerIso.bits().begin(), lowerIso.bits().end() );
    }
    return res;
}

// CPU implementation, which splits the volume on parts with given number of layers
class FastWindingNumberByIsoParts : public FastWindingNumber, public IFastWindingNumberByIsoParts
{
public:
    FastWindingNumberByIsoParts( const Mesh& mesh, int partLayers ) : FastWindingNumber( mesh ), partLayers_( partLayers ) {}

    Expected<void> calcFromGridByParts( GridByPartsFunc, const Vector3i&, const AffineXf3f&, float, int, const ProgressCallback& ) override
    {
        return unexpected( "not implemented" );
    }
    Expected<void> calcFromGridWithDistancesByParts( GridByPartsFunc, const Vector3i&, const AffineXf3f&, const DistanceToMeshOptions&, int, const ProgressCallback& ) override
    {
        return unexpected( "not implemented" );
    }
    Expected<void> calcFromGridWithDistancesByIsoParts( AddIsoPartFunc addPart, float iso, const Vector3f& voxelSize, const Vector3i& dims,
        const AffineXf3f& gridToMeshXf, const DistanceToMeshOptions& options, const ProgressCallback& cb ) override
    {
        VoxelScalars dists;
        if ( auto res = calcFromGridWithDistances( dists, dims, gridToMeshXf, options, cb ); !res )
            return res;
        const VolumeIndexer indexer( dims );
        numParts = 0;
        for ( int z = 0; z + 1 < dims.z; z += partLayers_ - 1 )
        {
            SimpleVolume part;
            part.dims = Vector3i( dims.x, dims.y, std::min( partLayers_, dims.z - z ) );
            part.voxelSize = voxelSize;
            const auto first = begin( dists ) + z * indexer.sizeXY();
            part.data.resize( part.dims.z * indexer.sizeXY() );
            std::copy( first, first + part.data.size(), begin( part.data ) );
            if ( auto res = addPart( toIsoPart( part, iso ) ); !res )
                return res;
            ++numParts;
        }
        return {};
    }

    int numParts = 0;

private:
    int partLayers_ = 0;
};

} // anonymous namespace

TEST( MRMesh, volumeToMeshByParts )
{
    const Vector3i dimensions { 101, 101, 101 };
    constexpr float radius = 50.f;
    constexpr Vector3f center { 50.f, 50.f, 50.f };

    constexpr float voxelSize = 0.01f;

    VolumePartBuilder<VdbVolume> vdbBuilder = [&] ( int begin, int end, std::optional<Vector3i>& )
    {
        auto grid = MakeFloatGrid( openvdb::FloatGrid::create() );
        grid->setGridClass( openvdb::GRID_LEVEL_SET );

        auto accessor = grid->getAccessor();
        for ( auto z = 0; z < dimensions.z; ++z )
        {
            for ( auto y = 0; y < dimensions.y; ++y )
            {
                for ( auto x = begin; x < end; ++x )
                {
                    const Vector3f pos( (float)x, (float)y, (float)z );
                    const auto dist = ( center - pos ).length();
                    accessor.setValue( { x, y, z }, dist - radius );
                }
            }
        }

        return VdbVolume {
            {
                .data = std::move( grid ),
                .dims = { end - begin, dimensions.y, dimensions.z },
                .voxelSize = Vector3f::diagonal( voxelSize )
            },
            {
                -radius, //min
                +radius  //max
            }
        };
    };

    VolumePartBuilder<SimpleVolumeMinMax> simpleBuilder = [&] ( int begin, int end, std::optional<Vector3i>& offset )
    {
        SimpleVolumeMinMax result {
            {
                .dims = { end - begin, dimensions.y, dimensions.z },
                .voxelSize = Vector3f::diagonal( voxelSize )
            },
            {
                -radius, //min
                +radius  //max
            }
        };

        VolumeIndexer indexer( result.dims );
        result.data.resize( indexer.size() );

        ParallelFor( 0, dimensions.z, [&] ( size_t z )
        {
            for ( auto y = 0; y < dimensions.y; ++y )
            {
                for ( auto x = begin; x < end; ++x )
                {
                    const Vector3f pos( (float)x, (float)y, (float)z );
                    const auto dist = ( center - pos ).length();
                    result.data[indexer.toVoxelId( { x - begin, y, (int)z } )] = dist - radius;
                }
            }
        } );

        offset = { begin, 0, 0 };

        return result;
    };

    VolumePartBuilder<FunctionVolume> functionBuilder = [&] ( int begin, int end, std::optional<Vector3i>& offset )
    {
        FunctionVolume result {
            .dims = { end - begin, dimensions.y, dimensions.z },
            .voxelSize = Vector3f::diagonal( voxelSize )
        };

        result.data = [radius = radius, offsetCenter = center - Vector3f( (float)begin, 0.f, 0.f )] ( const Vector3i& pos )
        {
            const auto dist = ( offsetCenter - Vector3f( pos ) ).length();
            return dist - radius;
        };

        offset = { begin, 0, 0 };

        return result;
    };

    constexpr size_t memoryUsage = 2 * ( 1 << 20 ); // 2 MiB

    auto vdbMesh = volumeToMeshByParts( vdbBuilder, dimensions, Vector3f::diagonal( voxelSize ), {
        .maxVolumePartMemoryUsage = memoryUsage,
    } );
    EXPECT_TRUE( vdbMesh.has_value() );

    auto simpleMesh = volumeToMeshByParts( simpleBuilder, dimensions, Vector3f::diagonal( voxelSize ), {
        .maxVolumePartMemoryUsage = memoryUsage,
    } );
    EXPECT_TRUE( simpleMesh.has_value() );

    auto functionMesh = volumeToMeshByParts( functionBuilder, dimensions, Vector3f::diagonal( voxelSize ), {
        .maxVolumePartMemoryUsage = memoryUsage,
    } );
    EXPECT_TRUE( functionMesh.has_value() );

    constexpr auto r = radius * voxelSize;
    constexpr auto expectedVolume = 4.f * PI_F * r * r * r / 3.f;
    EXPECT_NEAR( expectedVolume, vdbMesh->volume(), 0.001f );
    EXPECT_NEAR( expectedVolume, simpleMesh->volume(), 0.001f );
    EXPECT_NEAR( expectedVolume, functionMesh->volume(), 0.001f );

    MarchingCubesByParts mc( dimensions, { .iso = 0.f, .lessInside = true } );
    constexpr int zLayersInPart = 2;
    SimpleVolume part
    {
        .dims = { dimensions.x, dimensions.y, zLayersInPart },
        .voxelSize = Vector3f::diagonal( voxelSize )
    };
    part.data.resize( zLayersInPart * size_t( dimensions.x ) * dimensions.y );
    for ( int iz = 0; iz + zLayersInPart <= dimensions.z; ++iz )
    {
        ParallelFor( 0, zLayersInPart, [&]( int l )
        {
            VoxelId i( l * size_t( dimensions.x ) * dimensions.y );
            for ( auto y = 0; y < dimensions.y; ++y )
            {
                for ( auto x = 0; x < dimensions.x; ++x, ++i )
                {
                    const Vector3f pos( (float)x, (float)y, (float)( iz + l ) );
                    const auto dist = ( center - pos ).length();
                    part.data[i] = dist - radius;
                }
            }
        } );
        auto e = mc.addPart( part );
        EXPECT_TRUE( e.has_value() );
    }
    Mesh mesh = Mesh::fromTriMesh( *mc.finalize() );
    EXPECT_NEAR( expectedVolume, mesh.volume(), 0.001f );
}

// a part reduced to the data necessary for Marching Cubes must give the same mesh as the original part;
// the mesh must not depend on the split on parts and blocks
TEST( MRMesh, MarchingCubesIsoParts )
{
    constexpr float iso = 0.2f;
    // wavy surface crossing the layers common for two parts, with a hole of invalid voxels
    const Vector3i dims{ 35, 30, 25 };
    struct Result
    {
        TriMesh mesh;
        Vector<VoxelId, FaceId> voxelPerFace;
        AffineXf3f gridToMeshXf;
    };
    const auto run = [&] ( int partLayers, int layersPerBlock, bool reduced )
    {
        Result res;
        MarchingCubesByParts mesher( dims, {
            .origin = Vector3f( 1, 2, 3 ),
            .iso = iso,
            .outVoxelPerFaceMap = &res.voxelPerFace,
            .outGridToMeshXf = &res.gridToMeshXf
        }, layersPerBlock );
        SimpleVolume part{ .dims = { dims.x, dims.y, partLayers }, .voxelSize = Vector3f::diagonal( 0.5f ) };
        const VolumeIndexer indexer( part.dims );
        part.data.resize( indexer.size() );
        while ( mesher.nextZ() + 1 < dims.z )
        {
            for ( auto v = 0_vox; v < part.data.size(); ++v )
            {
                const auto p = Vector3f( indexer.toPos( v ) + Vector3i( 0, 0, mesher.nextZ() ) );
                part.data[v] = ( p - Vector3f( 10, 10, 10 ) ).length() < 5 ? cQuietNan : std::sin( 0.5f * p.x ) + std::sin( 0.4f * p.y ) + std::sin( 0.3f * p.z );
            }
            const auto added = reduced ? mesher.addIsoPart( toIsoPart( part, iso ) ) : mesher.addPart( part );
            EXPECT_TRUE( added.has_value() );
            if ( !added )
                return res;
        }
        auto mesh = mesher.finalize();
        EXPECT_TRUE( mesh.has_value() );
        if ( mesh )
            res.mesh = std::move( *mesh );
        return res;
    };

    const auto original = run( dims.z, dims.z, false ); // one part, one block
    EXPECT_GT( original.mesh.tris.size(), 0 );
    for ( int partLayers : { 2, 9, dims.z } )
    {
        for ( int layersPerBlock : { 0, 5 } ) // several parts in one block, and parts starting inside a block
        {
            for ( bool reduced : { false, true } )
            {
                const auto res = run( partLayers, layersPerBlock, reduced );
                EXPECT_EQ( original.gridToMeshXf, res.gridToMeshXf );
                EXPECT_EQ( original.mesh.tris, res.mesh.tris );
                EXPECT_EQ( original.voxelPerFace, res.voxelPerFace );
                ASSERT_EQ( original.mesh.points.size(), res.mesh.points.size() );
                for ( auto v = 0_v; v < original.mesh.points.size(); ++v )
                    EXPECT_NEAR( distance( original.mesh.points[v], res.mesh.points[v] ), 0.f, 1e-5f );
            }
        }
    }
}

// if two parts disagree about the side of a voxel in their common layer, the cubes without necessary points are skipped
TEST( MRMesh, MarchingCubesByPartsDifferentCommonLayer )
{
    const Vector3i dims{ 6, 6, 5 };
    for ( bool reduced : { false, true } )
    {
        MarchingCubesByParts mesher( dims, { .iso = 0.f } );
        SimpleVolume part{ .dims = { dims.x, dims.y, 3 }, .voxelSize = Vector3f::diagonal( 1.f ) };
        const VolumeIndexer indexer( part.dims );
        part.data.resize( indexer.size() );
        while ( mesher.nextZ() + 1 < dims.z )
        {
            // the surface is between layers 2 and 3
            for ( auto v = 0_vox; v < part.data.size(); ++v )
                part.data[v] = float( indexer.toPos( v ).z + mesher.nextZ() ) - 2.5f;
            // only the second part has one voxel of layer 2 on the other side of the surface
            if ( mesher.nextZ() == 2 )
                part.data[indexer.toVoxelId( { 3, 3, 0 } )] = 0.5f;
            const auto added = reduced ? mesher.addIsoPart( toIsoPart( part, 0.f ) ) : mesher.addPart( part );
            ASSERT_TRUE( added.has_value() );
        }
        const auto mesh = mesher.finalize();
        ASSERT_TRUE( mesh.has_value() );
        EXPECT_EQ( mesh->tris.size(), size_t( 54 ) ); // without the cubes below that voxel
    }
}

// the progress always moves forward, and canceling at any moment returns an error
TEST( MRMesh, MarchingCubesByPartsCallback )
{
    SimpleVolume part{ .dims = { 20, 20, 9 }, .voxelSize = Vector3f::diagonal( 1.f ) };
    const VolumeIndexer indexer( part.dims );
    part.data.resize( indexer.size() );
    for ( auto v = 0_vox; v < part.data.size(); ++v )
    {
        const auto pos = indexer.toPos( v );
        part.data[v] = std::sin( 0.5f * pos.x ) + std::sin( 0.4f * pos.y ); // the same in all layers, so the parts match
    }

    for ( int partLayers : { 9, 2 } )
    {
        part.dims.z = partLayers;
        bool finished = false;
        for ( int cancelCall = 1; !finished; ++cancelCall )
        {
            int calls = 0;
            float lastProgress = 0;
            MarchingCubesByParts mesher( { 20, 20, 25 }, { .cb = [&] ( float progress )
            {
                EXPECT_GT( progress, lastProgress );
                lastProgress = progress;
                return ++calls != cancelCall;
            } } );
            Expected<void> added;
            while ( added && mesher.nextZ() < 24 )
                added = mesher.addPart( part );
            finished = added && mesher.finalize().has_value();
            ASSERT_EQ( finished, calls < cancelCall );
        }
    }
}

// Smooth offset with the distances received by parts from params.fwn
TEST( MRMesh, OffsetByIsoParts )
{
    const auto sphere = makeUVSphere( 1, 32, 32 );
    auto openSphere = sphere;
    FaceBitSet toDelete( sphere.topology.faceSize() );
    for ( auto f : sphere.topology.getValidFaces() )
        if ( sphere.triCenter( f ).x > 0.7f )
            toDelete.set( f );
    openSphere.deleteFaces( toDelete );

    const auto test = [] ( const Mesh& mesh, float offset, float threshold, double relVolumeError )
    {
        OffsetParameters params;
        params.voxelSize = 0.07f;
        params.signDetectionMode = SignDetectionMode::HoleWindingRule;
        params.windingNumberThreshold = threshold;
        const auto expected = offsetMesh( mesh, offset, params );
        ASSERT_TRUE( expected.has_value() );

        const auto whole = std::make_shared<FastWindingNumberByIsoParts>( mesh, 1000 );
        params.fwn = whole;
        const auto wholeRes = offsetMesh( mesh, offset, params );
        ASSERT_TRUE( wholeRes.has_value() );
        EXPECT_EQ( whole->numParts, 1 );
        EXPECT_TRUE( wholeRes->topology.isClosed() );
        EXPECT_NEAR( wholeRes->volume(), expected->volume(), relVolumeError * expected->volume() );

        for ( int partLayers : { 2, 15 } )
        {
            const auto byParts = std::make_shared<FastWindingNumberByIsoParts>( mesh, partLayers );
            params.fwn = byParts;
            const auto res = offsetMesh( mesh, offset, params );
            ASSERT_TRUE( res.has_value() );
            EXPECT_GT( byParts->numParts, 1 );
            EXPECT_TRUE( res->points == wholeRes->points );
            EXPECT_TRUE( res->topology == wholeRes->topology );
        }
    };
    for ( float offset : { 0.0f, 0.3f, -0.3f } )
    {
        test( sphere, offset, 0.5f, 1e-3 );
        test( openSphere, offset, 0.5f, 1e-3 );
    }
    // the winding number is positive in some voxels on the border of the volume, where the surface is cut;
    // the location of the cut differs by less than a voxel, because the parts have no distances there
    test( openSphere, 0.3f, 0.0f, 0.05 );
}

} //namespace MR

#endif //!MESHLIB_NO_VOXELS
