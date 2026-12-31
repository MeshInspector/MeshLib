#include "MRPointsToDistanceVolume.h"
#include "MRVoxelBlockStates.hpp"
#include "MRVoxelsVolume.h"
#include "MRMesh/MRVolumeIndexer.h"
#include "MRMesh/MRParallelFor.h"
#include "MRMesh/MRBitSetParallelFor.h"
#include "MRMesh/MRPointCloud.h"
#include "MRMesh/MRPointsInBall.h"
#include "MRMesh/MRColor.h"
#include "MRMesh/MRTimer.h"
#include <limits>
#include "MRMesh/MRIsNaN.h"

namespace MR
{

FunctionVolume pointsToDistanceFunctionVolume( const PointCloud & cloud, const PointsToDistanceVolumeParams& params )
{
    assert( params.sigma > 0 );
    assert( params.minWeight > 0 );
    assert( params.ptNormals || cloud.hasNormals() );

    // the state is false if all voxels of the block are too far from the points to have a value
    auto blocks = std::make_shared<VoxelBlockStates<bool>>( *findVoxelBlockStates( params, true, [&] ( const Vector3f& center, float radius, bool& hasPoints )
    {
        hasPoints = false;
        findPointsInBall( cloud, { center, sqr( 3 * params.sigma + radius ) }, [&hasPoints] ( const PointsProjectionResult&, const Vector3f&, Ball3f& )
        {
            hasPoints = true;
            return Processing::Stop;
        } );
        return !hasPoints;
    }, {} ) ); // cannot fail without callback

    return FunctionVolume
    {
        .data = [&cloud, params, inv2SgSq = -params.invSigmaModifier / sqr( params.sigma ), ballRadiusSq = sqr( 3 * params.sigma ),
            blocks = std::move( blocks ), indexer = VolumeIndexer( params.dimensions ),
            &normals = params.ptNormals ? *params.ptNormals : cloud.normals] ( const Vector3i& pos ) -> float
        {
            if ( indexer.isInDims( pos ) && !blocks->get( pos ) )
                return cQuietNan;

            auto coord = Vector3f( pos ) + Vector3f::diagonal( 0.5f );
            auto voxelCenter = params.origin + mult( params.voxelSize, coord );

            float sumDist = 0;
            float sumWeight = 0;
            findPointsInBall( cloud, { voxelCenter, ballRadiusSq }, [&]( const PointsProjectionResult & found, const Vector3f & p, Ball3f & )
            {
                const auto w = std::exp( found.distSq * inv2SgSq );
                sumWeight += w;
                auto dt = dot( normals[found.vId], voxelCenter - p );
                if ( !params.sqrtAngleWeight )
                    sumDist += dt * w;
                else
                    sumDist += std::copysign( std::sqrt( std::abs( dt ) ), dt ) * w;
                return Processing::Continue;
            } );

            return sumWeight >= params.minWeight ? sumDist / sumWeight : cQuietNan;
        },
        .dims = params.dimensions,
        .voxelSize = params.voxelSize
    };
}

Expected<SimpleVolume> pointsToDistanceVolume( const PointCloud & cloud, const PointsToDistanceVolumeParams& params )
{
    MR_TIMER;
    return functionVolumeToSimpleVolume( pointsToDistanceFunctionVolume( cloud, params ), params.cb );
}

bool ComputePointsToDistanceVolume::canCompute( const PointCloud&, const PointsToDistanceVolumeParams& ) const
{
    return true;
}

Expected<SimpleVolumeMinMax> ComputePointsToDistanceVolume::compute( const PointCloud& cloud, const PointsToDistanceVolumeParams& params ) const
{
    MR_TIMER;
    return functionVolumeToSimpleVolume( pointsToDistanceFunctionVolume( cloud, params ), params.cb );
}

FunctionVolume ComputePointsToDistanceVolume::computeFunctionVolume( const PointCloud& cloud, const PointsToDistanceVolumeParams& params ) const
{
    return pointsToDistanceFunctionVolume( cloud, params );
}

Expected<VertColors> calcAvgColors( const PointCloud & cloud, const VertColors & colors,
    const VertCoords & tgtPoints, const VertBitSet & tgtVerts, float sigma, const ProgressCallback & cb )
{
    MR_TIMER;
    assert( sigma > 0 );

    VertColors res;
    res.resizeNoInit( tgtPoints.size() );

    const auto inv2SgSq = -0.5f / sqr( sigma );
    const auto ballRadiusSq = sqr( 3 * sigma );
    if ( !BitSetParallelFor( tgtVerts, [&]( VertId tv )
    {
        const auto pos = tgtPoints[tv];

        Vector4f sumColors;
        float sumWeight = 0;
        findPointsInBall( cloud, { pos, ballRadiusSq }, [&]( const PointsProjectionResult & found, const Vector3f &, Ball3f & )
        {
            const auto w = std::exp( found.distSq * inv2SgSq );
            sumWeight += w;
            sumColors += Vector4f( colors[found.vId] ) * w;
            return Processing::Continue;
        } );
        if ( sumWeight > 0 )
            res[tv] = Color( sumColors / sumWeight );
    }, cb ) )
        return unexpectedOperationCanceled();

    return res;
}

} //namespace MR
