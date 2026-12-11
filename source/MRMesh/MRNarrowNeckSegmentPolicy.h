#pragma once

#include "MRSimpleSegmentPolicy.h"

namespace MR
{

/// policy for MeshSegmenter with the same preferences as in SimpleSegmentPolicy, which additionally
/// prohibits merging of two segments over a narrow neck: a short common boundary, when both segments are large by area compared to the square of the neck length;
/// it keeps the parts weakly attached to the main surface (e.g. scanning artifacts) as separate segments
struct NarrowNeckSegmentPolicy
{
    const Mesh& mesh;
    const EdgeMetric& curvMetric;

    /// two segments are not merged if their common boundary (neck) is shorter than this value,
    /// and the area of each of them is larger than minAreaFactor * sqr( neck length )
    double maxNeckLength = 0;

    /// two segments are not merged over a narrow neck only if the area of each of them is larger than this factor multiplied by the square of the neck length
    double minAreaFactor = 0;

    using SegmentData = SimpleSegmentData;
    using SegmentBdData = SimpleSegmentBdData;

    SegmentData segmentFromTri( FaceId f ) const { return SimpleSegmentPolicy{ mesh, curvMetric }.segmentFromTri( f ); }
    SegmentBdData bdFromEdge( UndirectedEdgeId ue ) const { return SimpleSegmentPolicy{ mesh, curvMetric }.bdFromEdge( ue ); }

    double mergePenalty( const SegmentData& a, const SegmentData& b, const SegmentBdData& bd ) const
    {
        if ( bd.length < maxNeckLength && std::min( a.area, b.area ) > minAreaFactor * sqr( bd.length ) )
            return prohibitMergePenalty;
        return SimpleSegmentPolicy::mergePenalty( a, b, bd );
    }
};

} //namespace MR
