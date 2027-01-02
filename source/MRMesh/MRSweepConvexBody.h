#pragma once

#include "MRMeshFwd.h"
#include "MRExpected.h"

namespace MR
{

/// replaces the flat ends of `body`, its faces at the lowest or highest Z up to rounding, with outward cones `height` high;
/// apply it to a body before sweepConvexBody, so that the moves at one height unite quickly and reliably
MRMESH_API void sharpenFlatEnds( Mesh& body, float height );

/// parameters of sweepConvexBody
struct SweepConvexBodyParams
{
    /// trajectory points closer than this to a straight run are treated as lying on it; also the max deviation of the degeneracy fix
    float tolerance = 1e-5f;

    /// for sweepTurningConvexBody: if positive, the turns are split into steps whose convex hulls go beyond the swept volume by at most this
    float maxTurnDeviation = 0;

    /// to report progress and cancel
    ProgressCallback cb;
};

/// computes the volume swept by `body` moving without rotation along `trajectory`;
/// `body` must be closed, convex and free of repeated points, and the contours of `trajectory` not empty;
/// if the union of the moves fails, it is repeated with forced cuts, which can leave self-intersections in the result
[[nodiscard]] MRMESH_API Expected<Mesh> sweepConvexBody( const Mesh& body, const Contours3f& trajectory,
    const SweepConvexBodyParams& params = {} );

/// computes the volume swept by `body` moving along `trajectory` and turning, for 5-axis milling: at every trajectory point the shortest rotation turns `bodyAxis` to its normal in `trajectoryNormals`;
/// the result is the union of the convex hulls of the body at both ends of every move, exact for the moves without turning; for a turn by a radians or a step of it (see SweepConvexBodyParams::maxTurnDeviation)
/// it goes beyond the swept volume by up to r * a / 2 and misses up to r * (1 - cos(a / 2)) of it, r being the farthest distance of the body from its origin;
/// the contours of `trajectoryNormals` must have the sizes of the ones of `trajectory`; the requirements and the fallback are the same as in sweepConvexBody
[[nodiscard]] MRMESH_API Expected<Mesh> sweepTurningConvexBody( const Mesh& body, const Vector3f& bodyAxis, const Contours3f& trajectory,
    const Contours3f& trajectoryNormals, const SweepConvexBodyParams& params = {} );

} //namespace MR
