#pragma once

#include "MRMeshFwd.h"
#include "MRExpected.h"

namespace MR
{

/// replaces the flat ends of `body`, its faces at the lowest or highest Z, with outward cones `height` high;
/// apply it to a body before sweepConvexBody, so that the moves at one height unite quickly and reliably
MRMESH_API void sharpenFlatEnds( Mesh& body, float height );

/// parameters of sweepConvexBody
struct SweepConvexBodyParams
{
    /// trajectory points closer than this to a straight run are treated as lying on it; also the max deviation of the degeneracy fix
    float tolerance = 1e-5f;

    /// to report progress and cancel
    ProgressCallback cb;
};

/// computes the volume swept by `body` moving without rotation along `trajectory`;
/// `body` must be closed, convex and free of repeated points; if the union of the moves fails, it falls back to a several times slower self-boolean
[[nodiscard]] MRMESH_API Expected<Mesh> sweepConvexBody( const Mesh& body, const Contours3f& trajectory,
    const SweepConvexBodyParams& params = {} );

} //namespace MR
