#pragma once

#include "MRMeshFwd.h"
#include "MRExpected.h"

namespace MR
{

/// parameters of sweepConvexBody
struct SweepConvexBodyParams
{
    /// trajectory points closer than this to a straight run are treated as lying on it; also the max deviation of the degeneracy fix
    float tolerance = 1e-5f;

    /// to report progress and cancel
    ProgressCallback cb;
};

/// computes the volume swept by `body` moving without rotation along `trajectory`;
/// `body` must be closed, convex and free of repeated points; exactly coplanar overlapping faces of the moves,
/// like flat tool tops at one height, make the union fail and fall back to a several times slower self-boolean
[[nodiscard]] MRMESH_API Expected<Mesh> sweepConvexBody( const Mesh& body, const Contours3f& trajectory,
    const SweepConvexBodyParams& params = {} );

} //namespace MR
