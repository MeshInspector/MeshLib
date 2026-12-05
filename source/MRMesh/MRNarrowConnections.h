#pragma once

#include "MRMeshFwd.h"
#include "MRProgressCallback.h"
#include "MRExpected.h"

namespace MR
{

struct NarrowConnectionsSettings
{
    /// the neighborhood of a vertex v is the region of all triangles incident to the vertices within this edge-path distance from v
    float radius = 0.5f;

    /// if false, only narrow parts surrounded by the mesh surface are found (e.g. thin handles and tunnels);
    /// if true, narrow parts between mesh holes are found as well (e.g. a thin strip of an open mesh or a bridge between two holes)
    bool findBetweenHoles = false;

    /// a boundary of a neighborhood is counted only if the area of triangles behind it (outside the neighborhood)
    /// is larger than this factor multiplied by radius squared, so small pockets and holes don't make several boundaries
    float minAreaBehindFactor = 1.0f;
};

/// returns the triangles of narrow mesh parts connecting larger parts of the mesh:
/// the triangles belonging to at least one vertex neighborhood having more than one boundary with enough area behind it
[[nodiscard]] MRMESH_API Expected<FaceBitSet> findNarrowConnections( const Mesh& mesh, const NarrowConnectionsSettings& settings = {}, const ProgressCallback& cb = {} );

} // namespace MR
