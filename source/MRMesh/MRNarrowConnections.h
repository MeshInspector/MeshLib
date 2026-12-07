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
    bool findBetweenHoles = true;

    /// a boundary of a neighborhood is counted only if the area of the triangles outside the neighborhood connected to it
    /// is larger than this factor multiplied by radius squared, so small pockets, arches and holes don't make several boundaries
    float minAreaBehindFactor = 1.0f;

    /// the neighborhoods are checked only around the vertices uniformly sampled
    /// with the Euclidean distance of this factor multiplied by radius between them;
    /// 0 means no sampling: the neighborhoods of all vertices are checked (much slower)
    /// with a factor larger than 1 the neighborhoods leave gaps, and a narrow part can be selected only in pieces
    float sampleDistanceFactor = 0.5f;
};

/// returns the triangles of narrow mesh parts connecting larger parts of the mesh:
/// the triangles of the vertex neighborhoods having more than one boundary with enough area behind it;
/// only the neighborhoods of the vertices uniformly sampled with the Euclidean distance d = sampleDistanceFactor * radius
/// between them are checked: a larger factor makes the search faster, but the wider narrow parts can be missed,
/// and a narrow part may be missed if it lies within d from another part of the mesh (e.g. touching or not welded components)
[[nodiscard]] MRMESH_API Expected<FaceBitSet> findNarrowConnections( const Mesh& mesh, const NarrowConnectionsSettings& settings = {}, const ProgressCallback& cb = {} );

} // namespace MR
