#pragma once

#include "MRMeshFwd.h"
#include "MRProgressCallback.h"
#include "MRExpected.h"

namespace MR
{

struct MultiBoundaryNeighborhoodsSettings
{
    /// the neighborhood of a vertex v is the region of all triangles incident to the vertices within this edge-path distance from v
    float radius = 0.5f;

    /// a triangle is returned only if it belongs to at least this number of neighborhoods with several boundaries
    int minNeighborhoods = 3;

    /// if false, every boundary loop of a neighborhood is counted, including the ones passing along mesh holes or surrounding them;
    /// if true, only the boundaries with not-neighborhood triangles are counted, so a neighborhood touching holes can have several boundary paths instead of loops
    bool ignoreHoleBoundaries = false;

    /// a boundary of a neighborhood is counted only if the area of triangles behind it (outside the neighborhood)
    /// is larger than this factor multiplied by radius squared, so small pockets and holes don't make several boundaries
    float minAreaBehindFactor = 1.0f;
};

/// returns the triangles belonging to at least settings.minNeighborhoods vertex neighborhoods having more than one boundary
/// with enough area behind it (e.g. wrapping around a thin handle or tunnel)
[[nodiscard]] MRMESH_API Expected<FaceBitSet> findMultiBoundaryNeighborhoods( const Mesh& mesh, const MultiBoundaryNeighborhoodsSettings& settings = {}, const ProgressCallback& cb = {} );

} // namespace MR
