#pragma once

#include "MRMeshFwd.h"
#include "MRBitSet.h"

namespace MR
{

/// returns the region located to the left from the given edges;
/// if the contour(s) are not separating and there is a tunnel connecting left and right side of the contour(s),
/// then all faces from contour's connected components are returned;
/// please use \ref fillContourLeftByGraphCut for not-separating contours instead
MRMESH_API FaceBitSet fillContourLeft( const MeshTopology & topology, const EdgePath & contour );
MRMESH_API FaceBitSet fillContourLeft( const MeshTopology & topology, const std::vector<EdgePath> & contours );

/// the faces to the left from contour(s), filled until their area exceeded the limit
struct ContourLeftFill
{
    /// all faces to the left from the contour(s) if !exceeded, otherwise a part of them (possibly all)
    FaceBitSet region;

    /// total area of the faces in region
    double area = 0;

    /// the filling was stopped because the area of filled faces became larger than the limit
    bool exceeded = false;
};

/// same as \ref fillContourLeft, but stops filling as soon as the area of filled faces exceeds \p maxArea;
/// the faces from \p ignoredFaces are never filled, and the filling does not pass through them
[[nodiscard]] MRMESH_API ContourLeftFill fillContourLeftUpToArea( const Mesh & mesh, const EdgePath & contour, double maxArea,
    const FaceBitSet * ignoredFaces = nullptr );
[[nodiscard]] MRMESH_API ContourLeftFill fillContourLeftUpToArea( const Mesh & mesh, const std::vector<EdgePath> & contours, double maxArea,
    const FaceBitSet * ignoredFaces = nullptr );

} //namespace MR
