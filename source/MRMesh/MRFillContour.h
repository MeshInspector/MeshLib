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

/// same as \ref fillContourLeft, but stops filling as soon as the area of filled faces exceeds \p maxArea;
/// \param region receives the filled faces: all faces to the left from the contour(s) if the returned area is not larger than \p maxArea,
///               otherwise a part of them (possibly all); its previous content is discarded, but its memory is reused
/// \param ignoredFaces are never filled, and the filling does not pass through them
/// \return the total area of the faces in \p region
[[nodiscard]] MRMESH_API double fillContourLeftUpToArea( const Mesh & mesh, const EdgePath & contour, double maxArea,
    FaceBitSet & region, const FaceBitSet * ignoredFaces = nullptr );
[[nodiscard]] MRMESH_API double fillContourLeftUpToArea( const Mesh & mesh, const std::vector<EdgePath> & contours, double maxArea,
    FaceBitSet & region, const FaceBitSet * ignoredFaces = nullptr );

} //namespace MR
