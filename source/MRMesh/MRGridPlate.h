#pragma once
#include "MRMeshFwd.h"

namespace MR
{

/// creates a plate in XY-plane with numHoles.x * numHoles.y rectangular through holes,
/// separated from each other and surrounded by walls of given thickness;
/// the plate occupies [0, numHoles.x * (holeSize.x + wallThickness.x) + wallThickness.x] along X (same along Y) and [0, height] along Z
MRMESH_API Mesh makeGridPlate( const Vector2f& holeSize, const Vector2f& wallThickness, float height, const Vector2i& numHoles );

} //namespace MR
