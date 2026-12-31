#pragma once

#include "MRMeshFwd.h"
#include "MRBitSet.h"
#include "MRExpected.h"
#include "MRProgressCallback.h"

namespace MR
{

/// \defgroup ClosedMeshAnalysisGroup Closed Mesh Analysis
/// \brief finds the properties of a closed mesh important for the choice of \ref SignDetectionMode
/// \ingroup MeshAlgorithmGroup
/// \{

struct ClosedPartInfo
{
    int numComponents = 0;
    /// at least one component has negative volume: it is a cavity or an inside-out part;
    /// flat components, which can have small volume of any sign because of rounding errors, are not considered
    bool anyNegativeVolume = false;
};

/// computes the number of components and the signs of their volumes
/// \param mp must be closed, and its region must not include deleted faces
[[nodiscard]] MRMESH_API ClosedPartInfo getClosedPartInfo( const MeshPart& mp );

/// the location of the components of a closed mesh relative to each other
struct ComponentPlacement
{
    /// some triangles really cross each other, and not only touch or cross because of rounding errors
    bool crossing = false;

    /// some triangles are inside another part of the mesh, and not only touch it;
    /// if (crossing) is true, then this can be false even if some triangles are partially inside another part
    bool hidden = false;

    /// some checked triangles lie on the triangles of another part, or a component of zero size is inside another part;
    /// it is set only if this was found during the other checks
    bool touching = false;

    /// some triangles are oriented inside-out and do not bound a cavity
    bool insideOut = false;

    /// all triangles of the components that must be flipped to correct the mesh: more than half of component's area is inside-out
    /// (not counting the triangles in contact with the others),
    /// or its orientation cannot be found from the winding number because of the contacts with the others, and it has negative volume (so an exactly duplicated cavity is included too,
    /// because it cannot be distinguished from a cavity completely filled by an inside-out solid).
    /// If there is a component with positive volume, then the components crossing the others are not included here,
    /// because they can be channels or parts of a cavity
    FaceBitSet insideOutComponents;
};

/// what is known about the collisions of mesh triangles before the analysis
enum class SelfCollisions
{
    Possible, ///< nothing is known, or there are some collisions
    Absent    ///< the mesh has neither self-intersections nor touching triangles (see \ref hasSelfCollisionsOrTouches)
};

/// finds hidden and inside-out triangles and self-crossings of a closed mesh by computing the winding number on both sides of the triangles;
/// nearly degenerate and long narrow triangles are skipped where possible, because the winding number is imprecise near them.
/// The parts closer to each other than the tolerance are considered touching. The tolerance is about 1e-5 of mesh size plus 2e-6 of the distance
/// from the origin, so if a mesh is very far from the origin, a cavity with thinner walls can be wrongly included in insideOutComponents:
/// move such a mesh closer to the origin first, or pass SelfCollisions::Absent if there are no touching or crossing parts
/// \param selfCollisions with SelfCollisions::Absent the function works much faster, and finds cavities with thin walls correctly far from the origin
[[nodiscard]] MRMESH_API Expected<ComponentPlacement> findComponentPlacement( const Mesh& closedMesh,
    SelfCollisions selfCollisions = SelfCollisions::Possible, const ProgressCallback& progress = {} );

/// \}

} // namespace MR
