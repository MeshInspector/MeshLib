#pragma once

#include "MRMeshFwd.h"
#include "MRphmap.h"

namespace MR
{

/// \addtogroup MeshAlgorithmGroup
/// \{

/// parameters of \ref eliminateTinyDegeneracies
struct TinyDegeneraciesSettings
{
    /// the edges not longer than this value are collapsed in one of their ends where it keeps the mesh manifold;
    /// zero means that only the edges with both ends at the same point are collapsed, a negative value prohibits collapses
    float maxEdgeLen = 0;

    /// if a triangle has the height on its longest edge not larger than this value (a needle), then this edge is flipped, except for the flips
    /// making the mesh worse; the surface deviates within the same limit; a negative value prohibits flips;
    /// rarely a needle remains if it appears only after other changes, since its longest edge is not considered then
    float maxNeedleHeight = -1;

    /// if given (all vertices must be valid), then only the edges and the triangles having a vertex in the region are considered, which is much faster if the region is small
    const VertBitSet* region = nullptr;

    /// if given, then these edges are never flipped, but they can be collapsed or replaced during collapse of nearby edges,
    /// so it is updated during the operation
    UndirectedEdgeBitSet* notFlippable = nullptr;
};

/// the changes made by \ref eliminateTinyDegeneracies; the ids of not deleted elements do not change;
/// the maps do not mention deleted triangles, and the vertices deleted together with their whole tiny component, which can be checked in the topology
struct TinyDegeneraciesResult
{
    /// deleted vertex -> the vertex, in which it was merged; the latter can be deleted only together with its whole component
    VertHashMap vertMap;

    /// deleted or flipped edge -> the edge in its place, or invalid edge if there is none; see \ref mapEdge
    WholeEdgeHashMap edgeMap;

    /// a triangle changed by a flip -> the original triangle, which it is a part of now (within maxNeedleHeight), possibly itself;
    /// both triangles of each flipped edge are here; the key can be deleted by a later collapse
    FaceHashMap faceMap;

    /// true if the mesh was changed
    [[nodiscard]] bool changed() const { return !edgeMap.empty(); }
};

/// eliminates the degeneracies appearing when several vertices are (almost) in one point and are rounded: collapses too short edges and flips the longest edges
/// of needle triangles, which otherwise can be folded onto each other; the remaining vertices do not move;
/// both limits must be tiny compared with the size of ordinary triangles, e.g. a few last digits of float coordinates.
/// Unlike \ref fixMeshDegeneracies, it does not touch the edges between good triangles, and it is known where each changed element comes from
MRMESH_API TinyDegeneraciesResult eliminateTinyDegeneracies( Mesh& mesh, const TinyDegeneraciesSettings& settings = {} );

/// \}

} // namespace MR
