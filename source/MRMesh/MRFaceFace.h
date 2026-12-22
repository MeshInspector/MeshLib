#pragma once

#include "MRId.h"
#include <compare>

namespace MR
{

/// \addtogroup AABBTreeGroup
/// \{

/// a pair of faces
struct FaceFace
{
    FaceId aFace;
    FaceId bFace;
    FaceFace( FaceId a, FaceId b ) : aFace( a ), bFace( b ) {}
    FaceFace() {};
    friend auto operator<=>( const FaceFace& a, const FaceFace& b ) = default;
};

/// a pair of undirected edges
struct UndirectedEdgeUndirectedEdge
{
    UndirectedEdgeId aUndirEdge;
    UndirectedEdgeId bUndirEdge;
    UndirectedEdgeUndirectedEdge( UndirectedEdgeId a, UndirectedEdgeId b ) : aUndirEdge( a ), bUndirEdge( b ) {}
    UndirectedEdgeUndirectedEdge() {};
    friend auto operator<=>( const UndirectedEdgeUndirectedEdge& a, const UndirectedEdgeUndirectedEdge& b ) = default;
};

/// \}

} // namespace MR
