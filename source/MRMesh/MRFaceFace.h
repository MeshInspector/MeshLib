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

template <>
struct std::hash<MR::FaceFace>
{
    size_t operator()( const MR::FaceFace& ff ) const noexcept
    {
        return 17 * size_t( ff.aFace ) + 23 * size_t( ff.bFace );
    }
};
