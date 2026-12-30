#pragma once

#include "MRId.h"
#include "MRPch/MRBindingMacros.h"
#include <cassert>
#include <functional>
#include <cstdint>
#include <utility>
#include <vector>

namespace MR
{

namespace MeshBuilder
{

struct VertDuplication
{
    VertId srcVert; ///< original vertex before duplication
    VertId dupVert; ///< new vertex after duplication
};

/// if attributes have a value for each of numSrcVerts vertices before duplication, then resizes them to numVerts
/// and copies the values of source vertices to their duplicates; otherwise (e.g. empty attributes) leaves them unchanged
template <typename V>
void copyAttributesToDuplicates( V & attributes, const std::vector<VertDuplication> & dups, size_t numSrcVerts, size_t numVerts )
{
    if ( dups.empty() || attributes.size() != numSrcVerts )
        return;
    attributes.resize( numVerts );
    for ( const auto & [src, dup] : dups )
        attributes[dup] = attributes[src];
}

/// decides which of the two continuation triangles is better during a walk around a non-manifold vertex;
/// all 5 arguments are original vertices (before duplication), and one of e0, e1 is the central vertex:
/// e0, e1 - the vertices of the shared edge between the reference triangle and both continuation candidates,
/// oriented so that the reference triangle has the vertices (e0, e1, vRef) up to rotation,
/// while the candidate triangles have the vertices (e1, e0, vCand) and (e1, e0, vBest) up to rotation;
/// vRef - the remaining vertex of the reference triangle,
/// vCand - the remaining vertex of the candidate triangle,
/// vBest - the remaining vertex of the currently best continuation triangle;
/// returns true if the candidate triangle shall replace the currently best continuation triangle
using BetterDupContinuation = std::function<bool( VertId e0, VertId e1, VertId vRef, VertId vCand, VertId vBest )>;

/// resolve non-manifold vertices by creating duplicate vertices in the triangulation (which is modified)
/// `lastValidVert` is needed if `region` or `t` does not contain full mesh, then first duplicated vertex will have `lastValidVert+1` index
/// `dups` (if given) contents will be ignored and overridden; it receives the duplications in creation order with consecutive dupVert ids starting from `lastValidVert+1`
/// `betterCont` (if given) selects the best triangle among several possible path continuations
/// `vertRegion` (if given) limits the vertices to duplicate; it is needed if `region` has only a part of the triangles of some vertices, which can look non-manifold then
/// return number of duplicated vertices
MRMESH_API size_t duplicateNonManifoldVertices( Triangulation & t, FaceBitSet * region = nullptr,
    std::vector<VertDuplication>* dups = nullptr, VertId lastValidVert = {}, const BetterDupContinuation & betterCont = {}, const VertBitSet * vertRegion = nullptr );

/// classification of the triangles around one vertex, packed in 32 bits;
/// it stores 1-bit flag (hasRepeatedVerts) and either 31-bit numRepeatedVerts (if the flag is on),
/// or 16-bit numOpenChains and 15-bit numClosedChains (if the flag is off)
struct VertInfo
{
    /// true if some neighbor vertex is present in more than one triangle-pair around the vertex
    [[nodiscard]] bool hasRepeatedVerts() const { return ( data_ & 1 ) != 0; }

    /// the total number of neighbor vertex repetitions; 0 if !hasRepeatedVerts()
    [[nodiscard]] std::uint32_t numRepeatedVerts() const { return hasRepeatedVerts() ? ( data_ >> 1 ) & maxNumRepeatedVerts : 0; }

    /// the maximum number of a neighbor vertex repetitions; 0 if !hasRepeatedVerts()
    [[nodiscard]] std::uint32_t maxVertRepetitions() const { return hasRepeatedVerts() ? data_ >> 17 : 0; }

    /// the number of open chains of connected triangles around the vertex; 0 if hasRepeatedVerts()
    [[nodiscard]] std::uint32_t numOpenChains() const { return hasRepeatedVerts() ? 0 : ( data_ >> 1 ) & maxNumOpenChains; }

    /// the number of closed chains (rings) of connected triangles around the vertex; 0 if hasRepeatedVerts()
    [[nodiscard]] std::uint32_t numClosedChains() const { return hasRepeatedVerts() ? 0 : data_ >> 17; }

    /// the total number of open and closed chains of connected triangles around the vertex; 0 if hasRepeatedVerts()
    [[nodiscard]] std::uint32_t numChains() const { return numOpenChains() + numClosedChains(); }

    /// true if the triangles around the vertex do not form a configuration MeshBuilder accepts as is
    /// (a single chain or ring, no triangles at all, or two open chains), so the vertex must be duplicated
    [[nodiscard]] bool duplicationNeeded() const
    {
        return hasRepeatedVerts() ||
            !( numOpenChains() + numClosedChains() <= 1
            || ( numOpenChains() == 2 && numClosedChains() == 0 ) );
    }

    /// tests for the case when every triangle around central vertex is present twice,
    /// if the chains are closed, the copy triangles have always same or always opposite orientation,
    /// if the chains are open, the copy triangles have always same orientation,
    /// so every neighbour vertex is repeated
    [[nodiscard]] bool areTwinChains( std::uint32_t numTris ) const
    {
        return maxVertRepetitions() == 1 && numTris == numRepeatedVerts();
    }

    void setNumChains( std::uint32_t openChains, std::uint32_t closedChains )
    {
        data_ = ( std::min( openChains, maxNumOpenChains ) << 1 ) +
                ( std::min( closedChains, maxNumClosedChains ) << 17 );
    }

    void setNumRepeatedVerts( std::uint32_t repeatedVerts, std::uint32_t maxVertRepetitions )
    {
        assert( repeatedVerts >= 1 );
        assert( maxVertRepetitions >= 1 );
        assert( repeatedVerts >= maxVertRepetitions );
        repeatedVerts = std::min( repeatedVerts, maxNumRepeatedVerts );
        maxVertRepetitions = std::min( maxVertRepetitions, maxMaxVertRepetitions );
        data_ = 1 + ( repeatedVerts << 1 ) + ( maxVertRepetitions << 17 );
    }

    /// maximal values storable in the counters
    static constexpr std::uint32_t maxNumOpenChains = ( 1u << 16 ) - 1;
    static constexpr std::uint32_t maxNumClosedChains = ( 1u << 15 ) - 1;
    static constexpr std::uint32_t maxNumRepeatedVerts = ( 1u << 16 ) - 1;
    static constexpr std::uint32_t maxMaxVertRepetitions = ( 1u << 15 ) - 1;

private:
    std::uint32_t data_ = 0;
};
static_assert( sizeof( VertInfo ) == 4 );

/// describes a vertex and one of triangles incident to it
struct VertTri
{
    VertId v;
    FaceId f;

    auto asPair() const { return std::make_pair( v, f ); }
    friend bool operator <( const VertTri& l, const VertTri& r ) { return l.asPair() < r.asPair(); }
};

/// computes VertInfo of one vertex given all its incident triangles in [begin, end), all referencing the same vertex;
/// allocates temporary hash maps on every call, so prefer batch processing over calling it per vertex of a large mesh
[[nodiscard]] MRMESH_API MR_BIND_IGNORE_PY VertInfo inspectVertNeighbourhood( const Triangulation & t, const VertTri * begin, const VertTri * end );

} //namespace MeshBuilder

} //namespace MR
