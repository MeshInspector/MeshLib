#include "MRMeshTinyDegeneracies.h"
#include "MRMesh.h"
#include "MRMeshDecimate.h"
#include "MRBitSetParallelFor.h"
#include "MRConstants.h"
#include "MRMapEdge.h"
#include "MRRingIterator.h"
#include "MRTimer.h"
#include <algorithm>
#include <cassert>
#include <cfloat>
#include <utility>
#include <vector>

namespace MR
{

TinyDegeneraciesResult eliminateTinyDegeneracies( Mesh& mesh, const TinyDegeneraciesSettings& settings )
{
    MR_TIMER;
    TinyDegeneraciesResult res;
    const bool collapse = settings.maxEdgeLen >= 0;
    const bool flip = settings.maxNeedleHeight >= 0;
    if ( !collapse && !flip )
        return res;

    const auto& topology = mesh.topology;
    const float maxLen = std::max( settings.maxEdgeLen, settings.maxNeedleHeight );
    const float maxHeightSq = sqr( settings.maxNeedleHeight );
    const auto mayCollapse = [&, maxEdgeLenSq = sqr( settings.maxEdgeLen )] ( EdgeId e )
    {
        return collapse && mesh.edgeLengthSq( e ) <= maxEdgeLenSq;
    };

    // returns the longest edge of the left triangle of given edge
    const auto longestEdge = [&] ( EdgeId e )
    {
        auto longest = e;
        for ( auto x : leftRing( topology, e ) )
            if ( mesh.edgeLengthSq( x ) > mesh.edgeLengthSq( longest ) )
                longest = x;
        return longest;
    };
    // whether the height of the left triangle on its longest edge is not more than maxNeedleHeight;
    // large aspect ratio is not enough: an obtuse triangle can have it and be rather wide
    const auto isNeedle = [&] ( EdgeId longest )
    {
        return mesh.leftDirDblArea( longest ).lengthSq() <= maxHeightSq * mesh.edgeLengthSq( longest );
    };
    // if the smaller triangle of given edge is a needle and the edge is its longest one, then returns the edge with the needle to the left,
    // otherwise returns invalid edge
    const auto withNeedleLeft = [&] ( EdgeId e )
    {
        if ( mesh.dblArea( topology.left( e ) ) > mesh.dblArea( topology.right( e ) ) )
            e = e.sym();
        return mesh.edgeLengthSq( longestEdge( e ) ) <= mesh.edgeLengthSq( e ) && isNeedle( e ) ? e : EdgeId{};
    };

    UndirectedEdgeBitSet badEdges( topology.undirectedEdgeSize() ); // the edges to collapse and the longest edges of needles
    // checks given edge and its left triangle
    const auto check = [&] ( EdgeId e )
    {
        if ( mayCollapse( e ) )
            badEdges.atomicTestSetQuick( e.undirected() );
        if ( !flip || !topology.left( e ) )
            return;
        if ( const auto longest = longestEdge( e ); isNeedle( longest ) )
            badEdges.atomicTestSetQuick( longest.undirected() );
    };
    BitSetParallelFor( topology.getVertIds( settings.region ), [&] ( VertId v )
    {
        for ( auto e : orgRing( topology, v ) )
            check( e );
    } );
    if ( badEdges.none() )
        return res;

    // deleted or flipped edge, and the edge in its place or invalid; in the order of changes
    std::vector<std::pair<EdgeId, EdgeId>> edgeChanges;
    decimateMesh( mesh, {
        .strategy = DecimateStrategy::ShortestEdgeFirst,
        .maxCollapsibleEdgeLen = maxLen, // it limits the deviation of flips as well
        .maxTriangleAspectRatio = FLT_MAX,
        .criticalTriAspectRatio = maxLen > 0 ? 1e4f : FLT_MAX, // to flip the longest edges of needles whatever the dihedral angle is
        .preventNormalFlips = false, // no point moves, or too short edges to spoil a good triangle
        .collapsePosition = CollapsePosition::AnyEnd,
        .notFlippable = settings.notFlippable,
        .collapseNearNotFlippable = true,
        .edgesToCollapse = &badEdges,
        .maxAngleChange = flip ? PI_F / 3 : -1.0f,
        .preCollapse = [&] ( EdgeId e, const Vector3f& )
        {
            if ( !mayCollapse( e ) )
                return false; // maxCollapsibleEdgeLen is larger for the sake of flips
            res.vertMap[topology.dest( e )] = topology.org( e );
            return true;
        },
        .onEdgeDel = [&] ( EdgeId del, EdgeId rem ) { edgeChanges.emplace_back( del, rem ); },
        .canFlip = [&] ( UndirectedEdgeId ue )
        {
            // both triangles after the flip of a needle's edge are the parts of the other triangle;
            // otherwise they can be the parts of different original triangles
            return withNeedleLeft( ue ).valid();
        },
        .preFlip = [&] ( UndirectedEdgeId ue )
        {
            edgeChanges.emplace_back( ue, EdgeId{} );
            const auto e = withNeedleLeft( ue );
            assert( e ); // canFlip was called for the same state of the mesh
            const auto needle = topology.left( e ), other = topology.right( e );
            const auto it = res.faceMap.find( other );
            const auto source = it != res.faceMap.end() ? it->second : other;
            res.faceMap[needle] = source;
        }
    } );

    // in reverse order: if an edge takes the place of the deleted one, then only the later changes of that edge matter, and edgeMap has exactly them
    for ( auto it = edgeChanges.rbegin(); it != edgeChanges.rend(); ++it )
    {
        auto [e, inPlace] = *it;
        if ( inPlace && res.edgeMap.contains( inPlace.undirected() ) )
            inPlace = mapEdge( res.edgeMap, inPlace );
        res.edgeMap[e.undirected()] = inPlace && e.odd() ? inPlace.sym() : inPlace;
    }
    for ( auto& [_, v] : res.vertMap )
        for ( auto it = res.vertMap.find( v ); it != res.vertMap.end(); it = res.vertMap.find( v ) )
            v = it->second;
    return res;
}

} // namespace MR
