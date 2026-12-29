#include "MRMeshTinyDegeneracies.h"
#include "MRMesh.h"
#include "MRMeshDecimate.h"
#include "MRBitSetParallelFor.h"
#include "MRBox.h"
#include "MRConstants.h"
#include "MRParallelFor.h"
#include "MRRingIterator.h"
#include "MRTimer.h"
#include <algorithm>
#include <cfloat>

namespace MR
{

float getTinyLength( const Box3f& box )
{
    if ( !box.valid() )
        return 0;
    float maxCoord = 0;
    for ( int i = 0; i < 3; ++i )
        maxCoord = std::max( { maxCoord, std::abs( box.min[i] ), std::abs( box.max[i] ) } );
    return 2 * FLT_EPSILON * maxCoord;
}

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
    // orients given edge to have its smaller triangle to the left
    const auto withSmallerLeft = [&] ( EdgeId e )
    {
        return mesh.dblArea( topology.left( e ) ) > mesh.dblArea( topology.right( e ) ) ? e.sym() : e;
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
    if ( settings.region )
    {
        BitSetParallelFor( *settings.region, [&] ( VertId v )
        {
            if ( !topology.hasVert( v ) )
                return;
            for ( auto e : orgRing( topology, v ) )
                check( e );
        } );
    }
    else
    {
        ParallelFor( 0_ue, UndirectedEdgeId( badEdges.size() ), [&] ( UndirectedEdgeId ue )
        {
            if ( topology.isLoneEdge( ue ) )
                return;
            check( EdgeId( ue ) );
            check( EdgeId( ue ).sym() );
        } );
    }
    if ( badEdges.none() )
        return res;

    UndirectedEdgeBitSet notFlippable; // a copy, since the decimation updates it after collapses
    if ( flip && settings.notFlippable )
        notFlippable = *settings.notFlippable;

    // the order of changes is important: if (rem) takes the place of (del), then only the later flips of (rem) move the edge from that place
    struct DeletedEdge
    {
        EdgeId del, rem;
        int time = 0;
    };
    int time = 0;
    HashMap<UndirectedEdgeId, DeletedEdge> deletedEdges; // deleted edge -> ( it, the edge in its place or invalid )
    HashMap<UndirectedEdgeId, int> flippedEdges; // edge -> the time of its last flip
    decimateMesh( mesh, {
        .strategy = DecimateStrategy::ShortestEdgeFirst,
        .maxCollapsibleEdgeLen = maxLen, // it limits the deviation of flips as well
        .maxTriangleAspectRatio = FLT_MAX,
        .criticalTriAspectRatio = maxLen > 0 ? 1e4f : FLT_MAX, // to flip the longest edges of needles, and to collapse tiny edges near them
        .preventNormalFlips = false, // no point moves, or too short edges to spoil a good triangle
        .optimizeVertexPos = false,
        .selectBetterEnd = false,
        .notFlippable = notFlippable.empty() ? nullptr : &notFlippable,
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
        .onEdgeDel = [&] ( EdgeId del, EdgeId rem ) { deletedEdges[del.undirected()] = { del, rem, ++time }; },
        .canFlip = [&] ( UndirectedEdgeId ue )
        {
            // only if one triangle is a needle and the edge is its longest one, both triangles after the flip are the parts of the other triangle;
            // otherwise they can be the parts of different original triangles
            const auto e = withSmallerLeft( ue );
            return mesh.edgeLengthSq( longestEdge( e ) ) <= mesh.edgeLengthSq( e ) && isNeedle( e );
        },
        .preFlip = [&] ( UndirectedEdgeId ue )
        {
            flippedEdges[ue] = ++time;
            const auto e = withSmallerLeft( ue );
            const auto needle = topology.left( e ), other = topology.right( e );
            const auto it = res.faceMap.find( other );
            const auto source = it != res.faceMap.end() ? it->second : other;
            res.faceMap[needle] = source;
        }
    } );

    // returns the edge in the place of given edge before all changes, or invalid edge if there is no such edge any more
    const auto edgeInPlace = [&] ( EdgeId x )
    {
        for ( int t = 0; x; )
        {
            if ( const auto it = flippedEdges.find( x.undirected() ); it != flippedEdges.end() && it->second > t )
                return EdgeId{};
            const auto it = deletedEdges.find( x.undirected() );
            if ( it == deletedEdges.end() )
                break;
            const auto [del, rem, delTime] = it->second;
            x = !rem ? EdgeId{} : x == del ? rem : rem.sym();
            t = delTime;
        }
        return x;
    };
    for ( const auto& [ue, _] : deletedEdges )
        res.edgeMap[ue] = edgeInPlace( ue );
    for ( const auto& [ue, _] : flippedEdges )
        res.edgeMap[ue] = {};
    for ( auto& [_, v] : res.vertMap )
        for ( auto it = res.vertMap.find( v ); it != res.vertMap.end(); it = res.vertMap.find( v ) )
            v = it->second;
    return res;
}

} // namespace MR
