#include "MRFillContour.h"
#include "MRMesh.h"
#include "MRBitSet.h"
#include "MRVector.h"
#include "MRphmap.h"
#include "MRTimer.h"
#include <span>

namespace MR
{

namespace
{

/// fills the faces to the left from the contours;
/// onLeftFace( e ) is called once for each filled face with an edge having that face on the left,
/// and the filling stops as soon as it returns false;
/// returns false if the filling was stopped;
/// the faces from ignored (if given) are never filled
template <typename OnLeftFace>
bool fillLeftOfContours( const MeshTopology & topology, std::span<const EdgePath> contours, FaceBitSet & filled, OnLeftFace && onLeftFace,
    const FaceBitSet * ignored = nullptr )
{
    size_t numEdges = 0;
    for ( const auto & contour : contours )
        numEdges += contour.size();
    EdgeHashSet contourEdges;
    contourEdges.reserve( numEdges );
    for ( const auto & contour : contours )
        for ( EdgeId e : contour )
            contourEdges.insert( e );

    filled.resize( topology.lastValidFace() + 1 );

    // each edge here has a filled face on the left, and its two other edges are still to be crossed
    Vector<EdgeId> front, prevFront;

    // fills the face to the left from e
    auto fillLeft = [&]( EdgeId e )
    {
        auto f = topology.left( e );
        if ( f && !( ignored && ignored->test( f ) ) && !filled.test_set( f ) )
            front.push_back( e );
    };

    // all faces to the left from the contour are filled first,
    // so the faces discovered from them later can be checked not to cross the contour;
    // the contour can pass back and forth an edge, then neither side of it is filled from that edge
    for ( const auto & contour : contours )
        for ( EdgeId e : contour )
        {
            if ( contourEdges.contains( e.sym() ) )
                continue;
            const auto frontSize = front.size();
            fillLeft( e );
            if ( front.size() > frontSize && !onLeftFace( e ) )
                return false;
        }

    front.swap( prevFront );
    for ( EdgeId e : prevFront )
        for ( EdgeId n : { topology.next( e ), topology.prev( e.sym() ).sym() } )
            if ( !contourEdges.contains( n.sym() ) )
                fillLeft( n );

    // the filling goes front by front, so the records of the edges in the current front can be prefetched,
    // and the faces are passed to onLeftFace when their records are already loaded
    constexpr size_t cAhead = 16;
    while ( !front.empty() )
    {
        front.swap( prevFront );
        front.clear();
        for ( size_t i = 0; i < prevFront.size(); ++i )
        {
            if ( i + cAhead < prevFront.size() )
            {
                const EdgeId a = prevFront[i + cAhead];
                topology.prefetchEdge( topology.next( a ) );
                topology.prefetchEdge( topology.prev( a.sym() ) );
            }
            const EdgeId e = prevFront[i];
            if ( !onLeftFace( e ) )
            {
                // unfill the faces not passed to onLeftFace yet
                for ( size_t j = i + 1; j < prevFront.size(); ++j )
                    filled.reset( topology.left( prevFront[j] ) );
                for ( EdgeId u : front )
                    filled.reset( topology.left( u ) );
                return false;
            }
            fillLeft( topology.next( e ) );
            fillLeft( topology.prev( e.sym() ).sym() );
        }
    }
    return true;
}

ContourLeftFill fillLeftUpToArea( const Mesh & mesh, std::span<const EdgePath> contours, double maxArea, const FaceBitSet * ignoredFaces )
{
    ContourLeftFill res;
    res.exceeded = !fillLeftOfContours( mesh.topology, contours, res.region, [&]( EdgeId e )
    {
        res.area += 0.5 * mesh.leftDirDblArea( e ).length();
        return res.area <= maxArea;
    }, ignoredFaces );
    return res;
}

} // anonymous namespace

FaceBitSet fillContourLeft( const MeshTopology & topology, const EdgePath & contour )
{
    MR_TIMER;
    FaceBitSet res;
    fillLeftOfContours( topology, std::span( &contour, 1 ), res, []( EdgeId ) { return true; } );
    return res;
}

FaceBitSet fillContourLeft( const MeshTopology & topology, const std::vector<EdgePath> & contours )
{
    MR_TIMER;
    FaceBitSet res;
    fillLeftOfContours( topology, contours, res, []( EdgeId ) { return true; } );
    return res;
}

ContourLeftFill fillContourLeftUpToArea( const Mesh & mesh, const EdgePath & contour, double maxArea, const FaceBitSet * ignoredFaces )
{
    MR_TIMER;
    return fillLeftUpToArea( mesh, std::span( &contour, 1 ), maxArea, ignoredFaces );
}

ContourLeftFill fillContourLeftUpToArea( const Mesh & mesh, const std::vector<EdgePath> & contours, double maxArea, const FaceBitSet * ignoredFaces )
{
    MR_TIMER;
    return fillLeftUpToArea( mesh, contours, maxArea, ignoredFaces );
}

} // namespace MR
