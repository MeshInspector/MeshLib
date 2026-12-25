#include "MRIntersectionContour.h"
#include "MRMesh.h"
#include "MRContoursCut.h"
#include "MRTimer.h"
#include "MRRegionBoundary.h"
#include "MRFillContour.h"
#include "MRAffineXf3.h"
#include "MRParallelFor.h"
#include "MRphmap.h"
#include "MRFaceFace.h"
#include "MRPch/MRSuppressWarning.h"
#include <atomic>

namespace MR
{

namespace
{

// returns 4 * (contour area)^2
float calcLoneContourAreaSq( const OneMeshContourView& contour )
{
    Vector3f dblDirArea;
    for ( int i = 0; i + 1 < contour.intersections.size(); ++i )
        dblDirArea += cross( contour.intersections[i].coordinate, contour.intersections[i + 1].coordinate );
    return dblDirArea.lengthSq();
}

bool isClosedContourTrivial( const MeshTopology& topology, const OneMeshContourView& contour )
{
    assert( contour.closed );
    FaceBitSet fbs( topology.faceSize() );
    for ( const auto& inter : contour.intersections )
    {
        assert( inter.isEdge() );
        auto eid = inter.edge();
        if ( auto l = topology.left( eid ) )
            fbs.set( l );
    }
    auto boundary = findLeftBoundary( topology, fbs );
    if ( boundary.empty() )
        return false;
    auto fillRes = fillContourLeft( topology, boundary.front() );
    return !fillRes.test( topology.right( boundary.front().front() ) );
}

// a contour can pass intersection i in two directions: 2i is from the right triangle of the intersected edge to the left one, and 2i + 1 is back;
// returns the element of the contour that passes in given direction
VarEdgeTri getDirected( const Vector<VarEdgeTri>& intersections, int dir )
{
    const auto& x = intersections[dir / 2];
    return dir % 2 == 0 ? VarEdgeTri( true, x.edge, x.tri() ) : VarEdgeTri( false, x.edge.sym(), x.tri() );
}

// returns the next direction in the contour for every direction, or -1 if the contour ends there
Vector<int> findNextDirections( const MeshTopology& topologyA, const MeshTopology& topologyB, const Vector<VarEdgeTri>& intersections, bool oneMesh )
{
    MR_TIMER;
    // two triangles cross in a segment, and its ends are neighbors in a contour;
    // here are the two triangles whose segment the contour follows after every direction, or none at a hole
    Vector<FaceFace> segments( 2 * intersections.size() );
    ParallelFor( intersections, [&] ( size_t i )
    {
        const auto& x = intersections[i];
        const auto& topology = x.isEdgeATriB() ? topologyA : topologyB;
        for ( int k = 0; k < 2; ++k )
            if ( const auto f = topology.left( k == 0 ? x.edge : x.edge.sym() ) )
                segments[2 * i + k] = ( oneMesh ? f < x.tri() : x.isEdgeATriB() ) ? FaceFace( f, x.tri() ) : FaceFace( x.tri(), f );
    } );

    Vector<int> next( segments.size(), -1 );
    std::atomic<bool> consistent{ true };
    // faster than ParallelHashMap, where every task has to hash all pairs of triangles to find its own
    constexpr unsigned NumBuckets = 16;
    ParallelFor( 0u, NumBuckets, [&] ( unsigned ib )
    {
        HashMap<FaceFace, int> found; // the first direction found for every segment, stored as ~dir if it is not along
        found.reserve( intersections.size() / NumBuckets );
        for ( int dir = 0; dir < segments.size(); ++dir )
        {
            const auto& s = segments[dir];
            // 2 * because triangles crossing in similar meshes have close ids, whose sum gives uneven buckets
            if ( !s.aFace || ( unsigned( s.aFace ) + 2 * unsigned( s.bFace ) ) % NumBuckets != ib )
                continue;
            const auto& x = intersections[dir / 2];
            const bool edgeOfA = oneMesh ? s.bFace == x.tri() : x.isEdgeATriB();
            const bool along = edgeOfA == ( dir % 2 == 0 ); // along cross( normal of aFace, normal of bFace )
            const auto [it, first] = found.insert( { s, along ? dir : ~dir } );
            if ( first )
                continue;
            const int other = along ? ~it->second : it->second; // negative if both go the same way
            if ( other < 0 || next[other] >= 0 )
            {
                consistent = false;
                return;
            }
            next[dir] = other ^ 1;
            next[other] = dir ^ 1;
        }
    } );
    assert( consistent );
    if ( !consistent )
        return {};
    return next;
}

struct ContourInfo
{
    int startDir;
    int size;
};

Vector<ContourInfo> calcContoursInfo( const Vector<int>& next, const Vector<VarEdgeTri>& intersections )
{
    MR_TIMER;
    BitSet queued( next.size() / 2, true );
    Vector<ContourInfo> contInfos; // use it to preallocate contours and fill them in parallel then
    for ( auto i : queued )
    {
        const int start = int( 2 * i ) + !intersections[i].isEdgeATriB();
        ContourInfo info{ start, 1 };
        queued.reset( i );
        int dir = next[start];
        for ( ; dir >= 0 && dir != start; dir = next[dir] )
        {
            queued.reset( dir / 2 );
            ++info.size;
        }
        if ( dir == start )
            ++info.size; // the first element is repeated in the end of a closed contour
        else // an open contour is walked back from start to its first element
            for ( dir = next[start ^ 1]; dir >= 0; dir = next[dir] )
            {
                queued.reset( dir / 2 );
                ++info.size;
                info.startDir = dir ^ 1;
            }
        contInfos.push_back( info );
    }
    return contInfos;
}

// returns every contour in one direction only, without the same contour passed back
ContinuousContours collectContours( const Vector<int>& next, const Vector<VarEdgeTri>& intersections )
{
    const auto contInfos = calcContoursInfo( next, intersections );
    ContinuousContours res( contInfos.size() );
    ParallelFor( contInfos, [&] ( size_t i )
    {
        const auto [startDir, size] = contInfos[i];
        ContinuousContour contour;
        contour.reserve( size );
        for ( int dir = startDir; contour.size() < size; dir = next[dir] )
            contour.push_back( getDirected( intersections, dir ) );
        res[i] = std::move( contour );
    } );
    return res;
}

} //anonymous namespace

ContinuousContours orderSelfIntersectionContours( const MeshTopology& topology, const std::vector<EdgeTri>& intersections )
{
    MR_TIMER;
    Vector<VarEdgeTri> vars;
    vars.reserve( intersections.size() );
    for ( const auto & x : intersections )
        vars.emplace_back( true, x );
    auto contours = collectContours( findNextDirections( topology, topology, vars, true ), vars );

    ContinuousContours res( 2 * contours.size() );
    ParallelFor( contours, [&] ( size_t i )
    {
        auto& back = res[2 * i + 1];
        back.assign( contours[i].rbegin(), contours[i].rend() );
        for ( auto& x : back )
            x = VarEdgeTri( !x.isEdgeATriB(), x.edge.sym(), x.tri() );
        res[2 * i] = std::move( contours[i] );
    } );
    return res;
}

ContinuousContours orderIntersectionContours( const MeshTopology& topologyA, const MeshTopology& topologyB, const PreciseCollisionResult& intersections )
{
    MR_TIMER;
    return collectContours( findNextDirections( topologyA, topologyB, intersections, false ), intersections );
}

Contours3f extractIntersectionContours( const Mesh& meshA, const Mesh& meshB, const ContinuousContours& orientedContours,
    const CoordinateConverters& converters, const AffineXf3f* rigidB2A /*= nullptr */ )
{
    Contours3f res;
    getOneMeshIntersectionContours( meshA, meshB, orientedContours, nullptr, nullptr, converters, rigidB2A, &res );
    return res;
}

bool isClosed( const ContinuousContour& contour )
{
    return contour.size() > 1 &&
        contour.front() == contour.back();
}

std::vector<int> detectLoneContours( const ContinuousContours& contours, bool ignoreOpen )
{
    MR_TIMER;
    std::vector<int> res;
    for ( int i = 0; i < contours.size(); ++i )
    {
        auto& contour = contours[i];
        if ( contour.empty() || ( ignoreOpen && !isClosed( contour ) ) )
            continue;
        bool first = contour[0].isEdgeATriB();
        bool isLone = true;
        for ( const auto& vet : contour )
        {
            if ( vet.isEdgeATriB() != first )
            {
                isLone = false;
                break;
            }
        }
        if ( isLone )
            res.push_back( i );
    }
    return res;
}

void removeLoneDegeneratedContours( const MeshTopology& edgesTopology, OneMeshContours& faceContours, OneMeshContours& edgeContours )
{
    MR_TIMER;
    OneMeshContours keptFace, keptEdge;
    for ( size_t i = 0; i < faceContours.size(); ++i )
    {
        if ( faceContours[i].closed && calcLoneContourAreaSq( faceContours[i] ) == 0.0f && isClosedContourTrivial( edgesTopology, edgeContours[i] ) )
            continue;
        keptFace.push_back( faceContours[i] );
        keptEdge.push_back( edgeContours[i] );
    }
    faceContours = std::move( keptFace );
    edgeContours = std::move( keptEdge );
}

void removeLoneContours( ContinuousContours& contours, bool ignoreOpen )
{
    MR_TIMER;
    MR_SUPPRESS_WARNING_PUSH
    MR_SUPPRESS_WARNING( "-Wdeprecated-declarations", 4996 ) // deprecated together with this function
    auto loneContours = detectLoneContours( contours, ignoreOpen );
    MR_SUPPRESS_WARNING_POP
    for ( int i = int( loneContours.size() ) - 1; i >= 0; --i )
    {
        contours.erase( contours.begin() + loneContours[i] );
    }
}

} //namespace MR
