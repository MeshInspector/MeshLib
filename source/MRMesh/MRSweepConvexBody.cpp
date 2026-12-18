#include "MRSweepConvexBody.h"
#include "MRMesh.h"
#include "MRAffineXf3.h"
#include "MRBitSet.h"
#include "MRBox.h"
#include "MRContoursStitch.h"
#include "MRConvexHull.h"
#include "MRFixSelfIntersections.h"
#include "MRMatrix3.h"
#include "MRMeshFillHole.h"
#include "MRMeshFixer.h"
#include "MRParallelFor.h"
#include "MRRegionBoundary.h"
#include "MRRingIterator.h"
#include "MRTimer.h"
#include "MRUniteManyMeshes.h"
#include <algorithm>
#include <cmath>
#include <span>
#include <tuple>

namespace MR
{

namespace
{

// convex `body` moved from `from` to `to`: cut along the single border of its faces looking backwards, which stay at `from`,
// while the rest moves to `to`, and the gap stitched
Mesh sweepAlongSegment( const Mesh& body, const Vector3f& from, const Vector3f& to )
{
    Mesh res = body;
    if ( from == to )
    {
        res.transform( AffineXf3f::translation( from ) );
        return res;
    }
    const Vector3d move( to - from );
    FaceBitSet back( res.topology.faceSize() );
    for ( auto f : res.topology.getValidFaces() )
    {
        const auto [a, b, c] = res.getTriPoints( f );
        if ( dot( cross( Vector3d( b - a ), Vector3d( c - a ) ), move ) < 0 )
            back.set( f );
    }
    const auto border = findLeftBoundary( res.topology, back ).front();
    const auto cut = cutAlongEdgeLoop( res, border );
    const auto front = getIncidentVerts( res.topology, res.topology.getValidFaces() - back );
    for ( auto v : res.topology.getValidVerts() )
        res.points[v] += front.test( v ) ? to : from;
    stitchHoles( res, border.front(), cut.front().sym() );
    return res;
}

// sweepAlongSegment of convex `body` turned by `rot`, with its faces classified before the turn, where the rounding of the turned points cannot tilt them
Mesh sweepTurnedAlongSegment( const Mesh& body, const Matrix3f& rot, const Vector3f& from, const Vector3f& to )
{
    Mesh res = body;
    const auto move = Matrix3d( rot ).transposed() * Vector3d( to - from );
    if ( move == Vector3d{} )
    {
        for ( auto v : res.topology.getValidVerts() )
            res.points[v] = from + rot * res.points[v];
        return res;
    }
    // the faces this close to parallel to the move count as lateral: the turn leaves the move along the axis of the body
    // slightly oblique, which would put the border on the side edges and degenerate the stitched faces along them
    constexpr double cLateral = 1e-6;
    FaceBitSet back( res.topology.faceSize() );
    for ( auto f : res.topology.getValidFaces() )
    {
        const auto [a, b, c] = res.getTriPoints( f );
        const auto normal = cross( Vector3d( b - a ), Vector3d( c - a ) );
        if ( dot( normal, move ) < -cLateral * normal.length() * move.length() )
            back.set( f );
    }
    const auto border = findLeftBoundary( res.topology, back ).front();
    const auto cut = cutAlongEdgeLoop( res, border );
    const auto front = getIncidentVerts( res.topology, res.topology.getValidFaces() - back );
    for ( auto v : res.topology.getValidVerts() )
        res.points[v] = ( front.test( v ) ? to : from ) + rot * res.points[v];
    stitchHoles( res, border.front(), cut.front().sym() );
    return res;
}

// the vertices of `body` but those in the middle of its straight edges or flat faces up to rounding,
// of which makeConvexHull makes zero-area faces, like the vertices along the straight edges of a finely triangulated body
std::vector<Vector3f> findCorners( const Mesh& body )
{
    constexpr double cRounding = 1e-6;
    const auto isCorner = [&] ( VertId v )
    {
        const Vector3d p( body.points[v] );
        for ( auto e : orgRing( body.topology, v ) )
            for ( auto e2 : orgRing( body.topology, v ) )
            {
                const auto a = Vector3d( body.destPnt( e ) ) - p;
                const auto b = Vector3d( body.destPnt( e2 ) ) - p;
                if ( dot( a, b ) < 0 && cross( a, b ).length() <= cRounding * a.length() * b.length() )
                    return false;
            }
        const Vector3d n( body.leftNormal( body.topology.edgeWithOrg( v ) ) );
        for ( auto e : orgRing( body.topology, v ) )
        {
            const Vector3d n2( body.leftNormal( e ) );
            if ( dot( n, n2 ) <= 0 || cross( n, n2 ).length() > cRounding )
                return true;
        }
        return false;
    };
    std::vector<Vector3f> res;
    for ( auto v : body.topology.getValidVerts() )
        if ( isCorner( v ) )
            res.push_back( body.points[v] );
    return res;
}

// the convex hull of the body with `corners` turned by `rotA` at `a` and by `rotB` at `b`
Mesh hullOfTwoPoses( const std::vector<Vector3f>& corners, const Vector3f& a, const Matrix3f& rotA, const Vector3f& b, const Matrix3f& rotB )
{
    std::vector<Vector3f> points;
    for ( const auto& p : corners )
    {
        points.push_back( a + rotA * p );
        points.push_back( b + rotB * p );
    }
    // the points on the axis of a turn repeat, and makeConvexHull keeps every copy of a point as its own vertex
    std::sort( points.begin(), points.end(), [] ( const Vector3f& p, const Vector3f& q )
    {
        return std::tie( p.x, p.y, p.z ) < std::tie( q.x, q.y, q.z );
    } );
    points.erase( std::unique( points.begin(), points.end() ), points.end() );
    VertCoords coords( points.begin(), points.end() );
    return makeConvexHull( coords, VertBitSet( coords.size(), true ) );
}

// appends the extreme positions of the body on every straight run of `points`
void addStraightRuns( std::span<const Vector3f> points, float tolerance, Vector<std::pair<Vector3f, Vector3f>, size_t>& runs )
{
    auto start = points.front();
    auto lo = start;
    auto hi = start;
    Vector3f dir;
    float tMin = 0;
    float tMax = 0;
    for ( size_t i = 1; i < points.size(); ++i )
    {
        const auto& p = points[i];
        if ( dir != Vector3f{} && ( p - start - dir * dot( p - start, dir ) ).lengthSq() > sqr( tolerance ) )
        {
            runs.push_back( { lo, hi } );
            start = lo = hi = points[i - 1];
            dir = Vector3f{};
            tMin = tMax = 0;
        }
        if ( dir == Vector3f{} )
        {
            if ( ( p - start ).lengthSq() <= sqr( tolerance ) )
                continue;
            dir = ( p - start ).normalized();
        }
        const auto t = dot( p - start, dir );
        if ( t < tMin )
        {
            tMin = t;
            lo = p;
        }
        else if ( t > tMax )
        {
            tMax = t;
            hi = p;
        }
    }
    runs.push_back( { lo, hi } );
}

Expected<Mesh> uniteSweeps( const Vector<Mesh, size_t>& sweeps, const SweepConvexBodyParams& params )
{
    std::vector<const Mesh*> meshes;
    for ( const auto& sweep : sweeps )
        meshes.push_back( &sweep );
    // no random shifts: shifted copies of exactly coplanar faces, like flat bottoms at one height, cross each other after rounding
    auto united = uniteManyMeshes( meshes, {
        .fixDegenerations = true,
        .maxAllowedError = params.tolerance,
        .nestedComponentsMode = NestedComponenetsMode::Union,
        .progressCb = subprogress( params.cb, 0.5f, 0.75f ),
    } );
    if ( united || united.error() == stringOperationCanceled() )
        return united;

    Mesh merged;
    for ( const auto& sweep : sweeps )
        merged.addMesh( sweep );
    MR_RETURN_IF_UNEXPECTED( SelfIntersections::fix( merged, {
        .method = SelfIntersections::Settings::Method::SelfBoolean,
        .callback = subprogress( params.cb, 0.75f, 1.f ),
    } ) );
    MR_RETURN_IF_UNEXPECTED( fixMeshDegeneracies( merged, { .maxDeviation = params.tolerance, .mode = FixMeshDegeneraciesParams::Mode::Decimate } ) );
    return merged;
}

} // anonymous namespace

void sharpenFlatEnds( Mesh& body, float height )
{
    MR_TIMER;
    const auto box = body.computeBoundingBox();
    for ( const auto& [z, lift] : { std::pair{ box.min.z, -height }, std::pair{ box.max.z, height } } )
    {
        FaceBitSet flat( body.topology.faceSize() );
        for ( auto f : body.topology.getValidFaces() )
        {
            const auto [a, b, c] = body.getTriPoints( f );
            if ( a.z == z && b.z == z && c.z == z )
                flat.set( f );
        }
        if ( flat.none() )
            continue;
        body.topology.deleteFaces( flat );
        const auto apex = fillHoleTrivially( body, body.topology.findHoleRepresentiveEdges().front() );
        body.points[apex].z += lift;
    }
}

Expected<Mesh> sweepConvexBody( const Mesh& body, const Contours3f& trajectory, const SweepConvexBodyParams& params )
{
    MR_TIMER;

    Vector<std::pair<Vector3f, Vector3f>, size_t> runs;
    for ( const auto& contour : trajectory )
        addStraightRuns( contour, params.tolerance, runs );

    Vector<Mesh, size_t> sweeps( runs.size() );
    if ( !ParallelFor( sweeps, [&] ( size_t i )
    {
        sweeps[i] = sweepAlongSegment( body, runs[i].first, runs[i].second );
    }, subprogress( params.cb, 0.f, 0.5f ) ) )
        return unexpectedOperationCanceled();

    return uniteSweeps( sweeps, params );
}

Expected<Mesh> sweepTurningConvexBody( const Mesh& body, const Vector3f& bodyAxis, const Contours3f& trajectory, const Contours3f& trajectoryNormals,
    const SweepConvexBodyParams& params )
{
    MR_TIMER;

    float radius = 0;
    for ( auto v : body.topology.getValidVerts() )
        radius = std::max( radius, body.points[v].length() );
    // the hull of the body at the ends of a smaller turn deviates less than the tolerance from the swept volume
    const auto maxIgnoredTurn = 2 * params.tolerance / radius;

    // every move is either a straight run of the body turned by one rotation or a turn between two rotations
    struct Move
    {
        Vector3f from;
        Vector3f to;
        size_t fromRot = 0;
        size_t toRot = 0;
    };
    std::vector<Matrix3f> rotations;
    Vector<Move, size_t> moves;
    for ( size_t c = 0; c < trajectory.size(); ++c )
    {
        const auto& points = trajectory[c];
        const auto& normals = trajectoryNormals[c];
        const auto addRuns = [&] ( size_t begin, size_t end )
        {
            Vector<std::pair<Vector3f, Vector3f>, size_t> runs;
            addStraightRuns( std::span( points ).subspan( begin, end - begin ), params.tolerance, runs );
            for ( const auto& [from, to] : runs )
                moves.push_back( { from, to, rotations.size() - 1, rotations.size() - 1 } );
        };
        auto runNormal = normals.front().normalized();
        rotations.push_back( Matrix3f::rotation( bodyAxis, runNormal ) );
        size_t runBegin = 0;
        for ( size_t i = 1; i < points.size(); ++i )
        {
            const auto n = normals[i].normalized();
            if ( angle( n, runNormal ) <= maxIgnoredTurn )
                continue;
            // the body at a single point between two turns is within the hulls of both
            if ( i - runBegin > 1 )
                addRuns( runBegin, i );
            // the hull of a step by angle s goes beyond the swept volume by up to radius * s / 2
            const auto turn = angle( runNormal, n );
            const int steps = params.maxTurnDeviation > 0 ? int( std::ceil( turn * radius / ( 2 * params.maxTurnDeviation ) ) ) : 1;
            auto turnAxis = cross( runNormal, n );
            if ( turnAxis == Vector3f{} )
                turnAxis = cross( runNormal, runNormal.furthestBasisVector() );
            turnAxis = turnAxis.normalized();
            auto from = points[i - 1];
            for ( int s = 1; s <= steps; ++s )
            {
                const auto to = s == steps ? points[i] : lerp( points[i - 1], points[i], float( s ) / steps );
                rotations.push_back( Matrix3f::rotation( bodyAxis, s == steps ? n : Matrix3f::rotation( turnAxis, turn * s / steps ) * runNormal ) );
                moves.push_back( { from, to, rotations.size() - 2, rotations.size() - 1 } );
                from = to;
            }
            runNormal = n;
            runBegin = i;
        }
        if ( points.size() - runBegin > 1 || points.size() == 1 )
            addRuns( runBegin, points.size() );
    }

    const auto corners = findCorners( body );
    Vector<Mesh, size_t> sweeps( moves.size() );
    if ( !ParallelFor( sweeps, [&] ( size_t i )
    {
        const auto& m = moves[i];
        sweeps[i] = m.fromRot == m.toRot ? sweepTurnedAlongSegment( body, rotations[m.fromRot], m.from, m.to )
            : hullOfTwoPoses( corners, m.from, rotations[m.fromRot], m.to, rotations[m.toRot] );
    }, subprogress( params.cb, 0.f, 0.5f ) ) )
        return unexpectedOperationCanceled();

    return uniteSweeps( sweeps, params );
}

} //namespace MR
