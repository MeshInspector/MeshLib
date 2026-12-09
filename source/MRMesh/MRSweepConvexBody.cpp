#include "MRSweepConvexBody.h"
#include "MRMesh.h"
#include "MRAffineXf3.h"
#include "MRBitSet.h"
#include "MRBox.h"
#include "MRContoursStitch.h"
#include "MRFixSelfIntersections.h"
#include "MRMeshFillHole.h"
#include "MRMeshFixer.h"
#include "MRParallelFor.h"
#include "MRRegionBoundary.h"
#include "MRTimer.h"
#include "MRUniteManyMeshes.h"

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

    // the extreme positions of the body on every straight run
    Vector<std::pair<Vector3f, Vector3f>, size_t> runs;
    for ( const auto& contour : trajectory )
    {
        auto start = contour.front();
        auto lo = start;
        auto hi = start;
        Vector3f dir;
        float tMin = 0;
        float tMax = 0;
        for ( size_t i = 1; i < contour.size(); ++i )
        {
            const auto& p = contour[i];
            if ( dir != Vector3f{} && ( p - start - dir * dot( p - start, dir ) ).lengthSq() > sqr( params.tolerance ) )
            {
                runs.push_back( { lo, hi } );
                start = lo = hi = contour[i - 1];
                dir = Vector3f{};
                tMin = tMax = 0;
            }
            if ( dir == Vector3f{} )
            {
                if ( ( p - start ).lengthSq() <= sqr( params.tolerance ) )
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

    Vector<Mesh, size_t> sweeps( runs.size() );
    if ( !ParallelFor( sweeps, [&] ( size_t i )
    {
        sweeps[i] = sweepAlongSegment( body, runs[i].first, runs[i].second );
    }, subprogress( params.cb, 0.f, 0.5f ) ) )
        return unexpectedOperationCanceled();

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

} //namespace MR
