#include "MRClosedMeshAnalysis.h"
#include "MRAABBTree.h"
#include "MRBitSetParallelFor.h"
#include "MRBox.h"
#include "MRDipole.h"
#include "MRFaceFace.h"
#include "MRMesh.h"
#include "MRMeshCollide.h"
#include "MRMeshComponents.h"
#include "MRTimer.h"
#include "MRVector.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cfloat>

namespace MR
{

namespace
{

/// much larger than the rounding errors of coordinates, which depend on the distance from the origin
float findTolerance( const MeshPart& mp )
{
    auto box = mp.mesh.computeBoundingBox( mp.region );
    if ( !box.valid() )
        return 0;
    const float res = 1e-5f * box.diagonal();
    box.include( Vector3f() );
    return res + 2e-6f * box.diagonal();
}

/// whether two triangles really cross each other: each of them continues at least by the tolerance on both sides of the other one near the middle
/// of their common segment. It is computed in double, because the rounding error of a plane grows with the distance from its triangle
bool doTrianglesCross( const Mesh& mesh, const FaceFace& ff, float tolerance )
{
    std::array<Triangle3d, 2> tris;
    std::array<Vector3d, 2> normals;
    for ( int k = 0; k < 2; ++k )
    {
        const auto ps = mesh.getTriPoints( k == 0 ? ff.aFace : ff.bFace );
        tris[k] = { Vector3d( ps[0] ), Vector3d( ps[1] ), Vector3d( ps[2] ) };
        normals[k] = cross( tris[k][1] - tris[k][0], tris[k][2] - tris[k][0] ).normalized();
    }
    auto dir = cross( normals[0], normals[1] );
    const auto sinAngle = dir.length();
    if ( sinAngle <= 0 )
        return false;
    dir /= sinAngle;

    Box1d common( -DBL_MAX, DBL_MAX ); // the projection of common segment on dir
    Vector3d linePoint; // some point on both planes
    for ( int k = 0; k < 2; ++k )
    {
        const auto& t = tris[k];
        const auto& n = normals[1 - k];
        const auto& o = tris[1 - k][0];
        const Vector3d dists( dot( n, t[0] - o ), dot( n, t[1] - o ), dot( n, t[2] - o ) );
        Box1d segment;
        for ( int i = 0; i < 3; ++i )
        {
            const int j = ( i + 1 ) % 3;
            if ( ( dists[i] < 0 ) == ( dists[j] < 0 ) )
                continue;
            linePoint = ( dists[j] * t[i] - dists[i] * t[j] ) / ( dists[j] - dists[i] );
            segment.include( dot( dir, linePoint ) );
        }
        common.intersect( segment );
    }
    if ( !common.valid() )
        return false;

    const auto middle = linePoint + ( common.center() - dot( dir, linePoint ) ) * dir;
    for ( const auto& t : tris )
        for ( int i = 0; i < 3; ++i )
        {
            const auto& a = t[i];
            const auto edge = t[( i + 1 ) % 3] - a;
            if ( cross( edge, middle - a ).length() * sinAngle <= tolerance * edge.length() )
                return false;
        }
    return true;
}

} // anonymous namespace

ClosedPartInfo getClosedPartInfo( const MeshPart& mp )
{
    MR_TIMER;
    ClosedPartInfo res;
    FaceBitSet component;
    const auto volume = MeshComponents::getLargestComponentVolume( mp, MeshComponents::VolumeSelection::Negative,
        MeshComponents::FaceIncidence::PerEdge, nullptr, &component, &res.numComponents );
    if ( volume < 0 )
    {
        ++res.numComponents;
        res.anyNegativeVolume = -volume > findTolerance( mp ) * mp.mesh.area( component );
    }
    return res;
}

Expected<ComponentPlacement> findComponentPlacement( const Mesh& mesh, const ComponentPlacementSettings& settings )
{
    MR_TIMER;

    ComponentPlacement res;
    const auto& validFaces = mesh.topology.getValidFaces();
    const auto [comps, numComps] = MeshComponents::getAllComponentsMap( mesh );
    const float tolerance = findTolerance( mesh );

    FaceBitSet nonDegenerate = validFaces;
    FaceBitSet reliable = validFaces; // the winding number is also imprecise near long narrow triangles
    BitSetParallelFor( validFaces, [&] ( FaceId f )
    {
        const auto [a, b, c] = mesh.getTriPoints( f );
        const auto maxEdgeSq = std::max( { ( b - a ).lengthSq(), ( c - b ).lengthSq(), ( a - c ).lengthSq() } );
        const bool degenerate = mesh.dblArea( f ) <= tolerance * std::sqrt( maxEdgeSq );
        if ( degenerate )
            nonDegenerate.reset( f );
        if ( degenerate || mesh.triangleAspectRatio( f ) > 1000 )
            reliable.reset( f );
    } );

    RegionBitSet notFlippable( numComps );
    if ( settings.selfColliding )
    {
        const auto pairs = findSelfCollidingTriangles( { mesh, &nonDegenerate }, subprogress( settings.progress, 0.0f, 0.5f ) );
        if ( !pairs )
            return unexpected( std::move( pairs.error() ) );
        RegionBitSet crossingOthers( numComps );
        for ( const auto& ff : *pairs )
        {
            const auto aComp = comps[ff.aFace];
            const auto bComp = comps[ff.bFace];
            if ( res.crossing && ( aComp == bComp || ( crossingOthers.test( aComp ) && crossingOthers.test( bComp ) ) ) )
                continue; // nothing new
            if ( !doTrianglesCross( mesh, ff, tolerance ) )
                continue;
            res.crossing = true;
            if ( aComp != bComp )
            {
                crossingOthers.set( aComp );
                crossingOthers.set( bComp );
            }
        }
        // an inside-out solid crossing other components cannot be distinguished from a channel in a solid, or from overlapping cavities
        if ( crossingOthers.any() && MeshComponents::getLargestComponentVolume( mesh, MeshComponents::VolumeSelection::Positive ) > 0 )
            notFlippable = std::move( crossingOthers );
    }

    const auto& tree = mesh.getAABBTree();
    const auto& dipoles = mesh.getDipoles();
    // the triangles in contact with another component are not decided or not inside-out
    FaceBitSet decided( mesh.topology.faceSize() ), insideOut( mesh.topology.faceSize() );
    std::atomic<bool> anyHidden{ false }, anyTouching{ false }, anyInsideOut{ false };
    const auto checkTriangles = [&] ( const FaceBitSet& faces, const ProgressCallback& cb )
    {
        return BitSetParallelFor( faces, [&] ( FaceId f )
        {
            // on the outer surface and in cavities: 0 in front of the triangle and 1 behind it; in hidden triangles both are larger by 1 or more,
            // and in inside-out triangles both are smaller by 1 or more; if the triangle lies on a triangle of another component,
            // then the difference between two values is not 1
            const auto center = mesh.triCenter( f );
            const auto shift = tolerance * mesh.normal( f );
            const auto front = calcFastWindingNumber( dipoles, tree, mesh, center + shift, 2, {} );
            const auto behind = calcFastWindingNumber( dipoles, tree, mesh, center - shift, 2, {} );
            const auto average = 0.5f * ( front + behind );
            if ( std::abs( average ) > 0.25f )
                decided.set( f );
            if ( average < -0.25f )
                insideOut.set( f );
            if ( std::abs( behind - front - 1 ) > 0.5f )
                anyTouching.store( true, std::memory_order_relaxed );
            if ( !reliable.test( f ) )
                return;
            if ( average > 0.75f && behind > 1.5f )
                anyHidden.store( true, std::memory_order_relaxed );
            if ( average < -0.25f && front < -0.5f )
                anyInsideOut.store( true, std::memory_order_relaxed );
        }, cb );
    };

    // unreliable triangles are checked only in the components without the others
    RegionBitSet hasReliable( numComps );
    for ( auto f : reliable )
        hasReliable.set( comps[f] );
    FaceBitSet facesToCheck = reliable;
    for ( auto f : validFaces )
        if ( !hasReliable.test( comps[f] ) )
            facesToCheck.set( f );

    if ( !settings.selfColliding )
    {
        // the winding numbers on two sides of a component are the same in all its triangles, except for the triangles in contact with other components
        Vector<std::pair<float, FaceId>, RegionId> largest( numComps, { -1.0f, FaceId{} } );
        for ( auto f : facesToCheck )
            largest[comps[f]] = std::max( largest[comps[f]], { mesh.dblArea( f ), f } );
        FaceBitSet samples( mesh.topology.faceSize() );
        for ( const auto& areaFace : largest )
            samples.set( areaFace.second );
        if ( !checkTriangles( samples, subprogress( settings.progress, 0.5f, 0.6f ) ) )
            return unexpectedOperationCanceled();
        for ( auto f : validFaces )
            if ( decided.test( largest[comps[f]].second ) )
                facesToCheck.reset( f );
    }
    if ( !checkTriangles( facesToCheck, subprogress( settings.progress, 0.6f, 1.0f ) ) )
        return unexpectedOperationCanceled();

    const auto decidedAreas = MeshComponents::getRegionAreas( { mesh, &decided }, comps, numComps );
    const auto insideOutAreas = MeshComponents::getRegionAreas( { mesh, &insideOut }, comps, numComps );
    res.insideOutComponents.resize( mesh.topology.faceSize() );
    for ( auto f : validFaces )
        if ( insideOutAreas[comps[f]] > 0.5 * decidedAreas[comps[f]] && !notFlippable.test( comps[f] ) )
            res.insideOutComponents.set( f );
    res.hidden = anyHidden;
    res.touching = anyTouching;
    res.insideOut = anyInsideOut;
    return res;
}

} // namespace MR
