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

struct VolumeSigns
{
    RegionBitSet negative, positive; ///< flat components with the volume within rounding errors are in none of them
};

VolumeSigns findVolumeSigns( const MeshPart& mp, const Face2RegionMap& comps, int numComps, float tolerance )
{
    MR_TIMER;
    VolumeSigns res{ RegionBitSet( numComps ), RegionBitSet( numComps ) };
    const auto& faces = mp.mesh.topology.getFaceIds( mp.region );
    if ( faces.none() )
        return res;
    const Vector3d origin( mp.mesh.triCenter( faces.find_first() ) );
    Vector<double, RegionId> volumes( numComps, 0.0 ); // multiplied by 6
    for ( auto f : faces )
    {
        const auto ps = mp.mesh.getTriPoints( f );
        volumes[comps[f]] += mixed( Vector3d( ps[0] ) - origin, Vector3d( ps[1] ) - origin, Vector3d( ps[2] ) - origin );
    }
    const auto areas = MeshComponents::getRegionAreas( mp, comps, numComps );
    for ( RegionId i( 0 ); i < numComps; ++i )
    {
        const auto limit = 6 * tolerance * areas[i];
        if ( volumes[i] < -limit )
            res.negative.set( i );
        else if ( volumes[i] > limit )
            res.positive.set( i );
    }
    return res;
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
    const auto [comps, numComps] = MeshComponents::getAllComponentsMap( mp );
    const auto signs = findVolumeSigns( mp, comps, numComps, findTolerance( mp ) );
    return { .numComponents = numComps, .anyNegativeVolume = signs.negative.any() };
}

Expected<ComponentPlacement> findComponentPlacement( const Mesh& mesh, SelfCollisions selfCollisions, const ProgressCallback& progress )
{
    MR_TIMER;
    const bool selfColliding = selfCollisions != SelfCollisions::Absent;
    const auto [collisionsCb, samplesCb, trianglesCb] = splitProgress( progress, 0.5f, 0.6f );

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

    RegionBitSet crossingOthers( numComps ), selfCrossing( numComps );
    if ( selfColliding )
    {
        const auto pairs = findSelfCollidingTriangles( { mesh, &nonDegenerate }, collisionsCb );
        if ( !pairs )
            return unexpected( std::move( pairs.error() ) );
        for ( const auto& ff : *pairs )
        {
            const auto aComp = comps[ff.aFace];
            const auto bComp = comps[ff.bFace];
            if ( aComp == bComp ? selfCrossing.test( aComp ) : ( crossingOthers.test( aComp ) && crossingOthers.test( bComp ) ) )
                continue; // nothing new
            if ( !doTrianglesCross( mesh, ff, tolerance ) )
                continue;
            res.crossing = true;
            if ( aComp == bComp )
                selfCrossing.set( aComp );
            else
            {
                crossingOthers.set( aComp );
                crossingOthers.set( bComp );
            }
        }
    }

    const auto& tree = mesh.getAABBTree();
    const auto& dipoles = mesh.getDipoles();
    // a triangle in contact with another component can be not decided or look correct in an inside-out component
    FaceBitSet decided( mesh.topology.faceSize() ), insideOut( mesh.topology.faceSize() ), contact( mesh.topology.faceSize() );
    std::atomic<bool> anyHidden{ false }, anyInsideOut{ false };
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
            // a component of zero size has the same values on both sides, and it matters only inside another component
            if ( std::abs( behind - front - 1 ) > 0.5f && ( nonDegenerate.test( f ) || average > 0.25f ) )
                contact.set( f );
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

    if ( !selfColliding )
    {
        // the winding numbers on two sides of a component are the same in all its triangles, except for the triangles in contact with other components
        Vector<std::pair<float, FaceId>, RegionId> largest( numComps, { -1.0f, FaceId{} } );
        for ( auto f : facesToCheck )
            largest[comps[f]] = std::max( largest[comps[f]], { mesh.dblArea( f ), f } );
        FaceBitSet samples( mesh.topology.faceSize() );
        for ( const auto& areaFace : largest )
            samples.set( areaFace.second );
        if ( !checkTriangles( samples, samplesCb ) )
            return unexpectedOperationCanceled();
        for ( auto f : validFaces )
            if ( decided.test( largest[comps[f]].second ) )
                facesToCheck.reset( f );
    }
    if ( !checkTriangles( facesToCheck, trianglesCb ) )
        return unexpectedOperationCanceled();

    const auto decidedAreas = MeshComponents::getRegionAreas( { mesh, &decided }, comps, numComps );
    const auto insideOutAreas = MeshComponents::getRegionAreas( { mesh, &insideOut }, comps, numComps );
    const auto freeAreas = MeshComponents::getRegionAreas( { mesh, &( decided -= contact ) }, comps, numComps );
    const auto freeInsideOutAreas = MeshComponents::getRegionAreas( { mesh, &( insideOut -= contact ) }, comps, numComps );
    VolumeSigns signs;
    if ( selfColliding )
        signs = findVolumeSigns( mesh, comps, numComps, tolerance );
    RegionBitSet flip( numComps );
    for ( RegionId i( 0 ); i < numComps; ++i )
    {
        if ( decidedAreas[i] <= 0 )
        {
            // the component is completely in contact with the others, or without collisions it is only thinner than the tolerance
            flip.set( i, selfColliding && signs.negative.test( i ) );
            continue;
        }
        // a component not crossing itself has both correct and inside-out triangles only if it crosses the others,
        // it is not found above if they cross exactly along the edges of triangles
        if ( selfColliding && !selfCrossing.test( i )
            && std::min( freeInsideOutAreas[i], freeAreas[i] - freeInsideOutAreas[i] ) > 0.01 * decidedAreas[i] )
        {
            res.crossing = true;
            crossingOthers.set( i );
        }
        // the triangles in contact can look correct in an inside-out component
        const bool anyFree = freeAreas[i] > 0.01 * decidedAreas[i];
        flip.set( i, anyFree ? freeInsideOutAreas[i] > 0.5 * freeAreas[i] : insideOutAreas[i] > 0.5 * decidedAreas[i] );
    }
    // an inside-out solid crossing other components cannot be distinguished from a channel in a solid, or from overlapping cavities
    if ( signs.positive.any() )
        flip -= crossingOthers;
    res.insideOutComponents.resize( mesh.topology.faceSize() );
    for ( auto f : validFaces )
        if ( flip.test( comps[f] ) )
            res.insideOutComponents.set( f );
    res.hidden = anyHidden;
    res.touching = contact.any();
    res.insideOut = anyInsideOut;
    return res;
}

} // namespace MR
