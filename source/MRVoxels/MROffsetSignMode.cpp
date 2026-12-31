#include "MROffsetSignMode.h"
#include "MRMesh/MRBitSet.h"
#include "MRMesh/MRClosedMeshAnalysis.h"
#include "MRMesh/MRMapEdge.h"
#include "MRMesh/MRMeshCollide.h"
#include "MRMesh/MRRegionBoundary.h"
#include "MRMesh/MRTimer.h"

namespace MR
{

Expected<OffsetSignMode> selectOffsetSignMode( const MeshPart& inMp, OffsetMode offsetMode, const ProgressCallback& progress )
{
    MR_TIMER;

    MeshPart mp = inMp;
    FaceBitSet validRegion;
    bool deletedFaces = false; // in the region, they are not supported by offset functions
    if ( mp.region )
    {
        validRegion = *mp.region & mp.mesh.topology.getValidFaces();
        deletedFaces = validRegion.count() != mp.region->count();
        mp.region = &validRegion;
    }

    OffsetSignMode res;
    const auto copyRegion = [&]
    {
        if ( mp.region && !res.mesh )
            res.mesh.emplace().addMeshPart( mp );
    };
    const bool smooth = offsetMode == OffsetMode::Smooth;
    const auto fastMode = smooth ? SignDetectionMode::OpenVDB : SignDetectionMode::ProjectionNormal;

    // the volume and the winding numbers of an open region have no meaning
    const bool closed = !mp.region || findLeftBoundary( mp.mesh.topology, *mp.region ).empty();
    if ( !mp.mesh.topology.isClosed( mp.region ) || ( smooth && !closed ) ) // OpenVDB does not support open surfaces
    {
        copyRegion();
        return res;
    }

    // whether there is a cavity or an inside-out component
    const auto partInfo = closed ? getClosedPartInfo( mp ) : ClosedPartInfo{};

    // signs of ProjectionNormal are unreliable near touching triangles as well, and OpenVDB unites touching solids correctly
    const bool touchIsCollision = closed && ( !smooth || partInfo.anyNegativeVolume );
    const auto [collisionsCb, placementCb] = splitProgress( progress, 0.4f );
    const auto colliding = touchIsCollision ? hasSelfCollisionsOrTouches( mp, collisionsCb ) : findSelfCollidingTriangles( mp, nullptr, collisionsCb );
    if ( !colliding )
        return unexpected( std::move( colliding.error() ) );

    if ( !partInfo.anyNegativeVolume && ( *colliding || smooth || partInfo.numComponents <= 1 ) )
    {
        if ( !*colliding )
            res.mode = fastMode;
        if ( *colliding || deletedFaces ) // HoleWindingRule does not support regions
            copyRegion();
        return res;
    }

    copyRegion();
    const auto placement = findComponentPlacement( res.mesh ? *res.mesh : mp.mesh,
        *colliding ? SelfCollisions::Possible : SelfCollisions::Absent, placementCb );
    if ( !placement )
        return unexpected( std::move( placement.error() ) );

    const bool flip = placement->insideOutComponents.any();
    if ( flip )
    {
        if ( !res.mesh )
            res.mesh = mp.mesh;
        const auto flipEdges = getIncidentEdges( res.mesh->topology, placement->insideOutComponents );
        res.mesh->flipOrientation( &flipEdges );
    }

    if ( smooth )
    {
        // OpenVDB fills all cavities
        if ( !placement->crossing && !getClosedPartInfo( res.mesh ? *res.mesh : mp.mesh ).anyNegativeVolume )
            res.mode = fastMode;
    }
    // after flipping, some components can be inside the others
    else if ( !*colliding && !placement->hidden && !placement->touching && ( !flip || partInfo.numComponents <= 1 ) )
        res.mode = fastMode;
    return res;
}

} //namespace MR
