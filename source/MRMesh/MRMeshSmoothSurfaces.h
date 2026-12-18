#pragma once

#include "MRMeshFwd.h"
#include "MRCone3.h"
#include "MRConstants.h"
#include "MRCylinder3.h"
#include "MRExpected.h"
#include "MRId.h"
#include "MRPlane3.h"
#include "MRProgressCallback.h"
#include "MRSphere.h"
#include "MRTorus3.h"
#include "MRVector.h"

#include <memory>
#include <variant>

namespace MR
{

struct FittedBSplineSurface;

/// a smooth surface fitted to a region of a mesh:
/// - the plane has unit normal directed as the normals of the triangles of the region;
/// - the cylinder has unit direction, and its center and length span the vertices of the region along the axis;
/// - the cone has unit direction from its apex to the region, and its height spans the vertices of the region;
/// - the torus has unit axis, and can be a spindle torus (minor radius larger than major one), which is DEGENERATE_TOROIDAL_SURFACE in STEP;
/// - the B-spline surface is fitted to a region with one boundary loop not touching itself and at least 35 vertices,
///   where analytic surfaces are far from the vertices
using SmoothSurface = std::variant<Plane3d, Cylinder3d, Cone3d, Sphere3d, Torus3d, std::shared_ptr<const FittedBSplineSurface>>;

struct FittedSmoothSurface
{
    SmoothSurface surface;

    /// root-mean-square distance from the vertices of the region to the surface
    float rms = 0;

    /// maximum distance from the vertices of the region to the surface
    float maxDist = 0;

    friend bool operator ==( const FittedSmoothSurface& a, const FittedSmoothSurface& b ) = default;
};

struct FitSmoothSurfacesSettings
{
    /// if the root-mean-square distance from the vertices of a region to its selected analytic surface is above this value,
    /// then a B-spline surface is fitted to the region with 3 times this value as the maximum distance from the vertices (the maximum distance
    /// from noisy vertices is about 3 times the root-mean-square one), and the surface is selected again among the analytic ones and the B-spline one;
    /// if not positive, then 2.5 times the lower median of these distances over the regions with at least 14 vertices is taken,
    /// but not less than 1e-6 of the diagonal of the mesh: most regions are expected to be analytic, and then the distances are the noise of the mesh;
    /// fitSmoothSurface of a single region does not try B-spline surfaces if this value is not positive
    float bsplineThreshold = 0;

    /// if false, then only analytic surfaces are fitted
    bool allowBSplines = true;

    /// the simplest surface (plane, cylinder, cone, sphere, torus, B-spline) is taken, whose distance from the vertices of the region
    /// is at most this many times larger than the smallest distance of all surfaces, or at most 1e-6 of the diagonal of the mesh;
    /// the distance here is sqrt( sum of squared distances / ( n - k ) ) for n vertices and k parameters of the surface
    /// (the number of control points of B-spline surface), so that more complex surfaces are not favored for few vertices;
    /// the values below 1 are taken as 1
    float minRmsReduction = 1.5f;

    /// a curved surface is rejected if the normals of more than this fraction of the area of the region
    /// deviate from the normals of the surface by more than maxNormalAngle, e.g. a thin cylinder fitted to a small bump
    float maxDeviatedArea = 0.2f;

    /// see maxDeviatedArea, in radians
    float maxNormalAngle = PI_F / 4;
};

/// fits a surface to every region of the mesh: the simplest of plane, cylinder, cone, sphere and torus, which is not much farther
/// from the vertices of the region than the closest of them (see FitSmoothSurfacesSettings::minRmsReduction); a curved type is fitted
/// only to more vertices than its parameters (5 of cylinder, 6 of cone, 4 of sphere, 7 of torus), and to fewer than twice as many only if it passes through them
/// within 1e-6 of the diagonal of the mesh (e.g. a coarse fillet of two rows of vertices); curved surfaces fitted to a different shape are rejected
/// (if their normals deviate from the normals of the triangles, or if a surface of revolution is cut by the region only on one side,
/// e.g. a cylinder fitted to a small bump, but a cone with its apex near a vertex of the region is kept); the regions far from all analytic surfaces
/// get B-spline surfaces, if they have one boundary loop not touching itself and at least 35 vertices;
/// the regions are given by the faces of the mesh, e.g. selected by the user or found by MeshComponents::getAllComponentsMap with separating edges;
/// \param face2region the region of every valid face of the mesh, the faces with invalid ids are ignored
/// \return the surface of every region from 0 to the largest id of the regions of the valid faces (so the regions after it are missing),
/// the regions without faces get planes with zero normals; or an error if the mesh has no triangles or zero size, or the operation is canceled;
/// the cancellation is checked in the calling thread, so it can wait for the fitting of B-spline surfaces in other threads
[[nodiscard]] MRMESH_API Expected<Vector<FittedSmoothSurface, RegionId>> fitSmoothSurfaces( const Mesh& mesh, const Face2RegionMap& face2region,
    const FitSmoothSurfacesSettings& settings = {}, const ProgressCallback& progress = {} );

/// fits a surface to one region of the mesh in the same way as fitSmoothSurfaces;
/// \param mp the mesh and its region, the whole mesh if the region is null
/// \return an error if the region has no triangles or the mesh has zero size, or the operation is canceled
[[nodiscard]] MRMESH_API Expected<FittedSmoothSurface> fitSmoothSurface( const MeshPart& mp, const FitSmoothSurfacesSettings& settings = {},
    const ProgressCallback& progress = {} );

/// signed distance from the point to the surface: positive outside of sphere, torus, cylinder and cone (away from the axis),
/// and in the direction of the normal of plane and B-spline surface; cylinder and cone are infinite here, and the cone has one nappe:
/// the distance from a point behind its apex is the distance to the apex; the distance to B-spline surface is to the point found by
/// FittedBSplineSurface::project;
/// the normal of plane, the axis of torus and the directions of cylinder and cone must be unit, as in fitted surfaces
[[nodiscard]] MRMESH_API double signedDistance( const SmoothSurface& s, const Vector3d& p );

/// unit normal of the surface at its point closest to given one, directed as in signedDistance, with the same requirements;
/// for a point on the axis of cylinder or cone some normal at the points closest to it, for a point behind the apex of cone the direction from the apex
[[nodiscard]] MRMESH_API Vector3d surfaceNormal( const SmoothSurface& s, const Vector3d& p );

} //namespace MR
