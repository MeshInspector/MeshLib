#pragma once

#include "MRMeshToStep.h"
#include "MRConstants.h"
#include "MRFittedBSplineSurface.h"
#include "MRLine3.h"
#include "MRMesh.h"
#include "MRMeshTopology.h"
#include "MRMeshSmoothSurfaces.h"
#include "MRVector2.h"
#include "MRVector3.h"
#include "MRProgressCallback.h"

#include <algorithm>
#include <optional>
#include <ostream>
#include <string>

namespace MR
{

namespace MeshToStep
{

using V3 = Vector3d;
using V2 = Vector2d;

const double cMaxFacetAngle = 35 * PI / 180;

/// the axis of cylinder, cone or torus
inline std::optional<Line3d> revolutionAxis( const SmoothSurface& s )
{
    if ( const auto* cyl = std::get_if<Cylinder3d>( &s ) )
        return cyl->mainAxis;
    if ( const auto* cone = std::get_if<Cone3d>( &s ) )
        return cone->axis;
    if ( const auto* torus = std::get_if<Torus3d>( &s ) )
        return Line3d( torus->center, torus->axis );
    return {};
}

/// signed distance from the point to the surface along its normal; B-spline surface is thus extended beyond its border by its tangent planes there,
/// so that the vertices on the boundaries of regions can be moved where it meets the surfaces of neighbour regions
/// (unlike signedDistance, which is to the closest point of the border there)
inline double normalDistance( const SmoothSurface& s, const V3& p )
{
    const auto* bs = std::get_if<std::shared_ptr<const FittedBSplineSurface>>( &s );
    if ( !bs )
        return signedDistance( s, p );
    const auto uv = ( *bs )->project( p );
    const V3 n = ( *bs )->surface.normal( uv );
    return dot( p - ( *bs )->surface.eval( uv ), n == V3() ? V3( 0, 0, 1 ) : n );
}

/// a part of the mesh bounded by the given edges, becoming one face of the result
struct Region
{
    SmoothSurface surf;
    double rms = 0;     ///< root-mean-square distance from the vertices of the region to its surface
    double maxDist = 0; ///< maximum distance from the vertices of the region to its surface
    FaceId facetOf;     ///< if valid, the region is this one triangle, and its plane passes through the vertices wherever they are moved
};

/// the unit normal (zero for a degenerate triangle), the center and the area of a triangle
struct TriData
{
    V3 normal, center;
    double area = 0;
};

/// the mesh with the positions of its vertices on the surfaces, and its subdivision on regions
struct Data
{
    const Mesh* mesh = nullptr;
    Vector<V3, VertId> pts;     ///< the vertices on the boundaries of regions are moved on the surfaces of all regions around them
    Face2RegionMap sub;         ///< region by face
    Vector<Region, RegionId> regions;
    double tol = 0;             ///< root-mean-square distance from the vertices to an analytic surface, above which a B-spline surface is tried (FitSmoothSurfacesSettings::bsplineThreshold)
    Vector<double, VertId> snapErr; ///< the maximum distance from a vertex on the boundaries of regions to their surfaces
    double edgeTol = 0;         ///< the precision of the curves and the vertices of the result, where all surfaces meet exactly
    double diag = 0;

    const MeshTopology& topology() const { return mesh->topology; }

    RegionId regionOf( FaceId f ) const { return getAt( sub, f ); }

    /// the edge separates two regions, or a region from a hole of the mesh
    bool isBoundary( EdgeId e ) const
    {
        const FaceId l = topology().left( e ), r = topology().right( e );
        return ( l || r ) && regionOf( l ) != regionOf( r );
    }

    /// the triangle by the initial positions of its vertices
    TriData triData( FaceId f ) const
    {
        const auto vs = topology().getTriVerts( f );
        const V3 a( mesh->points[vs[0]] ), b( mesh->points[vs[1]] ), c( mesh->points[vs[2]] );
        const V3 n = cross( b - a, c - a );
        const double len = n.length();
        return { .normal = len > 0 ? n / len : V3(), .center = ( a + b + c ) / 3.0, .area = len / 2 };
    }

    Vector<Vector<FaceId>, RegionId> facesOfRegions() const
    {
        Vector<Vector<FaceId>, RegionId> res( regions.size() );
        for ( FaceId f : topology().getValidFaces() )
            res[sub[f]].push_back( f );
        return res;
    }

    /// distinct vertices of given faces
    Vector<VertId> vertsOf( const Vector<FaceId>& faces ) const
    {
        Vector<VertId> res;
        res.reserve( faces.size() * 3 );
        for ( FaceId f : faces )
            for ( VertId v : topology().getTriVerts( f ) )
                res.push_back( v );
        std::sort( res.begin(), res.end() );
        res.erase( std::unique( res.begin(), res.end() ), res.end() );
        return res;
    }
};

/// prepares the data for the conversion of the mesh: every connected part of triangles not separated by faceBoundaries is a region
Data makeData( const Mesh& mesh, const UndirectedEdgeBitSet& faceBoundaries, const MeshToStepSettings& settings );

/// finds the surface of every region by fitSmoothSurfaces, and the tolerance if it is not given;
/// the regions enclosed by another one, whose surfaces do not meet along their boundaries, are faceted
Expected<void> fitRegions( Data& d, const ProgressCallback& cb );

/// moves the vertices on the boundaries of regions to the closest points lying on the surfaces of all regions around them;
/// if the surfaces do not meet in some vertices, then fits the surfaces again to make them meet there
void snapBoundaries( Data& d );

/// creates boundary representation of the regions, and writes it in STEP format
MeshToStepStats writeBRep( const Data& d, const std::string& name, std::ostream& out );

} //namespace MeshToStep

} //namespace MR
