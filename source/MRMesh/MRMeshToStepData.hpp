#pragma once

#include "MRMeshToStep.h"
#include "MRConstants.h"
#include "MRFittedBSplineSurface.h"
#include "MRLine3.h"
#include "MRMesh.h"
#include "MRMeshSmoothSurfaces.h"
#include "MRVector2.h"
#include "MRVector3.h"
#include "MRProgressCallback.h"

#include <algorithm>
#include <array>
#include <optional>
#include <ostream>
#include <string>

namespace MR
{

namespace MeshToStep
{

using V3 = Vector3d;
using V2 = Vector2d;
using Tri = std::array<int, 3>;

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
    int facetOf = -1;   ///< if not negative, the region is this one triangle, and its plane passes through the vertices wherever they are moved
};

/// the mesh in the form convenient for the algorithms below, and its subdivision on regions
struct Data
{
    const Mesh* mesh = nullptr;
    int nf = 0;
    Vector<V3> pts;       ///< by vertex; the vertices on the boundaries of regions are moved on the surfaces of all regions around them
    Vector<Tri> tris;     ///< by face; {-1,-1,-1} for invalid faces
    Vector<Tri> nbr;      ///< faces across the edges (v0v1, v1v2, v2v0), -1 if no face there
    Vector<V3> normals, centers;
    Vector<double> areas;
    Vector<int> sub;      ///< region by face, -1 for invalid faces
    Vector<Region> regions;
    double tol = 0;       ///< root-mean-square distance from the vertices to an analytic surface, above which a B-spline surface is tried (FitSmoothSurfacesSettings::bsplineThreshold)
    Vector<double> snapErr; ///< by vertex: the maximum distance from a vertex on the boundaries of regions to their surfaces
    double edgeTol = 0;   ///< the precision of the curves and the vertices of the result, where all surfaces meet exactly
    double diag = 0;

    bool valid( int f ) const { return tris[f][0] >= 0; }

    Vector<Vector<int>> facesOfRegions() const
    {
        Vector<Vector<int>> res( regions.size() );
        for ( int f = 0; f < nf; ++f )
            if ( valid( f ) )
                res[sub[f]].push_back( f );
        return res;
    }

    /// distinct vertices of given faces
    Vector<int> vertsOf( const Vector<int>& faces ) const
    {
        Vector<int> res;
        res.reserve( faces.size() * 3 );
        for ( int f : faces )
            for ( int v : tris[f] )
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

/// moves the vertices on the boundaries of regions to the closest points lying on the surfaces of all regions around them
void snapBoundaries( Data& d );

/// creates boundary representation of the regions, and writes it in STEP format
MeshToStepStats writeBRep( const Data& d, const std::string& name, std::ostream& out );

} //namespace MeshToStep

} //namespace MR
