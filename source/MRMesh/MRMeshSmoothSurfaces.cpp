#include "MRMeshSmoothSurfaces.h"
#include "MRAtan2.h"
#include "MRBestFit.h"
#include "MRBitSet.h"
#include "MRBox.h"
#include "MRFittedBSplineSurface.h"
#include "MRLine3.h"
#include "MRMatrix3.h"
#include "MRMesh.h"
#include "MRParallelFor.h"
#include "MRRegionBoundary.h"
#include "MRRingIterator.h"
#include "MRTimer.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <optional>
#include <thread>

namespace MR
{

namespace
{

/// unit normal of the B-spline surface, or (0,0,1) where it is not defined
Vector3d bsplineNormal( const FittedBSplineSurface& bs, const Vector2d& uv )
{
    const Vector3d n = bs.surface.normal( uv );
    return n == Vector3d() ? Vector3d( 0, 0, 1 ) : n;
}

/// the radial vector from the axis to the point, and the position of the point along the axis
std::pair<Vector3d, double> radialAndHeight( const Line3d& axis, const Vector3d& p )
{
    const Vector3d d = p - axis.p;
    const double h = dot( d, axis.d );
    return { d - h * axis.d, h };
}

/// the position of the point along the line of the cone surface in its plane, from the apex
double alongCone( const Cone3d& cone, double rho, double h )
{
    return rho * std::sin( cone.angle ) + h * std::cos( cone.angle );
}

} //anonymous namespace

double signedDistance( const SmoothSurface& s, const Vector3d& p )
{
    if ( const auto* plane = std::get_if<Plane3d>( &s ) )
        return plane->distance( p );
    if ( const auto* cyl = std::get_if<Cylinder3d>( &s ) )
        return radialAndHeight( cyl->mainAxis, p ).first.length() - cyl->radius;
    if ( const auto* cone = std::get_if<Cone3d>( &s ) )
    {
        const auto [rv, h] = radialAndHeight( cone->axis, p );
        const double rho = rv.length();
        // behind the apex the apex is the closest point
        if ( alongCone( *cone, rho, h ) < 0 )
            return std::sqrt( sqr( rho ) + sqr( h ) );
        return rho * std::cos( cone->angle ) - h * std::sin( cone->angle );
    }
    if ( const auto* sphere = std::get_if<Sphere3d>( &s ) )
        return sphere->distance( p );
    if ( const auto* torus = std::get_if<Torus3d>( &s ) )
        return torus->distance( p );
    const auto& bs = std::get<std::shared_ptr<const FittedBSplineSurface>>( s );
    assert( bs );
    // the distance to the projection, which is not along the normal e.g. at the border of the surface; only its sign is from the normal
    const auto uv = bs->project( p );
    const Vector3d v = p - bs->surface.eval( uv );
    const double dist = v.length();
    return dot( v, bsplineNormal( *bs, uv ) ) < 0 ? -dist : dist;
}

Vector3d surfaceNormal( const SmoothSurface& s, const Vector3d& p )
{
    if ( const auto* plane = std::get_if<Plane3d>( &s ) )
        return plane->n;
    if ( const auto* sphere = std::get_if<Sphere3d>( &s ) )
        return ( p - sphere->center ).normalized();
    if ( const auto* torus = std::get_if<Torus3d>( &s ) )
        return torus->normal( p );
    if ( const auto* bs = std::get_if<std::shared_ptr<const FittedBSplineSurface>>( &s ) )
    {
        assert( *bs );
        return bsplineNormal( **bs, ( *bs )->project( p ) );
    }
    const auto* cone = std::get_if<Cone3d>( &s );
    const Line3d axis = cone ? cone->axis : std::get<Cylinder3d>( s ).mainAxis;
    const auto [rv, h] = radialAndHeight( axis, p );
    if ( cone && alongCone( *cone, rv.length(), h ) < 0 )
    {
        // behind the apex: from the apex
        const Vector3d n = ( p - axis.p ).normalized();
        return n == Vector3d() ? -axis.d : n;
    }
    Vector3d er = rv.normalized();
    // on the axis any radial direction
    if ( er == Vector3d() )
        er = axis.d.perpendicular().first;
    if ( !cone )
        return er;
    return er * std::cos( cone->angle ) - axis.d * std::sin( cone->angle );
}

namespace
{

/// the number of parameters of every analytic type in the order of SmoothSurface alternatives:
/// plane, cylinder, cone, sphere and torus; a curved type is fitted only to more points than its parameters, and is taken for fewer than twice as many
/// points only if it passes through them exactly, since otherwise its distances are too small by chance to compare the types
constexpr std::array<size_t, 5> cNumParams{ 3, 5, 6, 4, 7 };

/// the index of B-spline surface in SmoothSurface alternatives
constexpr size_t cBSpline = 5;

/// fitBSplineSurfaceToMesh needs at least this many vertices
constexpr size_t cMinBSplineVerts = 35;

/// the computations over this many elements or more are parallel
constexpr size_t cMinParallel = 4096;

template <typename F>
void forEachIndex( size_t size, F&& f )
{
    if ( size >= cMinParallel )
        ParallelFor( size_t( 0 ), size, f );
    else
        for ( size_t i = 0; i < size; ++i )
            f( i );
}

struct Data
{
    const Mesh* mesh = nullptr;
    double diag = 0;
    double bsplineThreshold = 0;
    FitSmoothSurfacesSettings settings;

    Vector3d pt( VertId v ) const { return Vector3d( mesh->points[v] ); }
};

/// the faces of a region with their unit normals, centers and areas, and the vertices and the boundary of the region
struct Region
{
    Vector<FaceId> faces;
    Vector<Vector3d> normals, centers;
    Vector<double> areas;
    Vector<Vector3d> pts;
    /// the edges with the left face in the region and the right one not
    Vector<EdgeId> boundary;

    /// frees the data needed only for the analytic fits
    void releaseAnalyticData()
    {
        normals = {};
        centers = {};
        areas = {};
        boundary = {};
    }
};

/// fills the region with given faces; inRegion( f ) tells whether a valid face is in the region
template <typename InRegion>
void completeRegion( const Data& d, Region& reg, const InRegion& inRegion )
{
    const auto& topology = d.mesh->topology;
    reg.normals.resize( reg.faces.size() );
    reg.centers.resize( reg.faces.size() );
    reg.areas.resize( reg.faces.size() );
    forEachIndex( reg.faces.size(), [&]( size_t i )
    {
        const auto [a, b, c] = topology.getTriVerts( reg.faces[i] );
        const Vector3d pa = d.pt( a ), pb = d.pt( b ), pc = d.pt( c );
        const Vector3d n = cross( pb - pa, pc - pa );
        const double len = n.length();
        reg.areas[i] = len / 2;
        reg.normals[i] = len > 0 ? n / len : Vector3d();
        reg.centers[i] = ( pa + pb + pc ) / 3.0;
    } );

    Vector<VertId> verts;
    verts.reserve( reg.faces.size() * 3 );
    for ( FaceId f : reg.faces )
    {
        for ( EdgeId e : leftRing( topology, f ) )
        {
            verts.push_back( topology.org( e ) );
            const FaceId r = topology.right( e );
            if ( !r || !inRegion( r ) )
                reg.boundary.push_back( e );
        }
    }
    std::sort( verts.begin(), verts.end() );
    verts.erase( std::unique( verts.begin(), verts.end() ), verts.end() );
    reg.pts.reserve( verts.size() );
    for ( VertId v : verts )
        reg.pts.push_back( d.pt( v ) );
}

/// a surface with the distances from the vertices of its region
struct Fit
{
    SmoothSurface surf;
    double rms = 0;
    double maxDist = 0;
    size_t numPts = 0;
    /// the number of parameters of the surface, the number of control points for B-spline surface
    size_t numParams = 0;
};

/// the root-mean-square distance scaled to sqrt( sum of squared distances / ( points - parameters ) ), so that the surfaces with more parameters
/// are not favored for few points; not finite for not finite distances
double score( const Fit& fit )
{
    if ( fit.numPts <= fit.numParams )
        return DBL_MAX;
    return fit.rms * std::sqrt( double( fit.numPts ) / double( fit.numPts - fit.numParams ) );
}

/// the best surface of every type in the order of SmoothSurface alternatives, only the ones bounding the region; the plane is always present
using Candidates = std::array<std::optional<Fit>, cBSpline + 1>;

/// the simplest of the candidates with the score not minRmsReduction times larger than the smallest one
Fit select( const Data& d, const Candidates& cands )
{
    double minScore = DBL_MAX;
    for ( const auto& c : cands )
        if ( c )
            minScore = std::min( minScore, score( *c ) ); // not finite scores are not taken
    // the distance below 1e-6 of the size of the mesh is not distinguished from zero
    const double limit = std::max( std::max( 1.0, double( d.settings.minRmsReduction ) ) * minScore, 1e-6 * d.diag );
    for ( const auto& c : cands )
        if ( c && score( *c ) <= limit )
            return *c;
    return *cands[0];
}

/// the surface passing so close to the points is selected if it is the simplest one, even after B-spline surface is added
bool passesExactly( const Data& d, const Fit& fit )
{
    return score( fit ) <= 1e-6 * d.diag;
}

/// one element from each of maxNum equal ranges of v
template<typename T>
Vector<T> subsample( const Vector<T>& v, size_t maxNum )
{
    Vector<T> res;
    res.reserve( std::min( v.size(), maxNum ) );
    forEachSubsampledIndex( v.size(), maxNum, [&]( size_t i ) { res.push_back( v[i] ); } );
    return res;
}

/// computes the root-mean-square and the maximum distances from the points to the surface
void measure( Fit& r, const Vector<Vector3d>& pts )
{
    Vector<double> dists( pts.size() );
    forEachIndex( pts.size(), [&]( size_t i ) { dists[i] = std::abs( signedDistance( r.surf, pts[i] ) ); } );
    double sum = 0, mx = 0;
    for ( double x : dists )
    {
        sum += sqr( x );
        mx = std::max( mx, x );
    }
    r.rms = pts.empty() ? 0 : std::sqrt( sum / double( pts.size() ) );
    r.maxDist = mx;
    r.numPts = pts.size();
}

/// the normals of the triangles must mostly agree with the normals of a curved surface, otherwise it is fitted to a shape of different kind,
/// e.g. a thin cylinder to a small bump
bool normalsAgree( const Data& d, const Region& reg, const SmoothSurface& s )
{
    const double minCos = std::cos( d.settings.maxNormalAngle );
    Vector<char> deviated( reg.faces.size() );
    forEachIndex( reg.faces.size(), [&]( size_t i )
    {
        deviated[i] = std::abs( dot( surfaceNormal( s, reg.centers[i] ), reg.normals[i] ) ) < minCos;
    } );
    double bad = 0, total = 0;
    for ( size_t i = 0; i < reg.faces.size(); ++i )
    {
        total += reg.areas[i];
        if ( deviated[i] )
            bad += reg.areas[i];
    }
    return bad <= d.settings.maxDeviatedArea * total;
}

/// the axis of cylinder, cone or torus
std::optional<Line3d> revolutionAxis( const SmoothSurface& s )
{
    if ( const auto* cyl = std::get_if<Cylinder3d>( &s ) )
        return cyl->mainAxis;
    if ( const auto* cone = std::get_if<Cone3d>( &s ) )
        return cone->axis;
    if ( const auto* torus = std::get_if<Torus3d>( &s ) )
        return Line3d( torus->center, torus->axis );
    return {};
}

/// a region on a surface of revolution with exactly one boundary loop going around the axis would be unbounded on one side,
/// e.g. a small bump on a plane, fitted by a cylinder
bool boundedOnRevolution( const Data& d, const Region& reg, const Fit& fit )
{
    const auto axis = revolutionAxis( fit.surf );
    if ( !axis )
        return true;
    const auto& topology = d.mesh->topology;
    const Vector3d x = axis->d.perpendicular().first, y = cross( axis->d, x );
    auto angle = [&]( VertId v )
    {
        const Vector3d q = d.pt( v ) - axis->p;
        return MR::atan2( dot( q, y ), dot( q, x ) );
    };
    // 2 pi times the number of the boundary loops around the axis counted with their directions: zero for a band between two loops,
    // as for a region without loops around the axis
    double total = 0;
    for ( EdgeId e : reg.boundary )
        total += std::remainder( angle( topology.dest( e ) ) - angle( topology.org( e ) ), 2 * PI );
    if ( std::abs( total ) < PI )
        return true;
    // a loop around the apex of a cone bounds it: the apex of a scanned cone is within the noise from the vertices,
    // and the apex of a remeshed or blunt one is within the typical edge length
    if ( std::holds_alternative<Cone3d>( fit.surf ) )
    {
        double edgeLen = 0;
        for ( FaceId f : reg.faces )
            for ( EdgeId e : leftRing( topology, f ) )
                edgeLen += ( d.pt( topology.dest( e ) ) - d.pt( topology.org( e ) ) ).length();
        edgeLen /= 3.0 * double( reg.faces.size() );
        const double tol = std::max( { 5e-6 * d.diag, 3 * fit.rms, edgeLen } );
        for ( const auto& p : reg.pts )
            if ( ( p - axis->p ).length() < tol )
                return true;
    }
    return false;
}

bool isFinite( const SmoothSurface& s )
{
    if ( const auto* plane = std::get_if<Plane3d>( &s ) )
        return plane->n.isFinite() && std::isfinite( plane->d );
    if ( const auto* cyl = std::get_if<Cylinder3d>( &s ) )
        return cyl->center().isFinite() && cyl->direction().isFinite() && std::isfinite( cyl->radius );
    if ( const auto* cone = std::get_if<Cone3d>( &s ) )
        return cone->center().isFinite() && cone->direction().isFinite() && std::isfinite( cone->angle );
    if ( const auto* sphere = std::get_if<Sphere3d>( &s ) )
        return sphere->center.isFinite() && std::isfinite( sphere->radius );
    if ( const auto* torus = std::get_if<Torus3d>( &s ) )
        return torus->center.isFinite() && torus->axis.isFinite() && std::isfinite( torus->majorRadius + torus->minorRadius );
    return true;
}

/// minimizes the sum of squared distances from the points to the curved surface starting from given one
SmoothSurface refine( const SmoothSurface& s, const Vector<Vector3d>& pts )
{
    if ( const auto* cyl = std::get_if<Cylinder3d>( &s ) )
        return refineCylinder( pts, *cyl );
    if ( const auto* cone = std::get_if<Cone3d>( &s ) )
        return refineCone( pts, *cone );
    if ( const auto* sphere = std::get_if<Sphere3d>( &s ) )
        return refineSphere( pts, *sphere );
    const auto& torus = std::get<Torus3d>( s );
    const auto refined = refineTorus( pts, torus );
    // without major radius it is a sphere
    if ( refined != torus && std::abs( refined.majorRadius ) < 1e-3 * refined.minorRadius )
        return Sphere3d( refined.center, refined.minorRadius );
    return refined;
}

/// the best plane, cylinder, cone, sphere and torus of the region, which bound it
Candidates fitAnalytic( const Data& d, const Region& reg )
{
    const auto& pts = reg.pts;
    const auto sub = subsample( pts, 2000 );
    Vector<Vector3d> ns;
    Vector<Plane3d> tangentPlanes;
    Vector<Line3d> normalLines;
    forEachSubsampledIndex( reg.faces.size(), 2000, [&]( size_t i )
    {
        ns.push_back( reg.normals[i] );
        tangentPlanes.push_back( Plane3d::fromDirAndPt( reg.normals[i], reg.centers[i] ) );
        normalLines.emplace_back( reg.centers[i], reg.normals[i] );
    } );

    Candidates best;
    auto consider = [&]( const auto& fitted )
    {
        if ( !fitted )
            return;
        SmoothSurface s = *fitted;
        // not refined for too few points; a torus can become a sphere
        const size_t minParams = std::holds_alternative<Torus3d>( s ) ? cNumParams[3] : cNumParams[s.index()];
        if ( pts.size() <= minParams )
            return;
        s = refine( s, pts );
        const size_t t = s.index();
        if ( pts.size() <= cNumParams[t] || !isFinite( s ) || !normalsAgree( d, reg, s ) )
            return;
        Fit r{ .surf = std::move( s ), .numParams = cNumParams[t] };
        measure( r, pts );
        if ( pts.size() < 2 * cNumParams[t] && !passesExactly( d, r ) )
            return;
        if ( !( !best[t] || r.rms < best[t]->rms ) || !boundedOnRevolution( d, reg, r ) )
            return;
        best[t] = std::move( r );
    };

    // the plane is always kept (even not finite, e.g. for NaN vertices) and oriented as the triangles
    PointAccumulator acc;
    for ( const auto& p : pts )
        acc.addPoint( p );
    auto plane = acc.getBestPlane();
    Vector3d areaNormal;
    for ( size_t i = 0; i < reg.faces.size(); ++i )
        areaNormal += reg.areas[i] * reg.normals[i];
    if ( dot( plane.n, areaNormal ) < 0 )
        plane = -plane;
    best[0] = Fit{ .surf = plane, .numParams = cNumParams[0] };
    measure( *best[0], pts );
    // no other surface is selected instead of the plane passing so close
    if ( passesExactly( d, *best[0] ) )
        return best;

    const auto axis = findRevolutionAxis( normalLines );
    consider( findBestCylinderByNormals( sub, ns ) );
    consider( findBestConeByTangentPlanes( sub, tangentPlanes ) );
    if ( axis )
        consider( findBestConeWithAxis( sub, *axis ) );
    consider( findBestSphere( sub ) );
    if ( axis )
        consider( findBestTorusWithAxis( sub, *axis ) );
    return best;
}

/// B-spline surface fitted to the region, if it has enough vertices and one boundary loop not touching itself
Expected<std::optional<Fit>> fitBSpline( const Data& d, const Region& reg, const ProgressCallback& progress )
{
    if ( reg.pts.size() < cMinBSplineVerts )
        return std::optional<Fit>{};
    // a copy of the region, so that the fitting allocates in proportion to the region and not to the whole mesh
    Mesh part;
    {
        FaceBitSet region( d.mesh->topology.faceSize() );
        for ( FaceId f : reg.faces )
            region.set( f );
        part.addMeshPart( { *d.mesh, &region }, PartMapping{} );
    }
    const auto& topology = part.topology;
    const auto loops = findLeftBoundary( topology );
    if ( loops.size() != 1 )
        return std::optional<Fit>{};
    Vector<VertId> loopVerts;
    for ( EdgeId e : loops[0] )
        loopVerts.push_back( topology.org( e ) );
    std::sort( loopVerts.begin(), loopVerts.end() );
    if ( std::adjacent_find( loopVerts.begin(), loopVerts.end() ) != loopVerts.end() )
        return std::optional<Fit>{};
    // the threshold is a root-mean-square distance, and the tolerance is the maximum one, which is about 3 times larger for noisy vertices
    auto bs = fitBSplineSurfaceToMesh( part, { .tolerance = 3 * d.bsplineThreshold }, progress );
    if ( !bs )
    {
        if ( bs.error() == stringOperationCanceled() )
            return unexpectedOperationCanceled();
        return std::optional<Fit>{};
    }
    const size_t numParams = bs->surface.controlPoints.size();
    Fit res{ .surf = std::shared_ptr<const FittedBSplineSurface>( std::make_shared<FittedBSplineSurface>( std::move( *bs ) ) ), .numParams = numParams };
    measure( res, reg.pts );
    return res;
}

/// adds B-spline surface to the candidates and selects again if the selected surface is farther than the threshold
Expected<void> improveByBSpline( const Data& d, const Region& reg, Candidates& cands, Fit& selected, const ProgressCallback& progress )
{
    if ( !( selected.rms > d.bsplineThreshold ) || passesExactly( d, selected ) )
        return {};
    auto bs = fitBSpline( d, reg, progress );
    if ( !bs )
        return unexpected( std::move( bs.error() ) );
    if ( *bs )
    {
        cands[cBSpline] = std::move( **bs );
        selected = select( d, cands );
    }
    return {};
}

/// the center and the length of the cylinder and the height of the cone span the points
SmoothSurface spanPoints( SmoothSurface s, const Vector<Vector3d>& pts )
{
    if ( auto* cyl = std::get_if<Cylinder3d>( &s ) )
    {
        MinMaxd range;
        for ( const auto& p : pts )
            range.include( dot( p - cyl->center(), cyl->direction() ) );
        cyl->center() += range.center() * cyl->direction();
        cyl->length = range.size();
    }
    else if ( auto* cone = std::get_if<Cone3d>( &s ) )
    {
        cone->height = 0;
        for ( const auto& p : pts )
            cone->height = std::max( cone->height, dot( p - cone->center(), cone->direction() ) );
    }
    return s;
}

/// the public form of the fit
FittedSmoothSurface toFitted( const Region& reg, const Fit& fit )
{
    return {
        .surface = spanPoints( fit.surf, reg.pts ),
        .rms = float( fit.rms ),
        .maxDist = float( fit.maxDist )
    };
}

Expected<Data> makeData( const Mesh& mesh )
{
    if ( mesh.topology.numValidFaces() <= 0 )
        return unexpected( "Mesh is empty" );
    Data d;
    d.mesh = &mesh;
    const auto box = mesh.computeBoundingBox();
    d.diag = box.valid() ? double( box.diagonal() ) : 0;
    if ( !( d.diag > 0 ) )
        return unexpected( "Mesh is degenerate" );
    return d;
}

} //anonymous namespace

Expected<FittedSmoothSurface> fitSmoothSurface( const MeshPart& mp, const FitSmoothSurfacesSettings& settings, const ProgressCallback& progress )
{
    MR_TIMER;
    auto d = makeData( mp.mesh );
    if ( !d )
        return unexpected( std::move( d.error() ) );
    d->settings = settings;

    const auto& topology = mp.mesh.topology;
    Region reg;
    for ( FaceId f : topology.getFaceIds( mp.region ) )
        if ( topology.hasFace( f ) )
            reg.faces.push_back( f );
    if ( reg.faces.empty() )
        return unexpected( "Region is empty" );
    completeRegion( *d, reg, [&]( FaceId f ) { return !mp.region || mp.region->test( f ); } );

    auto cands = fitAnalytic( *d, reg );
    auto fit = select( *d, cands );
    if ( !reportProgress( progress, 0.1f ) )
        return unexpectedOperationCanceled();
    d->bsplineThreshold = settings.bsplineThreshold;
    if ( settings.allowBSplines && d->bsplineThreshold > 0 )
        if ( auto res = improveByBSpline( *d, reg, cands, fit, subprogress( progress, 0.1f, 1.0f ) ); !res )
            return unexpected( std::move( res.error() ) );
    if ( !reportProgress( progress, 1.0f ) )
        return unexpectedOperationCanceled();
    return toFitted( reg, fit );
}

Expected<Vector<FittedSmoothSurface, RegionId>> fitSmoothSurfaces( const Mesh& mesh, const Face2RegionMap& face2region,
    const FitSmoothSurfacesSettings& settings, const ProgressCallback& progress )
{
    MR_TIMER;
    auto d = makeData( mesh );
    if ( !d )
        return unexpected( std::move( d.error() ) );
    d->settings = settings;

    Vector<Region, RegionId> regs;
    for ( FaceId f : mesh.topology.getValidFaces() )
    {
        const RegionId r = getAt( face2region, f );
        if ( !r )
            continue;
        if ( r >= regs.size() )
            regs.resize( r + 1 );
        regs[r].faces.push_back( f );
    }

    Vector<Candidates, RegionId> cands( regs.size() );
    Vector<Fit, RegionId> fits( regs.size() );
    if ( !ParallelFor( fits, [&]( RegionId r )
    {
        if ( regs[r].faces.empty() )
            return;
        completeRegion( *d, regs[r], [&]( FaceId f ) { return getAt( face2region, f ) == r; } );
        cands[r] = fitAnalytic( *d, regs[r] );
        fits[r] = select( *d, cands[r] );
        regs[r].releaseAnalyticData();
    }, subprogress( progress, 0.0f, 0.5f ) ) )
        return unexpectedOperationCanceled();

    d->bsplineThreshold = settings.bsplineThreshold;
    if ( !( d->bsplineThreshold > 0 ) )
    {
        // the noise of the mesh: most regions are expected to have analytic surfaces; the lower median, so that a freeform region does not raise
        // the threshold above itself, of the regions with enough vertices, since the surfaces of the smaller ones pass near all their vertices
        // (the smaller regions get no B-spline surfaces anyway); not finite distances (e.g. of NaN vertices) are not taken
        constexpr size_t cMinPts = 2 * cNumParams.back();
        static_assert( cMinPts <= cMinBSplineVerts );
        Vector<double> rms;
        for ( RegionId r( 0 ); r < fits.endId(); ++r )
            if ( fits[r].numPts >= cMinPts && std::isfinite( fits[r].rms ) )
                rms.push_back( fits[r].rms );
        if ( !rms.empty() )
        {
            const auto median = rms.begin() + ( rms.size() - 1 ) / 2;
            std::nth_element( rms.begin(), median, rms.end() );
            d->bsplineThreshold = 2.5 * *median;
        }
        d->bsplineThreshold = std::max( d->bsplineThreshold, 1e-6 * d->diag );
    }

    if ( settings.allowBSplines )
    {
        // the fitting of B-spline surface can be long, so it is canceled from inside, and reports the progress if it runs in the calling thread
        const auto sp = subprogress( progress, 0.5f, 1.0f );
        std::atomic<bool> canceled{ false };
        const auto callingThread = std::this_thread::get_id();
        float done = 0;
        auto report = [&]( float p )
        {
            done = p;
            if ( !reportProgress( sp, p ) )
                canceled = true;
            return !canceled;
        };
        const ProgressCallback regionProgress = [&]( float )
        {
            if ( std::this_thread::get_id() == callingThread )
                report( done );
            return !canceled;
        };
        const bool completed = ParallelFor( fits, [&]( RegionId r )
        {
            if ( regs[r].faces.empty() || canceled )
                return;
            if ( !improveByBSpline( *d, regs[r], cands[r], fits[r], regionProgress ) )
                canceled = true;
        }, report );
        if ( !completed || canceled )
            return unexpectedOperationCanceled();
    }

    Vector<FittedSmoothSurface, RegionId> res( regs.size(), { .surface = Plane3d() } );
    for ( RegionId r( 0 ); r < fits.endId(); ++r )
        if ( !regs[r].faces.empty() )
            res[r] = toFitted( regs[r], fits[r] );
    reportProgress( progress, 1.0f );
    return res;
}

} //namespace MR
