#include "MRMeshSmoothSurfaces.h"
#include "MRBestFit.h"
#include "MRBitSet.h"
#include "MRBox.h"
#include "MRFittedBSplineSurface.h"
#include "MRLine3.h"
#include "MRMatrix3.h"
#include "MRMesh.h"
#include "MRParallelFor.h"
#include "MRRegionBoundary.h"
#include "MRTimer.h"

#include <array>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <optional>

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
        return ( rv.length() - h * std::tan( cone->angle ) ) * std::cos( cone->angle );
    }
    if ( const auto* sphere = std::get_if<Sphere3d>( &s ) )
        return sphere->distance( p );
    if ( const auto* torus = std::get_if<Torus3d>( &s ) )
        return torus->distance( p );
    const auto& bs = std::get<std::shared_ptr<const FittedBSplineSurface>>( s );
    assert( bs );
    const auto uv = bs->project( p );
    return dot( p - bs->surface.eval( uv ), bsplineNormal( *bs, uv ) );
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
    const Vector3d er = radialAndHeight( axis, p ).first.normalized();
    if ( !cone )
        return er;
    return er * std::cos( cone->angle ) - axis.d * std::sin( cone->angle );
}

namespace
{

/// the number of parameters of every analytic type in the order of SmoothSurface alternatives:
/// plane, cylinder, cone, sphere and torus; a curved type is fitted only to more points than its parameters
constexpr std::array<size_t, 5> cNumParams{ 3, 5, 6, 4, 7 };

/// the mesh in the form convenient for the fitting
struct Data
{
    const Mesh* mesh = nullptr;
    Vector<Vector3d, VertId> pts;
    Vector<Vector3d, FaceId> normals, centers;
    Vector<double, FaceId> areas;
    double diag = 0;
    double bsplineThreshold = 0;
    FitSmoothSurfacesSettings settings;

    Vector<Vector3d> pointsOf( const Vector<FaceId>& faces ) const
    {
        Vector<VertId> verts;
        verts.reserve( faces.size() * 3 );
        for ( FaceId f : faces )
            for ( VertId v : mesh->topology.getTriVerts( f ) )
                verts.push_back( v );
        std::sort( verts.begin(), verts.end() );
        verts.erase( std::unique( verts.begin(), verts.end() ), verts.end() );
        Vector<Vector3d> res;
        res.reserve( verts.size() );
        for ( VertId v : verts )
            res.push_back( pts[v] );
        return res;
    }

    std::vector<EdgeLoop> boundaryOf( const Vector<FaceId>& faces ) const
    {
        FaceBitSet region( mesh->topology.faceSize() );
        for ( FaceId f : faces )
            region.set( f );
        return findLeftBoundary( mesh->topology, &region );
    }
};

/// a surface with the distances from the vertices of its region
struct Fit
{
    SmoothSurface surf;
    double rms = 0;
    double maxDist = 0;
    size_t numPts = 0;
};

/// one pseudo-random element from each of maxNum equal ranges of v; not with a constant step, which can take one row of a regular grid
template<typename T>
Vector<T> subsample( const Vector<T>& v, size_t maxNum )
{
    if ( v.size() <= maxNum )
        return v;
    Vector<T> res;
    res.reserve( maxNum );
    std::uint64_t state = 0x9E3779B97F4A7C15ull;
    for ( size_t i = 0; i < maxNum; ++i )
    {
        const size_t begin = i * v.size() / maxNum, end = ( i + 1 ) * v.size() / maxNum;
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        res.push_back( v[begin + size_t( state >> 33 ) % ( end - begin )] );
    }
    return res;
}

/// computes the root-mean-square and the maximum distances from the points to the surface
void measure( Fit& r, const Vector<Vector3d>& pts, bool parallel = false )
{
    Vector<double> dists( pts.size() );
    auto dist = [&]( size_t i ) { dists[i] = std::abs( signedDistance( r.surf, pts[i] ) ); };
    if ( parallel )
        ParallelFor( dists, dist );
    else
        for ( size_t i = 0; i < pts.size(); ++i )
            dist( i );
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
bool normalsAgree( const Data& d, const Vector<FaceId>& faces, const SmoothSurface& s )
{
    const double minCos = std::cos( d.settings.maxNormalAngle );
    double bad = 0, total = 0;
    for ( FaceId f : faces )
    {
        total += d.areas[f];
        if ( std::abs( dot( surfaceNormal( s, d.centers[f] ), d.normals[f] ) ) < minCos )
            bad += d.areas[f];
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
bool boundedOnRevolution( const Data& d, const std::vector<EdgeLoop>& loops, const Vector<Vector3d>& pts, const Fit& fit )
{
    const auto axis = revolutionAxis( fit.surf );
    if ( !axis )
        return true;
    const Vector3d x = axis->d.perpendicular().first, y = cross( axis->d, x );
    int around = 0;
    for ( const auto& loop : loops )
    {
        double total = 0, prev = 0;
        for ( size_t i = 0; i <= loop.size(); ++i )
        {
            const Vector3d q = d.pts[d.mesh->topology.org( loop[i % loop.size()] )] - axis->p;
            const double ang = std::atan2( dot( q, y ), dot( q, x ) );
            if ( i > 0 )
                total += std::remainder( ang - prev, 2 * PI );
            prev = ang;
        }
        if ( std::abs( total ) > PI )
            ++around;
    }
    if ( around != 1 )
        return true;
    // a loop around the apex of a cone bounds it, the apex of a scanned cone is within the noise from the vertices
    if ( std::holds_alternative<Cone3d>( fit.surf ) )
    {
        const double tol = std::max( 5e-6 * d.diag, 3 * fit.rms );
        for ( const auto& p : pts )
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

/// minimizes the sum of squared distances from the points to the cylinder, the cone or the torus starting from given one
SmoothSurface refine( const SmoothSurface& s, const Vector<Vector3d>& pts )
{
    if ( pts.empty() )
        return s;
    if ( const auto* torus = std::get_if<Torus3d>( &s ) )
    {
        const auto refined = refineTorus( pts, *torus );
        if ( refined == *torus )
            return s;
        // without major radius it is a sphere
        if ( std::abs( refined.majorRadius ) < 1e-3 * refined.minorRadius )
            return Sphere3d( refined.center, refined.minorRadius );
        return refined;
    }
    SmoothSurface res = s;
    if ( const auto* cyl = std::get_if<Cylinder3d>( &s ) )
        res = refineCylinder( pts, *cyl );
    else if ( const auto* cone = std::get_if<Cone3d>( &s ) )
        res = refineCone( pts, *cone );
    return isFinite( res ) ? res : s;
}

/// the simplest of plane, cylinder, cone, sphere and torus, which fits the faces not much worse than the best of them
Fit fitAnalytic( const Data& d, const Vector<FaceId>& faces )
{
    const auto pts = d.pointsOf( faces );
    const auto sub = subsample( pts, 2000 );
    Vector<Vector3d> ns;
    Vector<Plane3d> tangentPlanes;
    Vector<Line3d> normalLines;
    for ( FaceId f : subsample( faces, 2000 ) )
    {
        ns.push_back( d.normals[f] );
        tangentPlanes.push_back( Plane3d::fromDirAndPt( d.normals[f], d.centers[f] ) );
        normalLines.emplace_back( d.centers[f], d.normals[f] );
    }

    // the best surface of every analytic type, in the order of SmoothSurface alternatives
    std::array<std::optional<Fit>, cNumParams.size()> best;
    auto consider = [&]( const auto& fitted, bool refined )
    {
        if ( !fitted )
            return;
        SmoothSurface s = *fitted;
        if ( refined )
            s = refine( s, pts );
        if ( pts.size() <= cNumParams[s.index()] || !isFinite( s ) || !normalsAgree( d, faces, s ) )
            return;
        Fit r{ .surf = std::move( s ) };
        measure( r, pts );
        auto& b = best[r.surf.index()];
        if ( !b || r.rms < b->rms )
            b = std::move( r );
    };

    // the plane is always kept (even not finite, e.g. for NaN vertices) and oriented as the triangles
    PointAccumulator acc;
    for ( const auto& p : pts )
        acc.addPoint( p );
    auto plane = acc.getBestPlane();
    Vector3d areaNormal;
    for ( FaceId f : faces )
        areaNormal += d.areas[f] * d.normals[f];
    if ( dot( plane.n, areaNormal ) < 0 )
        plane = -plane;
    best[0] = Fit{ .surf = plane };
    measure( *best[0], pts );

    const auto axis = findRevolutionAxis( normalLines );
    consider( findBestCylinderByNormals( sub, ns ), true );
    consider( findBestConeByTangentPlanes( sub, tangentPlanes ), true );
    if ( axis )
        consider( findBestConeWithAxis( sub, *axis ), true );
    consider( findBestSphere( sub ), false );
    if ( axis )
        consider( findBestTorusWithAxis( sub, *axis ), true );

    // only the surfaces bounding the region are taken; the boundary of the region is found only if needed
    std::optional<std::vector<EdgeLoop>> loops;
    std::array<std::optional<bool>, cNumParams.size()> boundedCache;
    auto bounded = [&]( size_t t )
    {
        if ( !boundedCache[t] )
        {
            if ( !loops && revolutionAxis( best[t]->surf ) )
                loops = d.boundaryOf( faces );
            boundedCache[t] = !loops || boundedOnRevolution( d, *loops, pts, *best[t] );
        }
        return *boundedCache[t];
    };

    // the smallest distance of the bounded surfaces
    std::array<size_t, cNumParams.size()> order;
    for ( size_t t = 0; t < order.size(); ++t )
        order[t] = t;
    std::sort( order.begin(), order.end(), [&]( size_t a, size_t b )
        { return ( best[a] ? best[a]->rms : DBL_MAX ) < ( best[b] ? best[b]->rms : DBL_MAX ); } );
    double minRms = DBL_MAX;
    for ( size_t t : order )
    {
        if ( best[t] && bounded( t ) )
        {
            minRms = best[t]->rms;
            break;
        }
    }

    // the simplest surface not minRmsReduction times farther than the closest one;
    // the distance below 1e-6 of the size of the mesh is not distinguished from zero
    const double limit = std::max( d.settings.minRmsReduction * minRms, 1e-6 * d.diag );
    for ( size_t t = 0; t < best.size(); ++t )
        if ( best[t] && best[t]->rms <= limit && bounded( t ) )
            return *best[t];
    return *best[0];
}

/// B-spline surface fitted to the faces, if they have one boundary loop not touching itself
std::optional<Fit> fitBSpline( const Data& d, const Vector<FaceId>& faces, const ProgressCallback& progress )
{
    const auto loops = d.boundaryOf( faces );
    if ( loops.size() != 1 )
        return {};
    Vector<VertId> loopVerts;
    for ( EdgeId e : loops[0] )
        loopVerts.push_back( d.mesh->topology.org( e ) );
    std::sort( loopVerts.begin(), loopVerts.end() );
    if ( std::adjacent_find( loopVerts.begin(), loopVerts.end() ) != loopVerts.end() )
        return {};
    FaceBitSet region( d.mesh->topology.faceSize() );
    for ( FaceId f : faces )
        region.set( f );
    // the threshold is a root-mean-square distance, and the tolerance is the maximum one, which is about 3 times larger for noisy vertices
    auto bs = fitBSplineSurfaceToMesh( { *d.mesh, &region }, { .tolerance = 3 * d.bsplineThreshold }, progress );
    if ( !bs )
        return {};
    Fit res{ .surf = std::shared_ptr<const FittedBSplineSurface>( std::make_shared<FittedBSplineSurface>( std::move( *bs ) ) ) };
    measure( res, d.pointsOf( faces ), true );
    return res;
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
FittedSmoothSurface toFitted( const Data& d, const Vector<FaceId>& faces, const Fit& fit )
{
    return {
        .surface = spanPoints( fit.surf, d.pointsOf( faces ) ),
        .rms = float( fit.rms ),
        .maxDist = float( fit.maxDist )
    };
}

/// replaces the fit with B-spline surface if the fit is farther than the threshold and the B-spline surface is minRmsReduction times closer
void improveByBSpline( const Data& d, const Vector<FaceId>& faces, Fit& fit, const ProgressCallback& progress = {} )
{
    if ( fit.rms > d.bsplineThreshold )
        if ( auto bs = fitBSpline( d, faces, progress ); bs && d.settings.minRmsReduction * bs->rms < fit.rms )
            fit = std::move( *bs );
}

/// the mesh data for the fitting of the faces of the region (all valid faces if region is null);
/// the size of the whole mesh is computed in any case
Expected<Data> makeData( const Mesh& mesh, const FaceBitSet* region )
{
    const auto& topology = mesh.topology;
    if ( topology.numValidFaces() <= 0 )
        return unexpected( "Mesh is empty" );

    Data d;
    d.mesh = &mesh;
    d.pts.resize( mesh.points.size() );
    for ( VertId v = 0_v; v < d.pts.endId(); ++v )
        d.pts[v] = Vector3d( mesh.points[v] );
    d.normals.resize( topology.faceSize() );
    d.centers.resize( topology.faceSize() );
    d.areas.resize( topology.faceSize(), 0.0 );
    Box3d box;
    for ( FaceId f : topology.getValidFaces() )
    {
        const auto [a, b, c] = topology.getTriVerts( f );
        for ( VertId v : { a, b, c } )
            box.include( d.pts[v] );
        if ( region && !region->test( f ) )
            continue;
        const Vector3d n = cross( d.pts[b] - d.pts[a], d.pts[c] - d.pts[a] );
        const double len = n.length();
        d.areas[f] = len / 2;
        d.normals[f] = len > 0 ? n / len : Vector3d();
        d.centers[f] = ( d.pts[a] + d.pts[b] + d.pts[c] ) / 3.0;
    }
    d.diag = box.valid() ? box.diagonal() : 0;
    if ( !( d.diag > 0 ) )
        return unexpected( "Mesh is degenerate" );
    return d;
}

} //anonymous namespace

Expected<FittedSmoothSurface> fitSmoothSurface( const MeshPart& mp, const FitSmoothSurfacesSettings& settings, const ProgressCallback& progress )
{
    MR_TIMER;
    auto d = makeData( mp.mesh, mp.region );
    if ( !d )
        return unexpected( std::move( d.error() ) );
    d->settings = settings;

    Vector<FaceId> faces;
    for ( FaceId f : mp.mesh.topology.getFaceIds( mp.region ) )
        if ( mp.mesh.topology.hasFace( f ) )
            faces.push_back( f );
    if ( faces.empty() )
        return unexpected( "Region is empty" );

    auto fit = fitAnalytic( *d, faces );
    if ( !reportProgress( progress, 0.1f ) )
        return unexpectedOperationCanceled();
    d->bsplineThreshold = settings.bsplineThreshold;
    if ( settings.allowBSplines && d->bsplineThreshold > 0 )
        improveByBSpline( *d, faces, fit, subprogress( progress, 0.1f, 1.0f ) );
    if ( !reportProgress( progress, 1.0f ) )
        return unexpectedOperationCanceled();
    return toFitted( *d, faces, fit );
}

Expected<Vector<FittedSmoothSurface, RegionId>> fitSmoothSurfaces( const Mesh& mesh, const Face2RegionMap& face2region,
    const FitSmoothSurfacesSettings& settings, const ProgressCallback& progress )
{
    MR_TIMER;
    auto d = makeData( mesh, nullptr );
    if ( !d )
        return unexpected( std::move( d.error() ) );
    d->settings = settings;

    Vector<Vector<FaceId>, RegionId> faces;
    for ( FaceId f : mesh.topology.getValidFaces() )
    {
        const RegionId r = face2region[f];
        if ( !r )
            continue;
        if ( r >= faces.size() )
            faces.resize( r + 1 );
        faces[r].push_back( f );
    }

    Vector<Fit, RegionId> fits( faces.size() );
    if ( !ParallelFor( fits, [&]( RegionId r )
    {
        if ( !faces[r].empty() )
            fits[r] = fitAnalytic( *d, faces[r] );
    }, subprogress( progress, 0.0f, 0.5f ) ) )
        return unexpectedOperationCanceled();

    d->bsplineThreshold = settings.bsplineThreshold;
    if ( !( d->bsplineThreshold > 0 ) )
    {
        // the noise of the mesh: most regions are expected to have analytic surfaces; the lower median, so that a freeform region does not raise
        // the threshold above itself, of the regions with enough vertices, since the surfaces of the smaller ones pass near all their vertices
        constexpr size_t cMinPts = 2 * cNumParams.back();
        Vector<double> rms, smallRms;
        for ( RegionId r( 0 ); r < fits.endId(); ++r )
            if ( !faces[r].empty() )
                ( fits[r].numPts >= cMinPts ? rms : smallRms ).push_back( fits[r].rms );
        if ( rms.empty() )
            rms = std::move( smallRms );
        if ( !rms.empty() )
        {
            const auto median = rms.begin() + ( rms.size() - 1 ) / 2;
            std::nth_element( rms.begin(), median, rms.end() );
            d->bsplineThreshold = 2.5 * *median;
        }
        d->bsplineThreshold = std::max( d->bsplineThreshold, 1e-6 * d->diag );
    }

    if ( settings.allowBSplines && !ParallelFor( fits, [&]( RegionId r )
    {
        if ( !faces[r].empty() )
            improveByBSpline( *d, faces[r], fits[r] );
    }, subprogress( progress, 0.5f, 1.0f ) ) )
        return unexpectedOperationCanceled();

    Vector<FittedSmoothSurface, RegionId> res( faces.size(), { .surface = Plane3d() } );
    for ( RegionId r( 0 ); r < fits.endId(); ++r )
        if ( !faces[r].empty() )
            res[r] = toFitted( *d, faces[r], fits[r] );
    reportProgress( progress, 1.0f );
    return res;
}

} //namespace MR
