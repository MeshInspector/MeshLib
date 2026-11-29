#include "MRMeshSmoothSurfaces.h"
#include "MRBestFit.h"
#include "MRBitSet.h"
#include "MRBitSetParallelFor.h"
#include "MRBox.h"
#include "MRFittedBSplineSurface.h"
#include "MRLine3.h"
#include "MRMatrix3.h"
#include "MRMesh.h"
#include "MRParallelFor.h"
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
    Vector3d er = radialAndHeight( axis, p ).first.normalized();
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
/// plane, cylinder, cone, sphere and torus; a curved type is fitted only to at least twice as many points as its parameters,
/// since with fewer points their distances are too small by chance to compare the types
constexpr std::array<size_t, 5> cNumParams{ 3, 5, 6, 4, 7 };

/// the index of B-spline surface in SmoothSurface alternatives
constexpr size_t cBSpline = 5;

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
};

/// the faces of a region with their vertices and boundary
struct Region
{
    Vector<FaceId> faces;
    Vector<Vector3d> pts;
    /// the edges with the left face in the region and the right one not
    Vector<EdgeId> boundary;
};

/// fills the vertices and the boundary of the region with given faces; inRegion( f ) tells whether a valid face is in the region
template <typename InRegion>
void completeRegion( const Data& d, Region& reg, const InRegion& inRegion )
{
    const auto& topology = d.mesh->topology;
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
        reg.pts.push_back( d.pts[v] );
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
bool normalsAgree( const Data& d, const Vector<FaceId>& faces, const SmoothSurface& s )
{
    const double minCos = std::cos( d.settings.maxNormalAngle );
    Vector<char> deviated( faces.size() );
    forEachIndex( faces.size(), [&]( size_t i )
    {
        const FaceId f = faces[i];
        deviated[i] = std::abs( dot( surfaceNormal( s, d.centers[f] ), d.normals[f] ) ) < minCos;
    } );
    double bad = 0, total = 0;
    for ( size_t i = 0; i < faces.size(); ++i )
    {
        total += d.areas[faces[i]];
        if ( deviated[i] )
            bad += d.areas[faces[i]];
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
        const Vector3d q = d.pts[v] - axis->p;
        return std::atan2( dot( q, y ), dot( q, x ) );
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
                edgeLen += ( d.pts[topology.dest( e )] - d.pts[topology.org( e )] ).length();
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

/// minimizes the sum of squared distances from the points to the cylinder, the cone or the torus starting from given one
SmoothSurface refine( const SmoothSurface& s, const Vector<Vector3d>& pts )
{
    if ( const auto* cyl = std::get_if<Cylinder3d>( &s ) )
        return refineCylinder( pts, *cyl );
    if ( const auto* cone = std::get_if<Cone3d>( &s ) )
        return refineCone( pts, *cone );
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
    for ( FaceId f : subsample( reg.faces, 2000 ) )
    {
        ns.push_back( d.normals[f] );
        tangentPlanes.push_back( Plane3d::fromDirAndPt( d.normals[f], d.centers[f] ) );
        normalLines.emplace_back( d.centers[f], d.normals[f] );
    }

    Candidates best;
    auto consider = [&]( const auto& fitted, bool refined )
    {
        if ( !fitted )
            return;
        SmoothSurface s = *fitted;
        if ( refined && !pts.empty() )
            s = refine( s, pts );
        const size_t t = s.index();
        if ( pts.size() < 2 * cNumParams[t] || !isFinite( s ) || !normalsAgree( d, reg.faces, s ) )
            return;
        Fit r{ .surf = std::move( s ), .numParams = cNumParams[t] };
        measure( r, pts );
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
    for ( FaceId f : reg.faces )
        areaNormal += d.areas[f] * d.normals[f];
    if ( dot( plane.n, areaNormal ) < 0 )
        plane = -plane;
    best[0] = Fit{ .surf = plane, .numParams = cNumParams[0] };
    measure( *best[0], pts );

    const auto axis = findRevolutionAxis( normalLines );
    consider( findBestCylinderByNormals( sub, ns ), true );
    consider( findBestConeByTangentPlanes( sub, tangentPlanes ), true );
    if ( axis )
        consider( findBestConeWithAxis( sub, *axis ), true );
    consider( findBestSphere( sub ), false );
    if ( axis )
        consider( findBestTorusWithAxis( sub, *axis ), true );
    return best;
}

/// whether the boundary is one loop not touching itself
bool isSimpleLoop( const MeshTopology& topology, const Vector<EdgeId>& boundary )
{
    if ( boundary.empty() )
        return false;
    // the boundary edges sorted by their origins, then every origin has one edge
    Vector<std::pair<VertId, EdgeId>> byOrg;
    byOrg.reserve( boundary.size() );
    for ( EdgeId e : boundary )
        byOrg.emplace_back( topology.org( e ), e );
    std::sort( byOrg.begin(), byOrg.end() );
    for ( size_t i = 1; i < byOrg.size(); ++i )
        if ( byOrg[i].first == byOrg[i - 1].first )
            return false;
    size_t num = 0;
    EdgeId e = byOrg.front().second;
    do
    {
        const VertId next = topology.dest( e );
        const auto it = std::lower_bound( byOrg.begin(), byOrg.end(), std::pair{ next, EdgeId() } );
        if ( it == byOrg.end() || it->first != next )
            return false;
        e = it->second;
    } while ( ++num < byOrg.size() && e != byOrg.front().second );
    return num == byOrg.size() && e == byOrg.front().second;
}

/// B-spline surface fitted to the region, if it has one boundary loop not touching itself and enough vertices
Expected<std::optional<Fit>> fitBSpline( const Data& d, const Region& reg, const ProgressCallback& progress )
{
    if ( !isSimpleLoop( d.mesh->topology, reg.boundary ) )
        return std::optional<Fit>{};
    FaceBitSet region( d.mesh->topology.faceSize() );
    for ( FaceId f : reg.faces )
        region.set( f );
    // the threshold is a root-mean-square distance, and the tolerance is the maximum one, which is about 3 times larger for noisy vertices
    auto bs = fitBSplineSurfaceToMesh( { *d.mesh, &region }, { .tolerance = 3 * d.bsplineThreshold }, progress );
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
    if ( !( selected.rms > d.bsplineThreshold ) )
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
    ParallelFor( d.pts, [&]( VertId v ) { d.pts[v] = Vector3d( mesh.points[v] ); } );
    Box3d box;
    for ( VertId v : topology.getValidVerts() )
        box.include( d.pts[v] );
    d.diag = box.valid() ? box.diagonal() : 0;
    if ( !( d.diag > 0 ) )
        return unexpected( "Mesh is degenerate" );

    d.normals.resize( topology.faceSize() );
    d.centers.resize( topology.faceSize() );
    d.areas.resize( topology.faceSize(), 0.0 );
    BitSetParallelFor( topology.getFaceIds( region ), [&]( FaceId f )
    {
        if ( !topology.hasFace( f ) )
            return;
        const auto [a, b, c] = topology.getTriVerts( f );
        const Vector3d n = cross( d.pts[b] - d.pts[a], d.pts[c] - d.pts[a] );
        const double len = n.length();
        d.areas[f] = len / 2;
        d.normals[f] = len > 0 ? n / len : Vector3d();
        d.centers[f] = ( d.pts[a] + d.pts[b] + d.pts[c] ) / 3.0;
    } );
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
    auto d = makeData( mesh, nullptr );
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
    }, subprogress( progress, 0.0f, 0.5f ) ) )
        return unexpectedOperationCanceled();

    d->bsplineThreshold = settings.bsplineThreshold;
    if ( !( d->bsplineThreshold > 0 ) )
    {
        // the noise of the mesh: most regions are expected to have analytic surfaces; the lower median, so that a freeform region does not raise
        // the threshold above itself, of the regions with enough vertices, since the surfaces of the smaller ones pass near all their vertices;
        // not finite distances (e.g. of NaN vertices) are not taken
        constexpr size_t cMinPts = 2 * cNumParams.back();
        Vector<double> rms, smallRms;
        for ( RegionId r( 0 ); r < fits.endId(); ++r )
            if ( !regs[r].faces.empty() && std::isfinite( fits[r].rms ) )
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
