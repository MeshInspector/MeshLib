#include "MRBestFit.h"
#include "MRAtan2.h"
#include "MRPlane3.h"
#include "MRLine3.h"
#include "MRAffineXf3.h"
#include "MRMesh.h"
#include "MRPointCloud.h"
#include "MRTimer.h"
#include "MRPolylineEdgeIterator.h"
#include "MRBox.h"
#include "MRSymMatrix2.h"
#include "MRVector.h"
#include <MRPch/MREigenCore.h>
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable: 4244) // conversion from double to float
#pragma warning(disable: 4464) // relative include path contains '..'
#endif
#include <unsupported/Eigen/NonLinearOptimization>
#ifdef _MSC_VER
#pragma warning(pop)
#endif
#include <cassert>

namespace MR
{

void PointAccumulator::addPoint( const Vector3d & pt )
{
    sumWeight_ += 1;
    momentum1_ += pt;
    momentum2_ += outerSquare( pt );
}

void PointAccumulator::addPoint( const Vector3d & pt, double weight )
{
    sumWeight_ += weight;
    momentum1_ += weight * pt;
    momentum2_ += weight * outerSquare( pt );
}

bool PointAccumulator::getCenteredCovarianceEigen( Vector3d & centroid, Matrix3d & eigenvectors, Vector3d & eigenvalues ) const
{
    if ( sumWeight_ <= 0 )
    {
        assert( false );
        return false;
    }

    const double rW = 1.0 / sumWeight_;
    centroid = rW * momentum1_;

    // covariance matrix relative to centroid
    const auto cov = momentum2_ - rW * outerSquare( momentum1_ );
    eigenvalues = cov.eigens( &eigenvectors );
    return true;
}

bool PointAccumulator::getCenteredCovarianceEigen( Vector3f& centroid, Matrix3f& eigenvectors, Vector3f& eigenvalues ) const
{
    Vector3d centroidd;
    Matrix3d eigenvectorsd;
    Vector3d eigenvaluesd;
    bool res = getCenteredCovarianceEigen( centroidd, eigenvectorsd, eigenvaluesd );
    centroid = Vector3f( centroidd );
    eigenvectors = Matrix3f( eigenvectorsd );
    eigenvalues = Vector3f( eigenvaluesd );
    return res;
}

AffineXf3d PointAccumulator::getBasicXf() const
{
    Vector3d centroid;
    Matrix3d eigenvectors;
    Vector3d eigenvalues;
    [[maybe_unused]] bool ok = getCenteredCovarianceEigen( centroid, eigenvectors, eigenvalues );
    assert( ok );

    AffineXf3d res;
    res.b = centroid;
    if ( mixed( eigenvectors.x, eigenvectors.y, eigenvectors.z ) < 0.0f )
        eigenvectors.z = -eigenvectors.z;
    res.A = eigenvectors.transposed();
    return res;
}

std::array<AffineXf3d, 4> PointAccumulator::get4BasicXfs() const
{
    Vector3d centroid;
    Matrix3d eigenvectors;
    Vector3d eigenvalues;
    [[maybe_unused]] bool ok = getCenteredCovarianceEigen( centroid, eigenvectors, eigenvalues );
    assert( ok );

    std::array<AffineXf3d, 4> res;
    res[0].b = res[1].b = res[2].b = res[3].b = centroid;

    const auto exy = cross( eigenvectors.x, eigenvectors.y );
    res[0].A = Matrix3d::fromColumns(  eigenvectors.x,  eigenvectors.y,  exy );
    res[1].A = Matrix3d::fromColumns(  eigenvectors.x, -eigenvectors.y, -exy );
    res[2].A = Matrix3d::fromColumns( -eigenvectors.x,  eigenvectors.y, -exy );
    res[3].A = Matrix3d::fromColumns( -eigenvectors.x, -eigenvectors.y,  exy );

    return res;
}

std::array<AffineXf3f, 4> PointAccumulator::get4BasicXfs3f() const
{
    const auto ds = get4BasicXfs();
    return { AffineXf3f( ds[0] ), AffineXf3f( ds[1] ), AffineXf3f( ds[2] ), AffineXf3f( ds[3] ) };
}

Plane3d PointAccumulator::getBestPlane() const
{
    Vector3d centroid;
    Matrix3d eigenvectors;
    Vector3d eigenvalues;
    if ( !getCenteredCovarianceEigen( centroid, eigenvectors, eigenvalues ) )
        return {};

    return Plane3d::fromDirAndPt( eigenvectors.x, centroid );
}

Line3d PointAccumulator::getBestLine() const
{
    Vector3d centroid;
    Matrix3d eigenvectors;
    Vector3d eigenvalues;
    if ( !getCenteredCovarianceEigen( centroid, eigenvectors, eigenvalues ) )
        return {};

    return { centroid, eigenvectors.z };
}

void accumulatePoints( PointAccumulator& accum, const std::vector<Vector3f>& points, const AffineXf3f* xf )
{
    MR_TIMER;
    for ( const auto& p : points )
        accum.addPoint( p.transformed( xf ) );
}

void accumulateWeighedPoints( PointAccumulator& accum, const std::vector<Vector3f>& points, const std::vector<float>& weights, const AffineXf3f* xf )
{
    MR_TIMER;
    assert( points.size() == weights.size() );
    for ( auto i = 0; i < points.size(); ++i )
        accum.addPoint( points[i].transformed( xf ), weights[i] );
}

void accumulateFaceCenters( PointAccumulator& accum, const MeshPart& mp, const AffineXf3f* xf /*= nullptr */ )
{
    MR_TIMER;
    const auto& topology = mp.mesh.topology;
    const auto& edgePerFaces = topology.edgePerFace();
    const auto& faceIds = topology.getFaceIds( mp.region );
    for ( auto f : faceIds )
    {
        if ( mp.region && !topology.hasFace( f ) )
            continue; // skip region-faces, which does not actually exist
        auto edge = edgePerFaces[f];
        if ( edge.valid() )
        {
            VertId v0, v1, v2;
            topology.getLeftTriVerts( edge, v0, v1, v2 );
            //area of triangle corresponds to the weight of each point
            float triArea = mp.mesh.leftDirDblArea( edge ).length();
            auto center = ( 1 / 3.0f ) * Vector3f{ mp.mesh.points[v0] + mp.mesh.points[v1] + mp.mesh.points[v2] };
            accum.addPoint( center.transformed( xf ), triArea );
        }
    }
}

void accumulateLineCenters( PointAccumulator& accum, const Polyline3& pl, const AffineXf3f* xf )
{
    MR_TIMER;
    const auto& topology = pl.topology;
    for ( auto edge : undirectedEdges(topology) )
    {
        const auto& p1 = pl.orgPnt( edge );
        const auto& p2 = pl.destPnt( edge );
        auto center = (p1 + p2) / 2.0f;
        const float length = ( p1 - p2 ).length();
        accum.addPoint( center.transformed( xf ), length );
    }
}

void accumulatePoints( PointAccumulator& accum, const PointCloudPart& pcp, const AffineXf3f* xf )
{
    MR_TIMER;
    for ( auto v : pcp.cloud.getVertIds( pcp.region ) )
        accum.addPoint( pcp.cloud.points[v].transformed( xf ) );
}

void PlaneAccumulator::addPlane( const Plane3d & pl )
{
    mat_ += outerSquare( pl.n );
    rhs_ += pl.d * pl.n;
}

Vector3d PlaneAccumulator::findBestCrossPoint( const Vector3d & p0, double tol, int * rank, Vector3d * space ) const
{
    return p0 + mat_.pseudoinverse( tol, rank, space ) * ( rhs_ - mat_ * p0 );
}

Vector3f PlaneAccumulator::findBestCrossPoint( const Vector3f & p0, float tol, int * rank, Vector3f * space ) const
{
    Vector3d mySpace;
    Vector3f res{ findBestCrossPoint( Vector3d{ p0 }, tol, rank, space ? &mySpace : nullptr ) };
    if ( space )
        *space = Vector3f( mySpace );
    return res;
}

namespace
{

/// relative tolerance of the eigenvalue gaps and ranks in the axis fits below, which use SymMatrix3::eigensJacobi, precise also for small eigenvalues:
/// a smaller gap means that the axis is not defined by the data, e.g. for the normals of half a degree of a cylinder the gap is about 6e-6 of the largest eigenvalue
constexpr double cEigenTol = 1e-6;

template <typename V>
std::optional<Sphere<V>> findBestSphereT( const Vector<V>& points )
{
    V mean;
    for ( const auto& p : points )
        mean += p;
    if ( !points.empty() )
        mean /= double( points.size() );
    // |d - c|^2 = r^2 for the centered points d = p - mean is linear in c and s = r^2 - |c|^2: |d|^2 = 2 * dot( d, c ) + s;
    // since sum d = 0, its least squares solution decouples: ( sum d d^T ) c = sum d |d|^2 / 2 and s = mean |d|^2
    double s = 0;
    for ( const auto& p : points )
        s += ( p - mean ).lengthSq();
    s /= double( points.size() );
    decltype( outerSquare( mean ) ) m;
    V rhs;
    for ( const auto& p : points )
    {
        const V d = p - mean;
        m += outerSquare( d );
        // subtracting s changes nothing in exact arithmetic (sum d = 0), but avoids the cancellation, which costs a digit on short arcs
        rhs += ( d.lengthSq() - s ) * d;
    }
    // the center is not unique if the points are on a line (circle) or in a plane (sphere): then the pseudoinverse gives the minimum-norm c
    const V c = m.pseudoinverse() * rhs / 2.0;
    const double r2 = s + c.lengthSq();
    if ( !( r2 > 0 ) || !std::isfinite( r2 ) )
        return {};
    return Sphere<V>( mean + c, std::sqrt( r2 ) );
}

/// the distances from the points to the sphere with the parameters: the shift of the center from c0, radius;
/// the functor for Eigen::LevenbergMarquardt
struct SphereDistances
{
    const Vector<Vector3d>& points;
    Vector3d c0;

    int values() const { return int( points.size() ); }
    int operator()( const Eigen::VectorXd& x, Eigen::VectorXd& f ) const
    {
        const Vector3d c = c0 + Vector3d( x[0], x[1], x[2] );
        for ( int i = 0; i < values(); ++i )
            f[i] = ( points[i] - c ).length() - std::abs( x[3] );
        return 0;
    }
    /// the derivatives of a distance by the center: -e, by the radius: -1, where e is the unit direction from the center to the point
    int df( const Eigen::VectorXd& x, Eigen::MatrixXd& jac ) const
    {
        const Vector3d c = c0 + Vector3d( x[0], x[1], x[2] );
        for ( int i = 0; i < values(); ++i )
        {
            const Vector3d e = ( points[i] - c ).normalized();
            jac.row( i ) << -e.x, -e.y, -e.z, x[3] < 0 ? 1 : -1;
        }
        return 0;
    }
};

/// the distances from the points to the torus with the parameters: the shift of the center from c0, not-unit axis, major and minor radii;
/// the functor for Eigen::LevenbergMarquardt
struct TorusDistances
{
    const Vector<Vector3d>& points;
    Vector3d c0;

    Torus3d torus( const Eigen::VectorXd& x ) const
    {
        return Torus3d( c0 + Vector3d( x[0], x[1], x[2] ), Vector3d( x[3], x[4], x[5] ).normalized(), std::abs( x[6] ), std::abs( x[7] ) );
    }
    int values() const { return int( points.size() ); }
    int operator()( const Eigen::VectorXd& x, Eigen::VectorXd& f ) const
    {
        const auto t = torus( x );
        for ( int i = 0; i < values(); ++i )
            f[i] = t.distance( points[i] );
        return 0;
    }
    /// the derivatives of a distance by the center: -n, by the not-unit axis: majorRadius * dot( n, axis ) * e / |axis|,
    /// by the radii: -dot( n, e ) and -1, where n is the normal of the torus and e is the unit direction from the axis to the point
    int df( const Eigen::VectorXd& x, Eigen::MatrixXd& jac ) const
    {
        const auto t = torus( x );
        const double rLen = 1 / Vector3d( x[3], x[4], x[5] ).length();
        for ( int i = 0; i < values(); ++i )
        {
            const Vector3d d = points[i] - t.center, n = t.normal( points[i] );
            const Vector3d e = ( d - dot( d, t.axis ) * t.axis ).normalized();
            const Vector3d da = t.majorRadius * dot( n, t.axis ) * rLen * e;
            jac.row( i ) << -n.x, -n.y, -n.z, da.x, da.y, da.z, x[6] < 0 ? dot( n, e ) : -dot( n, e ), x[7] < 0 ? 1 : -1;
        }
        return 0;
    }
};

/// the distances from the points to the infinite cylinder with the parameters: the shift of an axis point from c0, not-unit axis, radius;
/// the functor for Eigen::LevenbergMarquardt
struct CylinderDistances
{
    const Vector<Vector3d>& points;
    Vector3d c0;

    int values() const { return int( points.size() ); }
    int operator()( const Eigen::VectorXd& x, Eigen::VectorXd& f ) const
    {
        const Vector3d c = c0 + Vector3d( x[0], x[1], x[2] ), a = Vector3d( x[3], x[4], x[5] ).normalized();
        for ( int i = 0; i < values(); ++i )
            f[i] = cross( points[i] - c, a ).length() - std::abs( x[6] );
        return 0;
    }
    /// the derivatives of a distance by the axis point: -e, by the not-unit axis: -dot( p - c, axis ) * e / |axis|, by the radius: -1,
    /// where e is the unit direction from the axis to the point
    int df( const Eigen::VectorXd& x, Eigen::MatrixXd& jac ) const
    {
        const Vector3d c = c0 + Vector3d( x[0], x[1], x[2] ), a = Vector3d( x[3], x[4], x[5] ).normalized();
        const double rLen = 1 / Vector3d( x[3], x[4], x[5] ).length();
        for ( int i = 0; i < values(); ++i )
        {
            const Vector3d d = points[i] - c;
            const double h = dot( d, a );
            const Vector3d e = ( d - h * a ).normalized();
            const Vector3d da = -h * rLen * e;
            jac.row( i ) << -e.x, -e.y, -e.z, da.x, da.y, da.z, x[6] < 0 ? 1 : -1;
        }
        return 0;
    }
};

/// the distances from the points to the lines of the cone surface with the parameters: the shift of an axis point from c0 along u and v,
/// not-unit axis, the radius at the axis point, angle; a distance is ( rho - r ) * cos( angle ) - h * sin( angle ), where h is the position
/// of the point along the axis from the axis point and rho is its distance to the axis; unlike the apex, these parameters stay finite
/// as the cone tends to a cylinder, so the minimization converges there too; the functor for Eigen::LevenbergMarquardt
struct ConeDistances
{
    const Vector<Vector3d>& points;
    Vector3d c0, u, v;

    Vector3d axisPoint( const Eigen::VectorXd& x ) const { return c0 + x[0] * u + x[1] * v; }
    int values() const { return int( points.size() ); }
    int operator()( const Eigen::VectorXd& x, Eigen::VectorXd& f ) const
    {
        const Vector3d c = axisPoint( x ), a = Vector3d( x[2], x[3], x[4] ).normalized();
        const double cs = std::cos( x[6] ), sn = std::sin( x[6] );
        for ( int i = 0; i < values(); ++i )
        {
            const Vector3d d = points[i] - c;
            const double h = dot( d, a );
            f[i] = ( ( d - h * a ).length() - x[5] ) * cs - h * sn;
        }
        return 0;
    }
    /// the derivatives of a distance by the axis point: -n, by the not-unit axis: -( h * cos + rho * sin ) * e / |axis|, by the radius: -cos,
    /// by the angle: -( h * cos + ( rho - r ) * sin ), where e is the unit direction from the axis to the point, and n = e * cos - axis * sin
    /// is the normal of the cone
    int df( const Eigen::VectorXd& x, Eigen::MatrixXd& jac ) const
    {
        const Vector3d c = axisPoint( x ), a = Vector3d( x[2], x[3], x[4] ).normalized();
        const double rLen = 1 / Vector3d( x[2], x[3], x[4] ).length();
        const double cs = std::cos( x[6] ), sn = std::sin( x[6] );
        for ( int i = 0; i < values(); ++i )
        {
            const Vector3d d = points[i] - c;
            const double h = dot( d, a );
            const Vector3d r = d - h * a;
            const double rho = r.length();
            const Vector3d e = r.normalized(), n = cs * e - sn * a;
            const Vector3d da = -( h * cs + rho * sn ) * rLen * e;
            jac.row( i ) << -dot( n, u ), -dot( n, v ), da.x, da.y, da.z, -cs, -( h * cs + ( rho - x[5] ) * sn );
        }
        return 0;
    }
};

/// minimizes the sum of squared values of the functor F{ points, args... } by Levenberg-Marquardt method starting from x;
/// if there are more than maxPoints points, then the minimization uses only that many of them (one from each of equal ranges), which bounds its time
/// (but not fewer than the number of parameters), and x is changed only if the sum over all the points does not grow
template <typename F, typename... Args>
void minimizeByPoints( const Vector<Vector3d>& points, Eigen::VectorXd& x, size_t maxPoints, const Args&... args )
{
    maxPoints = std::max( maxPoints, size_t( x.size() ) );
    if ( points.size() <= maxPoints )
    {
        F f{ points, args... };
        Eigen::LevenbergMarquardt<F> lm( f );
        lm.minimize( x );
        return;
    }
    Vector<Vector3d> sample;
    sample.reserve( maxPoints );
    forEachSubsampledIndex( points.size(), maxPoints, [&]( size_t i ) { sample.push_back( points[i] ); } );
    Eigen::VectorXd res = x;
    {
        F f{ sample, args... };
        Eigen::LevenbergMarquardt<F> lm( f );
        lm.minimize( res );
    }
    const F all{ points, args... };
    Eigen::VectorXd dists( all.values() );
    all( x, dists );
    const double given = dists.squaredNorm();
    all( res, dists );
    if ( dists.squaredNorm() <= given )
        x = res;
}

/// the cylinder with given axis (with unit direction) and radius, and the center and the length spanning the projections of the points on the axis
Cylinder3d cylinderSpanning( const Vector<Vector3d>& points, const Line3d& axis, double radius )
{
    MinMaxd range;
    for ( const auto& p : points )
        range.include( dot( p - axis.p, axis.d ) );
    return Cylinder3d( axis.p + range.center() * axis.d, axis.d, radius, range.size() );
}

/// the cone with given apex, axis and angle, and the height spanning the points
Cone3d coneSpanning( const Vector<Vector3d>& points, const Line3d& axis, double angle )
{
    double height = 0;
    for ( const auto& p : points )
        height = std::max( height, std::abs( dot( p - axis.p, axis.d ) ) );
    return Cone3d( axis, angle, height );
}

} //anonymous namespace

std::optional<Sphere3d> findBestSphere( const Vector<Vector3d>& points )
{
    return findBestSphereT( points );
}

std::optional<Sphere2d> findBestCircle( const Vector<Vector2d>& points )
{
    return findBestSphereT( points );
}

std::optional<Line3d> findRevolutionAxis( const Vector<Line3d>& normalLines )
{
    // the axis has zero reciprocal product with every normal line (p, n): in Pluecker coordinates (d, m) of the axis, dot( d, p x n ) + dot( m, n ) = 0;
    // the points are centered and scaled to make both parts of the coordinates comparable, so |p x n| <= |n|
    Vector3d c;
    for ( const auto& l : normalLines )
        c += l.p;
    if ( !normalLines.empty() )
        c /= double( normalLines.size() );
    double sc = 0;
    for ( const auto& l : normalLines )
        sc = std::max( sc, ( l.p - c ).length() );
    if ( !( sc > 0 ) )
        return {};
    // for given unit d, the best m = -nn^+ b^T d with b = sum ( p x n ) n^T and nn = sum n n^T, and the cost is dot( d, s d ),
    // where s sums the outer squares of the residuals of the least squares fit of p x n by b nn^+ n
    Matrix3d b = Matrix3d::zero();
    SymMatrix3d nn;
    for ( const auto& l : normalLines )
    {
        b += outer( cross( ( l.p - c ) / sc, l.d ), l.d );
        nn += outerSquare( l.d );
    }
    int rank = 0;
    const auto nnInv = nn.pseudoinverse( cEigenTol, &rank );
    SymMatrix3d s;
    for ( const auto& l : normalLines )
        s += outerSquare( cross( ( l.p - c ) / sc, l.d ) - b * ( nnInv * l.d ) );
    Matrix3d vecs;
    const auto eig = s.eigensJacobi( &vecs );
    // the direction is not unique if the two smallest eigenvalues of s are close relative to the trace of nn, which bounds them:
    // e.g. all lines through the center of a sphere cross its normals;
    // the position is not unique if nn has rank 1: e.g. any line along the normal of a plane crosses its normals
    if ( !( eig[1] - eig[0] > cEigenTol * nn.trace() ) || rank < 2 )
        return {};
    const Vector3d d = vecs.x;
    Vector3d m = -( nnInv * ( b.transposed() * d ) );
    m -= dot( m, d ) * d;
    return Line3d( c + sc * cross( d, m ), d );
}

std::optional<Cylinder3d> findBestCylinderByNormals( const Vector<Vector3d>& points, const Vector<Vector3d>& normals )
{
    SymMatrix3d nn;
    for ( const auto& n : normals )
        nn += outerSquare( n );
    Matrix3d vecs;
    const auto eig = nn.eigensJacobi( &vecs );
    // the axis is not unique if the two smallest eigenvalues are close, e.g. for the normals of a plane or of a sphere cap
    if ( !( eig[1] - eig[0] > cEigenTol * eig[2] ) )
        return {};
    const Vector3d a = vecs.x;
    const auto [u, v] = a.perpendicular();
    Vector<Vector2d> proj( points.size() );
    for ( size_t i = 0; i < points.size(); ++i )
        proj[i] = Vector2d( dot( points[i], u ), dot( points[i], v ) );
    const auto circle = findBestCircle( proj );
    if ( !circle )
        return {};
    const Vector3d c = circle->center.x * u + circle->center.y * v;
    return cylinderSpanning( points, Line3d( c, a ), circle->radius );
}

std::optional<Cone3d> findBestConeWithAxis( const Vector<Vector3d>& points, const Line3d& axis )
{
    // the generator of the cone fitted orthogonally to the points (h, rho): the position along the axis and the distance to it
    const Vector3d a = axis.d.normalized();
    PointAccumulator acc;
    for ( const auto& p : points )
    {
        const Vector3d d = p - axis.p;
        const double h = dot( d, a );
        acc.addPoint( Vector3d( h, ( d - h * a ).length(), 0 ) );
    }
    if ( !acc.valid() )
        return {};
    const auto l = acc.getBestLine();
    // a constant distance (a cylinder) or a constant position (a plane) gives no cone; so do coincident points: then the line goes along z
    const double angle = MR::atan2( std::abs( l.d.y ), std::abs( l.d.x ) );
    // MR::atan2 can give a finite angle for a NaN argument, e.g. pi/4 for a NaN l.d.y and a finite l.d.x
    if ( std::isnan( l.d.x + l.d.y ) || !( angle > 1e-6 && angle < PI / 2 - 1e-6 ) )
        return {};
    return coneSpanning( points, Line3d( axis.p + a * ( l.p.x - l.p.y * l.d.x / l.d.y ), l.d.x * l.d.y > 0 ? a : -a ), angle );
}

std::optional<Cone3d> findBestConeByTangentPlanes( const Vector<Vector3d>& points, const Vector<Plane3d>& tangentPlanes )
{
    // all unit normals make the same angle with the axis a: their tips are in the plane dot( a, x ) = k
    Vector<Vector3d> tips;
    tips.reserve( tangentPlanes.size() );
    Vector3d tipsCenter;
    // the apex is on all tangent planes
    PlaneAccumulator apexAcc;
    for ( const auto& plane : tangentPlanes )
    {
        const auto pl = plane.normalized();
        if ( pl.n == Vector3d{} )
            continue; // e.g. the plane of a degenerate triangle
        tips.push_back( pl.n );
        tipsCenter += pl.n;
        apexAcc.addPlane( pl );
    }
    if ( tips.empty() )
        return {};
    tipsCenter /= double( tips.size() );
    SymMatrix3d cov;
    for ( const auto& t : tips )
        cov += outerSquare( t - tipsCenter );
    Matrix3d vecs;
    const auto eig = cov.eigensJacobi( &vecs );
    // the tips do not define the plane if they are on a line (two distinct normals) or coincide (parallel planes);
    // k is about zero if the planes are tangent to a cylinder
    const Vector3d a = vecs.x;
    if ( !( eig[1] - eig[0] > cEigenTol * eig[2] ) || !( std::abs( dot( a, tipsCenter ) ) > 1e-6 ) )
        return {};
    Vector3d center;
    for ( const auto& p : points )
        center += p;
    int rank = 0;
    const Vector3d apex = apexAcc.findBestCrossPoint( center / double( points.size() ), std::numeric_limits<double>::epsilon(), &rank );
    if ( rank < 3 )
        return {};
    double sumH = 0, sumHH = 0, sumHR = 0;
    for ( const auto& p : points )
    {
        const Vector3d d = p - apex;
        const double h = dot( d, a );
        sumH += h;
        sumHH += h * h;
        sumHR += std::abs( h ) * ( d - h * a ).length();
    }
    if ( !( sumHH > 0 ) )
        return {};
    const double angle = std::atan( sumHR / sumHH );
    if ( !( angle > 1e-6 ) )
        return {};
    return coneSpanning( points, Line3d( apex, sumH < 0 ? -a : a ), angle );
}

std::optional<Torus3d> findBestTorusWithAxis( const Vector<Vector3d>& points, const Line3d& axis )
{
    const Vector3d a = axis.d.normalized();
    Vector<Vector2d> rh( points.size() );
    for ( size_t i = 0; i < points.size(); ++i )
    {
        const Vector3d d = points[i] - axis.p;
        const double h = dot( d, a );
        rh[i] = Vector2d( ( d - h * a ).length(), h );
    }
    const auto circle = findBestCircle( rh );
    if ( !circle || !( circle->center.x > 0 ) )
        return {};
    return Torus3d( axis.p + a * circle->center.y, a, circle->center.x, circle->radius );
}

Sphere3d refineSphere( const Vector<Vector3d>& points, const Sphere3d& sphere, size_t maxPoints )
{
    if ( points.size() < 5 )
        return sphere;
    // see the comments in refineTorus
    Eigen::VectorXd x( 4 );
    x << 0, 0, 0, sphere.radius;
    minimizeByPoints<SphereDistances>( points, x, maxPoints, sphere.center );
    const Sphere3d res( sphere.center + Vector3d( x[0], x[1], x[2] ), std::abs( x[3] ) );
    return std::isfinite( res.center.x + res.center.y + res.center.z + res.radius ) ? res : sphere;
}

Torus3d refineTorus( const Vector<Vector3d>& points, const Torus3d& torus, size_t maxPoints )
{
    // the center is shifted from the given one, so the relative tolerances of the minimization do not depend on the distance to the origin;
    // the minimization accepts only the steps decreasing the sum of squared distances
    Eigen::VectorXd x( 8 );
    x << 0, 0, 0, torus.axis.x, torus.axis.y, torus.axis.z, torus.majorRadius, torus.minorRadius;
    minimizeByPoints<TorusDistances>( points, x, maxPoints, torus.center );
    const auto res = TorusDistances{ points, torus.center }.torus( x );
    return std::isfinite( res.center.x + res.center.y + res.center.z + res.axis.x + res.axis.y + res.axis.z + res.majorRadius + res.minorRadius ) ? res : torus;
}

Cylinder3d refineCylinder( const Vector<Vector3d>& points, const Cylinder3d& cylinder, size_t maxPoints )
{
    // the minimization needs at least as many points as it has parameters
    if ( points.size() < 7 )
        return cylinder;
    // see the comments in refineTorus
    Eigen::VectorXd x( 7 );
    x << 0, 0, 0, cylinder.direction().x, cylinder.direction().y, cylinder.direction().z, cylinder.radius;
    minimizeByPoints<CylinderDistances>( points, x, maxPoints, cylinder.center() );
    const Vector3d c = cylinder.center() + Vector3d( x[0], x[1], x[2] ), a = Vector3d( x[3], x[4], x[5] ).normalized();
    const double radius = std::abs( x[6] );
    if ( !std::isfinite( c.x + c.y + c.z + a.x + a.y + a.z + radius ) || a == Vector3d() )
        return cylinder;
    return cylinderSpanning( points, Line3d( c, a ), radius );
}

Cone3d refineCone( const Vector<Vector3d>& points, const Cone3d& cone, size_t maxPoints, double roundingEps )
{
    assert( roundingEps > 0 );
    if ( points.size() < 7 )
        return cone;
    // the axis point at the mean position of the points along the axis, which moves in the plane orthogonal to the given axis
    // (so an axis turned by 90 degrees from the given one cannot be reached, which a refinement hardly needs)
    const Vector3d a0 = cone.direction().normalized();
    double meanH = 0;
    for ( const auto& p : points )
        meanH += dot( p - cone.apex(), a0 );
    meanH /= double( points.size() );
    const Vector3d c0 = cone.apex() + meanH * a0;
    const auto [u, v] = a0.perpendicular();
    // see the comments in refineTorus
    Eigen::VectorXd x( 7 );
    x << 0, 0, a0.x, a0.y, a0.z, meanH * std::tan( cone.angle ), cone.angle;
    minimizeByPoints<ConeDistances>( points, x, maxPoints, c0, u, v );
    if ( !x.allFinite() )
        return cone;
    const Vector3d c = ConeDistances{ points, c0, u, v }.axisPoint( x );
    Vector3d a = Vector3d( x[2], x[3], x[4] ).normalized();
    // the same cone with the angle in [0, pi/2]: the distances only change the sign if pi is added to the angle,
    // and keep their values if both the angle and the axis change the sign
    double angle = std::remainder( x[6], PI );
    if ( angle < 0 )
    {
        angle = -angle;
        a = -a;
    }
    // the radius is zero at the apex; it is infinitely far at the zero angle (the points of a cylinder), and then it is placed where
    // the deviation from the cylinder near the points equals what rounding with roundingEps moves the cone there (see the header);
    // so is a farther apex of a slim cone, whose angle then grows
    double apexDist = x[5] / std::tan( angle );
    double halfLength = 0, extent = 0;
    for ( const auto& p : points )
    {
        halfLength = std::max( halfLength, std::abs( dot( p - c, a ) ) );
        extent = std::max( extent, ( p - c ).length() );
    }
    const double maxApexDist = std::max( std::sqrt( halfLength * std::abs( x[5] ) / roundingEps ), extent );
    if ( !( std::abs( apexDist ) <= maxApexDist ) )
    {
        apexDist = maxApexDist;
        angle = std::atan( std::abs( x[5] ) / maxApexDist );
    }
    const Vector3d apex = c - apexDist * a;
    if ( !std::isfinite( apex.x + apex.y + apex.z + a.x + a.y + a.z + angle ) || a == Vector3d() )
        return cone;
    return coneSpanning( points, Line3d( apex, a ), angle );
}

} //namespace MR
