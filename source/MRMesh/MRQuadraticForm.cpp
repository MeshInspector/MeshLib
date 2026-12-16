#include "MRQuadraticForm.h"
#include <algorithm>
#include <limits>
#include <type_traits>

namespace MR
{

template <typename V>
std::pair< QuadraticForm<V>, V > sum(
    const QuadraticForm<V> & q0, const V & x0,
    const QuadraticForm<V> & q1, const V & x1,
    bool minAmong01 )
{
    using T = typename QuadraticForm<V>::T;
    QuadraticForm<V> q2;
    V x2;

    q2.A = q0.A + q1.A;

    if ( minAmong01 )
    {
        const auto c0 = q0.c + q1.eval( x0 - x1 );
        const auto c1 = q0.eval( x0 - x1 ) + q1.c;
        if ( c0 <= c1 )
        {
            q2.c = c0;
            x2 = x0;
        }
        else
        {
            q2.c = c1;
            x2 = x1;
        }
    }
    else
    {
        const auto center = T(0.5) * ( x0 + x1 );
        const auto b = q0.A * ( x0 - center ) + q1.A * ( x1 - center );
        if constexpr ( std::is_same_v<T, float> )
        {
            // b is orthogonal to the null space of q2.A (the intersection of those of q0.A and q1.A), so a small regularization
            // does not move x2 along it, but it stops x2 from running away along directions whose eigenvalues are float rounding errors;
            // solved in double, since the regularized matrix is too ill-conditioned for a float inverse
            using VD = std::conditional_t<V::elements == 3, Vector3d, Vector2d>;
            using SMD = typename VD::SymMatrixType;
            auto A = SMD( q2.A );
            A += SMD::diagonal( 8 * std::numeric_limits<T>::epsilon() * A.trace() );
            x2 = V( A.inverse() * VD( b ) ) + center;
        }
        else
            x2 = q2.A.pseudoinverse() * b + center;
        q2.c = q0.eval( x0 - x2 ) + q1.eval( x1 - x2 );
    }

    return { q2, x2 };
}

template <typename T>
T sumMinValue(
    const QuadraticForm3<T> & q0, const Vector3<T> & x0,
    const QuadraticForm3<T> & q1, const Vector3<T> & x1 )
{
    // with A = A0 + A1, h = ( x0 - x1 ) / 2, b = ( A0 - A1 ) * h, the minimum is c0 + c1 + h^T A h - b^T A^-1 b;
    // in double even for float forms, since the last two terms nearly cancel each other if the minimum is small
    const auto A0 = SymMatrix3d( q0.A );
    const auto A1 = SymMatrix3d( q1.A );
    const auto h = 0.5 * ( Vector3d( x0 ) - Vector3d( x1 ) );
    const auto a0h = A0 * h;
    const auto a1h = A1 * h;
    auto b = a0h - a1h;
    double res = dot( h, a0h + a1h );

    // A = L D L^T, b^T A^-1 b = sum of y_i^2 / d_i, where L y = b;
    // too small pivots d_i are only rounding errors of a singular matrix, and b is orthogonal to its null space
    auto A = A0 + A1;
    const auto minPivot = 8 * double( std::numeric_limits<T>::epsilon() ) * A.trace();
    if ( A.xx > minPivot )
    {
        const auto r = 1 / A.xx;
        const auto ly = A.xy * r;
        const auto lz = A.xz * r;
        res -= b.x * b.x * r;
        A.yy -= ly * A.xy;
        A.yz -= ly * A.xz;
        A.zz -= lz * A.xz;
        b.y -= ly * b.x;
        b.z -= lz * b.x;
    }
    if ( A.yy > minPivot )
    {
        const auto r = 1 / A.yy;
        const auto lz = A.yz * r;
        res -= b.y * b.y * r;
        A.zz -= lz * A.yz;
        b.z -= lz * b.y;
    }
    if ( A.zz > minPivot )
        res -= b.z * b.z / A.zz;
    return T( std::max( res, 0.0 ) + double( q0.c ) + double( q1.c ) );
}

template <typename V>
QuadraticForm<V> sumAt(
    const QuadraticForm<V> & q0, const V & x0,
    const QuadraticForm<V> & q1, const V & x1,
    const V & pos )
{
    QuadraticForm<V> q2;
    q2.A = q0.A + q1.A;
    q2.c = q0.eval( x0 - pos ) + q1.eval( x1 - pos );
    return q2;
}

template MRMESH_API std::pair< QuadraticForm<Vector2<float>>,  Vector2<float> >  sum( const QuadraticForm<Vector2<float>> & q0,  const Vector2<float> & x0,  const QuadraticForm<Vector2<float>> & q1,  const Vector2<float> & x1, bool minAmong01 );
template MRMESH_API std::pair< QuadraticForm<Vector2<double>>, Vector2<double> > sum( const QuadraticForm<Vector2<double>> & q0, const Vector2<double> & x0, const QuadraticForm<Vector2<double>> & q1, const Vector2<double> & x1, bool minAmong01 );
template MRMESH_API std::pair< QuadraticForm<Vector3<float>>,  Vector3<float> >  sum( const QuadraticForm<Vector3<float>> & q0,  const Vector3<float> & x0,  const QuadraticForm<Vector3<float>> & q1,  const Vector3<float> & x1, bool minAmong01 );
template MRMESH_API std::pair< QuadraticForm<Vector3<double>>, Vector3<double> > sum( const QuadraticForm<Vector3<double>> & q0, const Vector3<double> & x0, const QuadraticForm<Vector3<double>> & q1, const Vector3<double> & x1, bool minAmong01 );

template MRMESH_API float  sumMinValue( const QuadraticForm3<float> & q0,  const Vector3<float> & x0,  const QuadraticForm3<float> & q1,  const Vector3<float> & x1 );
template MRMESH_API double sumMinValue( const QuadraticForm3<double> & q0, const Vector3<double> & x0, const QuadraticForm3<double> & q1, const Vector3<double> & x1 );

template MRMESH_API QuadraticForm<Vector2<float>>  sumAt( const QuadraticForm<Vector2<float>> & q0,  const Vector2<float> & x0,  const QuadraticForm<Vector2<float>> & q1,  const Vector2<float> & x1, const Vector2<float> & pos );
template MRMESH_API QuadraticForm<Vector2<double>> sumAt( const QuadraticForm<Vector2<double>> & q0, const Vector2<double> & x0, const QuadraticForm<Vector2<double>> & q1, const Vector2<double> & x1, const Vector2<double> & pos );
template MRMESH_API QuadraticForm<Vector3<float>>  sumAt( const QuadraticForm<Vector3<float>> & q0,  const Vector3<float> & x0,  const QuadraticForm<Vector3<float>> & q1,  const Vector3<float> & x1, const Vector3<float> & pos );
template MRMESH_API QuadraticForm<Vector3<double>> sumAt( const QuadraticForm<Vector3<double>> & q0, const Vector3<double> & x0, const QuadraticForm<Vector3<double>> & q1, const Vector3<double> & x1, const Vector3<double> & pos );

} //namespace MR
