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
            A += SMD::diagonal( 8 * std::numeric_limits<T>::epsilon() * A.trace() + 1e-100 ); // 1e-100 makes det > 0 even for zero forms
            x2 = V( ( 1 / A.det() ) * ( A.adjugate() * VD( b ) ) ) + center;
        }
        else
            x2 = q2.A.pseudoinverse() * b + center;
        q2.c = q0.eval( x0 - x2 ) + q1.eval( x1 - x2 );
    }

    return { q2, x2 };
}

float sumMinValue(
    const QuadraticForm3f & q0, const Vector3f & x0,
    const QuadraticForm3f & q1, const Vector3f & x1 )
{
    // with A = A0 + A1, h = ( x0 - x1 ) / 2, b = ( A0 - A1 ) * h, the minimum is c0 + c1 + h^T A h - b^T A^-1 b;
    // in double, since the cofactors and the determinant of nearly singular A are too imprecise in float
    const auto A0 = SymMatrix3d( q0.A );
    const auto A1 = SymMatrix3d( q1.A );
    const auto h = 0.5 * ( Vector3d( x0 ) - Vector3d( x1 ) );
    const auto a0h = A0 * h;
    const auto a1h = A1 * h;
    const auto b = a0h - a1h;
    double res = double( q0.c ) + double( q1.c ) + dot( h, a0h + a1h );

    // the same regularization as in sum()
    auto A = A0 + A1;
    A += SymMatrix3d::diagonal( 8 * std::numeric_limits<float>::epsilon() * A.trace() + 1e-100 ); // 1e-100 makes det > 0 even for zero forms

    // b^T A^-1 b = b^T adj(A) b / det(A); faster than by adjugate() and det(), since the determinant reuses the cofactors
    const auto cxx = A.yy * A.zz - A.yz * A.yz;
    const auto cxy = A.xz * A.yz - A.xy * A.zz;
    const auto cxz = A.xy * A.yz - A.xz * A.yy;
    const auto cyy = A.xx * A.zz - A.xz * A.xz;
    const auto cyz = A.xz * A.xy - A.xx * A.yz;
    const auto czz = A.xx * A.yy - A.xy * A.xy;
    const auto det = A.xx * cxx + A.xy * cxy + A.xz * cxz;
    res -= ( cxx * b.x * b.x + cyy * b.y * b.y + czz * b.z * b.z
        + 2 * ( cxy * b.x * b.y + cxz * b.x * b.z + cyz * b.y * b.z ) ) / det;
    return float( std::max( res, 0.0 ) );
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

template MRMESH_API QuadraticForm<Vector2<float>>  sumAt( const QuadraticForm<Vector2<float>> & q0,  const Vector2<float> & x0,  const QuadraticForm<Vector2<float>> & q1,  const Vector2<float> & x1, const Vector2<float> & pos );
template MRMESH_API QuadraticForm<Vector2<double>> sumAt( const QuadraticForm<Vector2<double>> & q0, const Vector2<double> & x0, const QuadraticForm<Vector2<double>> & q1, const Vector2<double> & x1, const Vector2<double> & pos );
template MRMESH_API QuadraticForm<Vector3<float>>  sumAt( const QuadraticForm<Vector3<float>> & q0,  const Vector3<float> & x0,  const QuadraticForm<Vector3<float>> & q1,  const Vector3<float> & x1, const Vector3<float> & pos );
template MRMESH_API QuadraticForm<Vector3<double>> sumAt( const QuadraticForm<Vector3<double>> & q0, const Vector3<double> & x0, const QuadraticForm<Vector3<double>> & q1, const Vector3<double> & x1, const Vector3<double> & pos );

} //namespace MR
