#include "MRQuadraticForm.h"
#include "MRPch/MRSuppressWarning.h"
#include <algorithm>
#include <limits>
#include <type_traits>

namespace MR
{

namespace
{

template <typename V>
using VectorD = std::conditional_t<V::elements == 3, Vector3d, Vector2d>;

// computes b^T A^-1 b by the decomposition A = L D L^T as the sum of y_i^2 / d_i, where L y = b;
// the pivots d_i not greater than minPivot are only rounding errors of a singular matrix, and b must be orthogonal to its null space
double inverseEval( const SymMatrix2d & A, const Vector2d & b, double minPivot )
{
    double res = 0;
    double yy = A.yy;
    double y = b.y;
    if ( A.xx > minPivot )
    {
        const auto r = 1 / A.xx;
        const auto ly = A.xy * r;
        res += b.x * b.x * r;
        yy -= ly * A.xy;
        y -= ly * b.x;
    }
    if ( yy > minPivot )
        res += y * y / yy;
    return res;
}

double inverseEval( const SymMatrix3d & A, const Vector3d & b, double minPivot )
{
    double res = 0;
    SymMatrix2d A1;
    A1.xx = A.yy;
    A1.xy = A.yz;
    A1.yy = A.zz;
    Vector2d b1( b.y, b.z );
    if ( A.xx > minPivot )
    {
        const auto r = 1 / A.xx;
        const auto ly = A.xy * r;
        const auto lz = A.xz * r;
        res += b.x * b.x * r;
        A1.xx -= ly * A.xy;
        A1.xy -= ly * A.xz;
        A1.yy -= lz * A.xz;
        b1.x -= ly * b.x;
        b1.y -= lz * b.x;
    }
    return res + inverseEval( A1, b1, minPivot );
}

} // anonymous namespace

template <typename V>
typename V::ValueType sumMinValue(
    const QuadraticForm<V> & q0, const V & x0,
    const QuadraticForm<V> & q1, const V & x1,
    bool minAmong01 )
{
    using T = typename V::ValueType;
    if ( minAmong01 )
        return std::min( q0.c + q1.eval( x0 - x1 ), q0.eval( x0 - x1 ) + q1.c );

    // with A = A0 + A1, h = ( x0 - x1 ) / 2, b = ( A0 - A1 ) * h, the minimum is c0 + c1 + h^T A h - b^T A^-1 b;
    // in double even for float forms, since the last two terms nearly cancel each other if the minimum is small
    using VD = VectorD<V>;
    using SMD = typename VD::SymMatrixType;
    const auto A0 = SMD( q0.A );
    const auto A1 = SMD( q1.A );
    const auto h = 0.5 * ( VD( x0 ) - VD( x1 ) );
    const auto a0h = A0 * h;
    const auto a1h = A1 * h;
    const auto A = A0 + A1;
    const auto minPivot = 8 * double( std::numeric_limits<T>::epsilon() ) * A.trace();
    const auto res = dot( h, a0h + a1h ) - inverseEval( A, a0h - a1h, minPivot );
    return T( std::max( res, 0.0 ) + double( q0.c ) + double( q1.c ) );
}

template <typename V>
V sumMinArg(
    const QuadraticForm<V> & q0, const V & x0,
    const QuadraticForm<V> & q1, const V & x1,
    bool minAmong01 )
{
    using T = typename V::ValueType;
    if ( minAmong01 )
        return q0.c + q1.eval( x0 - x1 ) <= q0.eval( x0 - x1 ) + q1.c ? x0 : x1;

    const auto sumA = q0.A + q1.A;
    const auto center = T(0.5) * ( x0 + x1 );
    const auto b = q0.A * ( x0 - center ) + q1.A * ( x1 - center );
    if constexpr ( std::is_same_v<T, float> )
    {
        // b is orthogonal to the null space of sumA (the intersection of those of q0.A and q1.A), so a small regularization
        // does not move the result along it, but it stops the result from running away along directions whose eigenvalues are float rounding errors;
        // solved in double, since the regularized matrix is too ill-conditioned for a float inverse
        using VD = VectorD<V>;
        using SMD = typename VD::SymMatrixType;
        auto A = SMD( sumA );
        A += SMD::diagonal( 8 * std::numeric_limits<T>::epsilon() * A.trace() );
        return V( A.inverse() * VD( b ) ) + center;
    }
    else
        return sumA.pseudoinverse() * b + center;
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

template <typename V>
std::pair< QuadraticForm<V>, V > sum(
    const QuadraticForm<V> & q0, const V & x0,
    const QuadraticForm<V> & q1, const V & x1,
    bool minAmong01 )
{
    const auto pos = sumMinArg( q0, x0, q1, x1, minAmong01 );
    return { sumAt( q0, x0, q1, x1, pos ), pos };
}

template MRMESH_API float sumMinValue( const QuadraticForm<Vector2<float>> & q0, const Vector2<float> & x0, const QuadraticForm<Vector2<float>> & q1, const Vector2<float> & x1, bool minAmong01 );
template MRMESH_API double sumMinValue( const QuadraticForm<Vector2<double>> & q0, const Vector2<double> & x0, const QuadraticForm<Vector2<double>> & q1, const Vector2<double> & x1, bool minAmong01 );
template MRMESH_API float sumMinValue( const QuadraticForm<Vector3<float>> & q0, const Vector3<float> & x0, const QuadraticForm<Vector3<float>> & q1, const Vector3<float> & x1, bool minAmong01 );
template MRMESH_API double sumMinValue( const QuadraticForm<Vector3<double>> & q0, const Vector3<double> & x0, const QuadraticForm<Vector3<double>> & q1, const Vector3<double> & x1, bool minAmong01 );

template MRMESH_API Vector2<float> sumMinArg( const QuadraticForm<Vector2<float>> & q0, const Vector2<float> & x0, const QuadraticForm<Vector2<float>> & q1, const Vector2<float> & x1, bool minAmong01 );
template MRMESH_API Vector2<double> sumMinArg( const QuadraticForm<Vector2<double>> & q0, const Vector2<double> & x0, const QuadraticForm<Vector2<double>> & q1, const Vector2<double> & x1, bool minAmong01 );
template MRMESH_API Vector3<float> sumMinArg( const QuadraticForm<Vector3<float>> & q0, const Vector3<float> & x0, const QuadraticForm<Vector3<float>> & q1, const Vector3<float> & x1, bool minAmong01 );
template MRMESH_API Vector3<double> sumMinArg( const QuadraticForm<Vector3<double>> & q0, const Vector3<double> & x0, const QuadraticForm<Vector3<double>> & q1, const Vector3<double> & x1, bool minAmong01 );

template MRMESH_API QuadraticForm<Vector2<float>> sumAt( const QuadraticForm<Vector2<float>> & q0, const Vector2<float> & x0, const QuadraticForm<Vector2<float>> & q1, const Vector2<float> & x1, const Vector2<float> & pos );
template MRMESH_API QuadraticForm<Vector2<double>> sumAt( const QuadraticForm<Vector2<double>> & q0, const Vector2<double> & x0, const QuadraticForm<Vector2<double>> & q1, const Vector2<double> & x1, const Vector2<double> & pos );
template MRMESH_API QuadraticForm<Vector3<float>> sumAt( const QuadraticForm<Vector3<float>> & q0, const Vector3<float> & x0, const QuadraticForm<Vector3<float>> & q1, const Vector3<float> & x1, const Vector3<float> & pos );
template MRMESH_API QuadraticForm<Vector3<double>> sumAt( const QuadraticForm<Vector3<double>> & q0, const Vector3<double> & x0, const QuadraticForm<Vector3<double>> & q1, const Vector3<double> & x1, const Vector3<double> & pos );

MR_SUPPRESS_WARNING_PUSH
MR_SUPPRESS_WARNING( "-Wdeprecated-declarations", 4996 )
template MRMESH_API std::pair< QuadraticForm<Vector2<float>>, Vector2<float> > sum( const QuadraticForm<Vector2<float>> & q0, const Vector2<float> & x0, const QuadraticForm<Vector2<float>> & q1, const Vector2<float> & x1, bool minAmong01 );
template MRMESH_API std::pair< QuadraticForm<Vector2<double>>, Vector2<double> > sum( const QuadraticForm<Vector2<double>> & q0, const Vector2<double> & x0, const QuadraticForm<Vector2<double>> & q1, const Vector2<double> & x1, bool minAmong01 );
template MRMESH_API std::pair< QuadraticForm<Vector3<float>>, Vector3<float> > sum( const QuadraticForm<Vector3<float>> & q0, const Vector3<float> & x0, const QuadraticForm<Vector3<float>> & q1, const Vector3<float> & x1, bool minAmong01 );
template MRMESH_API std::pair< QuadraticForm<Vector3<double>>, Vector3<double> > sum( const QuadraticForm<Vector3<double>> & q0, const Vector3<double> & x0, const QuadraticForm<Vector3<double>> & q1, const Vector3<double> & x1, bool minAmong01 );
MR_SUPPRESS_WARNING_POP

} //namespace MR
