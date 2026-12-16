#include "MRQuadraticForm.h"
#include "MRMacros.h"
#include <algorithm>
#include <limits>
#include <type_traits>

namespace MR
{

namespace
{

// all computations are in double even for float forms
template <typename V>
using VectorD = std::conditional_t<V::elements == 3, Vector3d, Vector2d>;

template <typename V>
struct SumMin
{
    double value; // the minimum of the sum, without q0.c and q1.c
    VectorD<V> shift; // the point of the minimum relative to the center of x0 and x1
};

// not inlined, so that sum, sumMinValue and sumMinArg execute the same instructions and return exactly equal numbers:
// otherwise the compiler could fuse multiplications and additions differently in each of them
template <typename V>
MR_NO_INLINE SumMin<V> findSumMin( const QuadraticForm<V> & q0, const V & x0, const QuadraticForm<V> & q1, const V & x1 )
{
    using T = typename V::ValueType;
    using VD = VectorD<V>;
    using SMD = typename VD::SymMatrixType;
    const auto A0 = SMD( q0.A );
    const auto A1 = SMD( q1.A );
    const auto A = A0 + A1;
    const auto h = 0.5 * ( VD( x0 ) - VD( x1 ) );
    const auto a0h = A0 * h;
    const auto a1h = A1 * h;
    const auto b = a0h - a1h;

    // the minimum is ( h - shift )^T A0 ( h - shift ) + ( h + shift )^T A1 ( h + shift ) = h^T A h - 2 b^T shift + shift^T A shift
    SumMin<V> res;
    res.value = dot( h, a0h + a1h );
    if constexpr ( std::is_same_v<T, float> )
    {
        // b is orthogonal to the null space of A (the intersection of those of A0 and A1), so a small regularization
        // does not move the point along it, but it stops the point from running away along directions whose eigenvalues are float rounding errors
        const auto eps = 8 * double( std::numeric_limits<T>::epsilon() ) * A.trace();
        const auto regA = A + SMD::diagonal( eps );
        if ( const auto det = regA.det(); det > 0 )
            res.shift = ( 1 / det ) * ( regA.inverse( 1 ) * b ); // faster than regA.inverse() * b
        res.value -= dot( res.shift, b + eps * res.shift ); // since A shift = b - eps * shift
    }
    else
    {
        res.shift = A.pseudoinverse() * b;
        res.value += dot( res.shift, A * res.shift - 2.0 * b );
    }
    res.value = std::max( res.value, 0.0 );
    return res;
}

template <typename V>
typename V::ValueType totalMinValue( const SumMin<V> & m, const QuadraticForm<V> & q0, const QuadraticForm<V> & q1 )
{
    return typename V::ValueType( m.value + ( double( q0.c ) + double( q1.c ) ) );
}

template <typename V>
V totalMinArg( const SumMin<V> & m, const V & x0, const V & x1 )
{
    using VD = VectorD<V>;
    return V( 0.5 * ( VD( x0 ) + VD( x1 ) ) + m.shift );
}

// returns the values of the sum in x0 and in x1
template <typename V>
MR_NO_INLINE std::pair<typename V::ValueType, typename V::ValueType> sumIn01( const QuadraticForm<V> & q0, const V & x0, const QuadraticForm<V> & q1, const V & x1 )
{
    return { q0.c + q1.eval( x0 - x1 ), q0.eval( x0 - x1 ) + q1.c };
}

} // anonymous namespace

template <typename V>
std::pair< QuadraticForm<V>, V > sum(
    const QuadraticForm<V> & q0, const V & x0,
    const QuadraticForm<V> & q1, const V & x1,
    bool minAmong01 )
{
    std::pair< QuadraticForm<V>, V > res;
    res.first.A = q0.A + q1.A;
    if ( minAmong01 )
    {
        const auto [c0, c1] = sumIn01( q0, x0, q1, x1 );
        res.first.c = c0 <= c1 ? c0 : c1;
        res.second = c0 <= c1 ? x0 : x1;
    }
    else
    {
        const auto m = findSumMin( q0, x0, q1, x1 );
        res.first.c = totalMinValue( m, q0, q1 );
        res.second = totalMinArg( m, x0, x1 );
    }
    return res;
}

template <typename V>
typename V::ValueType sumMinValue(
    const QuadraticForm<V> & q0, const V & x0,
    const QuadraticForm<V> & q1, const V & x1,
    bool minAmong01 )
{
    if ( minAmong01 )
    {
        const auto [c0, c1] = sumIn01( q0, x0, q1, x1 );
        return c0 <= c1 ? c0 : c1;
    }
    return totalMinValue( findSumMin( q0, x0, q1, x1 ), q0, q1 );
}

template <typename V>
V sumMinArg(
    const QuadraticForm<V> & q0, const V & x0,
    const QuadraticForm<V> & q1, const V & x1,
    bool minAmong01 )
{
    if ( minAmong01 )
    {
        const auto [c0, c1] = sumIn01( q0, x0, q1, x1 );
        return c0 <= c1 ? x0 : x1;
    }
    return totalMinArg( findSumMin( q0, x0, q1, x1 ), x0, x1 );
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

template MRMESH_API std::pair< QuadraticForm<Vector2<float>>, Vector2<float> > sum( const QuadraticForm<Vector2<float>> & q0, const Vector2<float> & x0, const QuadraticForm<Vector2<float>> & q1, const Vector2<float> & x1, bool minAmong01 );
template MRMESH_API std::pair< QuadraticForm<Vector2<double>>, Vector2<double> > sum( const QuadraticForm<Vector2<double>> & q0, const Vector2<double> & x0, const QuadraticForm<Vector2<double>> & q1, const Vector2<double> & x1, bool minAmong01 );
template MRMESH_API std::pair< QuadraticForm<Vector3<float>>, Vector3<float> > sum( const QuadraticForm<Vector3<float>> & q0, const Vector3<float> & x0, const QuadraticForm<Vector3<float>> & q1, const Vector3<float> & x1, bool minAmong01 );
template MRMESH_API std::pair< QuadraticForm<Vector3<double>>, Vector3<double> > sum( const QuadraticForm<Vector3<double>> & q0, const Vector3<double> & x0, const QuadraticForm<Vector3<double>> & q1, const Vector3<double> & x1, bool minAmong01 );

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

} //namespace MR
