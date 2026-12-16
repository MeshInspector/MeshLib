#pragma once

#include "MRSymMatrix2.h"
#include "MRSymMatrix3.h"

namespace MR
{

/// quadratic form: f = x^T A x + c
/// \ingroup MathGroup
template <typename V>
struct QuadraticForm
{
    using T = typename V::ValueType;
    using SM = typename V::SymMatrixType;

    SM A;
    T c = 0;
    
    /// evaluates the function at given x
    [[nodiscard]] T eval( const V & x ) const { return dot( x, A * x ) + c; }

    /// adds to this squared distance to the origin point
    void addDistToOrigin( T weight ) { A += SM::diagonal( weight ); }

    /// adds to this squared distance to plane passing via origin with given unit normal
    void addDistToPlane( const V & planeUnitNormal )           { A +=          outerSquare( planeUnitNormal ); }
    void addDistToPlane( const V & planeUnitNormal, T weight ) { A += weight * outerSquare( planeUnitNormal ); }

    /// adds to this squared distance to line passing via origin with given unit direction
    void addDistToLine( const V & lineUnitDir )           { A +=            SM::identity() - outerSquare( lineUnitDir ); }
    void addDistToLine( const V & lineUnitDir, T weight ) { A += weight * ( SM::identity() - outerSquare( lineUnitDir ) ); }
};

/// given two quadratic forms with points where they reach minima,
/// computes only the minimal value of the sum quadratic form; faster than finding the point of the minimum and evaluating the sum there
/// \related QuadraticForm
template <typename V>
[[nodiscard]] MRMESH_API typename V::ValueType sumMinValue(
    const QuadraticForm<V> & q0, const V & x0,
    const QuadraticForm<V> & q1, const V & x1,
    bool minAmong01 = false ); ///< if true then the minimum is selected only between points x0 and x1

/// given two quadratic forms with points where they reach minima,
/// computes only the point where the sum quadratic form reaches minimum; pass it in sumAt() to get the sum quadratic form
/// \related QuadraticForm
template <typename V>
[[nodiscard]] MRMESH_API V sumMinArg(
    const QuadraticForm<V> & q0, const V & x0,
    const QuadraticForm<V> & q1, const V & x1,
    bool minAmong01 = false ); ///< if true then the minimum is selected only between points x0 and x1

/// given two quadratic forms with points where they reach minima,
/// computes sum quadratic form and the point (pos)
/// \related QuadraticForm
template <typename V>
[[nodiscard]] MRMESH_API QuadraticForm<V> sumAt(
    const QuadraticForm<V> & q0, const V & x0,
    const QuadraticForm<V> & q1, const V & x1,
    const V & pos );

/// given two quadratic forms with points where they reach minima,
/// computes sum quadratic form and the point where it reaches minimum
/// \related QuadraticForm
template <typename V>
[[deprecated( "Use sumMinValue(), or sumMinArg() and sumAt()" )]] [[nodiscard]] MRMESH_API std::pair< QuadraticForm<V>, V > sum(
    const QuadraticForm<V> & q0, const V & x0,
    const QuadraticForm<V> & q1, const V & x1,
    bool minAmong01 = false ); ///< if true then the minimum is selected only between points x0 and x1

} // namespace MR
