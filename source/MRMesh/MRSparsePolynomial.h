#pragma once

#include <algorithm>
#include <cassert>
#include <type_traits>
#include <utility>
#include "MRVector.h"

namespace MR
{

template <typename C, typename D, D M>
class SparsePolynomial;

/// the type of the polynomial with coefficients of the type of the product of two values of type T
template <typename T, typename D, D M>
using SparsePolynomialProduct = SparsePolynomial<decltype( std::declval<T>() * std::declval<T>() ), D, M>;

/// computes the product of two polynomials, converting every coefficient into type T before multiplication;
/// e.g. T=Int128Mul256 multiplies FastInt128 coefficients without overflow into a polynomial with FastInt256 coefficients;
/// an integer maxDeg drops the terms of larger degrees too, while by default only M bounds the degrees, at compile time
template <typename T, typename C, typename D, D M, typename MaxDeg = std::integral_constant<D, M>>
SparsePolynomialProduct<T,D,M> mulAs( const SparsePolynomial<C,D,M>& a, const SparsePolynomial<C,D,M>& b, MaxDeg maxDeg = {} );

/// computes the product of two polynomials with the coefficients of the same type
template <typename C, typename D, D M>
SparsePolynomial<C,D,M> operator *( const SparsePolynomial<C,D,M>& a, const SparsePolynomial<C,D,M>& b ) { return mulAs<C>( a, b ); }

/// one product of two polynomials in a sum, see \ref lowestTermOfSumOfProducts
template <typename A, typename B>
struct SignedProduct
{
    const A* a = nullptr;
    const B* b = nullptr;
    bool negative = false; ///< whether the product is subtracted
};

/// returns the degree and the sign of the lowest-degree not-zero coefficient of the sum of the given products of polynomials,
/// or sign 0 if all its coefficients of degrees not above M are zeros (the terms of higher degrees are not considered, since the arguments store the terms of degrees not above M only);
/// every coefficient of the first factors is converted into type TA and every coefficient of the second factors into type TB before multiplication
/// (unless it already has that type), and the coefficients of the products have the type of TA*TB;
/// the coefficients of the sum are computed in the order of increasing degree and only till the first not-zero one;
/// the products of two terms of degrees below `from` are skipped, which the caller may do if their sum is known to be zero
/// (e.g. a polynomial that was zero before the terms of degrees from `from` up were added to its factors);
/// `from` takes no part in deducing D, so any integer converts to it
template <typename TA, typename TB = TA, typename CA, typename CB, typename D, D M>
[[nodiscard]] std::pair<D, int> lowestTermOfSumOfProducts( const SignedProduct<SparsePolynomial<CA,D,M>, SparsePolynomial<CB,D,M>>* products, int numProducts,
    std::type_identity_t<D> from = 0 );

/// returns the degree and the sign of the lowest-degree not-zero coefficient of the polynomial ( a * b - c * d ),
/// or sign 0 if all its coefficients of degrees not above M are zeros, see \ref lowestTermOfSumOfProducts
template <typename T, typename C, typename D, D M>
[[nodiscard]] std::pair<D, int> lowestTermOfProductsDiff( const SparsePolynomial<C,D,M>& a, const SparsePolynomial<C,D,M>& b,
    const SparsePolynomial<C,D,M>& c, const SparsePolynomial<C,D,M>& d, std::type_identity_t<D> from = 0 )
{
    const SignedProduct<SparsePolynomial<C,D,M>, SparsePolynomial<C,D,M>> products[2] = { { &a, &b, false }, { &c, &d, true } };
    return lowestTermOfSumOfProducts<T>( products, 2, from );
}

/// returns the sign of the polynomial ( a * b - c * d ) for infinitesimal positive argument, i.e. the sign of its lowest-degree not-zero coefficient,
/// see \ref lowestTermOfProductsDiff
template <typename T, typename C, typename D, D M>
[[nodiscard]] int signOfProductsDiff( const SparsePolynomial<C,D,M>& a, const SparsePolynomial<C,D,M>& b,
    const SparsePolynomial<C,D,M>& c, const SparsePolynomial<C,D,M>& d ) { return lowestTermOfProductsDiff<T>( a, b, c, d ).second; }

/// The class to store a polynomial with a large number of zero coefficients
/// (only non-zeros are stored in a vector of terms sorted by ascending degree)
/// \tparam C - type of coefficients
/// \tparam D - type of degrees
/// \tparam M - maximum degree to store in the polynomial
template <typename C, typename D, D M>
class SparsePolynomial
{
    static_assert( M > 0 );
public:
    /// a not-zero coefficient with its degree
    using Term = std::pair<D, C>;

    /// constructs zero polynomial
    SparsePolynomial() = default;

    /// takes existing terms in ownership, which must be sorted by ascending degree
    /// with not-zero coefficients and no repeating degrees
    SparsePolynomial( Vector<Term> && );

    /// constructs polynomial c0 + c1*x^d1
    SparsePolynomial( C c0, D d1, C c1 );

    /// constructs polynomial c0 + c1*x^d1 + c2*x^d2
    SparsePolynomial( C c0, D d1, C c1, D d2, C c2 );

    /// constructs polynomial from arbitrary terms with degrees not above M: sorts them by degree, sums the coefficients of equal degrees and drops zero coefficients
    [[nodiscard]] static SparsePolynomial fromUnsortedTerms( Vector<Term> && terms );

    /// sets coefficient for given degree to zero
    void setZeroCoeff( D d )
    {
        auto it = std::lower_bound( terms_.begin(), terms_.end(), d,
            []( const Term & t, D d ) { return t.first < d; } );
        if ( it != terms_.end() && it->first == d )
            terms_.erase( it );
    }

    /// returns true if no single polynomial coefficient is defined
    [[nodiscard]] bool empty() const { return terms_.empty(); }

    /// returns true if the coefficient for the smallest not-zero degress is positive
    [[nodiscard]] bool isPositive() const;

    /// gets read-only access to all not-zero coefficients
    [[nodiscard]] const Vector<Term> & get() const { return terms_; }

    SparsePolynomial& operator +=( const SparsePolynomial& b );
    SparsePolynomial& operator -=( const SparsePolynomial& b );
    [[nodiscard]] friend SparsePolynomial operator +( SparsePolynomial a, const SparsePolynomial& b ) { a += b; return a; }
    [[nodiscard]] friend SparsePolynomial operator -( SparsePolynomial a, const SparsePolynomial& b ) { a -= b; return a; }
    template <typename T, typename C2, typename D2, D2 M2, typename MaxDeg>
    friend SparsePolynomialProduct<T,D2,M2> mulAs( const SparsePolynomial<C2,D2,M2>& a, const SparsePolynomial<C2,D2,M2>& b, MaxDeg maxDeg );

private:
    /// merges the terms of a degree-sorted sequence, dropping the vanished ones
    void mergeTerms_();

    Vector<Term> terms_; // sorted by ascending degree
};

template <typename C, typename D, D M>
SparsePolynomial<C,D,M>::SparsePolynomial( Vector<Term> && terms ) : terms_( std::move( terms ) )
{
#ifndef NDEBUG
    for ( size_t i = 0; i < terms_.size(); ++i )
    {
        assert( terms_[i].first <= M );
        assert( terms_[i].second != 0 );
        assert( i == 0 || terms_[i - 1].first < terms_[i].first );
    }
#endif
}

template <typename C, typename D, D M>
SparsePolynomial<C,D,M>::SparsePolynomial( C c0, D d1, C c1 )
{
    assert( c1 != 0 );
    assert( d1 != 0 );
    if ( c0 != 0 )
        terms_.emplace_back( D(0), c0 );
    if ( d1 <= M )
        terms_.emplace_back( d1, c1 );
}

template <typename C, typename D, D M>
SparsePolynomial<C,D,M>::SparsePolynomial( C c0, D d1, C c1, D d2, C c2 )
{
    assert( c1 != 0 );
    assert( d1 != 0 );
    assert( c2 != 0 );
    assert( d2 != 0 );
    assert( d1 != d2 );
    if ( c0 != 0 )
        terms_.emplace_back( D(0), c0 );
    if ( d1 > d2 )
    {
        std::swap( d1, d2 );
        std::swap( c1, c2 );
    }
    if ( d1 <= M )
        terms_.emplace_back( d1, c1 );
    if ( d2 <= M )
        terms_.emplace_back( d2, c2 );
}

template <typename C, typename D, D M>
SparsePolynomial<C,D,M> SparsePolynomial<C,D,M>::fromUnsortedTerms( Vector<Term> && terms )
{
    std::sort( terms.begin(), terms.end(), []( const Term & x, const Term & y ) { return x.first < y.first; } );
    assert( terms.empty() || terms.back().first <= M );
    SparsePolynomial res;
    res.terms_ = std::move( terms );
    res.mergeTerms_();
    return res;
}

template <typename C, typename D, D M>
bool SparsePolynomial<C,D,M>::isPositive() const
{
    if ( !terms_.empty() )
        return terms_.front().second > 0;

    assert (false);
    return false;
}

template <typename C, typename D, D M>
void SparsePolynomial<C,D,M>::mergeTerms_()
{
    size_t out = 0;
    for ( size_t i = 0; i < terms_.size(); )
    {
        auto deg = terms_[i].first;
        auto cf = std::move( terms_[i].second );
        for ( ++i; i < terms_.size() && terms_[i].first == deg; ++i )
            cf += terms_[i].second;
        if ( cf != 0 )
            terms_[out++] = { deg, std::move( cf ) };
    }
    terms_.resize( out );
}

template <typename C, typename D, D M>
SparsePolynomial<C,D,M>& SparsePolynomial<C,D,M>::operator +=( const SparsePolynomial& b )
{
    Vector<Term> res;
    res.reserve( terms_.size() + b.terms_.size() );
    std::merge( std::make_move_iterator( terms_.begin() ), std::make_move_iterator( terms_.end() ),
        b.terms_.begin(), b.terms_.end(), std::back_inserter( res ),
        []( const Term & x, const Term & y ) { return x.first < y.first; } );
    terms_ = std::move( res );
    mergeTerms_();
    return * this;
}

template <typename C, typename D, D M>
SparsePolynomial<C,D,M>& SparsePolynomial<C,D,M>::operator -=( const SparsePolynomial& b )
{
    Vector<Term> res;
    res.reserve( terms_.size() + b.terms_.size() );
    auto itA = terms_.begin();
    auto itB = b.terms_.begin();
    while ( itA != terms_.end() && itB != b.terms_.end() )
    {
        if ( itB->first < itA->first )
        {
            res.emplace_back( itB->first, -itB->second );
            ++itB;
        }
        else
        {
            res.push_back( std::move( *itA ) );
            ++itA;
        }
    }
    for ( ; itA != terms_.end(); ++itA )
        res.push_back( std::move( *itA ) );
    for ( ; itB != b.terms_.end(); ++itB )
        res.emplace_back( itB->first, -itB->second );
    terms_ = std::move( res );
    mergeTerms_();
    return * this;
}

template <typename T, typename C, typename D, D M, typename MaxDeg>
[[nodiscard]] SparsePolynomialProduct<T,D,M> mulAs( const SparsePolynomial<C,D,M>& a, const SparsePolynomial<C,D,M>& b, MaxDeg maxDeg )
{
    using Res = SparsePolynomialProduct<T,D,M>;
    using Term = typename Res::Term;
    // a cap at run time may keep few of all the products, which are not reserved then
    constexpr bool capped = std::is_integral_v<decltype( maxDeg )>;
    static_assert( capped || std::is_same_v<MaxDeg, std::integral_constant<D, M>> ); // M is the only cap at compile time
    Vector<Term> res;
    if constexpr ( !capped )
        res.reserve( a.terms_.size() * b.terms_.size() );
    else
    {
        // the exact number of the products not above the cap, so the result is allocated once
        size_t n = 0;
        for ( const auto & ta : a.terms_ )
        {
            if ( ta.first > maxDeg )
                break;
            n += std::upper_bound( b.terms_.begin(), b.terms_.end(), maxDeg - ta.first, []( D d, const auto & t ) { return d < t.first; } ) - b.terms_.begin();
        }
        res.reserve( n );
    }
    for ( const auto & [degA, cfA] : a.terms_ )
    {
        assert( cfA != 0 );
        for ( const auto & [degB, cfB] : b.terms_ )
        {
            assert( cfB != 0 );
            const auto deg = degA + degB;
            if ( deg > M )
                break;
            if constexpr ( capped )
            {
                if ( deg > maxDeg )
                    break;
            }
            // no conversion (and no copy of a big integer) if the coefficients have type T already
            if constexpr ( std::is_same_v<T, C> )
                res.emplace_back( deg, cfA * cfB );
            else
                res.emplace_back( deg, T( cfA ) * T( cfB ) );
        }
    }
    return Res::fromUnsortedTerms( std::move( res ) );
}

template <typename TA, typename TB, typename CA, typename CB, typename D, D M>
std::pair<D, int> lowestTermOfSumOfProducts( const SignedProduct<SparsePolynomial<CA,D,M>, SparsePolynomial<CB,D,M>>* products, int numProducts,
    std::type_identity_t<D> from )
{
    // the terms of every product form rows: the i-th term of its first factor times all the terms of the second one in the order of increasing degree;
    // the heap keeps the current term of every row, so all terms of all products are visited in the order of increasing degree
    struct RowTerm
    {
        D deg;
        int p, i, j; // the product and the indices of the terms in its two factors
    };
    auto greater = []( const RowTerm & x, const RowTerm & y ) { return x.deg > y.deg; };
    Vector<RowTerm> heap;
    size_t numRows = 0;
    for ( int p = 0; p < numProducts; ++p )
        numRows += products[p].a->get().size();
    heap.reserve( numRows );
    for ( int p = 0; p < numProducts; ++p )
    {
        const auto & f = products[p].a->get();
        const auto & g = products[p].b->get();
        if ( g.empty() )
            continue;
        // the row of a term of f below `from` starts from the first term of g not below it
        const int jFrom = from > 0 ? int( std::lower_bound( g.begin(), g.end(), from, []( const auto & t, D d ) { return t.first < d; } ) - g.begin() ) : 0;
        for ( int i = 0; i < (int)f.size(); ++i )
        {
            const int j = f[i].first < from ? jFrom : 0;
            if ( j == (int)g.size() )
                continue;
            // the terms of degrees above M are never considered, and since the terms of every polynomial are sorted,
            // the initialization stops at the first such row that starts from the first term of g
            if ( const D deg = f[i].first + g[j].first; deg <= M )
                heap.push_back( { deg, p, i, j } );
            else if ( j == 0 )
                break;
        }
    }
    std::make_heap( heap.begin(), heap.end(), greater );

    // no conversion (and no copy of a big integer) if a coefficient has the type to multiply in already
    const auto mul = []( const CA & x, const CB & y )
    {
        if constexpr ( std::is_same_v<TA, CA> && std::is_same_v<TB, CB> )
            return x * y;
        else if constexpr ( std::is_same_v<TA, CA> )
            return x * TB( y );
        else if constexpr ( std::is_same_v<TB, CB> )
            return TA( x ) * y;
        else
            return TA( x ) * TB( y );
    };
    while ( !heap.empty() )
    {
        const auto deg = heap.front().deg;
        decltype( mul( std::declval<CA>(), std::declval<CB>() ) ) coeff{};
        do
        {
            std::pop_heap( heap.begin(), heap.end(), greater );
            auto r = heap.back();
            heap.pop_back();
            const auto & f = products[r.p].a->get();
            const auto & g = products[r.p].b->get();
            const auto prod = mul( f[r.i].second, g[r.j].second );
            if ( products[r.p].negative )
                coeff -= prod;
            else
                coeff += prod;
            if ( ++r.j < (int)g.size() && ( r.deg = f[r.i].first + g[r.j].first ) <= M )
            {
                heap.push_back( r );
                std::push_heap( heap.begin(), heap.end(), greater );
            }
        }
        while ( !heap.empty() && heap.front().deg == deg );
        if ( coeff > 0 )
            return { deg, 1 };
        if ( coeff < 0 )
            return { deg, -1 };
    }
    return {};
}

} //namespace MR
