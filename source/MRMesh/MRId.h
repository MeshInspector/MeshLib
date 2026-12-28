#pragma once

#include "MRMeshFwd.h"
#include "MRMacros.h"
#include "MRPch/MRBindingMacros.h"
#include <cassert>
#include <cstddef>
#include <type_traits>
#include <utility>

namespace MR
{

// stores index of some element, it is made as template class to avoid mixing faces, edges and vertices
template <typename T>
class Id
{
public:
    using ValueType = int; //the type used for internal representation of Id

    constexpr Id() noexcept : id_( -1 ) { }
    explicit Id( NoInit ) noexcept { }

    // Allow constructing from `int` and other integral types.
    // This constructor is written like this instead of a plain `Id(int)`, because we also wish to disable construction
    //   from other unrelated `Id<U>` specializations, which themselves have implicit conversions to `int`.
    // We could also achieve that using `template <typename U> Id(Id<U>) = delete;`, but it turns out that that causes issues
    //   for the `EdgeId::operator UndirectedEdgeId` below. There, while `UndirectedEdgeId x = EdgeId{};` compiles with this approach,
    //   but `UndirectedEdgeId x(EdgeId{});` doesn't. So to allow both forms, this constructor must be written this way, as a template.
    // The `= int` is there only to make the bindings emit this constructor, I don't think it affects anything else.
    template <typename U = int, std::enable_if_t<std::is_integral_v<U>, std::nullptr_t> = nullptr>
    MR_BIND_IGNORE explicit constexpr Id( U i ) noexcept : id_( ValueType( i ) ) { }
    #ifdef MR_PARSING_FOR_ANY_BINDINGS
    // For the parser, pretend it's not templated. Instantiating the template above in the parser is difficult.
    explicit constexpr Id( int i ) noexcept : id_( ValueType( i ) ) {}
    #endif

    constexpr operator ValueType() const { return id_; }
    constexpr bool valid() const { return id_ >= 0; }
    explicit constexpr operator bool() const { return id_ >= 0; }
    constexpr ValueType & get() noexcept { return id_; }

    friend constexpr bool operator == ( Id a, Id b ) { return a.id_ == b.id_; }
    friend constexpr bool operator != ( Id a, Id b ) { return a.id_ != b.id_; }
    friend constexpr bool operator <  ( Id a, Id b ) { return a.id_ <  b.id_; }

    // U must differ from T: otherwise Clang 17 and older select these also to compare NoDefInit<Id> with Id
    template <typename U>
    friend std::enable_if_t<!std::is_same_v<T, U>, bool> operator == ( Id a, Id<U> b ) = delete;
    template <typename U>
    friend std::enable_if_t<!std::is_same_v<T, U>, bool> operator != ( Id a, Id<U> b ) = delete;
    template <typename U>
    friend std::enable_if_t<!std::is_same_v<T, U>, bool> operator < ( Id a, Id<U> b ) = delete;

    constexpr Id & operator --() { --id_; return * this; }
    constexpr Id & operator ++() { ++id_; return * this; }

    constexpr Id operator --( int ) { auto res = *this; --id_; return res; }
    constexpr Id operator ++( int ) { auto res = *this; ++id_; return res; }

    constexpr Id & operator -=( ValueType a ) { id_ -= a; return * this; }
    constexpr Id & operator +=( ValueType a ) { id_ += a; return * this; }

// Allocating IDs on the heap in C is insufferable, so instead we bind them as single-member structs (via `--expose-as-struct`).
// But since our parser only tracks public members, we have to make it public for C.
#if !MR_PARSING_FOR_C_BINDINGS && !MR_COMPILING_C_BINDINGS
private:
#endif

    ValueType id_;
};

// Variant of Id<T> with omitted initialization by default. Useful for containers.
template <typename T>
class NoInitId : public Id<T>
{
public:
    NoInitId() : Id<T>( noInit ) {}
    NoInitId( Id<T> id ) : Id<T>( id ) {}
};

template <>
class Id<EdgeTag>
{
public:
    using ValueType = int; //the type used for internal representation of Id

    constexpr Id() noexcept : id_( -1 ) { }
    explicit Id( NoInit ) noexcept { }
    constexpr Id( UndirectedEdgeId u ) noexcept : id_( (ValueType)u << 1 ) { assert( u.valid() ); }
    explicit constexpr Id( ValueType i ) noexcept : id_( i ) { }
    explicit constexpr Id( unsigned int i ) noexcept : id_( i ) { }
    explicit constexpr Id( size_t i ) noexcept : id_( ValueType( i ) ) { }
    constexpr operator ValueType() const { return id_; }
    constexpr bool valid() const { return id_ >= 0; }
    explicit constexpr operator bool() const { return id_ >= 0; }
    constexpr ValueType & get() noexcept { return id_; }

    // returns identifier of the edge with same ends but opposite orientation
    constexpr Id sym() const { assert( valid() ); return Id(id_ ^ 1); }
    // among each pair of sym-edges: one is always even and the other is odd
    constexpr bool even() const { assert( valid() ); return (id_ & 1) == 0; }
    constexpr bool odd() const { assert( valid() ); return (id_ & 1) == 1; }
    // returns unique identifier of the edge ignoring its direction
    constexpr UndirectedEdgeId undirected() const { assert( valid() ); return UndirectedEdgeId( id_ >> 1 ); }
    constexpr operator UndirectedEdgeId() const { return undirected(); }

    friend constexpr bool operator == ( Id a, Id b ) { return a.id_ == b.id_; }
    friend constexpr bool operator != ( Id a, Id b ) { return a.id_ != b.id_; }
    friend constexpr bool operator <  ( Id a, Id b ) { return a.id_ <  b.id_; }

    template <typename U>
    friend std::enable_if_t<!std::is_same_v<EdgeTag, U>, bool> operator == ( Id a, Id<U> b ) = delete;
    template <typename U>
    friend std::enable_if_t<!std::is_same_v<EdgeTag, U>, bool> operator != ( Id a, Id<U> b ) = delete;
    template <typename U>
    friend std::enable_if_t<!std::is_same_v<EdgeTag, U>, bool> operator < ( Id a, Id<U> b ) = delete;

    constexpr Id & operator --() { --id_; return * this; }
    constexpr Id & operator ++() { ++id_; return * this; }

    constexpr Id operator --( int ) { auto res = *this; --id_; return res; }
    constexpr Id operator ++( int ) { auto res = *this; ++id_; return res; }

    constexpr Id & operator -=( ValueType a ) { id_ -= a; return * this; }
    constexpr Id & operator +=( ValueType a ) { id_ += a; return * this; }

// See the primary template for explanation.
#if !MR_PARSING_FOR_C_BINDINGS && !MR_COMPILING_C_BINDINGS
private:
#endif

    ValueType id_;
};

template <>
class Id<VoxelTag>
{
public:
    using ValueType = size_t; //the type used for internal representation of Id

    constexpr Id() noexcept : id_( ~ValueType( 0 ) ) { }
    explicit Id( NoInit ) noexcept { }
    explicit constexpr Id( ValueType i ) noexcept : id_( i ) { }
    explicit constexpr Id( int ) noexcept = delete;
    constexpr operator ValueType() const { return id_; }
    constexpr bool valid() const { return id_ != ~ValueType( 0 ); }
    explicit constexpr operator bool() const { return id_ != ~ValueType( 0 ); }
    constexpr ValueType& get() noexcept { return id_; }

    friend constexpr bool operator == ( Id a, Id b ) { return a.id_ == b.id_; }
    friend constexpr bool operator != ( Id a, Id b ) { return a.id_ != b.id_; }
    friend constexpr bool operator <  ( Id a, Id b ) { return a.id_ <  b.id_; }

    template <typename U>
    friend std::enable_if_t<!std::is_same_v<VoxelTag, U>, bool> operator == ( Id a, Id<U> b ) = delete;
    template <typename U>
    friend std::enable_if_t<!std::is_same_v<VoxelTag, U>, bool> operator != ( Id a, Id<U> b ) = delete;
    template <typename U>
    friend std::enable_if_t<!std::is_same_v<VoxelTag, U>, bool> operator < ( Id a, Id<U> b ) = delete;

    constexpr Id & operator --() { --id_; return * this; }
    constexpr Id & operator ++() { ++id_; return * this; }

    constexpr Id operator --( int ) { auto res = *this; --id_; return res; }
    constexpr Id operator ++( int ) { auto res = *this; ++id_; return res; }

    constexpr Id & operator -=( ValueType a ) { id_ -= a; return * this; }
    constexpr Id & operator +=( ValueType a ) { id_ += a; return * this; }

// See the primary template for explanation.
#if !MR_PARSING_FOR_C_BINDINGS && !MR_COMPILING_C_BINDINGS
private:
#endif

    ValueType id_;
};

template <typename T>
inline constexpr Id<T> operator + ( Id<T> id, int a )          { return Id<T>{ id.get() + a }; }
template <typename T>
inline constexpr Id<T> operator + ( Id<T> id, unsigned int a ) { return Id<T>{ id.get() + a }; }
template <typename T>
inline constexpr Id<T> operator + ( Id<T> id, size_t a )       { return Id<T>{ id.get() + a }; }

template <typename T>
inline constexpr Id<T> operator - ( Id<T> id, int a )          { return Id<T>{ id.get() - a }; }
template <typename T>
inline constexpr Id<T> operator - ( Id<T> id, unsigned int a ) { return Id<T>{ id.get() - a }; }
template <typename T>
inline constexpr Id<T> operator - ( Id<T> id, size_t a )       { return Id<T>{ id.get() - a }; }

inline constexpr FaceId operator ""_f( unsigned long long i ) noexcept { return FaceId{ (int)i }; }
inline constexpr VertId operator ""_v( unsigned long long i ) noexcept { return VertId{ (int)i }; }
inline constexpr EdgeId operator ""_e( unsigned long long i ) noexcept { return EdgeId{ (int)i }; }
inline constexpr UndirectedEdgeId operator ""_ue( unsigned long long i ) noexcept { return UndirectedEdgeId{ (int)i }; }
inline constexpr VoxelId operator ""_vox( unsigned long long i ) noexcept { return VoxelId{ size_t( i ) }; }

/// three vertex ids describing a triangle with the corners in vertices given by their ids
struct ThreeVertIds
{
    using value_type = VertId;

    VertId v[3];

    constexpr ThreeVertIds() noexcept = default;
    constexpr ThreeVertIds( VertId a, VertId b, VertId c ) noexcept : v{ a, b, c } {}
    /// leaves the ids not initialized, e.g. for resizeNoInit
    explicit ThreeVertIds( NoInit ) noexcept : v{ VertId( noInit ), VertId( noInit ), VertId( noInit ) } {}

    [[nodiscard]] constexpr       VertId & operator[]( size_t i )       noexcept { assert( i < 3 ); return v[i]; }
    [[nodiscard]] constexpr const VertId & operator[]( size_t i ) const noexcept { assert( i < 3 ); return v[i]; }

    [[nodiscard]] static constexpr size_t size() noexcept { return 3; }
    [[nodiscard]] MR_BIND_IGNORE constexpr       VertId * data()       noexcept { return v; }
    [[nodiscard]] MR_BIND_IGNORE constexpr const VertId * data() const noexcept { return v; }
    [[nodiscard]] MR_BIND_IGNORE constexpr       VertId * begin()       noexcept { return v; }
    [[nodiscard]] MR_BIND_IGNORE constexpr const VertId * begin() const noexcept { return v; }
    [[nodiscard]] MR_BIND_IGNORE constexpr       VertId * end()       noexcept { return v + 3; }
    [[nodiscard]] MR_BIND_IGNORE constexpr const VertId * end() const noexcept { return v + 3; }

    [[nodiscard]] friend constexpr bool operator ==( const ThreeVertIds & a, const ThreeVertIds & b ) noexcept { return a.v[0] == b.v[0] && a.v[1] == b.v[1] && a.v[2] == b.v[2]; }
    /// lexicographical order
    [[nodiscard]] friend constexpr bool operator <( const ThreeVertIds & a, const ThreeVertIds & b ) noexcept
    {
        if ( a.v[0] != b.v[0] )
            return a.v[0] < b.v[0];
        if ( a.v[1] != b.v[1] )
            return a.v[1] < b.v[1];
        return a.v[2] < b.v[2];
    }
};

/// for structured bindings: auto [a, b, c] = topology.getTriVerts( f );
template <size_t I>
MR_BIND_IGNORE constexpr const VertId & get( const ThreeVertIds & t ) noexcept { return t.v[I]; }
template <size_t I>
MR_BIND_IGNORE constexpr VertId & get( ThreeVertIds & t ) noexcept { return t.v[I]; }

} //namespace MR

template <>
struct std::tuple_size<MR::ThreeVertIds> : std::integral_constant<size_t, 3> {};

template <size_t I>
struct std::tuple_element<I, MR::ThreeVertIds> { using type = MR::VertId; };

template <typename T>
struct std::hash<MR::Id<T>>
{
    size_t operator() ( MR::Id<T> const& p ) const noexcept
    {
        return (int)p;
    }
};
