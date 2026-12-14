#pragma once

#include <cstdint>

#if __has_include(<__msvc_int128.hpp>)
  #include <__msvc_int128.hpp>
namespace MR
{
  // these types are much faster than boost::multiprecision::checked_int128_t
  // but lack sqrt-function and stream input/output; for the conversion in double,
  // which std::_Signed128 lacks as well, see MR::toDouble in MRFastInt.h
  using FastInt128 = std::_Signed128;
  using FastUInt128 = std::_Unsigned128;
  /// the higher 64 bits of the value: read directly, since the shift of std::_Unsigned128 by 64 leaves
  /// a variable shift instruction in the loops that MSVC unrolls, on the very chain of their carries
  [[nodiscard]] constexpr std::uint64_t highWord( const std::_Unsigned128 & v ) noexcept { return v._Word[1]; }
}
#else
/// the compiler has __int128_t, and with it a built-in conversion in double,
/// which std::_Signed128 above has no equivalent of; see MR::toDouble in MRFastInt.h
#define MR_HAS_BUILTIN_INT128 1
namespace MR
{
  using FastInt128 = __int128_t;
  using FastUInt128 = __uint128_t;
  /// the higher 64 bits of the value
  [[nodiscard]] constexpr std::uint64_t highWord( FastUInt128 v ) noexcept { return std::uint64_t( v >> 64 ); }
}
#endif
