#pragma once

#include "exports.h"

#include <string_view>

namespace MR::Locale
{

/// \brief Checks that the translation can be passed to the same fmt::format call as the original string:
/// it must have the same fields with the same format specs in any order.
/// The original without braces or with wrong ones is not a format string, and any translation suits it.
[[nodiscard]] MRVIEWER_API bool isFmtSafeTranslation( std::string_view original, std::string_view translation );

/// \brief Checks that the translation can be passed to the same printf-like call as the original string:
/// it must have the same conversion specifications in the same order.
/// The original without percent signs or with one that does not start a conversion specification is not a format string,
/// and any translation suits it.
[[nodiscard]] MRVIEWER_API bool isPrintfSafeTranslation( std::string_view original, std::string_view translation );

} // namespace MR::Locale
