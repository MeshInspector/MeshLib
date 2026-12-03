#pragma once

#include "exports.h"

#include <string_view>

namespace MR::Locale
{

/// \brief Checks that the translation can be passed to the same fmt::format call as the original string:
/// it must have the same fields with the same format specs in any order.
/// The original without braces or with wrong ones is not a format string, and any translation suits it;
/// so a translation that adds fields to an original passed to fmt::format without arguments is not caught.
/// \param plural - the plural original, if the original is the singular one and the translation is one of the plural forms.
/// Both originals are passed to the same call, so the form must have the fields of either of them,
/// and the singular original is a format string if the plural one is: even without braces, and with wrong ones it matches no form.
[[nodiscard]] MRVIEWER_API bool isFmtSafeTranslation( std::string_view original, std::string_view translation, std::string_view plural = {} );

/// \brief Checks that the translation can be passed to the same printf-like call as the original string:
/// it must have the same conversion specifications in the same order.
/// The original without percent signs or with one that does not start a conversion specification is not a format string,
/// and any translation suits it.
/// \param plural - the plural original, if the original is the singular one and the translation is one of the plural forms.
/// Both originals are passed to the same call, so the form must have the conversion specifications of either of them,
/// and the singular original is a format string if the plural one is: even without percent signs, and with a stray one it matches no form.
[[nodiscard]] MRVIEWER_API bool isPrintfSafeTranslation( std::string_view original, std::string_view translation, std::string_view plural = {} );

} // namespace MR::Locale
