#pragma once

#include "MRMeshFwd.h"
#include <cstdint>
#include <string>
#include <vector>

namespace MR
{


/// \defgroup IOGroup Input/Output
/// \{

/// \defgroup Base64Group Base64
/// \{

/// encodes binary data into textual Base64 format
MRMESH_API std::string encode64( const std::uint8_t * data, size_t size );

/// returns true if the string is valid Base64 with or without padding and has no other characters, e.g. line breaks
MRMESH_API bool isBase64( const std::string &val );

/// decodes Base64 format into binary data; the string must satisfy \ref isBase64, otherwise the function throws or returns wrong data
MRMESH_API std::vector<std::uint8_t> decode64( const std::string &val );

/// \}
/// \}

} // namespace MR
