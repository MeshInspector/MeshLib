#pragma once

#include "config.h"
#ifndef MRIOEXTRAS_NO_XML
#include "exports.h"

#include "MRMesh/MRExpected.h"
#include "MRMesh/MRImage.h"
#include "MRMesh/MRLinesLoadSettings.h"

#include <filesystem>

namespace MR::LinesLoad
{

/// loads shapes (polylines, paths, etc.) from file in .SVG format
MRIOEXTRAS_API Expected<Polyline3> fromSvg( const std::filesystem::path& file, const LinesLoadSettings& settings = {} );
MRIOEXTRAS_API Expected<Polyline3> fromSvg( std::istream& in, const LinesLoadSettings& settings = {} );
MRIOEXTRAS_API Expected<Polyline3> fromSvg( const char* data, size_t size, const LinesLoadSettings& settings = {} );

} // namespace MR::LinesLoad

#ifndef MRIOEXTRAS_NO_FREETYPE
namespace MR::ImageLoad
{

/// \brief rasterizes .SVG file into an image of given resolution (from 1 to 32767 in each dimension), meant for small images like icons
/// \details draws the shapes loaded by LinesLoad::fromSvg with solid fill and stroke, linear and radial gradient fill in bounding box units, opacity and use of elements, fitting the view box in the center;
/// curves are flattened into at most 32 segments each, fewer where that keeps them within 0.05 pixels; other features that would change the image give an error, except ignored clip-path and visibility
/// and holes that FreeType's stroker may leave in strokes of closed paths and polygons wider than the largest circle inside them
MRIOEXTRAS_API Expected<Image> fromSvg( const std::filesystem::path& file, const Vector2i& resolution );
MRIOEXTRAS_API Expected<Image> fromSvg( const char* data, size_t size, const Vector2i& resolution );

/// returns the size of the view box of .SVG data, or its width and height without a view box; fromSvg fits it in the image keeping its aspect ratio
MRIOEXTRAS_API Expected<Vector2f> getSvgViewBoxSize( const char* data, size_t size );

} // namespace MR::ImageLoad
#endif
#endif
