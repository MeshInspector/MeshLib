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

namespace MR::ImageLoad
{

/// rasterizes .SVG file into an image of given resolution (from 1 to 32767 in each dimension), the view box is fitted in the center keeping its aspect ratio;
/// meant for small images like icons, since curves are flattened into 32 segments each whatever the resolution;
/// draws the shapes loaded by LinesLoad::fromSvg with solid fill and stroke (color, currentColor, opacity, fill-rule, stroke width, caps, joins, miter limit, dashes),
/// group and element opacity, display none, use of elements in the document; other paints (gradients, patterns, named colors other than black and white),
/// drawn image, text with content, switch, foreignObject, nested svg elements, use of symbol, strokes under non-uniform scale or skew, units other than px,
/// style sheets, mask, filter give an error, as well as markers, vector-effect, mix-blend-mode, paint-order not starting with fill, pathLength of dashed strokes, preserveAspectRatio other than xMidYMid meet;
/// other elements and attributes (e.g. clip-path, visibility) are ignored
MRIOEXTRAS_API Expected<Image> fromSvg( const std::filesystem::path& file, const Vector2i& resolution );
MRIOEXTRAS_API Expected<Image> fromSvg( const char* data, size_t size, const Vector2i& resolution );

} // namespace MR::ImageLoad
#endif
