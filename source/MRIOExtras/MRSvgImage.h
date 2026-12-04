#pragma once

#include "config.h"
#ifndef MRIOEXTRAS_NO_LUNASVG
#include "exports.h"

#include <MRMesh/MRExpected.h>
#include <MRMesh/MRImage.h>

#include <filesystem>

namespace MR::ImageLoad
{

/// rasterizes .SVG file into an image of given resolution (from 1 to 32767 in each dimension, fewer than 2^29 pixels in total), the SVG is scaled uniformly to fit the image and centered;
/// unsupported SVG features are skipped, text is not drawn, and an image given by a file path is read from that path (relative to the current directory);
/// the SVG must come from a trusted source, since some inputs take unbounded time or memory, or crash
MRIOEXTRAS_API Expected<Image> fromSvg( const std::filesystem::path& file, const Vector2i& resolution );
MRIOEXTRAS_API Expected<Image> fromSvg( const char* data, size_t size, const Vector2i& resolution );

} // namespace MR::ImageLoad
#endif
