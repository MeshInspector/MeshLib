#pragma once

#include "MRMeshFwd.h"
#include "MRProgressCallback.h"
#include "MRExpected.h"
#include <iostream>
#include <filesystem>
#include <optional>

namespace MR
{

/// optional load artifacts and other setting for PLY file loading
struct PlyLoadParams
{
    std::optional<Triangulation>* tris = nullptr; ///< optional load artifact: mesh triangles
    std::optional<Edges>* edges = nullptr; ///< optional load artifact: polyline edges
    VertColors* colors = nullptr;    ///< optional load artifact: per-vertex color map
    FaceColors* faceColors = nullptr;///< optional load artifact: per-face color map
    VertUVCoords* uvCoords = nullptr;///< optional load artifact: per-vertex uv-coordinates
    TriCornerUVCoords* triCornerUvCoords = nullptr;///< optional load artifact: per-corner uv-coordinates for each triangle
    VertNormals* normals = nullptr;  ///< optional load artifact: per-vertex normals
    MeshTexture* texture = nullptr;  ///< optional load artifact: texture image
    AffineXf3f* xf = nullptr;        ///< optional output: transform for the loaded points to improve precision of their coordinates stored as doubles in the file

    std::filesystem::path dir;       ///< directory to load texture files from
    ProgressCallback callback;       ///< callback for set progress and stop process
    bool telemetrySignal = true;     ///< permit telemetry signal about loading
};

[[nodiscard]] MRMESH_API Expected<VertCoords> loadPly( std::istream& in, const PlyLoadParams& params );

} //namespace MR
