#pragma once

#include "MRMeshFwd.h"
#include "MRExpected.h"
#include "MRProgressCallback.h"
#include <filesystem>
#include <iosfwd>
#include <string>

namespace MR
{

struct MeshToStepSettings
{
    /// the surfaces of the faces are found by fitSmoothSurfaces with this value as FitSmoothSurfacesSettings::bsplineThreshold:
    /// the root-mean-square distance from the vertices of a face to its analytic surface, above which a B-spline surface is tried;
    /// if not positive, then it is estimated from the noise of the mesh
    float tolerance = 0;

    /// name of the product written in the file
    std::string name = "mesh";

    ProgressCallback progress;
};

/// numbers of faces of every surface type written by \ref saveMeshAsStep
struct MeshToStepStats
{
    int planes = 0;
    int cylinders = 0;
    int cones = 0;
    int spheres = 0;
    int tori = 0;
    int bsplines = 0;

    /// maximum distance from a mesh vertex to the surface of its face
    float maxDeviation = 0;
};

/// writes the mesh in STEP format (AP214) as a boundary representation with one face per mesh segment,
/// where the segments are the connected parts of the mesh separated by given edges, e.g. selected by the user;
/// the surface of every face is a plane, cylinder, cone, sphere or torus fitted to the vertices of its segment, or a B-spline surface if none fits (see fitSmoothSurfaces);
/// the edges of faces are the curves along the boundaries of the segments, where the surfaces of neighbour segments meet;
/// where the surfaces fitted separately do not meet (e.g. nearly tangent ones), they are fitted again all together with the common vertices on the boundaries;
/// a segment enclosed by another one, whose surfaces do not meet along its boundary (e.g. a small bump of a scanned plane),
/// becomes as many plane faces as it has triangles
MRMESH_API Expected<MeshToStepStats> saveMeshAsStep( const Mesh& mesh, const UndirectedEdgeBitSet& faceBoundaries, std::ostream& out,
    const MeshToStepSettings& settings = {} );
MRMESH_API Expected<MeshToStepStats> saveMeshAsStep( const Mesh& mesh, const UndirectedEdgeBitSet& faceBoundaries, const std::filesystem::path& file,
    const MeshToStepSettings& settings = {} );

} //namespace MR
