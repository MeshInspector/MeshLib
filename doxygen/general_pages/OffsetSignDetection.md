# Choosing Sign Detection Mode for Offset {#OffsetSignDetection}

[TOC]

Voxel-based offsets (\ref MR::generalOffsetMesh, \ref MR::mcOffsetMesh, \ref MR::sharpOffsetMesh, \ref MR::offsetMesh) compute the distance from every voxel to the mesh, and then extract the surface where the distance equals the offset. The distance itself is simple; the hard part is its **sign**: is the voxel inside the mesh or outside? [MR::SignDetectionMode](\ref MR::SignDetectionMode) selects how it is found. A mode that does not suit the mesh gives extra or missing surfaces, or holes in the result.

## Quick Choice {#OffsetSignDetection_Quick}

| Input mesh | Standard or Sharpening offset | Smooth offset |
|---|---|---|
| Closed, consistently oriented, without self-intersections | `ProjectionNormal` | `OpenVDB` |
| Closed, some parts are inside-out, without self-intersections | `OddCrossings` | `OpenVDB` |
| Closed, with self-intersections or overlapping parts | `HoleWindingRule` | `HoleWindingRule` |
| With holes, but still representing a solid | `HoleWindingRule` | `HoleWindingRule` |
| Open surface without inside, a shell on both sides is needed | `Unsigned` | `Unsigned` |
| Unknown | `HoleWindingRule` | `HoleWindingRule` |

 - The default mode is `OpenVDB`. It is suitable for closed meshes only.
 - To **shrink** a mesh with self-intersections or overlapping parts (negative offset), [heal it first](\ref OffsetSignDetection_Shrink).
 - If you have an NVIDIA GPU, `HoleWindingRule` [with CUDA](\ref OffsetSignDetection_Cuda) is about as fast as the simpler modes.

The same choice in C++:
```cpp
#include <MRMesh/MRMesh.h>
#include <MRMesh/MRMeshCollide.h>
#include <MRVoxels/MROffset.h>

MR::SignDetectionMode chooseSignDetectionMode( const MR::Mesh& mesh, MR::OffsetMode mode )
{
    if ( !mesh.topology.isClosed() )
        return MR::SignDetectionMode::HoleWindingRule; // or Unsigned to get a shell around an open surface

    // passing nullptr stops the search at the first found collision
    const auto selfIntersecting = MR::findSelfCollidingTriangles( mesh, nullptr );
    if ( !selfIntersecting || *selfIntersecting )
        return MR::SignDetectionMode::HoleWindingRule;

    return mode == MR::OffsetMode::Smooth
        ? MR::SignDetectionMode::OpenVDB // ProjectionNormal is not supported in the smooth mode
        : MR::SignDetectionMode::ProjectionNormal;
}
```
\ref MR::rebuildMesh makes the same choice by itself if `signMode` is `SignDetectionModeShort::Auto`. This check does not detect inside-out parts, or parts lying completely inside other parts.

## How the Modes Differ {#OffsetSignDetection_Compare}

| | `Unsigned` | `OpenVDB` | `ProjectionNormal` | `OddCrossings` | `HoleWindingRule` |
|---|---|---|---|---|---|
| Holes in the mesh | shell | not supported | result has holes | not reliable | closed |
| Self-intersections, overlapping parts | shell | united | not reliable | overlap becomes outside | united |
| Internal cavities | shell | filled | kept | kept | kept |
| Uses triangle orientation | no | no | yes | no | yes |
| Smooth offset | yes | yes | no | no | yes |
| CUDA | no | no | no | no | yes |

### Unsigned {#OffsetSignDetection_Unsigned}
All distances are positive, so the result is a shell around the surface: for a closed mesh it consists of an outer and an inner surface.
 - Use it for open surfaces, such as a scan of one side of an object, where "inside" has no meaning.
 - The offset must not be zero. Pass a positive value: a negative one gives an empty mesh in Standard and Sharpening offsets.
 - To keep only one side of the shell, call \ref MR::offsetOneDirection; to make a thick wall from an open surface, call \ref MR::thickenMesh. Both accept negative offsets in this mode.

### OpenVDB {#OffsetSignDetection_OpenVDB}
Everything that cannot be reached from the outside through the voxels is considered inside.
 - Triangle orientation does not matter, and overlapping parts are united.
 - **Internal cavities are filled**: the offset of a hollow sphere is a solid ball. If the cavities are important, use another mode.
 - **The mesh must be closed.** If there is a hole wider than about two voxels, then the outside gets in through it. A positive offset then returns a shell as in `Unsigned` mode, and a zero or negative one returns an almost empty mesh; no error is reported. The same mesh can give a good result with large voxels and a bad one with small voxels.
 - The time grows with the number of input triangles more than in other modes.

### ProjectionNormal {#OffsetSignDetection_ProjectionNormal}
The sign is taken from the direction of the surface at the point closest to the voxel.
 - It is fast, and precise for a valid mesh.
 - With self-intersections, the closest point can belong to a triangle hidden inside another part. The sign is then wrong, and the result gets extra pieces and holes.
 - If the mesh has holes, the result has holes as well.
 - The orientation must be correct: for a mesh turned inside-out a positive offset shrinks it instead of expanding.

### OddCrossings {#OffsetSignDetection_OddCrossings}
A voxel is inside if a ray from it crosses the surface an odd number of times.
 - It is as fast as `ProjectionNormal`, and triangle orientation does not matter.
 - The overlap of two parts is considered outside, because it is behind two surfaces.
 - Do not use it for meshes with holes: all the rays that pass through a hole give a wrong sign, and the result depends on how the mesh is rotated.

### HoleWindingRule {#OffsetSignDetection_HoleWindingRule}
The sign is found from the generalized winding number, which takes into account all triangles of the mesh. It changes smoothly near holes, and is not confused by self-intersections.
 - It is the most robust mode and the slowest one on CPU.
 - The orientation must be correct in most of the mesh: an inside-out part is considered outside.
 - Mesh regions are not supported: pass a whole mesh, not a part of it.

These fields of \ref MR::OffsetParameters are used only in this mode:

| Field | Default | When to change |
|---|---|---|
| `closeHolesInHoleWindingNumber` | `true` | Set `false` to leave the holes of the input open in the result; it is also faster. Ignored in Smooth offset, where the result is always closed. |
| `windingNumberThreshold` | `0.5` | Set `0` for almost flat open surfaces, such as a terrain: one side of the surface is then considered inside, and the result is open. |
| `windingNumberBeta` | `2` | Larger values are more precise and slower. The minimum is 1. |
| `fwn` | not set | Set it to compute [on GPU](\ref OffsetSignDetection_Cuda). |

## Shrinking Meshes with Self-Intersections {#OffsetSignDetection_Shrink}

The modes above decide where the inside is, but the distance is still measured to **all** triangles, including those hidden inside the solid. They do not affect a positive offset, but with a negative one the result is cut around the hidden triangles, in any mode.

Remove the hidden triangles first by a zero offset, and then shrink the result:
```cpp
MR::GeneralOffsetParameters params;
params.voxelSize = voxelSize;
params.signDetectionMode = MR::SignDetectionMode::HoleWindingRule;
auto healed = MR::generalOffsetMesh( mesh, 0.0f, params );
if ( !healed )
    return MR::unexpected( healed.error() );

params.signDetectionMode = MR::SignDetectionMode::ProjectionNormal; // healed mesh is closed
return MR::generalOffsetMesh( *healed, -distance, params );
```
For example, for two overlapping spheres of radius 1 shrunk by 0.2, the volume must be 3.90. This code gives 3.89, `OpenVDB` alone gives 3.58, and `HoleWindingRule` alone gives 2.32.

## Speed {#OffsetSignDetection_Speed}

Offset of a closed mesh with 244 thousand triangles by 2% of its diagonal, with the voxel size from `suggestVoxelSize( mesh, 5e6f )`, median time on AMD Ryzen 9 3900X and NVIDIA GTX TITAN X:

| Mode | Standard | Smooth |
|---|---|---|
| `Unsigned` | 0.24 s | 0.81 s |
| `OpenVDB` | 0.82 s | 0.86 s |
| `ProjectionNormal` | 0.24 s | not supported |
| `OddCrossings` | 0.19 s | not supported |
| `HoleWindingRule` | 0.95 s | 1.60 s |
| `HoleWindingRule` with CUDA | 0.15 s | 1.06 s |

The ratios depend on the mesh and the voxel size, so measure on your own data if the speed is important.

If the triangles are much larger than a voxel, subdividing the mesh first can speed up all modes except `OpenVDB`. \ref MR::rebuildMesh does it by default.

### CUDA {#OffsetSignDetection_Cuda}

Only `HoleWindingRule` is accelerated. Assign an object from the `MRCuda` library to `fwn`:
```cpp
#include <MRCuda/MRCudaBasic.h>
#include <MRCuda/MRCudaFastWindingNumber.h>

params.signDetectionMode = MR::SignDetectionMode::HoleWindingRule;
if ( auto device = MR::Cuda::getDeviceInfo(); device && device->fitForComputations() )
    params.fwn = std::make_shared<MR::Cuda::FastWindingNumber>( mesh );
```
See also the \ref ExampleCudaOffset "example in Python".

## Functions with Their Own Rules {#OffsetSignDetection_Special}

| Function | Sign detection |
|---|---|
| \ref MR::offsetMesh and Smooth mode of \ref MR::generalOffsetMesh | Only `Unsigned`, `OpenVDB` and `HoleWindingRule` are supported. |
| \ref MR::doubleOffsetMesh | `signDetectionMode` is ignored: closed meshes are processed as in `OpenVDB` mode, meshes with holes as in `HoleWindingRule` mode. |
| \ref MR::partialOffsetMesh, \ref MR::offsetPolyline | Always `Unsigned`. |
| \ref MR::rebuildMesh | Has its own `signMode` with automatic selection. |

See also: \ref ExampleMeshOffset.
