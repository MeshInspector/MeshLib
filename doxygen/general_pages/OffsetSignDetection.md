# Choosing Sign Detection Mode for Offset {#OffsetSignDetection}

[TOC]

Voxel-based offsets (\ref MR::generalOffsetMesh, \ref MR::mcOffsetMesh, \ref MR::sharpOffsetMesh, \ref MR::offsetMesh) compute the distance from every voxel to the mesh, and then extract the surface where the distance equals the offset. The distance itself is simple; the hard part is its **sign**: is the voxel inside the mesh or outside? [MR::SignDetectionMode](\ref MR::SignDetectionMode) selects how it is found. A mode that does not suit the mesh gives extra or missing surfaces, or holes in the result.

## Quick Choice {#OffsetSignDetection_Quick}

| Input mesh | Standard or Sharpening offset | Smooth offset |
|---|---|---|
| Closed, consistently oriented, without self-intersections | `ProjectionNormal` | `HoleWindingRule` |
| Closed, with internal cavities to keep, without self-intersections | `ProjectionNormal` | `HoleWindingRule` |
| Closed, some parts are inside-out, without self-intersections | `OddCrossings` | `OpenVDB` |
| Closed, with self-intersections or overlapping parts | `HoleWindingRule` | `HoleWindingRule` |
| With holes, but still representing a solid | `HoleWindingRule` | `HoleWindingRule` |
| Open surface without inside, a shell on both sides is needed | `Unsigned` | `Unsigned` |
| Unknown | `HoleWindingRule` | `HoleWindingRule` |

 - The default mode is `OpenVDB`. It is suitable for closed meshes only.
 - To **shrink** a mesh with self-intersections or overlapping parts (negative offset), or to offset a mesh with large holes in any direction, [heal it first](\ref OffsetSignDetection_Shrink).
 - If you have an NVIDIA GPU, `HoleWindingRule` [with CUDA](\ref OffsetSignDetection_Cuda) is about as fast as the simpler modes.

For a zero or positive offset, \ref MR::selectOffsetSignMode checks the mesh and selects the mode in C++:
```cpp
#include <MRMesh/MRMesh.h>
#include <MRVoxels/MROffset.h>
#include <MRVoxels/MROffsetSignMode.h>

auto selected = MR::selectOffsetSignMode( mesh, params.mode );
if ( !selected )
    return MR::unexpected( selected.error() );
params.signDetectionMode = selected->mode;
return MR::generalOffsetMesh( selected->mesh ? *selected->mesh : mesh, offset, params );
```
 - It selects `ProjectionNormal`, or `OpenVDB` for Smooth offset, if this is safe. Otherwise it selects `HoleWindingRule`: if the mesh has holes or self-intersections, for an open region of a closed mesh in Smooth offset, if some solids are touching or lying inside other solids in Standard and Sharpening offsets, or if there are cavities in Smooth offset. For the Smooth offsets larger than a few voxels, `HoleWindingRule` can be used instead of the selected `OpenVDB`, which can be slower.
 - If a closed mesh has inside-out components, then `selected->mesh` is its copy with these components flipped. Inside-out components crossing the others are flipped only if no component has positive volume, e.g. in a completely inside-out mesh without cavities. Otherwise they are not flipped, because they can be channels or parts of a cavity.
 - It never selects `Unsigned`: do it yourself if you need a shell around an open surface.
 - The selected mode can be not enough if the mesh has large holes, and for a negative offset also if it has overlapping, touching or nested solids: [heal such a mesh first](\ref OffsetSignDetection_Shrink).
 - In Smooth offset, a cavity between touching solids is filled if no component of the mesh has negative volume after the inside-out ones are corrected.

\ref MR::rebuildMesh uses the same function if `signMode` is `SignDetectionModeShort::Auto`.

To make your own choice, use the functions that it is based on: \ref MR::hasSelfCollisionsOrTouches for any mesh, and for closed meshes \ref MR::findComponentPlacement, which finds inside-out parts and the parts lying inside other parts, and a faster function \ref MR::getClosedPartInfo, which only tells whether the mesh has cavities or inside-out parts, without distinguishing them.

## How the Modes Differ {#OffsetSignDetection_Compare}

| | `Unsigned` | `OpenVDB` | `ProjectionNormal` | `OddCrossings` | `HoleWindingRule` |
|---|---|---|---|---|---|
| Holes in the mesh | shell | not supported | result has holes | not reliable | closed |
| Self-intersections, overlapping parts | shell | united | not reliable | overlap becomes outside | united |
| Internal cavities | shell | filled | kept | kept | kept |
| Uses triangle orientation | no | no | yes | no | yes |
| Smooth offset | yes | yes | no | no | yes |
| CUDA | no | no | no | no | yes |

If `ProjectionNormal` or `OddCrossings` is selected for Smooth offset, no error is reported in Release builds and in Python: `OpenVDB` is silently used instead.

### Unsigned {#OffsetSignDetection_Unsigned}
All distances are positive, so the result is a shell around the surface: for a closed mesh it consists of an outer and an inner surface.
 - Use it for open surfaces, such as a scan of one side of an object, where "inside" has no meaning.
 - The offset must be at least one voxel: with a smaller one the shell can get gaps or fall apart into many pieces.
 - Pass a positive value: a negative one gives an empty mesh in Standard and Sharpening offsets.
 - For an open surface the result is a closed wall, which extends to both sides of the surface.
 - To keep only one side of the shell, call \ref MR::offsetOneDirection. \ref MR::thickenMesh returns that side together with the original surface, but does not connect them along the border of an open surface. Both functions accept negative offsets in this mode.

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
 - It is the most robust mode. For closed meshes it is [about as fast](\ref OffsetSignDetection_Speed) as the simpler modes, and for meshes with holes it is slower.
 - The orientation must be correct in most of the mesh: with the default `windingNumberThreshold`, an inside-out part is considered outside. A positive offset then makes a shell around that part, and a zero or negative one removes it. If the whole mesh is inside-out, then with the default threshold the result of a zero or negative offset is empty.
 - The surface that closes a hole is not moved by the offset, because there are no triangles in the hole to measure the distance to. If the holes are large, [heal the mesh first](\ref OffsetSignDetection_Shrink).
 - Mesh regions are not supported: pass a whole mesh, not a part of it.

These fields of \ref MR::OffsetParameters are used only in this mode:

| Field | Default | When to change |
|---|---|---|
| `closeHolesInHoleWindingNumber` | `true` | Set `false` to leave the holes of the input open in the result; it is also faster. Ignored in Smooth offset, where the holes are always closed. |
| `windingNumberThreshold` | `0.5` | Set `0` for almost flat open surfaces, such as a terrain: one side of the surface is then considered inside. The result is open in Standard and Sharpening offsets; in Smooth offset it gets an extra surface along the border of the processed voxels, which closes it. |
| `windingNumberBeta` | `2` | Larger values are more precise and slower. The minimum is 1. |
| `fwn` | not set | Set it to compute [on GPU](\ref OffsetSignDetection_Cuda). |

## Healing Before Offset: Self-Intersections and Large Holes {#OffsetSignDetection_Shrink}

The modes above decide where the inside is, but the distance is still measured to the triangles of the input mesh:
 - It is measured to **all** triangles, including those hidden inside the solid. With `HoleWindingRule` and `OpenVDB` they do not affect a positive offset, but with `HoleWindingRule` and a negative offset the result is cut around them. In negative offsets, `OpenVDB` ignores most of the hidden triangles, but still loses some volume near the lines where the parts cross; the smaller the voxels, the smaller the loss.
 - There are no triangles in a hole, so the surface that closes it stays in place both for positive and for negative offsets. For example, if a cube without the top face is offset by `HoleWindingRule`, the middle of the new top stays at the height of the hole.

In both cases, remove the hidden triangles and close the holes by a zero offset first, and then offset the result:
```cpp
MR::GeneralOffsetParameters params;
params.voxelSize = voxelSize;
params.signDetectionMode = MR::SignDetectionMode::HoleWindingRule;
auto healed = MR::generalOffsetMesh( mesh, 0.0f, params );
if ( !healed )
    return MR::unexpected( healed.error() );

params.signDetectionMode = MR::SignDetectionMode::ProjectionNormal; // healed mesh is closed; for Smooth offset keep HoleWindingRule
return MR::generalOffsetMesh( *healed, offset, params ); // negative offset to shrink
```
For example, for two spheres `makeUVSphere( 1, 64, 64 )` with the distance 1 between the centers, shrunk by 0.2, the volume must be about 3.90. With voxel size 0.03 this code gives 3.88, `OpenVDB` alone gives 3.59, and `HoleWindingRule` alone gives 2.31. With voxel size 0.0125 `OpenVDB` alone gives 3.73.

## Speed {#OffsetSignDetection_Speed}

Offset of a closed mesh with 244 thousand triangles by 2% of its diagonal, with the voxel size from `suggestVoxelSize( mesh, 5e6f )`, median time on AMD Ryzen 9 3900X and NVIDIA GTX TITAN X:

| Mode | Standard | Smooth |
|---|---|---|
| `Unsigned` | 0.24 s | 0.21 s |
| `OpenVDB` | 0.50 s | 0.50 s |
| `ProjectionNormal` | 0.25 s | not supported |
| `OddCrossings` | 0.17 s | not supported |
| `HoleWindingRule` | 0.19 s | 0.17 s |
| `HoleWindingRule` with CUDA | 0.08 s | 0.13 s |

The ratios depend on the mesh and the voxel size, so measure on your own data if the speed is important. The offsets smaller than a few voxels take more time in `HoleWindingRule` mode: with zero Smooth offset it is about as fast as `OpenVDB` for this mesh, and up to 2.5 times slower for simple meshes with few triangles.

If the triangles are much larger than a voxel, subdividing the mesh first can speed up the offset. \ref MR::rebuildMesh does it by default in all modes except `OpenVDB`.

Many long triangles much narrower than a voxel, as in a cylinder with a thousand sectors, slow down all modes, because their bounding boxes overlap one another. `OpenVDB` is less sensitive to them than the other modes.

### CUDA {#OffsetSignDetection_Cuda}

Only `HoleWindingRule` is accelerated. In Smooth offset, CUDA helps mostly with the offsets smaller than a few voxels; the larger ones can be as fast on CPU, without `fwn`. Assign an object from the `MRCuda` library to `fwn`:
```cpp
#include <MRCuda/MRCudaBasic.h>
#include <MRCuda/MRCudaFastWindingNumber.h>

params.signDetectionMode = MR::SignDetectionMode::HoleWindingRule;
if ( auto device = MR::Cuda::getDeviceInfo(); device && device->fitForComputations() )
    params.fwn = std::make_shared<MR::Cuda::FastWindingNumber>( mesh );
```
The object belongs to one mesh: it keeps a reference to the mesh and caches its data on first use. Create it for the same mesh that you offset, keep that mesh alive, and create a new object if the mesh changes. Otherwise the result is wrong, and no error is reported. In particular, after [healing](\ref OffsetSignDetection_Shrink) do not use the object of the original mesh for the healed one.

See also the \ref ExampleCudaOffset "example in Python".

## Functions with Their Own Rules {#OffsetSignDetection_Special}

| Function | Sign detection |
|---|---|
| \ref MR::offsetMesh and Smooth mode of \ref MR::generalOffsetMesh | Only `Unsigned`, `OpenVDB` and `HoleWindingRule` are supported. |
| \ref MR::doubleOffsetMesh | `signDetectionMode` is ignored: closed meshes are processed as in `OpenVDB` mode, meshes with holes as in `HoleWindingRule` mode. |
| \ref MR::partialOffsetMesh, \ref MR::offsetPolyline | Always `Unsigned`. |
| \ref MR::rebuildMesh | Has its own `signMode` with automatic selection. |

See also: \ref ExampleMeshOffset.
