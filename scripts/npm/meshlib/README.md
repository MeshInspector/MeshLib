# @meshinspector/meshlib

[MeshLib](https://meshlib.io/) geometry library compiled to WebAssembly, with the **complete MeshLib API**
generated from the C++ headers (the same way as the Python, C#, Rust and Java bindings), as ES modules with
TypeScript declarations.

This package ships the **single-threaded** build. The multi-threaded build is
[`@meshinspector/meshlib-mt`](https://www.npmjs.com/package/@meshinspector/meshlib-mt), with an identical API.

- Source: https://github.com/MeshInspector/MeshLib
- Documentation: https://meshlib.io/documentation/index.html

## Requirements

- Node.js >= 21, or a current browser.
- For `using`: Node.js 24, Chrome or Edge 134, Firefox 141, Safari 27.3 or newer.

## Install

```sh
npm install @meshinspector/meshlib
```

## Usage

Import the package as a namespace, initialize it once (this downloads and instantiates the wasm), then the
whole MeshLib API is there: the classes of the `MR` namespace at the top level, the nested namespaces
(`MeshLoad`, `MeshSave`, `MeshBuilder`, ...) as namespace objects.

> Declare MeshLib objects with `using` instead of `const`, as below, and their memory is freed automatically
> at the end of the scope. On runtimes without `using`, call `.delete()` instead — see
> [Memory management](#memory-management).

```js
import * as ml from '@meshinspector/meshlib';

await ml.init();

// Build a cube (side 2) from raw geometry.
const positions = new Float32Array([
  -1, -1, -1,   1, -1, -1,   1, 1, -1,   -1, 1, -1,
  -1, -1,  1,   1, -1,  1,   1, 1,  1,   -1, 1,  1,
]);
const indices = new Uint32Array([
  0, 2, 1,  0, 3, 2,  4, 5, 6,  4, 6, 7,  0, 1, 5,  0, 5, 4,
  3, 6, 2,  3, 7, 6,  0, 4, 7,  0, 7, 3,  1, 2, 6,  1, 6, 5,
]);

using coords = ml.VertCoords.fromArray(positions);
using tris = ml.Triangulation.fromArray(indices);
using mesh = ml.Mesh.fromTriangles(coords, tris);

console.log('volume =', mesh.volume()); // ~8

// Any MeshLib function: a boolean with a sphere, then the result back as typed arrays.
using sphere = ml.makeUVSphere(1.5, 32, 32);
using result = ml.boolean(mesh, sphere, ml.BooleanOperation.Intersection);
console.log('intersection volume =', result.mesh.volume());
const outPositions = result.mesh.points.toArray();                  // Float32Array, x y z per vertex
const outIndices = result.mesh.topology.getTriangulation().toArray(); // Int32Array, 3 vertex ids per triangle
```

The API follows the C++ one: see the [C++ reference](https://meshlib.io/documentation/index.html), the
same classes, functions, parameters and defaults. What's different:

- Fields are properties (`settings.maxError = 0.05`, `mesh.topology`), overloads are resolved by the
  argument types, `std::string` results are strings, `Expected` results are unwrapped (an error throws
  `UnexpectedResultException`), C++ exceptions throw `CppException`.
- Parameters with defaults can be omitted or passed as `null`; `std::function` parameters (progress
  callbacks) take a plain JS function. In `@meshinspector/meshlib-mt` it can only run on the thread that called
  `init()`, so a callback that MeshLib calls from its worker threads aborts the module (`DecimateSettings.preCollapse`
  with `subdivideParts > 1`, the `data` of a `FunctionVolume` in `marchingCubes()`): keep `subdivideParts = 1` when
  passing decimation callbacks, or use this package. Progress callbacks are safe.
- The contiguous containers (`VertCoords`, `Triangulation`, `std::vector`s, ...) have `toArray()`,
  `view()`, `setFromArray()` and `fromArray()` for typed arrays.
- Every `.d.mts` carries the doc comments of the C++ API, so editors show them.

## Memory management

Values returned from the API (meshes, bit sets, settings, result objects, ...) hold WebAssembly memory.
They are freed when the JavaScript garbage collector collects them, but it does so late and unpredictably,
so don't rely on it for the large ones. Declare them with `using`:

```js
{
  using mesh = ml.makeUVSphere(1, 64, 64);
  // ... use mesh
} // mesh is freed here, even if an exception is thrown
```

For an object that must outlive the scope, or on older runtimes (where `using` is a syntax error), call `.delete()`:

```js
const mesh = ml.makeUVSphere(1, 64, 64);
// ... use mesh
mesh.delete();
```

References into other objects (`mesh.points`, `mesh.topology`, `result.mesh` of a `BooleanResult`, the elements returned by
`index()`) don't own anything. They protect their owner from the garbage collector, but not from `using` or `.delete()`:
don't use them after the owner is freed. To keep such a part longer, copy it: `new ml.Mesh(result.mesh)`, or
`.copy()` for a small struct such as `Vector3f`.

Objects don't keep alive what they reference: a `MeshPart` points at its mesh (and face region), so declare those with
`using` or `.delete()` them after the last use of the part, rather than passing a temporary like `ml.makeCube(...)`.

The [setup guide](https://meshlib.io/documentation/MeshLibJsSetupGuide.html) also covers `DisposableStack` and compiling `using`
for older runtimes.

## Node.js and the browser

`init()` picks the Node build of the module (with access to the real file system, so `MeshLoad` and
`MeshSave` work with paths) under Node.js, and the browser build everywhere else. In the browser, file
functions see the module's in-memory file system (`ml.ffi.M.FS`); load files with `fetch` and pass the
bytes through it.

## Use from CDN

In the browser you can skip npm entirely and import the module directly:

```js
// latest release
import * as ml from 'https://js.meshlib.io/meshlib/index.mjs';

// or pin a release — v1.2.3.456 is an example tag, not a real one
import * as ml from 'https://js.meshlib.io/meshlib@v1.2.3.456/index.mjs';
```

To pin, take a real tag from the [releases page](https://github.com/MeshInspector/MeshLib/releases): it has a
leading `v` and four components, and is **not** the npm version — the tag `v1.2.3.456` would be npm `1.2.3-456`.
The unpinned `index.mjs` re-exports the latest pinned release, which holds the module files themselves: the bindings
bundled into one `index.mjs`, the Emscripten glue `MeshLibC2.mjs` and the wasm.

## Using with bundlers

The package is a few dozen ES modules plus the wasm sidecar. Vite and webpack 5 resolve the `.wasm` from
the module and emit it as an asset, so a plain `import` needs no configuration. For other bundlers, import
the wasm as an asset URL and hand it to the loader via `locateFile`:

```js
import * as ml from '@meshinspector/meshlib';
import wasmUrl from '@meshinspector/meshlib/MeshLibC2.wasm';

await ml.init( { locateFile: () => wasmUrl } );
```

The options of `init()` go to the Emscripten module factory (`locateFile`, `print`, `printErr`, ...).

## TypeScript

The package ships type definitions for the whole API:

```ts
import * as ml from '@meshinspector/meshlib';

await ml.init();
using mesh: ml.Mesh = ml.makeUVSphere(1, 32, 32);
using settings = new ml.DecimateSettings();
settings.maxError = 0.05;
using result: ml.DecimateResult = ml.decimateMesh(mesh, settings);
```

`using` requires TypeScript 5.2 or newer, with `ESNext` (or `ESNext.Disposable`) in the `lib` compiler option.

Also make sure to add `"type": "module"` to your package.json.

## Migrating from the 3.x packages

The packages up to 3.1.x shipped a hand-written Embind module with a part of the API. That module is still published, as
`@meshinspector/meshlib-light`: to keep the old API, switch to it, replacing `meshlib` with `meshlib-light` in the package
and file names (`meshlib-light.mjs`, `meshlib-light.wasm`). This package has a different, generated API:

- The default export (`import createMeshLib`, `const ml = await createMeshLib()`) became a namespace import and an `init()` call:
  `import * as ml from '@meshinspector/meshlib'; await ml.init();`.
- On the CDN the entry point is `index.mjs` instead of `meshlib.mjs`.
- The classes, functions and fields now follow the C++ API one to one (the same names, parameters and defaults as in the C++
  reference), so the hand-written helpers of the old module have no direct counterparts: look up the C++ function instead.
- Objects are freed with `using` (recommended) or, as before, with `.delete()`, and the typed-array conversions are `toArray()`/`view()`/`fromArray()`.
