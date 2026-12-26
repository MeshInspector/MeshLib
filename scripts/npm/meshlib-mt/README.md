# @meshinspector/meshlib-mt

[MeshLib](https://meshlib.io/) geometry library compiled to WebAssembly — the **multi-threaded** build, with the
**complete MeshLib API** generated from the C++ headers as ES modules with TypeScript declarations.

This is the higher-throughput sibling of [`@meshinspector/meshlib`](https://www.npmjs.com/package/@meshinspector/meshlib)
(single-threaded), with an identical API. It uses worker threads and `SharedArrayBuffer` to parallelize
geometry operations.

- Source: https://github.com/MeshInspector/MeshLib
- Documentation: https://meshlib.io/documentation/index.html

## Requirements

- Node.js >= 21, or a current browser on a [cross-origin isolated](#browser-cross-origin-isolation) page.
- For `using`: Node.js 24, Chrome or Edge 134, Firefox 141, Safari 27.3 or newer.

## Install

```sh
npm install @meshinspector/meshlib-mt
```

## Usage

The same as `@meshinspector/meshlib`, see its README for the API overview, memory management, bundlers
and TypeScript. In short:

```js
import * as ml from '@meshinspector/meshlib-mt';

await ml.init();

using mesh = ml.makeUVSphere(1, 64, 64);
using settings = new ml.DecimateSettings();
settings.maxError = 0.01;
settings.subdivideParts = 16; // decimated in parallel
ml.decimateMesh(mesh, settings);
console.log('faces after decimation =', mesh.topology.numValidFaces());
```

JS callbacks can only run on the thread that called `init()`, and MeshLib calls some of them from its worker threads,
which aborts the module: `preCollapse` and `adjustCollapse` of `DecimateSettings` with `subdivideParts > 1` (keep it
at 1 when passing them), the `data` of a `FunctionVolume` in `marchingCubes()` (use `@meshinspector/meshlib` there).
Progress callbacks are safe, MeshLib reports progress only from the calling thread.

## Browser: cross-origin isolation

The multi-threaded build relies on `SharedArrayBuffer`, which browsers only enable on cross-origin isolated
pages. The server must send these headers for the page that loads the module:

```
Cross-Origin-Opener-Policy: same-origin
Cross-Origin-Embedder-Policy: require-corp
```

Without them `crossOriginIsolated` is `false` and `init()` never resolves. Where you cannot set response
headers (GitHub Pages and similar static hosting), a `coi-serviceworker`-style shim re-serves the page with
the headers. In Node.js nothing is needed.

## Use from CDN

The browser refuses to run a worker script from another origin, so the worker pool of the module must start
from a same-origin URL: fetch the module and pass it to `init()` as a `Blob`. The module must be the one of the
imported release, so pin it by its tag (`v1.2.3.456` is an example, take a real one from the
[releases page](https://github.com/MeshInspector/MeshLib/releases)):

```js
import * as ml from 'https://js.meshlib.io/meshlib-mt@v1.2.3.456/index.mjs';

const url = 'https://js.meshlib.io/meshlib-mt@v1.2.3.456/MeshLibC2.mjs';
const blob = new Blob( [ await ( await fetch( url ) ).text() ], { type: 'text/javascript' } );
await ml.init( { mainScriptUrlOrBlob: blob } );
```

The unpinned `https://js.meshlib.io/meshlib-mt/index.mjs` re-exports the latest release, but only the pinned
directory holds the module files.

## Migrating from the 3.x packages

The packages up to 3.1.x shipped a hand-written Embind module with a part of the API. That module is still published, as
`@meshinspector/meshlib-light-mt`: to keep the old API, switch to it, replacing `meshlib-mt` with `meshlib-light-mt` in the
package and file names (`meshlib-light-mt.mjs`, `meshlib-light-mt.wasm`). This package has a different, generated API:

- The default export (`import createMeshLib`, `const ml = await createMeshLib()`) became a namespace import and an `init()` call:
  `import * as ml from '@meshinspector/meshlib-mt'; await ml.init();`.
- On the CDN the entry point is `index.mjs` instead of `meshlib-mt.mjs`.
- The classes, functions and fields now follow the C++ API one to one (the same names, parameters and defaults as in the C++
  reference), so the hand-written helpers of the old module have no direct counterparts: look up the C++ function instead.
- Objects are freed with `using` (recommended) or, as before, with `.delete()`, and the typed-array conversions are `toArray()`/`view()`/`fromArray()`.
