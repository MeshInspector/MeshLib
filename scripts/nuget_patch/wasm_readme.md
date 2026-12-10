# MeshLib for WebAssembly

The WebAssembly build of [MeshLib](https://meshlib.io/), a 3D data processing SDK, for .NET (`browser-wasm`). For Windows, Linux and macOS use the [MeshLib](https://www.nuget.org/packages/MeshLib) package, and for Unity (WebGL) the archive `meshlib_vA.B.C.D_unity-wasm.zip` from the [Releases page](https://github.com/MeshInspector/MeshLib/releases).

The package contains
* `native/emsdk-3.1.38/singlethreaded` and `native/emsdk-3.1.38/multithreaded`, the static libraries built by Emscripten without and with threads,
* `lib/netstandard2.0/MRDotNet2Wasm.dll`, the managed assembly,
* `build/`, the MSBuild targets and C sources linking the libraries into .NET projects.

The assembly has the same API as `MRDotNet2.dll` of the `MeshLib` package, except for the file formats not available in WebAssembly (STEP, TIFF, PDF).

## .NET (browser-wasm, Blazor WebAssembly)

Install the `wasm-tools` workload (`dotnet workload install wasm-tools`, or e.g. `wasm-tools-net10` if the target framework is older than the SDK) and reference this package instead of `MeshLib`: it has the managed assembly and passes the libraries to the linker.

```xml
<PackageReference Include="MeshLib.Wasm" Version="..." />
```

A project built both for `browser-wasm` and for other platforms needs a condition on each of the two references, because the assemblies of the two packages define the same types.

The libraries are built by Emscripten 3.1.38, which is for the Emscripten 3.1.34 of .NET 8 and 3.1.56 of .NET 9 and 10. The ones without threads are linked, or the ones with threads if `WasmEnableThreads` is `true` (the property `MeshLibWasmThreading`, `singlethreaded` or `multithreaded`, overrides it). Only the single-threaded build with .NET 9 and 10 is tested.

## License

See `LICENSE.txt` and `THIRD-PARTY-NOTICES.txt` in the package.
