# MeshLib for WebAssembly

The WebAssembly build of [MeshLib](https://meshlib.io/), a 3D data processing SDK, for .NET (`browser-wasm`) and Unity (WebGL). For Windows, Linux and macOS use the [MeshLib](https://www.nuget.org/packages/MeshLib) package alone.

The package contains
* `native/emsdk-<version>/singlethreaded` and `native/emsdk-<version>/multithreaded`, the static libraries built by each supported Emscripten version without and with threads,
* `lib/netstandard2.0/MRDotNet2Wasm.dll`, the managed assembly for .NET, and `build/`, the MSBuild targets and C sources linking the libraries into .NET projects,
* `unity/MRDotNet2Static.dll`, the managed assembly for Unity, which calls the statically linked native code (`DllImport("__Internal")`).

Both assemblies have the same API as `MRDotNet2.dll` of the `MeshLib` package, except for the file formats not available in WebAssembly (STEP, TIFF, PDF).

Exactly one directory of the static libraries is linked into an application: the one of the Emscripten version closest to the toolchain's and of the threading mode of the application.

## .NET (browser-wasm, Blazor WebAssembly)

Install the `wasm-tools` workload (`dotnet workload install wasm-tools`, or e.g. `wasm-tools-net10` if the target framework is older than the SDK) and reference this package instead of `MeshLib`: it has the managed assembly and passes the libraries to the linker.

```xml
<PackageReference Include="MeshLib.Wasm" Version="..." />
```

A project built both for `browser-wasm` and for other platforms needs a condition on each of the two references, because the assemblies of the two packages define the same types.

The directory of the libraries is selected by the properties `MeshLibWasmEmsdk` (`3.1.38` by default, which is for the Emscripten 3.1.34 of .NET 8 and 3.1.56 of .NET 9 and 10) and `MeshLibWasmThreading` (`singlethreaded`, or `multithreaded` if `WasmEnableThreads` is `true`). Only the single-threaded build with .NET 9 and 10 is tested.

## Unity (WebGL)

Install the package with [NuGetForUnity](https://github.com/GlitchEnzo/NuGetForUnity) from a local package source, then in the editor enable `unity/MRDotNet2Static.dll` and the `.a` files of one `native/emsdk-<version>/<threading>` directory for the WebGL platform only, and disable `lib/netstandard2.0/MRDotNet2Wasm.dll` and the other `.a` files for all platforms. The Emscripten version of each Unity version is listed in the [Unity manual](https://docs.unity3d.com/Manual/webgl-native-plugins-with-emscripten.html). See the [step by step instructions](https://github.com/MeshInspector/MeshLib/blob/master/docs/using_dotnet_wasm_bindings.md).

## License

See `LICENSE.txt` and `THIRD-PARTY-NOTICES.txt` in the package.
