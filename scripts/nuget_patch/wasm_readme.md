# MeshLib for Unity WebGL

The .NET bindings of [MeshLib](https://meshlib.io/), a 3D data processing SDK, for WebAssembly builds of Unity. For Windows, Linux and macOS use the [MeshLib](https://www.nuget.org/packages/MeshLib) package, it has the same API.

The package contains
* `lib/netstandard2.0/MRDotNet2Static.dll`, the managed assembly calling the statically linked native code (`DllImport("__Internal")`),
* `native/emsdk-<version>/singlethreaded` and `native/emsdk-<version>/multithreaded`, the static libraries built by each supported Emscripten version without and with threads.

Exactly one directory of the static libraries must be linked into the application: the one of the Emscripten version of your toolchain and of your threading mode.

## Unity (WebGL)

Install the package with [NuGetForUnity](https://github.com/GlitchEnzo/NuGetForUnity) from a local package source, then in the editor enable `MRDotNet2Static.dll` and the `.a` files of one `native/emsdk-<version>/<threading>` directory for the WebGL platform only, and disable the other `.a` files for all platforms. The Emscripten version of each Unity version is listed in the [Unity manual](https://docs.unity3d.com/Manual/webgl-native-plugins-with-emscripten.html). See the [step by step instructions](https://github.com/MeshInspector/MeshLib/blob/master/docs/using_dotnet_wasm_bindings.md).

## .NET (browser-wasm, Blazor)

Not supported: the libraries are built with the JavaScript-based `setjmp`/`longjmp` as Unity needs, and the .NET `wasm-tools` toolchain links only WebAssembly-based ones.

## License

See `LICENSE.txt` and `THIRD-PARTY-NOTICES.txt` in the package.
