# How to use MeshLib .NET bindings in Wasm?

MeshLib has a separate binary distribution for Wasm. The MeshLib NuGet package does not support Wasm. (In particular, because at the time of writing Nuget-for-Unity [doesn't support targeting Wasm](https://github.com/GlitchEnzo/NuGetForUnity/pull/756).)

Instead we provide a separate archive named `meshlib_vA.B.C.D_dotnet-wasm.zip`. Get it from the [Releases page](https://github.com/MeshInspector/MeshLib/releases).

## Instructions for Unity

### Disable the regular version of MeshLib in Wasm

If you also have installed MeshLib in Nuget-for-Unity (which is a good idea to be able to use MeshLib outside of Wasm, i.e. in the Unity editor and when targeting other platforms), then you must ensure it is not used for Wasm. To do that:

  1. In the `Project` tab (at the bottom of the screen by default), go to `Assets/Packages/MeshLib.A.B.C.D/lib/netstandard2.0/`

  2. Click on `MRDotNet2.dll` (extension not shown by default, it will have the "puzzle piece" icon).

     * On the right panel, enable `Exclude Platforms`->`WebGL`.

     * Click `Apply`.

### Add the Wasm version

  1. Unzip `meshlib_vA.B.C.D_dotnet-wasm.zip` and drag the contents into `Assets` in unity. They can be placed anywhere, but avoid putting them into `Packages/`, as Nuget-for-Unity can delete some files from there.

     Delete the `dotnet` directory of the archive: its files are for .NET projects, not for Unity.

  2. Click on `meshlib_vA.B.C.D_dotnet-wasm/MRDotNet2Static.dll`.

     * On the right panel, uncheck `Any Platform`, and enable only `Include Platforms`->`WebGL`.

     * Click `Apply`.

  3. Open `meshlib_vA.B.C.D_dotnet-wasm/native/emsdk-X.Y.Z/singlethreaded/` or `.../multithreaded/`.

     The `emsdk-X.Y.Z` version must match your Unity version. Consult [this table](https://docs.unity3d.com/6000.7/Documentation/Manual/webgl-native-plugins-with-emscripten.html) for which Unity version corresponds to which EMSDK version.

     The "singlethreaded"/"multithreaded" part must match your Wasm build settings in Unity. If you enabled Wasm multithreading in Unity, use the multithreaded version of the files. If you don't know what you're doing, you probably have a single-threaded build.

     * Select all files there (`.a` files).

     * On the right panel, similarly uncheck `Any Platform`, and enable only `Include Platforms`->`WebGL`.

     * Click `Apply`.

  4. Uncheck the unused libraries:

     * If you used `.../singlethreaded/` libraries, then delete or disable the `.../multithreaded/` ones, or vice versa.

       Similarly, delete or disable all other `emsdk-X.Y.Z` versions, other than the one you're using.

     * To disable them (as an alternative to deleting the files), open the respective directory, select all files there (`.a` files), uncheck `Any Platform` and uncheck all platforms.

## Instructions for .NET (`browser-wasm`)

For .NET applications built for Wasm (`browser-wasm`, e.g. Blazor WebAssembly) the archive has the `dotnet` directory:

  * `MRDotNet2Wasm.dll`, the assembly to use there instead of `MRDotNet2.dll`. It has the same API as `MRDotNet2Static.dll` (so no STEP, TIFF and PDF files), but imports the functions by the library names `MeshLibC2` and `MeshLibC2Cuda`: .NET finds the functions of statically linked libraries by the names of the linked files, and does not support `[DllImport("__Internal")]` of Unity there.

  * `emsdk-X.Y.Z/.../MeshLibC2.c` and `MeshLibC2Cuda.c`, compiled together with the application: the `longjmp` support that some of the libraries need from the linking toolchain.

  * `MeshLib.Wasm.targets`, which adds all of the above and the libraries from `native/` to a project.

To use it:

  1. Install the workload: `dotnet workload install wasm-tools` (or e.g. `wasm-tools-net10` if the target framework is older than the SDK). Without it the build stops with an error.

  2. Unzip the archive and import the file into the project:

     ```xml
     <Import Project="path/to/meshlib_dotnet-wasm/dotnet/MeshLib.Wasm.targets" />
     ```

     Nothing else is needed, the libraries are linked into `dotnet.native.wasm`. The file does nothing when the project is built for another platform, where the `MeshLib` NuGet package can be referenced with a condition on `$(RuntimeIdentifier)`.

The libraries of Emscripten 3.1.38 without threads are linked by default, which is right for .NET 8, 9 and 10 (Emscripten 3.1.34 and 3.1.56). The properties `MeshLibWasmEmsdk` and `MeshLibWasmThreading` select another directory of `native/`. Only the single-threaded build with .NET 10 is tested in CI; `test_nuget/WasmTestProj` is the project of that test.
