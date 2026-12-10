# How to use MeshLib .NET bindings in Wasm?

MeshLib has separate binary distributions for Wasm. The MeshLib NuGet package does not include them. (In particular, because at the time of writing Nuget-for-Unity [doesn't support targeting Wasm](https://github.com/GlitchEnzo/NuGetForUnity/pull/756).)

Instead we provide, on the [Releases page](https://github.com/MeshInspector/MeshLib/releases):

  * for Unity (WebGL), an archive named `meshlib_vA.B.C.D_unity-wasm.zip` (`meshlib_vA.B.C.D_dotnet-wasm.zip` in older releases),

  * for .NET (`browser-wasm`), a NuGet package `MeshLib.Wasm_vA.B.C.D.nupkg` (package id `MeshLib.Wasm`), see [below](#instructions-for-net-browser-wasm-blazor-webassembly).

## Instructions for Unity

### Disable the regular version of MeshLib in Wasm

If you also have installed MeshLib in Nuget-for-Unity (which is a good idea to be able to use MeshLib outside of Wasm, i.e. in the Unity editor and when targeting other platforms), then you must ensure it is not used for Wasm. To do that:

  1. In the `Project` tab (at the bottom of the screen by default), go to `Assets/Packages/MeshLib.A.B.C.D/lib/netstandard2.0/`

  2. Click on `MRDotNet2.dll` (extension not shown by default, it will have the "puzzle piece" icon).

     * On the right panel, enable `Exclude Platforms`->`WebGL`.

     * Click `Apply`.

### Add the Wasm version

  1. Unzip `meshlib_vA.B.C.D_unity-wasm.zip` and drag the contents into `Assets` in unity. They can be placed anywhere, but avoid putting them into `Packages/`, as Nuget-for-Unity can delete some files from there.

  2. Click on `meshlib_unity-wasm/MRDotNet2Static.dll`.

     * On the right panel, uncheck `Any Platform`, and enable only `Include Platforms`->`WebGL`.

     * Click `Apply`.

  3. Open `meshlib_unity-wasm/native/emsdk-X.Y.Z/singlethreaded/` or `.../multithreaded/`.

     The `emsdk-X.Y.Z` version must match your Unity version. Consult [this table](https://docs.unity3d.com/6000.7/Documentation/Manual/webgl-native-plugins-with-emscripten.html) for which Unity version corresponds to which EMSDK version.

     The "singlethreaded"/"multithreaded" part must match your Wasm build settings in Unity. If you enabled Wasm multithreading in Unity, use the multithreaded version of the files. If you don't know what you're doing, you probably have a single-threaded build.

     * Select all files there (`.a` files).

     * On the right panel, similarly uncheck `Any Platform`, and enable only `Include Platforms`->`WebGL`.

     * Click `Apply`.

  4. Uncheck the unused libraries:

     * If you used `.../singlethreaded/` libraries, then delete or disable the `.../multithreaded/` ones, or vice versa.

       Similarly, delete or disable all other `emsdk-X.Y.Z` versions, other than the one you're using.

     * To disable them (as an alternative to deleting the files), open the respective directory, select all files there (`.a` files), uncheck `Any Platform` and uncheck all platforms.

## Instructions for .NET (`browser-wasm`, Blazor WebAssembly)

`MeshLib.Wasm_vA.B.C.D.nupkg` contains the static libraries, the assembly `lib/netstandard2.0/MRDotNet2Wasm.dll` and `build/` linking the libraries. It is not published on nuget.org, install it from a local package source: rename the downloaded file to `MeshLib.Wasm.A.B.C.D.nupkg` and put it into the directory of the source.

  1. Install the workload: `dotnet workload install wasm-tools` (or e.g. `wasm-tools-net10` if the target framework is older than the SDK). Without it the package stops the build with an error.

  2. Add `<PackageReference Include="MeshLib.Wasm" Version="A.B.C.D" />` to the project instead of `MeshLib`. Nothing else is needed: the package has the managed assembly `MRDotNet2Wasm.dll` with the same API (except for STEP, TIFF and PDF files), and the libraries are linked into `dotnet.native.wasm`.

     A project built both for `browser-wasm` and for other platforms needs a condition on each of the two references, because the assemblies of the two packages define the same types.

The libraries are built by Emscripten 3.1.38, which is right for .NET 8, 9 and 10 (Emscripten 3.1.34 and 3.1.56). The ones without threads are linked, or the ones with threads if `WasmEnableThreads` is `true`. Only the single-threaded build with .NET 9 and 10 is tested; `test_nuget/WasmTestProj` is the project of that test.
