# How to use MeshLib .NET bindings in Wasm?

MeshLib has a separate binary distribution for Wasm. The MeshLib NuGet package does not support Wasm. (In particular, because at the time of writing Nuget-for-Unity [doesn't support targeting Wasm](https://github.com/GlitchEnzo/NuGetForUnity/pull/756).)

Instead we provide a separate archive named `meshlib_vA.B.C.D_dotnet-wasm.zip`. Get it from the [Releases page](https://github.com/MeshInspector/MeshLib/releases).

The same files are also there as a NuGet package `MeshLib.Wasm_vA.B.C.D.nupkg` (package id `MeshLib.Wasm`), see [below](#the-nuget-package).

## Instructions for Unity

### Disable the regular version of MeshLib in Wasm

If you also have installed MeshLib in Nuget-for-Unity (which is a good idea to be able to use MeshLib outside of Wasm, i.e. in the Unity editor and when targeting other platforms), then you must ensure it is not used for Wasm. To do that:

  1. In the `Project` tab (at the bottom of the screen by default), go to `Assets/Packages/MeshLib.A.B.C.D/lib/netstandard2.0/`

  2. Click on `MRDotNet2.dll` (extension not shown by default, it will have the "puzzle piece" icon).

     * On the right panel, enable `Exclude Platforms`->`WebGL`.

     * Click `Apply`.

### Add the Wasm version

  1. Unzip `meshlib_vA.B.C.D_dotnet-wasm.zip` and drag the contents into `Assets` in unity. They can be placed anywhere, but avoid putting them into `Packages/`, as Nuget-for-Unity can delete some files from there.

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

## The NuGet package

`MeshLib.Wasm_vA.B.C.D.nupkg` contains `lib/netstandard2.0/MRDotNet2Static.dll` and the same `native/emsdk-X.Y.Z/...` directories as the archive. It is not published on nuget.org, install it from a local package source:

  1. Rename the downloaded file to `MeshLib.Wasm.A.B.C.D.nupkg` and put it into the directory of a local package source of Nuget-for-Unity (`NuGet.config`).

  2. Install `MeshLib.Wasm` in Nuget-for-Unity. It appears in `Assets/Packages/MeshLib.Wasm.A.B.C.D/`.

  3. Follow the instructions above from step 2 of "Add the Wasm version": Nuget-for-Unity does not select the platform of the files of this package, so `MRDotNet2Static.dll` and one directory of `.a` files must be enabled for `WebGL` only, and the other `.a` files disabled.

The package is for Unity only. A .NET project targeting `browser-wasm` (e.g. Blazor) can't link these libraries: they are built with the JavaScript-based `setjmp`/`longjmp`, and the .NET `wasm-tools` toolchain uses the WebAssembly-based one.
