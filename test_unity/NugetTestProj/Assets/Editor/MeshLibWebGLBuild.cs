using System;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.Build.Reporting;
using UnityEditor.SceneManagement;
using UnityEngine;

// Builds the project for WebGL with the MeshLib.Wasm nuget package, in two editor runs (-executeMethod):
// ConfigurePlugins does what docs/using_dotnet_wasm_bindings.md tells to do in the editor by hand, then Build makes the player.
public static class MeshLibWebGLBuild
{
    // the libraries of the Emscripten version and of the threading mode of the WebGL player of this Unity version
    const string NativeDir = "/native/emsdk-3.1.38/singlethreaded/";

    static void Fail(string message)
    {
        Debug.LogError("MeshLibWebGLBuild: " + message);
        EditorApplication.Exit(1);
    }

    static PluginImporter GetImporter(string path)
    {
        var importer = AssetImporter.GetAtPath(path) as PluginImporter;
        if (importer == null)
            throw new Exception(path + " is not imported as a plugin");
        return importer;
    }

    static void SetOnlyWebGL(string path, bool webGL)
    {
        var importer = GetImporter(path);
        importer.SetCompatibleWithAnyPlatform(false);
        importer.SetCompatibleWithEditor(false);
        importer.SetCompatibleWithPlatform(BuildTarget.WebGL, webGL);
        importer.SaveAndReimport();
    }

    public static void ConfigurePlugins()
    {
        try
        {
            AssetDatabase.Refresh();
            var packages = "Assets/Packages";
            var wasmDir = Directory.GetDirectories(packages, "MeshLib.Wasm.*").Select(d => d.Replace('\\', '/')).SingleOrDefault();
            var desktopDir = Directory.GetDirectories(packages, "MeshLib.*").Select(d => d.Replace('\\', '/')).SingleOrDefault(d => !d.Contains("MeshLib.Wasm."));
            if (wasmDir == null || desktopDir == null)
                throw new Exception("MeshLib and MeshLib.Wasm packages are expected in " + packages);

            // the assembly of the desktop package is for everything but WebGL
            var desktopDll = GetImporter(desktopDir + "/lib/netstandard2.0/MRDotNet2.dll");
            desktopDll.SetCompatibleWithAnyPlatform(true);
            desktopDll.SetExcludeFromAnyPlatform(BuildTarget.WebGL, true);
            desktopDll.SaveAndReimport();

            SetOnlyWebGL(wasmDir + "/unity/MRDotNet2Static.dll", true);
            // the assembly for .NET
            SetOnlyWebGL(wasmDir + "/lib/netstandard2.0/MRDotNet2Wasm.dll", false);

            int enabled = 0, disabled = 0;
            foreach (var file in Directory.GetFiles(wasmDir + "/native", "*.a", SearchOption.AllDirectories))
            {
                var path = file.Replace('\\', '/');
                bool use = path.Contains(NativeDir);
                SetOnlyWebGL(path, use);
                if (use)
                    ++enabled;
                else
                    ++disabled;
            }
            if (enabled == 0 || disabled == 0)
                throw new Exception("no libraries in " + wasmDir + NativeDir + ", or no other ones");
            Debug.Log("MeshLibWebGLBuild: " + enabled + " libraries enabled for WebGL, " + disabled + " disabled");

            // the package manager must not have changed the settings back on reimport
            if (!GetImporter(wasmDir + "/unity/MRDotNet2Static.dll").GetCompatibleWithPlatform(BuildTarget.WebGL)
                || GetImporter(wasmDir + "/lib/netstandard2.0/MRDotNet2Wasm.dll").GetCompatibleWithPlatform(BuildTarget.WebGL)
                || GetImporter(wasmDir + "/lib/netstandard2.0/MRDotNet2Wasm.dll").GetCompatibleWithEditor()
                || GetImporter(desktopDir + "/lib/netstandard2.0/MRDotNet2.dll").GetCompatibleWithPlatform(BuildTarget.WebGL))
                throw new Exception("the plugin settings were not kept");
            AssetDatabase.SaveAssets();
        }
        catch (Exception e)
        {
            Fail(e.ToString());
        }
    }

    public static void Build()
    {
        try
        {
            // no need to compress in a test
            PlayerSettings.WebGL.compressionFormat = WebGLCompressionFormat.Disabled;
            // an empty scene; MeshLib is called from MeshLibWebGLSmoke
            const string scenePath = "Assets/MeshLibWebGLScene.unity";
            var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
            if (!EditorSceneManager.SaveScene(scene, scenePath))
                throw new Exception("cannot save " + scenePath);
            var options = new BuildPlayerOptions
            {
                scenes = new[] { scenePath },
                locationPathName = "Builds/WebGL",
                target = BuildTarget.WebGL,
                targetGroup = BuildTargetGroup.WebGL,
                options = BuildOptions.None,
            };
            BuildSummary summary = BuildPipeline.BuildPlayer(options).summary;
            Debug.Log("MeshLibWebGLBuild: " + summary.result + ", " + summary.totalErrors + " errors, " + summary.totalSize + " bytes");
            if (summary.result != BuildResult.Succeeded)
                Fail("the build has not succeeded");
        }
        catch (Exception e)
        {
            Fail(e.ToString());
        }
    }
}
