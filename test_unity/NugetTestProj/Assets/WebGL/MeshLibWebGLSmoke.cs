using UnityEngine;

// Compiled only into the WebGL player (see MeshLibWebGL.asmdef), with the MeshLib.Wasm nuget package:
// makes the player build link the static libraries of MeshLib.
public static class MeshLibWebGLSmoke
{
    [RuntimeInitializeOnLoadMethod]
    static void Run()
    {
        MR.Mesh sphere = MR.makeSphere(new MR.SphereParams(0.5f, 30000));
        Debug.Log($"makeSphere: {sphere.topology.getValidFaces().count()} valid faces");

        var settings = new MR.DecimateSettings();
        settings.maxError = 1e-3f;
        var result = MR.decimateMesh(sphere, settings);
        Debug.Log($"decimateMesh: facesDeleted={result.facesDeleted} vertsDeleted={result.vertsDeleted}");

        // structures passed and returned by value
        sphere.transform(MR.AffineXf3f.translation(new MR.Vector3f(1, 2, 3)));
        MR.Box3f box = sphere.computeBoundingBox();
        Debug.Log($"box: {box.min.x} {box.min.y} {box.min.z} - {box.max.x} {box.max.y} {box.max.z}");
    }
}
