using System;
using System.IO;

internal static class Program
{
    private static int Main()
    {
        int errors = 0;

        MR.Mesh sphere = MR.makeUVSphere(1.0f, 64, 64);
        double volume = sphere.volume();
        Console.WriteLine("sphere volume: {0}", volume);
        if (Math.Abs(volume - 4.18) > 0.01)
        {
            Console.Error.WriteLine("expected the volume about 4.18");
            ++errors;
        }

#pragma warning disable CS0618
        Console.WriteLine("CUDA available: {0}", MR.Cuda.isCudaAvailable());
#pragma warning restore CS0618

        // file formats are registered by static objects of the libraries
        MR.MeshSave.toAnySupportedFormat(sphere, "/tmp/sphere.ctm");
        MR.Mesh loaded = MR.MeshLoad.fromAnySupportedFormat("/tmp/sphere.ctm");
        int faces = (int)loaded.topology.getValidFaces().count();
        Console.WriteLine("{0} faces after saving and loading", faces);
        if (faces != (int)sphere.topology.getValidFaces().count())
        {
            Console.Error.WriteLine("expected the same number of faces");
            ++errors;
        }

        // libjpeg-turbo reports this error by longjmp()
        File.WriteAllBytes("/tmp/bad.jpg", new byte[] { 0x12, 0x34, 0x56, 0x78, 0x9a, 0xbc, 0xde, 0xf0, 1, 2, 3, 4, 5, 6, 7, 8 });
        for (int i = 0; i < 2; ++i)
        {
            try
            {
                MR.ImageLoad.fromAnySupportedFormat("/tmp/bad.jpg");
                Console.Error.WriteLine("expected an error loading a bad JPEG file");
                ++errors;
            }
            catch (Exception e)
            {
                Console.WriteLine("bad JPEG file: {0}", e.Message);
            }
        }

        // structures passed and returned by value
        MR.Mesh cube = MR.makeCube(MR.Vector3f.diagonal(1), MR.Vector3f.diagonal(-0.5f));
        cube.transform(MR.AffineXf3f.translation(new MR.Vector3f(1, 2, 3)));
        MR.Box3f box = cube.computeBoundingBox();
        Console.WriteLine("cube box: {0} {1} {2} - {3} {4} {5}", box.min.x, box.min.y, box.min.z, box.max.x, box.max.y, box.max.z);
        if (box.min.x != 0.5f || box.min.y != 1.5f || box.min.z != 2.5f || box.max.x != 1.5f || box.max.y != 2.5f || box.max.z != 3.5f)
        {
            Console.Error.WriteLine("expected the box 0.5 1.5 2.5 - 1.5 2.5 3.5");
            ++errors;
        }

        return errors;
    }
}
