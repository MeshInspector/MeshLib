public static class ContourTriangulationExample
{
    public static void Main(string[] args)
    {
        // load image as distance map
        var image = MR.ImageLoad.fromAnySupportedFormat("logo.jpg");
        // zero threshold keeps black pixels valid, otherwise the iso-lines would be open near them, and only closed contours can be triangulated
        var dm = MR.convertImageToDistanceMap(image, 0.0f);

        var pl2 = MR.distanceMapTo2DIsoPolyline(dm, 210.0f);
        var triangulationRes = MR.PlanarTriangulation.triangulateContours(pl2.contours());

        MR.MeshSave.toAnySupportedFormat(triangulationRes, "LogoMesh.ctm");
    }
}
