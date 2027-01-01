import meshlib.AffineXf3f;
import meshlib.ICP;
import meshlib.ICPProperties;
import meshlib.Mesh;
import meshlib.MeshOrPoints;

// The class isn't public because of the `.dox.java` file name, the launcher doesn't mind.
class MeshICP
{
    public static void main(String[] args)
    {
        // Load meshes. An error is thrown as `UnexpectedResultException`.
        Mesh meshFloating = meshlib.meshload.Functions.fromAnySupportedFormat("meshA.stl", null);
        Mesh meshFixed = meshlib.meshload.Functions.fromAnySupportedFormat("meshB.stl", null);

        // Prepare ICP parameters
        float diagonal = meshFixed.getBoundingBox().diagonal();
        float icpSamplingVoxelSize = diagonal * 0.01f; // To sample points from object
        ICPProperties icpParams = new ICPProperties();
        icpParams.setDistThresholdSq((diagonal * 0.1f) * (diagonal * 0.1f)); // Use points pairs with maximum distance specified
        icpParams.setExitVal(diagonal * 0.003f); // Stop when distance reached
        // Do not ignore the pairs within this distance, even if most of the pairs are much closer;
        // if the meshes differ a lot in size, use the diagonal of the smaller one here
        icpParams.setFarDistMin(diagonal * 0.05f);

        // Calculate approximate transformation
        ICP icp = new ICP(
            new MeshOrPoints(meshFloating),
            new MeshOrPoints(meshFixed),
            new AffineXf3f(), new AffineXf3f(),
            icpSamplingVoxelSize);
        icp.setParams(icpParams);
        icp.calculateTransformation();

        // Continue from the found position for final refinement, now ignoring all relatively far pairs
        icpParams.setFarDistMin(0);
        icpParams.setExitVal(0); // Do not stop early
        icp.setParams(icpParams);
        AffineXf3f xf = icp.calculateTransformation();

        // Transform floating mesh
        meshFloating.transform(xf, null);

        // Output information string
        String info = icp.getStatusInfo().toString();
        System.err.println(info);

        // Save result
        meshlib.meshsave.Functions.toAnySupportedFormat(meshFloating, "meshA_icp.stl", null);
    }
}
