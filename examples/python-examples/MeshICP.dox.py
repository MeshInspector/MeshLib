import meshlib.mrmeshpy as mrmeshpy

# Load meshes
meshFloating = mrmeshpy.loadMesh("meshA.stl")
meshFixed = mrmeshpy.loadMesh("meshB.stl")

# Prepare ICP parameters
diagonal = meshFixed.getBoundingBox().diagonal()
icp_sampling_voxel_size = diagonal * 0.01  # To sample points from object
icp_params = mrmeshpy.ICPProperties()
icp_params.distThresholdSq = (diagonal * 0.1) ** 2  # Use points pairs with maximum distance specified
icp_params.exitVal = diagonal * 0.003  # Stop when this distance reached
# Do not ignore the pairs within this distance, even if most of the pairs are much closer;
# if the meshes differ a lot in size, use the diagonal of the smaller one here
icp_params.farDistMin = diagonal * 0.05

# Calculate approximate transformation
icp = mrmeshpy.ICP(meshFloating, meshFixed,
                   mrmeshpy.AffineXf3f(), mrmeshpy.AffineXf3f(),
                   icp_sampling_voxel_size)
icp.setParams(icp_params)
icp.calculateTransformation()

# Continue from the found position for final refinement, now ignoring all relatively far pairs
icp_params.farDistMin = 0
icp_params.exitVal = 0  # Do not stop early
icp.setParams(icp_params)
xf = icp.calculateTransformation()

# Transform floating mesh
meshFloating.transform(xf)

# Output information string
print(icp.getStatusInfo())

# Save result
mrmeshpy.saveMesh(meshFloating, "meshA_icp.stl")
