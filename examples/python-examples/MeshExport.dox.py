from meshlib import mrmeshnumpy, mrmeshpy

# create some mesh
mesh = mrmeshpy.makeCube()

# all point coordinates, as a float array of shape (number of points, 3)
points = mrmeshnumpy.getNumpyVerts(mesh)

# vertices of all triangles, as an integer array of shape (number of triangles, 3) with indices into the points array;
# rows of deleted triangles are zeros, call mesh.pack() before getting points and triangles to avoid them
triangles = mrmeshnumpy.getNumpyFaces(mesh.topology)

# TODO: export in your format
print(f"{len(points)} vertices, {len(triangles)} triangles")
