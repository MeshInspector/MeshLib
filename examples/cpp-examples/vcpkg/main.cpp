#include <MRMesh/MRCube.h>
#include <MRMesh/MRMesh.h>

#include <cmath>
#include <iostream>

// MeshLib's headers come first above, so they select the level
#if defined _DEBUG && _ITERATOR_DEBUG_LEVEL != 2
#error MeshLib must keep the default _ITERATOR_DEBUG_LEVEL of the triplet
#endif

int main()
{
    const MR::Mesh cube = MR::makeCube();

    // containers cross the library boundary in both directions; their layout depends on _ITERATOR_DEBUG_LEVEL
    const MR::Triangulation tris = cube.topology.getTriangulation();
    const MR::Mesh mesh = MR::Mesh::fromTriangles( cube.points, tris );

    const int verts = mesh.topology.numValidVerts();
    const int faces = mesh.topology.numValidFaces();
    const double volume = mesh.volume();
    std::cout << "verts=" << verts << " faces=" << faces << " volume=" << volume << std::endl;
    if ( tris.size() != 12 || verts != 8 || faces != 12 || std::abs( volume - 1 ) > 1e-6 )
    {
        std::cerr << "unexpected cube" << std::endl;
        return 1;
    }
    return 0;
}
