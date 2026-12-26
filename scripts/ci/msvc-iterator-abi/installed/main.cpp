#include <MRMesh/MRCube.h>
#include <MRMesh/MRMesh.h>
#include <cmath>
#include <iostream>

int main()
{
    auto cube = MR::makeCube();
    // Modify the vertices returned by MRMesh in the consumer before calling volume().
    if ( cube.points.size() != 8 )
    {
        std::cerr << "Expected 8 vertices, got " << cube.points.size() << '\n';
        return 1;
    }
    for ( auto& point : cube.points )
    {
        if ( point.lengthSq() != 0.75f )
        {
            std::cerr << "Unexpected vertex in the unit cube\n";
            return 1;
        }
        point *= 2.0f;
    }
    const double volume = cube.volume();
    if ( !( std::abs( volume - 8.0 ) < 1e-6 ) )
    {
        std::cerr << "Expected scaled volume 8, got " << volume << '\n';
        return 1;
    }
}
