#ifdef STL_FIRST
#include <vector>
#endif

#include <MRMesh/MRCube.h>
#include <MRMesh/MRMesh.h>
#include <cmath>

static_assert( _ITERATOR_DEBUG_LEVEL == EXPECTED_LEVEL );

int main()
{
    // pass containers across the DLL boundary in both directions
    auto cube = MR::makeCube();
    for ( auto& point : cube.points )
        point *= 2.0f;
    return std::abs( cube.volume() - 8 ) < 1e-6 ? 0 : 1;
}
