#include "MRMesh/MRParallelFor.h"

#include <emscripten/bind.h>

EMSCRIPTEN_BINDINGS( meshlib_parallel_for )
{
    emscripten::function( "startTbbWorkers", &MR::startTbbWorkers );
}
