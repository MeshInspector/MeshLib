#ifdef STL_FIRST
#include <vector>
#endif

#include <MRMesh/MRMeshFwd.h>

#ifndef STL_FIRST
#include <vector>
#endif

static_assert( MR_USE_DEFAULT_MSVC_ITERATOR_DEBUG_LEVEL == 1 );
#ifndef MR_TEST_EXPECT_MISMATCH
static_assert( _ITERATOR_DEBUG_LEVEL == EXPECTED_LEVEL );
static_assert( MR_ITERATOR_DEBUG_LEVEL == EXPECTED_LEVEL );
#endif
