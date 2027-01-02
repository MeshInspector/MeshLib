#include <MRMesh/MRMultiwayICP.h>

int main( int argc, char* argv[] )
{
    MR::ICPObjects objects;

//! [0]        
    MR::MultiwayICP icp( objects, {
        // set sampling voxel size
        .samplingVoxelSize = 1e-3f,
    } );

    // first, calculate approximate transformations;
    // do not ignore the pairs within this distance, even if most of the pairs are much closer,
    // e.g. 5% of the bounding box diagonal of the smallest object
    MR::ICPProperties params;
    params.farDistMin = 5e-3f;
    icp.setParams( params );

    // gather statistics
    icp.updateAllPointPairs();

    (void)icp.calculateTransformations();

    // continue from the found positions for final refinement, now ignoring all relatively far pairs
    params.farDistMin = 0;
    icp.setParams( params );
    auto xfs = icp.calculateTransformations();

    for ( auto i = MR::ObjId( 0 ); i < objects.size(); ++i )
        objects[i].xf = xfs[i];
//! [0]        

    return EXIT_SUCCESS;
}