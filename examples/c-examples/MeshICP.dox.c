#include <MRCMesh/MRICP.h>
#include <MRCMesh/MRMesh.h>
#include <MRCMesh/MRMeshLoad.h>
#include <MRCMesh/MRMeshOrPoints.h>
#include <MRCMesh/MRMeshSave.h>
#include <MRCMesh/MRString.h>
#include <MRCMisc/expected_MR_Mesh_std_string.h>
#include <MRCMisc/expected_void_std_string.h>
#include <MRCMisc/std_string.h>

#include <stdio.h>
#include <stdlib.h>

int main( void )
{
    int rc = EXIT_FAILURE;

    // Load meshes:

    // First mesh, which will be moved.
    MR_expected_MR_Mesh_std_string* meshFloatingEx = MR_MeshLoad_fromAnySupportedFormat( "meshA.stl", NULL, NULL );
    MR_Mesh* meshFloating = MR_expected_MR_Mesh_std_string_value_mut( meshFloatingEx );
    if ( !meshFloating )
    {
        fprintf( stderr, "Failed to load mesh A: %s\n", MR_std_string_data( MR_expected_MR_Mesh_std_string_error( meshFloatingEx ) ) );
        goto fail_mesh_loading_a;
    }

    // Second mesh, static.
    MR_expected_MR_Mesh_std_string* meshReferenceEx = MR_MeshLoad_fromAnySupportedFormat( "meshB.stl", NULL, NULL );
    MR_Mesh* meshReference = MR_expected_MR_Mesh_std_string_value_mut( meshReferenceEx );
    if ( !meshReference )
    {
        fprintf( stderr, "Failed to load mesh B: %s\n", MR_std_string_data( MR_expected_MR_Mesh_std_string_error( meshReferenceEx ) ) );
        goto fail_mesh_loading_b;
    }

    // Prepare ICP parameters
    MR_Box3f bbox = MR_Mesh_computeBoundingBox( meshReference, NULL );
    float diagonal = MR_Box3f_diagonal( &bbox );
    float icpSamplingVoxelSize = diagonal * 0.01f; // To sample points from object
    MR_ICPProperties* icpParams = MR_ICPProperties_DefaultConstruct();
    MR_ICPProperties_Set_distThresholdSq( icpParams, diagonal * diagonal * 0.01f ); // Use points pairs with maximum distance specified
    MR_ICPProperties_Set_exitVal( icpParams, diagonal * 0.003f ); // Stop when distance reached
    // Do not ignore the pairs within this distance, even if most of the pairs are much closer;
    // if the meshes differ a lot in size, use the diagonal of the smaller one here
    MR_ICPProperties_Set_farDistMin( icpParams, diagonal * 0.05f );

    // Calculate approximate transformation
    MR_MeshOrPoints* fltMop = MR_MeshOrPoints_Construct_MR_Mesh( meshFloating );
    MR_MeshOrPoints* refMop = MR_MeshOrPoints_Construct_MR_Mesh( meshReference );
    MR_MeshOrPointsXf* flt = MR_MeshOrPointsXf_ConstructFrom( fltMop, MR_AffineXf3f_DefaultConstruct() );
    MR_MeshOrPointsXf* ref = MR_MeshOrPointsXf_ConstructFrom( refMop, MR_AffineXf3f_DefaultConstruct() );
    MR_MeshOrPoints_Destroy( fltMop );
    MR_MeshOrPoints_Destroy( refMop );

    MR_ICP* icp = MR_ICP_Construct( flt, ref, icpSamplingVoxelSize );
    MR_ICP_setParams( icp, icpParams );
    MR_ICP_calculateTransformation( icp );

    // Continue from the found position for final refinement, now ignoring all relatively far pairs
    MR_ICPProperties_Set_farDistMin( icpParams, 0 );
    MR_ICPProperties_Set_exitVal( icpParams, 0 ); // Do not stop early
    MR_ICP_setParams( icp, icpParams );
    MR_ICPProperties_Destroy( icpParams );
    MR_AffineXf3f xf = MR_ICP_calculateTransformation( icp );

    // Transform floating mesh
    MR_Mesh_transform( meshFloating, &xf, NULL );

    // Output information string
    MR_std_string* info = MR_ICP_getStatusInfo( icp );
    fprintf( stderr, "%s\n", MR_std_string_data( info ) );
    MR_std_string_Destroy( info );

    MR_ICP_Destroy( icp );
    MR_MeshOrPointsXf_Destroy( flt );
    MR_MeshOrPointsXf_Destroy( ref );

    // Save result
    MR_expected_void_std_string* saveEx = MR_MeshSave_toAnySupportedFormat( meshFloating, "meshA_icp.stl", NULL, NULL);
    if ( MR_expected_void_std_string_error( saveEx ) )
    {
        fprintf( stderr, "Failed to save mesh: %s\n", MR_std_string_data( MR_expected_void_std_string_error( saveEx ) ) );
        goto fail_save;
    }

    rc = EXIT_SUCCESS;

fail_save:
    MR_expected_void_std_string_Destroy( saveEx );
fail_mesh_loading_b:
    MR_expected_MR_Mesh_std_string_Destroy( meshReferenceEx );
fail_mesh_loading_a:
    MR_expected_MR_Mesh_std_string_Destroy( meshFloatingEx );
    return rc;
}
