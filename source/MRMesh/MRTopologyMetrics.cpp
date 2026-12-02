#include "MRTopologyMetrics.h"
#include "MRMesh.h"
#include "MRMeshComponents.h"
#include "MRRegionBoundary.h"
#include "MRBitSet.h"
#include "MRTimer.h"

namespace MR
{

MeshPartTopologyMetrics computeTopologyMetrics( const MeshPart& meshPart )
{
    MR_TIMER;
    const auto& topology = meshPart.mesh.topology;
    const FaceBitSet& region = topology.getFaceIds( meshPart.region );
    const bool wholeMesh = !meshPart.region;
    MeshPartTopologyMetrics res;
    res.numFaces = wholeMesh ? topology.numValidFaces() : int( region.count() );
    if ( res.numFaces == 0 )
        return res;

    // left boundary edges: region face on the left, not-region face or hole on the right
    EdgeBitSet leftBd = findAllLeftBdEdges( topology, &region );
    res.numBdEdges = int( leftBd.count() );
    // each triangle has 3 edges, inner edges are shared by two region triangles
    res.numUndirectedEdges = ( 3 * res.numFaces + res.numBdEdges ) / 2;

    res.numVerts = wholeMesh ? topology.numValidVerts() : int( getIncidentVerts( topology, region ).count() );

    // the number of fans around a vertex is the number of left boundary edges originating in it, or 1 if there are none
    VertBitSet bdVerts( topology.vertSize() ), nonManifoldVerts( topology.vertSize() );
    for ( EdgeId e : leftBd )
    {
        const auto v = topology.org( e );
        if ( bdVerts.test_set( v ) )
            nonManifoldVerts.set( v );
    }
    res.numVertFans = res.numVerts - int( bdVerts.count() ) + res.numBdEdges;
    res.numNonManifoldVerts = int( nonManifoldVerts.count() );

    // count boundary loops, continuing each loop inside the same fan of region faces in every vertex
    for ( EdgeId e0 : leftBd )
    {
        ++res.numHoles;
        EdgeId e = e0;
        do
        {
            leftBd.reset( e );
            // rotate clockwise around the destination of e from e.sym() till leaving the region
            e = e.sym();
            do
                e = topology.prev( e );
            while ( contains( region, topology.right( e ) ) );
            assert( contains( region, topology.left( e ) ) );
        } while ( e != e0 );
    }

    res.numComponents = int( MeshComponents::getNumComponents( meshPart, MeshComponents::PerEdge ) );
    res.eulerCharacteristic = res.numVertFans - res.numUndirectedEdges + res.numFaces;
    assert( ( res.eulerCharacteristic + res.numHoles ) % 2 == 0 );
    res.numHandles = res.numComponents - ( res.eulerCharacteristic + res.numHoles ) / 2;
    assert( res.numHandles >= 0 );
    return res;
}

} // namespace MR
