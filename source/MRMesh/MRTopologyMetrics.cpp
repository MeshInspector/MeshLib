#include "MRTopologyMetrics.h"
#include "MRMesh.h"
#include "MRMeshComponents.h"
#include "MRRegionBoundary.h"
#include "MRRingIterator.h"
#include "MRBitSet.h"
#include "MRBitSetParallelFor.h"
#include "MRTimer.h"
#include <tbb/enumerable_thread_specific.h>
#include <tbb/parallel_for.h>
#include <atomic>

namespace MR
{

MeshPartBoundaryMetrics computeBoundaryMetrics( const MeshTopology& topology, const FaceBitSet* region )
{
    MR_TIMER;
    const FaceBitSet& faces = topology.getFaceIds( region );
    MeshPartBoundaryMetrics res;

    // left boundary edges: region face on the left, not-region face or hole on the right
    EdgeBitSet leftBd = findAllLeftBdEdges( topology, &faces );
    res.numBdEdges = int( leftBd.count() );
    if ( res.numBdEdges == 0 )
        return res;

    // the number of fans around a vertex is the number of left boundary edges originating in it;
    // each boundary vertex is counted by its smallest left boundary edge
    tbb::enumerable_thread_specific<int> nonManifoldVerts( 0 );
    BitSetParallelFor( leftBd, nonManifoldVerts, [&]( EdgeId e, int& n )
    {
        int fans = 0;
        for ( EdgeId ei : orgRing( topology, e ) )
        {
            if ( !leftBd.test( ei ) )
                continue;
            if ( ei < e )
                return;
            ++fans;
        }
        if ( fans > 1 )
            ++n;
    } );
    for ( int n : nonManifoldVerts )
        res.numNonManifoldVerts += n;

    // the loops pass from one fan of region faces to the next one in every vertex, like the holes of whole mesh
    auto nextBd = [&]( EdgeId e ) { return topology.nextLeftBd( e, &faces, Turn::Rightmost ); };

    // each loop is counted by the block containing its smallest edge, like in MeshTopology::findNumHoles
    std::atomic<int> numHoles{ 0 };
    const int endBlock = int( ( leftBd.size() + leftBd.bits_per_block - 1 ) / leftBd.bits_per_block );
    tbb::parallel_for( tbb::blocked_range<int>( 0, endBlock ), [&]( const tbb::blocked_range<int>& range )
    {
        int myHoles = 0;
        const EdgeId eBeg{ range.begin() * leftBd.bits_per_block };
        const EdgeId eEnd{ range.end() < endBlock ? range.end() * leftBd.bits_per_block : leftBd.size() };
        for ( auto e = eBeg; e < eEnd; ++e )
        {
            if ( !leftBd.test( e ) )
                continue;
            EdgeId smallestLoopEdge = e;
            for ( EdgeId ei = nextBd( e ); ei != e; ei = nextBd( ei ) )
            {
                if ( ei > e )
                {
                    // skip this loop when its edge is encountered again, only the bits of our range can be changed
                    if ( ei < eEnd )
                        leftBd.reset( ei );
                }
                else if ( ei < smallestLoopEdge )
                    smallestLoopEdge = ei;
            }
            if ( smallestLoopEdge >= eBeg )
                ++myHoles;
        }
        numHoles.fetch_add( myHoles, std::memory_order_relaxed );
    } );
    res.numHoles = numHoles;
    return res;
}

MeshPartTopologyMetrics computeTopologyMetrics( const MeshPart& meshPart )
{
    MR_TIMER;
    const auto& topology = meshPart.mesh.topology;
    const bool wholeMesh = !meshPart.region;
    MeshPartTopologyMetrics res;
    res.numFaces = wholeMesh ? topology.numValidFaces() : int( topology.getFaceIds( meshPart.region ).count() );
    if ( res.numFaces == 0 )
        return res;

    const auto bd = computeBoundaryMetrics( topology, meshPart.region );
    res.numBdEdges = bd.numBdEdges;
    res.numNonManifoldVerts = bd.numNonManifoldVerts;
    res.numHoles = bd.numHoles;
    // each triangle has 3 edges, inner edges are shared by two region triangles
    res.numUndirectedEdges = ( 3 * res.numFaces + res.numBdEdges ) / 2;
    res.numVerts = wholeMesh ? topology.numValidVerts() : int( getIncidentVerts( topology, *meshPart.region ).count() );
    // components connected via vertices differ from the ones connected via edges only in vertices with several fans of region faces
    res.numComponents = int( MeshComponents::getNumComponents( meshPart,
        bd.numNonManifoldVerts > 0 ? MeshComponents::PerVertex : MeshComponents::PerEdge ) );
    res.eulerCharacteristic = res.numVerts - res.numUndirectedEdges + res.numFaces;
    assert( ( res.eulerCharacteristic + res.numHoles ) % 2 == 0 );
    res.numHandles = computeNumHandles( res.numComponents, res.eulerCharacteristic, res.numHoles );
    assert( res.numHandles >= 0 );
    return res;
}

} // namespace MR
