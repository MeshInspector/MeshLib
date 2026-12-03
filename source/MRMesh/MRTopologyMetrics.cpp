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
#include <algorithm>
#include <atomic>
#include <bit>

namespace MR
{

MeshPartBoundaryMetrics computeBoundaryMetrics( const MeshTopology& topology, const FaceBitSet* region )
{
    MR_TIMER;
    MeshPartBoundaryMetrics res;

    // left boundary edges: region face on the left, not-region face or hole on the right
    EdgeBitSet leftBd;
    if ( region )
        leftBd = findAllLeftBdEdges( topology, region );
    else
    {
        leftBd.resize( topology.edgeSize() );
        BitSetParallelForAll( leftBd, [&]( EdgeId e )
        {
            if ( topology.left( e ) && !topology.right( e ) )
                leftBd.set( e );
        } );
    }
    res.numBdEdges = int( leftBd.count() );
    if ( res.numBdEdges == 0 )
        return res;

    // the number of fans around a vertex is the number of left boundary edges originating in it;
    // each boundary vertex is counted by its smallest left boundary edge
    tbb::enumerable_thread_specific<std::vector<VertId>> nonManifoldVerts;
    BitSetParallelFor( leftBd, nonManifoldVerts, [&]( EdgeId e, std::vector<VertId>& vs )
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
            vs.push_back( topology.org( e ) );
    } );
    for ( const auto& vs : nonManifoldVerts )
        res.nonManifoldVerts.insert( res.nonManifoldVerts.end(), vs.begin(), vs.end() );
    std::sort( res.nonManifoldVerts.begin(), res.nonManifoldVerts.end() );

    // the loops pass from one fan of region faces to the next one in every vertex, like the holes of whole mesh
    auto nextBd = [&]( EdgeId e ) { return topology.nextLeftBd( e, region, Turn::Rightmost ); };

    // each loop is counted by the block containing its smallest edge, like in MeshTopology::findNumHoles
    std::atomic<int> numHoles{ 0 };
    const int endBlock = int( ( leftBd.size() + leftBd.bits_per_block - 1 ) / leftBd.bits_per_block );
    tbb::parallel_for( tbb::blocked_range<int>( 0, endBlock ), [&]( const tbb::blocked_range<int>& range )
    {
        int myHoles = 0;
        const EdgeId eBeg{ range.begin() * leftBd.bits_per_block };
        const EdgeId eEnd{ range.end() < endBlock ? range.end() * leftBd.bits_per_block : leftBd.size() };
        // visit only set bits of our blocks, each block word is reread since the bits of traced loops are reset
        for ( int block = range.begin(); block < range.end(); ++block )
        {
            for ( auto word = leftBd.bits()[block]; word; word = leftBd.bits()[block] )
            {
                const EdgeId e( block * leftBd.bits_per_block + std::countr_zero( word ) );
                leftBd.reset( e );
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
        }
        numHoles.fetch_add( myHoles, std::memory_order_relaxed );
    } );
    res.numHoles = numHoles;
    return res;
}

int computeNumComponents( const MeshPart& meshPart, const MeshPartBoundaryMetrics& bd, int* outNumEdgeComponents )
{
    MR_TIMER;
    const auto& topology = meshPart.mesh.topology;
    const FaceBitSet& region = topology.getFaceIds( meshPart.region );
    auto uf = MeshComponents::getUnionFindStructureFacesPerEdge( topology, meshPart.region );
    auto countRoots = [&]
    {
        std::atomic<int> res{ 0 };
        tbb::parallel_for( tbb::blocked_range<FaceId>( 0_f, FaceId( uf.size() ) ), [&]( const tbb::blocked_range<FaceId>& range )
        {
            int myRoots = 0;
            for ( auto f = range.begin(); f < range.end(); ++f )
                if ( region.test( f ) && f == uf.findUpdateRange( f, range.begin(), range.end() ) )
                    ++myRoots;
            res.fetch_add( myRoots, std::memory_order_relaxed );
        } );
        return int( res );
    };

    if ( outNumEdgeComponents || bd.nonManifoldVerts.empty() )
    {
        const int numEdgeComps = countRoots();
        if ( outNumEdgeComponents )
            *outNumEdgeComponents = numEdgeComps;
        if ( bd.nonManifoldVerts.empty() )
            return numEdgeComps;
    }

    // unite the fans of region faces around each vertex
    for ( VertId v : bd.nonManifoldVerts )
    {
        FaceId f0;
        for ( EdgeId e : orgRing( topology, v ) )
        {
            const auto f = topology.left( e );
            if ( !contains( region, f ) )
                continue;
            if ( f0 )
                uf.uniteUnbalanced( f0, f );
            else
                f0 = f;
        }
    }
    return countRoots();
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
    res.numNonManifoldVerts = int( bd.nonManifoldVerts.size() );
    res.numHoles = bd.numHoles;
    // each triangle has 3 edges, inner edges are shared by two region triangles
    res.numUndirectedEdges = ( 3 * res.numFaces + res.numBdEdges ) / 2;
    res.numVerts = wholeMesh ? topology.numValidVerts() : int( getIncidentVerts( topology, *meshPart.region ).count() );
    res.numComponents = computeNumComponents( meshPart, bd );
    res.eulerCharacteristic = res.numVerts - res.numUndirectedEdges + res.numFaces;
    assert( ( res.eulerCharacteristic + res.numHoles ) % 2 == 0 );
    res.numHandles = computeNumHandles( res.numComponents, res.eulerCharacteristic, res.numHoles );
    assert( res.numHandles >= 0 );
    return res;
}

} // namespace MR
