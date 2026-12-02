#pragma once

#include "MRMeshFwd.h"

namespace MR
{

/// topological characteristics of a mesh part, where all not-region faces are considered missing
struct MeshPartTopologyMetrics
{
    int numFaces = 0;           ///< the number of region faces
    int numUndirectedEdges = 0; ///< the number of undirected edges having a region face at least on one side
    int numBdEdges = 0;         ///< the number of undirected edges having a region face exactly on one side
    int numVerts = 0;           ///< the number of vertices incident to region faces
    int numVertFans = 0;        ///< sum over all vertices of the number of separate fans of region faces around the vertex
    int numNonManifoldVerts = 0;///< the number of vertices having more than one fan of region faces around
    int numHoles = 0;           ///< the number of boundary loops of the region (each non-manifold vertex is considered split in fans)
    int numComponents = 0;      ///< the number of connected (via edges) components of the region
    int eulerCharacteristic = 0;///< numVertFans - numUndirectedEdges + numFaces
    int numHandles = 0;         ///< the total genus of all components: numComponents - ( eulerCharacteristic + numHoles ) / 2
};

/// computes topological characteristics of given mesh part, where all not-region faces are considered missing;
/// unlike ObjectMeshHolder::numHandles(), each vertex is counted as many times as it has separate fans of region faces around;
/// if meshPart.region is null, then every valid vertex is assumed to have an incident face
[[nodiscard]] MRMESH_API MeshPartTopologyMetrics computeTopologyMetrics( const MeshPart& meshPart );

} // namespace MR
