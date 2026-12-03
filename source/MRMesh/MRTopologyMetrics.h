#pragma once

#include "MRMeshFwd.h"
#include "MRVector.h"

namespace MR
{

/// boundary of a mesh part (or of whole mesh if region is null)
struct MeshPartBoundaryMetrics
{
    int numBdEdges = 0;          ///< the number of undirected edges having a region face exactly on one side
    Vector<VertId> nonManifoldVerts; ///< vertices having more than one fan of region faces around, in increasing order;
                                     ///< valid topology: e.g. several holes or the boundaries of two region parts pass through such vertex
    int numHoles = 0;            ///< the number of boundary loops passing from one fan of region faces to the next one in every vertex (Turn::Rightmost);
                                 ///< for whole mesh it is equal to MeshTopology::findNumHoles()
};

/// computes boundary characteristics of given region (or of whole mesh if region is null), where all not-region faces are considered missing
[[nodiscard]] MRMESH_API MeshPartBoundaryMetrics computeBoundaryMetrics( const MeshTopology& topology, const FaceBitSet* region = nullptr );

/// returns the number of connected components of region faces (or of all faces if region is null), where two faces sharing only a vertex are connected as well;
/// it is equal to MeshComponents::getNumComponents( meshPart, PerVertex ), but faster since only bd.nonManifoldVerts are checked in addition to the components connected via edges
/// \param bd shall be computed by computeBoundaryMetrics for the same mesh part
/// \param outNumEdgeComponents if not null, receives the number of components connected via edges, found on the way
[[nodiscard]] MRMESH_API int computeNumComponents( const MeshPart& meshPart, const MeshPartBoundaryMetrics& bd, int* outNumEdgeComponents = nullptr );

/// returns the total genus of all components of the surface obtained by filling every hole with a disk
[[nodiscard]] inline int computeNumHandles( int numComponents, int eulerCharacteristic, int numHoles )
    { return numComponents - ( eulerCharacteristic + numHoles ) / 2; }

/// topological characteristics of a mesh part, where all not-region faces are considered missing
struct MeshPartTopologyMetrics
{
    int numFaces = 0;           ///< the number of region faces
    int numUndirectedEdges = 0; ///< the number of undirected edges having a region face at least on one side
    int numBdEdges = 0;         ///< the number of undirected edges having a region face exactly on one side
    int numVerts = 0;           ///< the number of vertices incident to region faces
    int numNonManifoldVerts = 0;///< the number of vertices having more than one fan of region faces around
    int numHoles = 0;           ///< the number of boundary loops of the region, see MeshPartBoundaryMetrics::numHoles
    int numComponents = 0;      ///< the number of connected (via vertices) components of the region
    int eulerCharacteristic = 0;///< numVerts - numUndirectedEdges + numFaces
    int numHandles = 0;         ///< the total genus of all components: numComponents - ( eulerCharacteristic + numHoles ) / 2
};

/// computes topological characteristics of given mesh part, where all not-region faces are considered missing;
/// if meshPart.region is null, then every valid vertex is assumed to have an incident face
[[nodiscard]] MRMESH_API MeshPartTopologyMetrics computeTopologyMetrics( const MeshPart& meshPart );

} // namespace MR
