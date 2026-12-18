#pragma once

#include "MRVector.h"
#include <cfloat>

namespace MR
{

/// given a spanning tree of edges in the mesh (or forest in case of several connected components),
/// prepares to build quickly a path along tree edges between any two vertices
class InTreePathBuilder
{
public:
    MRMESH_API InTreePathBuilder( const MeshTopology & topology, const UndirectedEdgeBitSet & treeEdges );

    /// finds the path in tree from start vertex to finish vertex;
    /// returns empty path if start == finish or if they belong to different trees of the forest
    [[nodiscard]] MRMESH_API EdgePath build( VertId start, VertId finish ) const;

    /// returns the sum of given metric over the edges of the path in tree from start vertex to finish vertex
    /// (the same as calcPathMetric( build( start, finish ), metric ), but without building the path and any memory allocations);
    /// returns 0 if start == finish and DBL_MAX if they belong to different trees of the forest;
    /// for a non-negative metric, returns immediately as soon as the sum exceeds maxPathMetric (then the returned value is greater than maxPathMetric, but can be less than the full sum)
    [[nodiscard]] MRMESH_API double calcPathMetric( VertId start, VertId finish, const EdgeMetric & metric, double maxPathMetric = DBL_MAX ) const;

private:
    /// given a vertex, returns the edge from it toward the root
    /// or invalid edge if v is a root
    [[nodiscard]] EdgeId getEdgeBack_( VertId v ) const;

    const MeshTopology & topology_;
    const UndirectedEdgeBitSet & treeEdges_;
    /// distance of each vertex from tree root in edges, and -1 for unreachable vertices
    Vector<int, VertId> vertDistance_;
};

/// given a spanning tree of edges in the mesh (or forest in case of several connected components), e.g. from findMinimalSpanningTree,
/// returns for every edge e the area of the mesh part to the left of the loop formed by e (from org to dest)
/// and the path in the tree from dest(e) back to org(e) (as built by InTreePathBuilder);
/// the areas are 0 for both directions of tree edges, and FLT_MAX if the loop does not separate the mesh with its holes filled in two parts
/// or if the ends of e are not connected by the tree;
/// other areas are found by propagation through the triangles (and the holes, considered as polygons of zero area)
/// with all but one edge already known, so FLT_MAX is also returned for a separating loop if both parts have handles;
/// a part of the mesh attached to the rest only at a vertex is counted on the side of the hole around that vertex;
/// treeEdges must have no cycles, and the mesh must not have edges with holes on both sides (e.g. left by deleteFacesKeepEdges or makeBridgeEdge)
[[nodiscard]] MRMESH_API EdgeScalars computeTreeLoopLeftAreas( const Mesh & mesh, const UndirectedEdgeBitSet & treeEdges );

} //namespace MR
