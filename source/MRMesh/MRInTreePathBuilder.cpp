#include "MRInTreePathBuilder.h"
#include "MRMeshTopology.h"
#include "MRRingIterator.h"
#include "MREdgePaths.h"
#include "MRTimer.h"
#include "MRMesh.h"
#include "MRMeshComponents.h"
#include "MRRegionBoundary.h"
#include "MRUnionFind.h"
#include <cfloat>

namespace MR
{

InTreePathBuilder::InTreePathBuilder( const MeshTopology & topology, const UndirectedEdgeBitSet & treeEdges )
    : topology_( topology )
    , treeEdges_( treeEdges )
{
    MR_TIMER;
    vertDistance_.resize( topology_.vertSize(), -1 );

    VertBitSet unvisited = topology_.getValidVerts();
    std::vector<VertId> active;
    for ( auto vRoot : unvisited )
    {
        unvisited.reset( vRoot );
        vertDistance_[vRoot] = 0;
        active.push_back( vRoot );
        while( !active.empty() )
        {
            const auto v0 = active.back();
            active.pop_back();
            const auto d0 = vertDistance_[v0];
            for ( auto e : orgRing( topology_, v0 ) )
            {
                if ( !treeEdges_.test( e ) )
                    continue;
                const auto v = topology_.dest( e );
                if ( !unvisited.test_set( v, false ) )
                    continue;
                auto & d = vertDistance_[v];
                assert( d < 0 );
                d = d0 + 1;
                active.push_back( v );
            }
        }
    }
}

EdgeId InTreePathBuilder::getEdgeBack_( VertId v0 ) const
{
    const auto d0 = vertDistance_[v0];
    assert( d0 >= 0 );
    for ( auto e : orgRing( topology_, v0 ) )
    {
        if ( !treeEdges_.test( e ) )
            continue;
        const auto v = topology_.dest( e );
        const auto d = vertDistance_[v];
        assert( d >= 0 );
        if ( d0 == d + 1 )
            return e;
    }
    return {};
}

EdgePath InTreePathBuilder::build( VertId start, VertId finish ) const
{
    MR_TIMER;
    EdgePath res;
    auto ds = vertDistance_[start];
    if ( ds < 0 )
    {
        assert( false );
        return res;
    }
    auto df = vertDistance_[finish];
    if ( df < 0 )
    {
        assert( false );
        return res;
    }

    EdgePath start2branch;
    start2branch.reserve( ds );

    auto oneStartStep = [&]()
    {
        assert( ds > 0 );
        const auto e = getEdgeBack_( start );
        assert( e );
        start2branch.push_back( e );
        --ds;
        assert( start == topology_.org( e ) );
        start = topology_.dest( e );
        assert( ds == vertDistance_[start] );
    };

    EdgePath finish2branch;
    finish2branch.reserve( df );

    auto oneFinishStep = [&]()
    {
        assert( df > 0 );
        const auto e = getEdgeBack_( finish );
        assert( e );
        finish2branch.push_back( e );
        --df;
        assert( finish == topology_.org( e ) );
        finish = topology_.dest( e );
        assert( df == vertDistance_[finish] );
    };

    while ( ds > df )
        oneStartStep();

    while ( df > ds )
        oneFinishStep();

    assert( ds == df );
    while ( start != finish )
    {
        if ( ds == 0 )
            return res; // both roots are reached, so start and finish are in different trees
        oneStartStep();
        oneFinishStep();
        assert( ds == df );
    }

    res = std::move( start2branch );
    res.reserve( res.size() + finish2branch.size() );
    for ( int i = (int)finish2branch.size() - 1; i >= 0; --i )
        res.push_back( finish2branch[i].sym() );
    assert( isEdgePath( topology_, res ) );

    return res;
}

namespace
{

class HoleTag;
class PolyTag;
using HoleId = Id<HoleTag>;
using PolyId = Id<PolyTag>;

} // anonymous namespace

EdgeScalars computeTreeLoopLeftAreas( const Mesh & mesh, const UndirectedEdgeBitSet & treeEdges )
{
    MR_TIMER;
    const auto & topology = mesh.topology;

    // total area of every connected component of the mesh
    const auto [face2comp, numComps] = MeshComponents::getAllComponentsMap( mesh );
    Vector<double, RegionId> compArea( numComps, 0.0 );
    for ( auto f : topology.getValidFaces() )
        compArea[face2comp[f]] += mesh.area( f );

    // an edge has a loop if both its ends belong to the same tree of the forest
    UnionFind<VertId> treeComps( topology.vertSize() );
    for ( UndirectedEdgeId ue : treeEdges )
        treeComps.unite( topology.org( ue ), topology.dest( ue ) );
    UndirectedEdgeBitSet hasLoop( topology.undirectedEdgeSize() );
    for ( UndirectedEdgeId ue{ 0 }; ue < hasLoop.size(); ++ue )
        if ( !topology.isLoneEdge( ue ) && treeComps.find( topology.org( ue ) ) == treeComps.find( topology.dest( ue ) ) )
            hasLoop.set( ue );

    // initial polygons are mesh triangles and holes (of zero area), each polygon is on the left of its edges;
    // hole #h gets id ( faceSize + h )
    const int numFaceIds = (int)topology.faceSize();
    Vector<EdgeLoop, HoleId> holes;
    HashMap<EdgeId, HoleId> edge2hole;
    for ( auto e0 : topology.findHoleRepresentiveEdges() )
    {
        const auto h = holes.endId();
        auto loop = trackRightBoundaryLoop( topology, e0 );
        for ( auto e : loop )
            edge2hole[e] = h;
        holes.push_back( std::move( loop ) );
    }
    auto holePolyId = [numFaceIds]( HoleId h ) { return FaceId( numFaceIds + (int)h ); };
    auto leftPolyId = [&]( EdgeId e )
    {
        if ( auto f = topology.left( e ) )
            return f;
        auto it = edge2hole.find( e );
        assert( it != edge2hole.end() );
        return holePolyId( it->second );
    };

    // no loop passes through an edge without own loop, so the polygons on both its sides are merged
    UnionFind<FaceId> polyComps( numFaceIds + holes.size() );
    for ( UndirectedEdgeId ue{ 0 }; ue < hasLoop.size(); ++ue )
        if ( !hasLoop.test( ue ) && !topology.isLoneEdge( ue ) )
            polyComps.unite( leftPolyId( ue ), leftPolyId( EdgeId( ue ).sym() ) );

    // merged polygons: their areas and edges having loops
    struct Poly
    {
        double area = 0;
        std::vector<EdgeId> edges;
        int numUnknown = 0; // the number of edges with unknown areas
    };
    Vector<Poly, PolyId> polys;
    Vector<PolyId, FaceId> polyIndex( numFaceIds + holes.size() );
    auto getPoly = [&]( FaceId id )
    {
        auto & i = polyIndex[polyComps.find( id )];
        if ( !i )
        {
            i = polys.endId();
            polys.emplace_back();
        }
        return i;
    };
    auto addEdge = [&]( Poly & poly, EdgeId e )
    {
        if ( hasLoop.test( e.undirected() ) )
            poly.edges.push_back( e );
    };
    for ( auto f : topology.getValidFaces() )
    {
        auto & poly = polys[getPoly( f )];
        poly.area += mesh.area( f );
        EdgeId es[3];
        topology.getTriEdges( f, es );
        for ( auto e : es )
            addEdge( poly, e );
    }
    for ( auto h = HoleId( 0 ); h < holes.size(); ++h )
    {
        auto & poly = polys[getPoly( holePolyId( h ) )];
        for ( auto e : holes[h] )
            addEdge( poly, e );
    }

    // the edges with already known areas in both directions
    UndirectedEdgeBitSet known = treeEdges;
    known.resize( topology.undirectedEdgeSize() );
    Vector<double, EdgeId> leftArea( topology.edgeSize(), 0.0 ); // zero for tree edges

    std::vector<PolyId> queue; // polygons with exactly one unknown edge
    for ( auto i = PolyId( 0 ); i < polys.size(); ++i )
    {
        auto & poly = polys[i];
        for ( auto e : poly.edges )
            if ( !known.test( e.undirected() ) )
                ++poly.numUnknown;
        if ( poly.numUnknown == 1 )
            queue.push_back( i );
    }

    while ( !queue.empty() )
    {
        auto & poly = polys[queue.back()];
        queue.pop_back();
        if ( poly.numUnknown != 1 )
            continue; // the last edge became known from the other side

        // the region to the left of unknown edge c consists of this polygon and the regions to the right of all its other edges
        EdgeId c;
        double sum = poly.area;
        for ( auto e : poly.edges )
        {
            if ( known.test( e.undirected() ) )
                sum += leftArea[e.sym()];
            else
                c = e;
        }
        assert( c );
        const auto compFace = topology.left( c ) ? topology.left( c ) : topology.right( c );
        assert( compFace );
        leftArea[c] = sum;
        leftArea[c.sym()] = std::max( 0.0, compArea[face2comp[compFace]] - sum );
        known.set( c.undirected() );

        --poly.numUnknown;
        const auto otherId = getPoly( leftPolyId( c.sym() ) );
        if ( --polys[otherId].numUnknown == 1 )
            queue.push_back( otherId );
    }

    EdgeScalars res( topology.edgeSize(), FLT_MAX );
    for ( auto ue : known )
    {
        const EdgeId e = ue;
        res[e] = float( leftArea[e] );
        res[e.sym()] = float( leftArea[e.sym()] );
    }
    return res;
}

} //namespace MR
