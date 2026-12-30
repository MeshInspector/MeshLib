#include "MRBooleanOperation.h"
#include "MRMesh.h"
#include "MRFillContour.h"
#include "MRContoursStitch.h"
#include "MRTimer.h"
#include "MRMeshComponents.h"
#include "MRMeshCollide.h"
#include "MRAffineXf3.h"
#include "MRMapEdge.h"
#include "MRPartMappingAdapters.h"
#include "MRParallelFor.h"
#include "MRBitSetParallelFor.h"
#include "MRPch/MRTBB.h"
#include "MRFillContourByGraphCut.h"
#include "MREdgeMetric.h"
#include "MRRegionBoundary.h"
#include "MREdgeIterator.h"
#include "MRUnionFindParallel.h"
#include "MRPrecisePredicates3.h"
#include "MRAABBTreeTraversal.hpp"
#include "MRAABBTree.h"
#include "MRRingIterator.h"
#include "MREdgePaths.h"
#include "MRBox.h"
#include <cfloat>

namespace MR
{

namespace
{

// Finds needed mesh part based on components relative positions (inside/outside)
// returns std::nullopt if given cuts do not divide origin mesh on good components (e.g. cuts have self-interections or components are not consistently oriented)
std::optional<FaceBitSet> findMeshPart( const Mesh& origin,
    const std::vector<EdgePath>& cutPaths, const Mesh& otherMesh, bool needInsideComps,
    bool originIsA, const AffineXf3f* rigidB2A,
    bool mergeAllNonIntersectingComponents, const BooleanInternalParameters& intParams,
    int bVertShift )
{
    MR_TIMER;
    BaseUnionFind<FaceId> unionFind;
    if ( cutPaths.empty() )
        unionFind = MeshComponents::getUnionFindStructureFaces( origin );
    else
    {
        UndirectedEdgeBitSet cutEdges( origin.topology.undirectedEdgeSize() );
        for ( const auto& path : cutPaths )
            for ( auto e : path )
                cutEdges.set( e );
        if ( intParams.graphCutSeparation )
        {
            auto left = fillContourLeftByGraphCut( origin.topology, cutPaths, edgeAbsCurvMetric( origin ) );
            cutEdges |= findRegionBoundaryUndirectedEdgesInsideMesh( origin.topology, left );
        }
        unionFind = MeshComponents::getUnionFindStructureFaces( origin, MeshComponents::PerEdge, &cutEdges );
    }

    FaceBitSet res( origin.topology.lastValidFace() + 1 );
    FaceBitSet connectedComp( origin.topology.lastValidFace() + 1 );
    AffineXf3f a2b = rigidB2A ? rigidB2A->inverse() : AffineXf3f();
    bool needRightPart = needInsideComps != originIsA;

    FaceId leftRoot;  // root of the components to the left of cutPaths
    FaceId rightRoot; // root of the components to the right of cutPaths
    if ( !cutPaths.empty() )
    {
        // unite regions separately to the left and to the right of cutPaths
        for ( const auto& path : cutPaths )
            for ( auto e : path )
            {
                if ( auto l = origin.topology.left( e ) )
                    leftRoot = leftRoot ? unionFind.uniteUnbalanced( leftRoot, l ).first : unionFind.find( l );
                if ( auto r = origin.topology.right( e ) )
                    rightRoot = rightRoot ? unionFind.uniteUnbalanced( rightRoot, r ).first : unionFind.find( r );
            }

        // if last unite merged left and right, we need to update roots
        if ( leftRoot )
            leftRoot = unionFind.find( leftRoot );
        if ( rightRoot )
            rightRoot = unionFind.find( rightRoot );

        if ( leftRoot && leftRoot == rightRoot )
            return std::nullopt;
    }

    const auto& roots = updateRootsParallel( unionFind );

    // find correct part: the faces of the components with cuts by their roots in parallel,
    // then the components without cuts one by one in the order of their faces
    auto includeRoot = needRightPart ? rightRoot : leftRoot;
    auto excludeRoot = needRightPart ? leftRoot : rightRoot;
    FaceBitSet otherFaces( res.size() );
    BitSetParallelFor( origin.topology.getValidFaces(), [&] ( FaceId f )
    {
        const auto r = roots[f];
        if ( includeRoot && r == includeRoot )
            res.set( f );
        else if ( !excludeRoot || r != excludeRoot )
            otherFaces.set( f );
    } );
    for ( auto f : otherFaces )
    {
        if ( includeRoot && unionFind.united( includeRoot, f ) )
        {
            res.set( f );
        }
        else if ( excludeRoot && unionFind.united( excludeRoot, f ) )
        {
            //nothing
        }
        else
        {
            // a connected component without any cut
            const Mesh* otherPtr = originIsA ? intParams.originalMeshB : intParams.originalMeshA;
            const MeshPart other( otherPtr ? *otherPtr : otherMesh );
            if ( mergeAllNonIntersectingComponents ||
                ( intParams.converters ?
                    isNonIntersectingInsidePrecise( origin, f, other, *intParams.converters,
                        originIsA ? 0 : bVertShift, originIsA ? bVertShift : 0,
                        originIsA ? nullptr : rigidB2A, originIsA ? rigidB2A : nullptr ) :
                    isNonIntersectingInside( origin, f, other, originIsA ? rigidB2A : &a2b ) ) == needInsideComps )
            {
                includeRoot = includeRoot ? unionFind.uniteUnbalanced( includeRoot, f ).first : unionFind.find( f );
                res.set( f );
            }
            else
            {
                excludeRoot = excludeRoot ? unionFind.uniteUnbalanced( excludeRoot, f ).first : unionFind.find( f );
            }
        }
    }
    return res;
}

/// deletes unnecessary part from the mesh
VacantElements preparePart( Mesh& mesh, const FaceBitSet& leftPart,
    bool needFlip, BooleanResultMapper::Maps* maps )
{
    MR_TIMER;

    auto rightPart = mesh.topology.getValidFaces() - leftPart;
    auto res = mesh.deleteFacesFindVacant( rightPart );
    if ( needFlip )
        mesh.flipOrientation();

    if ( maps )
    {
        auto& fmap = maps->cut2newFaces;
        if ( fmap.size() < mesh.topology.faceSize() )
            fmap.resize( mesh.topology.faceSize() );
        for ( auto f : mesh.topology.getValidFaces() )
            fmap[f] = f;

        auto& vmap = maps->old2newVerts;
        if ( vmap.size() < mesh.topology.vertSize() )
            vmap.resize( mesh.topology.vertSize() );
        for ( auto v : mesh.topology.getValidVerts() )
            vmap[v] = v;

        auto& emap = maps->old2newEdges;
        if ( emap.size() < mesh.topology.undirectedEdgeSize() )
            emap.resize( mesh.topology.undirectedEdgeSize() );
        for ( auto ue : undirectedEdges( mesh.topology ) )
            emap[ue] = ue;
    }
    return res;
}

// transforms partB if needed and adds it to partA
// stitches parts by paths if they are not empty
// updates mapper
void connectPreparedParts( Mesh& res, Mesh& partB, const FaceBitSet* bRegion, bool flipB,
                           const std::vector<EdgePath>& pathsA, const std::vector<EdgePath>& pathsB,
                           const AffineXf3f* rigidB2A, BooleanResultMapper* mapper, bool graphCut, VacantElements& vacant )
{
    MR_TIMER;

    if ( rigidB2A )
        partB.transform( *rigidB2A );

    // use dense-maps inside addMesh(Part) instead of default hash-maps for better performance
    FaceMap fmap;
    WholeEdgeMap emap;
    VertMap vmap;

    FaceMap* fMapPtr = mapper ? &mapper->maps[int( BooleanResultMapper::MapObject::B )].cut2newFaces : &fmap;
    WholeEdgeMap* eMapPtr = mapper ? &mapper->maps[int( BooleanResultMapper::MapObject::B )].old2newEdges : &emap;
    VertMap* vMapPtr = mapper ? &mapper->maps[int( BooleanResultMapper::MapObject::B )].old2newVerts : &vmap;

    if ( !graphCut )
    {
        res.addMeshPart( { partB,bRegion }, flipB, pathsA, pathsB, Src2TgtMaps( fMapPtr, vMapPtr, eMapPtr ), &vacant );
    }
    else
    {
        res.addMeshPart( { partB,bRegion }, flipB, {}, {}, Src2TgtMaps( fMapPtr, vMapPtr, eMapPtr ), &vacant );
    }
}

/// an integer coordinate greater than those of all points after getToIntConverter, and its difference with them does not overflow
constexpr int cOutside = 1 << 30;

PreciseVertCoords preciseVert( const Mesh& mesh, VertId v, const ConvertToIntVector& conv )
{
    return { v, conv( mesh.points[v] ) };
}

/// returns the winding number just outside the group of crossing components with v, which is its outermost vertex along the axis: by the crossings of a ray along it
int windingNumberOutside( const Mesh& mesh, const PreciseVertCoords& v, int axis, const ConvertToIntVector& conv )
{
    const auto& tree = mesh.getAABBTree();
    PreciseVertCoords outside{ VertId( mesh.topology.vertSize() ), v.pt };
    outside.pt[axis] = cOutside;
    const auto p = mesh.points[v.id];
    const auto gap = float( 2 / conv.invRange ); // different floats can be rounded to one integer
    Box3f rayBox( p - Vector3f::diagonal( gap ), p + Vector3f::diagonal( gap ) );
    rayBox.max[axis] = FLT_MAX;
    auto boxOk = [&] ( const Box3f& b ) { return rayBox.intersects( b ); };
    auto boxesOk = [&] ( const AABBTree::SimdBoxes& b ) { return simdBoxesIntersect( b, rayBox ); };
    int res = 0;
    forWideTris( tree, WideBoxTest{ boxOk, boxesOk }, [&] ( int i )
    {
        const auto& vs = tree.leafTris()[i].verts;
        if ( vs[0] == v.id || vs[1] == v.id || vs[2] == v.id )
            return Processing::Continue; // the ray only starts there
        if ( const auto x = doTriangleSegmentIntersect( { preciseVert( mesh, vs[0], conv ), preciseVert( mesh, vs[1], conv ), preciseVert( mesh, vs[2], conv ), v, outside } ) )
            res += x.dIsLeftFromABC ? 1 : -1;
        return Processing::Continue;
    } );
    return res;
}

/// finds an edge with the outside next to both its faces, given the outermost vertex of its component along the axis:
/// all neighbors of v are on one side of the line from v along the next axis, so it is the first edge of v around that line
EdgeId findOutermostEdge( const Mesh& mesh, const PreciseVertCoords& v, int axis, const ConvertToIntVector& conv )
{
    PreciseVertCoords onLine{ VertId( mesh.topology.vertSize() ), v.pt };
    onLine.pt[( axis + 1 ) % 3] = cOutside;
    auto res = mesh.topology.edgeWithOrg( v.id );
    for ( auto e : orgRing0( mesh.topology, res ) )
        if ( orient3d( { v, onLine, preciseVert( mesh, mesh.topology.dest( res ), conv ), preciseVert( mesh, mesh.topology.dest( e ), conv ) } ) )
            res = e;
    return res;
}

} // anonymous namespace

Expected<MR::Mesh> doBooleanOperation(
    Mesh&& meshACut, Mesh&& meshBCut,
    std::vector<EdgePath>&& cutEdgesA, std::vector<EdgePath>&& cutEdgesB,
    BooleanOperation operation, 
    const AffineXf3f* rigidB2A /*= nullptr */,
    BooleanResultMapper* mapper /*= nullptr */, 
    bool mergeAllNonIntersectingComponents,
    const BooleanInternalParameters& intParams )
{
    MR_TIMER;

    std::optional<FaceBitSet> aPart;
    std::optional<FaceBitSet> bPart;

    bool needInsideA = operation == BooleanOperation::InsideA || operation == BooleanOperation::Intersection || operation == BooleanOperation::DifferenceBA;
    bool needFlipA = operation == BooleanOperation::DifferenceBA;
    bool needInsideB = operation == BooleanOperation::InsideB || operation == BooleanOperation::Intersection || operation == BooleanOperation::DifferenceAB;
    bool needFlipB = operation == BooleanOperation::DifferenceAB;
    bool onlyCutA = operation == BooleanOperation::InsideA || operation == BooleanOperation::OutsideA;
    bool onlyCutB = operation == BooleanOperation::InsideB || operation == BooleanOperation::OutsideB;
    bool needStitch = !onlyCutA && !onlyCutB;
    if ( needStitch )
        assert( cutEdgesA.size() == cutEdgesB.size() );

    // the vertex ids of mesh B are shifted by this value in the precise predicates to make them
    // distinct from the ids of mesh A, equally in both calls of findMeshPart below
    const int bVertShift = int( std::max( meshACut.topology.vertSize(),
        intParams.originalMeshA ? intParams.originalMeshA->topology.vertSize() : size_t( 0 ) ) );

    // bPart
    tbb::task_group taskGroup;
    taskGroup.run( [&] ()
    {
        if ( onlyCutA )
            return;
        bPart = findMeshPart( meshBCut, cutEdgesB, meshACut, needInsideB, false, rigidB2A, mergeAllNonIntersectingComponents, intParams, bVertShift );
    } );
    // aPart
    if ( !onlyCutB )
        aPart = findMeshPart( meshACut, cutEdgesA, meshBCut, needInsideA, true, rigidB2A, mergeAllNonIntersectingComponents, intParams, bVertShift );
    taskGroup.wait();

    if ( ( onlyCutA && !aPart ) ||
         ( onlyCutB && !bPart ) ||
         ( ( needStitch ) && ( !bPart || !aPart ) ) )
    {
        std::string s;
        if ( !aPart && !onlyCutB )
            s += "Cannot separate mesh A to inside and outside parts, probably contours on mesh A are not closed or are not consistent.";
        if ( !bPart && !onlyCutA )
        {
            if ( !aPart && !onlyCutB )
                s += " ";
            s += "Cannot separate mesh B to inside and outside parts, probably contours on mesh B are not closed or are not consistent.";
        }

        return unexpected( s );
    }

    // no need update maps since we will update it during stitch
    BooleanResultMapper::Maps* mapsBPtr = ( onlyCutB && mapper ) ? &mapper->maps[int( BooleanResultMapper::MapObject::B )] : nullptr;
    taskGroup.run( [&] ()
    {
        if ( onlyCutA )
            return;
        preparePart( meshBCut, *bPart, false, mapsBPtr );
    } );
    BooleanResultMapper::Maps* mapsAPtr = mapper ? &mapper->maps[int( BooleanResultMapper::MapObject::A )] : nullptr;
    VacantElements vacant;
    if ( !onlyCutB )
        vacant = preparePart( meshACut, *aPart, needFlipA, mapsAPtr );
    taskGroup.wait();

    if ( needStitch && operation == BooleanOperation::Intersection )
    {
        taskGroup.run( [&] ()
        {
            MR::reverse( cutEdgesA );
        } );
        MR::reverse( cutEdgesB );
        taskGroup.wait();
    }

    auto&& res = onlyCutB ? meshBCut : meshACut;

    if ( !needStitch )
    {
        if ( onlyCutB && rigidB2A )
            res.transform( *rigidB2A );
    }
    else
    {
        connectPreparedParts( res, meshBCut, &*bPart, needFlipB, cutEdgesA, cutEdgesB, rigidB2A, mapper, intParams.graphCutSeparation, vacant );
    }

    if ( intParams.optionalOutCut )
    {
        if ( needStitch )
            *intParams.optionalOutCut = std::move( cutEdgesA );
        else
            *intParams.optionalOutCut = onlyCutA ? std::move( cutEdgesA ) : std::move( cutEdgesB );
    }

    return std::move( res );
}

FaceBitSet findWindingBoundary( const Mesh& src, const Mesh& cut, const std::vector<EdgePath>& paths,
    const FaceMap& new2Old, const CoordinateConverters& converters )
{
    MR_TIMER;
    assert( src.topology.isClosed() );
    const auto& conv = converters.toInt;
    const auto& topology = cut.topology;
    // the winding number in front of a surface changes only where other surfaces cross it, so it is the same for all faces of a region between the paths
    UndirectedEdgeBitSet pathEdges( topology.undirectedEdgeSize() );
    for ( const auto& path : paths )
    {
        assert( path.empty() || isEdgeLoop( topology, path ) );
        for ( auto e : path )
            pathEdges.set( e );
    }
    const auto regions = MeshComponents::getAllComponentsMap( cut, MeshComponents::PerEdge, &pathEdges );
    const auto& regionOf = regions.first;
    const RegionId numRegions( regions.second );

    struct Neighbor
    {
        RegionId region;
        int numberDiff;
    };
    Vector<Vector<Neighbor>, RegionId> neighbors( numRegions );
    auto addLink = [&] ( RegionId a, RegionId b, int numberDiff )
    {
        neighbors[a].push_back( { b, numberDiff } );
        neighbors[b].push_back( { a, -numberDiff } );
    };
    for ( const auto& path : paths )
    {
        RegionId prevLeft, prevRight;
        for ( auto e : path )
        {
            const auto left = regionOf[topology.left( e )], right = regionOf[topology.right( e )];
            if ( left == prevLeft && right == prevRight )
                continue;
            addLink( right, left, 1 ); // the left side of a path is behind the surface that crosses there, and the right side is in front of it
            prevLeft = left;
            prevRight = right;
        }
    }
    // the right sides of two crossing surfaces have one number, which is linked only to need one ray for a group of crossing components
    for ( size_t f = 0; f < paths.size(); f += 2 )
        if ( const auto& pathS = paths[f + 1]; !pathS.empty() ) // goes back from the start of the first path
            addLink( regionOf[topology.right( paths[f].front() )], regionOf[topology.right( pathS.back() )], 0 );

    // the numbers relative to the first region of every group
    Vector<int, RegionId> relativeNumber( numRegions ), groupOf( numRegions, -1 );
    int numGroups = 0;
    std::vector<RegionId> active;
    for ( RegionId start( 0 ); start < numRegions; ++start )
    {
        if ( groupOf[start] >= 0 )
            continue;
        groupOf[start] = numGroups;
        active.push_back( start );
        while ( !active.empty() )
        {
            const auto r = active.back();
            active.pop_back();
            for ( const auto& [next, numberDiff] : neighbors[r] )
            {
                if ( groupOf[next] < 0 )
                {
                    groupOf[next] = numGroups;
                    relativeNumber[next] = relativeNumber[r] + numberDiff;
                    active.push_back( next );
                }
                assert( relativeNumber[next] == relativeNumber[r] + numberDiff );
            }
        }
        ++numGroups;
    }

    // the rays go along the shortest side of the mesh, where they meet fewer other components
    const auto size = src.getBoundingBox().size();
    const int axis = int( std::min_element( begin( size ), end( size ) ) - begin( size ) );

    // the outermost vertex of every group along the axis: with the smallest id among equal, as the exact predicates perturb it the most
    Vector<PreciseVertCoords> outermost( numGroups );
    for ( auto v : src.topology.getValidVerts() )
    {
        auto& o = outermost[groupOf[regionOf[topology.left( topology.edgeWithOrg( v ) )]]];
        if ( const auto p = preciseVert( src, v, conv ); !o.id || p.pt[axis] > o.pt[axis] )
            o = p;
    }

    Vector<int> firstNumber( numGroups ); // the number of the first region of every group
    ParallelFor( firstNumber, [&] ( size_t g )
    {
        const auto& v = outermost[g];
        const auto e = findOutermostEdge( src, v, axis, conv );
        auto dest = [&] ( EdgeId x ) { return preciseVert( src, src.topology.dest( x ), conv ); };
        const bool convex = orient3d( { v, dest( e ), dest( src.topology.next( e ) ), dest( src.topology.prev( e ) ) } );
        // the outside is in front of the faces of a convex edge, and behind the faces of a concave one
        const int numberInFront = windingNumberOutside( src, v, axis, conv ) - ( convex ? 0 : 1 );

        EdgeId cutE; // the piece of e with the origin in v
        for ( auto x : orgRing( topology, v.id ) )
            if ( new2Old[topology.left( x )] == src.topology.left( e ) && new2Old[topology.right( x )] == src.topology.right( e ) )
                cutE = x;
        assert( cutE );
        firstNumber[g] = numberInFront - relativeNumber[regionOf[topology.left( cutE )]];
    } );

    FaceBitSet res( topology.faceSize() );
    BitSetParallelFor( topology.getValidFaces(), [&] ( FaceId f )
    {
        const auto r = regionOf[f];
        if ( firstNumber[groupOf[r]] + relativeNumber[r] == 0 )
            res.set( f );
    } );
    return res;
}

FaceBitSet BooleanResultMapper::map( const FaceBitSet& oldBS, MapObject obj ) const
{
    if ( maps[int( obj )].cut2newFaces.empty() )
        return {};
    FaceBitSet afterCutBS;
    for ( int i = 0; i < maps[int( obj )].cut2origin.size(); ++i )
        if ( oldBS.test( maps[int( obj )].cut2origin[FaceId( i )] ) )
            afterCutBS.autoResizeSet( FaceId( i ) );

    FaceBitSet res;
    for ( auto f : afterCutBS )
    {
        auto fn = maps[int( obj )].cut2newFaces[f];
        if ( fn.valid() )
            res.autoResizeSet( fn );
    }
    return res;
}

EdgeBitSet BooleanResultMapper::map( const EdgeBitSet& oldBS, MapObject obj ) const
{
    if ( maps[int( obj )].old2newEdges.empty() )
        return {};
    EdgeBitSet res;
    for ( auto e : oldBS )
    {
        auto en = mapEdge( maps[int( obj )].old2newEdges, e );
        if ( en.valid() )
            res.autoResizeSet( en );
    }
    return res;
}

UndirectedEdgeBitSet BooleanResultMapper::map( const UndirectedEdgeBitSet& oldBS, MapObject obj ) const
{
    if ( maps[int( obj )].old2newEdges.empty() )
        return {};
    UndirectedEdgeBitSet res;
    for ( auto e : oldBS )
    {
        auto en = mapEdge( maps[int( obj )].old2newEdges, e );
        if ( en.valid() )
            res.autoResizeSet( en );
    }
    return res;
}

VertBitSet BooleanResultMapper::map( const VertBitSet& oldBS, MapObject obj ) const
{
    if ( maps[int( obj )].old2newVerts.empty() )
        return {};
    VertBitSet res;
    for ( auto v : oldBS )
    {
        auto vn = maps[int( obj )].old2newVerts[v];
        if ( vn.valid() )
            res.autoResizeSet( vn );
    }
    return res;
}

FaceBitSet BooleanResultMapper::newFaces() const
{
    FaceBitSet res;
    res.reserve( std::max( maps[0].cut2newFaces.size(), maps[1].cut2newFaces.size() ) );
    for ( const auto& map : maps )
    {
        for ( FaceId newF = 0_f; newF < map.cut2origin.size(); ++newF )
        {
            if ( newF == map.cut2origin[newF] || !map.cut2origin[newF].valid() )
                continue;
            if ( auto resF = map.cut2newFaces[newF] )
                res.autoResizeSet( resF );
        }
    }
    return res;
}

FaceBitSet BooleanResultMapper::filteredOldFaceBitSet( const FaceBitSet& oldBS, MapObject obj ) const
{
    const auto& map = maps[int( obj )];
    FaceBitSet outBs( oldBS.size() );
    for ( FaceId i = 0_f; i < map.cut2origin.size(); ++i )
    {
        auto orgF = map.cut2origin[i];
        if ( !orgF || !oldBS.test( orgF ) )
            continue;
        if ( map.cut2newFaces[i] )
            outBs.set( orgF );
    }
    return outBs;
}

FaceMap BooleanResultMapper::getNew2OldFaceMap( MapObject obj ) const
{
    const auto& map = maps[int( obj )];
    size_t maxNewFace = 0;
    // find last "new face" for given obj part
    maxNewFace = tbb::parallel_reduce( tbb::blocked_range( size_t( 0 ), map.cut2origin.size() ), size_t( 0 ),
        [&map] ( const auto& range, auto curr )
    {
        for ( auto i = range.begin(); i < range.end(); ++i )
        {
            FaceId cf = FaceId( i );
            auto of = map.cut2origin[cf];
            if ( !of )
                continue;
            auto nf = cf < map.cut2newFaces.size() ? map.cut2newFaces[cf] : FaceId();
            if ( !nf )
                continue;
            curr = std::max( curr, size_t( nf ) );
        }
        return curr;
    }, [] ( auto a, auto b )
    {
        return std::max( a, b );
    } );

    // fill map in parallel
    FaceMap outMap( maxNewFace + 1 );
    ParallelFor( map.cut2origin, [&] ( FaceId cf )
    {
        auto of = map.cut2origin[cf];
        if ( !of )
            return;
        auto nf = cf < map.cut2newFaces.size() ? map.cut2newFaces[cf] : FaceId();
        if ( !nf )
            return;
        outMap[nf] = of;
    } );
    return outMap;
}

} //namespace MR
