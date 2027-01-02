#include "MRMeshToStep.h"
#include "MRMeshToStepData.hpp"
#include "MRBestFit.h"
#include "MRBitSet.h"
#include "MRBox.h"
#include "MRId.h"
#include "MRMeshComponents.h"
#include "MRMeshSmoothSurfaces.h"
#include "MRMeshTopology.h"
#include "MRParallelFor.h"
#include "MRProgressCallback.h"
#include "MRRingIterator.h"
#include "MRStringConvert.h"
#include "MRSymMatrix3.h"
#include "MRTimer.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <ostream>
#include <set>
#include <string>

namespace MR
{

namespace MeshToStep
{

Data makeData( const Mesh& mesh, const UndirectedEdgeBitSet& faceBoundaries, const MeshToStepSettings& settings )
{
    Data d;
    d.mesh = &mesh;
    d.pts.resize( mesh.points.size() );
    for ( VertId v( 0 ); v < d.pts.endId(); ++v )
        d.pts[v] = V3( mesh.points[v] );
    const auto box = mesh.computeBoundingBox();
    d.diag = box.valid() ? double( box.diagonal() ) : 0;
    d.tol = settings.tolerance;
    d.edgeTol = 1e-6 * d.diag;
    auto [regMap, numRegions] = MeshComponents::getAllComponentsMap( mesh, MeshComponents::PerEdge, &faceBoundaries );
    d.sub = std::move( regMap );
    d.regions.resize( numRegions );
    return d;
}

namespace
{

/// moves the point to the closest one lying on all the surfaces (approximately if they are nearly tangent);
/// \return the maximum distance from the moved point to the surfaces
double snapPoint( V3& p, const Data& d, const Vector<RegionId>& regions )
{
    // Gauss-Newton steps minimizing the sum of squared distances to the surfaces;
    // the pseudoinverse makes the step of the smallest length: no move along the surfaces,
    // and only along the common normal of nearly tangent surfaces, which keeps the point between them
    for ( int it = 0; it < 30; ++it )
    {
        SymMatrix3d jtj;
        V3 jtf;
        for ( RegionId r : regions )
        {
            const auto& s = d.regions[r].surf;
            const V3 n = surfaceNormal( s, p );
            jtj += outerSquare( n );
            jtf += n * normalDistance( s, p );
        }
        const V3 step = jtj.pseudoinverse( 0.01 ) * jtf;
        p -= step;
        if ( step.lengthSq() <= sqr( 1e-12 * d.diag ) )
            break;
    }
    double res = 0;
    for ( RegionId r : regions )
        res = std::max( res, std::abs( normalDistance( d.regions[r].surf, p ) ) );
    return res;
}

/// a region enclosed by one other region needs a closed curve where their surfaces meet near its boundary;
/// if there is no such curve, e.g. for a bump of a scanned plane fitted by another plane, which meets the enclosing plane along a line,
/// the boundary vertices move far when snapped to both surfaces, and every triangle of the region becomes a face of its own instead,
/// together with the islands inside the region; faceted regions and islands do not count as enclosing ones
void facetUnboundedRegions( Data& d, Vector<Vector<FaceId>, RegionId>& faces )
{
    const auto& topology = d.topology();
    Vector<char, RegionId> faceted( faces.size(), 0 );
    auto facet = [&]( RegionId r )
    {
        for ( FaceId f : faces[r] )
        {
            const auto tri = d.triData( f );
            d.sub[f] = d.regions.endId();
            d.regions.push_back( { .surf = Plane3d::fromDirAndPt( tri.normal, tri.center ), .facetOf = f } );
            faces.push_back( { f } );
            faceted.push_back( 1 );
        }
        faces[r].clear();
        d.regions[r] = {};
    };
    for ( bool changed = true; changed; )
    {
        changed = false;
        // the regions around every region, not counting faceted ones; invalid id for the boundary of the mesh
        Vector<std::set<RegionId>, RegionId> around( faces.size() );
        for ( RegionId r( 0 ); r < faces.endId(); ++r )
            for ( FaceId f : faces[r] )
                for ( EdgeId e : leftRing( topology, f ) )
                    if ( const FaceId g = topology.right( e ); !g )
                        around[r].insert( RegionId() );
                    else if ( d.sub[g] != r && !faceted[d.sub[g]] )
                        around[r].insert( d.sub[g] );
        auto isIslandOf = [&]( RegionId s, RegionId r ) { return around[s].size() == 1 && *around[s].begin() == r; };
        for ( RegionId r( 0 ); r < around.endId(); ++r )
        {
            if ( faces[r].empty() || faceted[r] )
                continue;
            RegionId nbr;
            bool enclosed = true;
            for ( RegionId s : around[r] )
            {
                if ( s && isIslandOf( s, r ) )
                    continue;
                if ( !s || nbr )
                    enclosed = false;
                nbr = s;
            }
            if ( !enclosed || !nbr )
                continue;
            const Vector<RegionId> both{ r, nbr };
            double maxMove = 0;
            for ( FaceId f : faces[r] )
                for ( EdgeId e : leftRing( topology, f ) )
                    if ( const FaceId g = topology.right( e ); g && d.sub[g] == nbr )
                    {
                        V3 p = d.pts[topology.org( e )];
                        snapPoint( p, d, both );
                        maxMove = std::max( maxMove, ( p - d.pts[topology.org( e )] ).length() );
                    }
            if ( maxMove <= 2 * d.tol )
                continue;
            for ( RegionId s( 0 ); s < around.endId(); ++s )
                if ( !faces[s].empty() && !faceted[s] && isIslandOf( s, r ) )
                    facet( s );
            facet( r );
            changed = true;
            break; // the neighbourhoods have changed
        }
    }
}

} //anonymous namespace

Expected<void> fitRegions( Data& d, const ProgressCallback& cb )
{
    MR_TIMER;
    auto fits = fitSmoothSurfaces( *d.mesh, d.sub, { .bsplineThreshold = float( d.tol ) }, cb );
    if ( !fits )
        return unexpected( std::move( fits.error() ) );
    assert( fits->size() == d.regions.size() );
    for ( RegionId r( 0 ); r < d.regions.endId(); ++r )
        d.regions[r] = { .surf = ( *fits )[r].surface, .rms = ( *fits )[r].rms, .maxDist = ( *fits )[r].maxDist };

    auto faces = d.facesOfRegions();
    if ( !( d.tol > 0 ) )
    {
        // the noise of the mesh as fitSmoothSurfaces estimates it, but from the selected surfaces including B-spline ones
        Vector<double> rms;
        for ( RegionId r( 0 ); r < d.regions.endId(); ++r )
            if ( d.vertsOf( faces[r] ).size() >= 14 && std::isfinite( d.regions[r].rms ) )
                rms.push_back( d.regions[r].rms );
        if ( !rms.empty() )
        {
            const auto median = rms.begin() + ( rms.size() - 1 ) / 2;
            std::nth_element( rms.begin(), median, rms.end() );
            d.tol = 2.5 * *median;
        }
        d.tol = std::max( d.tol, 1e-6 * d.diag );
    }
    facetUnboundedRegions( d, faces );
    return {};
}

namespace
{

/// a vertex on the boundaries of regions
struct BdVert
{
    VertId v;
    Vector<RegionId> regions; ///< around the vertex
    Vector<VertId> nbrs;      ///< connected with this one by boundary edges
};

/// the weight of a boundary vertex where the surfaces around it do not meet, relative to the other vertices of a region, when its surface is fitted again
constexpr int cUnmetWeight = 100;

/// the maximum number of times all surfaces are fitted again to meet in the boundary vertices
constexpr int cMaxRefits = 5;

/// the parameters of given points on the B-spline surface of the region, one point per vertex of the region near the position of that vertex in the mesh;
/// the closest point of a strongly curved surface is ambiguous, so the parameters are propagated along the edges of the region
/// from the vertex closest to the surface
Vector<Vector2d> parametrize( const Data& d, RegionId r, const FittedBSplineSurface& bs, const Vector<VertId>& verts, const Vector<V3>& pts )
{
    const auto& topology = d.topology();
    Vector<Vector2d> uvs( verts.size() );
    size_t seed = 0;
    double seedDistSq = DBL_MAX;
    for ( size_t i = 0; i < verts.size(); ++i )
    {
        const V3 p( d.mesh->points[verts[i]] );
        const auto uv = bs.project( p );
        if ( const double distSq = ( bs.surface.eval( uv ) - p ).lengthSq(); distSq < seedDistSq )
        {
            seedDistSq = distSq;
            seed = i;
            uvs[i] = uv;
        }
    }
    Vector<char> done( verts.size(), 0 );
    Vector<size_t> queue{ seed };
    done[seed] = 1;
    for ( size_t k = 0; k < queue.size(); ++k )
    {
        const size_t i = queue[k];
        for ( EdgeId e : orgRing( topology, verts[i] ) )
        {
            if ( d.regionOf( topology.left( e ) ) != r && d.regionOf( topology.right( e ) ) != r )
                continue;
            const size_t j = std::lower_bound( verts.begin(), verts.end(), topology.dest( e ) ) - verts.begin();
            if ( done[j] )
                continue;
            done[j] = 1;
            uvs[j] = bs.surface.project( V3( d.mesh->points[verts[j]] ), uvs[i] );
            queue.push_back( j );
        }
    }
    for ( size_t i = 0; i < verts.size(); ++i )
        uvs[i] = done[i] ? bs.surface.project( pts[i], uvs[i] ) : bs.project( pts[i] );
    return uvs;
}

/// fits the surfaces of all regions simultaneously for them to meet in the boundary vertices: the surface of every region with unmet vertices
/// is fitted again (keeping its kind, and the number of control points of B-spline surface) to the vertices of the region,
/// where the unmet ones are taken with a large weight in given positions, which are the closest to all surfaces around them
void refitToMeet( Data& d, const Vector<Vector<FaceId>, RegionId>& faces, const Vector<V3, VertId>& pos, const VertBitSet& unmet )
{
    MR_TIMER;
    ParallelFor( d.regions, [&]( RegionId r )
    {
        auto& reg = d.regions[r];
        if ( reg.facetOf || faces[r].empty() )
            return;
        const auto verts = d.vertsOf( faces[r] );
        if ( std::none_of( verts.begin(), verts.end(), [&]( VertId v ) { return unmet.test( v ); } ) )
            return;
        Vector<V3> pts;
        pts.reserve( verts.size() );
        for ( VertId v : verts )
            pts.push_back( unmet.test( v ) ? pos[v] : V3( d.mesh->points[v] ) );
        // the refinement of the surfaces takes no weights
        auto repeated = [&]
        {
            auto res = pts;
            for ( size_t i = 0; i < verts.size(); ++i )
                if ( unmet.test( verts[i] ) )
                    res.resize( res.size() + cUnmetWeight - 1, pts[i] );
            return res;
        };
        if ( auto* plane = std::get_if<Plane3d>( &reg.surf ) )
        {
            PointAccumulator acc;
            for ( size_t i = 0; i < pts.size(); ++i )
                acc.addPoint( pts[i], unmet.test( verts[i] ) ? cUnmetWeight : 1 );
            const auto fit = acc.getBestPlane();
            if ( !std::isfinite( fit.d ) || !( fit.n.lengthSq() > 0 ) )
                return;
            *plane = dot( fit.n, plane->n ) < 0 ? -fit : fit;
        }
        else if ( auto* cyl = std::get_if<Cylinder3d>( &reg.surf ) )
            *cyl = refineCylinder( repeated(), *cyl, SIZE_MAX );
        else if ( auto* cone = std::get_if<Cone3d>( &reg.surf ) )
            *cone = refineCone( repeated(), *cone, SIZE_MAX );
        else if ( auto* sphere = std::get_if<Sphere3d>( &reg.surf ) )
            *sphere = refineSphere( repeated(), *sphere, SIZE_MAX );
        else if ( auto* torus = std::get_if<Torus3d>( &reg.surf ) )
            *torus = refineTorus( repeated(), *torus, SIZE_MAX );
        else if ( auto* bs = std::get_if<std::shared_ptr<const FittedBSplineSurface>>( &reg.surf ) )
        {
            const auto& old = **bs;
            auto uvs = parametrize( d, r, old, verts, pts );
            Vector<double> weights;
            weights.reserve( pts.size() + old.grid.size() );
            for ( VertId v : verts )
                weights.push_back( unmet.test( v ) ? cUnmetWeight : 1 );
            // the points of the old surface with a small weight keep the new one near it where there are no vertices
            const size_t numVerts = pts.size();
            for ( int i = 0; i < old.gridSize; ++i )
                for ( int j = 0; j < old.gridSize; ++j )
                {
                    pts.push_back( old.grid[size_t( i ) * old.gridSize + j] );
                    uvs.push_back( old.gridUV( i, j ) );
                    weights.push_back( 0.01 );
                }
            const BSplineSurfaceFitSettings fitSettings{ .numU = old.surface.numU(), .numV = old.surface.numV(), .weights = &weights };
            std::optional<BSplineSurface> fit;
            for ( int it = 0; it < 3; ++it )
            {
                if ( fit )
                    for ( size_t i = 0; i < numVerts; ++i )
                        uvs[i] = fit->project( pts[i], uvs[i], 4 );
                auto next = fitBSplineSurface( pts, uvs, fitSettings );
                if ( !next )
                    break;
                fit = std::move( next );
            }
            if ( !fit )
                return;
            auto res = std::make_shared<FittedBSplineSurface>();
            res->surface = std::move( *fit );
            res->buildGrid( old.gridSize );
            for ( VertId v : verts )
                res->maxError = std::max( res->maxError, std::sqrt( res->distanceSq( V3( d.mesh->points[v] ) ) ) );
            if ( !std::isfinite( res->maxError ) )
                return;
            reg.surf = std::shared_ptr<const FittedBSplineSurface>( std::move( res ) );
        }
        double sumSq = 0;
        reg.maxDist = 0;
        for ( VertId v : verts )
        {
            const double dist = std::abs( signedDistance( reg.surf, V3( d.mesh->points[v] ) ) );
            sumSq += sqr( dist );
            reg.maxDist = std::max( reg.maxDist, dist );
        }
        reg.rms = std::sqrt( sumSq / double( verts.size() ) );
    } );
}

} //anonymous namespace

void snapBoundaries( Data& d )
{
    MR_TIMER;
    const auto& topology = d.topology();
    Vector<BdVert> bv;
    for ( VertId v : topology.getValidVerts() )
    {
        BdVert b{ .v = v };
        for ( EdgeId e : orgRing( topology, v ) )
        {
            if ( d.isBoundary( e ) )
                b.nbrs.push_back( topology.dest( e ) );
            // the plane of a single triangle is defined by its vertices after they are moved
            const RegionId r = d.regionOf( topology.left( e ) );
            if ( r && !d.regions[r].facetOf && std::find( b.regions.begin(), b.regions.end(), r ) == b.regions.end() )
                b.regions.push_back( r );
        }
        if ( !b.nbrs.empty() )
            bv.push_back( std::move( b ) );
    }

    // the selected edges go along the mesh, and zigzag around the curves where the surfaces meet;
    // the zigzags remain after snapping where the surfaces are nearly tangent, so the boundaries are smoothed:
    // the inner vertices of the chains between two regions move toward their neighbours (the boundaries of the mesh stay)
    Vector<V3, VertId> pos, next = d.pts;
    Vector<double, VertId> snapErr( d.pts.size(), 0.0 );
    auto snap = [&]
    {
        pos = d.pts;
        for ( int round = 0; round < 6; ++round )
        {
            if ( round > 0 )
                for ( int it = 0; it < 3; ++it )
                {
                    ParallelFor( size_t( 0 ), bv.size(), [&]( size_t i )
                    {
                        const auto& b = bv[i];
                        next[b.v] = b.nbrs.size() == 2 && b.regions.size() == 2 ? ( 2.0 * pos[b.v] + pos[b.nbrs[0]] + pos[b.nbrs[1]] ) / 4.0 : pos[b.v];
                    } );
                    std::swap( pos, next );
                }
            ParallelFor( size_t( 0 ), bv.size(), [&]( size_t i )
            {
                snapErr[bv[i].v] = snapPoint( pos[bv[i].v], d, bv[i].regions );
            } );
        }
        return *std::max_element( snapErr.begin(), snapErr.end() );
    };

    // surfaces fitted separately do not meet where they are nearly tangent (e.g. the pieces of one smooth surface), or in a vertex with more than
    // three of them, and then the curves between the faces are not on their surfaces; so the surfaces are fitted again together with such vertices,
    // while it makes the largest distance from a vertex to the surfaces around it smaller
    const auto faces = d.facesOfRegions();
    VertBitSet unmet( topology.vertSize() );
    double bestErr = snap();
    auto bestRegions = d.regions;
    auto bestPos = pos;
    d.snapErr = snapErr;
    for ( int refit = 0; refit < cMaxRefits && bestErr > d.edgeTol; ++refit )
    {
        for ( const auto& b : bv )
            if ( snapErr[b.v] > d.edgeTol )
                unmet.set( b.v );
        refitToMeet( d, faces, pos, unmet );
        const double err = snap();
        if ( !( err < bestErr ) )
            break;
        bestErr = err;
        bestRegions = d.regions;
        bestPos = pos;
        d.snapErr = snapErr;
    }
    d.regions = std::move( bestRegions );
    d.pts = std::move( bestPos );

    for ( auto& r : d.regions )
    {
        if ( !r.facetOf )
            continue;
        const auto t = topology.getTriVerts( r.facetOf );
        auto& plane = std::get<Plane3d>( r.surf );
        const V3 n = cross( d.pts[t[1]] - d.pts[t[0]], d.pts[t[2]] - d.pts[t[0]] );
        if ( n.lengthSq() > 0 )
            plane.n = n.normalized();
        plane.d = dot( plane.n, ( d.pts[t[0]] + d.pts[t[1]] + d.pts[t[2]] ) / 3.0 );
    }
}

} //namespace MeshToStep

Expected<MeshToStepStats> saveMeshAsStep( const Mesh& mesh, const UndirectedEdgeBitSet& faceBoundaries, std::ostream& out,
    const MeshToStepSettings& settings )
{
    MR_TIMER;
    if ( mesh.topology.numValidFaces() <= 0 )
        return unexpected( "Mesh is empty" );
    auto d = MeshToStep::makeData( mesh, faceBoundaries, settings );
    if ( !( d.diag > 0 ) )
        return unexpected( "Mesh is degenerate" );
    if ( auto fitted = MeshToStep::fitRegions( d, subprogress( settings.progress, 0.0f, 0.8f ) ); !fitted )
        return unexpected( std::move( fitted.error() ) );
    MeshToStep::snapBoundaries( d );
    if ( !reportProgress( settings.progress, 0.9f ) )
        return unexpectedOperationCanceled();
    std::string name;
    for ( char c : settings.name )
        name += c == '\'' || c == '\\' || (unsigned char)c < 32 ? '_' : c;
    const auto res = MeshToStep::writeBRep( d, name, out );
    if ( !out )
        return unexpected( "Stream write error" );
    reportProgress( settings.progress, 1.0f );
    return res;
}

Expected<MeshToStepStats> saveMeshAsStep( const Mesh& mesh, const UndirectedEdgeBitSet& faceBoundaries, const std::filesystem::path& file,
    const MeshToStepSettings& settings )
{
    std::ofstream out( file, std::ofstream::binary );
    if ( !out )
        return unexpected( "Cannot open file for writing " + utf8string( file ) );
    return saveMeshAsStep( mesh, faceBoundaries, out, settings );
}

} //namespace MR
