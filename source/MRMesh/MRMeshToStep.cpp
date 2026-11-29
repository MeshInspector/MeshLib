#include "MRMeshToStep.h"
#include "MRMeshToStepData.hpp"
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
#include <cmath>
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

void snapBoundaries( Data& d )
{
    MR_TIMER;
    const auto& topology = d.topology();
    struct BdVert
    {
        VertId v;
        Vector<RegionId> regions; ///< around the vertex
        Vector<VertId> nbrs;      ///< connected with this one by boundary edges
    };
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
    auto pos = d.pts, next = d.pts;
    d.snapErr.assign( d.pts.size(), 0.0 );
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
            d.snapErr[bv[i].v] = snapPoint( pos[bv[i].v], d, bv[i].regions );
        } );
    }
    d.pts = std::move( pos );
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
