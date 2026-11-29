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
#include "MRStringConvert.h"
#include "MRSymMatrix3.h"
#include "MRTimer.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <map>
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
    const auto& topology = mesh.topology;
    d.nf = int( topology.lastValidFace() ) + 1;
    d.pts.resize( mesh.points.size() );
    for ( int v = 0; v < (int)d.pts.size(); ++v )
        d.pts[v] = V3( mesh.points[VertId( v )] );
    d.tris.assign( d.nf, Tri{ -1, -1, -1 } );
    d.nbr.assign( d.nf, Tri{ -1, -1, -1 } );
    d.normals.resize( d.nf );
    d.centers.resize( d.nf );
    d.areas.resize( d.nf, 0.0 );
    Box3d box;
    for ( FaceId f : topology.getValidFaces() )
    {
        EdgeId e = topology.edgeWithLeft( f );
        for ( int i = 0; i < 3; ++i )
        {
            d.tris[f][i] = topology.org( e );
            d.nbr[f][i] = topology.right( e ).valid() ? int( topology.right( e ) ) : -1;
            e = topology.prev( e.sym() );
        }
        const V3& a = d.pts[d.tris[f][0]];
        const V3& b = d.pts[d.tris[f][1]];
        const V3& c = d.pts[d.tris[f][2]];
        const V3 n = cross( b - a, c - a );
        const double len = n.length();
        d.areas[f] = len / 2;
        d.normals[f] = len > 0 ? n / len : V3();
        d.centers[f] = ( a + b + c ) / 3.0;
        box.include( a );
        box.include( b );
        box.include( c );
    }
    d.diag = box.valid() ? box.diagonal() : 0;
    d.tol = settings.tolerance;
    d.edgeTol = 1e-6 * d.diag;

    const auto [regMap, numRegions] = MeshComponents::getAllComponentsMap( mesh, MeshComponents::PerEdge, &faceBoundaries );
    d.sub.assign( d.nf, -1 );
    for ( FaceId f : topology.getValidFaces() )
        d.sub[f] = regMap[f];
    d.regions.resize( numRegions );
    return d;
}

namespace
{

/// moves the point to the closest one lying on all the surfaces (approximately if they are nearly tangent);
/// \return the maximum distance from the moved point to the surfaces
double snapPoint( V3& p, const Data& d, const Vector<int>& regions )
{
    // Gauss-Newton steps minimizing the sum of squared distances to the surfaces;
    // the pseudoinverse makes the step of the smallest length: no move along the surfaces,
    // and only along the common normal of nearly tangent surfaces, which keeps the point between them
    for ( int it = 0; it < 30; ++it )
    {
        SymMatrix3d jtj;
        V3 jtf;
        for ( int r : regions )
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
    for ( int r : regions )
        res = std::max( res, std::abs( normalDistance( d.regions[r].surf, p ) ) );
    return res;
}

/// a region enclosed by one other region needs a closed curve where their surfaces meet near its boundary;
/// if there is no such curve, e.g. for a bump of a scanned plane fitted by another plane, which meets the enclosing plane along a line,
/// the boundary vertices move far when snapped to both surfaces, and every triangle of the region becomes a face of its own instead,
/// together with the islands inside the region; faceted regions and islands do not count as enclosing ones
void facetUnboundedRegions( Data& d, Vector<Vector<int>>& faces )
{
    Vector<char> faceted( faces.size(), 0 );
    auto facet = [&]( int r )
    {
        for ( int f : faces[r] )
        {
            Region t;
            t.surf = Plane3d::fromDirAndPt( d.normals[f], d.centers[f] );
            t.facetOf = f;
            d.sub[f] = (int)d.regions.size();
            d.regions.push_back( t );
            faces.push_back( { f } );
            faceted.push_back( 1 );
        }
        faces[r].clear();
        d.regions[r] = {};
    };
    for ( bool changed = true; changed; )
    {
        changed = false;
        // the regions around every region, not counting faceted ones; -1 for the boundary of the mesh
        Vector<std::set<int>> around( faces.size() );
        for ( int r = 0; r < (int)faces.size(); ++r )
            for ( int f : faces[r] )
                for ( int g : d.nbr[f] )
                    if ( g < 0 )
                        around[r].insert( -1 );
                    else if ( d.sub[g] != r && !faceted[d.sub[g]] )
                        around[r].insert( d.sub[g] );
        auto isIslandOf = [&]( int s, int r ) { return around[s].size() == 1 && *around[s].begin() == r; };
        for ( int r = 0; r < (int)around.size(); ++r )
        {
            if ( faces[r].empty() || faceted[r] )
                continue;
            int nbr = -1;
            bool enclosed = true;
            for ( int s : around[r] )
            {
                if ( s >= 0 && isIslandOf( s, r ) )
                    continue;
                if ( s < 0 || nbr >= 0 )
                    enclosed = false;
                nbr = s;
            }
            if ( !enclosed || nbr < 0 )
                continue;
            const Vector<int> both{ r, nbr };
            double maxMove = 0;
            for ( int f : faces[r] )
                for ( int i = 0; i < 3; ++i )
                    if ( const int g = d.nbr[f][i]; g >= 0 && d.sub[g] == nbr )
                    {
                        V3 p = d.pts[d.tris[f][i]];
                        snapPoint( p, d, both );
                        maxMove = std::max( maxMove, ( p - d.pts[d.tris[f][i]] ).length() );
                    }
            if ( maxMove <= 2 * d.tol )
                continue;
            for ( int s = 0; s < (int)around.size(); ++s )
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
    Face2RegionMap face2region( d.nf );
    for ( int f = 0; f < d.nf; ++f )
        if ( d.valid( f ) )
            face2region[FaceId( f )] = RegionId( d.sub[f] );
    auto fits = fitSmoothSurfaces( *d.mesh, face2region, { .bsplineThreshold = float( d.tol ) }, cb );
    if ( !fits )
        return unexpected( std::move( fits.error() ) );
    assert( fits->size() == d.regions.size() );
    for ( int r = 0; r < (int)d.regions.size(); ++r )
    {
        const auto& fit = ( *fits )[RegionId( r )];
        d.regions[r] = { .surf = fit.surface, .rms = fit.rms, .maxDist = fit.maxDist };
    }

    auto faces = d.facesOfRegions();
    if ( !( d.tol > 0 ) )
    {
        // the noise of the mesh as fitSmoothSurfaces estimates it, but from the selected surfaces including B-spline ones
        Vector<double> rms;
        for ( int r = 0; r < (int)d.regions.size(); ++r )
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
    struct BdVert
    {
        int v = -1;
        Vector<int> regions;  ///< around the vertex
        Vector<int> nbrs;     ///< indices of the boundary vertices connected with this one by boundary edges
    };
    Vector<BdVert> bv;
    std::map<int, int> index;
    auto bdVert = [&]( int v ) -> BdVert&
    {
        auto [it, inserted] = index.insert( { v, (int)bv.size() } );
        if ( inserted )
            bv.push_back( { .v = v } );
        return bv[it->second];
    };
    for ( int f = 0; f < d.nf; ++f )
    {
        if ( !d.valid( f ) )
            continue;
        for ( int i = 0; i < 3; ++i )
        {
            const int g = d.nbr[f][i];
            if ( g >= 0 && d.sub[g] == d.sub[f] )
                continue;
            const int u = d.tris[f][i], v = d.tris[f][( i + 1 ) % 3];
            for ( int w : { u, v } )
            {
                // the plane of a single triangle is defined by its vertices after they are moved
                auto& rs = bdVert( w ).regions;
                if ( d.regions[d.sub[f]].facetOf < 0 && std::find( rs.begin(), rs.end(), d.sub[f] ) == rs.end() )
                    rs.push_back( d.sub[f] );
            }
            const int iu = index[u], iv = index[v];
            for ( auto [a, b] : { std::pair{ iu, iv }, std::pair{ iv, iu } } )
                if ( std::find( bv[a].nbrs.begin(), bv[a].nbrs.end(), b ) == bv[a].nbrs.end() )
                    bv[a].nbrs.push_back( b );
        }
    }

    // the selected edges go along the mesh, and zigzag around the curves where the surfaces meet;
    // the zigzags remain after snapping where the surfaces are nearly tangent, so the boundaries are smoothed:
    // the inner vertices of the chains between two regions move toward their neighbours (the boundaries of the mesh stay)
    Vector<V3> pos( bv.size() ), next( bv.size() );
    for ( size_t i = 0; i < bv.size(); ++i )
        pos[i] = d.pts[bv[i].v];
    Vector<double> residual( bv.size(), 0.0 );
    for ( int round = 0; round < 6; ++round )
    {
        if ( round > 0 )
            for ( int it = 0; it < 3; ++it )
            {
                ParallelFor( size_t( 0 ), bv.size(), [&]( size_t i )
                {
                    const auto& b = bv[i];
                    next[i] = b.nbrs.size() == 2 && b.regions.size() == 2 ? ( 2.0 * pos[i] + pos[b.nbrs[0]] + pos[b.nbrs[1]] ) / 4.0 : pos[i];
                } );
                std::swap( pos, next );
            }
        ParallelFor( size_t( 0 ), bv.size(), [&]( size_t i )
        {
            residual[i] = snapPoint( pos[i], d, bv[i].regions );
        } );
    }
    d.snapErr.assign( d.pts.size(), 0.0 );
    for ( size_t i = 0; i < bv.size(); ++i )
    {
        d.pts[bv[i].v] = pos[i];
        d.snapErr[bv[i].v] = residual[i];
    }
    for ( auto& r : d.regions )
    {
        if ( r.facetOf < 0 )
            continue;
        const auto& t = d.tris[r.facetOf];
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
