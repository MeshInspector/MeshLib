#include <MRMesh/MRMeshSmoothSurfaces.h>
#include <MRMesh/MRConstants.h>
#include <MRMesh/MRCylinder.h>
#include <MRMesh/MRFittedBSplineSurface.h>
#include <MRMesh/MRMakePlane.h>
#include <MRMesh/MRMakeSphereMesh.h>
#include <MRMesh/MRMesh.h>
#include <MRMesh/MRMeshBuilder.h>
#include <MRMesh/MRMeshComponents.h>
#include <MRMesh/MRMeshSubdivide.h>
#include <MRMesh/MRTorus.h>
#include <gtest/gtest.h>
#include <cmath>
#include <cstdint>

namespace MR
{

TEST( MRMesh, FitSmoothSurfaces )
{
    // regions separated by the sharp edges
    const auto cyl = makeCylinder( 1.0f, 3.0f, 32 );
    const auto [cylRegions, numCylRegions] = MeshComponents::getAllComponentsMapBySharpEdges( cyl );
    EXPECT_EQ( numCylRegions, 3 );
    auto res = fitSmoothSurfaces( cyl, cylRegions );
    ASSERT_TRUE( res.has_value() );
    ASSERT_EQ( res->size(), 3 );
    int planes = 0, cylinders = 0;
    for ( const auto& s : *res )
    {
        EXPECT_LT( s.maxDist, 1e-5f );
        if ( std::holds_alternative<Plane3d>( s.surface ) )
            ++planes;
        else if ( const auto* c = std::get_if<Cylinder3d>( &s.surface ) )
        {
            ++cylinders;
            EXPECT_NEAR( c->radius, 1, 1e-5 );
            EXPECT_NEAR( c->length, 3, 1e-5 );
            EXPECT_NEAR( std::abs( c->direction().z ), 1, 1e-6 );
            const Vector3d p( 2, 0, c->center().z );
            EXPECT_NEAR( signedDistance( s.surface, p ), 1, 1e-5 );
            EXPECT_NEAR( ( surfaceNormal( s.surface, p ) - Vector3d( 1, 0, 0 ) ).length(), 0, 1e-5 );
        }
    }
    EXPECT_EQ( planes, 2 );
    EXPECT_EQ( cylinders, 1 );

    // a single region gets the same surface
    for ( RegionId r( 0 ); r < res->endId(); ++r )
    {
        FaceBitSet region( cyl.topology.faceSize() );
        for ( FaceId f : cyl.topology.getValidFaces() )
            region.set( f, cylRegions[f] == r );
        const auto single = fitSmoothSurface( { cyl, &region } );
        ASSERT_TRUE( single.has_value() );
        EXPECT_EQ( *single, (*res)[r] );
    }
    const FaceBitSet empty;
    EXPECT_FALSE( fitSmoothSurface( { cyl, &empty } ).has_value() );

    // the faces with invalid region ids are ignored
    auto partRegions = cylRegions;
    for ( auto& r : partRegions )
        if ( r == RegionId( 0 ) )
            r = RegionId();
    const auto part = fitSmoothSurfaces( cyl, partRegions );
    ASSERT_TRUE( part.has_value() );
    ASSERT_EQ( part->size(), 3 );
    EXPECT_EQ( std::get<Plane3d>( part->front().surface ).n, Vector3d() );
    EXPECT_EQ( ( *part )[RegionId( 1 )], ( *res )[RegionId( 1 )] );
    EXPECT_EQ( ( *part )[RegionId( 2 )], ( *res )[RegionId( 2 )] );

    // the cone with the apex in the origin, the angle of 45 degrees and the height of 1
    const auto coneMesh = makeOpenCone( 1.0f, 0.0f, 1.0f, 32 );
    const auto coneFit = fitSmoothSurface( coneMesh );
    ASSERT_TRUE( coneFit.has_value() );
    const auto* cone = std::get_if<Cone3d>( &coneFit->surface );
    ASSERT_TRUE( cone );
    EXPECT_LT( cone->center().length(), 1e-4 );
    EXPECT_NEAR( cone->direction().z, 1, 1e-4 );
    EXPECT_NEAR( cone->angle, PI / 4, 0.01 );
    EXPECT_NEAR( cone->height, 1, 1e-4 );

    // all vertices are noisy, as in a scanned mesh
    auto sphere = makeUVSphere( 1.0f, 32, 32 );
    for ( VertId v : sphere.topology.getValidVerts() )
        sphere.points[v] += 0.01f * Vector3f( std::sin( 12.9898f * float( v ) ), std::sin( 78.233f * float( v ) ), std::sin( 37.719f * float( v ) ) );
    res = fitSmoothSurfaces( sphere, Face2RegionMap( sphere.topology.faceSize(), RegionId( 0 ) ) );
    ASSERT_TRUE( res.has_value() );
    ASSERT_EQ( res->size(), 1 );
    const auto* s = std::get_if<Sphere3d>( &res->front().surface );
    ASSERT_TRUE( s );
    EXPECT_NEAR( s->radius, 1, 0.01 );
    EXPECT_LT( s->center.length(), 0.01 );
    EXPECT_LT( res->front().rms, 0.02f );

    const auto torusMesh = makeTorus( 2.0f, 0.5f, 32, 32 );
    res = fitSmoothSurfaces( torusMesh, Face2RegionMap( torusMesh.topology.faceSize(), RegionId( 0 ) ) );
    ASSERT_TRUE( res.has_value() );
    const auto* t = std::get_if<Torus3d>( &res->front().surface );
    ASSERT_TRUE( t );
    EXPECT_NEAR( t->majorRadius, 2, 0.01 );
    EXPECT_NEAR( t->minorRadius, 0.5, 0.01 );

    // far from the origin
    auto farTorus = torusMesh;
    for ( auto& p : farTorus.points )
        p += Vector3f( 1000, 2000, 3000 );
    const auto farFit = fitSmoothSurface( farTorus );
    ASSERT_TRUE( farFit.has_value() );
    const auto* ft = std::get_if<Torus3d>( &farFit->surface );
    ASSERT_TRUE( ft );
    EXPECT_NEAR( ( ft->center - Vector3d( 1000, 2000, 3000 ) ).length(), 0, 0.01 );
    EXPECT_NEAR( ft->majorRadius, 2, 0.01 );
    EXPECT_NEAR( ft->minorRadius, 0.5, 0.01 );

    // freeform surface: no analytic surface is close, so a B-spline is fitted with given threshold
    auto wave = makePlane();
    subdivideMesh( wave, { .maxEdgeLen = 0.05f, .maxEdgeSplits = 100000 } );
    for ( auto& p : wave.points )
        p.z = 0.1f * std::sin( 4 * p.x ) * std::cos( 3 * p.y );
    const Face2RegionMap waveRegions( wave.topology.faceSize(), RegionId( 0 ) );
    res = fitSmoothSurfaces( wave, waveRegions, { .bsplineThreshold = 1e-3f } );
    ASSERT_TRUE( res.has_value() );
    const auto* bs = std::get_if<std::shared_ptr<const FittedBSplineSurface>>( &res->front().surface );
    ASSERT_TRUE( bs && *bs );
    EXPECT_LT( res->front().maxDist, 3e-3f );
    EXPECT_NEAR( (*bs)->maxError, res->front().maxDist, 1e-6 );

    res = fitSmoothSurfaces( wave, waveRegions, { .bsplineThreshold = 1e-3f, .allowBSplines = false } );
    ASSERT_TRUE( res.has_value() );
    EXPECT_FALSE( std::holds_alternative<std::shared_ptr<const FittedBSplineSurface>>( res->front().surface ) );

    // the default threshold: the lower median of the distances is the one of the flat half, so the wavy half gets a B-spline
    auto halfWave = makePlane();
    subdivideMesh( halfWave, { .maxEdgeLen = 0.05f, .maxEdgeSplits = 100000 } );
    for ( auto& p : halfWave.points )
        p.z = p.x > 0 ? 0.1f * std::sin( 4 * p.x ) * std::cos( 3 * p.y ) : 0.0f;
    Face2RegionMap halves( halfWave.topology.faceSize() );
    for ( FaceId f : halfWave.topology.getValidFaces() )
        halves[f] = RegionId( halfWave.triCenter( f ).x > 0 ? 1 : 0 );
    res = fitSmoothSurfaces( halfWave, halves );
    ASSERT_TRUE( res.has_value() );
    ASSERT_EQ( res->size(), 2 );
    EXPECT_TRUE( std::holds_alternative<Plane3d>( res->front().surface ) );
    EXPECT_TRUE( std::holds_alternative<std::shared_ptr<const FittedBSplineSurface>>( res->back().surface ) );

    // the simplest surface if more complex ones are required to be much closer
    res = fitSmoothSurfaces( wave, waveRegions, { .allowBSplines = false, .minRmsReduction = 1e3f } );
    ASSERT_TRUE( res.has_value() );
    EXPECT_TRUE( std::holds_alternative<Plane3d>( res->front().surface ) );

    // single region: B-spline only with given threshold
    const auto single = fitSmoothSurface( wave, { .bsplineThreshold = 1e-3f } );
    ASSERT_TRUE( single.has_value() );
    EXPECT_TRUE( std::holds_alternative<std::shared_ptr<const FittedBSplineSurface>>( single->surface ) );
    EXPECT_LT( single->maxDist, 3e-3f );
    const auto analytic = fitSmoothSurface( wave );
    ASSERT_TRUE( analytic.has_value() );
    EXPECT_FALSE( std::holds_alternative<std::shared_ptr<const FittedBSplineSurface>>( analytic->surface ) );

    // cancellation inside the fitting of B-spline surface, even if the callback returns false only once
    auto cancelOnce = [&]( float after )
    {
        return [after, calls = 0]( float p ) mutable { return !( p >= after && ++calls == 2 ); };
    };
    EXPECT_FALSE( fitSmoothSurface( wave, { .bsplineThreshold = 1e-3f }, cancelOnce( 0.1f ) ).has_value() );
    EXPECT_FALSE( fitSmoothSurfaces( wave, waveRegions, { .bsplineThreshold = 1e-3f }, cancelOnce( 0.5f ) ).has_value() );
}

TEST( MRMesh, FitSmoothSurfacesNoisy )
{
    auto noise = []( VertId v, float a )
    {
        return a * Vector3f( std::sin( 12.9898f * float( v ) ), std::sin( 78.233f * float( v ) ), std::sin( 37.719f * float( v ) ) );
    };

    // a noisy cylinder with vertices inside its side, enough for the parallel computations and the subsampling;
    // not many more, since the refinement of the cone takes all its iterations on them
    auto cyl = makeOpenCylinder( 1.0f, -1.0f, 1.0f, 64 );
    subdivideMesh( cyl, { .maxEdgeLen = 0.1f, .maxEdgeSplits = 100000 } );
    EXPECT_GT( cyl.topology.numValidVerts(), 2000 );
    EXPECT_GT( cyl.topology.numValidFaces(), 4096 );
    for ( VertId v : cyl.topology.getValidVerts() )
    {
        auto& p = cyl.points[v];
        const Vector2f r = Vector2f( p.x, p.y ).normalized();
        p = Vector3f( r.x, r.y, p.z ) + noise( v, 0.01f );
    }
    const auto cylFit = fitSmoothSurface( cyl );
    ASSERT_TRUE( cylFit.has_value() );
    const auto* c = std::get_if<Cylinder3d>( &cylFit->surface );
    ASSERT_TRUE( c );
    EXPECT_NEAR( c->radius, 1, 0.01 );
    EXPECT_NEAR( std::abs( c->direction().z ), 1, 1e-3 );

    // a small bump on a plane is not a part of a cylinder or a torus cut on one side only, but a cone with the apex in the bump is fine
    auto bumpy = makePlane();
    subdivideMesh( bumpy, { .maxEdgeLen = 0.03f, .maxEdgeSplits = 100000 } );
    for ( auto& p : bumpy.points )
        p.z = 0.05f * std::exp( -( sqr( p.x ) + sqr( p.y ) ) / 0.01f );
    FaceBitSet bump( bumpy.topology.faceSize() );
    for ( FaceId f : bumpy.topology.getValidFaces() )
        bump.set( f, bumpy.triCenter( f ).z > 0.01f );
    const auto bumpFit = fitSmoothSurface( { bumpy, &bump } );
    ASSERT_TRUE( bumpFit.has_value() );
    EXPECT_FALSE( std::holds_alternative<Cylinder3d>( bumpFit->surface ) );
    EXPECT_FALSE( std::holds_alternative<Torus3d>( bumpFit->surface ) );
    EXPECT_LT( bumpFit->rms, 2e-3f );

    // uncorrelated values in [-1, 1], the same on all platforms
    auto hashNoise = []( int n )
    {
        std::uint32_t h = std::uint32_t( n + 1 ) * 2654435761u;
        h ^= h >> 15;
        h *= 2246822519u;
        h ^= h >> 13;
        return float( h & 0xFFFF ) / 32767.5f - 1;
    };
    // noisy flat strips of 8 vertices: more complex surfaces pass closer to their vertices only due to their parameters
    int planes = 0;
    for ( int k = 0; k < 10; ++k )
    {
        Mesh strip;
        for ( int i = 0; i < 4; ++i )
            for ( int j = 0; j < 2; ++j )
                strip.points.emplace_back( float( i ), float( j ), 0.1f * hashNoise( 8 * k + 2 * i + j ) );
        Triangulation t;
        for ( int i = 0; i < 3; ++i )
        {
            t.push_back( { VertId( 2 * i ), VertId( 2 * i + 2 ), VertId( 2 * i + 1 ) } );
            t.push_back( { VertId( 2 * i + 1 ), VertId( 2 * i + 2 ), VertId( 2 * i + 3 ) } );
        }
        strip.topology = MeshBuilder::fromTriangles( t );
        const auto stripFit = fitSmoothSurface( strip );
        ASSERT_TRUE( stripFit.has_value() );
        if ( std::holds_alternative<Plane3d>( stripFit->surface ) )
            ++planes;
        else // too few vertices for other types
            EXPECT_TRUE( std::holds_alternative<Sphere3d>( stripFit->surface ) );
    }
    EXPECT_GE( planes, 8 ); // 9 with MSVC

    // coarse fillets of 3 segments across, 8 vertices: the cylinder passes through them exactly, as the sphere does through the two rings
    for ( float len : { 0.5f, 5.0f } )
    {
        Mesh fillet;
        for ( int i = 0; i < 4; ++i )
            for ( int j = 0; j < 2; ++j )
                fillet.points.emplace_back( std::cos( PI_F / 6 * float( i ) ), std::sin( PI_F / 6 * float( i ) ), len * float( j ) );
        Triangulation t;
        for ( int i = 0; i < 3; ++i )
        {
            t.push_back( { VertId( 2 * i ), VertId( 2 * i + 2 ), VertId( 2 * i + 1 ) } );
            t.push_back( { VertId( 2 * i + 1 ), VertId( 2 * i + 2 ), VertId( 2 * i + 3 ) } );
        }
        fillet.topology = MeshBuilder::fromTriangles( t );
        const auto filletFit = fitSmoothSurface( fillet );
        ASSERT_TRUE( filletFit.has_value() );
        const auto* fc = std::get_if<Cylinder3d>( &filletFit->surface );
        ASSERT_TRUE( fc );
        EXPECT_NEAR( fc->radius, 1, 1e-5 );
        EXPECT_NEAR( std::abs( fc->direction().z ), 1, 1e-5 );
        EXPECT_NEAR( fc->length, len, 1e-5 );
    }

    // noisy part of a sphere
    auto sphere = makeUVSphere( 1.0f, 64, 64 );
    FaceBitSet cap( sphere.topology.faceSize() );
    for ( FaceId f : sphere.topology.getValidFaces() )
        cap.set( f, sphere.triCenter( f ).z > 0.7f );
    for ( VertId v : sphere.topology.getValidVerts() )
        sphere.points[v] += noise( v, 0.005f );
    const auto capFit = fitSmoothSurface( { sphere, &cap } );
    ASSERT_TRUE( capFit.has_value() );
    const auto* cs = std::get_if<Sphere3d>( &capFit->surface );
    ASSERT_TRUE( cs );
    EXPECT_NEAR( cs->radius, 1, 0.05 );

    // noisy band of a cone
    auto cone = makeOpenCone( 1.0f, 0.0f, 1.0f, 64 );
    // no flips, which can cut the apex
    subdivideMesh( cone, { .maxEdgeLen = 0.1f, .maxEdgeSplits = 100000, .maxDeviationAfterFlip = 0 } );
    FaceBitSet band( cone.topology.faceSize() );
    for ( FaceId f : cone.topology.getValidFaces() )
        band.set( f, cone.triCenter( f ).z > 0.3f );
    for ( VertId v : cone.topology.getValidVerts() )
    {
        auto& p = cone.points[v];
        const Vector2f r = Vector2f( p.x, p.y ).normalized();
        p = Vector3f( p.z * r.x, p.z * r.y, p.z ) + noise( v, 0.003f );
    }
    const auto bandFit = fitSmoothSurface( { cone, &band } );
    ASSERT_TRUE( bandFit.has_value() );
    const auto* bc = std::get_if<Cone3d>( &bandFit->surface );
    ASSERT_TRUE( bc );
    EXPECT_NEAR( bc->angle, PI / 4, 0.02 );
}

TEST( MRMesh, SmoothSurfaceDistances )
{
    // the signs and the normals: positive outside or along the normal
    const Sphere3d sphere( Vector3d(), 1 );
    EXPECT_NEAR( signedDistance( sphere, Vector3d( 0, 0, 2 ) ), 1, 1e-12 );
    EXPECT_NEAR( signedDistance( sphere, Vector3d( 0, 0, 0.5 ) ), -0.5, 1e-12 );
    EXPECT_NEAR( ( surfaceNormal( sphere, Vector3d( 0, 0, 2 ) ) - Vector3d( 0, 0, 1 ) ).length(), 0, 1e-12 );

    const Torus3d torus( Vector3d(), Vector3d( 0, 0, 1 ), 2, 0.5 );
    EXPECT_NEAR( signedDistance( torus, Vector3d( 3, 0, 0 ) ), 0.5, 1e-12 );
    EXPECT_NEAR( signedDistance( torus, Vector3d( 2, 0, 0.25 ) ), -0.25, 1e-12 );
    EXPECT_NEAR( ( surfaceNormal( torus, Vector3d( 3, 0, 0 ) ) - Vector3d( 1, 0, 0 ) ).length(), 0, 1e-12 );

    // the apex in the origin, the axis along z, 45 degrees
    const Cone3d cone( Line3d( Vector3d(), Vector3d( 0, 0, 1 ) ), PI / 4, 1 );
    EXPECT_NEAR( signedDistance( cone, Vector3d( 2, 0, 1 ) ), std::sqrt( 0.5 ), 1e-12 );
    EXPECT_NEAR( signedDistance( cone, Vector3d( 0, 0, 1 ) ), -std::sqrt( 0.5 ), 1e-12 );
    EXPECT_NEAR( signedDistance( cone, Vector3d( 0, 0, -1 ) ), 1, 1e-12 ); // behind the apex
    EXPECT_NEAR( signedDistance( cone, Vector3d( 1, 0, -2 ) ), std::sqrt( 5.0 ), 1e-12 );
    const double h = std::sqrt( 0.5 );
    EXPECT_NEAR( ( surfaceNormal( cone, Vector3d( 2, 0, 1 ) ) - Vector3d( h, 0, -h ) ).length(), 0, 1e-12 );
    EXPECT_NEAR( ( surfaceNormal( cone, Vector3d( 0, 0, -1 ) ) - Vector3d( 0, 0, -1 ) ).length(), 0, 1e-12 );
    EXPECT_NEAR( surfaceNormal( cone, Vector3d( 0, 0, 1 ) ).length(), 1, 1e-12 ); // on the axis

    // B-spline surface of the wave, the normals of its triangles are along z
    auto wave = makePlane();
    subdivideMesh( wave, { .maxEdgeLen = 0.05f, .maxEdgeSplits = 100000 } );
    for ( auto& p : wave.points )
        p.z = 0.1f * std::sin( 4 * p.x ) * std::cos( 3 * p.y );
    const auto fit = fitSmoothSurface( wave, { .bsplineThreshold = 1e-3f } );
    ASSERT_TRUE( fit.has_value() );
    ASSERT_TRUE( std::holds_alternative<std::shared_ptr<const FittedBSplineSurface>>( fit->surface ) );
    // the top of the wave, where its normal is along z, and the curvature radius is larger than the distances
    const Vector3d top( PI / 8, 0, 0.1 + 0.5 );
    EXPECT_NEAR( signedDistance( fit->surface, top ), 0.5, 0.01 );
    EXPECT_NEAR( signedDistance( fit->surface, Vector3d( PI / 8, 0, 0.1 - 0.5 ) ), -0.5, 0.01 );
    EXPECT_GT( surfaceNormal( fit->surface, top ).z, 0.99 );
    // beyond the border of the surface the distance is not just the component along the normal
    EXPECT_GT( std::abs( signedDistance( fit->surface, Vector3d( 3, 0, 0 ) ) ), 2 );

    // no B-spline surface for a region with two boundary loops
    FaceBitSet ring( wave.topology.faceSize() );
    for ( FaceId f : wave.topology.getValidFaces() )
        ring.set( f, Vector2f( wave.triCenter( f ).x, wave.triCenter( f ).y ).length() > 0.2f );
    const auto ringFit = fitSmoothSurface( { wave, &ring }, { .bsplineThreshold = 1e-3f } );
    ASSERT_TRUE( ringFit.has_value() );
    EXPECT_FALSE( std::holds_alternative<std::shared_ptr<const FittedBSplineSurface>>( ringFit->surface ) );
}

} //namespace MR
