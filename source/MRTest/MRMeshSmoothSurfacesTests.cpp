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

    // a noisy cylinder with vertices inside its side
    auto cyl = makeOpenCylinder( 1.0f, -1.0f, 1.0f, 64 );
    subdivideMesh( cyl, { .maxEdgeLen = 0.1f, .maxEdgeSplits = 100000 } );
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

    // noisy flat strips of 8 vertices: more complex surfaces pass closer to their vertices only due to their parameters
    int planes = 0;
    for ( int k = 0; k < 10; ++k )
    {
        Mesh strip;
        for ( int i = 0; i < 4; ++i )
            for ( int j = 0; j < 2; ++j )
                strip.points.emplace_back( float( i ), float( j ), 0.1f * std::sin( 12.9898f * float( 8 * k + 2 * i + j + 1 ) ) );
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
    EXPECT_GE( planes, 5 );
}

} //namespace MR
