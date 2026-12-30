#include <MRMesh/MRMeshBoolean.h>
#include <MRMesh/MRBooleanOperation.h>
#include <MRMesh/MRMesh.h>
#include <MRMesh/MRMeshBuilder.h>
#include <MRMesh/MRTorus.h>
#include <MRMesh/MRCube.h>
#include <MRMesh/MRBox.h>
#include <MRMesh/MRMatrix3.h>
#include <MRMesh/MRAffineXf3.h>
#include <MRMesh/MRRegionBoundary.h>
#include <MRMesh/MRMakeSphereMesh.h>
#include <MRMesh/MRNextUpDown.h>
#include <MRMesh/MRMeshCollide.h>
#include <MRMesh/MRMeshCollidePrecise.h>
#include <MRMesh/MRMeshFixer.h>
#include <MRMesh/MRRingIterator.h>
#include <MRMesh/MREdgeIterator.h>
#include <MRMesh/MRIntersectionContour.h>
#include <MRMesh/MRContoursCut.h>
#include <MRMesh/MRAABBTree.h>
#include <MRMesh/MRMeshComponents.h>
#include <MRMesh/MRConstants.h>
#include <MRMesh/MRRegularGridMesh.h>
#include <MRMesh/MRMakePlane.h>
#include <MRMesh/MREmbedTerrainStructure.h>
#include <MRMesh/MRMeshProject.h>
#include <MRMesh/MRUniteManyMeshes.h>
#include <MRMesh/MRMovementBuildBody.h>
#include <MRMesh/MRFixSelfIntersections.h>
#include <MRMesh/MRClosestPointInTriangle.h>
#include <MRMesh/MRLineSegm.h>
#include <MRPch/MRSuppressWarning.h>
#include <gtest/gtest.h>
#include <algorithm>
#include <tbb/global_control.h>
#include <random>
#include <tuple>

namespace MR
{

TEST( MRMesh, MeshBoolean )
{
    Mesh meshA = makeTorus( 1.1f, 0.5f, 8, 8 );
    Mesh meshB = makeTorus( 1.0f, 0.2f, 8, 8 );
    meshB.transform( AffineXf3f::linear( Matrix3f::rotation( Vector3f::plusZ(), Vector3f::plusY() ) ) );

    const float shiftStep = 0.2f;
    const float angleStep = PI_F;/* *1.0f / 3.0f*/;
    const std::array<Vector3f, 3> baseAxis{Vector3f::plusX(),Vector3f::plusY(),Vector3f::plusZ()};
    for ( int maskTrans = 0; maskTrans < 8; ++maskTrans )
    {
        for ( int maskRot = 0; maskRot < 8; ++maskRot )
        {
            for ( float shift = 0.01f; shift < 0.2f; shift += shiftStep )
            {
                Vector3f shiftVec;
                for ( int i = 0; i < 3; ++i )
                    if ( maskTrans & ( 1 << i ) )
                        shiftVec += shift * baseAxis[i];
                for ( float angle = PI_F * 0.01f; angle < PI_F * 7.0f / 18.0f; angle += angleStep )
                {
                    Matrix3f rotation;
                    for ( int i = 0; i < 3; ++i )
                        if ( maskRot & ( 1 << i ) )
                            rotation = Matrix3f::rotation( baseAxis[i], angle ) * rotation;

                    AffineXf3f xf;
                    xf = AffineXf3f::translation( shiftVec ) * AffineXf3f::linear( rotation );

                    EXPECT_TRUE( boolean( meshA, meshB, BooleanOperation::Union, &xf ).valid() );
                    EXPECT_TRUE( boolean( meshB, meshA, BooleanOperation::Intersection, &xf ).valid() );
                }
            }
        }
    }
}


static Mesh makeBox( const Vector3f& min, const Vector3f& max )
{
    Box3f box;
    box.include( min );
    box.include( max );
    return makeCube( box.size(), box.min );
}

// Union of two not intersecting meshes must keep both of them,
// whatever the order of the arguments and the transformation of the second mesh are
static void expectUnionKeepsBoth( const Mesh& meshA, const Mesh& meshB )
{
    const double expected = meshA.volume() + meshB.volume();
    const auto xf = AffineXf3f::translation( { 7.3f, -2.1f, 0.6f } ) *
        AffineXf3f::linear( Matrix3f::rotation( Vector3f( 1.f, 2.f, 3.f ).normalized(), 0.7f ) );

    for ( bool swapped : { false, true } )
    {
        const Mesh& m0 = swapped ? meshB : meshA;
        const Mesh& m1 = swapped ? meshA : meshB;

        const auto res = boolean( m0, m1, BooleanOperation::Union );
        ASSERT_TRUE( res.valid() );
        EXPECT_NEAR( res.mesh.volume(), expected, 1e-3 * expected );

        Mesh m1xf = m1;
        m1xf.transform( xf.inverse() );
        const auto resXf = boolean( m0, m1xf, BooleanOperation::Union, &xf );
        ASSERT_TRUE( resXf.valid() );
        EXPECT_NEAR( resXf.mesh.volume(), expected, 1e-3 * expected );
    }
}

// all four overloads of boolean, keeping or consuming each mesh, give the same result, also with the precut output of either mesh,
// which leaves that mesh uncut, and in force mode; a kept mesh is not changed and gets the tree of the whole mesh
TEST( MRMesh, BooleanKeptAndConsumedMeshes )
{
    // without cached trees, and they get none below
    const Mesh cube = makeCube();
    const Mesh sphere = makeSphere( { .radius = 0.4f, .numMeshVertices = 100 } );
    const AffineXf3f xf = AffineXf3f::translation( Vector3f( 0.5f, 0.4f, 0.3f ) );
    enum Mode { Default, PreCutA, PreCutB, ForceCut };
    struct Run
    {
        BooleanResult res;
        BooleanPreCutResult pre;
    };
    for ( auto op : { BooleanOperation::Union, BooleanOperation::Intersection, BooleanOperation::DifferenceAB, BooleanOperation::DifferenceBA,
        BooleanOperation::InsideA, BooleanOperation::OutsideB } )
    {
        for ( Mode mode : { Default, PreCutA, PreCutB, ForceCut } )
        {
            const auto run = [&] ( bool keepA, bool keepB )
            {
                Run r;
                const BooleanParameters params{ .rigidB2A = &xf, .outPreCutA = mode == PreCutA ? &r.pre : nullptr,
                    .outPreCutB = mode == PreCutB ? &r.pre : nullptr, .forceCut = mode == ForceCut };
                Mesh a = cube, b = sphere;
                r.res = keepA ? ( keepB ? boolean( a, b, op, params ) : boolean( a, std::move( b ), op, params ) )
                              : ( keepB ? boolean( std::move( a ), b, op, params ) : boolean( std::move( a ), std::move( b ), op, params ) );
                if ( keepA )
                {
                    EXPECT_TRUE( a.getAABBTreeNotCreate() );
                    EXPECT_TRUE( a == cube );
                }
                if ( keepB )
                {
                    EXPECT_TRUE( b.getAABBTreeNotCreate() );
                    EXPECT_TRUE( b == sphere );
                }
                return r;
            };
            const Run ref = run( true, true );
            ASSERT_TRUE( ref.res.valid() ) << ref.res.errorString;
            const bool preCut = mode == PreCutA || mode == PreCutB;
            EXPECT_EQ( ref.res.mesh.topology.numValidFaces() > 0, !preCut );
            EXPECT_EQ( ref.pre.mesh.topology.numValidFaces() > 0, preCut );

            for ( auto [keepA, keepB] : { std::pair{ false, false }, std::pair{ true, false }, std::pair{ false, true } } )
            {
                const Run r = run( keepA, keepB );
                ASSERT_TRUE( r.res.valid() ) << r.res.errorString;
                EXPECT_TRUE( r.res.mesh == ref.res.mesh );
                EXPECT_TRUE( r.pre.mesh == ref.pre.mesh );
                EXPECT_EQ( r.pre.intersections.size(), ref.pre.intersections.size() );
            }
        }
    }
}

// the boxes touch one another by the plane z = -41.50188 and no triangle of one crosses another,
// so the distance from any face of meshA there is zero and its sign is defined by rounding errors only
TEST( MRMesh, BooleanTouchingMeshes )
{
    expectUnionKeepsBoth(
        makeBox( { 11.3763f, -0.418446f, -41.50188f }, { 19.5763f, 7.61f, -36.20188f } ),
        makeBox( { 10.0763f, -3.418446f, -47.60188f }, { 21.0763f, 9.61f, -41.50188f } ) );
}

// closed wedge with a sharp convex edge along Y in the origin, opening towards -X
static Mesh makeWedge( float length, float halfWidth, float halfAngle )
{
    const float h = length * std::tan( halfAngle );
    Mesh res;
    res.points = VertCoords{
        { 0.f, -halfWidth, 0.f }, { 0.f, halfWidth, 0.f },
        { -length, -halfWidth, h }, { -length, halfWidth, h },
        { -length, -halfWidth, -h }, { -length, halfWidth, -h } };
    const Triangulation t = {
        { 0_v, 1_v, 3_v }, { 0_v, 3_v, 2_v },
        { 0_v, 4_v, 5_v }, { 0_v, 5_v, 1_v },
        { 2_v, 3_v, 5_v }, { 2_v, 5_v, 4_v },
        { 0_v, 2_v, 4_v }, { 1_v, 5_v, 3_v } };
    res.topology = MeshBuilder::fromTriangles( t );
    return res;
}

// the boxes are beyond the sharp edge of the wedge, where the planes of the two faces of that edge
// are on the opposite sides of them, and only the convexity of the edge tells inside from outside
TEST( MRMesh, BooleanBeyondSharpEdge )
{
    const Mesh wedge = makeWedge( 10.f, 5.f, 10.f * PI_F / 180.f );
    ASSERT_EQ( wedge.topology.findNumHoles(), 0 );

    for ( float angle : { 0.f, 1.05f, 1.31f, -1.05f, -1.31f } )
    {
        const Vector3f c = 2.f * Vector3f( std::cos( angle ), 0.f, std::sin( angle ) );
        expectUnionKeepsBoth( makeBox( c - Vector3f::diagonal( 0.05f ), c + Vector3f::diagonal( 0.05f ) ), wedge );
    }
}

// getBooleanPoints must return the vertices of the mesh that boolean creates: the kept vertices of both meshes and the intersection points
TEST( MRMesh, GetBooleanPoints )
{
    const Mesh meshA = makeCube();
    // each cube has one corner inside the other one, and all triangles around it are cut
    const Mesh sameCube = makeCube( Vector3f::diagonal( 1.f ), Vector3f( -0.2f, -0.1f, 0.05f ) );
    // only one corner of meshA is outside
    Mesh bigCube = makeCube( Vector3f::diagonal( 4.f ), Vector3f( -3.4f, -1.f, -2.f ) );
    bigCube.transform( AffineXf3f::linear( Matrix3f::rotation( Vector3f::plusX(), Vector3f::diagonal( 1.f ) ) ) );

    const AffineXf3f xf( Matrix3f::rotation( Vector3f( 1.f, 2.f, 3.f ), 0.5f ), Vector3f( 0.1f, 0.2f, 0.3f ) );
    for ( const Mesh& cube : { sameCube, bigCube } )
        for ( const AffineXf3f* rigidB2A : { (const AffineXf3f*)nullptr, &xf } )
        {
            Mesh meshB = cube;
            if ( rigidB2A )
                meshB.transform( xf.inverse() ); // the same position of the meshes
            for ( int i = 0; i < int( BooleanOperation::Count ); ++i )
            {
                const auto op = BooleanOperation( i );
                const auto res = boolean( meshA, meshB, op, rigidB2A );
                ASSERT_TRUE( res.valid() );
                MR_SUPPRESS_WARNING_PUSH
                MR_SUPPRESS_WARNING( "-Wdeprecated-declarations", 4996 )
                const auto points = getBooleanPoints( meshA, meshB, op, rigidB2A );
                MR_SUPPRESS_WARNING_POP
                ASSERT_TRUE( points.has_value() );
                EXPECT_FALSE( points->intersectionPoints.empty() );
                EXPECT_EQ( points->meshAVerts.count() + points->meshBVerts.count() + points->intersectionPoints.size(),
                    size_t( res.mesh.topology.numValidVerts() ) ) << i;
                for ( const auto& p : points->intersectionPoints )
                    EXPECT_TRUE( std::any_of( begin( res.mesh.points ), end( res.mesh.points ),
                        [&] ( const Vector3f& v ) { return ( v - p ).length() < 1e-6f; } ) );
            }
        }
}

TEST( MRMesh, BooleanDisjointMeshes )
{
    expectUnionKeepsBoth(
        makeBox( { 0.f, 0.f, 0.f }, { 1.f, 1.f, 1.f } ),
        makeBox( { 5.f, 5.f, 5.f }, { 6.f, 6.f, 6.f } ) );
}

// open square of two triangles in the plane z = min.z with the normal +Z
static Mesh makeSquare( const Vector3f& min, float size )
{
    Mesh res;
    res.points = VertCoords{ min, min + Vector3f( size, 0.f, 0.f ), min + Vector3f( size, size, 0.f ), min + Vector3f( 0.f, size, 0.f ) };
    res.topology = MeshBuilder::fromTriangles( { { 0_v, 1_v, 2_v }, { 0_v, 2_v, 3_v } } );
    return res;
}

// a is behind the plane of b but projects on its boundary, so it is not inside of b, and union must keep it
TEST( MRMesh, BooleanBeyondOpenBoundary )
{
    const Mesh a = makeSquare( { 0.f, 0.f, 0.f }, 1.f );
    const Mesh b = makeSquare( { 100.f, 100.f, 10.f }, 1.f );
    EXPECT_FALSE( isInside( a, b ) );
    EXPECT_FALSE( isInside( b, a ) );
    // behind the plane of an open surface away from its boundary is still inside
    EXPECT_TRUE( isInside( makeSquare( { 40.f, 20.f, -1.f }, 1.f ), makeSquare( { 0.f, 0.f, 0.f }, 100.f ) ) );

    const auto xf = AffineXf3f::translation( { 7.3f, -2.1f, 0.6f } ) *
        AffineXf3f::linear( Matrix3f::rotation( Vector3f( 1.f, 2.f, 3.f ).normalized(), 0.7f ) );
    for ( bool swapped : { false, true } )
    {
        const Mesh& m0 = swapped ? b : a;
        const Mesh& m1 = swapped ? a : b;

        const auto res = boolean( m0, m1, BooleanOperation::Union );
        ASSERT_TRUE( res.valid() );
        EXPECT_EQ( res.mesh.topology.numValidFaces(), 4 );

        Mesh m1xf = m1;
        m1xf.transform( xf.inverse() );
        const auto resXf = boolean( m0, m1xf, BooleanOperation::Union, &xf );
        ASSERT_TRUE( resXf.valid() );
        EXPECT_EQ( resXf.mesh.topology.numValidFaces(), 4 );
    }
}

// a small sphere pierces a big triangle of the cube without crossing its edges (a lone contour), alone, so that nothing else
// cuts the triangle, or with another sphere crossing the edges of the same triangle, or in the hole of a torus lying in the plane
// of the triangle, which cuts it along two nested circles around the sphere's one; the cut connects the lone contours with the rest
// of the triangle, and the mapper maps the faces made of the triangle back to it
TEST( MRMesh, BooleanLoneContours )
{
    const Mesh cube = makeCube( Vector3f::diagonal( 4.f ), Vector3f::diagonal( -2.f ) );
    Mesh lone = makeSphere( { .radius = 0.2f, .numMeshVertices = 200 } );
    lone.transform( AffineXf3f::translation( Vector3f( 1.f, -0.4f, 2.f ) ) );
    Mesh crossing = makeSphere( { .radius = 0.3f, .numMeshVertices = 300 } );
    crossing.transform( AffineXf3f::translation( Vector3f( 0.f, 0.f, 2.f ) ) );
    Mesh both = lone;
    both.addMesh( crossing );
    // the torus cuts the triangle along circles of radii about 0.4 and 0.8, and the small sphere in its hole along one of radius 0.15,
    // around a point 1.13 or more from the sides; the torus is a little above the plane z = 2, which its inner circle of vertices would be in otherwise
    Mesh islands = makeTorus( 0.6f, 0.2f, 16, 8 );
    islands.transform( AffineXf3f::translation( Vector3f( 0.8f, -0.8f, 2.01f ) ) );
    Mesh inner = makeSphere( { .radius = 0.15f, .numMeshVertices = 100 } );
    inner.transform( AffineXf3f::translation( Vector3f( 0.8f, -0.8f, 2.f ) ) );
    islands.addMesh( inner );
    const auto xf = AffineXf3f::translation( Vector3f( 0.3f, -0.2f, 0.25f ) ) *
        AffineXf3f::linear( Matrix3f::rotation( Vector3f( 1.f, 2.f, 3.f ).normalized(), 0.7f ) );
    // the triangle of the lone contours on the top z = 2 of the cube, below its diagonal y = x
    const FaceId loneFace = findProjection( Vector3f( 1.f, -0.4f, 2.f ), cube ).proj.face;
    ASSERT_TRUE( loneFace.valid() );

    // every face of a result comes from a valid face of one input; the faces in the plane of the triangle strictly inside it come from it,
    // and those from it are inside it or on its sides
    auto checkMapper = [&] ( const BooleanResult& r, const BooleanResultMapper& mapper, const Mesh& a, const Mesh& b, bool cubeIsA )
    {
        const auto mapA = mapper.getNew2OldFaceMap( BooleanResultMapper::MapObject::A );
        const auto mapB = mapper.getNew2OldFaceMap( BooleanResultMapper::MapObject::B );
        const float eps = 1e-4f;
        int numInside = 0;
        for ( auto f : r.mesh.topology.getValidFaces() )
        {
            const auto fa = f < mapA.size() ? mapA[f] : FaceId();
            const auto fb = f < mapB.size() ? mapB[f] : FaceId();
            EXPECT_NE( fa.valid(), fb.valid() );
            EXPECT_TRUE( fa ? a.topology.hasFace( fa ) : b.topology.hasFace( fb ) );
            const bool fromLone = ( cubeIsA ? fa : fb ) == loneFace;
            const auto c = r.mesh.triCenter( f );
            // the slivers along the contours have no reliable normal, while the other faces of the spheres there are nearly vertical
            if ( std::abs( c.z - 2.f ) < eps && r.mesh.area( f ) > 1e-6 && std::abs( r.mesh.normal( f ).z ) > 0.99f
                && c.y < c.x - eps && c.x < 2.f - eps && c.y > -2.f + eps )
            {
                EXPECT_TRUE( fromLone );
                ++numInside;
            }
            if ( fromLone )
            {
                EXPECT_TRUE( std::abs( c.z - 2.f ) < eps && c.y < c.x + eps && c.x < 2.f + eps && c.y > -2.f - eps );
            }
        }
        EXPECT_GT( numInside, 0 );
    };

    for ( const Mesh* spheres : { &lone, &both, &islands } )
    {
        const double tol = 1e-5 * ( cube.volume() + spheres->volume() );
        for ( bool swap : { false, true } )
        {
            for ( const AffineXf3f* rigidB2A : { (const AffineXf3f*)nullptr, &xf } )
            {
                // rigidB2A moves the second mesh back in place
                const Mesh& a = swap ? *spheres : cube;
                Mesh b = swap ? cube : *spheres;
                if ( rigidB2A )
                    b.transform( rigidB2A->inverse() );
                BooleanResultMapper interMapper, uniMapper, diffMapper;
                const auto inter = boolean( a, b, BooleanOperation::Intersection, rigidB2A, &interMapper );
                const auto uni = boolean( a, b, BooleanOperation::Union, rigidB2A, &uniMapper );
                const auto diff = boolean( a, b, BooleanOperation::DifferenceAB, rigidB2A, &diffMapper );
                ASSERT_TRUE( inter.valid() ) << inter.errorString;
                ASSERT_TRUE( uni.valid() ) << uni.errorString;
                ASSERT_TRUE( diff.valid() ) << diff.errorString;
                for ( const auto* r : { &inter, &uni, &diff } )
                    EXPECT_EQ( r->mesh.topology.findNumHoles(), 0 );
                // an island left in its triangle would make a separate component; the components of the intersection are the lower halves
                // of the spheres and of the torus, which do not touch one another
                EXPECT_EQ( MeshComponents::getNumComponents( uni.mesh ), 1 );
                EXPECT_EQ( MeshComponents::getNumComponents( inter.mesh ), spheres == &lone ? 1 : 2 );
                EXPECT_NEAR( uni.mesh.volume() + inter.mesh.volume(), a.volume() + b.volume(), tol );
                EXPECT_NEAR( diff.mesh.volume() + inter.mesh.volume(), a.volume(), tol );
                checkMapper( inter, interMapper, a, b, !swap );
                checkMapper( uni, uniMapper, a, b, !swap );
                checkMapper( diff, diffMapper, a, b, !swap );
            }
        }
    }
}

// the precut output of the mesh that the operation does not cut (A for InsideB, B for InsideA) takes it only after the cut
// of the other mesh, which sorts its intersections by that mesh itself, not by a copy; here the cut of the cube connects
// a lone contour, whose exact points are made of the vertices of the sphere
TEST( MRMesh, BooleanPreCutOfUncutMesh )
{
    const Mesh cube = makeCube( Vector3f::diagonal( 4.f ), Vector3f::diagonal( -2.f ) );
    Mesh sphere = makeSphere( { .radius = 0.2f, .numMeshVertices = 200 } );
    sphere.transform( AffineXf3f::translation( Vector3f( 1.f, -0.4f, 2.f ) ) );

    for ( bool swap : { false, true } )
    {
        const Mesh& a = swap ? sphere : cube;
        const Mesh& b = swap ? cube : sphere;
        const auto op = swap ? BooleanOperation::InsideB : BooleanOperation::InsideA;
        const auto cubeObj = swap ? BooleanResultMapper::MapObject::B : BooleanResultMapper::MapObject::A;
        BooleanResultMapper fullMapper;
        const auto full = boolean( a, b, op, { .mapper = &fullMapper } );
        ASSERT_TRUE( full.valid() ) << full.errorString;
        EXPECT_TRUE( full.mesh.topology.checkValidity() );
        EXPECT_EQ( full.mesh.topology.findNumHoles(), 1 ); // the disc of the cube inside the sphere
        EXPECT_GT( full.mesh.topology.numValidFaces(), 0 );

        // with the precut output, through the const& overload and the Mesh&& one, the cube is cut as without it
        for ( bool rvalue : { false, true } )
        {
            BooleanPreCutResult preCut;
            BooleanResultMapper mapper;
            const BooleanParameters params{ .mapper = &mapper, .outPreCutA = swap ? &preCut : nullptr, .outPreCutB = swap ? nullptr : &preCut };
            const auto res = rvalue ? boolean( Mesh( a ), Mesh( b ), op, params ) : boolean( a, b, op, params );
            ASSERT_TRUE( res.valid() ) << res.errorString;
            EXPECT_TRUE( res.meshABadContourFaces.none() && res.meshBBadContourFaces.none() );
            EXPECT_TRUE( preCut.mesh == sphere );
            EXPECT_TRUE( mapper.getMaps( cubeObj ).cut2origin == fullMapper.getMaps( cubeObj ).cut2origin );
        }
    }
}

// the precut output of either mesh of an operation cutting both, or of both meshes at once, has what cutMesh needs for the boolean's
// exact cut: the cut of the precut mesh by its contours with sortData( the other mesh ) is the boolean's own one, here of a cube
// with a lone contour of a small sphere, as mesh A and as mesh B, also with a rotated rigidB2A, through both overloads (where the Mesh&&
// one copies no mesh: the cut of the other mesh sorts its intersections by the uncut one itself, and with both outputs nothing is cut)
TEST( MRMesh, BooleanPreCutExactCut )
{
    const Mesh cube = makeCube( Vector3f::diagonal( 4.f ), Vector3f::diagonal( -2.f ) );
    Mesh sphere = makeSphere( { .radius = 0.2f, .numMeshVertices = 200 } );
    sphere.transform( AffineXf3f::translation( Vector3f( 1.f, -0.4f, 2.f ) ) );
    const auto xf = AffineXf3f::translation( Vector3f( 0.3f, -0.2f, 0.25f ) ) *
        AffineXf3f::linear( Matrix3f::rotation( Vector3f( 1.f, 2.f, 3.f ).normalized(), 0.7f ) );
    const auto op = BooleanOperation::Intersection; // A is filled on the left of its cut, B on the right

    for ( bool swap : { false, true } )
    {
        for ( const AffineXf3f* rigidB2A : { (const AffineXf3f*)nullptr, &xf } )
        {
            // rigidB2A moves the second mesh back in place
            const Mesh& a = swap ? sphere : cube;
            Mesh b = swap ? cube : sphere;
            if ( rigidB2A )
                b.transform( rigidB2A->inverse() );
            BooleanResultMapper mapper;
            const auto full = boolean( a, b, op, { .rigidB2A = rigidB2A, .mapper = &mapper } );
            ASSERT_TRUE( full.valid() ) << full.errorString;

            for ( bool wantA : { true, false } )
            {
                for ( bool wantB : { true, false } )
                {
                    if ( !wantA && !wantB )
                        continue;
                    for ( bool rvalue : { false, true } )
                    {
                        BooleanPreCutResult preA, preB;
                        const BooleanParameters params{ .rigidB2A = rigidB2A, .outPreCutA = wantA ? &preA : nullptr, .outPreCutB = wantB ? &preB : nullptr };
                        const auto res = rvalue ? boolean( Mesh( a ), Mesh( b ), op, params ) : boolean( a, b, op, params );
                        ASSERT_TRUE( res.valid() ) << res.errorString;
                        for ( bool isA : { true, false } )
                        {
                            if ( !( isA ? wantA : wantB ) )
                                continue;
                            SCOPED_TRACE( std::string( swap ? "sphere is A" : "cube is A" ) + ( rigidB2A ? ", rigidB2A" : "" ) +
                                ( wantA && wantB ? ", both outputs" : "" ) + ( isA ? ", output A" : ", output B" ) + ( rvalue ? ", Mesh&&" : "" ) );
                            const auto& pre = isA ? preA : preB;
                            EXPECT_TRUE( pre.mesh == ( isA ? a : b ) );
                            EXPECT_EQ( pre.isMeshA, isA );
                            EXPECT_EQ( pre.meshAVertsNum, a.topology.vertSize() );
                            EXPECT_FALSE( pre.intersections.empty() );
                            EXPECT_EQ( pre.rigidB2A.has_value(), rigidB2A != nullptr );
                            if ( rigidB2A && pre.rigidB2A )
                            {
                                EXPECT_TRUE( *pre.rigidB2A == *rigidB2A );
                            }

                            Mesh cut = pre.mesh;
                            FaceMap new2Old;
                            const auto sortData = pre.sortData( isA ? b : a );
                            const auto cutRes = cutMesh( cut, pre.contours, { .sortData = &sortData, .new2OldMap = &new2Old,
                                .fillPart = isA ? CutMeshParameters::FillPart::Left : CutMeshParameters::FillPart::Right } );
                            EXPECT_TRUE( cutRes.fbsWithContourIntersections.none() );
                            EXPECT_TRUE( new2Old == mapper.getMaps( isA ? BooleanResultMapper::MapObject::A : BooleanResultMapper::MapObject::B ).cut2origin );
                        }
                    }
                }
            }
        }
    }
}

// checks the faces map of selfBoolean: a face of the result with an id of the input mesh is that face left whole, and the other faces
// are the parts of the input faces missing in the result; the parts of every input face make its area together, except for the faces
// eliminated before the cut, which have invalid entries and no parts
static void expectSelfBooleanFaceMap( const Mesh& mesh, const Mesh& res, const FaceMap& new2Old )
{
    ASSERT_EQ( new2Old.size(), res.topology.faceSize() );
    // the faces of the multiple edges, which selfBoolean may split, keeping the id of a face for one of its parts
    FaceBitSet split( mesh.topology.faceSize() );
    const auto multipleEdges = findMultipleEdges( mesh.topology ).value();
    for ( const auto& [u, v] : multipleEdges )
        for ( auto e : orgRing( mesh.topology, u ) )
            if ( mesh.topology.dest( e ) == v )
                for ( auto f : { mesh.topology.left( e ), mesh.topology.right( e ) } )
                    if ( f )
                        split.set( f );
    Vector<double, FaceId> partsArea( mesh.topology.faceSize(), 0. );
    for ( auto f : res.topology.getValidFaces() )
    {
        const auto old = new2Old[f];
        ASSERT_TRUE( mesh.topology.hasFace( old ) );
        EXPECT_TRUE( f < mesh.topology.faceSize() ? old == f : !res.topology.hasFace( old ) || split.test( old ) );
        partsArea[old] += res.area( f );
    }
    for ( auto f : mesh.topology.getValidFaces() )
        EXPECT_NEAR( partsArea[f], new2Old[f] ? mesh.area( f ) : 0, 1e-4 * mesh.area( f ) );
}

// selfBoolean of a mesh of two parts, a cube and a small sphere piercing a big triangle of it without crossing its edges
// (a lone contour); the parts are only reconnected along their intersection, so the result keeps the sum of their volumes
TEST( MRMesh, SelfBooleanLoneContour )
{
    Mesh mesh = makeCube( Vector3f::diagonal( 4.f ), Vector3f::diagonal( -2.f ) );
    Mesh sphere = makeSphere( { .radius = 0.2f, .numMeshVertices = 200 } );
    sphere.transform( AffineXf3f::translation( Vector3f( 1.f, -0.4f, 2.f ) ) );
    const double volume = mesh.volume() + sphere.volume();
    mesh.addMesh( sphere );
    ASSERT_FALSE( mesh.getAABBTreeNotCreate() );

    FaceMap new2Old;
    const auto res = selfBoolean( mesh, &new2Old );
    EXPECT_TRUE( mesh.getAABBTreeNotCreate() );
    ASSERT_TRUE( res.has_value() ) << res.error();
    EXPECT_TRUE( res->topology.checkValidity() );
    EXPECT_EQ( res->topology.findNumHoles(), 0 );
    EXPECT_NEAR( res->volume(), volume, 1e-5 * volume );
    expectSelfBooleanFaceMap( mesh, *res, new2Old );

    // a mesh without self-intersections stays as it is
    const auto same = selfBoolean( sphere, &new2Old );
    ASSERT_TRUE( same.has_value() ) << same.error();
    EXPECT_EQ( same->topology, sphere.topology );
    expectSelfBooleanFaceMap( sphere, *same, new2Old );
}

// open fan of three triangles around 0_v: the last one crosses the first one from the shared vertex 0_v to its boundary edge 3_v-4_v;
// the boundary walks from that edge reach 0_v and 2_v, vertices of the first triangle, so the open contour must not be closed through them;
// edge 3_v-4_v crosses the first triangle downward or upward, so the missing face is on the right of the contour's first edge or on the left of its last one
TEST( MRMesh, SelfBooleanContourToBoundary )
{
    for ( float z : { 0.5f, -0.5f } )
    {
        Mesh mesh;
        mesh.points = VertCoords
        {
            { 0.0f, 0.0f, 0.0f },
            { 1.0f, 0.0f, 0.0f },
            { 0.0f, 1.0f, 0.0f },
            { -0.2f, 0.6f, z },
            { 0.6f, 0.2f, -z }
        };
        Triangulation t =
        {
            { 0_v, 1_v, 2_v },
            { 0_v, 2_v, 3_v },
            { 0_v, 3_v, 4_v }
        };
        mesh.topology = MeshBuilder::fromTriangles( t );

        const auto res = selfBoolean( mesh );
        ASSERT_TRUE( res.has_value() ) << res.error();
        EXPECT_TRUE( res->topology.checkValidity() );
        // contours running out to the boundary are not cut yet
        EXPECT_EQ( res->topology.numValidFaces(), 3 );
        EXPECT_EQ( res->topology.numValidVerts(), 5 );
        for ( auto v : mesh.topology.getValidVerts() )
            EXPECT_LT( ( res->points[v] - mesh.points[v] ).length(), 1e-6f ); // only the round trip through integer coordinates
    }
}

// movement bodies of a circle along closed polylines with sharp turns: their self-intersections have folds and triple points
// (three sheets through one point, where their contours cross); selfBoolean reconnects the sheets along all of them, so that every
// component of the result bounds a region: its winding number is 0 or 1 (0 or -1 for a void) at the sample points off the surface
TEST( MRMesh, SelfBooleanNestedIntersections )
{
    const Contours3f trajectories =
    {
        { { -0.6f, 0.9f, 0.2f }, { 0.2f, 0.7f, -0.4f }, { 0, 0.1f, 0 }, { -0.5f, 0.7f, -0.4f }, { -0.6f, 0.9f, 0.2f } },
        { { 0, -0.9f, -0.3f }, { -0.8f, 0.7f, -0.3f }, { 0.8f, -0.3f, 0.4f }, { -0.6f, -0.3f, -0.2f }, { 0.9f, -0.2f, 0.3f }, { 0, -0.9f, -0.3f } },
        { { -0.3f, 0.9f, 0.1f }, { -0.5f, 0.4f, -0.2f }, { -0.9f, -0.9f, 0.2f }, { 0.1f, 0.4f, -0.2f }, { 0, -0.4f, 0.1f }, { -0.3f, 0.9f, 0.1f } },
        { { -0.8f, 0.5f, -0.2f }, { 0.6f, 0.6f, -0.4f }, { 0.7f, 1, 0 }, { 0.1f, 0.2f, -0.1f }, { 0.7f, -0.8f, 0.1f }, { -0.8f, 0.5f, -0.2f } }
    };
    Contour3f circle;
    for ( int i = 0; i < 16; ++i )
        circle.push_back( 0.15f * Vector3f( std::cos( i * PI_F / 8 ), std::sin( i * PI_F / 8 ), 0.f ) );
    circle.push_back( circle.front() );
    for ( const auto& trajectory : trajectories )
    {
        const Mesh mesh = makeMovementBuildBody( { circle }, { trajectory } );
        FaceMap new2Old;
        const auto res = selfBoolean( mesh, &new2Old );
        ASSERT_TRUE( res.has_value() ) << res.error();
        EXPECT_TRUE( res->topology.checkValidity() );
        EXPECT_EQ( res->topology.findNumHoles(), 0 );
        expectSelfBooleanFaceMap( mesh, *res, new2Old );

        const auto box = mesh.computeBoundingBox();
        const int n = 16;
        std::vector<Vector3f> samples;
        for ( int i = 0; i < n; ++i )
            for ( int j = 0; j < n; ++j )
                for ( int k = 0; k < n; ++k )
                    samples.push_back( box.min + mult( box.size(), Vector3f( i + 0.5f, j + 0.5f, k + 0.5f ) / float( n ) ) );
        for ( const auto& component : MeshComponents::getAllComponents( *res ) )
        {
            const Mesh part = res->cloneRegion( component );
            float minWinding = 0, maxWinding = 0;
            for ( const auto& p : samples )
            {
                const float w = part.calcFastWindingNumber( p );
                if ( std::abs( w - std::round( w ) ) > 0.2f )
                    continue; // near the surface
                minWinding = std::min( minWinding, std::round( w ) );
                maxWinding = std::max( maxWinding, std::round( w ) );
            }
            EXPECT_LE( maxWinding - minWinding, 1 );
        }
    }
}

// three overlapping spheres in one mesh, whose surfaces meet at two triple points, where their contours cross: the outer component
// of the result bounds the union of the spheres, and every component bounds a region of positive volume without crossing itself
TEST( MRMesh, SelfBooleanThreeSpheres )
{
    auto sphere = [] ( const Vector3f& center )
    {
        Mesh res = makeSphere( { .radius = 1.f, .numMeshVertices = 300 } );
        res.transform( AffineXf3f::translation( center ) );
        return res;
    };
    const Mesh a = sphere( { 0.f, 0.f, 0.f } ), b = sphere( { 1.03f, 0.02f, 0.05f } ), c = sphere( { 0.48f, 0.87f, -0.04f } );
    const auto ab = boolean( a, b, BooleanOperation::Union );
    ASSERT_TRUE( ab.valid() ) << ab.errorString;
    const auto uni = boolean( ab.mesh, c, BooleanOperation::Union );
    ASSERT_TRUE( uni.valid() ) << uni.errorString;

    Mesh mesh = a;
    mesh.addMesh( b );
    mesh.addMesh( c );
    FaceMap new2Old;
    const auto res = selfBoolean( mesh, &new2Old );
    ASSERT_TRUE( res.has_value() ) << res.error();
    EXPECT_TRUE( res->topology.checkValidity() );
    EXPECT_EQ( res->topology.findNumHoles(), 0 );
    expectSelfBooleanFaceMap( mesh, *res, new2Old );
    double maxVolume = 0;
    for ( const auto& component : MeshComponents::getAllComponents( *res ) )
    {
        EXPECT_TRUE( findSelfCollidingTriangles( { *res, &component } )->empty() );
        const double volume = res->volume( &component );
        EXPECT_GT( volume, 0 );
        maxVolume = std::max( maxVolume, volume );
    }
    // both are made of the same pieces of the same triangles, only the new vertices can be rounded differently (5e-11 here)
    EXPECT_NEAR( maxVolume, uni.mesh.volume(), 1e-8 * uni.mesh.volume() );
}

// segments of the contours that cross with their boxes apart: they end at mesh vertices, where the contour points are not the exact ones rounded
TEST( MRMesh, SelfBooleanCrossingAtVertices )
{
    const Triangulation t{ { 6_v, 3_v, 5_v }, { 5_v, 7_v, 6_v }, { 6_v, 2_v, 0_v }, { 0_v, 3_v, 6_v }, { 6_v, 7_v, 1_v }, { 1_v, 2_v, 6_v },
        { 4_v, 0_v, 2_v }, { 2_v, 1_v, 4_v }, { 3_v, 0_v, 4_v }, { 4_v, 5_v, 3_v }, { 4_v, 1_v, 7_v }, { 7_v, 5_v, 4_v } };
    const auto res = selfBoolean( Mesh::fromTriangles( {
        Vector3f{ 3, 1, 2 }, { 3, 1, 4 }, { 0, 0, 1 }, { 2, 0, 4 }, { 0, 4, 1 }, { 2, 1, 2 }, { 0, 1, 1 }, { 1, 0, 2 } }, t ) );
    ASSERT_TRUE( res.has_value() ) << res.error();
    EXPECT_TRUE( res->topology.checkValidity() );
    EXPECT_EQ( res->topology.findNumHoles(), 0 );
}

// a cube with two triangles of the same vertices and opposite orientations glued along all their edges through it, a closed part
// without volume, a copy of that part away from the cube, and a doubled hexagon through the cube: two fans of four triangles from
// its first vertex glued along its sides, whose fins appear one after another as those before them are eliminated; the crossings
// with the cube are alike for both sheets of a part, so no cut can resolve them: selfBoolean removes all these parts, which leaves
// the cube as it was, also turned inside out or flattened
TEST( MRMesh, SelfBooleanTwinTriangles )
{
    VertCoords points;
    Triangulation fan;
    for ( int i = 0; i < 6; ++i )
    {
        points.emplace_back( 1 + 0.5f * std::cos( float( i ) * PI_F / 3 ), 0.3f, 0.5f * std::sin( float( i ) * PI_F / 3 ) );
        if ( i >= 2 )
            fan.push_back( { 0_v, VertId( i - 1 ), VertId( i ) } );
    }
    Mesh hexagon = Mesh::fromTriangles( std::move( points ), fan );
    const Mesh sheet = hexagon;
    const auto border = trackRightBoundaryLoop( hexagon.topology, hexagon.topology.findHoleRepresentiveEdges()[0] );
    hexagon.addMeshPart( sheet, true, { border }, { border } );

    for ( bool flip : { false, true } )
    {
        for ( float zScale : { 1.f, 1e-3f } )
        {
            Mesh mesh = makeCube( Vector3f::diagonal( 2.f ), Vector3f::diagonal( -1.f ) );
            Mesh pillow = Mesh::fromTriangles( { Vector3f( 1.6f, -0.4f, 1.8f ), Vector3f( 0.3f, -1.3f, -0.9f ), Vector3f( 0.5f, 1.7f, -1.3f ) },
                { { 0_v, 1_v, 2_v }, { 0_v, 2_v, 1_v } } );
            mesh.addMesh( pillow );
            pillow.transform( AffineXf3f::translation( Vector3f( 10.f, 0.f, 0.f ) ) );
            mesh.addMesh( pillow );
            mesh.addMesh( hexagon );
            if ( flip )
                mesh.topology.flipOrientation();
            mesh.transform( AffineXf3f::linear( Matrix3f::scale( 1.f, 1.f, zScale ) ) );
            FaceMap new2Old;
            const auto res = selfBoolean( mesh, &new2Old );
            ASSERT_TRUE( res.has_value() ) << res.error() << " flip " << flip << " zScale " << zScale;
            EXPECT_TRUE( res->topology.checkValidity() );
            expectSelfBooleanFaceMap( mesh, *res, new2Old );
            EXPECT_EQ( res->topology.numValidFaces(), 12 );
            EXPECT_EQ( res->topology.findNumHoles(), 0 );
            EXPECT_NEAR( res->volume(), ( flip ? -8. : 8. ) * zScale, 1e-6 * 8 * zScale );
        }
    }
}

// two crossing spheres and an open square through both, whose side passes inside the first sphere: the contour of the square with that
// sphere runs out to the mesh boundary and is not cut, so the crossings of the other contours with it are split on one sheet only;
// selfBoolean reports that as an error and leaves the faces map as it was
TEST( MRMesh, SelfBooleanErrorKeepsFaceMap )
{
    Mesh mesh = makeSphere( { .radius = 1.f, .numMeshVertices = 100 } );
    Mesh second = makeSphere( { .radius = 0.7f, .numMeshVertices = 100 } );
    second.transform( AffineXf3f::translation( Vector3f( 1.2f, 0.f, 0.f ) ) );
    mesh.addMesh( second );
    mesh.addMesh( makeSquare( Vector3f( 0.3f, -2.f, 0.1f ), 4.f ) );

    FaceMap new2Old( 1, 5_f );
    EXPECT_FALSE( selfBoolean( mesh, &new2Old ).has_value() );
    EXPECT_EQ( new2Old, FaceMap( 1, 5_f ) );
}

// closed mesh of two parts (apexes 3_v and 6_v) stitched along their common boundary, which passes through all vertices of triangle 0_v, 2_v, 1_v
// of each part, so these two triangles share edges 0_v-2_v and 0_v-1_v, while their edges 1_v-2_v make a multiple edge
static Mesh makeMeshWithMultipleEdge()
{
    Mesh res;
    res.points = VertCoords
    {
        {0.0f,0.0f,0.0f},
        {-0.5f,1.0f,0.0f},
        {0.5f,1.0f,0.0f},
        {0.0f,1.5f,0.5f},
        {-1.0f,1.5f,0.0f},
        {1.0f,1.5f,0.0f}
    };
    Triangulation t =
    {
        { 0_v, 2_v, 1_v },
        { 1_v, 2_v, 3_v },
        { 3_v, 4_v, 1_v },
        { 2_v, 5_v, 3_v },
        { 3_v, 5_v, 4_v }
    };
    res.topology = MeshBuilder::fromTriangles( t );

    Mesh second = res;
    second.points[3_v] = { 0.0f,1.5f,-0.5f };
    auto border = trackRightBoundaryLoop( res.topology, res.topology.findHoleRepresentiveEdges()[0] );
    res.addMeshPart( second, true, { border }, { border } );
    return res;
}

TEST( MRMesh, BooleanMultipleEdgePropogationSort )
{
    const Mesh meshA = makeMeshWithMultipleEdge();

    auto meshB = makeCube( Vector3f::diagonal( 2.0f ) );
    meshB.transform( AffineXf3f::translation( Vector3f( -1.5f, -0.2f, -0.5f ) ) );


    for ( int i = 0; i<int( BooleanOperation::Count ); ++i )
    {
        EXPECT_TRUE( boolean( meshA, meshB, BooleanOperation( i ) ).valid() );
        EXPECT_TRUE( boolean( meshB, meshA, BooleanOperation( i ) ).valid() );
    }
}

// both edges of the multiple edge (see makeMeshWithMultipleEdge) cross a big triangle of the cube at one point inside it, on a lone contour
// that goes through this point twice, from the upper half of the lens to the lower one; the exact predicates of the cut tell apart the two
// crossings defined alike by the third vertices of the triangles of each edge, so every boolean and selfBoolean give valid closed meshes
// with the volumes of the halves of the lens on either side of the cube's side x = 0.1
TEST( MRMesh, BooleanMultipleEdgeThroughLoneFace )
{
    const Mesh lens = makeMeshWithMultipleEdge();
    const Mesh cube = makeCube( Vector3f::diagonal( 20.f ), Vector3f( 0.1f, -9.f, -0.6f ) );
    const double volCube = cube.volume(), volLens = lens.volume();
    EXPECT_NEAR( volCube, 8000., 1e-6 * 8000. );
    EXPECT_NEAR( volLens, 0.25, 1e-6 * 0.25 );
    for ( bool swap : { false, true } )
    {
        const Mesh& a = swap ? lens : cube;
        const Mesh& b = swap ? cube : lens;
        double vols[3] = {};
        // the volumes of the intersection and the union, and of the difference of the cube and the lens or the other way round
        const double expected[3] = { 0.100166672, 8000.149845, swap ? 0.1498333365 : 7999.899845 };
        for ( int i = 0; i < 3; ++i )
        {
            const auto op = std::array{ BooleanOperation::Intersection, BooleanOperation::Union, BooleanOperation::DifferenceAB }[i];
            const auto res = boolean( a, b, op );
            ASSERT_TRUE( res.valid() ) << res.errorString;
            EXPECT_TRUE( res.mesh.topology.checkValidity() );
            EXPECT_EQ( res.mesh.topology.findNumHoles(), 0 );
            vols[i] = res.mesh.volume();
            EXPECT_NEAR( vols[i], expected[i], 1e-6 * expected[i] );
        }
        const double volA = swap ? volLens : volCube, volB = swap ? volCube : volLens;
        EXPECT_NEAR( vols[1] + vols[0], volA + volB, 1e-6 * ( volA + volB ) );
        EXPECT_NEAR( vols[2], volA - vols[0], 1e-6 * ( volA + volB ) );
    }

    Mesh both = cube;
    both.addMesh( lens );
    // a side of the box crosses the contour of the lens next to its double triangles: the cut must sort by the mesh without them
    Mesh withBox = both;
    withBox.addMesh( makeCube( Vector3f( 3.f, 30.f, 21.f ), Vector3f( -1.4f, 1.1f, -9.f ) ) );
    for ( const Mesh& mesh : { both, withBox } )
    {
        FaceMap new2Old;
        const auto res = selfBoolean( mesh, &new2Old );
        ASSERT_TRUE( res.has_value() ) << res.error();
        EXPECT_TRUE( res->topology.checkValidity() );
        EXPECT_EQ( res->topology.findNumHoles(), 0 );
        EXPECT_NEAR( res->volume(), mesh.volume(), 1e-6 * mesh.volume() );
        expectSelfBooleanFaceMap( mesh, *res, new2Old );
    }
}

// two tetrahedra on the segment 0_v-1_v, joined crosswise along it into one closed sheet: each of its two edges there has a face of both,
// and the small tetrahedron is in the dihedral angle of the big one, so the sheets cross along the double edge, where the search sees
// no crossing until selfBoolean splits one of the edges; also with a slab crossing the double edge, where the contours of the slab
// with both sheets cross
TEST( MRMesh, SelfBooleanCrossingDoubleEdge )
{
    auto at = [] ( float degrees, float r ) { return Vector3f( r * std::cos( degrees * PI_F / 180 ), r * std::sin( degrees * PI_F / 180 ), 1.f ); };
    const Mesh tetrahedra = Mesh::fromTriangles( { { 0, 0, 0 }, { 0, 0, 2 }, at( 0, 1 ), at( 40, 0.3f ), at( 80, 0.3f ), at( 120, 1 ) },
        { { 0_v, 2_v, 1_v }, { 1_v, 4_v, 0_v }, { 0_v, 3_v, 1_v }, { 1_v, 5_v, 0_v }, { 0_v, 5_v, 2_v }, { 1_v, 2_v, 5_v }, { 0_v, 4_v, 3_v }, { 1_v, 3_v, 4_v } } );
    ASSERT_EQ( findMultipleEdges( tetrahedra.topology )->size(), 1 );
    Mesh pierced = tetrahedra;
    pierced.addMesh( makeCube( Vector3f( 2.f, 2.f, 0.2f ), Vector3f( -1.f, -1.f, 0.6f ) ) );
    Mesh withLens = makeMeshWithMultipleEdge(); // needs both fixes: its double triangles are eliminated, and the double edge is split
    withLens.transform( AffineXf3f::translation( Vector3f( 5.f, 0.f, 0.f ) ) );
    withLens.addMesh( tetrahedra );
    for ( const Mesh& mesh : { tetrahedra, pierced, withLens } )
    {
        FaceMap new2Old;
        const auto res = selfBoolean( mesh, &new2Old );
        ASSERT_TRUE( res.has_value() ) << res.error();
        EXPECT_TRUE( res->topology.checkValidity() );
        EXPECT_EQ( res->topology.findNumHoles(), 0 );
        expectSelfBooleanFaceMap( mesh, *res, new2Old );
    }
    // the tetrahedra apart: 0.3^2 * sin( 40 degrees ) / 3 and sqrt( 3 ) / 6
    const auto res = selfBoolean( tetrahedra );
    ASSERT_TRUE( res.has_value() ) << res.error();
    std::vector<double> volumes;
    for ( const auto& component : MeshComponents::getAllComponents( *res ) )
        volumes.push_back( res->volume( &component ) );
    std::sort( volumes.begin(), volumes.end() );
    ASSERT_EQ( volumes.size(), 2 );
    EXPECT_NEAR( volumes[0], 0.03 * std::sin( 40 * PI / 180 ), 1e-6 );
    EXPECT_NEAR( volumes[1], std::sqrt( 3. ) / 6, 1e-6 );

    EXPECT_EQ( selfBoolean( withLens )->topology.numValidFaces(), res->topology.numValidFaces() + 8 ); // the lens keeps 8 of its 10 faces
}

// the part of closed meshes left by findWindingBoundary has winding number 1 exactly where the winding number of the whole mesh is positive
TEST( MRMesh, FindWindingBoundary )
{
    auto findBoundary = [] ( const Mesh& mesh )
    {
        const auto converters = getVectorConverters( mesh );
        auto contours = orderSelfIntersectionContours( mesh.topology, findSelfCollidingEdgeTrisPrecise( mesh, converters.toInt ) );
        OneMeshContours meshContours;
        getOneMeshIntersectionContours( mesh, mesh, contours, &meshContours, nullptr, converters, nullptr, nullptr, true );
        for ( auto& c : contours )
            if ( !isClosed( c ) ) // meshContours have the vertices at both ends of it
            {
                c.insert( c.begin(), c.front() );
                c.push_back( c.back() );
            }
        const SortIntersectionsData sortData{ mesh, contours, converters.toInt, nullptr, 0, false };
        auto cut = mesh;
        FaceMap new2Old;
        const auto cutRes = cutMesh( cut, meshContours,
            { .sortData = &sortData, .new2OldMap = &new2Old, .forceFillMode = CutMeshParameters::ForceFill::SplitCrossings } );
        EXPECT_TRUE( cutRes.fbsWithContourIntersections.none() );
        cut.deleteFaces( cut.topology.getValidFaces() - findWindingBoundary( mesh, cut, cutRes.resultCut, new2Old, converters ) );
        return cut;
    };
    std::mt19937 rng;
    auto check = [&] ( Mesh mesh )
    {
        for ( int axis = 0; axis < 3; ++axis ) // the function treats the axes differently
        {
            const auto boundary = findBoundary( mesh );
            const auto box = mesh.computeBoundingBox();
            for ( int i = 0; i < 20; ++i )
            {
                Vector3f p;
                for ( int k = 0; k < 3; ++k )
                    p[k] = box.min[k] + ( box.max[k] - box.min[k] ) * float( rng() % 1000 ) / 1000;
                if ( findProjection( p, mesh ).distSq > 1e-6f ) // not on the surface
                {
                    EXPECT_NEAR( boundary.calcFastWindingNumber( p, FLT_MAX ), mesh.calcFastWindingNumber( p, FLT_MAX ) > 0.5f ? 1 : 0, 0.1f );
                }
            }
            for ( auto& p : mesh.points )
                p = Vector3f( p.y, p.z, p.x );
            mesh.invalidateCaches();
        }
    };
    auto join = [] ( const std::vector<Mesh>& meshes )
    {
        Mesh res;
        for ( const auto& m : meshes )
            res.addMesh( m );
        return res;
    };
    auto sphere = [] ( float r, const Vector3f& center = {} )
    {
        auto res = makeSphere( { .radius = r, .numMeshVertices = 300 } );
        res.transform( AffineXf3f::translation( center ) );
        return res;
    };
    auto cavity = [&] ( float r, const Vector3f& center = {} )
    {
        auto res = sphere( r, center );
        res.topology.flipOrientation();
        return res;
    };

    // without crossings: a solid in a solid in a cavity of a solid, and a cavity in a cavity outside of everything
    check( join( { sphere( 1 ), sphere( 1.5f ), cavity( 2 ), sphere( 2.5f ), cavity( 1, { 4, 0, 0 } ), cavity( 0.5f, { 4, 0, 0 } ) } ) );
    // three spheres in a cavity, whose contours cross
    check( join( { cavity( 3 ), sphere( 1 ), sphere( 1, { 1, 0, 0 } ), sphere( 1, { 0.5f, 0.8f, 0 } ) } ) );
    // a ring with a figure eight in its section crosses itself
    check( makeTorusWithSelfIntersections( 1, 0.3f, 32, 18 ) );

    // faces that partly coincide: of boxes with a common corner, and of boxes on opposite sides of a plane
    const auto box = makeCube( Vector3f::diagonal( 1 ), Vector3f() ), bigBox = makeCube( Vector3f::diagonal( 4 ), Vector3f() );
    check( join( { box, bigBox } ) );
    check( join( { bigBox, box } ) );
    check( join( { box, makeCube( Vector3f::diagonal( 1 ), Vector3f( 0, 0, 1 ) ) } ) );
    // a box in a bigger one at its side, which is nearer than a step of the integer coordinates
    auto nearBox = bigBox;
    for ( auto& p : nearBox.points )
        if ( p.y == 0 )
            p.y = 1e-10f;
    check( join( { makeCube( Vector3f::diagonal( 3 ), Vector3f( 0.5f, 0, 0.5f ) ), nearBox } ) );

    auto tetrahedron = [] ( VertCoords points ) { return Mesh::fromTriangles( std::move( points ), { { 0_v, 2_v, 1_v }, { 0_v, 1_v, 3_v }, { 1_v, 2_v, 3_v }, { 0_v, 3_v, 2_v } } ); };
    // a tetrahedron in the box touches its side by a vertex
    const auto touching = tetrahedron( { { 1, 0.5f, 0.5f }, { 0.1f, 0.1f, 0.1f }, { 0.1f, 0.9f, 0.1f }, { 0.1f, 0.5f, 0.9f } } );
    check( join( { touching, box } ) );
    check( join( { box, touching } ) );

    // a box with a ninth vertex out of a side by less than a step of the integer coordinates, or on an edge with a triangle without area,
    // and with all shifts of the vertex ids
    const Vector3f overSide( 1e-10f, 0.5f, 0.5f ), onEdge( 0, 0.5f, 0 );
    const auto cube = makeCube( Vector3f::diagonal( 1 ), Vector3f( -1, 0, 0 ) );
    auto splitSide = cube, splitAtEdge = cube;
    splitSide.splitEdge( findProjection( overSide, cube ).mtp( cube.topology ).onEdge( cube.topology ).e, overSide );
    splitAtEdge.splitFace( findProjection( onEdge, cube ).proj.face, onEdge );
    for ( const auto& split : { splitSide, splitAtEdge } )
        for ( int shift = 0; shift < 9; ++shift )
        {
            auto id = [&] ( VertId v ) { return VertId( ( v + shift ) % 9 ); };
            VertCoords points( 9 );
            for ( auto v : split.topology.getValidVerts() )
                points[id( v )] = split.points[v];
            auto tris = split.topology.getTriangulation();
            for ( auto& vs : tris )
                vs = { id( vs[0] ), id( vs[1] ), id( vs[2] ) };
            check( Mesh::fromTriangles( std::move( points ), tris ) );
        }

    // tetrahedra with small integer coordinates, solids or cavities by the order of their vertices, touch in all ways, and some are repeated
    for ( int i = 0; i < 20; ++i )
    {
        std::vector<Mesh> tetrahedra;
        while ( tetrahedra.size() < 4 )
        {
            VertCoords points( 4 );
            do
            {
                for ( auto& p : points )
                    p = { float( rng() % 3 ), float( rng() % 3 ), float( rng() % 3 ) };
            } while ( mixed( points[1_v] - points[0_v], points[2_v] - points[0_v], points[3_v] - points[0_v] ) == 0 );
            tetrahedra.push_back( tetrahedra.empty() || rng() % 4 ? tetrahedron( points ) : Mesh( tetrahedra.back() ) );
        }
        auto mesh = join( tetrahedra );
        check( mesh );
        mesh.transform( AffineXf3f::translation( Vector3f::diagonal( float( 1 << 17 ) ) ) ); // where a unit is 64 steps of float
        check( mesh );
    }
}

// the boundary of the union of solids without the cavities, which are components with negative volume
TEST( MRMesh, SelfBooleanWindingBoundary )
{
    auto sphere = [] ( float r, const Vector3f& center = {} )
    {
        auto res = makeSphere( { .radius = r, .numMeshVertices = 500 } );
        res.transform( AffineXf3f::translation( center ) );
        return res;
    };
    auto flipped = [] ( Mesh mesh )
    {
        mesh.topology.flipOrientation();
        return mesh;
    };
    auto combine = [] ( const Mesh& a, const Mesh& b, BooleanOperation operation )
    {
        auto res = boolean( a, b, operation );
        EXPECT_TRUE( res.valid() ) << res.errorString;
        return res.mesh;
    };
    auto unite = [&] ( const Mesh& a, const Mesh& b ) { return combine( a, b, BooleanOperation::Union ); };
    auto intersect = [&] ( const Mesh& a, const Mesh& b ) { return combine( a, b, BooleanOperation::Intersection ); };

    const auto farCavity = flipped( sphere( 1, { 10, 0, 0 } ) );
    // expectedShells = 0 where surfaces touch or coincide: then the number of shells can depend on the order of the components
    auto check = [&] ( const std::vector<const Mesh*>& meshes, double expectedVolume, size_t expectedShells = 0 )
    {
        Mesh all;
        for ( auto m : meshes )
            all.addMesh( *m );
        for ( bool withFarCavity : { false, true } ) // outside of everything, it adds nothing
        {
            if ( withFarCavity )
                all.addMesh( farCavity );
            FaceMap new2Old;
            const auto res = doSelfBoolean( all, &new2Old, true );
            ASSERT_TRUE( res.has_value() ) << res.error();
            EXPECT_TRUE( res->topology.checkValidity() );
            EXPECT_TRUE( res->topology.isClosed() );
            EXPECT_NEAR( res->volume(), expectedVolume, 1e-4 * expectedVolume );
            if ( expectedShells )
            {
                EXPECT_EQ( MeshComponents::getNumComponents( *res ), expectedShells );
            }
            if ( !withFarCavity )
            {
                tbb::global_control oneThread( tbb::global_control::max_allowed_parallelism, 1 );
                EXPECT_TRUE( *doSelfBoolean( all, nullptr, true ) == *res );
            }
            // each face lies in the plane of its source face
            ASSERT_EQ( new2Old.size(), res->topology.faceSize() );
            for ( auto f : res->topology.getValidFaces() )
            {
                ASSERT_TRUE( all.topology.hasFace( new2Old[f] ) );
                const auto n = all.normal( new2Old[f] );
                const auto p = all.triCenter( new2Old[f] );
                for ( auto v : res->topology.getTriVerts( f ) )
                    EXPECT_NEAR( dot( n, res->points[v] - p ), 0.0f, 1e-4f );
            }
        }
    };

    // a box from the cavity of a hollow sphere through both its shells fills a part of the cavity
    const auto outer = sphere( 2 ), cavity = flipped( sphere( 1 ) );
    auto hollow = outer;
    hollow.addMesh( cavity );
    const auto box = makeCube( { 2.5f, 1, 1 }, { 0.5f, -0.5f, -0.5f } );
    check( { &box, &cavity, &outer }, unite( hollow, box ).volume(), 2 );

    // without crossings: an island in the cavity stays, and a solid in a solid and a cavity in a cavity add nothing
    const auto island = sphere( 0.5f ), innerCavity = flipped( island );
    check( { &island, &cavity, &outer }, outer.volume() + cavity.volume() + island.volume(), 3 );
    check( { &island, &outer }, outer.volume(), 1 );
    check( { &innerCavity, &cavity, &outer }, outer.volume() + cavity.volume(), 2 );

    // nothing stays of two triangles glued along all edges
    const auto pillow = Mesh::fromTriangles( { Vector3f( 0, 0, 0 ), Vector3f( 1, 0, 0 ), Vector3f( 0, 1, 0 ) }, { { 0_v, 1_v, 2_v }, { 0_v, 2_v, 1_v } } );
    check( { &pillow }, 0 );

    // the common block of crossing beams has no input vertex
    const auto beamA = makeCube( { 10, 2, 2 }, { -5, -1, -1 } ), beamB = makeCube( { 2, 10, 1 }, { -1, -5, -0.5f } );
    check( { &beamA, &beamB }, unite( beamA, beamB ).volume(), 1 );

    // faces that partly coincide: of boxes with a common corner, and of boxes on opposite sides of a plane
    const auto unitBox = makeCube( Vector3f::diagonal( 1 ), Vector3f() ), bigBox = makeCube( Vector3f::diagonal( 2 ), Vector3f() );
    const auto upperBox = makeCube( Vector3f::diagonal( 1 ), Vector3f( 0, 0, 1 ) );
    check( { &unitBox, &bigBox }, 8 );
    check( { &bigBox, &unitBox }, 8 );
    check( { &unitBox, &upperBox }, 2 );

    // three spheres with a common part, whose contours cross at triple points
    const auto s0 = sphere( 1 ), s1 = sphere( 1, { 1, 0, 0 } ), s2 = sphere( 1, { 0.5f, 0.8f, 0 } );
    check( { &s0, &s1, &s2 }, unite( unite( s0, s1 ), s2 ).volume(), 1 );
    // a cavity around all three leaves the points in two of them at least: at the crossings of the contours, parts on opposite sides stay
    const auto around = flipped( sphere( 5 ) ), around2 = flipped( sphere( 6 ) );
    const auto s01 = intersect( s0, s1 );
    const double inAll = intersect( s01, s2 ).volume();
    check( { &around, &s0, &s1, &s2 }, s01.volume() + intersect( s0, s2 ).volume() + intersect( s1, s2 ).volume() - 2 * inAll, 1 );
    // and two such cavities leave the points in all three
    check( { &around, &s0, &s1, &s2, &around2 }, inAll, 1 );

    // two nearly coincident spheres have many separate contours, which are stitched in parallel
    auto turned = s0;
    turned.transform( AffineXf3f::linear( Matrix3f::rotation( Vector3f::plusZ(), 0.002f ) ) );
    check( { &s0, &turned }, unite( s0, turned ).volume(), 1 );

    // a box crosses a multiple edge, so the faces at it are split before the cut
    const auto lens = makeMeshWithMultipleEdge();
    const auto lensBox = makeCube( { 1, 1, 1 }, { 0.1f, 0.6f, -0.45f } );
    check( { &lens, &lensBox }, unite( lens, lensBox ).volume(), 1 );

    // a ring with a figure eight in its section crosses itself, and only the lobe with positive volume stays
    auto eight = makeTorusWithSelfIntersections( 1, 0.3f, 32, 18 );
    if ( eight.volume() < 0 )
        eight.topology.flipOrientation();
    const auto lobes = selfBoolean( eight );
    ASSERT_TRUE( lobes.has_value() ) << lobes.error();
    double positiveVolume = 0;
    for ( const auto& lobe : MeshComponents::getAllComponents( *lobes ) )
        positiveVolume += std::max( 0., lobes->volume( &lobe ) );
    check( { &eight }, positiveVolume, 1 );

    // spheres with moved vertices cross themselves along contours that end at vertices, where several of them can meet
    std::mt19937 rng;
    for ( int i = 0; i < 10; ++i )
    {
        auto rough = makeSphere( { .radius = 1, .numMeshVertices = 200 } );
        for ( auto& p : rough.points )
            for ( int k = 0; k < 3; ++k )
                p[k] += float( rng() % 1000 ) / 2000 - 0.25f;
        const auto res = doSelfBoolean( rough, nullptr, true );
        ASSERT_TRUE( res.has_value() ) << res.error();
        EXPECT_TRUE( res->topology.checkValidity() );
        EXPECT_TRUE( res->topology.isClosed() );
        EXPECT_GT( res->volume(), 2 ); // the main body
        // it has no other winding numbers than 0 and 1, so it stays the same
        const auto again = doSelfBoolean( *res, nullptr, true );
        ASSERT_TRUE( again.has_value() ) << again.error();
        EXPECT_NEAR( again->volume(), res->volume(), 1e-4 * res->volume() );
        EXPECT_NEAR( again->area(), res->area(), 1e-3 * res->area() );
    }
}

// two crossing cones with apexes 8_v and 9_v at one position, where the cuts of their faces cross: only the perturbation of the apexes tells
// these crossings apart; expanding that of the other vertices first gives the same mesh, but in 20 seconds in Debug instead of milliseconds
TEST( MRMesh, SelfBooleanConesWithCommonApex )
{
    const Mesh mesh = Mesh::fromTriangles( { { 4, 4, 3 }, { 4, 4, 1 }, { 2, 1, 4 }, { 0, 4, 1 }, { 0, 3, 0 }, { 2, 1, 2 }, { 1, 0, 1 }, { 3, 3, 2 }, { 3, 1, 0 }, { 3, 1, 0 } },
        { { 8_v, 3_v, 1_v }, { 8_v, 0_v, 3_v }, { 8_v, 6_v, 0_v }, { 8_v, 1_v, 6_v }, { 1_v, 3_v, 0_v }, { 1_v, 0_v, 6_v },
          { 9_v, 7_v, 5_v }, { 9_v, 2_v, 7_v }, { 9_v, 4_v, 2_v }, { 9_v, 5_v, 4_v }, { 5_v, 7_v, 2_v }, { 5_v, 2_v, 4_v } } );
    FaceMap new2Old;
    const auto res = selfBoolean( mesh, &new2Old );
    ASSERT_TRUE( res.has_value() ) << res.error();
    EXPECT_TRUE( res->topology.checkValidity() );
    EXPECT_EQ( res->topology.findNumHoles(), 0 );
    EXPECT_GT( res->topology.numValidFaces(), mesh.topology.numValidFaces() );
    EXPECT_NEAR( res->volume(), mesh.volume(), 1e-5 ); // the parts are only reconnected
    expectSelfBooleanFaceMap( mesh, *res, new2Old );
}

// the tip at 0_v of two triangles with the same vertices (see makeMeshWithMultipleEdge) pokes through a big triangle of the cube:
// edges 0_v-1_v and 0_v-2_v, which both triangles share, cross it at two points, on a closed lone contour of two points; it has zero area
// and the boolean drops it, while selfBoolean eliminates the two triangles first, so both give valid closed meshes; selfBoolean of the lens
// alone, where they cross nothing, eliminates them too
TEST( MRMesh, BooleanTwoPointLoneContour )
{
    const Mesh lens = makeMeshWithMultipleEdge();
    const Mesh cube = makeCube( Vector3f::diagonal( 20.f ), Vector3f( -3.f, 0.5f, -15.f ) ); // only its side y = 0.5 crosses the lens
    for ( bool swap : { false, true } )
    {
        const Mesh& a = swap ? lens : cube;
        const Mesh& b = swap ? cube : lens;
        for ( auto op : { BooleanOperation::Intersection, BooleanOperation::Union, BooleanOperation::DifferenceAB } )
        {
            const auto res = boolean( a, b, op );
            ASSERT_TRUE( res.valid() ) << res.errorString;
            EXPECT_TRUE( res.mesh.topology.checkValidity() );
            EXPECT_EQ( res.mesh.topology.findNumHoles(), 0 );
        }
    }

    Mesh both = cube;
    both.addMesh( lens );
    for ( const Mesh& mesh : { both, lens } )
    {
        FaceMap new2Old;
        const auto res = selfBoolean( mesh, &new2Old );
        ASSERT_TRUE( res.has_value() ) << res.error();
        EXPECT_TRUE( res->topology.checkValidity() );
        EXPECT_EQ( res->topology.findNumHoles(), 0 );
        EXPECT_EQ( res->topology.numValidFaces(), mesh.topology.numValidFaces() - 2 ); // the lens alone: 10 -> 8
        expectSelfBooleanFaceMap( mesh, *res, new2Old );
    }
}

// the lens (see makeMeshWithMultipleEdge) without the faces beyond its multiple edge, or without all faces but the two triangles of the same
// vertices, which then hang from the rest at 1_v and 2_v or are alone, with no faces beyond their third edges, next to two crossing cubes:
// selfBoolean deletes both triangles rather than merge their third edges into an edge without faces, and so does the fix of the
// self-intersections by selfBoolean, which needs a face on a side of every edge of the result; without the face beyond one third edge only
// (with 3_v), the third edges are merged into a boundary edge of the hole that this face leaves
TEST( MRMesh, SelfBooleanOpenFin )
{
    for ( int open : { 1, 2, 3 } ) // deleted: the face beyond one third edge, the faces beyond both, all faces but the two triangles
    {
        Mesh mesh = makeMeshWithMultipleEdge();
        FaceBitSet fin( mesh.topology.faceSize() ), del( mesh.topology.faceSize() );
        for ( auto f : mesh.topology.getValidFaces() )
        {
            if ( mesh.topology.isTriVert( f, 0_v ) )
                fin.set( f );
            else if ( open == 3 || ( mesh.topology.isTriVert( f, 1_v ) && mesh.topology.isTriVert( f, 2_v ) && ( open == 2 || mesh.topology.isTriVert( f, 3_v ) ) ) )
                del.set( f );
        }
        mesh.deleteFaces( del );
        Mesh cube = makeCube( Vector3f::diagonal( 2.f ), Vector3f( 2.f, -1.f, -1.f ) );
        mesh.addMesh( cube );
        cube.transform( AffineXf3f::translation( Vector3f( 0.7f, 0.4f, 0.3f ) ) );
        mesh.addMesh( cube );

        FaceMap new2Old;
        const auto res = selfBoolean( mesh, &new2Old );
        ASSERT_TRUE( res.has_value() ) << res.error();
        EXPECT_TRUE( res->topology.checkValidity() );
        expectSelfBooleanFaceMap( mesh, *res, new2Old );
        for ( auto f : fin )
            EXPECT_FALSE( new2Old[f] ); // and no parts, see expectSelfBooleanFaceMap
        for ( auto e : undirectedEdges( res->topology ) )
            EXPECT_TRUE( res->topology.left( e ) || res->topology.right( e ) );
        EXPECT_EQ( res->topology.findNumHoles(), open == 3 ? 0 : 1 );

        EXPECT_TRUE( SelfIntersections::fix( mesh, { .method = SelfIntersections::Settings::Method::SelfBoolean } ).has_value() );
        EXPECT_TRUE( mesh.topology.checkValidity() );
    }
}

// a corner of a small cube, or the lowest vertex of a small sphere, lies exactly on a big triangle of a cube, the rest of it outside;
// the edges from that vertex meet the triangle at one point, so simulation of simplicity makes a lone contour of points that are all
// the same in float (here with the big cube as mesh A), or no contact (as mesh B); either way the results are valid closed meshes
// with the volumes of meshes touching at a point
TEST( MRMesh, BooleanVertexOnFace )
{
    const Mesh cube = makeCube( Vector3f::diagonal( 4.f ), Vector3f::diagonal( -2.f ) );
    const Vector3f p( 1.f, -0.4f, 2.f ); // on the top z = 2 of the cube, in its triangle below the diagonal y = x
    Mesh corner = makeCube( Vector3f::diagonal( 0.4f ), Vector3f::diagonal( -0.2f ) );
    corner.transform( AffineXf3f::linear( Matrix3f::rotation( Vector3f::diagonal( -1.f ), Vector3f::minusZ() ) ) ); // a corner down
    Mesh sphere = makeSphere( { .radius = 0.2f, .numMeshVertices = 200 } );
    for ( Mesh* m : { &corner, &sphere } )
    {
        VertId low;
        for ( auto v : m->topology.getValidVerts() )
            if ( !low || m->points[v].z < m->points[low].z )
                low = v;
        m->transform( AffineXf3f::translation( p - m->points[low] ) );
        m->points[low] = p; // exactly
        m->invalidateCaches();
    }

    for ( const Mesh* tip : { &corner, &sphere } )
    {
        for ( bool swap : { false, true } )
        {
            const Mesh& a = swap ? *tip : cube;
            const Mesh& b = swap ? cube : *tip;
            for ( auto op : { BooleanOperation::Intersection, BooleanOperation::Union, BooleanOperation::DifferenceAB } )
            {
                const auto res = boolean( a, b, op );
                ASSERT_TRUE( res.valid() ) << res.errorString;
                EXPECT_TRUE( res.mesh.topology.checkValidity() );
                EXPECT_EQ( res.mesh.topology.findNumHoles(), 0 );
                const double volume = op == BooleanOperation::Union ? a.volume() + b.volume() : op == BooleanOperation::Intersection ? 0 : a.volume();
                EXPECT_NEAR( res.mesh.volume(), volume, 1e-6 * cube.volume() );
            }
        }
    }
}

// a peak of the terrain pokes through a big triangle of the structure without crossing its edges, so the structure is cut along
// a lone contour; far from the origin with the peak just above the structure, all points of the contour are the same in float,
// so only the exact predicates tell how to connect it with the corners of the triangle
TEST( MRMesh, EmbedStructureLoneContour )
{
    for ( float shift : { 0.f, 1000.f } )
    {
        const float peak = shift == 0 ? 2.f : nextUp( 1.f );
        const auto terrain = makeRegularGridMesh( 21, 21, [] ( size_t, size_t ) { return true; }, [&] ( size_t x, size_t y )
        {
            return Vector3f( shift + float( x ) - 10.f, shift + float( y ) - 10.f, x == 10 && y == 10 ? peak : 0.f );
        } );
        ASSERT_TRUE( terrain.has_value() );
        Mesh structure = makePlane(); // the peak is inside one of its two triangles
        structure.transform( AffineXf3f( Matrix3f::scale( 8.f ), Vector3f( shift + 1.f, shift - 1.f, 1.f ) ) );
        const auto res = embedStructureToTerrain( *terrain, structure, { .fillAngle = PI_F / 4, .cutAngle = PI_F / 4 } );
        ASSERT_TRUE( res.has_value() ) << res.error();
        EXPECT_TRUE( res->topology.checkValidity() );
        EXPECT_EQ( res->topology.findNumHoles(), 1 ); // the border of the terrain
    }
}

// the wall of a small structure above a terrain of two big triangles reaches the terrain inside one of them, so the terrain is cut
// along a lone contour, which the cut connects with the rest of the triangle; every face of the terrain in the result maps to
// the triangle of the input terrain it is in
TEST( MRMesh, EmbedStructureLoneTerrainContour )
{
    Mesh terrain = makePlane();
    terrain.transform( AffineXf3f::linear( Matrix3f::scale( 40.f ) ) );
    Mesh structure = makePlane();
    structure.transform( AffineXf3f::translation( Vector3f( 8.f, -8.f, 0.5f ) ) ); // above the triangle below the diagonal y = x
    const FaceId lower = findProjection( Vector3f( 8.f, -8.f, 0.f ), terrain ).proj.face;
    ASSERT_TRUE( lower.valid() );
    FaceMap new2Old;
    const auto res = embedStructureToTerrain( terrain, structure, { .fillAngle = PI_F / 4, .cutAngle = PI_F / 4, .new2oldFaces = &new2Old } );
    ASSERT_TRUE( res.has_value() ) << res.error();
    EXPECT_TRUE( res->topology.checkValidity() );
    EXPECT_EQ( res->topology.findNumHoles(), 1 ); // the border of the terrain
    int numTerrainFaces = 0;
    for ( auto f : res->topology.getValidFaces() )
    {
        if ( f >= new2Old.size() )
            continue; // the faces of the structure and its walls come after those of the cut terrain
        ++numTerrainFaces;
        const auto c = res->triCenter( f );
        EXPECT_TRUE( terrain.topology.hasFace( new2Old[f] ) ) << "face " << f;
        EXPECT_EQ( new2Old[f] == lower, c.y < c.x ) << "face " << f;
    }
    EXPECT_GT( numTerrainFaces, 0 );
}

// checks that findSelfCollidingEdgeTrisPrecise finds all crossings of an edge and a triangle without common vertices, and returns their number
static size_t checkSelfCrossings( const Mesh& mesh, const AffineXf3f* xf = nullptr )
{
    const auto toInt = getVectorConverters( mesh, mesh, xf ).toInt;
    auto pvc = [&]( VertId v ) { return PreciseVertCoords{ v, toInt( mesh.points[v].transformed( xf ) ) }; };
    Vector<std::pair<EdgeId, FaceId>> expected, found;
    for ( auto ue : undirectedEdges( mesh.topology ) )
    {
        const EdgeId e = ue;
        const auto o = mesh.topology.org( e ), d = mesh.topology.dest( e );
        for ( auto f : mesh.topology.getValidFaces() )
        {
            if ( mesh.topology.isTriVert( f, o ) || mesh.topology.isTriVert( f, d ) )
                continue;
            const auto t = mesh.topology.getTriVerts( f );
            if ( auto isect = doTriangleSegmentIntersect( { pvc( t[0] ), pvc( t[1] ), pvc( t[2] ), pvc( o ), pvc( d ) } ) )
                expected.emplace_back( isect.dIsLeftFromABC ? e : e.sym(), f );
        }
    }
    for ( const auto & et : findSelfCollidingEdgeTrisPrecise( mesh, toInt, false, xf ) )
        found.emplace_back( et.edge, et.tri );
    std::sort( expected.begin(), expected.end() );
    std::sort( found.begin(), found.end() );
    EXPECT_EQ( found, expected );
    return expected.size();
}

// two triangles sharing two vertices but not the edge between them (multiple edges connect the vertices) can meet only along
// the segment between these vertices, so findSelfCollidingEdgeTrisPrecise skips them as the triangles with a shared edge,
// but still finds all crossings of other edges and triangles
TEST( MRMesh, SelfCollidingEdgeTrisPreciseMultipleEdges )
{
    Mesh mesh = makeMeshWithMultipleEdge();
    ASSERT_EQ( findMultipleEdges( mesh.topology ).value().size(), 1 );

    // first the closed mesh without self-intersections; then apex 6_v of the second part is moved through the first part,
    // and triangle 1_v, 2_v, 3_v with the multiple edge gets two crossings: its edge 2_v-3_v crosses triangle 5_v, 6_v, 4_v,
    // and edge 4_v-6_v of triangle 4_v, 6_v, 1_v (sharing vertex 1_v with it) crosses it
    for ( bool crossing : { false, true } )
    {
        if ( crossing )
        {
            mesh.points[6_v] = { 1.0f, 1.0f, 0.5f };
            mesh.invalidateCaches();
        }
        EXPECT_EQ( checkSelfCrossings( mesh ), crossing ? 2 : 0 );
    }
}

// a sphere with its vertices moved by about the length of an edge, so that many triangles cross their neighbors with one common vertex
TEST( MRMesh, SelfCollidingEdgeTrisPreciseSharedVertex )
{
    Mesh mesh = makeSphere( { .radius = 1.0f, .numMeshVertices = 300 } );
    std::mt19937 gen( 1 );
    std::uniform_real_distribution<float> shift( -0.2f, 0.2f );
    for ( auto & p : mesh.points )
        for ( auto & x : p )
            x += shift( gen );
    mesh.invalidateCaches();
    EXPECT_GT( checkSelfCrossings( mesh ), 50 );
    const AffineXf3f xf( Matrix3f::rotation( Vector3f( 1, 2, 3 ), 0.5f ), Vector3f( 0.1f, 0.2f, 0.3f ) );
    EXPECT_GT( checkSelfCrossings( mesh, &xf ), 50 );

    // the same on a coarse grid, where many neighbors touch, some of them only after the conversion to integers
    for ( auto & p : mesh.points )
        for ( auto & x : p )
        {
            x = std::round( x * 2 ) / 2;
            if ( x == 0 )
                x = 1e-9f * shift( gen ); // different floats of the same integer
        }
    mesh.invalidateCaches();
    EXPECT_GT( checkSelfCrossings( mesh ), 50 );
}

// a crumpled mesh with holes: neighbors in a contour are intersections of the same two triangles,
// and a contour ends only on a hole or in a common vertex of two triangles
TEST( MRMesh, OrderSelfIntersectionContours )
{
    Mesh mesh = makeSphere( { .radius = 1.0f, .numMeshVertices = 3000 } );
    std::mt19937 gen( 1 );
    std::uniform_real_distribution<float> shift( -0.08f, 0.08f );
    for ( auto & p : mesh.points )
        for ( auto & x : p )
            x += shift( gen );
    FaceBitSet del( mesh.topology.faceSize() );
    for ( auto f = 0_f; f < mesh.topology.faceSize(); f += 50 )
        del.set( f );
    mesh.deleteFaces( del );
    const auto& topology = mesh.topology;

    const auto intersections = findSelfCollidingEdgeTrisPrecise( mesh, getVectorConverters( mesh ).toInt );
    const auto contours = orderSelfIntersectionContours( topology, intersections );
    ASSERT_EQ( contours.size() % 2, 0 );
    auto ahead = [&]( const VarEdgeTri & x ) { return std::minmax( { topology.left( x.edge ), x.tri() } ); };
    auto behind = [&]( const VarEdgeTri & x ) { return std::minmax( { topology.right( x.edge ), x.tri() } ); };
    auto canEnd = [&]( const std::pair<FaceId, FaceId> & fs ) { return !fs.first || topology.sharedVertInOrg( fs.first, fs.second ); };
    std::vector<std::pair<EdgeId, FaceId>> ordered, expected;
    int numOpen = 0, numClosed = 0;
    for ( size_t i = 0; i < contours.size(); i += 2 )
    {
        const auto & c = contours[i];
        const auto & back = contours[i + 1];
        const bool closed = isClosed( c );
        ASSERT_EQ( c.size(), back.size() );
        for ( size_t j = 0; j < c.size(); ++j )
        {
            EXPECT_EQ( back[c.size() - 1 - j], VarEdgeTri( !c[j].isEdgeATriB(), c[j].edge.sym(), c[j].tri() ) );
            if ( j > 0 )
            {
                EXPECT_EQ( ahead( c[j - 1] ), behind( c[j] ) );
            }
            if ( j > 0 || !closed )
                ordered.emplace_back( c[j].isEdgeATriB() ? c[j].edge : c[j].edge.sym(), c[j].tri() );
        }
        ++( closed ? numClosed : numOpen );
        EXPECT_TRUE( closed ? c.front().isEdgeATriB() : canEnd( behind( c.front() ) ) && canEnd( ahead( c.back() ) ) );
    }
    EXPECT_GT( numOpen, 10 );
    EXPECT_GT( numClosed, 10 );
    for ( const auto & x : intersections )
        expected.emplace_back( x.edge, x.tri );
    std::sort( ordered.begin(), ordered.end() );
    std::sort( expected.begin(), expected.end() );
    EXPECT_EQ( ordered, expected );
}

// the points of self-intersection contours are the same as computed for every element of every contour alone; the mesh is crumpled on a coarse
// grid, where many triangles have zero area and lie on one line with the edges crossing them
TEST( MRMesh, SelfIntersectionContourPoints )
{
    Mesh mesh = makeSphere( { .radius = 1.0f, .numMeshVertices = 600 } );
    std::mt19937 gen( 1 );
    std::uniform_real_distribution<float> shift( -0.2f, 0.2f );
    for ( auto & p : mesh.points )
        for ( auto & x : p )
            x = std::round( ( x + shift( gen ) ) * 4 ) / 4;
    const auto xf = AffineXf3f::translation( Vector3f( 0.125f, 0.f, 0.f ) );
    const auto conv = getVectorConverters( mesh, mesh, &xf );
    auto findContours = [&]( const AffineXf3f * rigidB2A )
    {
        return orderSelfIntersectionContours( mesh.topology, findSelfCollidingEdgeTrisPrecise( mesh, conv.toInt, false, rigidB2A ) );
    };
    for ( const AffineXf3f * rigidB2A : { (const AffineXf3f *)nullptr, &xf } )
    {
        const auto contours = findContours( rigidB2A );
        auto preciseVert = [&]( VertId v ) { return PreciseVertCoords{ v, conv.toInt( mesh.points[v].transformed( rigidB2A ) ) }; };
        const auto res = getOneMeshSelfIntersectionContours( mesh, contours, conv, rigidB2A );
        ASSERT_EQ( res.size(), contours.size() );
        int numOnLine = 0;
        for ( size_t i = 0; i < contours.size(); ++i )
        {
            EXPECT_EQ( res[i].closed, isClosed( contours[i] ) );
            ASSERT_EQ( res[i].intersections.size(), contours[i].size() );
            for ( size_t j = 0; j < contours[i].size(); ++j )
            {
                const auto & x = contours[i][j];
                const auto & y = res.intersection( i, j );
                const auto vs = mesh.topology.getTriVerts( x.tri() );
                const auto vd = mesh.topology.org( x.edge );
                const auto ve = mesh.topology.dest( x.edge );
                const auto a = mesh.points[vs[0]], b = mesh.points[vs[1]], c = mesh.points[vs[2]], d = mesh.points[vd], e = mesh.points[ve];
                numOnLine += cross( b - a, c - a ) == Vector3f() && cross( a - d, e - d ) == Vector3f() && cross( b - d, e - d ) == Vector3f();
                const auto p = conv.toFloat( findTriangleSegmentIntersectionPreciseInt(
                    { preciseVert( vs[0] ), preciseVert( vs[1] ), preciseVert( vs[2] ), preciseVert( vd ), preciseVert( ve ) } ) );
                EXPECT_EQ( y.coordinate, rigidB2A ? rigidB2A->inverse()( p ) : p );
                const bool onEdge = x.isEdgeATriB() == !rigidB2A;
                EXPECT_EQ( y.edge(), onEdge ? x.edge : EdgeId{} );
                EXPECT_EQ( y.face(), onEdge ? FaceId{} : x.tri() );
            }
        }
        EXPECT_GT( numOnLine, 10 );
    }
    // the same points if the mesh is given as two meshes
    const auto contours = findContours( nullptr );
    Contours3f twoMeshes;
    getOneMeshIntersectionContours( mesh, mesh, contours, nullptr, nullptr, conv, nullptr, &twoMeshes );
    EXPECT_EQ( twoMeshes, extractMeshContours( getOneMeshSelfIntersectionContours( mesh, contours, conv ) ) );
#ifdef NDEBUG
    // no contours are returned if any of them has no pair of the same length; Debug asserts there
    auto unpaired = contours;
    unpaired.pop_back();
    EXPECT_TRUE( getOneMeshSelfIntersectionContours( mesh, unpaired, conv ).empty() );
    unpaired = contours;
    unpaired.back().pop_back();
    EXPECT_TRUE( getOneMeshSelfIntersectionContours( mesh, unpaired, conv ).empty() );
#endif
}

// where an edge lies in the plane of the triangle it crosses, the contour has the point chosen by the precise predicates,
// otherwise the cut faces overlap there
TEST( MRMesh, SelfBooleanEdgeInTrianglePlane )
{
    const Triangulation t{
        { 7_v, 5_v, 4_v }, { 4_v, 3_v, 7_v }, { 7_v, 0_v, 6_v }, { 6_v, 5_v, 7_v }, { 7_v, 3_v, 1_v }, { 1_v, 0_v, 7_v },
        { 2_v, 6_v, 0_v }, { 0_v, 1_v, 2_v }, { 5_v, 6_v, 2_v }, { 2_v, 4_v, 5_v }, { 2_v, 1_v, 3_v }, { 3_v, 4_v, 2_v } };
    const Mesh mesh = Mesh::fromTriangles( {
        Vector3f{ 3, 0, 3 }, { 2, 1, 3 }, { 3, 0, 2 }, { 4, 1, 4 }, { 3, 0, 4 }, { 0, 3, 3 }, { 2, 1, 3 }, { 3, 0, 0 } }, t );
    const auto res = selfBoolean( mesh );
    ASSERT_TRUE( res.has_value() );
    EXPECT_NEAR( res->area(), mesh.area(), 1e-5 );
    const auto selfColliding = findSelfCollidingTriangles( *res );
    ASSERT_TRUE( selfColliding.has_value() );
    EXPECT_TRUE( selfColliding->empty() );
}

// a contour enters triangles 0_f and 2_f at both of their common intersections, which only a face that is not a triangle can give; Debug asserts there
#ifdef NDEBUG
TEST( MRMesh, OrderSelfIntersectionContoursInconsistent )
{
    const auto topology = MeshBuilder::fromTriangles( { { 0_v, 1_v, 2_v }, { 1_v, 0_v, 3_v }, { 4_v, 5_v, 6_v } } );
    // each edge has the triangle that the contour enters on its left: 1_f, then 0_f twice
    const std::vector<EdgeTri> intersections{ { topology.findEdge( 0_v, 3_v ), 2_f }, { topology.findEdge( 0_v, 1_v ), 2_f }, { topology.findEdge( 1_v, 2_v ), 2_f } };
    EXPECT_TRUE( orderSelfIntersectionContours( topology, intersections ).empty() );
}
#endif

TEST( MRMesh, BooleanResultMapper )
{
    Mesh meshA = makeTorus( 1.1f, 0.5f, 8, 8 );
    Mesh meshB = makeTorus( 1.0f, 0.2f, 8, 8 );
    meshB.transform( AffineXf3f::linear( Matrix3f::rotation( Vector3f::plusZ(), Vector3f::plusY() ) ) );

    BooleanResultMapper mapper;
    BooleanParameters params;
    params.mapper = &mapper;

    const auto result = boolean( meshA, meshB, BooleanOperation::Union, params );
    EXPECT_TRUE( result.valid() );

    const auto& meshAValidVerts = meshA.topology.getValidVerts();
    const auto& meshBValidVerts = meshB.topology.getValidVerts();
    const auto vMapA = mapper.map( meshAValidVerts, BooleanResultMapper::MapObject::A );
    const auto vMapB = mapper.map( meshBValidVerts, BooleanResultMapper::MapObject::B );
    EXPECT_FALSE( vMapA.intersects( vMapB ) );
    EXPECT_EQ( vMapA.count(), 60 );
    EXPECT_EQ( vMapB.count(), 48 );

    const auto& meshAValidFaces = meshA.topology.getValidFaces();
    const auto& meshBValidFaces = meshB.topology.getValidFaces();
    const auto fMapA = mapper.map( meshAValidFaces, BooleanResultMapper::MapObject::A );
    const auto fMapB = mapper.map( meshBValidFaces, BooleanResultMapper::MapObject::B );
    EXPECT_FALSE( fMapA.intersects( fMapB ) );
    EXPECT_EQ( fMapA.count(), 224 );
    EXPECT_EQ( fMapB.count(), 192 );

    const auto newFaces = mapper.newFaces();
    EXPECT_EQ( newFaces.size(), 416 );
    EXPECT_EQ( newFaces.count(), 252 );

    const auto& mapsA = mapper.getMaps( BooleanResultMapper::MapObject::A );
    EXPECT_EQ( mapsA.old2newVerts.size(), 160 );
    EXPECT_EQ( mapsA.cut2newFaces.size(), 280 );
    EXPECT_EQ( mapsA.cut2origin.size(), 280 );

    const auto& mapsB = mapper.getMaps( BooleanResultMapper::MapObject::B );
    EXPECT_EQ( mapsB.old2newVerts.size(), 160 );
    EXPECT_EQ( mapsB.cut2newFaces.size(), 320 );
    EXPECT_EQ( mapsB.cut2origin.size(), 320 );
}

TEST( MRMesh, BooleanResultMapperNewFaces )
{
    BooleanResultMapper mapper;
    auto& maps = mapper.maps[int( BooleanResultMapper::MapObject::A )];
    // faces 2 and 3 have the origin 0, but face 0 is not changed: possible with forceCut
    for ( int origin : { 0, 1, 0, 0 } )
    {
        maps.cut2newFaces.push_back( FaceId( maps.cut2origin.size() ) );
        maps.cut2origin.push_back( FaceId( origin ) );
    }
    FaceBitSet expected( 4 );
    expected.set( 2_f );
    expected.set( 3_f );
    EXPECT_EQ( mapper.newFaces(), expected );

    // no other face has the origin 1
    maps.flippedFaces.autoResizeSet( 1_f );
    expected.set( 1_f );
    EXPECT_EQ( mapper.newFaces(), expected );

    // deleted after the flip
    maps.cut2newFaces[1_f] = {};
    expected.reset( 1_f );
    EXPECT_EQ( mapper.newFaces(), expected );
}

// the tests of the functions deprecated since cutMesh connects lone contours itself
MR_SUPPRESS_WARNING_PUSH
MR_SUPPRESS_WARNING( "-Wdeprecated-declarations", 4996 )

// the spheres of the Boolean benchmark (B rotated around Z by n times 0.1 degree) have lone contours (each inside one triangle) for some n;
// subdivideLoneContours splits those triangles and updates the AABB tree instead of its rebuild
TEST( MRMesh, SubdivideLoneContoursUpdatesAABBTree )
{
    const Mesh sphere = makeSphere( { .radius = 1.0f, .numMeshVertices = 3366 } );
    auto less = []( const VarEdgeTri & a, const VarEdgeTri & b )
    {
        return std::make_tuple( a.isEdgeATriB(), int( a.edge ), int( a.tri() ) ) < std::make_tuple( b.isEdgeATriB(), int( b.edge ), int( b.tri() ) );
    };
    for ( int n : { 50, 74 } )
    {
        const auto xf = AffineXf3f::linear( Matrix3f::rotation( Vector3f::plusZ(), float( double( n ) * 0.1f * PI / 180.0 ) ) );
        Mesh meshA = sphere;
        const Mesh & meshB = sphere;
        const auto conv = getVectorConverters( meshA, meshB, &xf );
        const auto contours = orderIntersectionContours( meshA.topology, meshB.topology,
            findCollidingEdgeTrisPrecise( meshA, meshB, conv.toInt, &xf ) );
        ContinuousContours loneA;
        for ( int i : detectLoneContours( contours ) )
            if ( !contours[i][0].isEdgeATriB() )
                loneA.push_back( contours[i] );
        OneMeshContours loneIntsA, loneIntsAonB;
        getOneMeshIntersectionContours( meshA, meshB, loneA, &loneIntsA, &loneIntsAonB, conv, &xf );
        removeLoneDegeneratedContours( meshB.topology, loneIntsA, loneIntsAonB );
        ASSERT_FALSE( loneIntsA.empty() );

        FaceBitSet loneFaces;
        for ( const auto & c : loneIntsA )
            loneFaces.autoResizeSet( c.intersections.front().face() );
        const auto numFaces = meshA.topology.numValidFaces();
        subdivideLoneContours( meshA, loneIntsA );
        EXPECT_EQ( meshA.topology.numValidFaces(), numFaces + 2 * int( loneFaces.count() ) );
        const auto * tree = meshA.getAABBTreeNotCreate();
        ASSERT_TRUE( tree );
        EXPECT_EQ( tree->numTris(), meshA.topology.numValidFaces() );

        // same intersections as with a new tree
        Mesh rebuiltA = meshA;
        rebuiltA.invalidateCaches();
        auto updatedRes = findCollidingEdgeTrisPrecise( meshA, meshB, conv.toInt, &xf );
        auto rebuiltRes = findCollidingEdgeTrisPrecise( rebuiltA, meshB, conv.toInt, &xf );
        std::sort( updatedRes.begin(), updatedRes.end(), less );
        std::sort( rebuiltRes.begin(), rebuiltRes.end(), less );
        EXPECT_EQ( updatedRes, rebuiltRes );

        EXPECT_TRUE( boolean( sphere, sphere, BooleanOperation::DifferenceAB, &xf ).valid() );
    }
}

// after splits of faces and edges in both meshes, updateCollidingEdgeTrisPrecise finds the same intersections as new search
TEST( MRMesh, UpdateCollidingEdgeTrisPrecise )
{
    const Mesh sphere = makeSphere( { .radius = 1.0f, .numMeshVertices = 3366 } );
    const auto xf = AffineXf3f::linear( Matrix3f::rotation( Vector3f::plusZ(), 0.1f ) );
    const auto conv = getVectorConverters( sphere, sphere, &xf );
    const auto orgRes = findCollidingEdgeTrisPrecise( sphere, sphere, conv.toInt, &xf );
    ASSERT_GT( orgRes.size(), 100 );
    auto less = []( const VarEdgeTri & a, const VarEdgeTri & b )
    {
        return std::make_tuple( a.isEdgeATriB(), int( a.edge ), int( a.tri() ) ) < std::make_tuple( b.isEdgeATriB(), int( b.edge ), int( b.tri() ) );
    };
    auto sortedOrgRes = orgRes;
    std::sort( sortedOrgRes.begin(), sortedOrgRes.end(), less );

    // the splits of the triangles of every 200th intersection add less than 1/32 of new vertices, so the update itself is tested;
    // the ones of every 10th intersection add more, and then the function makes new search
    for ( size_t step : { 200, 10 } )
    {
        Mesh meshA = sphere;
        Mesh meshB = sphere;
        auto res = orgRes;

        // split the intersected triangles of both meshes with new vertices inside the meshes, and an intersecting edge of A;
        // several intersections can have the same triangle, then the part of it keeping its id is split again
        const VertId aFirstNewVert( meshA.topology.vertSize() );
        const VertId bFirstNewVert( meshB.topology.vertSize() );
        FaceHashMap aNew2Old, bNew2Old;
        for ( size_t i = 0; i < res.size(); i += step )
        {
            auto & mesh = res[i].isEdgeATriB() ? meshB : meshA;
            const auto f = res[i].tri();
            mesh.splitFace( f, mesh.triCenter( f ) - 0.01f * mesh.normal( f ), nullptr, res[i].isEdgeATriB() ? &bNew2Old : &aNew2Old );
        }
        const auto aEdgeIt = std::find_if( res.begin(), res.end(), []( const VarEdgeTri & et ) { return et.isEdgeATriB(); } );
        ASSERT_NE( aEdgeIt, res.end() );
        meshA.splitEdge( aEdgeIt->edge, nullptr, &aNew2Old );
        meshA.updateCachesAfterSplits( aNew2Old );
        meshB.updateCachesAfterSplits( bNew2Old );
        const int numVerts = int( meshA.topology.vertSize() + meshB.topology.vertSize() );
        EXPECT_EQ( 32 * ( numVerts - aFirstNewVert - bFirstNewVert ) > numVerts, step == 10 );

        updateCollidingEdgeTrisPrecise( res, meshA, aFirstNewVert, meshB, bFirstNewVert, conv.toInt, &xf );
        auto newRes = findCollidingEdgeTrisPrecise( meshA, meshB, conv.toInt, &xf );
        std::sort( res.begin(), res.end(), less );
        std::sort( newRes.begin(), newRes.end(), less );
        EXPECT_EQ( res, newRes );
        EXPECT_NE( res, sortedOrgRes );

        // no new vertices
        updateCollidingEdgeTrisPrecise( res, meshA, VertId( meshA.topology.vertSize() ), meshB, VertId( meshB.topology.vertSize() ), conv.toInt, &xf );
        EXPECT_EQ( res, newRes );
    }
}

MR_SUPPRESS_WARNING_POP

// checks that each face of the united mesh lies in the plane of its source face
static void checkNew2OldFaces( const Mesh& res, const Vector<ObjFaceId, FaceId>& new2old, const std::vector<const Mesh*>& srcMeshes )
{
    ASSERT_EQ( new2old.size(), res.topology.faceSize() );
    Vector<int, ObjId> numFacesPerSrc( srcMeshes.size() );
    for ( auto f : res.topology.getValidFaces() )
    {
        const auto [objId, srcF] = new2old[f];
        ASSERT_TRUE( objId.valid() && int( objId ) < int( srcMeshes.size() ) );
        const auto& src = *srcMeshes[objId];
        ASSERT_TRUE( src.topology.hasFace( srcF ) );
        ++numFacesPerSrc[objId];
        const auto n = src.normal( srcF );
        const auto p0 = src.orgPnt( src.topology.edgeWithLeft( srcF ) );
        for ( auto v : res.topology.getTriVerts( f ) )
            EXPECT_NEAR( dot( n, res.points[v] - p0 ), 0.0f, 1e-4f );
    }
    for ( auto num : numFacesPerSrc )
        EXPECT_GT( num, 0 );
}

TEST( MRMesh, UniteManyMeshesNew2OldFaces )
{
    const auto cubeA = makeCube();
    const auto cubeB = makeCube( Vector3f::diagonal( 1.0f ), Vector3f() );
    auto sphere = makeUVSphere( 1.0f, 8, 8 );
    sphere.transform( AffineXf3f::translation( Vector3f( 5, 0, 0 ) ) );
    const std::vector<const Mesh*> meshes{ &cubeA, &cubeB, &sphere };

    for ( auto mode : { NestedComponenetsMode::Remove, NestedComponenetsMode::Merge, NestedComponenetsMode::Union } )
    {
        for ( bool randomShifts : { false, true } )
        {
            Vector<ObjFaceId, FaceId> new2old;
            auto res = uniteManyMeshes( meshes, { .useRandomShifts = randomShifts, .new2oldFaces = &new2old, .nestedComponentsMode = mode } );
            ASSERT_TRUE( res.has_value() );
            EXPECT_EQ( MeshComponents::getNumComponents( *res ), size_t( 2 ) );
            checkNew2OldFaces( *res, new2old, meshes );
        }
    }

    Mesh all;
    for ( auto m : meshes )
        all.addMesh( *m );
    Vector<ObjFaceId, FaceId> new2old;
    auto res = uniteComponents( all, { .new2oldFaces = &new2old } );
    ASSERT_TRUE( res.has_value() );
    for ( auto& src : new2old )
        if ( src.objId.valid() )
            src.objId = ObjId( 0 );
    checkNew2OldFaces( *res, new2old, { &all } );
}

// the union of an open sphere with two cubes fails, so mergeOnFail merges the meshes instead
TEST( MRMesh, UniteManyMeshesMergeOnFail )
{
    auto sphere = makeUVSphere( 0.8f, 24, 24 );
    FaceBitSet hole( sphere.topology.faceSize() );
    for ( int i = 0; i < 40; ++i )
        hole.set( FaceId( i ) );
    sphere.deleteFaces( hole );
    sphere.pack();
    const auto cubeA = makeCube( Vector3f::diagonal( 1.0f ), Vector3f( 0.0f, -0.2f, -0.3f ) );
    const auto cubeB = makeCube( Vector3f::diagonal( 1.0f ), Vector3f( -0.9f, 0.1f, -0.8f ) );
    const std::vector<const Mesh*> meshes{ &sphere, &cubeA, &cubeB };
    EXPECT_FALSE( uniteManyMeshes( meshes ).has_value() );

    Vector<ObjFaceId, FaceId> new2old;
    auto res = uniteManyMeshes( meshes, { .new2oldFaces = &new2old, .mergeOnFail = true } );
    ASSERT_TRUE( res.has_value() );
    for ( auto f : res->topology.getValidFaces() )
        EXPECT_EQ( res->topology.getFaceDegree( f ), 3 );
    checkNew2OldFaces( *res, new2old, meshes );
}


// every boolean rounds all vertices of its result to the integer grid of its converters;
// with the same converters, the next boolean does not move the vertices far from its cut
TEST( MRMesh, BooleanChainGivenConverters )
{
    const auto conv = getCoordinateConverters( Box3d( Vector3d::diagonal( -1.5 ), Vector3d::diagonal( 1.5 ) ) );
    const auto subtractCube = [&conv] ( const Mesh& a, const Vector3f& center, float size )
    {
        const auto b = makeCube( Vector3f::diagonal( size ), center - Vector3f::diagonal( size / 2 ) );
        auto res = boolean( a, b, BooleanOperation::DifferenceAB, { .converters = &conv } );
        EXPECT_TRUE( res.valid() ) << res.errorString;
        return std::move( res.mesh );
    };
    const auto first = subtractCube( makeUVSphere( 1, 48, 48 ), { 0.9f, 0, 0 }, 0.5f );
    const auto second = subtractCube( first, { 0, -0.9f, 0 }, 0.7f );

    const auto less = [] ( const Vector3f& a, const Vector3f& b ) { return std::tie( a.x, a.y, a.z ) < std::tie( b.x, b.y, b.z ); };
    std::vector<Vector3f> secondPoints;
    for ( auto v : second.topology.getValidVerts() )
        secondPoints.push_back( second.points[v] );
    std::sort( secondPoints.begin(), secondPoints.end(), less );

    int numFar = 0, numMoved = 0;
    for ( auto v : first.topology.getValidVerts() )
    {
        const auto p = first.points[v];
        if ( p.y <= -0.4f )
            continue; // near the second cube
        ++numFar;
        if ( !std::binary_search( secondPoints.begin(), secondPoints.end(), p, less ) )
            ++numMoved;
    }
    EXPECT_GT( numFar, 1000 );
    EXPECT_EQ( numMoved, 0 );

    // this cube sticks out of the box of the converters
    const auto big = makeCube( Vector3f::diagonal( 1.f ), Vector3f( 1.f, 0.f, 0.f ) );
    const auto res = boolean( second, big, BooleanOperation::DifferenceAB, { .converters = &conv } );
    EXPECT_FALSE( res.valid() );
}

// all booleans of uniteManyMeshes round to one integer grid, so a vertex far from all cuts is rounded once
TEST( MRMesh, UniteManyMeshesOneGrid )
{
    std::vector<Mesh> spheres;
    for ( int i = 0; i < 8; ++i )
    {
        spheres.push_back( makeUVSphere( 1, 32, 32 ) );
        spheres.back().transform( AffineXf3f::translation( Vector3f( 1.5f * i, 0.1f * i, 0 ) ) );
    }
    std::vector<const Mesh*> meshes;
    Box3d box;
    for ( const auto& s : spheres )
    {
        meshes.push_back( &s );
        box.include( Box3d( s.computeBoundingBox() ) );
    }
    const auto res = uniteManyMeshes( meshes, { .nestedComponentsMode = NestedComponenetsMode::Union } );
    ASSERT_TRUE( res.has_value() ) << res.error();

    const auto less = [] ( const Vector3f& a, const Vector3f& b ) { return std::tie( a.x, a.y, a.z ) < std::tie( b.x, b.y, b.z ); };
    std::vector<Vector3f> resPoints;
    for ( auto v : res->topology.getValidVerts() )
        resPoints.push_back( res->points[v] );
    std::sort( resPoints.begin(), resPoints.end(), less );

    const auto conv = getCoordinateConverters( box );
    int numFar = 0, numMoved = 0;
    for ( int i = 0; i < 8; ++i )
    {
        for ( auto v : spheres[i].topology.getValidVerts() )
        {
            const auto p = spheres[i].points[v];
            bool isFar = true;
            for ( int j = std::max( 0, i - 1 ); j <= std::min( 7, i + 1 ); ++j )
                if ( j != i && ( p - Vector3f( 1.5f * j, 0.1f * j, 0 ) ).length() < 1.1f )
                    isFar = false;
            if ( !isFar )
                continue;
            ++numFar;
            if ( !std::binary_search( resPoints.begin(), resPoints.end(), conv.toFloat( conv.toInt( p ) ), less ) )
                ++numMoved;
        }
    }
    EXPECT_GT( numFar, 3000 );
    EXPECT_EQ( numMoved, 0 );
}


// a cut through the pole of a sphere, where many of its vertices are, rounds several cut vertices to one point:
// boolean collapses the edges between them, so the next boolean does not break the ties of these vertices by other ids
TEST( MRMesh, BooleanNoZeroLengthEdges )
{
    const auto sphere = makeUVSphere( 1, 32, 32 );
    const auto wedge = makeCube( Vector3f( 2, 2, 3 ), Vector3f( 0, -2, -1.5f ) ); // two faces through the poles
    BooleanResultMapper mapper;
    std::vector<EdgeLoop> cut;
    const auto res = boolean( sphere, wedge, BooleanOperation::DifferenceAB, { .mapper = &mapper, .outCutEdges = &cut } );
    ASSERT_TRUE( res.valid() ) << res.errorString;
    const auto& topology = res.mesh.topology;
    EXPECT_TRUE( topology.checkValidity() );
    EXPECT_EQ( topology.findNumHoles(), 0 );
    for ( auto ue : undirectedEdges( topology ) )
    {
        EXPECT_NE( res.mesh.orgPnt( ue ), res.mesh.destPnt( ue ) );
    }

    // zero-length edges remain if their collapse is turned off
    const auto resOff = boolean( sphere, wedge, BooleanOperation::DifferenceAB, { .collapseZeroLengthEdges = false } );
    ASSERT_TRUE( resOff.valid() ) << resOff.errorString;
    int numZeroEdges = 0;
    for ( auto ue : undirectedEdges( resOff.mesh.topology ) )
        numZeroEdges += resOff.mesh.orgPnt( ue ) == resOff.mesh.destPnt( ue );
    EXPECT_GT( numZeroEdges, 0 );
    EXPECT_GT( resOff.mesh.topology.numValidVerts(), topology.numValidVerts() );

    for ( const auto& m : mapper.maps )
    {
        for ( auto f : m.cut2newFaces )
        {
            if ( f )
            {
                EXPECT_TRUE( topology.hasFace( f ) );
            }
        }
        for ( auto e : m.old2newEdges )
        {
            if ( e )
            {
                EXPECT_TRUE( topology.hasEdge( e ) );
            }
        }
        for ( auto v : m.old2newVerts )
        {
            if ( v )
            {
                EXPECT_TRUE( topology.hasVert( v ) );
            }
        }
    }
    ASSERT_FALSE( cut.empty() );
    for ( const auto& loop : cut )
    {
        ASSERT_FALSE( loop.empty() );
        for ( size_t i = 0; i < loop.size(); ++i )
        {
            EXPECT_TRUE( topology.hasEdge( loop[i] ) );
            EXPECT_EQ( topology.dest( loop[i] ), topology.org( loop[( i + 1 ) % loop.size()] ) );
        }
    }
}

// a ball without rotation cuts a box many times, so the new cuts pass almost exactly via the vertices and edges of the old ones;
// the short edges and needle triangles there must not make the next cuts fail, and the elements of the result must be on the elements they are mapped from
TEST( MRMesh, BooleanChainMilling )
{
    struct Setup
    {
        int numBallVerts = 0;
        float step = 0;
        int numCuts = 0;
    };
    bool flipped = false;
    for ( const auto& [numBallVerts, step, numCuts] : { Setup{ 200, 0.3f, 60 }, Setup{ 500, 0.8f, 46 }, Setup{ 80, 0.8f, 64 } } )
    {
        const auto ball = makeSphere( { .radius = 1, .numMeshVertices = numBallVerts } );
        const int nx = int( 12 / step + 1e-3f ) + 1;
        auto stock = makeCube( Vector3f( 16, 9, 10 ), Vector3f() );
        for ( int i = 0; i < numCuts; ++i )
        {
            const int iy = i / nx;
            const int ix = iy % 2 ? nx - 1 - i % nx : i % nx; // zigzag
            const auto xf = AffineXf3f::translation( Vector3f( 2 + float( ix ) * step, 2 + float( iy ) * step, 10.7f ) );
            BooleanResultMapper mapper;
            std::vector<EdgeLoop> cut;
            auto res = boolean( stock, ball, BooleanOperation::DifferenceAB, { .rigidB2A = &xf, .mapper = &mapper, .outCutEdges = &cut,
                .fixTinyDegeneracies = true } );
            ASSERT_TRUE( res.valid() ) << numBallVerts << " vertices, cut " << i << ": " << res.errorString;
            const auto& mesh = res.mesh;
            const auto& topology = mesh.topology;
            ASSERT_TRUE( topology.checkValidity() );
            EXPECT_EQ( topology.findNumHoles(), 0 );

            constexpr double eps = 1e-4;
            FaceBitSet mappedFaces( topology.faceSize() );
            const auto newFaces = mapper.newFaces();
            for ( auto obj : { BooleanResultMapper::MapObject::A, BooleanResultMapper::MapObject::B } )
            {
                const bool isA = obj == BooleanResultMapper::MapObject::A;
                const auto& old = isA ? stock : ball;
                auto oldPnt = [&] ( VertId v ) { return Vector3d( isA ? old.points[v] : xf( old.points[v] ) ); };

                const auto new2old = mapper.getNew2OldFaceMap( obj );
                for ( auto f : topology.getValidFaces() )
                {
                    const auto of = f < new2old.size() ? new2old[f] : FaceId{};
                    if ( !of )
                        continue;
                    EXPECT_FALSE( mappedFaces.test_set( f ) );
                    const auto vs = old.topology.getTriVerts( of );
                    const Vector3d center( mesh.triCenter( f ) );
                    const auto a = oldPnt( vs[0] ), b = oldPnt( vs[1] ), c = oldPnt( vs[2] );
                    EXPECT_LT( ( closestPointInTriangle( center, a, b, c ).first - center ).length(), eps );
                    if ( newFaces.test( f ) )
                        continue;
                    // not new face is the same triangle as before
                    const auto nvs = topology.getTriVerts( f );
                    for ( const auto& p : { a, b, c } )
                    {
                        EXPECT_TRUE( std::any_of( nvs.begin(), nvs.end(), [&] ( VertId v ) { return ( Vector3d( mesh.points[v] ) - p ).length() < eps; } ) );
                    }
                }

                const auto& maps = mapper.getMaps( obj );
                flipped = flipped || maps.flippedFaces.any();
                for ( auto ue : undirectedEdges( old.topology ) )
                {
                    const auto e = ue < maps.old2newEdges.size() ? maps.old2newEdges[ue] : EdgeId{};
                    if ( !e )
                        continue;
                    ASSERT_TRUE( topology.hasEdge( e ) );
                    const LineSegm3d segm( oldPnt( old.topology.org( ue ) ), oldPnt( old.topology.dest( ue ) ) );
                    for ( auto v : { topology.org( e ), topology.dest( e ) } )
                    {
                        const Vector3d p( mesh.points[v] );
                        EXPECT_LT( ( closestPointOnLineSegm( p, segm ) - p ).length(), eps );
                    }
                }
                for ( auto v : old.topology.getValidVerts() )
                {
                    const auto nv = v < maps.old2newVerts.size() ? maps.old2newVerts[v] : VertId{};
                    if ( !nv )
                        continue;
                    ASSERT_TRUE( topology.hasVert( nv ) );
                    EXPECT_LT( ( Vector3d( mesh.points[nv] ) - oldPnt( v ) ).length(), eps );
                }
            }
            EXPECT_EQ( mappedFaces.count(), topology.numValidFaces() );

            for ( const auto& loop : cut )
            {
                for ( size_t j = 0; j < loop.size(); ++j )
                {
                    ASSERT_TRUE( topology.hasEdge( loop[j] ) );
                    EXPECT_EQ( topology.dest( loop[j] ), topology.org( loop[( j + 1 ) % loop.size()] ) );
                }
            }
            stock = std::move( res.mesh );
        }
    }
    EXPECT_TRUE( flipped );
}

// fixTinyDegeneracies does not need collapseZeroLengthEdges
TEST( MRMesh, BooleanDegeneracyOptions )
{
    const auto ball = makeSphere( { .radius = 1, .numMeshVertices = 80 } );
    auto stock = makeCube( Vector3f( 16, 9, 10 ), Vector3f() );
    int numZeroCollapsed = 0, numTinyCollapsed = 0;
    for ( int i = 0; i < 40; ++i )
    {
        const int iy = i / 16;
        const int ix = iy % 2 ? 15 - i % 16 : i % 16; // zigzag
        const auto xf = AffineXf3f::translation( Vector3f( 2 + float( ix ) * 0.8f, 2 + float( iy ) * 0.8f, 10.7f ) );
        auto cut = [&] ( bool zero, bool tiny )
        {
            auto res = boolean( stock, ball, BooleanOperation::DifferenceAB,
                { .rigidB2A = &xf, .collapseZeroLengthEdges = zero, .fixTinyDegeneracies = tiny } );
            EXPECT_TRUE( res.valid() ) << "cut " << i << ": " << res.errorString;
            EXPECT_TRUE( res.mesh.topology.checkValidity() );
            return std::move( res.mesh );
        };
        const auto none = cut( false, false );
        const auto zero = cut( true, false );
        const auto tiny = cut( false, true );
        const int numVerts = none.topology.numValidVerts();
        numZeroCollapsed += numVerts - zero.topology.numValidVerts();
        numTinyCollapsed += numVerts - tiny.topology.numValidVerts();
        EXPECT_LE( tiny.topology.numValidVerts(), zero.topology.numValidVerts() );

        stock = cut( true, true );
        EXPECT_EQ( stock, tiny );
    }
    EXPECT_GT( numTinyCollapsed, numZeroCollapsed );
}

// if all edges of a cut loop have zero length, then the loop disappears instead of becoming empty
TEST( MRMesh, BooleanNoEmptyCutLoops )
{
    const auto a = makeCube();
    int numLoops = 0;
    for ( int code = 0; code < 125; ++code )
    {
        auto b = makeCube();
        b.transform( AffineXf3f::translation( 0.5f * Vector3f( float( code % 5 - 2 ), float( code / 5 % 5 - 2 ), float( code / 25 - 2 ) ) ) );
        for ( auto op : { BooleanOperation::Union, BooleanOperation::Intersection, BooleanOperation::DifferenceAB } )
        {
            std::vector<EdgeLoop> cut;
            const auto res = boolean( a, b, op, { .outCutEdges = &cut } );
            EXPECT_TRUE( res.valid() ) << res.errorString;
            for ( const auto& loop : cut )
            {
                EXPECT_FALSE( loop.empty() );
            }
            numLoops += int( cut.size() );
        }
    }
    EXPECT_GT( numLoops, 0 );
}

// chains of boxes cut a sphere through its poles; one chain is no stable test, so the passed chains are counted
TEST( MRMesh, BooleanChainThroughPole )
{
    int numPassed[2] = {}; // without and with the collapse of zero-length edges
    for ( bool collapse : { false, true } )
    {
        for ( float width : { 0.1f, 0.15f, 0.25f, 0.5f, 2.f } )
        {
            for ( float angle0 : { 0.f, 0.06f, 0.1f, 0.2f } )
            {
                auto mesh = makeUVSphere( 1, 32, 32 );
                bool passed = true;
                for ( int i = 0; passed && i < 8; ++i )
                {
                    auto box = makeCube( Vector3f( 2, width, 3 ), Vector3f( 0, 0, -1.5f ) );
                    box.transform( AffineXf3f::linear( Matrix3f::rotation( Vector3f::plusZ(), angle0 + float( i ) ) ) );
                    auto res = boolean( mesh, box, BooleanOperation::DifferenceAB, { .collapseZeroLengthEdges = collapse } );
                    passed = res.valid();
                    mesh = std::move( res.mesh );
                }
                numPassed[collapse] += passed;
            }
        }
    }
    EXPECT_GT( numPassed[1], numPassed[0] );
}

} //namespace MR
