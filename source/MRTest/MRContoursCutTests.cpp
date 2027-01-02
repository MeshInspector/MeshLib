#include <MRMesh/MRContoursCut.h>
#include <MRMesh/MRMesh.h>
#include <gtest/gtest.h>
#include <MRMesh/MRMeshBuilder.h>
#include <MRMesh/MRTorus.h>
#include <MRMesh/MRCube.h>
#include <MRMesh/MREdgePaths.h>
#include <MRMesh/MRRingIterator.h>
#include <MRMesh/MRPlane3.h>
#include <MRMesh/MRConstants.h>
#include <MRMesh/MRVector2.h>
#include <MRMesh/MRMakePlane.h>
#include <MRMesh/MRMeshComponents.h>
#include <MRMesh/MRFillContour.h>
#include <MRMesh/MRMeshBoolean.h>
#include <MRMesh/MRBooleanOperation.h>
#include <MRMesh/MRCylinder.h>
#include <MRMesh/MR2DContoursTriangulation.h>
#include <MRMesh/MRMakeSphereMesh.h>
#include <MRMesh/MRMovementBuildBody.h>
#include <MRMesh/MRSurfacePath.h>
#include <MRMesh/MRRegularGridMesh.h>
#include <MRMesh/MRFillContourByGraphCut.h>
#include <MRMesh/MREdgeMetric.h>
#include <tbb/global_control.h>
#include <tbb/task_arena.h>
#include <algorithm>
#include <cmath>
#include <random>

namespace MR
{

namespace
{

// cutMesh expects every two consecutive intersections of a contour to lie in one face
bool haveCommonFace( const MeshTopology& topology, const OneMeshIntersection& a, const OneMeshIntersection& b )
{
    auto facesOf = [&] ( const OneMeshIntersection& inter )
    {
        std::vector<FaceId> res;
        if ( auto v = inter.vert() )
        {
            for ( auto e : orgRing( topology, v ) )
                if ( auto f = topology.left( e ) )
                    res.push_back( f );
        }
        else if ( auto e = inter.edge() )
        {
            for ( auto f : { topology.left( e ), topology.right( e ) } )
                if ( f )
                    res.push_back( f );
        }
        else
            res.push_back( inter.face() );
        return res;
    };
    const auto fa = facesOf( a ), fb = facesOf( b );
    return std::any_of( fa.begin(), fa.end(), [&] ( FaceId f ) { return std::find( fb.begin(), fb.end(), f ) != fb.end(); } );
}

// checks offset contours: every closed one ends where it starts, every open one goes from a boundary edge to a boundary edge,
// no step leaves the faces; then cuts the mesh with them; returns the number of open contours
int checkOffsetContoursAndCut( const Mesh& mesh, const OneMeshContours& contours )
{
    const auto& topology = mesh.topology;
    int numOpen = 0;
    for ( size_t c = 0; c < contours.size(); ++c )
    {
        const auto& in = contours[c].intersections;
        EXPECT_GE( in.size(), 2 ) << "contour " << c;
        if ( in.size() < 2 )
            continue;
        for ( size_t i = 0; i + 1 < in.size(); ++i )
        {
            EXPECT_TRUE( haveCommonFace( topology, in[i], in[i + 1] ) ) << "contour " << c << ": intersections " << i << " and " << i + 1 << " have no common face";
        }
        if ( contours[c].closed )
        {
            EXPECT_EQ( in.front().coordinate, in.back().coordinate ) << "contour " << c;
            EXPECT_TRUE( in.front().samePrimitive( in.back() ) ) << "contour " << c;
            continue;
        }
        ++numOpen;
        for ( const auto& end : { in.front(), in.back() } )
        {
            auto e = end.edge();
            EXPECT_TRUE( e && topology.isBdEdge( e ) ) << "contour " << c << " is open, but does not end on the boundary";
        }
    }

    // open contours are cut from boundary to boundary
    auto cut = mesh;
    auto res = cutMesh( cut, contours );
    EXPECT_TRUE( cut.topology.checkValidity() );
    EXPECT_TRUE( res.fbsWithContourIntersections.none() );
    EXPECT_EQ( res.resultCut.size(), contours.size() );
    EXPECT_EQ( cut.topology.findNumHoles(), topology.findNumHoles() );
    return numOpen;
}

// 3x3 squares in XY plane, vertex 4 * y + x is at ( x, y ), with faces ( v, v + 1, v + 5 ) and ( v, v + 5, v + 4 ) in square v
Mesh makeSquares3x3()
{
    Mesh mesh;
    Triangulation t;
    for ( int y = 0; y < 4; ++y )
        for ( int x = 0; x < 4; ++x )
            mesh.points.push_back( Vector3f( float( x ), float( y ), 0.0f ) );
    for ( int y = 0; y < 3; ++y )
        for ( int x = 0; x < 3; ++x )
        {
            const VertId v( 4 * y + x );
            t.push_back( { v, v + 1, v + 5 } );
            t.push_back( { v, v + 5, v + 4 } );
        }
    mesh.topology = MeshBuilder::fromTriangles( t );
    return mesh;
}

} //anonymous namespace

// the path from the last point back to the first one is empty, and the first path crosses the edge exactly at the last point
TEST( MRMesh, ClosedContourWithEmptyWrapAroundPath )
{
    VertCoords points;
    Triangulation t;
    for ( int y = 0; y < 6; ++y )
        for ( int x = 0; x < 6; ++x )
            points.emplace_back( float( x ), float( y ), 0.0f );
    for ( int y = 0; y < 5; ++y )
        for ( int x = 0; x < 5; ++x )
        {
            const VertId a( y * 6 + x ), b( a + 1 ), c( a + 6 ), d( a + 7 );
            t.push_back( { a, b, d } );
            t.push_back( { a, d, c } );
        }
    Mesh mesh;
    mesh.points = std::move( points );
    mesh.topology = MeshBuilder::fromTriangles( t );

    std::vector<MeshTriPoint> mtps;
    for ( auto p : { Vector3f( 1.5f, 0.9f, 0 ), Vector3f( 1.5f, 2.5f, 0 ), Vector3f( 3.5f, 2.5f, 0 ), Vector3f( 3.5f, 0.9f, 0 ), Vector3f( 1.5f, 1, 0 ) } )
        mtps.push_back( mesh.projectPoint( p ).mtp( mesh.topology ) );
    mtps.push_back( mtps.front() );

    auto contour = surfaceLineToMeshContour( mesh, mtps );
    ASSERT_TRUE( contour.has_value() );
    EXPECT_TRUE( contour->closed );
    for ( const auto& inter : contour->intersections )
        EXPECT_TRUE( inter.face() || inter.edge() || inter.vert() );

    auto cutCopy = mesh;
    auto res = cutMesh( cutCopy, { *contour } );
    EXPECT_TRUE( res.fbsWithContourIntersections.none() );
    EXPECT_EQ( res.resultCut.size(), 1 );

    // the first point takes over the last intersection of the path to the last point, and must still be the contour start
    mtps.clear();
    for ( auto p : { Vector3f( 1.5f, 0.9f, 0 ), Vector3f( 1.5f, 2.5f, 0 ), Vector3f( 3.5f, 2.5f, 0 ), Vector3f( 3.5f, 1.5f, 0 ), Vector3f( 1.5f, 1, 0 ) } )
        mtps.push_back( mesh.projectPoint( p ).mtp( mesh.topology ) );
    mtps.push_back( mtps.front() );
    std::vector<int> pivots;
    contour = surfaceLineToMeshContour( mesh, mtps, SearchPathSettings{}, &pivots );
    ASSERT_TRUE( contour.has_value() );
    ASSERT_EQ( pivots.size(), mtps.size() );
    EXPECT_EQ( pivots.front(), 0 );
    EXPECT_EQ( pivots.back(), 0 );
    int lastPivot = -1;
    for ( size_t i = 0; i + 1 < pivots.size(); ++i )
    {
        if ( pivots[i] < 0 )
            continue;
        EXPECT_GT( pivots[i], lastPivot );
        lastPivot = pivots[i];
    }
}

TEST( MRMesh, IsConnectedPath )
{
    const auto mesh = makeTorus( 1.0f, 0.3f, 32, 16 );
    const MeshTriPoint start( mesh.topology.edgeWithLeft( 1_f ), { 1 / 3.f, 1 / 3.f } );
    const MeshTriPoint end( mesh.topology.edgeWithLeft( 300_f ), { 1 / 3.f, 1 / 3.f } );
    const MeshTriPoint nearStart( mesh.topology.edgeWithLeft( 1_f ), { 0.25f, 0.5f } );

    auto path = computeGeodesicPath( mesh, start, end, GeodesicPathApprox::DijkstraBiDir );
    ASSERT_TRUE( path.has_value() );
    ASSERT_GE( path->size(), 3 );
    EXPECT_TRUE( isConnectedPath( mesh.topology, start, *path, end ) );
    EXPECT_FALSE( isConnectedPath( mesh.topology, end, *path, start ) );

    auto noLast = *path;
    noLast.pop_back();
    EXPECT_FALSE( isConnectedPath( mesh.topology, start, noLast, end ) );

    auto noMiddle = *path;
    noMiddle.erase( noMiddle.begin() + noMiddle.size() / 2 );
    EXPECT_FALSE( isConnectedPath( mesh.topology, start, noMiddle, end ) );

    EXPECT_FALSE( isConnectedPath( mesh.topology, start, {}, end ) );
    EXPECT_TRUE( isConnectedPath( mesh.topology, start, {}, nearStart ) );
}

TEST( MRMesh, SurfaceLineDisconnectedPath )
{
    const auto mesh = makeTorus( 1.0f, 0.3f, 8, 4 );
    const std::vector<MeshTriPoint> mtps{
        MeshTriPoint( mesh.topology.edgeWithLeft( 1_f ), { 1 / 3.f, 1 / 3.f } ),
        MeshTriPoint( mesh.topology.edgeWithLeft( 17_f ), { 1 / 3.f, 1 / 3.f } ) };

    auto contour = surfaceLineToMeshContour( mesh, mtps, SearchPathSettings{} );
    ASSERT_TRUE( contour.has_value() );

    // the connector stops one point short of the end
    MeshTriPointsConnector truncated = [&] ( const MeshTriPoint& start, const MeshTriPoint& end, int, int ) -> Expected<SurfacePath>
    {
        auto sp = computeGeodesicPath( mesh, start, end, GeodesicPathApprox::DijkstraBiDir );
        if ( !sp || sp->empty() )
            return unexpected( "no path" );
        sp->pop_back();
        return *sp;
    };
    contour = surfaceLineToMeshContour( mesh, mtps, truncated );
    EXPECT_FALSE( contour.has_value() );

    // the connector returns no path for points from different triangles
    MeshTriPointsConnector empty = [] ( const MeshTriPoint&, const MeshTriPoint&, int, int ) -> Expected<SurfacePath>
    {
        return SurfacePath{};
    };
    contour = surfaceLineToMeshContour( mesh, mtps, empty );
    EXPECT_FALSE( contour.has_value() );
}

TEST( MRMesh, BooleanIntersectionsSort )
{
    Mesh meshA;
    meshA.points = VertCoords
    {
        { 8.95297337f, 14.3548975f,-0.212119192f },
        { 8.98828983f, 14.3914976f,-0.198161319f },
        { 8.92162418f, 14.4169340f,-0.203402281f },
        { 8.95297337f, 14.4501600f,-0.191835344f }
    };
    Triangulation tA =
    {
        { 0_v, 1_v, 3_v },
        { 0_v, 3_v, 2_v }
    };
    meshA.topology = MeshBuilder::fromTriangles( tA );

    Mesh meshB;
    meshB.points = VertCoords
    {
        { 8.91892719f, 14.3419390f, -0.208497435f },
        { 8.99423218f, 14.4023476f, -0.208966389f },
        { 9.00031281f, 14.4126110f, -0.209267750f },
        { 8.99934673f, 14.4161797f, -0.209171638f },
        { 8.91623878f, 14.3510427f, -0.205425277f }
    };
    Triangulation tB =
    {
        { 0_v, 1_v, 2_v },
        { 0_v, 2_v, 4_v },
        { 2_v, 3_v, 4_v }
    };
    meshB.topology = MeshBuilder::fromTriangles( tB );
    auto converters = getVectorConverters( meshA, meshB );
    auto intersections = findCollidingEdgeTrisPrecise( meshA, meshB, converters.toInt );
    auto contours = orderIntersectionContours( meshA.topology, meshB.topology, intersections );
    OneMeshContours meshAContours, meshBContours;
    getOneMeshIntersectionContours( meshA, meshB, contours, &meshAContours, &meshBContours, converters );

    SortIntersectionsData dataForA{meshB,contours,converters.toInt,nullptr,meshA.topology.vertSize(),false};

    Vector3f aNorm;
    for ( auto f : meshA.topology.getValidFaces() )
        aNorm += meshA.dirDblArea( f );
    aNorm = aNorm.normalized();
    CutMeshParameters params;
    params.sortData = &dataForA;
    cutMesh( meshA, meshAContours, params );

    for ( auto f : meshA.topology.getValidFaces() )
        EXPECT_TRUE( dot( meshA.dirDblArea( f ), aNorm ) > 0.0f );
}

// a closed contour going along a boundary edge must not reference the missing face behind it
TEST( MRMesh, ClosedContourAlongBoundaryEdge )
{
    Mesh mesh;
    mesh.points = VertCoords{ { 0, 0, 0 }, { 1, 0, 0.3f }, { 0, 1, 0 }, { 1, 1, 0.3f } };
    mesh.topology = MeshBuilder::fromTriangles( Triangulation{ { 0_v, 1_v, 2_v }, { 1_v, 3_v, 2_v } } );

    std::vector<MeshTriPoint> mtps;
    for ( auto p : { Vector3f( 0, 0.8f, 0 ), Vector3f( 0, 0, 0.005f ), Vector3f( 0, 0.7f, 0 ), Vector3f( 1.3f, 0.2f, 0.36f ) } )
        mtps.push_back( mesh.projectPoint( p ).mtp( mesh.topology ) );
    mtps.push_back( mtps.front() );

    auto contour = surfaceLineToMeshContour( mesh, mtps );
    ASSERT_TRUE( contour.has_value() );
    EXPECT_GE( contour->intersections.size(), 4u );
    for ( const auto& inter : contour->intersections )
        EXPECT_TRUE( inter.face() || inter.edge() || inter.vert() );

    auto res = cutMesh( mesh, { *contour } );
    EXPECT_TRUE( mesh.topology.checkValidity() );
    EXPECT_TRUE( res.fbsWithContourIntersections.none() );
    EXPECT_EQ( res.resultCut.size(), 1 );
}

// the contour goes along boundary edge W-V and turns back in V to a point on the same edge
TEST( MRMesh, CutMeshContourTurnsBackOnBoundary )
{
    // 4x2 squares in XY plane, vertex 5 * y + x is at ( x, y )
    Mesh mesh;
    Triangulation t;
    for ( int y = 0; y < 3; ++y )
        for ( int x = 0; x < 5; ++x )
            mesh.points.push_back( Vector3f( float( x ), float( y ), 0.0f ) );
    for ( int y = 0; y < 2; ++y )
    {
        for ( int x = 0; x < 4; ++x )
        {
            const VertId v( 5 * y + x );
            t.push_back( { v, v + 1, v + 6 } );
            t.push_back( { v, v + 6, v + 5 } );
        }
    }
    mesh.topology = MeshBuilder::fromTriangles( t );

    const VertId w( 1 ), v( 2 );
    const auto wv = mesh.topology.findEdge( w, v );
    ASSERT_TRUE( mesh.topology.isBdEdge( wv ) );
    const MeshTriPoint mtpV( MeshEdgePoint( mesh.topology.findEdge( v, 8_v ), 0.0f ) );
    // otherwise V and the next point are taken as two points on the same edge, and V is dropped
    ASSERT_NE( mtpV.onEdge( mesh.topology ).e.undirected(), wv.undirected() );
    const MeshTriPoint mtpW = mesh.toTriPoint( w );
    const MeshTriPoint nearV( MeshEdgePoint( wv, 0.9f ) );
    const MeshTriPoint inside = findProjection( Vector3f( 1.3f, 1.6f, 0.0f ), mesh ).mtp( mesh.topology );

    auto contour = surfaceLineToMeshContour( mesh, { mtpW, mtpV, nearV, inside, mtpW } );
    ASSERT_TRUE( contour.has_value() );
    ASSERT_TRUE( contour->closed );
    for ( const auto& inter : contour->intersections )
    {
        // V can be in a face here, but it must be a face of W-V, shared with the neighbor intersections
        if ( auto f = inter.face(); f && inter.coordinate == mesh.points[v] )
        {
            ASSERT_TRUE( f == mesh.topology.left( wv ) || f == mesh.topology.right( wv ) );
        }
    }

    auto res = cutMesh( mesh, { *contour }, { .forceFillMode = CutMeshParameters::ForceFill::All } );
    EXPECT_TRUE( mesh.topology.checkValidity() );
    EXPECT_TRUE( res.fbsWithContourIntersections.none() );
    EXPECT_EQ( res.resultCut.size(), 1 );
}

// the contour goes along the boundary through corner vertex C, whose boundary edges have the hole between them:
// the vertex before C and the point after it on the other boundary edge of C have no common face
TEST( MRMesh, ContourThroughBoundaryCorner )
{
    // 4x2 squares in XY plane, vertex 5 * y + x is at ( x, y ); corner C = 0 has faces (0,1,6) and (0,6,5)
    Mesh mesh;
    Triangulation t;
    for ( int y = 0; y < 3; ++y )
        for ( int x = 0; x < 5; ++x )
            mesh.points.push_back( Vector3f( float( x ), float( y ), 0.0f ) );
    for ( int y = 0; y < 2; ++y )
    {
        for ( int x = 0; x < 4; ++x )
        {
            const VertId v( 5 * y + x );
            t.push_back( { v, v + 1, v + 6 } );
            t.push_back( { v, v + 6, v + 5 } );
        }
    }
    mesh.topology = MeshBuilder::fromTriangles( t );
    const auto& topology = mesh.topology;

    const VertId a( 1 ), c( 0 ), b( 5 );
    const auto cb = topology.findEdge( c, b );
    ASSERT_TRUE( topology.isBdEdge( cb ) );
    ASSERT_TRUE( topology.isBdEdge( topology.findEdge( c, a ) ) );
    const MeshTriPoint mtpA = mesh.toTriPoint( a );
    const MeshTriPoint onCB( MeshEdgePoint( cb, 0.5f ) );
    const MeshTriPoint before = findProjection( Vector3f( 1.6f, 0.3f, 0.0f ), mesh ).mtp( mesh.topology );
    const MeshTriPoint after = findProjection( Vector3f( 0.3f, 1.5f, 0.0f ), mesh ).mtp( mesh.topology );
    const MeshTriPoint cOnOtherEdge = mesh.toTriPoint( c );
    ASSERT_NE( cOnOtherEdge.onEdge( topology ).e.undirected(), cb.undirected() );
    // C stored so that onEdge() gives C-B: the cleanup of duplicates drops C as a second point on the edge of the next point,
    // and the path from A to the point on C-B goes inside the mesh
    MeshTriPoint cOnCB;
    for ( auto e : orgRing( topology, c ) )
        if ( MeshTriPoint( e, TriPointf( 0, 0 ) ).onEdge( topology ).e.undirected() == cb.undirected() )
            cOnCB = MeshTriPoint( e, TriPointf( 0, 0 ) );
    ASSERT_EQ( cOnCB.inVertex( topology ), c );
    for ( const auto& mtpC : { cOnOtherEdge, cOnCB } )
    {
        // forward: vertex A, C, the point on C-B (the vertex-edge test dropped C); backward: the same points in reverse order
        for ( bool forward : { true, false } )
        {
            SCOPED_TRACE( std::string( mtpC.e == cOnCB.e ? "C on C-B" : "C on another edge" ) + ( forward ? ", forward" : ", backward" ) );
            auto contour = forward ?
                surfaceLineToMeshContour( mesh, { before, mtpA, mtpC, onCB, after, before } ) :
                surfaceLineToMeshContour( mesh, { after, onCB, mtpC, mtpA, before, after } );
            ASSERT_TRUE( contour.has_value() );
            ASSERT_TRUE( contour->closed );
            // cutMesh relies on it
            for ( size_t i = 0; i + 1 < contour->intersections.size(); ++i )
            {
                EXPECT_TRUE( haveCommonFace( topology, contour->intersections[i], contour->intersections[i + 1] ) )
                    << "intersections " << i << " and " << i + 1 << " have no common face";
            }

            auto cut = mesh;
            auto res = cutMesh( cut, { *contour }, { .forceFillMode = CutMeshParameters::ForceFill::All } );
            EXPECT_TRUE( cut.topology.checkValidity() );
            EXPECT_TRUE( res.fbsWithContourIntersections.none() );
            EXPECT_EQ( res.resultCut.size(), 1 );
            // an edge across the hole at C would split the boundary
            EXPECT_EQ( cut.topology.findNumHoles(), 1 );
        }
    }
}

// the contour touches a boundary edge of ear tip E (boundary vertex with one face) and returns into that face
TEST( MRMesh, ContourTouchesBoundaryAtEarTip )
{
    // 3x3 squares in XY plane, vertex 4 * y + x is at ( x, y ); the first square has diagonal 1-4, so E = 0 has the only face (0,1,4)
    Mesh mesh;
    Triangulation t;
    for ( int y = 0; y < 4; ++y )
        for ( int x = 0; x < 4; ++x )
            mesh.points.push_back( Vector3f( float( x ), float( y ), 0.0f ) );
    t.push_back( { 0_v, 1_v, 4_v } );
    t.push_back( { 1_v, 5_v, 4_v } );
    for ( int y = 0; y < 3; ++y )
    {
        for ( int x = y == 0 ? 1 : 0; x < 3; ++x )
        {
            const VertId v( 4 * y + x );
            t.push_back( { v, v + 1, v + 5 } );
            t.push_back( { v, v + 5, v + 4 } );
        }
    }
    mesh.topology = MeshBuilder::fromTriangles( t );
    const auto e01 = mesh.topology.findEdge( 0_v, 1_v ), e04 = mesh.topology.findEdge( 0_v, 4_v );
    ASSERT_TRUE( mesh.topology.isBdEdge( e01 ) && mesh.topology.isBdEdge( e04 ) );
    const MeshTriPoint inEar = findProjection( Vector3f( 0.3f, 0.3f, 0.0f ), mesh ).mtp( mesh.topology );
    const MeshTriPoint inside = findProjection( Vector3f( 1.5f, 1.6f, 0.0f ), mesh ).mtp( mesh.topology );

    // three closed contours, each touches a boundary edge of E and returns into the ear face:
    // 1. V4 -> point on E-1 -> inside the ear face;
    // 2. inside the ear face -> point on E-4 -> V1;
    // 3. inside the ear face -> point on E-4 -> point on E-1.
    // On master the point on the boundary edge was kept with the hole as its face towards the intersection before it (1)
    // or after it (2, 3), and cutMesh joined them through the hole: the cut split the boundary loop (1, 2) or filled the outer hole (3)
    for ( const auto& mtps : { std::vector<MeshTriPoint>{ mesh.toTriPoint( 4_v ), MeshTriPoint( MeshEdgePoint( e01, 0.5f ) ), inEar, inside },
                               std::vector<MeshTriPoint>{ inEar, MeshTriPoint( MeshEdgePoint( e04, 0.5f ) ), mesh.toTriPoint( 1_v ), inside },
                               std::vector<MeshTriPoint>{ inEar, MeshTriPoint( MeshEdgePoint( e04, 0.5f ) ), MeshTriPoint( MeshEdgePoint( e01, 0.5f ) ), inside } } )
    {
        auto closedMtps = mtps;
        closedMtps.push_back( mtps.front() );
        auto contour = surfaceLineToMeshContour( mesh, closedMtps );
        ASSERT_TRUE( contour.has_value() );
        ASSERT_TRUE( contour->closed );

        Mesh cut = mesh;
        auto res = cutMesh( cut, { *contour }, { .forceFillMode = CutMeshParameters::ForceFill::All } );
        EXPECT_TRUE( cut.topology.checkValidity() );
        EXPECT_TRUE( res.fbsWithContourIntersections.none() );
        EXPECT_EQ( res.resultCut.size(), 1 );
        EXPECT_EQ( cut.topology.findNumHoles(), 1 );
        EXPECT_NEAR( cut.area(), mesh.area(), 1e-5f );
    }
}

// the contour goes along edge A-B of face (A,B,C), then back into that face to a point on edge A-C
TEST( MRMesh, CutMeshContourTurnsInsideFace )
{
    const Mesh mesh = makeSquares3x3();
    const auto& topology = mesh.topology;

    // inside the mesh, and with B-C on the boundary
    for ( auto [a, b, c, q] : { std::tuple{ 10_v, 5_v, 6_v, Vector3f( 2.3f, 1.8f, 0.0f ) }, std::tuple{ 6_v, 1_v, 2_v, Vector3f( 2.3f, 0.6f, 0.0f ) } } )
    {
        // the step A-B removes face (A,B,C) on its left, the step B -> point on A-C goes in it again
        const auto ab = topology.findEdge( a, b );
        ASSERT_EQ( topology.dest( topology.next( ab ) ), c );
        const auto ac = topology.findEdge( a, c );
        ASSERT_EQ( topology.dest( topology.prev( ac ) ), b );
        OneMeshContour contour;
        contour.closed = true;
        contour.intersections = {
            { a, mesh.points[a] },
            { b, mesh.points[b] },
            { ac, 0.5f * ( mesh.points[a] + mesh.points[c] ) },
            { topology.left( ac ), q },
            { a, mesh.points[a] } };

        Mesh cut = mesh;
        auto res = cutMesh( cut, { contour }, { .forceFillMode = CutMeshParameters::ForceFill::All } );
        EXPECT_TRUE( cut.topology.checkValidity() );
        EXPECT_TRUE( res.fbsWithContourIntersections.none() );
        EXPECT_EQ( res.resultCut.size(), 1 );
        // the part of (A,B,C) between B, C and the new point was not filled
        EXPECT_EQ( cut.topology.findNumHoles(), 1 );
        EXPECT_NEAR( cut.area(), mesh.area(), 1e-5f );
    }
}

// a closed contour leaves a mesh vertex into a face and comes back from the same face,
// so both its edges at the vertex go in the place of that face, in the order of their directions
TEST( MRMesh, CutMeshContourLeavesAndEntersVertexInOneFace )
{
    const Mesh mesh = makeSquares3x3();

    // face (5, 6, 10) and two points in it
    const auto v = 5_v;
    const auto f = mesh.topology.left( mesh.topology.findEdge( v, 6_v ) );
    const Vector3f p( 1.8f, 1.2f, 0.0f ), q( 1.8f, 1.6f, 0.0f );
    for ( bool ccw : { true, false } )
    {
        OneMeshContour contour;
        contour.closed = true;
        contour.intersections = {
            { v, mesh.points[v] },
            { f, ccw ? p : q },
            { f, ccw ? q : p },
            { v, mesh.points[v] } };

        Mesh cut = mesh;
        auto res = cutMesh( cut, { contour } );
        EXPECT_TRUE( cut.topology.checkValidity() ) << ccw;
        EXPECT_TRUE( res.fbsWithContourIntersections.none() ) << ccw;
        ASSERT_EQ( res.resultCut.size(), 1 );
        EXPECT_EQ( cut.topology.findNumHoles(), 1 ) << ccw;
        EXPECT_NEAR( cut.area(), mesh.area(), 1e-5f ) << ccw;
        // the triangle (v, p, q) is on the left of a counterclockwise contour
        const auto inside = fillContourLeft( cut.topology, res.resultCut[0] );
        EXPECT_NEAR( cut.area( ccw ? inside : cut.topology.getValidFaces() - inside ), 0.16f, 1e-5f ) << ccw;
    }
}

// a closed contour goes from a mesh vertex to a point in a face and back to the vertex, then around a loop in the next face or not,
// starting at every point (at the touched point too: x, v, ..., v, x and x, v, x): the cut goes along one edge to the point and back,
// with no hole of two edges between them to fill
TEST( MRMesh, CutMeshContourTouchesPointFromVertex )
{
    const Mesh mesh = makeSquares3x3();

    // faces (5, 6, 10) and (5, 10, 9)
    const auto v = 5_v;
    const auto f = mesh.topology.left( mesh.topology.findEdge( v, 6_v ) );
    const auto g = mesh.topology.left( mesh.topology.findEdge( v, 10_v ) );
    const OneMeshIntersection iv{ v, mesh.points[v] }, ix{ f, Vector3f( 1.8f, 1.2f, 0.0f ) };
    for ( const auto& points : { std::vector{ iv, ix, iv, OneMeshIntersection{ g, Vector3f( 1.6f, 1.8f, 0.0f ) },
        OneMeshIntersection{ g, Vector3f( 1.2f, 1.6f, 0.0f ) } }, std::vector{ iv, ix } } )
    {
        const int n = int( points.size() );
        for ( int start = 0; start < n; ++start )
        {
            SCOPED_TRACE( testing::Message() << n << " points, start " << start );
            OneMeshContour contour;
            contour.closed = true;
            for ( int i = 0; i <= n; ++i )
                contour.intersections.push_back( points[( start + i ) % n] );

            Mesh cut = mesh;
            auto res = cutMesh( cut, { contour } );
            EXPECT_TRUE( cut.topology.checkValidity() );
            EXPECT_TRUE( res.fbsWithContourIntersections.none() );
            ASSERT_EQ( res.resultCut.size(), 1 );
            ASSERT_EQ( res.resultCut[0].size(), n );
            // the path edges from v to x and back
            const int vx = ( n - start ) % n;
            EXPECT_EQ( res.resultCut[0][( vx + 1 ) % n], res.resultCut[0][vx].sym() );
            EXPECT_EQ( cut.topology.findNumHoles(), 1 );
            EXPECT_NEAR( cut.area(), mesh.area(), 1e-5f );
            // only the points of the contour other than v are new vertices
            EXPECT_EQ( cut.topology.numValidVerts(), mesh.topology.numValidVerts() + ( n == 2 ? 1 : 3 ) );
        }
    }
}

// open contours touching a point from a mesh vertex, going along an edge of the mesh and back, or ending inside faces,
// where the edges to the end are a spike in the hole of their face; that hole is filled with the rest of the face, whichever part is filled
TEST( MRMesh, CutMeshOpenContourTouchesPoint )
{
    const Mesh mesh = makeSquares3x3();
    const auto& topology = mesh.topology;

    // faces (5, 6, 10) and (5, 10, 9), with edge 5 -> 10 between them, f on its right
    const auto v = 5_v;
    const auto f = topology.left( topology.findEdge( v, 6_v ) );
    const auto e = topology.findEdge( v, 10_v );
    const auto g = topology.left( e );
    ASSERT_EQ( topology.right( e ), f );
    const OneMeshIntersection iv{ v, mesh.points[v] }, ix{ f, Vector3f( 1.8f, 1.2f, 0.0f ) }, ix2{ f, Vector3f( 1.8f, 1.6f, 0.0f ) },
        iy{ g, Vector3f( 1.2f, 1.6f, 0.0f ) }, ip{ 1_v, mesh.points[1_v] }, iq{ 9_v, mesh.points[9_v] }, ie{ e, Vector3f( 1.5f, 1.5f, 0.0f ) };
    const std::pair<Vector<OneMeshIntersection>, int> cases[] = {
        { { ip, iv, ix, iv, iq }, 1 },
        { { iv, ix, iv }, 1 },
        { { ip, iv, ix }, 1 },
        { { ip, iv, ix, ix2 }, 2 },
        { { ip, iv, ip }, 0 },
        { { iv, ix }, 1 },
        { { ix, ie, iy }, 3 },
        // a point touched from both ends: two new vertices at one position, two spikes in one hole
        { { ix, iv, ix }, 2 } };
    for ( const auto& [points, numNewVerts] : cases )
    {
        for ( auto part : { CutMeshParameters::FillPart::Both, CutMeshParameters::FillPart::Left, CutMeshParameters::FillPart::Right } )
        {
            SCOPED_TRACE( testing::Message() << points.size() << " points, fill part " << int( part ) );
            OneMeshContour contour;
            contour.intersections = points;

            Mesh cut = mesh;
            auto res = cutMesh( cut, { contour }, { .fillPart = part } );
            EXPECT_TRUE( cut.topology.checkValidity() );
            EXPECT_TRUE( res.fbsWithContourIntersections.none() );
            ASSERT_EQ( res.resultCut.size(), 1 );
            EXPECT_EQ( res.resultCut[0].size() + 1, points.size() );
            EXPECT_EQ( cut.topology.numValidVerts(), mesh.topology.numValidVerts() + numNewVerts );
            if ( part != CutMeshParameters::FillPart::Both )
                continue;
            EXPECT_EQ( cut.topology.findNumHoles(), 1 );
            EXPECT_NEAR( cut.area(), mesh.area(), 1e-5f );
        }
    }
}

// open contours from the border of the squares to two sides of triangle (5, 6, 10), one ending on each from outside the triangle:
// the triangle is filled again once, and the maps take its new faces and edges to it
TEST( MRMesh, CutMeshOpenContoursEndOnTwoSidesOfFace )
{
    const Mesh mesh = makeSquares3x3();
    auto onEdge = [&] ( int a, int b, float x, float y )
    {
        return OneMeshIntersection{ mesh.topology.findEdge( VertId( a ), VertId( b ) ), Vector3f( x, y, 0 ) };
    };
    OneMeshContour below, right;
    below.intersections = { onEdge( 1, 2, 1.5f, 0 ), onEdge( 1, 6, 1.5f, 0.5f ), onEdge( 5, 6, 1.5f, 1 ) };
    right.intersections = { onEdge( 7, 11, 3, 1.5f ), onEdge( 6, 11, 2.5f, 1.5f ), onEdge( 6, 10, 2, 1.5f ) };
    // the face of makeSquares3x3 that point p is in
    auto oldFaceOf = [] ( const Vector3f& p )
    {
        const float x = std::floor( p.x ), y = std::floor( p.y );
        return FaceId( 2 * ( 3 * int( y ) + int( x ) ) + ( p.y - y < p.x - x ? 0 : 1 ) );
    };
    for ( bool belowFirst : { true, false } )
    {
        SCOPED_TRACE( belowFirst ? "below first" : "right first" );
        Mesh cut = mesh;
        FaceMap new2Old;
        NewEdgesMap new2OldEdges;
        const auto res = cutMesh( cut, belowFirst ? OneMeshContours{ below, right } : OneMeshContours{ right, below },
            { .new2OldMap = &new2Old, .new2oldEdgesMap = &new2OldEdges } );
        EXPECT_TRUE( cut.topology.checkValidity() );
        EXPECT_TRUE( res.fbsWithContourIntersections.none() );
        EXPECT_EQ( cut.topology.findNumHoles(), 1 );
        EXPECT_NEAR( cut.area(), mesh.area(), 1e-5f );
        for ( auto f : cut.topology.getValidFaces() )
        {
            EXPECT_EQ( f < new2Old.size() ? new2Old[f] : FaceId(), oldFaceOf( cut.triCenter( f ) ) ) << "face " << f;
        }
        for ( const auto& [ue, old] : new2OldEdges.map )
        {
            const EdgeId e = ue;
            const auto mid = 0.5f * ( cut.orgPnt( e ) + cut.destPnt( e ) );
            const float dx = mid.x - std::floor( mid.x ), dy = mid.y - std::floor( mid.y );
            if ( new2OldEdges.splitEdges.test( ue ) || dx == 0 || dy == 0 || dx == dy )
                continue; // a part of an old edge, or on one
            EXPECT_EQ( FaceId( old ), oldFaceOf( mid ) ) << "edge " << e;
        }
    }
}

// a contour inside one triangle (a lone contour) is connected with the rest of the triangle by the cut, near the origin and far from it,
// also where the contour fills most of the triangle; a closed contour is an island in the hole of the triangle, an open one a slit
TEST( MRMesh, CutMeshLoneContour )
{
    // uniform values in [-1, 1] straight from the generator, whose output the standard specifies (unlike that of the distributions),
    // so they are the same on every platform; the points made of them with std::cos and std::sin can differ in their last bits there,
    // which the tolerances absorb
    std::mt19937 gen( 1 );
    auto random = [&] { return 2.0 * gen() / std::mt19937::max() - 1; };
    auto randomVec = [&]
    {
        Vector3d res;
        for ( int i = 0; i < 3; ++i )
            res[i] = random();
        return res;
    };
    for ( double dist : { 0.0, 1e5 } )
    {
        for ( float fill : { 0.5f, 0.9f } )
        {
            for ( int trial = 0; trial < 50; ++trial )
            {
                // an equilateral triangle in a random plane, so that every axis is dropped by the projection in some trials
                const auto base = dist * randomVec();
                const auto u = randomVec().normalized();
                const auto v = cross( u, randomVec() ).normalized();
                VertCoords points;
                for ( int i = 0; i < 3; ++i )
                    points.push_back( Vector3f( base + 10.0 * ( std::cos( 2 * PI * i / 3 ) * u + std::sin( 2 * PI * i / 3 ) * v ) ) );
                const auto mesh = Mesh::fromTriangles( std::move( points ), { { 0_v, 1_v, 2_v } } );

                // the triangle shrunk around its centroid to the given part of its area, with four points on every side
                const auto e = mesh.topology.edgeWithLeft( 0_f );
                const float k = std::sqrt( fill ), m = ( 1 - k ) / 3;
                const std::array<Vector2f, 3> corners{ Vector2f( m, m ), Vector2f( m + k, m ), Vector2f( m, m + k ) };
                std::vector<MeshTriPoint> mtps;
                for ( int i = 0; i < 3; ++i )
                    for ( int j = 0; j < 4; ++j )
                    {
                        const auto b = corners[i] + ( corners[( i + 1 ) % 3] - corners[i] ) * ( j / 4.0f );
                        mtps.push_back( MeshTriPoint( e, TriPointf( b.x, b.y ) ) );
                    }
                auto closed = mtps;
                closed.push_back( mtps.front() );
                // the closed contour, the same without its last segment, and a slit of one segment (a hole loop of 2 edges)
                for ( const auto& line : { closed, mtps, std::vector<MeshTriPoint>{ mtps[0], mtps[6] } } )
                {
                    auto contour = surfaceLineToMeshContour( mesh, line );
                    ASSERT_TRUE( contour.has_value() );

                    Mesh cut = mesh;
                    NewEdgesMap new2OldEdges;
                    auto res = cutMesh( cut, { *contour }, { .new2oldEdgesMap = &new2OldEdges } );
                    EXPECT_TRUE( cut.topology.checkValidity() );
                    EXPECT_TRUE( res.fbsWithContourIntersections.none() )
                        << "distance " << dist << ", fill " << fill << ", trial " << trial << ", points " << line.size();
                    EXPECT_EQ( cut.topology.findNumHoles(), 1 ); // the island or the slit is connected and filled on both sides
                    EXPECT_NEAR( cut.area(), mesh.area(), 1e-3 * mesh.area() );
                    // every new edge, as a chord connecting the contour with the sides, maps to the triangle (surface offset relies on it)
                    for ( auto ue = UndirectedEdgeId( mesh.topology.undirectedEdgeSize() ); ue < cut.topology.undirectedEdgeSize(); ++ue )
                    {
                        const auto it = new2OldEdges.map.find( ue );
                        ASSERT_NE( it, new2OldEdges.map.end() );
                        EXPECT_FALSE( new2OldEdges.splitEdges.test( ue ) );
                        EXPECT_EQ( it->second, 0 ); // 0_f
                    }
                    // the cut goes along the contour
                    ASSERT_EQ( res.resultCut.size(), 1 );
                    const auto& path = res.resultCut[0];
                    ASSERT_EQ( path.size() + 1, contour->intersections.size() );
                    EXPECT_TRUE( isEdgePath( cut.topology, path ) );
                    for ( int i = 0; i < path.size(); ++i )
                        EXPECT_EQ( cut.orgPnt( path[i] ), contour->intersections[i].coordinate );
                }
            }
        }
    }
}

// a lone contour crossing itself (a bowtie inside one triangle of a closed mesh) cannot be connected with the triangle;
// the cut reports the triangle as bad and keeps it, so that its sides make no hole whichever faces are filled
TEST( MRMesh, CutMeshSelfCrossingLoneContour )
{
    const auto mesh = makeCube();
    const auto f = 0_f;
    const auto e = mesh.topology.edgeWithLeft( f );
    // side 0-1 crosses side 2-3
    std::vector<MeshTriPoint> mtps;
    for ( const auto& b : { Vector2f( 0.2f, 0.2f ), Vector2f( 0.5f, 0.4f ), Vector2f( 0.5f, 0.2f ), Vector2f( 0.2f, 0.4f ), Vector2f( 0.2f, 0.2f ) } )
        mtps.push_back( MeshTriPoint( e, TriPointf( b.x, b.y ) ) );
    const auto contour = surfaceLineToMeshContour( mesh, mtps );
    ASSERT_TRUE( contour.has_value() );

    for ( bool forceFill : { false, true } )
    {
        Mesh cut = mesh;
        const auto res = cutMesh( cut, { *contour }, { .forceFillMode = forceFill ? CutMeshParameters::ForceFill::All : CutMeshParameters::ForceFill::None } );
        EXPECT_TRUE( cut.topology.checkValidity() );
        EXPECT_TRUE( res.fbsWithContourIntersections.test( f ) );
        EXPECT_TRUE( cut.topology.hasFace( f ) );
        EXPECT_EQ( cut.topology.left( e ), f );
        // the two sides of the island are left without faces, or filled
        EXPECT_EQ( cut.topology.findNumHoles(), forceFill ? 0 : 2 );
    }
}

// a lone contour inside a triangle of zero area (its corners on one line) has no plane to connect it with the triangle in;
// without the exact sorting data, the cut reports the triangle as bad and keeps it; a contour through the triangle along that line
// with four points in it, which the plain cut takes, makes it bad under force fill, with no plane to find their crossings in either,
// so SplitCrossings cannot split them and reports it too
TEST( MRMesh, CutMeshLoneContourInZeroAreaFace )
{
    // corner 2_v of 1_f is on its side from 1_v to 0_v
    const auto mesh = Mesh::fromTriangles( { Vector3f( 0, 0, 0 ), Vector3f( 10, 10, 0 ), Vector3f( 4, 4, 0 ), Vector3f( 0, 10, 0 ) },
        { { 0_v, 1_v, 3_v }, { 1_v, 0_v, 2_v } } );
    const auto e = mesh.topology.edgeWithLeft( 1_f );
    OneMeshContour island;
    for ( float t : { 1.f, 3.f, 7.f, 1.f } )
        island.intersections.push_back( { 1_f, Vector3f( t, t, 0 ) } );
    island.closed = true;
    // from the side of 1_f between 0_v and 2_v through two points inside it to its side between 0_v and 1_v, then across 0_f to the border
    const OneMeshContour through{ .intersections = { { mesh.topology.findEdge( 0_v, 2_v ), Vector3f( 2, 2, 0 ) },
        { 1_f, Vector3f( 3, 3, 0 ) }, { 1_f, Vector3f( 5, 5, 0 ) },
        { mesh.topology.findEdge( 0_v, 1_v ), Vector3f( 6, 6, 0 ) },
        { mesh.topology.findEdge( 3_v, 1_v ), Vector3f( 5, 10, 0 ) } } };

    for ( auto mode : { CutMeshParameters::ForceFill::None, CutMeshParameters::ForceFill::All, CutMeshParameters::ForceFill::SplitCrossings } )
    {
        const bool forceFill = mode != CutMeshParameters::ForceFill::None;
        Mesh cut = mesh;
        const auto res = cutMesh( cut, { island }, { .forceFillMode = mode } );
        EXPECT_TRUE( cut.topology.checkValidity() );
        EXPECT_TRUE( res.fbsWithContourIntersections.test( 1_f ) );
        EXPECT_TRUE( cut.topology.hasFace( 1_f ) );
        EXPECT_EQ( cut.topology.left( e ), 1_f );
        // the border of the mesh, and the two sides of the island unless they are filled
        EXPECT_EQ( cut.topology.findNumHoles(), forceFill ? 1 : 3 );

        cut = mesh;
        const auto bad = cutMesh( cut, { through }, { .forceFillMode = mode } ).fbsWithContourIntersections;
        EXPECT_EQ( bad.count(), forceFill ? 1 : 0 );
        EXPECT_EQ( bad.test( 1_f ), forceFill );
    }
}

// a lone contour with a point given in its triangle but just outside it in floats (0.2f + 0.8f > 1), so that the float sweep takes its edges
// as crossing the hypotenuse: only the monotone split with the sides moved a little outward connects it with the triangle (and leaves a sliver
// of negative area); a simple loop, in the plain cut and under SplitCrossings, and a bowtie, whose crossing SplitCrossings splits at a new vertex
TEST( MRMesh, CutMeshLoneContourOffSide )
{
    for ( float z : { 0.f, 1000.f } )
    {
        const auto tri = Mesh::fromTriangles( { Vector3f( 0, 0, z ), Vector3f( 1, 0, z ), Vector3f( 0, 1, z ) }, { { 0_v, 1_v, 2_v } } );
        auto loop = [z] ( std::initializer_list<Vector2f> pts )
        {
            OneMeshContour res;
            for ( const auto& p : pts )
                res.intersections.push_back( { 0_f, Vector3f( p.x, p.y, z ) } );
            res.intersections.push_back( res.intersections.front() );
            res.closed = true;
            return res;
        };
        auto check = [&] ( const OneMeshContour& contour, CutMeshParameters::ForceFill mode, int numVerts )
        {
            SCOPED_TRACE( testing::Message() << "z " << z << ", points " << contour.intersections.size() - 1 << ", mode " << int( mode ) );
            Mesh cut = tri;
            const auto res = cutMesh( cut, { contour }, { .forceFillMode = mode } );
            EXPECT_TRUE( res.fbsWithContourIntersections.none() );
            EXPECT_TRUE( cut.topology.checkValidity() );
            EXPECT_EQ( cut.topology.findNumHoles(), 1 ); // the border: the contour is connected and filled on both sides
            EXPECT_EQ( cut.topology.numValidVerts(), numVerts );
        };
        const auto simple = loop( { { 0.2f, 0.8f }, { 0.1f, 0.3f }, { 0.3f, 0.3f } } );
        for ( auto mode : { CutMeshParameters::ForceFill::None, CutMeshParameters::ForceFill::SplitCrossings } )
            check( simple, mode, 3 + 3 );
        // edges 0-1 and 2-3 cross
        check( loop( { { 0.2f, 0.8f }, { 0.15f, 0.2f }, { 0.35f, 0.4f }, { 0.05f, 0.4f } } ), CutMeshParameters::ForceFill::SplitCrossings, 3 + 4 + 1 );
    }
}

// a small square pierces a big triangle of a cube without crossing its edges, so the cube is cut along an open lone contour (a slit)
// of three points on one line, where the sides and the diagonal of the square cross the triangle; the steps of the boolean before its cut
// (as in the terrain embedding) give the exact sorting data, with the square as mesh A, and as mesh B, whose vertex ids the predicates shift
TEST( MRMesh, CutMeshLoneSlitExact )
{
    const auto cube = makeCube( Vector3f::diagonal( 4.f ), Vector3f::diagonal( -2.f ) );
    // the square of side 0.4 in the plane y = -0.4, centered on the top z = 2 of the cube, in its triangle below the diagonal y = x
    auto square = makePlane();
    square.transform( AffineXf3f( Matrix3f( { 0.4f, 0, 0 }, { 0, 0, -0.4f }, { 0, 0.4f, 0 } ), Vector3f( 1.f, -0.4f, 2.f ) ) );

    for ( bool squareIsA : { true, false } )
    {
        const auto& a = squareIsA ? square : cube;
        const auto& b = squareIsA ? cube : square;
        const auto conv = getVectorConverters( a, b );
        const auto contours = orderIntersectionContours( a.topology, b.topology, findCollidingEdgeTrisPrecise( a, b, conv.toInt ) );
        OneMeshContours cubeContours;
        getOneMeshIntersectionContours( a, b, contours, squareIsA ? nullptr : &cubeContours, squareIsA ? &cubeContours : nullptr, conv );
        ASSERT_EQ( cubeContours.size(), 1 );
        ASSERT_EQ( cubeContours[0].intersections.size(), 3 );
        EXPECT_FALSE( cubeContours[0].closed );
        const SortIntersectionsData sortData{ square, contours, conv.toInt, nullptr, a.topology.vertSize(), squareIsA };

        Mesh cut = cube;
        const auto res = cutMesh( cut, cubeContours, { .sortData = &sortData } );
        EXPECT_TRUE( res.fbsWithContourIntersections.none() ) << "square is " << ( squareIsA ? "A" : "B" );
        EXPECT_TRUE( cut.topology.checkValidity() );
        EXPECT_EQ( cut.topology.findNumHoles(), 0 ); // the slit is connected and filled on both sides
        EXPECT_NEAR( cut.area(), cube.area(), 1e-6 * cube.area() );
        ASSERT_EQ( res.resultCut.size(), 1 );
        EXPECT_EQ( res.resultCut[0].size(), 2 );
        EXPECT_TRUE( isEdgePath( cut.topology, res.resultCut[0] ) );
    }
}

namespace
{

// the square [0, 10]x[0, 10] in the plane z = 0 of two triangles: 0_f below its diagonal from 0_v to 2_v, 1_f above it
Mesh makeSquareOfTwoTriangles()
{
    return Mesh::fromTriangles( { Vector3f( 0, 0, 0 ), Vector3f( 10, 0, 0 ), Vector3f( 10, 10, 0 ), Vector3f( 0, 10, 0 ) },
        { { 0_v, 1_v, 2_v }, { 0_v, 2_v, 3_v } } );
}

// an island inside triangle 0_f of the square: the closed contour around the triangle (6, 2), (8, 2), (8, 4)
OneMeshContour makeIslandInSquare( const Mesh& square )
{
    std::vector<MeshTriPoint> mtps;
    for ( const auto& p : { Vector3f( 6, 2, 0 ), Vector3f( 8, 2, 0 ), Vector3f( 8, 4, 0 ), Vector3f( 6, 2, 0 ) } )
        mtps.push_back( square.toTriPoint( 0_f, p ) );
    auto res = surfaceLineToMeshContour( square, mtps );
    EXPECT_TRUE( res.has_value() && res->closed && res->intersections.size() == 4 );
    return res.value_or( OneMeshContour{} );
}

// the point of a contour on side ab of the square, which the contour crosses from the right of ab to its left
OneMeshIntersection onSquareSide( const Mesh& square, VertId a, VertId b, const Vector3f& p )
{
    return { square.topology.findEdge( a, b ), p };
}

// the point at t from a to b on side ab of the mesh, which the contour crosses from the right of ab to its left
OneMeshIntersection onSide( const Mesh& mesh, VertId a, VertId b, float t )
{
    const auto e = mesh.topology.findEdge( a, b );
    return { e, mesh.edgePoint( e, t ) };
}

// checks that the maps of a cut of the square take every face, and every new edge inside a triangle, to the triangle it is in
void checkSquareCutMaps( const Mesh& cut, const FaceMap& new2Old, const NewEdgesMap& new2OldEdges )
{
    const auto& tp = cut.topology;
    auto triangleOf = [] ( const Vector3f& p ) { return p.y < p.x ? 0_f : 1_f; };
    for ( auto f : tp.getValidFaces() )
    {
        EXPECT_EQ( f < new2Old.size() ? new2Old[f] : FaceId(), triangleOf( cut.triCenter( f ) ) ) << "face " << f;
    }
    for ( const auto& [ue, old] : new2OldEdges.map )
    {
        const EdgeId e = ue;
        const auto mid = 0.5f * ( cut.orgPnt( e ) + cut.destPnt( e ) );
        if ( new2OldEdges.splitEdges.test( ue ) || std::abs( mid.x - mid.y ) < 1e-5f )
            continue; // a part of an old edge, or on the diagonal
        EXPECT_EQ( FaceId( old ), triangleOf( mid ) ) << "edge " << e;
    }
}

// a mesh cut with the maps of its new faces and edges
struct CutWithMaps { Mesh mesh; FaceMap new2Old; NewEdgesMap new2OldEdges; FaceBitSet badFaces; std::vector<EdgePath> paths; };

// calls f in a task arena of n threads, also where the processor has fewer: then with n > 1 cutMesh finds and fills the holes in parallel
// on any machine; in Emscripten builds n > 1 means the threads there are, since extra TBB workers would hang later tests
template <typename F>
void withThreads( int n, F&& f )
{
#ifdef __EMSCRIPTEN__
    if ( n > 1 )
        return f();
#endif
    tbb::global_control limit( tbb::global_control::max_allowed_parallelism, n );
    EXPECT_EQ( tbb::global_control::active_value( tbb::global_control::max_allowed_parallelism ), size_t( n ) ) << "a lower limit of threads is set";
    tbb::task_arena( n ).execute( f );
}

// cuts the mesh with four threads and with one thread (which finds and fills the holes one after another), with the map of edges and,
// if facesMap, of faces; expects valid and equal meshes, maps, bad faces and paths, and returns the cut with four threads
CutWithMaps cutWithFourThreadsAndOne( const Mesh& mesh, const OneMeshContours& contours, CutMeshParameters params, bool facesMap = true )
{
    CutWithMaps cuts[2];
    for ( int oneThread = 0; oneThread < 2; ++oneThread )
    {
        auto& cut = cuts[oneThread];
        cut.mesh = mesh;
        params.new2OldMap = facesMap ? &cut.new2Old : nullptr;
        params.new2oldEdgesMap = &cut.new2OldEdges;
        CutMeshResult res;
        withThreads( oneThread ? 1 : 4, [&] { res = cutMesh( cut.mesh, contours, params ); } );
        cut.badFaces = std::move( res.fbsWithContourIntersections );
        cut.paths = std::move( res.resultCut );
        EXPECT_TRUE( cut.mesh.topology.checkValidity() );
    }
    const auto& [a, b] = cuts;
    EXPECT_TRUE( a.mesh == b.mesh );
    EXPECT_TRUE( a.mesh.topology.edgePerFace() == b.mesh.topology.edgePerFace() && a.mesh.topology.edgePerVertex() == b.mesh.topology.edgePerVertex() );
    EXPECT_TRUE( a.new2Old == b.new2Old );
    EXPECT_TRUE( a.new2OldEdges.map == b.new2OldEdges.map && a.new2OldEdges.splitEdges == b.new2OldEdges.splitEdges );
    EXPECT_TRUE( a.badFaces == b.badFaces && a.badFaces.size() == b.badFaces.size() );
    EXPECT_TRUE( a.paths == b.paths );
    return std::move( cuts[0] );
}

// cuts the square by the contours, which cross none of one another, and checks that the cut is valid without bad faces and keeps
// the area, every island is connected, and the maps are right
void checkSquareCut( const Mesh& square, const OneMeshContours& contours )
{
    Mesh cut = square;
    FaceMap new2Old;
    NewEdgesMap new2OldEdges;
    const auto res = cutMesh( cut, contours, { .new2OldMap = &new2Old, .new2oldEdgesMap = &new2OldEdges } );
    EXPECT_TRUE( cut.topology.checkValidity() );
    EXPECT_TRUE( res.fbsWithContourIntersections.none() );
    EXPECT_EQ( cut.topology.findNumHoles(), 1 ); // the border of the square
    EXPECT_EQ( MeshComponents::getNumComponents( cut ), 1 ); // no island is left unconnected
    EXPECT_NEAR( cut.area(), square.area(), 1e-5 * square.area() );
    checkSquareCutMaps( cut, new2Old, new2OldEdges );
}

// the box [c.x - hx, c.x + hx] x [c.y - hy, c.y + hy] x [z0, z1]
Mesh makeBox( const Vector2f& c, float hx, float hy, float z0, float z1 )
{
    return makeCube( Vector3f( 2 * hx, 2 * hy, z1 - z0 ), Vector3f( c.x - hx, c.y - hy, z0 ) );
}

// the closed prism from z0 to z1 over the quadrilateral q, which may cross itself (a bow-tie, whose sides q[0]q[1] and q[2]q[3] cross)
Mesh makePrism( const std::array<Vector2f, 4>& q, float z0, float z1 )
{
    VertCoords points;
    for ( float z : { z0, z1 } )
        for ( const auto& p : q )
            points.emplace_back( p.x, p.y, z );
    Triangulation t{ { 0_v, 2_v, 1_v }, { 0_v, 3_v, 2_v }, { 4_v, 5_v, 6_v }, { 4_v, 6_v, 7_v } };
    for ( int i = 0; i < 4; ++i )
    {
        const VertId a( i ), b( ( i + 1 ) % 4 );
        t.push_back( { a, b, VertId( b + 4 ) } );
        t.push_back( { a, VertId( b + 4 ), VertId( a + 4 ) } );
    }
    return Mesh::fromTriangles( std::move( points ), t );
}

// cuts the cube by its contours with the boxes (one mesh crossing itself) with the exact sorting data of the boolean, the cube as mesh A and as B;
// checks that the forced cut splits all crossings, so it reports no bad faces, leaves no holes, and keeps the area and orientation of every face of the cube,
// that its closed paths meet at numCrossings new vertices, each passed by two paths or twice by one, and that every new edge maps to the old edge
// it is a piece of, with the old faces of that edge on its sides, or else to the old face it is inside (as the new edges of the paths and
// their pieces at the crossings), with that face on both sides; all of that also without sortData, on the float predicates
void checkForcedCutAtCrossings( const std::vector<Mesh>& boxes, int numCrossings )
{
    const auto cube = makeCube( Vector3f::diagonal( 2.f ), Vector3f::diagonal( -1.f ) );
    const auto& ctp = cube.topology;
    Mesh other;
    for ( const auto& b : boxes )
        other.addMesh( b );
    for ( int run = 0; run < 4; ++run )
    {
        const bool cubeIsA = run < 2, exact = run % 2 == 0;
        SCOPED_TRACE( testing::Message() << ( cubeIsA ? "cube is A" : "cube is B" ) << ( exact ? ", exact" : ", float" ) );
        const auto& a = cubeIsA ? cube : other;
        const auto& b = cubeIsA ? other : cube;
        const auto conv = getVectorConverters( a, b );
        const auto contours = orderIntersectionContours( a.topology, b.topology, findCollidingEdgeTrisPrecise( a, b, conv.toInt ) );
        OneMeshContours cubeContours;
        getOneMeshIntersectionContours( a, b, contours, cubeIsA ? &cubeContours : nullptr, cubeIsA ? nullptr : &cubeContours, conv );
        const SortIntersectionsData sortData{ other, contours, conv.toInt, nullptr, a.topology.vertSize(), !cubeIsA };

        Mesh cut = cube;
        FaceMap new2Old;
        NewEdgesMap new2OldEdges;
        const auto res = cutMesh( cut, cubeContours, { .sortData = exact ? &sortData : nullptr, .new2OldMap = &new2Old,
            .forceFillMode = CutMeshParameters::ForceFill::SplitCrossings, .new2oldEdgesMap = &new2OldEdges } );
        EXPECT_TRUE( res.fbsWithContourIntersections.none() );
        const auto& tp = cut.topology;
        EXPECT_TRUE( tp.checkValidity() );
        EXPECT_EQ( tp.findNumHoles(), 0 );
        Vector<double, FaceId> areas( ctp.faceSize() );
        for ( auto f : tp.getValidFaces() )
        {
            const auto of = new2Old[f];
            ASSERT_TRUE( of );
            EXPECT_GE( dot( Vector3d( cut.dirDblArea( f ) ), Vector3d( cube.dirDblArea( of ) ) ), 0 );
            areas[of] += cut.dblArea( f );
        }
        for ( auto f : ctp.getValidFaces() )
            EXPECT_NEAR( areas[f], cube.dblArea( f ), 1e-5 * cube.dblArea( f ) );

        for ( auto ue = UndirectedEdgeId( ctp.undirectedEdgeSize() ); ue < UndirectedEdgeId( tp.undirectedEdgeSize() ); ++ue )
        {
            const auto it = new2OldEdges.map.find( ue );
            ASSERT_NE( it, new2OldEdges.map.end() ) << "edge " << ue;
            const EdgeId e = ue;
            const FaceId l = new2Old[tp.left( e )], r = new2Old[tp.right( e )];
            if ( new2OldEdges.splitEdges.test( ue ) )
            {
                const EdgeId oe( it->second );
                EXPECT_TRUE( ( l == ctp.left( oe ) && r == ctp.right( oe ) ) || ( l == ctp.right( oe ) && r == ctp.left( oe ) ) ) << "edge " << ue;
            }
            else
                EXPECT_TRUE( l == FaceId( it->second ) && r == l ) << "edge " << ue;
        }

        ASSERT_EQ( res.resultCut.size(), cubeContours.size() );
        Vector<int, VertId> passes( tp.vertSize() );
        for ( const auto& path : res.resultCut )
        {
            EXPECT_TRUE( isEdgeLoop( tp, path ) );
            for ( auto e : path )
                ++passes[tp.org( e )];
        }
        EXPECT_EQ( std::count( passes.begin(), passes.end(), 2 ), numCrossings );
        EXPECT_EQ( std::count_if( passes.begin(), passes.end(), [] ( int n ) { return n > 2; } ), 0 );
    }
}

} //anonymous namespace

// an island inside triangle 0_f of the square, and an open contour from the side of the square in triangle 1_f to the middle of
// the diagonal: the cut of the diagonal fills 0_f again with the end of the open contour as a new corner before the island is
// connected, so the island has nothing to connect with there, and 0_f is reported as bad instead of the island being left unconnected
TEST( MRMesh, CutMeshLoneContourInRefilledFace )
{
    const auto square = makeSquareOfTwoTriangles();
    const auto island = makeIslandInSquare( square );
    const OneMeshContour open{ .intersections = {
        onSquareSide( square, 3_v, 0_v, Vector3f( 0, 5, 0 ) ), onSquareSide( square, 2_v, 0_v, Vector3f( 5, 5, 0 ) ) } };
    for ( bool islandFirst : { false, true } )
    {
        Mesh cut = square;
        const auto res = cutMesh( cut, islandFirst ? OneMeshContours{ island, open } : OneMeshContours{ open, island } );
        EXPECT_TRUE( cut.topology.checkValidity() );
        EXPECT_TRUE( res.fbsWithContourIntersections.test( 0_f ) ) << "island first " << islandFirst;
    }
}

// a contour along the diagonal from 0_v to 2_v (0_f on its right) or back (0_f on its left), with an island inside 0_f, which the cut
// connects with the rest of 0_f after removing it, or with a contour cutting off the corner of 0_f at 1_v, in either order: the faces
// filled in 0_f map to it, also on the right of the diagonal, where they took the face on its left (1_f) before
TEST( MRMesh, CutMeshContourAlongSideMaps )
{
    const auto square = makeSquareOfTwoTriangles();
    auto along = [&] ( VertId a, VertId b )
    {
        return OneMeshContour{ .intersections = {
            { a, square.points[a] }, { b, square.points[b] } } };
    };
    const OneMeshContour corner{ .intersections = {
        onSquareSide( square, 0_v, 1_v, Vector3f( 8, 0, 0 ) ), onSquareSide( square, 2_v, 1_v, Vector3f( 10, 2, 0 ) ) } };
    const std::pair<const char*, OneMeshContour> alongs[] = { { "along 0-2", along( 0_v, 2_v ) }, { "along 2-0", along( 2_v, 0_v ) } };
    const std::pair<const char*, OneMeshContour> others[] = { { "island", makeIslandInSquare( square ) }, { "corner", corner } };
    for ( const auto& [alongName, alongContour] : alongs )
    {
        for ( const auto& [otherName, other] : others )
        {
            for ( bool alongFirst : { true, false } )
            {
                SCOPED_TRACE( std::string( alongName ) + ( alongFirst ? " before " : " after " ) + otherName );
                checkSquareCut( square, alongFirst ? OneMeshContours{ alongContour, other } : OneMeshContours{ other, alongContour } );
            }
        }
    }
}

// an island inside triangle 0_f of the square, and a contour from the side of the square in triangle 1_f through 0_f to its side
// on the border of the square, in either order: the cut connects the island with the part of 0_f around it on the float path
TEST( MRMesh, CutMeshLoneContourWithCrossingContour )
{
    const auto square = makeSquareOfTwoTriangles();
    const auto island = makeIslandInSquare( square );
    const OneMeshContour crossing{ .intersections = { onSquareSide( square, 3_v, 0_v, Vector3f( 0, 2, 0 ) ),
        onSquareSide( square, 2_v, 0_v, Vector3f( 1.5f, 1.5f, 0 ) ), onSquareSide( square, 1_v, 0_v, Vector3f( 6, 0, 0 ) ) } };
    for ( bool islandFirst : { true, false } )
    {
        SCOPED_TRACE( islandFirst ? "island first" : "island second" );
        checkSquareCut( square, islandFirst ? OneMeshContours{ island, crossing } : OneMeshContours{ crossing, island } );
    }
}

// two overlapping boxes poke through the top of the cube in one of its triangles, so their lone contours cross there twice;
// the forced cut connects the two crossing islands in one, and that one with the rest of the triangle
TEST( MRMesh, CutMeshSplitCrossingsIslands )
{
    checkForcedCutAtCrossings( { makeBox( { 0.6f, 0.f }, 0.1f, 0.1f, 0.5f, 1.5f ), makeBox( { 0.65f, 0.05f }, 0.1f, 0.1f, 0.45f, 1.55f ) }, 2 );
}

// two long boxes across the top of the cube, along x and along y, whose contours cross twice in each triangle of the top (split by y = x),
// where a side of the box along y crosses both sides of the other one, so both triangles are bad
TEST( MRMesh, CutMeshSplitCrossingsContours )
{
    checkForcedCutAtCrossings( { makeBox( { 0.f, 0.2f }, 2.f, 0.1f, 0.5f, 1.5f ), makeBox( { 0.2f, 0.f }, 0.4f, 2.f, 0.45f, 1.55f ) }, 4 );
}

// a long box across the top of the cube, and a small box poking through it whose lone contour crosses the contour of the long one twice
TEST( MRMesh, CutMeshSplitCrossingsIslandAndContour )
{
    checkForcedCutAtCrossings( { makeBox( { 0.f, 0.2f }, 2.f, 0.1f, 0.5f, 1.5f ), makeBox( { -0.6f, 0.3f }, 0.1f, 0.1f, 0.45f, 1.55f ) }, 2 );
}

// a prism over a bow-tie poking through the top of the cube in one of its triangles, so its lone contour there crosses itself once,
// and the path passes the vertex of the crossing twice
TEST( MRMesh, CutMeshSplitCrossingsSelfCrossing )
{
    checkForcedCutAtCrossings( { makePrism( { Vector2f( 0.5f, -0.1f ), Vector2f( 0.72f, 0.12f ), Vector2f( 0.7f, -0.08f ), Vector2f( 0.48f, 0.1f ) },
        0.4f, 1.5f ) }, 1 );
}

// a prism over a bow-tie through the top of the cube, with the crossing of the bow-tie inside one triangle of the top: one lobe stays
// in the triangle, and the other one goes out across the diagonal and back, so the contour enters the triangle, crosses itself there
// and leaves it, and the part of the triangle around the inner lobe passes the vertex of the crossing twice
TEST( MRMesh, CutMeshSplitCrossingsSelfCrossingContour )
{
    checkForcedCutAtCrossings( { makePrism( { Vector2f( 0.52f, -0.6f ), Vector2f( 0.1f, 0.8f ), Vector2f( 0.7f, 0.8f ), Vector2f( 0.28f, -0.6f ) },
        0.4f, 1.5f ) }, 1 );
}

// a closed surface path over a bow-tie on 3x3 squares, which crosses itself at ( 1.5, 1.4 ) inside a triangle, as a user draws it:
// without sortData, the forced cut splits the crossing on the float coordinates, so the path passes it twice, no face is reported,
// and the faces keep the area and the orientation of the plane
TEST( MRMesh, CutMeshSplitCrossingsSurfacePath )
{
    const auto mesh = makeSquares3x3();
    std::vector<MeshTriPoint> mtps;
    for ( auto p : { Vector3f( 0.3f, 0.6f, 0 ), Vector3f( 2.7f, 2.2f, 0 ), Vector3f( 2.6f, 0.4f, 0 ), Vector3f( 0.51f, 2.3f, 0 ) } )
        mtps.push_back( mesh.projectPoint( p ).mtp( mesh.topology ) );
    mtps.push_back( mtps.front() );
    const auto contour = surfaceLineToMeshContour( mesh, mtps );
    ASSERT_TRUE( contour.has_value() );

    Mesh cut = mesh;
    const auto res = cutMesh( cut, { *contour }, { .forceFillMode = CutMeshParameters::ForceFill::SplitCrossings } );
    const auto& tp = cut.topology;
    EXPECT_TRUE( res.fbsWithContourIntersections.none() );
    EXPECT_TRUE( tp.checkValidity() );
    EXPECT_EQ( tp.findNumHoles(), 1 ); // the border of the squares
    EXPECT_NEAR( cut.area(), mesh.area(), 1e-5 );
    for ( auto f : tp.getValidFaces() )
        EXPECT_GT( cut.dirDblArea( f ).z, 0 ) << "face " << f;
    ASSERT_EQ( res.resultCut.size(), 1 );
    EXPECT_TRUE( isEdgeLoop( tp, res.resultCut[0] ) );
    Vector<int, VertId> passes( tp.vertSize() );
    for ( auto e : res.resultCut[0] )
        ++passes[tp.org( e )];
    const auto twice = std::find( passes.begin(), passes.end(), 2 );
    ASSERT_NE( twice, passes.end() );
    EXPECT_EQ( std::count( passes.begin(), passes.end(), 2 ), 1 );
    const auto crossing = cut.points[VertId( int( twice - passes.begin() ) )];
    EXPECT_NEAR( crossing.x, 1.5f, 1e-5f );
    EXPECT_NEAR( crossing.y, 1.4f, 1e-5f );
}

TEST( MRMesh, MeshCollidePrecise )
{
    const auto meshA = makeTorus( 1.1f, 0.5f, 8, 8 );
    auto meshB = makeTorus( 1.1f, 0.5f, 8, 8 );
    meshB.transform( AffineXf3f::linear( Matrix3f::rotation( Vector3f::plusZ(), Vector3f { 0.1f, 0.8f, 0.2f } ) ) );

    auto conv = getVectorConverters( meshA, meshB );

    const auto intersections = findCollidingEdgeTrisPrecise( meshA, meshB, conv.toInt );
    EXPECT_EQ( intersections.size(), 152 );

    const auto contours = orderIntersectionContours( meshA.topology, meshB.topology, intersections );
    ASSERT_EQ( contours.size(), 4 );
    // the order of the contours follows the order of the intersections found in the trees
    std::vector<size_t> sizes;
    for ( const auto & c : contours )
        sizes.push_back( c.size() );
    std::sort( sizes.begin(), sizes.end() );
    // 7 and 71 with FMA instruction (modern compilers for ARM) or in Apple Debug, otherwise 9 and 69
    EXPECT_TRUE( sizes[0] == 7 || sizes[0] == 9 );
    EXPECT_TRUE( sizes[1] == 7 || sizes[1] == 9 );
    EXPECT_TRUE( sizes[2] == 69 || sizes[2] == 71 );
    EXPECT_TRUE( sizes[3] == 69 || sizes[3] == 71 );

    for ( const auto & c : contours )
    {
        // check that contour is closed
        EXPECT_EQ( c.front(), c.back() );

        // check intersections' order
        for ( int i = 0; i + 1 < c.size(); ++i )
        {
            const auto & curr = c[i];
            const auto& currEdgeTopology = curr.isEdgeATriB() ? meshA.topology : meshB.topology;
            const auto& currTriTopology = curr.isEdgeATriB() ? meshB.topology : meshA.topology;
            const auto & next = c[i+1];
            if ( curr.isEdgeATriB() == next.isEdgeATriB() )
            {
                EXPECT_TRUE( currEdgeTopology.next( curr.edge ) == next.edge
                    || currEdgeTopology.prev( curr.edge.sym() ).sym() == next.edge );
                EXPECT_EQ( curr.tri(), next.tri() );
            }
            else
            {
                EXPECT_EQ( currEdgeTopology.left( curr.edge ), next.tri() );
                bool found = false;
                for ( EdgeId e : leftRing( currTriTopology, curr.tri() ) )
                    found = found || e.sym() == next.edge;
                EXPECT_TRUE( found );
            }
        }

        // check edges' orientation
        for ( const auto & vet : c )
        {
            if ( vet.isEdgeATriB() )
            {
                const auto pl = meshB.getPlane3d( vet.tri() );
                EXPECT_LE( pl.distance( Vector3d{ meshA.orgPnt( vet.edge ) } ), 0 );
                EXPECT_GE( pl.distance( Vector3d{ meshA.destPnt( vet.edge ) } ), 0 );
            }
            else
            {
                const auto pl = meshA.getPlane3d( vet.tri() );
                EXPECT_GE( pl.distance( Vector3d{ meshB.orgPnt( vet.edge ) } ), 0 );
                EXPECT_LE( pl.distance( Vector3d{ meshB.destPnt( vet.edge ) } ), 0 );
            }
        }
    }

    OneMeshContours meshAContours, meshBContours;
    getOneMeshIntersectionContours( meshA, meshB, contours, &meshAContours, &meshBContours, conv );
    EXPECT_EQ( meshAContours.size(), 4 );
    EXPECT_EQ( meshBContours.size(), 4 );

    size_t posCount = 0;
    for ( const auto& contour : meshAContours )
        posCount += contour.intersections.size();
    EXPECT_EQ( posCount, 156 );

    // same for self-intersections
    auto mergedMesh = meshA;
    mergedMesh.addMesh( meshB );
    conv = getVectorConverters( mergedMesh );
    const auto selfIntersections = findSelfCollidingEdgeTrisPrecise( mergedMesh, conv.toInt );
    EXPECT_EQ( selfIntersections.size(), 152 );

    const auto selfContours = orderSelfIntersectionContours( mergedMesh.topology, selfIntersections );
    EXPECT_EQ( selfContours.size(), 8 );
    for ( int i = 0; i < 8; i += 2 )
    {
        const auto & even = selfContours[i];
        const auto & odd = selfContours[i+1];
        EXPECT_EQ( even.size(), odd.size() );
        EXPECT_GT( even.size(), 0 );
        EXPECT_TRUE( even[0].isEdgeATriB() );
        EXPECT_FALSE( odd[0].isEdgeATriB() );
        for ( int j = 0; j < even.size(); ++j )
        {
            const auto& ei = even[j];
            const auto& oi = odd[even.size() - j - 1];
            EXPECT_EQ( ei.tri(), oi.tri() );
            EXPECT_EQ( ei.isEdgeATriB(), !oi.isEdgeATriB() );
            EXPECT_EQ( ei.edge, oi.edge.sym() );
        }
    }
    // the order of the contours follows the order of the intersections found in the tree
    std::vector<size_t> selfSizes;
    for ( const auto & c : selfContours )
        selfSizes.push_back( c.size() );
    std::sort( selfSizes.begin(), selfSizes.end() );
    // 7 and 71 with FMA instruction (modern compilers for ARM) or in Apple Debug, otherwise 9 and 69
    for ( int i = 0; i < 4; ++i )
        EXPECT_TRUE( selfSizes[i] == 7 || selfSizes[i] == 9 );
    for ( int i = 4; i < 8; ++i )
        EXPECT_TRUE( selfSizes[i] == 69 || selfSizes[i] == 71 );

    for ( const auto & c : selfContours )
    {
        // check that contour is closed
        EXPECT_EQ( c.front(), c.back() );

        // check intersections' order
        for ( int i = 0; i + 1 < c.size(); ++i )
        {
            const auto & curr = c[i];
            const auto & next = c[i+1];
            if ( curr.isEdgeATriB() == next.isEdgeATriB() )
            {
                EXPECT_TRUE( mergedMesh.topology.next( curr.edge ) == next.edge
                    || mergedMesh.topology.prev( curr.edge.sym() ).sym() == next.edge );
                EXPECT_EQ( curr.tri(), next.tri() );
            }
            else
            {
                EXPECT_EQ( mergedMesh.topology.left( curr.edge ), next.tri() );
                bool found = false;
                for ( EdgeId e : leftRing( mergedMesh.topology, curr.tri() ) )
                    found = found || e.sym() == next.edge;
                EXPECT_TRUE( found );
            }
        }

        // check edges' orientation
        for ( const auto & vet : c )
        {
            const auto pl = mergedMesh.getPlane3d( vet.tri() );
            if ( vet.isEdgeATriB() )
            {
                EXPECT_LE( pl.distance( Vector3d{ mergedMesh.orgPnt( vet.edge ) } ), 0 );
                EXPECT_GE( pl.distance( Vector3d{ mergedMesh.destPnt( vet.edge ) } ), 0 );
            }
            else
            {
                EXPECT_GE( pl.distance( Vector3d{ mergedMesh.orgPnt( vet.edge ) } ), 0 );
                EXPECT_LE( pl.distance( Vector3d{ mergedMesh.destPnt( vet.edge ) } ), 0 );
            }
        }
    }
}

// new vertices of the cut get ids from vertSize(), so invalid trailing vertices must not change the offset
TEST( MRMesh, SurfaceOffsetWithInvalidTrailingVerts )
{
    VertCoords points;
    Triangulation t;
    for ( int y = 0; y < 6; ++y )
        for ( int x = 0; x < 6; ++x )
            points.emplace_back( float( x ), float( y ), 0.0f );
    for ( int y = 0; y < 5; ++y )
        for ( int x = 0; x < 5; ++x )
        {
            const VertId a( y * 6 + x ), b( a + 1 ), c( a + 6 ), d( a + 7 );
            t.push_back( { a, b, d } );
            t.push_back( { a, d, c } );
        }
    Mesh mesh;
    mesh.points = std::move( points );
    mesh.topology = MeshBuilder::fromTriangles( t );

    std::vector<MeshTriPoint> mtps;
    for ( auto p : { Vector3f( 1.3f, 1.4f, 0 ), Vector3f( 3.6f, 1.2f, 0 ), Vector3f( 3.7f, 3.4f, 0 ), Vector3f( 1.2f, 3.6f, 0 ) } )
        mtps.push_back( mesh.projectPoint( p ).mtp( mesh.topology ) );
    mtps.push_back( mtps.front() );

    auto expected = offsetSurfaceLineToMeshContours( mesh, mtps, 0.3f );
    ASSERT_TRUE( expected.has_value() );
    ASSERT_FALSE( expected->empty() );

    mesh.topology.vertResize( mesh.topology.vertSize() + 3 );
    mesh.points.resize( mesh.topology.vertSize() );
    auto res = offsetSurfaceLineToMeshContours( mesh, mtps, 0.3f );
    ASSERT_TRUE( res.has_value() );
    ASSERT_EQ( res->size(), expected->size() );
    for ( size_t i = 0; i < res->size(); ++i )
    {
        ASSERT_EQ( ( *res )[i].intersections.size(), ( *expected )[i].intersections.size() );
        for ( size_t j = 0; j < ( *res )[i].intersections.size(); ++j )
            EXPECT_EQ( ( *res )[i].intersections[j].coordinate, ( *expected )[i].intersections[j].coordinate );
    }
}

// the offset of a contour near the open mesh boundary: one isoline is cut by the boundary
TEST( MRMesh, SurfaceOffsetContoursReachBoundary )
{
    // 10x10 squares in XY plane, vertex 11 * y + x is at ( x, y )
    Mesh mesh;
    Triangulation t;
    for ( int y = 0; y < 11; ++y )
        for ( int x = 0; x < 11; ++x )
            mesh.points.push_back( Vector3f( float( x ), float( y ), 0.0f ) );
    for ( int y = 0; y < 10; ++y )
    {
        for ( int x = 0; x < 10; ++x )
        {
            const VertId v( 11 * y + x );
            t.push_back( { v, v + 1, v + 12 } );
            t.push_back( { v, v + 12, v + 11 } );
        }
    }
    mesh.topology = MeshBuilder::fromTriangles( t );

    // square along grid lines with corners ( 1, 1 ) and ( 7, 7 )
    std::vector<MeshTriPoint> mtps;
    for ( int v : { 12, 18, 84, 78, 12 } )
        mtps.push_back( mesh.toTriPoint( VertId( v ) ) );

    // the inner isoline is closed, the outer one goes from boundary y = 0 to boundary x = 0
    auto res = offsetSurfaceLineToMeshContours( mesh, mtps, 2.3f );
    ASSERT_TRUE( res.has_value() );
    ASSERT_EQ( res->size(), 2 );
    EXPECT_EQ( checkOffsetContoursAndCut( mesh, *res ), 1 );
}

// like the reported case of #7167: a closed contour around a flat patch with a wavy open border, partly beyond the border,
// so that many of its points are projected on the border; the outer offset is cut by the border into open pieces
TEST( MRMesh, SurfaceOffsetAlongOpenBorder )
{
    // 20x20 squares on [-10,10]^2 with alternating diagonals; the faces inside a wavy disk are kept
    const int n = 21;
    VertCoords points;
    for ( int y = 0; y < n; ++y )
        for ( int x = 0; x < n; ++x )
            points.emplace_back( float( x - 10 ), float( y - 10 ), 0.0f );
    Triangulation t;
    for ( int y = 0; y + 1 < n; ++y )
    {
        for ( int x = 0; x + 1 < n; ++x )
        {
            const VertId a( y * n + x ), b( a + 1 ), c( a + n ), d( a + n + 1 );
            const bool flip = ( x + y ) % 2 != 0;
            for ( ThreeVertIds tri : { flip ? ThreeVertIds{ a, b, d } : ThreeVertIds{ a, b, c }, flip ? ThreeVertIds{ a, d, c } : ThreeVertIds{ b, d, c } } )
            {
                const auto cen = ( points[tri[0]] + points[tri[1]] + points[tri[2]] ) / 3.0f;
                const float rim = 8.0f * ( 1 + 0.08f * std::cos( 6 * std::atan2( cen.y, cen.x ) ) );
                if ( cen.length() < rim )
                    t.push_back( tri );
            }
        }
    }
    Mesh mesh;
    mesh.points = std::move( points );
    mesh.topology = MeshBuilder::fromTriangles( t );
    ASSERT_EQ( mesh.topology.findNumHoles(), 1 );

    std::vector<MeshTriPoint> mtps;
    int numOnBorder = 0;
    for ( int i = 0; i < 90; ++i )
    {
        const float angle = 2 * PI_F * float( i ) / 90;
        mtps.push_back( mesh.projectPoint( 8.2f * Vector3f( std::cos( angle ), std::sin( angle ), 0.0f ) ).mtp( mesh.topology ) );
        if ( mtps.back().isBd( mesh.topology ) )
            ++numOnBorder;
    }
    ASSERT_GT( numOnBorder, 10 );
    mtps.push_back( mtps.front() );

    auto res = offsetSurfaceLineToMeshContours( mesh, mtps, 1.0f );
    ASSERT_TRUE( res.has_value() );
    const int numOpen = checkOffsetContoursAndCut( mesh, *res );
    EXPECT_GT( numOpen, 0 );
    EXPECT_LT( numOpen, int( res->size() ) ); // the inner offset is closed
}

// an open contour across triangle 0_f of the square at y = 2, and a contour from the bottom side up to a point inside 0_f and back,
// or to a zigzag of 33 points there, so that 0_f has 35 segments with the first contour, which the search tests by the sweep on the float
// coordinates: with the points above the first contour, they cross twice, which leaves valid hole loops, so the plain cut does not
// report it, while under force fill the face of the crossings is bad; with the points below it, the contours do not meet, and the segments
// of the second one only touch
TEST( MRMesh, ForceFillCrossingsEven )
{
    const auto square = makeSquareOfTwoTriangles();
    const OneMeshContour across{ .intersections = {
        onSquareSide( square, 1_v, 2_v, Vector3f( 10, 2, 0 ) ), onSquareSide( square, 0_v, 2_v, Vector3f( 2, 2, 0 ) ) } };
    // from the bottom side up to n points from x = 4.5 to 5.5 (one at x = 5), every other one a quarter below the top, and back
    auto tent = [&] ( float top, int n )
    {
        OneMeshContour res{ .intersections = { onSquareSide( square, 0_v, 1_v, Vector3f( 4, 0, 0 ) ) } };
        for ( int i = 0; i < n; ++i )
            res.intersections.push_back( { 0_f, Vector3f( 5 + ( i - n / 2 ) / 32.f, top - ( i % 2 ) / 4.f, 0 ) } );
        res.intersections.push_back( onSquareSide( square, 1_v, 0_v, Vector3f( 6, 0, 0 ) ) );
        return res;
    };
    for ( int n : { 1, 33 } )
    {
        for ( float top : { 1.5f, 3.0f } )
        {
            Mesh cut = square;
            EXPECT_TRUE( cutMesh( cut, { across, tent( top, n ) } ).fbsWithContourIntersections.none() );
            cut = square;
            const auto forced = cutMesh( cut, { across, tent( top, n ) }, { .forceFillMode = CutMeshParameters::ForceFill::All } ).fbsWithContourIntersections;
            EXPECT_EQ( forced.count(), top < 2 ? 0 : 1 );
            EXPECT_EQ( forced.test( 0_f ), top > 2 );
        }
    }
}

// under force fill, a contour crossing itself inside triangle 0_f makes it bad: in one piece of three segments, across the end
// of a closed contour, or in two visits of the face; visiting the face again without a crossing, or touching at a mesh vertex, is fine
TEST( MRMesh, ForceFillCrossingsOneFace )
{
    const auto square = makeSquareOfTwoTriangles();
    auto in = [] ( FaceId f, float x, float y ) { return OneMeshIntersection{ f, Vector3f( x, y, 0 ) }; };
    auto side = [&] ( VertId a, VertId b, float x, float y ) { return onSquareSide( square, a, b, Vector3f( x, y, 0 ) ); };
    auto check = [&] ( const OneMeshContours& contours, bool bad )
    {
        const auto forced = cutWithFourThreadsAndOne( square, contours, { .forceFillMode = CutMeshParameters::ForceFill::All } ).badFaces;
        EXPECT_EQ( forced.count(), bad ? 1 : 0 );
        EXPECT_EQ( forced.test( 0_f ), bad );
    };
    check( { { .intersections = { side( 0_v, 1_v, 4, 0 ), in( 0_f, 8, 3 ), in( 0_f, 8, 1 ), in( 0_f, 5, 3 ), side( 0_v, 2_v, 4, 4 ) } } }, true );
    check( { { .intersections = { in( 0_f, 6, 2 ), side( 0_v, 2_v, 5, 5 ), in( 1_f, 2, 6 ), side( 2_v, 0_v, 3, 3 ), in( 0_f, 8, 4 ), in( 0_f, 6, 2 ) },
        .closed = true } }, true );
    for ( bool cross : { true, false } )
        check( { { .intersections = { side( 0_v, 1_v, 4, 0 ), side( 0_v, 2_v, 5, 5 ), in( 1_f, 2, 6 ), side( 2_v, 0_v, 3, 3 ),
            cross ? side( 2_v, 1_v, 10, 5 ) : side( 1_v, 0_v, 2, 0 ) } } }, cross );
    // two contours through mesh vertex 2_v only touch there, also with a third one from the bottom side up to a point inside 0_f and back,
    // which crosses the second one twice with the point left of it, or meets none with the point right of it: then 0_f, removed at 2_v
    // before the search, has more than three points
    const OneMeshIntersection corner{ 2_v, Vector3f( 10, 10, 0 ) };
    const OneMeshContour viaCorner[] = { { .intersections = { side( 0_v, 1_v, 4, 0 ), corner, side( 0_v, 3_v, 0, 6 ) } },
        { .intersections = { side( 0_v, 1_v, 7, 0 ), corner, side( 0_v, 3_v, 0, 3 ) } } };
    check( { viaCorner[0], viaCorner[1] }, false );
    for ( bool cross : { true, false } )
        check( { viaCorner[0], viaCorner[1],
            { .intersections = { side( 0_v, 1_v, 8, 0 ), in( 0_f, cross ? 6.5f : 9.5f, 2 ), side( 1_v, 0_v, 9, 0 ) } } }, cross );
}

// where edges leave a point along one line, the cut sorts them around it as the predicates of the sweeps do
TEST( MRMesh, CutMeshEdgesOnOneLine )
{
    using ForceFill = CutMeshParameters::ForceFill;
    for ( int k = 0; k < 6; ++k )
    {
        SCOPED_TRACE( testing::Message() << "projection " << k );
        // the square in the plane across each axis, seen from both sides
        auto at = [k] ( float x, float y )
        {
            Vector3f p;
            p[( k + k / 3 ) % 3] = x;
            p[( k + 1 - k / 3 ) % 3] = y;
            return p;
        };
        const auto square = Mesh::fromTriangles( { at( 0, 0 ), at( 10, 0 ), at( 10, 10 ), at( 0, 10 ) }, { { 0_v, 1_v, 2_v }, { 0_v, 2_v, 3_v } } );
        auto in = [&] ( float x, float y ) { return OneMeshIntersection{ 1_f, at( x, y ) }; };
        auto check = [&] ( const OneMeshContours& contours, ForceFill mode )
        {
            const auto cut = cutWithFourThreadsAndOne( square, contours, { .forceFillMode = mode } );
            EXPECT_TRUE( cut.badFaces.none() );
            EXPECT_NEAR( cut.mesh.area(), square.area(), 1e-5 * square.area() );
        };
        const OneMeshIntersection corner{ 3_v, at( 0, 10 ) }, otherCorner{ 2_v, at( 10, 10 ) };
        for ( auto mode : { ForceFill::None, ForceFill::All, ForceFill::SplitCrossings } )
        {
            // from 3_v to (2, 9) and back, then over the same point to (6, 7), beside a lone contour
            check( { { .intersections = { in( 2, 8 ), in( 3, 7 ) } }, { .intersections = { corner, in( 2, 9 ), corner, in( 6, 7 ), otherCorner } } }, mode );
            // a closed contour from (2, 9) around a triangle to the same position, to 3_v and back to its first point
            check( { { .intersections = { in( 2, 9 ), in( 5, 7 ), in( 3, 6 ), in( 2, 9 ), corner, in( 2, 9 ) }, .closed = true } }, mode );
        }
        // the edge from (1, 7) to (2, 8) twice, crossed by another contour
        check( { { .intersections = { in( 5, 9 ), in( 1, 9 ), in( 5, 7 ) } }, { .intersections = { in( 1, 7 ), in( 2, 8 ) } },
            { .intersections = { in( 3, 5 ), in( 1, 7 ), in( 2, 8 ), in( 6, 9 ) } } }, ForceFill::SplitCrossings );
        // a face point on a side, whose edge from 3_v is outside the face for the sweep until the sides are moved outward
        check( { { .intersections = { corner, in( 0, 5 ), in( 6, 8 ) } }, { .intersections = { in( 2, 9 ), in( 4, 6 ) } } }, ForceFill::SplitCrossings );
        // crossing contours that are not split, in a hole large enough for a sweep to plan its fill, which has its own grid: the mesh is valid
        cutWithFourThreadsAndOne( square, { { .intersections = { in( 1, 7 ), corner, in( 2, 4 ), in( 5, 7 ), otherCorner } },
            { .intersections = { corner, in( 1, 7 ), otherCorner } } }, { .forceFillMode = ForceFill::All } );
        // two segments along one line from 3_v, crossed by another contour: the rounded crossing is not on the line, so the face is reported
        auto mesh = square;
        EXPECT_FALSE( cutMeshByContours( mesh, { { at( 1, 8 ), at( 0, 10 ), at( 3, 4 ), at( 3, 7 ) }, { at( 2, 6 ), at( 7, 9 ) } } ).has_value() );
        EXPECT_TRUE( mesh.topology.checkValidity() );
    }
}

// a contour starting at the point where another one crosses the diagonal only touches it for the search of crossings, but the cut orders
// the two equal points on the diagonal by the contours, so in one order the contours cross in triangle 1_f and a path edge has the same hole
// on both sides: every mode reports 1_f, and without force fill the holes are left without faces
TEST( MRMesh, CutMeshBadHoleAtCommonPoint )
{
    const auto square = makeSquareOfTwoTriangles();
    const Vector3f common( 6, 6, 0 );
    const OneMeshContour through{ .intersections = { onSquareSide( square, 2_v, 3_v, Vector3f( 9, 10, 0 ) ), onSquareSide( square, 2_v, 0_v, common ),
        onSquareSide( square, 2_v, 1_v, Vector3f( 10, 2, 0 ) ) } };
    const OneMeshContour start{ .intersections = { onSquareSide( square, 0_v, 2_v, common ), onSquareSide( square, 0_v, 3_v, Vector3f( 0, 8, 0 ) ) } };
    for ( auto mode : { CutMeshParameters::ForceFill::None, CutMeshParameters::ForceFill::All, CutMeshParameters::ForceFill::SplitCrossings } )
    {
        for ( auto part : { CutMeshParameters::FillPart::Both, CutMeshParameters::FillPart::Left, CutMeshParameters::FillPart::Right } )
        {
            for ( bool bad : { false, true } )
            {
                SCOPED_TRACE( testing::Message() << "mode " << int( mode ) << ", part " << int( part ) << ", bad " << bad );
                const auto cut = cutWithFourThreadsAndOne( square, bad ? OneMeshContours{ start, through } : OneMeshContours{ through, start },
                    { .fillPart = part, .forceFillMode = mode } );
                EXPECT_EQ( cut.badFaces.count(), bad ? 1 : 0 );
                EXPECT_EQ( cut.badFaces.test( 1_f ), bad );
                EXPECT_EQ( cut.new2Old.size(), cut.mesh.topology.faceSize() );
                EXPECT_EQ( cut.mesh.topology.numValidFaces() == 0, bad && mode == CutMeshParameters::ForceFill::None );
            }
        }
    }
}

// the map of faces has an entry for every face id of the cut mesh, invalid for a face deleted before the cut, also after the last valid one
// and if the cut adds no faces
TEST( MRMesh, CutMeshFacesMapDeletedFace )
{
    auto mesh = makeSquareOfTwoTriangles();
    const OneMeshContours contours{ { .intersections = { onSquareSide( mesh, 0_v, 1_v, Vector3f( 4, 0, 0 ) ),
        onSquareSide( mesh, 2_v, 1_v, Vector3f( 10, 4, 0 ) ) } } };
    mesh.topology.deleteFace( 1_f );
    FaceMap new2Old;
    cutMesh( mesh, {}, { .new2OldMap = &new2Old } );
    EXPECT_EQ( new2Old.size(), mesh.topology.faceSize() );
    cutMesh( mesh, contours, { .new2OldMap = &new2Old } );
    EXPECT_TRUE( mesh.topology.checkValidity() );
    ASSERT_EQ( new2Old.size(), mesh.topology.faceSize() );
    EXPECT_FALSE( new2Old[1_f].valid() );
    for ( auto f : mesh.topology.getValidFaces() )
        EXPECT_EQ( new2Old[f], 0_f ) << "face " << f;
}

// under force fill, a contour crossing itself in triangle 0_f cuts it into overlapping pieces, so the plan of a piece adds an edge
// of an earlier one and is made again in order; the maps are right, and one thread (filling the holes one after another) cuts the same
TEST( MRMesh, CutMeshRemadePlanMaps )
{
    const auto square = makeSquareOfTwoTriangles();
    const OneMeshContours contours{ { .intersections = { onSquareSide( square, 0_v, 1_v, Vector3f( 3, 0, 0 ) ),
        { 0_f, Vector3f( 5, 3, 0 ) }, { 0_f, Vector3f( 6, 2, 0 ) }, onSquareSide( square, 1_v, 0_v, Vector3f( 2, 0, 0 ) ) } } };
    const auto cut = cutWithFourThreadsAndOne( square, contours, { .forceFillMode = CutMeshParameters::ForceFill::All } );
    checkSquareCutMaps( cut.mesh, cut.new2Old, cut.new2OldEdges );
}

// the holes of the cut paths get the same faces from the search in parallel as from the loop over the paths with one thread: the Union
// of two spheres (B rotated around Z by 8.4 degrees) has a hundred contours, some lone, and many faces crossed by several;
// it cuts mesh A with FillPart::Right and mesh B with FillPart::Left, and with forceCut both with FillPart::Both and ForceFill::All
TEST( MRMesh, CutMeshHolesInParallel )
{
    const Mesh sphere = makeSphere( { .radius = 1.0f, .numMeshVertices = 600 } );
    const auto xf = AffineXf3f::linear( Matrix3f::rotation( Vector3f::plusZ(), float( 8.4 * PI / 180 ) ) );
    for ( bool forceCut : { false, true } )
    {
        Mesh results[2];
        BooleanResultMapper mappers[2];
        for ( int oneThread = 0; oneThread < 2; ++oneThread )
        {
            BooleanResult res;
            withThreads( oneThread ? 1 : 4, [&] { res = boolean( sphere, sphere, BooleanOperation::Union,
                { .rigidB2A = &xf, .mapper = &mappers[oneThread], .forceCut = forceCut } ); } );
            ASSERT_TRUE( res.valid() );
            results[oneThread] = std::move( res.mesh );
        }
        EXPECT_TRUE( results[0] == results[1] );
        EXPECT_TRUE( results[0].topology.edgePerFace() == results[1].topology.edgePerFace()
            && results[0].topology.edgePerVertex() == results[1].topology.edgePerVertex() );
        for ( int obj = 0; obj < 2; ++obj )
        {
            const auto& a = mappers[0].maps[obj];
            const auto& b = mappers[1].maps[obj];
            EXPECT_TRUE( a.cut2origin == b.cut2origin && a.cut2newFaces == b.cut2newFaces && a.old2newEdges == b.old2newEdges
                && a.old2newVerts == b.old2newVerts ) << "mesh " << obj;
        }
    }
}

// the same for open contours cut with FillPart::Both, Left and Right, with the maps of faces and edges or of edges only: six straight paths
// on 3x3 squares from inside a triangle to inside another, two in every row; the bottom two end in one triangle from either side, so its hole
// holds both sides of the last edges of both, the others go side by side (the top two in opposite directions) and start or end two in one triangle
TEST( MRMesh, CutMeshOpenContoursHolesInParallel )
{
    const auto mesh = makeSquares3x3();
    const std::pair<Vector3f, Vector3f> lines[] = {
        { Vector3f( 0.2f, 0.45f, 0 ), Vector3f( 1.3f, 0.6f, 0 ) }, { Vector3f( 2.8f, 0.55f, 0 ), Vector3f( 1.55f, 0.7f, 0 ) },
        { Vector3f( 0.15f, 1.3f, 0 ), Vector3f( 2.75f, 1.55f, 0 ) }, { Vector3f( 0.3f, 1.55f, 0 ), Vector3f( 2.7f, 1.9f, 0 ) },
        { Vector3f( 0.15f, 2.35f, 0 ), Vector3f( 2.75f, 2.45f, 0 ) }, { Vector3f( 2.9f, 2.75f, 0 ), Vector3f( 0.1f, 2.6f, 0 ) } };
    OneMeshContours contours;
    for ( const auto& [a, b] : lines )
    {
        const auto c = surfaceLineToMeshContour( mesh, { mesh.projectPoint( a ).mtp( mesh.topology ), mesh.projectPoint( b ).mtp( mesh.topology ) } );
        ASSERT_TRUE( c.has_value() );
        // the contours end inside faces (so some holes hold both sides of a path edge) and cross only edges in between
        const auto& in = c->intersections;
        EXPECT_TRUE( in.front().isFace() && in.back().isFace()
            && std::all_of( in.begin() + 1, in.end() - 1, [] ( const OneMeshIntersection& i ) { return i.isEdge(); } ) );
        contours.push_back( *c );
    }
    for ( auto part : { CutMeshParameters::FillPart::Both, CutMeshParameters::FillPart::Left, CutMeshParameters::FillPart::Right } )
    {
        for ( bool facesMap : { true, false } )
        {
            SCOPED_TRACE( testing::Message() << "fill part " << int( part ) << ( facesMap ? ", faces and edges maps" : ", edges map only" ) );
            EXPECT_TRUE( cutWithFourThreadsAndOne( mesh, contours, { .fillPart = part }, facesMap ).badFaces.none() );
        }
    }
}

// the new path edges and vertices get their ids in the order of the contours, in a small cut and in one large enough for several threads
TEST( MRMesh, CutMeshIdsFollowContours )
{
    for ( int numCopies : { 1, 30 } )
    {
        SCOPED_TRACE( testing::Message() << numCopies << " copies" );
        Mesh mesh, squares = makeSquares3x3();
        OneMeshContours contours;
        for ( int i = 0; i < numCopies; ++i )
        {
            const VertId v0( mesh.topology.vertSize() );
            for ( int j = 0; j < 4; ++j ) // only the first two are cut: many more edges than intersections, as in most cuts
            {
                mesh.addMesh( squares );
                squares.transform( AffineXf3f::translation( Vector3f( 4, 0, 0 ) ) );
            }
            auto atVert = [&] ( int v ) { return OneMeshIntersection( v0 + v, mesh.points[v0 + v] ); };
            auto onEdge = [&] ( int a, int b, float t ) { return onSide( mesh, v0 + a, v0 + b, t ); };
            // in the face to the left of edge ab, near a
            auto inFace = [&] ( int a, int b, float p, float q )
            {
                const auto e = mesh.topology.findEdge( v0 + a, v0 + b );
                return OneMeshIntersection( mesh.topology.left( e ), mesh.triPoint( MeshTriPoint( e, TriPointf( p, q ) ) ) );
            };
            for ( const auto& contour : OneMeshContours{
                {},
                { .intersections = { onEdge( 2, 6, 0.5f ) } },
                // to a point and back, from a mesh vertex, closed from the point, and closed from the point with a loop at the vertex
                { .intersections = { atVert( 14 ), inFace( 14, 10, 0.3f, 0.3f ), atVert( 14 ) } },
                { .intersections = { inFace( 15, 14, 0.2f, 0.2f ), atVert( 15 ), inFace( 15, 14, 0.2f, 0.2f ) }, .closed = true },
                { .intersections = { inFace( 5, 6, 0.5f, 0.2f ), atVert( 5 ), inFace( 5, 1, 0.5f, 0.2f ), inFace( 5, 1, 0.2f, 0.5f ), atVert( 5 ),
                    inFace( 5, 6, 0.5f, 0.2f ) }, .closed = true },
                // closed through a mesh vertex and closed from one
                { .intersections = { onEdge( 7, 2, 0.3f ), inFace( 2, 3, 0.5f, 0.3f ), onEdge( 2, 7, 0.3f ), atVert( 6 ), onEdge( 7, 2, 0.3f ) }, .closed = true },
                { .intersections = { atVert( 1 ), inFace( 1, 2, 0.5f, 0.2f ), inFace( 1, 2, 0.2f, 0.5f ), atVert( 1 ) }, .closed = true },
                // along an edge, along an edge and then across faces, and to a mesh vertex
                { .intersections = { atVert( 4 ), atVert( 5 ) } },
                { .intersections = { atVert( 3 ), atVert( 7 ), onEdge( 6, 11, 0.5f ), onEdge( 10, 11, 0.5f ), onEdge( 15, 11, 0.5f ) } },
                { .intersections = { onEdge( 8, 4, 0.5f ), onEdge( 8, 9, 0.2f ), onEdge( 8, 13, 0.5f ), atVert( 12 ) } },
                // across a corner and closed around a mesh vertex
                { .intersections = { onEdge( 0, 1, 0.5f ), onEdge( 0, 5, 0.4f ), onEdge( 0, 4, 0.5f ) } },
                { .intersections = { onEdge( 9, 10, 0.3f ), onEdge( 9, 14, 0.3f ), onEdge( 9, 13, 0.3f ), onEdge( 9, 8, 0.3f ),
                    onEdge( 9, 4, 0.3f ), onEdge( 9, 5, 0.3f ), onEdge( 9, 10, 0.3f ) }, .closed = true },
                // in the second squares: of two intersections, from inside a face, and closed inside a face
                { .intersections = { onEdge( 16, 17, 0.5f ), onEdge( 16, 21, 0.5f ) } },
                { .intersections = { inFace( 26, 27, 0.5f, 0.2f ), onEdge( 26, 31, 0.5f ), onEdge( 30, 31, 0.5f ) } },
                { .intersections = { inFace( 22, 23, 0.2f, 0.2f ), inFace( 22, 23, 0.5f, 0.2f ), inFace( 22, 23, 0.2f, 0.5f ),
                    inFace( 22, 23, 0.2f, 0.2f ) }, .closed = true } } )
                contours.push_back( contour );
        }
        const auto cut = cutWithFourThreadsAndOne( mesh, contours, {} );
        // one split piece per intersection with an edge; from 512 of them, cutMesh connects the pieces in parallel
        EXPECT_EQ( cut.new2OldEdges.splitEdges.count() >= 512, numCopies > 1 );
        const auto& topology = cut.mesh.topology;
        EXPECT_TRUE( cut.badFaces.none() );
        EXPECT_NEAR( cut.mesh.area(), mesh.area(), 1e-5 * mesh.area() ); // no overlaps from a wrong order of intersections along an edge
        ASSERT_EQ( cut.paths.size(), contours.size() );
        EdgeId nextEdge( mesh.topology.edgeSize() );
        VertId nextVert( mesh.topology.vertSize() );
        auto expectKnownOrNext = [] ( auto id, auto& next, int step )
        {
            EXPECT_LE( id, next );
            if ( id == next )
                next += step;
        };
        for ( size_t c = 0; c < contours.size(); ++c )
        {
            const auto in = contours[c].intersections;
            const auto& path = cut.paths[c];
            ASSERT_EQ( path.size(), in.empty() ? 0 : in.size() - 1 );
            for ( size_t i = 0; i < path.size(); ++i )
            {
                SCOPED_TRACE( testing::Message() << "contour " << c << ", path edge " << i );
                const auto org = topology.org( path[i] );
                const auto dest = topology.dest( path[i] );
                expectKnownOrNext( path[i], nextEdge, 2 );
                expectKnownOrNext( org, nextVert, 1 );
                expectKnownOrNext( dest, nextVert, 1 );
                EXPECT_EQ( cut.mesh.points[org], in[i].coordinate );
                EXPECT_EQ( cut.mesh.points[dest], in[i + 1].coordinate );
            }
        }
        const int numNewVerts = 33 * numCopies; // and as many new path edges
        EXPECT_EQ( nextEdge, EdgeId( mesh.topology.edgeSize() ) + 2 * numNewVerts );
        EXPECT_EQ( nextVert, VertId( mesh.topology.vertSize() ) + numNewVerts );
        EXPECT_EQ( topology.vertSize(), size_t( nextVert ) );
        EXPECT_EQ( topology.numValidVerts(), int( nextVert ) );
    }
}

namespace
{

// the bad faces of meshes A and B by their forced boolean
std::array<FaceBitSet, 2> forcedBooleanBadFaces( const Mesh& meshA, const Mesh& meshB, const AffineXf3f* rigidB2A = nullptr )
{
    auto res = boolean( meshA, meshB, BooleanOperation::Union, { .rigidB2A = rigidB2A, .forceCut = true } );
    return { std::move( res.meshABadContourFaces ), std::move( res.meshBBadContourFaces ) };
}

// two overlapping boxes from z0 to z1 above the middle of the unit cube, whose contours on the top of the cube cross twice
Mesh makeTwoBoxes( float z0, float z1 )
{
    auto res = makeCube( Vector3f( 0.4f, 0.4f, z1 - z0 ), Vector3f( 0.2f, 0.2f, z0 ) );
    res.addMesh( makeCube( Vector3f( 0.4f, 0.4f, z1 - z0 ), Vector3f( 0.4f, 0.4f, z0 ) ) );
    return res;
}

// two cylinders of radius 0.1 with the given number of sides from z = 0.5 to 1.5 around c0 and c1, every one crossing the top of the unit
// cube by its 2 * sides vertical and diagonal side edges
Mesh makeTwoCylinders( int sides, const Vector2f& c0, const Vector2f& c1 )
{
    Mesh res;
    for ( const auto& c : { c0, c1 } )
    {
        auto cylinder = makeCylinder( 0.1f, 1, sides );
        cylinder.transform( AffineXf3f::translation( Vector3f( c.x, c.y, 0.5f ) ) );
        res.addMesh( cylinder );
    }
    return res;
}

} //anonymous namespace

// the top of a cube crossed by two overlapping boxes, whose two closed contours there cross twice, on the exact predicates: axis-aligned,
// where the coordinates leave most pairs open, rotated, with the cube cut as mesh B in other coordinates, and with the boxes standing
// on the top, in its plane
TEST( MRMesh, ForceFillCrossingsBoolean )
{
    const auto cube = makeCube( Vector3f::diagonal( 1 ), Vector3f() );
    auto expectTop = [&] ( const FaceBitSet& bad, const Mesh& mesh, const AffineXf3f& xf )
    {
        EXPECT_EQ( bad.count(), 2 );
        for ( auto f : bad )
            EXPECT_NEAR( xf( mesh.triCenter( f ) ).z, 1, 1e-5f );
    };
    const auto boxes = makeTwoBoxes( 0.5f, 1.5f );
    for ( bool rotated : { false, true } )
    {
        SCOPED_TRACE( rotated ? "rotated" : "axis-aligned" );
        auto b = boxes;
        if ( rotated )
            b.transform( AffineXf3f::xfAround( Matrix3f::rotation( Vector3f( 0.1f, 0.2f, 1 ).normalized(), 0.3f ), Vector3f::diagonal( 0.5f ) ) );
        expectTop( forcedBooleanBadFaces( cube, b )[0], cube, {} );
    }
    // a single box crosses nothing
    EXPECT_TRUE( forcedBooleanBadFaces( cube, makeCube( Vector3f( 0.4f, 0.4f, 1 ), Vector3f( 0.2f, 0.2f, 0.5f ) ) )[0].none() );

    const AffineXf3f xf( Matrix3f::rotation( Vector3f( 1, 2, 3 ).normalized(), 0.7f ), Vector3f( 0.3f, -0.2f, 0.1f ) );
    auto local = cube;
    local.transform( xf.inverse() );
    expectTop( forcedBooleanBadFaces( boxes, local, &xf )[1], local, xf );

    expectTop( forcedBooleanBadFaces( cube, makeTwoBoxes( 1, 1.5f ) )[0], cube, {} );
}

// the top of a cube crossed by two cylinders through its diagonal, so that their contours are not lone ones (the plain cut reports the face
// of crossing lone contours already): overlapping cylinders, whose contours cross twice inside the triangle below the diagonal, where they
// have 22 segments with 8 sides, which are tested in pairs, or 154 with 64 sides, which the sweep tests, both on the exact predicates, make
// that triangle bad under force fill, while the plain cut does not report it, as the contours leave valid hole loops there; separate
// cylinders make nothing bad
TEST( MRMesh, ForceFillCrossingsCylinders )
{
    const auto cube = makeCube( Vector3f::diagonal( 1 ), Vector3f() );
    for ( int sides : { 8, 64 } )
    {
        for ( bool overlap : { true, false } )
        {
            SCOPED_TRACE( testing::Message() << sides << " sides, " << ( overlap ? "overlapping" : "separate" ) );
            // the first cylinder is mostly below the diagonal, the second one is on it, by the first one or further along the diagonal
            const auto cylinders = makeTwoCylinders( sides, { 0.55f, 0.48f }, overlap ? Vector2f( 0.52f, 0.51f ) : Vector2f( 0.77f, 0.76f ) );
            EXPECT_TRUE( boolean( cube, cylinders, BooleanOperation::Union ).meshABadContourFaces.none() );
            const auto bad = forcedBooleanBadFaces( cube, cylinders );
            EXPECT_EQ( bad[0].count(), overlap ? 1 : 0 );
            for ( auto f : bad[0] )
            {
                const auto c = cube.triCenter( f );
                EXPECT_NEAR( c.z, 1, 1e-5f );
                EXPECT_GT( c.x, c.y );
            }
            EXPECT_TRUE( bad[1].none() );
        }
    }
}

// the float overload of hasCrossing on more than 32 segments, which the sweep tests: 30 vertical segments, a chain of two segments over
// the tops of the first two, the third one again and reversed, and a segment from a point to itself, all of which only touch, with
// a segment from the top of the first vertical one to the bottom of the second one, touching them only, or of the sixth one, crossing four
TEST( MRMesh, HasCrossingFloatSweep )
{
    Vector<Vector2i, VertId> points;
    Vector<TwoVertIds> segments;
    for ( int i = 0; i < 30; ++i )
    {
        segments.push_back( { VertId( 2 * i ), VertId( 2 * i + 1 ) } );
        points.emplace_back( 1000 * i, 0 );
        points.emplace_back( 1000 * i, 10000 );
    }
    points.emplace_back( 500, 12000 );
    segments.insert( segments.end(), { { 1_v, 60_v }, { 60_v, 3_v }, { 4_v, 5_v }, { 5_v, 4_v }, { 6_v, 6_v } } );
    const auto cache = PlanarTriangulation::makeSweepLineCache();
    for ( bool cross : { true, false } )
    {
        auto s = segments;
        s.push_back( { 1_v, cross ? 10_v : 2_v } );
        EXPECT_EQ( PlanarTriangulation::hasCrossing( s, points, cache.get() ), cross );
    }
}

// a flat rectangle of two triangles and the same triangles reversed, with the same vertices (a closed double-sided sheet, whose diagonals
// make a multiple edge), across the top of the unit cube inside one triangle of it, which the plain cut reports bad: the contours of its sides
// there coincide, and the current crossing search reports that triangle too, since the predicates cannot tell apart the crossings
// of the diagonals of both sides, defined alike, and their failure makes the face bad, although the segments only touch there
TEST( MRMesh, ForceFillDoubleSidedSheet )
{
    const auto cube = makeCube( Vector3f::diagonal( 1 ), Vector3f() );
    const auto sheet = Mesh::fromTriangles( { Vector3f( 0.3f, 0.15f, 0.5f ), Vector3f( 0.7f, 0.15f, 0.5f ), Vector3f( 0.7f, 0.15f, 1.5f ),
        Vector3f( 0.3f, 0.15f, 1.5f ) }, { { 0_v, 1_v, 2_v }, { 0_v, 2_v, 3_v }, { 0_v, 2_v, 1_v }, { 0_v, 3_v, 2_v } } );
    const auto plain = boolean( cube, sheet, BooleanOperation::Union );
    EXPECT_EQ( plain.meshABadContourFaces.count(), 1 );
    const auto forced = boolean( cube, sheet, BooleanOperation::Union, { .forceCut = true } );
    ASSERT_TRUE( forced.valid() ) << forced.errorString;
    EXPECT_TRUE( forced.mesh.topology.checkValidity() );
    EXPECT_EQ( forced.meshABadContourFaces.count(), 1 );
    EXPECT_EQ( forced.meshABadContourFaces.find_first(), plain.meshABadContourFaces.find_first() );
    EXPECT_TRUE( forced.meshBBadContourFaces.none() );
}

namespace
{

// the bad faces of the plain and the forced cut of a mesh along its self-intersections as selfBoolean cuts it: with sortData, and every open
// contour closed through the fold vertices at its ends (the third vertices of the faces right of its first intersected edge and left
// of its last one, which are corners of the intersected triangles too), from the first one along the contour on one sheet and back along
// its pair on the other sheet, with the edge-triangle intersections of the vertex points repeated to keep both kinds of contours aligned;
// it asserts what selfBoolean requires: the pair of every contour is the next one in the order of orderSelfIntersectionContours,
// and the fold vertices are corners of the first and the last intersected triangles; then it calls
// checkCut if it is given, with these contours and sortData
void selfCutBadFaces( const Mesh& mesh, std::array<FaceBitSet, 2>& bad,
    const std::function<void( const OneMeshContours&, const SortIntersectionsData& )>& checkCut = {} )
{
    const auto conv = getVectorConverters( mesh );
    auto contours = orderSelfIntersectionContours( mesh.topology, findSelfCollidingEdgeTrisPrecise( mesh, conv.toInt ) );
    const auto selfInters = getOneMeshSelfIntersectionContours( mesh, contours, conv );
    // the same crossing of an edge and a triangle, seen from the other sheet
    auto mirrors = [] ( const VarEdgeTri& a, const VarEdgeTri& b )
    {
        return a.isEdgeATriB() != b.isEdgeATriB() && a.tri() == b.tri() && a.edge == b.edge.sym();
    };
    auto isCorner = [&] ( VertId v, FaceId f )
    {
        const auto t = mesh.topology.getTriVerts( f );
        return v == t[0] || v == t[1] || v == t[2];
    };
    auto join = [] ( auto& c, auto& other, auto first, auto last )
    {
        c.insert( c.begin(), first );
        c.push_back( last );
        c.insert( c.end(), other.begin(), other.end() );
        c.push_back( first );
        other.clear();
    };
    // the joined contours keep their indices: contour k + 1 joined to contour k becomes empty
    OneMeshContours inters;
    auto& out = inters.intersections;
    auto append = [&] ( size_t j ) { out.insert( out.end(), selfInters[j].intersections.begin(), selfInters[j].intersections.end() ); };
    auto appendVert = [&] ( VertId v ) { out.emplace_back( v, mesh.points[v] ); };
    Vector<int> offsets( contours.size() + 1 );
    for ( size_t k = 0; k < contours.size(); k += 2 )
    {
        auto& c = contours[k];
        ASSERT_TRUE( mirrors( isClosed( c ) ? contours[k + 1].front() : contours[k + 1].back(), c.front() ) );
        if ( isClosed( c ) )
        {
            for ( size_t j : { k, k + 1 } )
            {
                append( j );
                offsets[j + 1] = int( out.size() );
                if ( selfInters.closed.test( j ) )
                    inters.closed.autoResizeSet( j );
            }
            continue;
        }
        const auto sv = mesh.topology.dest( mesh.topology.prev( c.front().edge ) );
        const auto fv = mesh.topology.dest( mesh.topology.next( c.back().edge ) );
        ASSERT_TRUE( isCorner( sv, c.front().tri() ) && isCorner( fv, c.back().tri() ) );
        appendVert( sv );
        append( k );
        appendVert( fv );
        append( k + 1 );
        appendVert( sv );
        offsets[k + 1] = offsets[k + 2] = int( out.size() );
        inters.closed.autoResizeSet( k );
        join( c, contours[k + 1], c.front(), c.back() );
    }
    inters.offsets = std::move( offsets );
    const SortIntersectionsData sortData{ mesh, contours, conv.toInt, nullptr, 0, false };
    Mesh plain = mesh, forced = mesh;
    bad = { cutMesh( plain, inters, { .sortData = &sortData } ).fbsWithContourIntersections,
        cutMesh( forced, inters, { .sortData = &sortData, .forceFillMode = CutMeshParameters::ForceFill::All } ).fbsWithContourIntersections };
    if ( checkCut )
        checkCut( inters, sortData );
}

// the triangles of mesh that map to old face f, every one from its smallest vertex id, sorted
std::vector<ThreeVertIds> trianglesFrom( const Mesh& mesh, const FaceMap& new2Old, FaceId f )
{
    std::vector<ThreeVertIds> res;
    for ( auto g : mesh.topology.getValidFaces() )
    {
        if ( new2Old[g] != f )
            continue;
        auto t = mesh.topology.getTriVerts( g );
        std::rotate( t.begin(), std::min_element( t.begin(), t.end() ), t.end() );
        res.push_back( t );
    }
    std::sort( res.begin(), res.end() );
    return res;
}

} //anonymous namespace

// selfBoolean's contours through mesh vertices, with sortData under force fill: a closed mesh folded through itself, whose sheets A (0_f, 1_f)
// and B (5_f to 8_f) cross from 0_v to 1_v, the fold vertices of both, so that its open contours are closed through them; 0_f, removed at 0_v
// before the search, has 0_v and three more points, which the search tests on the exact predicates without finding a crossing; then a box
// through the fold next to 0_v crosses the double curve twice where 0_f and 5_f, the faces of 0_v on both sheets, cross: in each of them,
// the contour of the box enters and leaves on one side, crossing the contour of the fold from 0_v twice, which leaves valid hole loops,
// so that only the search reports them, while the two faces of the box there have one crossing each, which the plain cut reports already;
// under SplitCrossings, all these crossings are split, also in 0_f and 5_f, where the contour of the fold that the box crosses ends at 0_v:
// the triangle of the other sheet along it is the one at its other end with 0_v, and no face is reported then
TEST( MRMesh, ForceFillCrossingsFoldVertex )
{
    const auto spindle = Mesh::fromTriangles( { Vector3f( 0, 0, 0 ), Vector3f( 16, 0, 0 ), Vector3f( 8, 2, 2 ), Vector3f( 8, -2, -2 ),
        Vector3f( 3, 2, -2 ), Vector3f( 11, 2, -2 ), Vector3f( 3, -2, 2 ), Vector3f( 11, -2, 3 ) },
        { { 0_v, 2_v, 3_v }, { 1_v, 3_v, 2_v }, { 0_v, 3_v, 4_v }, { 5_v, 4_v, 3_v }, { 3_v, 1_v, 5_v }, { 0_v, 4_v, 6_v }, { 7_v, 6_v, 4_v },
          { 4_v, 5_v, 7_v }, { 1_v, 7_v, 5_v }, { 0_v, 6_v, 2_v }, { 6_v, 7_v, 2_v }, { 7_v, 1_v, 2_v } } );
    std::array<FaceBitSet, 2> bad;
    ASSERT_NO_FATAL_FAILURE( selfCutBadFaces( spindle, bad ) );
    for ( const auto& b : bad )
        EXPECT_TRUE( b.none() );

    auto mesh = spindle;
    const Vector3f sides[3] = { Vector3f( -8, 3, 0 ), Vector3f( 6, 3, 0 ), Vector3f( 0, 0, 8 ) };
    mesh.addMesh( makeParallelepiped( sides, Vector3f( 2, -0.25f, -4 ) ) );
    ASSERT_NO_FATAL_FAILURE( selfCutBadFaces( mesh, bad, [&] ( const OneMeshContours& inters, const SortIntersectionsData& sortData )
    {
        Mesh all = mesh, split = mesh;
        FaceMap allMap, splitMap;
        cutMesh( all, inters, { .sortData = &sortData, .new2OldMap = &allMap, .forceFillMode = CutMeshParameters::ForceFill::All } );
        const auto splitBad = cutMesh( split, inters, { .sortData = &sortData, .new2OldMap = &splitMap,
            .forceFillMode = CutMeshParameters::ForceFill::SplitCrossings } ).fbsWithContourIntersections;
        EXPECT_TRUE( split.topology.checkValidity() );
        EXPECT_TRUE( splitBad.none() );
        // the vertices of the crossings, one in each face of the box and two in each of 0_f and 5_f, follow those of the cut
        ASSERT_EQ( split.points.size(), all.points.size() + 6 );
        EXPECT_TRUE( std::equal( all.points.begin(), all.points.end(), split.points.begin() ) );
        for ( auto f : { 0_f, 5_f } )
        {
            VertBitSet crossings;
            for ( const auto& t : trianglesFrom( split, splitMap, f ) )
                for ( auto v : t )
                    if ( v >= int( all.points.size() ) )
                        crossings.autoResizeSet( v );
            EXPECT_EQ( crossings.count(), 2 ) << "face " << f;
        }
    } ) );
    const auto& [plain, forced] = bad;
    EXPECT_EQ( plain.count(), 2 );
    const auto added = forced - plain;
    EXPECT_EQ( added.count(), 2 );
    EXPECT_TRUE( added.test( 0_f ) );
    EXPECT_TRUE( added.test( 5_f ) );
    EXPECT_TRUE( ( plain - forced ).none() );

    // selfBoolean closes the contours the same way, and splits all their crossings
    const auto res = selfBoolean( mesh );
    ASSERT_TRUE( res.has_value() ) << res.error();
    EXPECT_TRUE( res->topology.checkValidity() );
    EXPECT_EQ( res->topology.findNumHoles(), 0 );
}

// two crossing spheres with their vertices rounded to a coarse grid, cut along their intersections as selfBoolean cuts them, with sortData
// under SplitCrossings: where the sheets meet at grid points, many points of a hole coincide in floats, and a hole passing a crossing
// twice (around a loop of a contour crossing itself) got triangles across both its corners there from the planar fill; such holes are
// split in monotone parts on the exact predicates before, so every face is a triangle; the cut under All in selfCutBadFaces regenerates
// a fill plan that makes another number of triangles, which the face count expected in Debug follows
TEST( MRMesh, ForceFillCrossingsQuantizedSpheres )
{
    Mesh mesh;
    for ( const auto& [n, c] : { std::pair{ 22, Vector3f( -0.14f, 0.09f, -0.14f ) }, std::pair{ 68, Vector3f( 0.2f, 0.34f, -0.14f ) } } )
    {
        auto sphere = makeSphere( { .radius = 0.5f, .numMeshVertices = n } );
        sphere.transform( AffineXf3f::translation( c ) );
        mesh.addMesh( sphere );
    }
    for ( auto& p : mesh.points )
        for ( int i = 0; i < 3; ++i )
            p[i] = std::round( 4 * p[i] ) / 4;
    std::array<FaceBitSet, 2> bad;
    ASSERT_NO_FATAL_FAILURE( selfCutBadFaces( mesh, bad, [&] ( const OneMeshContours& inters, const SortIntersectionsData& sortData )
    {
        Mesh cut = mesh;
        cutMesh( cut, inters, { .sortData = &sortData, .forceFillMode = CutMeshParameters::ForceFill::SplitCrossings } );
        EXPECT_TRUE( cut.topology.checkValidity() );
        EXPECT_EQ( cut.topology.findNumHoles(), 0 );
        for ( auto f : cut.topology.getValidFaces() )
            EXPECT_TRUE( cut.topology.isLeftTri( cut.topology.edgeWithLeft( f ) ) ) << "face " << f;
    } ) );
}

// two spheres crossing along many closed contours and a sweep with folds inside a third sphere: no two contours share a vertex, so four threads
// cut and stitch the pairs of contours in parallel, and one thread takes them one after another; the same if only the boundary of the union
// is kept, and with holes in a sphere, where the contours that end there are not cut, and with more unused points than new vertices
TEST( MRMesh, SelfBooleanInParallel )
{
    Mesh mesh = makeSphere( { .radius = 1, .numMeshVertices = 1000 } );
    Mesh sphere = mesh;
    sphere.transform( AffineXf3f::linear( Matrix3f::rotation( Vector3f::plusZ(), 0.01f ) ) );
    mesh.addMesh( sphere );
    Contour3f circle;
    for ( int i = 0; i <= 16; ++i )
        circle.push_back( 0.15f * Vector3f( std::cos( i % 16 * PI_F / 8 ), std::sin( i % 16 * PI_F / 8 ), 0.f ) );
    mesh.addMesh( makeMovementBuildBody( { circle }, { { { 3.f, 0.f, 0.f }, { 4.f, 0.f, 0.f }, { 3.2f, 0.3f, 0.f }, { 3.f, 0.f, 0.f } } } ) );
    Mesh around = makeSphere( { .radius = 1.2f, .numMeshVertices = 100 } );
    around.transform( AffineXf3f::translation( { 3.5f, 0.1f, 0.f } ) );
    mesh.addMesh( around );

    auto check = [&] ( bool onlyWindingBoundary )
    {
        Mesh results[2];
        FaceMap new2Old[2];
        for ( int oneThread = 0; oneThread < 2; ++oneThread )
            withThreads( oneThread ? 1 : 4, [&]
            {
                auto res = doSelfBoolean( mesh, &new2Old[oneThread], onlyWindingBoundary );
                ASSERT_TRUE( res.has_value() ) << res.error();
                results[oneThread] = std::move( *res );
            } );
        const auto& [a, b] = results;
        EXPECT_TRUE( a.topology.checkValidity() );
        EXPECT_EQ( a.topology.findNumHoles(), mesh.topology.findNumHoles() );
        EXPECT_TRUE( a.topology == b.topology );
        EXPECT_TRUE( a.points == b.points );
        EXPECT_TRUE( a.topology.edgePerFace() == b.topology.edgePerFace() && a.topology.edgePerVertex() == b.topology.edgePerVertex() );
        EXPECT_TRUE( new2Old[0] == new2Old[1] );
    };
    check( false );
    check( true );

    FaceBitSet holes( mesh.topology.faceSize() );
    for ( FaceId f( 0 ); f < 1000; f += 250 )
        holes.set( f );
    mesh.deleteFaces( holes );
    mesh.points.resize( 100000 );
    check( false );
}

TEST( MRMesh, OrientContoursEvenOdd )
{
    // cuts a copy of the mesh by closed polylines through the projections of their points, splitting the crossings,
    // and returns it with the faces to the left of the cut paths directed by the even-odd rule
    auto evenOddLeft = [] ( Mesh mesh, const Contours3f& polylines )
    {
        OneMeshContours contours;
        for ( const auto& poly : polylines )
        {
            std::vector<MeshTriPoint> mtps;
            for ( const auto& p : poly )
                mtps.push_back( mesh.projectPoint( p ).mtp( mesh.topology ) );
            contours.push_back( surfaceLineToMeshContour( mesh, mtps ).value() );
        }
        auto res = cutMesh( mesh, contours, { .forceFillMode = CutMeshParameters::ForceFill::SplitCrossings } );
        EXPECT_TRUE( res.fbsWithContourIntersections.none() );
        EXPECT_TRUE( mesh.topology.checkValidity() );
        const auto metric = edgeLengthMetric( mesh );
        orientContoursEvenOdd( mesh.topology, res.resultCut, metric );
        auto left = fillContourLeftByGraphCut( mesh.topology, res.resultCut, metric );
        return std::pair( std::move( mesh ), std::move( left ) );
    };

    const auto grid = makeRegularGridMesh( 21, 21, [] ( size_t, size_t ) { return true; },
        [] ( size_t x, size_t y ) { return Vector3f( float( x ), float( y ), 0 ); } ).value();
    auto leftArea = [&] ( const Contours3f& polylines )
    {
        const auto [mesh, left] = evenOddLeft( grid, polylines );
        return mesh.area( left );
    };
    auto square = [] ( float x0, float y0, float side )
    {
        return Contour3f{ { x0, y0, 0 }, { x0 + side, y0, 0 }, { x0 + side, y0 + side, 0 }, { x0, y0 + side, 0 }, { x0, y0, 0 } };
    };

    // a loop crossing itself at (1.5 + 128/11, 2.3 + 96/11): both lobes, the larger one (93.09) counter-clockwise, the other (13.09) clockwise
    EXPECT_NEAR( leftArea( { { { 1.5f, 2.3f, 0 }, { 17.5f, 14.3f, 0 }, { 17.5f, 8.3f, 0 }, { 1.5f, 18.3f, 0 }, { 1.5f, 2.3f, 0 } } } ), 1168.0 / 11, 0.01 );

    // nested loops of one direction: the ring
    const auto outer = square( 2.3f, 2.6f, 15.1f );
    EXPECT_NEAR( leftArea( { outer, square( 6.3f, 6.6f, 6.1f ) } ), 15.1 * 15.1 - 6.1 * 6.1, 0.01 );

    // overlapping loops of one direction, crossing each other: both without their overlap
    EXPECT_NEAR( leftArea( { square( 2.3f, 2.6f, 10.1f ), square( 7.2f, 7.7f, 10.2f ) } ), 10.1 * 10.1 + 10.2 * 10.2 - 2 * 5.2 * 5.0, 0.01 );

    // the left side is kept where it is defined: a clockwise loop takes the outside
    EXPECT_NEAR( leftArea( { Contour3f( outer.rbegin(), outer.rend() ) } ), 400 - 15.1 * 15.1, 0.01 );

    // contours along the grid lines through given points, without a cut
    auto gridPath = [&] ( std::initializer_list<Vector2i> points )
    {
        EdgePath res;
        for ( auto it = points.begin(); it + 1 != points.end(); ++it )
        {
            for ( auto p = *it; p != it[1]; )
            {
                const VertId v( p.x + 21 * p.y );
                p += Vector2i( sgn( it[1].x - p.x ), sgn( it[1].y - p.y ) );
                res.push_back( grid.topology.findEdge( v, VertId( p.x + 21 * p.y ) ) );
            }
        }
        return res;
    };
    auto gridSquare = [&] ( int x0, int y0, int side )
    {
        return gridPath( { { x0, y0 }, { x0 + side, y0 }, { x0 + side, y0 + side }, { x0, y0 + side }, { x0, y0 } } );
    };
    auto gridLeftArea = [&] ( std::vector<EdgePath> contours )
    {
        const auto metric = edgeLengthMetric( grid );
        orientContoursEvenOdd( grid.topology, contours, metric );
        return grid.area( fillContourLeftByGraphCut( grid.topology, contours, metric ) );
    };

    // nested loops of one direction, the outer one along the border of the mesh: the ring
    EXPECT_NEAR( gridLeftArea( { gridSquare( 0, 0, 20 ), gridSquare( 6, 6, 8 ) } ), 400 - 8 * 8, 1e-9 );

    // the edges passed twice separate nothing: nested loops of one direction sharing a part of a side select the ring,
    // and two loops of one direction sharing a side select both
    EXPECT_NEAR( gridLeftArea( { gridSquare( 2, 2, 16 ), gridSquare( 6, 2, 6 ) } ), 16 * 16 - 6 * 6, 1e-9 );
    EXPECT_NEAR( gridLeftArea( { gridSquare( 2, 2, 6 ), gridSquare( 8, 2, 6 ) } ), 2 * 6 * 6, 1e-9 );

    // crossing loops of one direction, the longer one mostly inside the other: both without their overlap
    EXPECT_NEAR( gridLeftArea( { gridSquare( 2, 2, 10 ), gridPath( { { 3, 3 }, { 11, 3 }, { 11, 16 }, { 3, 16 }, { 3, 3 } } ) } ), 10 * 10 + 8 * 13 - 2 * 8 * 9, 1e-9 );

    // the same loop twice: nothing is left of it, and nothing is selected
    std::vector twice{ gridSquare( 4, 4, 6 ), gridSquare( 4, 4, 6 ) };
    EXPECT_EQ( gridLeftArea( twice ), 0.0 );
    orientContoursEvenOdd( grid.topology, twice, edgeLengthMetric( grid ) );
    EXPECT_EQ( twice, std::vector<EdgePath>( 2 ) );

    // a stroke ending with an edge there and back: that edge is removed
    std::vector<EdgePath> spike{ gridPath( { { 4, 4 }, { 8, 4 }, { 8, 5 }, { 8, 4 } } ) };
    orientContoursEvenOdd( grid.topology, spike, edgeLengthMetric( grid ) );
    EXPECT_EQ( spike[0], gridPath( { { 4, 4 }, { 8, 4 } } ) );

    // contours stay as they are where the left side is defined, also on the border of the mesh, and a stroke out of a clockwise loop does not turn it
    auto inner = gridSquare( 6, 6, 8 );
    reverse( inner );
    for ( const auto& contours : { std::vector{ gridSquare( 2, 2, 6 ), gridSquare( 10, 10, 6 ) }, std::vector{ gridSquare( 0, 0, 20 ), inner },
        std::vector<EdgePath>{ gridPath( { { 4, 16 }, { 4, 19 }, { 7, 19 }, { 7, 16 }, { 4, 16 }, { 4, 1 } } ) } } )
    {
        auto oriented = contours;
        orientContoursEvenOdd( grid.topology, oriented, edgeLengthMetric( grid ) );
        EXPECT_EQ( oriented, contours );
    }

    // strokes from (12,10) to the left, right and bottom borders, three regions around: the top is outside by 12 to 10, the bottom one turns, the right one stays
    std::vector strokes{ gridPath( { { 12, 10 }, { 0, 10 } } ), gridPath( { { 12, 10 }, { 20, 10 } } ), gridPath( { { 12, 10 }, { 12, 0 } } ) };
    auto expected = strokes;
    for ( auto& e : expected[2] )
        e = e.sym();
    orientContoursEvenOdd( grid.topology, strokes, edgeLengthMetric( grid ) );
    EXPECT_EQ( strokes, expected );

    // a figure-8 lasso on the outside of a torus, and a loop around its tube on the other side between the vertices of the mesh, whose sides
    // the even-odd rule cannot tell: the graph cut splits the torus there, while the lasso still selects both its lobes
    const float R = 1, r = 0.3f;
    const auto torus = makeTorus( R, r, 64, 32 );
    auto at = [&] ( float phi, float theta )
    {
        return Vector3f( ( R + r * std::cos( theta ) ) * std::cos( phi ), ( R + r * std::cos( theta ) ) * std::sin( phi ), r * std::sin( theta ) );
    };
    Contour3f lasso, loop;
    for ( auto [phi, theta] : { std::pair{ -0.425f, -0.462f }, { 0.375f, 0.258f }, { 0.375f, -0.102f }, { -0.425f, 0.498f }, { -0.425f, -0.462f } } )
        lasso.push_back( at( phi, theta ) );
    for ( int k = 0; k <= 12; ++k )
        loop.push_back( at( PI_F + 0.03f, k % 12 * PI_F / 6 + PI_F / 32 ) );
    // the number of the selected faces (of all faces with all) in a box around the lasso
    auto selectedAtLasso = [&] ( const Contours3f& polylines, bool all = false )
    {
        const auto [mesh, left] = evenOddLeft( torus, polylines );
        int num = 0;
        for ( auto f : all ? mesh.topology.getValidFaces() : left )
        {
            const auto c = mesh.triCenter( f );
            const float phi = std::atan2( c.y, c.x ), theta = std::atan2( c.z, std::sqrt( c.x * c.x + c.y * c.y ) - R );
            if ( phi > -0.45f && phi < 0.4f && theta > -0.5f && theta < 0.52f )
                ++num;
        }
        return num;
    };
    const int lobes = selectedAtLasso( { lasso } );
    EXPECT_GT( lobes, 50 );
    EXPECT_EQ( selectedAtLasso( { lasso, loop } ), lobes );

    // the reversed lasso, its larger lobe clockwise, selects exactly the other faces in the box; the loop with one region on both sides does not vote
    std::reverse( lasso.begin(), lasso.end() );
    const int around = selectedAtLasso( { lasso } );
    EXPECT_EQ( around + lobes, selectedAtLasso( { lasso }, true ) );
    EXPECT_EQ( selectedAtLasso( { lasso, loop } ), around );
}

// a contour starting at a corner of a face, as a point of that face, crossed by another contour in the face: the float sweep can take
// the point as outside the face, so that its edge crosses a side, and only a search with the sides moved a little outward splits the crossing;
// also on the grid moved to 1000, where the larger float ulps of the coordinates move the sides about 100 times farther
TEST( MRMesh, ForceFillCrossingsAtFaceCorner )
{
    for ( float shift : { 0.f, 1000.f } )
    {
        const auto grid = makeRegularGridMesh( 21, 21, [] ( size_t, size_t ) { return true; },
            [shift] ( size_t x, size_t y ) { return Vector3f( shift + float( x ), shift + float( y ), 0 ); } ).value();
        OneMeshContours contours;
        for ( const auto& poly : { Contour3f{ { 5, 9, 0 }, { 1, 9.5f, 0 }, { 2.5f, 9.5f, 0 }, { 5, 9, 0 } },
            Contour3f{ { 3, 7.5f, 0 }, { 5, 10, 0 }, { 9.5f, 8.5f, 0 }, { 3, 7.5f, 0 } } } )
        {
            std::vector<MeshTriPoint> mtps;
            for ( const auto& p : poly )
                mtps.push_back( grid.projectPoint( p + Vector3f( shift, shift, 0 ) ).mtp( grid.topology ) );
            contours.push_back( surfaceLineToMeshContour( grid, mtps ).value() );
        }
        auto mesh = grid;
        const auto res = cutMesh( mesh, contours, { .forceFillMode = CutMeshParameters::ForceFill::SplitCrossings } );
        EXPECT_TRUE( res.fbsWithContourIntersections.none() );
        EXPECT_TRUE( mesh.topology.checkValidity() );
        EXPECT_EQ( mesh.topology.findNumHoles(), 1 );
        // the grid is counterclockwise around z, and no face of the cut turns over, as one split at wrong crossings could;
        // the faces at the contour points on mesh vertices have no area
        for ( auto f : mesh.topology.getValidFaces() )
            EXPECT_GE( mesh.dirDblArea( f ).z, 0 ) << "face " << f;
    }
}

// a thin face, where moving the sides outward would also slide the edge points along them by hundreds of float ulps: a contour from
// the bottom side through two points inside, crossed on its first edge by a chord, which the slide moves to its second edge, and a contour
// through a face point just below the bottom side, outside the face in floats, so that the first search finds a crossing with that side;
// the moved bottom side would clear the face point, but a split at the moved crossing would leave the real one, so the face stays reported
TEST( MRMesh, ForceFillCrossingsElongatedFace )
{
    const auto thin = Mesh::fromTriangles( { Vector3f( 100, 0, 0 ), Vector3f( 103, 0, 0 ), Vector3f( 102.9f, 0.05f, 0 ) }, { { 0_v, 1_v, 2_v } } );
    auto in = [] ( float x, float y ) { return OneMeshIntersection{ 0_f, Vector3f( x, y, 0 ) }; };
    const OneMeshContours contours{
        { .intersections = { onSide( thin, 0_v, 1_v, 2.8f / 3 ), in( 102.803f, 0.01f ), in( 102.81f, 0.02f ), onSide( thin, 2_v, 1_v, 0.5f ) } },
        { .intersections = { onSide( thin, 0_v, 1_v, 2.802f / 3 ), onSide( thin, 0_v, 2_v, 2.8025f / 2.9f ) } },
        { .intersections = { onSide( thin, 2_v, 0_v, 2.4f / 2.9f ), in( 101, -1e-5f ), onSide( thin, 0_v, 2_v, 1.5f / 2.9f ) } } };
    auto mesh = thin;
    const auto res = cutMesh( mesh, contours, { .forceFillMode = CutMeshParameters::ForceFill::SplitCrossings } );
    EXPECT_TRUE( mesh.topology.checkValidity() );
    EXPECT_TRUE( res.fbsWithContourIntersections.test( 0_f ) );
}

// a face in the plane x, y or z = 1000, which the projection of the float sweep drops: the sides move out by a few float ulps of the two other
// coordinates, while a few of 1000 would move the edge points by about 1e-3 and take the crossing of a chord with the first edge of a contour
// to its second edge; a face point on a side, outside the face in floats (0.2f + 0.8f > 1), makes the first search find a crossing with that side
// (and leaves a sliver of negative area in the cut)
TEST( MRMesh, ForceFillCrossingsFarPlane )
{
    for ( int k = 0; k < 3; ++k )
    {
        SCOPED_TRACE( testing::Message() << "plane axis " << k );
        // the coordinates moved cyclically (which keeps the orientation) so that z goes to axis k
        auto perm = [k] ( const Vector3f& p ) { return Vector3f( p[2 - k], p[( 3 - k ) % 3], p[( 4 - k ) % 3] ); };
        const auto tri = Mesh::fromTriangles( { perm( { 0, 0, 1000 } ), perm( { 1, 0, 1000 } ), perm( { 0, 1, 1000 } ) }, { { 0_v, 1_v, 2_v } } );
        auto in = [&] ( float x, float y ) { return OneMeshIntersection{ 0_f, perm( { x, y, 1000 } ) }; };
        const OneMeshContours contours{
            { .intersections = { onSide( tri, 0_v, 1_v, 0.8f ), in( 0.8015f, 0.003f ), in( 0.81f, 0.02f ), onSide( tri, 2_v, 1_v, 0.9f ) } },
            { .intersections = { onSide( tri, 0_v, 1_v, 0.801f ), onSide( tri, 2_v, 1_v, 0.801f ) } },
            { .intersections = { onSide( tri, 0_v, 1_v, 0.3f ), in( 0.2f, 0.8f ), onSide( tri, 0_v, 2_v, 0.5f ) } } };
        auto mesh = tri;
        const auto res = cutMesh( mesh, contours, { .forceFillMode = CutMeshParameters::ForceFill::SplitCrossings } );
        EXPECT_TRUE( res.fbsWithContourIntersections.none() );
        EXPECT_TRUE( mesh.topology.checkValidity() );
        // the first edges of the contour and of the chord end at their crossing
        EXPECT_EQ( res.resultCut.size(), 3 );
        if ( res.resultCut.size() != 3 )
            continue;
        EXPECT_EQ( mesh.topology.dest( res.resultCut[0].front() ), mesh.topology.dest( res.resultCut[1].front() ) );
    }
}

TEST( MRMesh, CutMeshByCrossingContours )
{
    const auto grid = makeRegularGridMesh( 21, 21, [] ( size_t, size_t ) { return true; },
        [] ( size_t x, size_t y ) { return Vector3f( float( x ), float( y ), 0 ); } ).value();
    // a loop crossing itself at (1.5 + 128/11, 2.3 + 96/11), with lobes of 93.09 and 13.09
    const Contour3f bowtie{ { 1.5f, 2.3f, 0 }, { 17.5f, 14.3f, 0 }, { 17.5f, 8.3f, 0 }, { 1.5f, 18.3f, 0 }, { 1.5f, 2.3f, 0 } };

    // both lobes, by the even-odd seeds of the graph cut
    auto mesh = grid;
    auto left = cutMeshByContours( mesh, { bowtie } );
    ASSERT_TRUE( left.has_value() ) << left.error();
    EXPECT_TRUE( mesh.topology.checkValidity() );
    EXPECT_NEAR( mesh.area( *left ), 1168.0 / 11, 0.01 );

    // an open contour crossing itself: its tail has one region on both sides and does not vote, so the closed lobe X-p1-p2
    // is filled only if it goes counterclockwise, as in the reversed contour; the graph cut splits the rest along the tail
    for ( bool reversed : { false, true } )
    {
        mesh = grid;
        Contour3f open( bowtie.begin(), bowtie.end() - 1 );
        if ( reversed )
            std::reverse( open.begin(), open.end() );
        left = cutMeshByContours( mesh, { open } );
        ASSERT_TRUE( left.has_value() ) << left.error();
        EXPECT_TRUE( mesh.topology.checkValidity() );
        EXPECT_EQ( left->test( mesh.projectPoint( Vector3f( 16, 11.2f, 0 ) ).proj.face ), reversed );
    }

    mesh = grid;
    Contours3f above{ bowtie };
    for ( auto& p : above[0] )
        p.z = 1;
    auto paths = cutMeshByProjection( mesh, above, { .direction = Vector3f( 0, 0, -1 ) } );
    ASSERT_TRUE( paths.has_value() ) << paths.error();
    ASSERT_EQ( paths->size(), 1 );
    EXPECT_TRUE( isEdgeLoop( mesh.topology, paths->front() ) );
}

} //namespace MR
