#include <MRMesh/MRFillContours2D.h>
#include <MRMesh/MRMesh.h>
#include <MRMesh/MRVector3.h>
#include <MRMesh/MRMakeSphereMesh.h>
#include <MRMesh/MRTorus.h>
#include <MRMesh/MRMeshTrimWithPlane.h>
#include <MRMesh/MRPlane3.h>
#include <MRMesh/MRRegionBoundary.h>
#include <MRMesh/MRMeshFillHole.h>
#include <MRMesh/MRMeshFixer.h>
#include <MRMesh/MR2DContoursTriangulation.h>
#include <MRMesh/MRContoursCut.h>
#include <MRMesh/MRMeshBuilder.h>
#include <MRMesh/MRMeshDivideWithPlane.h>
#include <MRMesh/MRCube.h>
#include <MRMesh/MRAffineXf3.h>
#include <gtest/gtest.h>
#include <limits>

namespace MR
{

TEST( MRMesh, fillContours2D )
{
    Mesh sphereBig = makeUVSphere( 1.0f, 32, 32 );
    Mesh sphereSmall = makeUVSphere( 0.7f, 16, 16 );

    sphereSmall.topology.flipOrientation();
    sphereBig.addMesh( sphereSmall );

    trimWithPlane( sphereBig, TrimWithPlaneParams{ .plane = Plane3f::fromDirAndPt( Vector3f::plusZ(), Vector3f() ) } );
    sphereBig.pack();

    auto firstNewFace = sphereBig.topology.lastValidFace() + 1;
    auto v = fillContours2D( sphereBig, sphereBig.topology.findHoleRepresentiveEdges() );
    EXPECT_TRUE( v.has_value() );
    for ( FaceId f = firstNewFace; f <= sphereBig.topology.lastValidFace(); ++f )
    {
        EXPECT_TRUE( std::abs( dot( sphereBig.dirDblArea( f ).normalized(), Vector3f::minusZ() ) - 1.0f ) < std::numeric_limits<float>::epsilon() );
    }
}

// the plane x=0 passes within float noise of a ring of torus vertices
TEST( MRMesh, fillContours2DAfterTrimThroughVertices )
{
    const Mesh torus = makeTorus( 2.0f, 0.5f, 64, 32 );
    for ( const auto& n : { Vector3f::plusX(), Vector3f::minusX() } )
    {
        Mesh mesh = torus;
        trimWithPlane( mesh, TrimWithPlaneParams{ .plane = Plane3f::fromDirAndPt( n, Vector3f() ) } );
        EXPECT_TRUE( fillContours2D( mesh, mesh.topology.findHoleRepresentiveEdges() ).has_value() );
        EXPECT_TRUE( mesh.topology.findHoleRepresentiveEdges().empty() );
    }
}

// Characterizes fillContours2D on a hole lying in a plane tilted off all axes (so the projection /
// dominant-axis path is exercised). Pins the observable result so the upcoming mesh-space rewrite
// cannot change it blindly: the hole must close watertight, reuse the boundary vertices in place
// (no drift or duplication), and the patch must lie in the cut plane.
TEST( MRMesh, fillContours2DTiltedPlane )
{
    Mesh mesh = makeUVSphere( 1.0f, 32, 32 );
    const Vector3f normal = Vector3f( 1.f, 2.f, 3.f ).normalized();
    trimWithPlane( mesh, TrimWithPlaneParams{ .plane = Plane3f::fromDirAndPt( normal, Vector3f() ) } );
    mesh.pack();

    ASSERT_EQ( mesh.topology.findHoleRepresentiveEdges().size(), size_t( 1 ) );
    const int vertsBefore = mesh.topology.numValidVerts();
    const FaceId firstNewFace = mesh.topology.lastValidFace() + 1;

    const auto res = fillContours2D( mesh, mesh.topology.findHoleRepresentiveEdges() );
    EXPECT_TRUE( res.has_value() );

    // hole closed watertight, with the boundary vertices reused in place (no new / duplicated verts)
    EXPECT_TRUE( mesh.topology.findHoleRepresentiveEdges().empty() );
    EXPECT_EQ( mesh.topology.numValidVerts(), vertsBefore );

    // every patch face lies in the cut plane, oriented toward the removed -normal side (this also rules
    // out degenerate faces, whose normal would not align). Triangle quality is intentionally not pinned:
    // the current fill emits slivers, and the exact triangulation is not a stable invariant to guard.
    for ( FaceId f = firstNewFace; f <= mesh.topology.lastValidFace(); ++f )
        EXPECT_GT( dot( mesh.normal( f ), -normal ), 0.99f );
}

// A pinched hole: an island triangle touches the cavity's outer arc at one vertex, so the hole boundary
// is a single 8-edge loop passing through that vertex twice
TEST( MRMesh, fillContours2DPlanPinchedHole )
{
    VertCoords points;
    points = {
        { 0.f, 0.f, 0.f },                                                     // the pinch vertex
        { 1.2f, -0.4f, 0.f }, { 1.5f, 0.9f, 0.f }, { 0.2f, 1.6f, 0.f }, { -1.1f, 0.9f, 0.f }, // outer arc
        { 0.7f, 0.3f, 0.f }, { 0.1f, 0.75f, 0.f },                             // island touching the pinch
        { 1.9f, -1.4f, 0.f }, { 2.8f, 1.5f, 0.f }, { 0.3f, 2.8f, 0.f },        // outer pentagon
        { -2.6f, 0.6f, 0.f }, { -1.2f, -1.7f, 0.f }
    }; // generic position: no two boundary directions at the pinch are collinear (ties are SoS-fragile)
    const Triangulation t{
        { VertId( 0 ), VertId( 5 ), VertId( 6 ) },   // the island
        { VertId( 0 ), VertId( 4 ), VertId( 10 ) }, { VertId( 0 ), VertId( 10 ), VertId( 11 ) },
        { VertId( 0 ), VertId( 11 ), VertId( 7 ) }, { VertId( 0 ), VertId( 7 ), VertId( 1 ) },
        { VertId( 1 ), VertId( 7 ), VertId( 2 ) }, { VertId( 2 ), VertId( 7 ), VertId( 8 ) },
        { VertId( 2 ), VertId( 8 ), VertId( 3 ) }, { VertId( 3 ), VertId( 8 ), VertId( 9 ) },
        { VertId( 3 ), VertId( 9 ), VertId( 4 ) }, { VertId( 4 ), VertId( 9 ), VertId( 10 ) } };
    Mesh mesh = Mesh::fromTriangles( points, t );
    ASSERT_EQ( mesh.topology.numValidFaces(), 11 );

    // two holes: the outer pentagon outline and the pinched cavity; the cavity is the 8-edge one
    EdgeId holeEdge;
    for ( EdgeId e : mesh.topology.findHoleRepresentiveEdges() )
        if ( trackRightBoundaryLoop( mesh.topology, e ).size() == 8 )
            holeEdge = e;
    ASSERT_TRUE( holeEdge.valid() );
    const EdgeLoop loop = trackRightBoundaryLoop( mesh.topology, holeEdge );
    int pinchVisits = 0;
    for ( EdgeId e : loop )
        if ( mesh.topology.org( e ) == VertId( 0 ) )
            ++pinchVisits;
    ASSERT_EQ( pinchVisits, 2 );

    auto plan = fillContours2DPlan( mesh, holeEdge );
    ASSERT_TRUE( plan.has_value() ) << plan.error();
    EXPECT_EQ( plan->numTris, 6 ); // the pinched 8-gon fills like a disk: n - 2 triangles
    EXPECT_EQ( plan->items.size(), size_t( 5 ) ); // and n - 3 chords
    executeHoleFillPlan( mesh, holeEdge, *plan );
    EXPECT_EQ( mesh.topology.numValidFaces(), 17 );
    EXPECT_EQ( mesh.topology.findHoleRepresentiveEdges().size(), size_t( 1 ) ); // the pentagon outline remains
    auto multiples = findMultipleEdges( mesh.topology );
    EXPECT_TRUE( multiples.has_value() && multiples->empty() );
}

TEST( MRMesh, fillContours2DPlanCacheReuse )
{
    // the plan path is where the cache really retains state between runs (the patch topology, its
    // points, and the input->patch edge maps all survive), so plan several holes through one cache
    // and compare every plan with the same call on a fresh cache
    VertCoords points;
    points = {
        { 0.f, 0.f, 0.f },                                                     // the pinch vertex
        { 1.2f, -0.4f, 0.f }, { 1.5f, 0.9f, 0.f }, { 0.2f, 1.6f, 0.f }, { -1.1f, 0.9f, 0.f }, // outer arc
        { 0.7f, 0.3f, 0.f }, { 0.1f, 0.75f, 0.f },                             // island touching the pinch
        { 1.9f, -1.4f, 0.f }, { 2.8f, 1.5f, 0.f }, { 0.3f, 2.8f, 0.f },        // outer pentagon
        { -2.6f, 0.6f, 0.f }, { -1.2f, -1.7f, 0.f }
    };
    const Triangulation t{
        { VertId( 0 ), VertId( 5 ), VertId( 6 ) },   // the island
        { VertId( 0 ), VertId( 4 ), VertId( 10 ) }, { VertId( 0 ), VertId( 10 ), VertId( 11 ) },
        { VertId( 0 ), VertId( 11 ), VertId( 7 ) }, { VertId( 0 ), VertId( 7 ), VertId( 1 ) },
        { VertId( 1 ), VertId( 7 ), VertId( 2 ) }, { VertId( 2 ), VertId( 7 ), VertId( 8 ) },
        { VertId( 2 ), VertId( 8 ), VertId( 3 ) }, { VertId( 3 ), VertId( 8 ), VertId( 9 ) },
        { VertId( 3 ), VertId( 9 ), VertId( 4 ) }, { VertId( 4 ), VertId( 9 ), VertId( 10 ) } };
    const Mesh mesh = Mesh::fromTriangles( points, t );

    // the pinched 8-edge cavity and the outer pentagon outline
    EdgeId pinched, pentagon;
    for ( EdgeId e : mesh.topology.findHoleRepresentiveEdges() )
    {
        if ( trackRightBoundaryLoop( mesh.topology, e ).size() == 8 )
            pinched = e;
        else
            pentagon = e;
    }
    ASSERT_TRUE( pinched.valid() && pentagon.valid() );

    // the same hole twice in a row, then the other one, then back: every run must see a clean cache
    const std::vector<EdgeId> order{ pinched, pinched, pentagon, pinched, pentagon };
    auto cache = makeFillContours2DPlanCache();
    for ( EdgeId e : order )
    {
        const auto fresh = fillContours2DPlan( mesh, e );
        const auto cached = fillContours2DPlan( mesh, e, cache.get() );
        ASSERT_TRUE( fresh.has_value() ) << fresh.error();
        ASSERT_TRUE( cached.has_value() ) << cached.error();
        EXPECT_EQ( fresh->numTris, cached->numTris );
        ASSERT_EQ( fresh->items.size(), cached->items.size() );
        for ( size_t i = 0; i < fresh->items.size(); ++i )
        {
            EXPECT_EQ( fresh->items[i].edgeCode1, cached->items[i].edgeCode1 );
            EXPECT_EQ( fresh->items[i].edgeCode2, cached->items[i].edgeCode2 );
        }
    }
}

// The classic sandclock: two triangles joined at one shared vertex, whose single pinched 6-edge hole
// loop is filled from the other side. The 2-triangle mirror patch is pinched at that vertex too, so
// stitching it would close each lobe into its own pillow and split the vertex into two disjoint edge
// rings; addPartByMask detects this and fillContours2D must fail cleanly, leaving the mesh unchanged.
// The plan-based fillContours2DPlan bridges such loops disk-like instead (see fillContours2DPlanPinchedHole).
TEST( MRMesh, fillContours2DPinchedHoleValidity )
{
    VertCoords points;
    points = {
        { -1.f,  1.f, 0.f }, {  1.f,  1.f, 0.f },
        {  0.f,  0.f, 0.f }, // the shared middle vertex
        {  1.f, -1.f, 0.f }, { -1.f, -1.f, 0.f } };
    const Triangulation t{
        { VertId( 0 ), VertId( 2 ), VertId( 1 ) },
        { VertId( 2 ), VertId( 4 ), VertId( 3 ) } };
    Mesh mesh = Mesh::fromTriangles( points, t );
    ASSERT_EQ( mesh.topology.numValidVerts(), 5 );
    ASSERT_TRUE( mesh.topology.checkValidity() );
    const auto holes = mesh.topology.findHoleRepresentiveEdges();
    ASSERT_EQ( holes.size(), size_t( 1 ) );
    ASSERT_EQ( trackRightBoundaryLoop( mesh.topology, holes[0] ).size(), size_t( 6 ) );

    const auto res = fillContours2D( mesh, holes );
    EXPECT_FALSE( res.has_value() );

    EXPECT_EQ( mesh.topology.numValidFaces(), 2 );
    EXPECT_EQ( mesh.topology.numValidVerts(), 5 );
    EXPECT_EQ( mesh.topology.findHoleRepresentiveEdges().size(), size_t( 1 ) );
    EXPECT_TRUE( mesh.topology.checkValidity() );
}

// The mesh both tests below fill: two triangular lobes (areas 0.141 and 0.029, generic position)
// joined at one shared vertex, so the hole boundary is a single 6-edge loop passing that vertex
// twice and winding counterclockwise around +Z - the configuration whose sweep frame is the
// identity (x,y) with no axis swap
static Mesh makePinchedTwoLobeMesh()
{
    VertCoords points;
    points = {
        { -0.381682f, -0.002250f, 0.f }, { -0.923765f,  0.363788f, 0.f },
        {  0.057481f,  0.276528f, 0.f }, {  0.626216f,  0.839981f, 0.f },
        { -0.037916f,  0.285011f, 0.f } }; // the pinch vertex, on neither lobe's outer edge
    const Triangulation t{
        { VertId( 3 ), VertId( 2 ), VertId( 4 ) },
        { VertId( 4 ), VertId( 0 ), VertId( 1 ) } };
    return Mesh::fromTriangles( points, t );
}

// total area of the faces starting at `first`, and whether they all face the same way
static void patchAreaAndFolding( const Mesh& mesh, FaceId first, double& area, bool& folded )
{
    Vector3d sumDir;
    double sumAbs = 0;
    for ( FaceId f = first; f <= mesh.topology.lastValidFace(); ++f )
    {
        if ( !mesh.topology.hasFace( f ) )
            continue;
        const Vector3d d( mesh.dirDblArea( f ) );
        sumDir += d;
        sumAbs += d.length();
    }
    area = 0.5 * sumAbs;
    // a patch that covers each region once has |sum of directed areas| == sum of their lengths
    folded = sumAbs > 0 && sumDir.length() < sumAbs * ( 1 - 1e-6 );
}

// A pinched boundary cannot be closed by a per-lobe mirror patch in valid topology (the pinch vertex
// would be split into two disjoint edge rings), so fillContours2D must reject it cleanly, leaving the
// mesh unchanged; the triangulation itself is checked by the test below.
TEST( MRMesh, fillContours2DPinchedBoundary )
{
    Mesh mesh = makePinchedTwoLobeMesh();
    ASSERT_EQ( mesh.topology.numValidFaces(), 2 );
    ASSERT_EQ( mesh.topology.numValidVerts(), 5 ); // the pinch vertex is shared
    const auto holes = mesh.topology.findHoleRepresentiveEdges();
    ASSERT_EQ( holes.size(), size_t( 1 ) );
    ASSERT_EQ( trackRightBoundaryLoop( mesh.topology, holes[0] ).size(), size_t( 6 ) );

    const auto res = fillContours2D( mesh, holes );
    EXPECT_FALSE( res.has_value() );

    EXPECT_EQ( mesh.topology.numValidFaces(), 2 );
    EXPECT_EQ( mesh.topology.findHoleRepresentiveEdges().size(), size_t( 1 ) );
    EXPECT_TRUE( mesh.topology.checkValidity() );
}

// The triangulation itself must mirror the two lobes: 2 triangles, total area equal to the mesh's
// own, all facing the same way - not a folded sheet tiling the whole quadrilateral.
TEST( MRMesh, triangulateDisjointContoursPinchedLoop )
{
    const Mesh mesh = makePinchedTwoLobeMesh();
    const auto holes = mesh.topology.findHoleRepresentiveEdges();
    ASSERT_EQ( holes.size(), size_t( 1 ) );
    EdgeLoops loops{ trackRightBoundaryLoop( mesh.topology, holes[0] ) };

    Vector3d sumCross;
    for ( EdgeId e : loops[0] )
        sumCross += cross( Vector3d( mesh.orgPnt( e ) ), Vector3d( mesh.destPnt( e ) ) );
    EXPECT_GT( sumCross.z, 0. ); // the +Z configuration: identity sweep frame
    const auto patch = PlanarTriangulation::triangulateDisjointContours( mesh, loops, Vector3f( sumCross.normalized() ) );
    ASSERT_TRUE( patch.has_value() );

    double patchArea = 0;
    bool folded = true;
    patchAreaAndFolding( *patch, FaceId( 0 ), patchArea, folded );
    EXPECT_FALSE( folded );
    EXPECT_NEAR( patchArea, mesh.area(), 1e-5 );
    EXPECT_EQ( patch->topology.numValidFaces(), 2 );

    // the edges go around the pinch vertex not as in the mesh, so the same patch cannot be a plan to fill the hole
    WholeEdgeMap patchMap;
    const auto cache = PlanarTriangulation::makeSweepLineCache();
    EXPECT_EQ( PlanarTriangulation::triangulateDisjointContoursTopology( mesh, loops, Vector3f( sumCross.normalized() ), patchMap, *cache ), nullptr );
}

// a closed contour running along the mesh boundary: its cut joins two vertices by parallel edges inside one hole
TEST( MRMesh, cutMeshAlongBoundaryFillsSpikedHoles )
{
    Mesh mesh;
    mesh.points = VertCoords
    {
        { 3.09503722f, -0.014356399f, 0.0114405388f },
        { 3.43319631f, 0.0118827643f, -0.0905694813f },
        { 3.77109528f, 0.0146662584f, -0.181916535f },
        { 4.14991045f, -0.00040723558f, -0.251846105f },
        { 4.48197079f, 0.0070256046f, -0.292125165f },
        { 3.11746669f, 0.330836475f, 0.0107670771f },
        { 3.44530392f, 0.333118767f, -0.0852379948f },
        { 3.78175545f, 0.361288875f, -0.171207786f },
        { 4.15785265f, 0.365903229f, -0.23702085f },
        { 4.50241852f, 0.327096164f, -0.274928868f },
        { 4.82123899f, 0.34175998f, -0.280468822f },
        { 3.10280824f, 0.675323844f, 0.00882598013f },
        { 3.46457219f, 0.676809847f, -0.0698712245f },
        { 3.81299829f, 0.670834064f, -0.140342325f },
        { 4.14980745f, 0.703446329f, -0.194290563f },
        { 4.49644375f, 0.686310351f, -0.225364491f },
    };
    Triangulation t =
    {
        { 0_v, 1_v, 6_v },
        { 0_v, 6_v, 5_v },
        { 1_v, 2_v, 6_v },
        { 2_v, 7_v, 6_v },
        { 2_v, 3_v, 8_v },
        { 2_v, 8_v, 7_v },
        { 3_v, 4_v, 8_v },
        { 4_v, 9_v, 8_v },
        { 4_v, 10_v, 9_v },
        { 5_v, 6_v, 11_v },
        { 6_v, 12_v, 11_v },
        { 6_v, 7_v, 13_v },
        { 6_v, 13_v, 12_v },
        { 7_v, 8_v, 13_v },
        { 8_v, 14_v, 13_v },
        { 8_v, 9_v, 15_v },
        { 8_v, 15_v, 14_v },
        { 9_v, 10_v, 15_v },
    };
    mesh.topology = MeshBuilder::fromTriangles( t );

    std::vector<MeshTriPoint> mtps;
    for ( auto p : {
        Vector3f( 3.53456426f, 0.0177574754f, -0.117838085f ),
        Vector3f( 3.58754992f, 0.0137253897f, -0.13228184f ),
        Vector3f( 3.79290915f, 0.0137982592f, -0.185943395f ),
        Vector3f( 3.71790814f, 0.0142281214f, -0.167538032f ),
        Vector3f( 3.74352932f, 0.0159207396f, -0.174424738f ),
        Vector3f( 3.76883101f, 0.0146476077f, -0.181304455f ),
        Vector3f( 3.79533172f, 0.0137018608f, -0.186390594f ),
        Vector3f( 4.15900469f, 0.154283509f, -0.246287376f ),
    } )
        mtps.push_back( mesh.projectPoint( p ).mtp( mesh.topology ) );
    mtps.push_back( mtps.front() );
    auto contour = surfaceLineToMeshContour( mesh, mtps );
    ASSERT_TRUE( contour.has_value() );

    // the default cut stops at the bad face and leaves the holes open; fillContours2D must reject or fill each, not crash
    auto unfilled = mesh;
    cutMesh( unfilled, { *contour } );
    for ( EdgeId e : unfilled.topology.findHoleRepresentiveEdges() )
    {
        auto filled = unfilled;
        if ( fillContours2D( filled, { e } ) )
        {
            EXPECT_TRUE( filled.topology.checkValidity() );
        }
    }

    cutMesh( mesh, { *contour }, { .forceFillMode = CutMeshParameters::ForceFill::All } );
    EXPECT_TRUE( mesh.topology.checkValidity() );
    EXPECT_EQ( mesh.topology.findNumHoles(), 1 );
}

// the cut contours cross each other: the filled part is valid, has no multiple edges and no holes but the given number,
// and for two closed meshes put together, the volume of the two parts filled one by one
TEST( MRMesh, divideMeshWithPlaneCrossingContours )
{
    auto divide = [] ( const Mesh& mesh, const Plane3f& plane, const DivideMeshWithPlaneParams& params )
    {
        ObjectMeshData data;
        data.mesh = std::make_shared<Mesh>( mesh );
        divideMeshWithPlane( data, plane, params );
        return data.mesh;
    };
    auto filled = [&] ( const Mesh& mesh, const Plane3f& plane, int numHoles = 0, bool subdivideFilling = false )
    {
        std::vector<std::string> errors;
        const auto res = divide( mesh, plane, { .subdivideFilling = subdivideFilling, .errors = &errors, .fillCrossingContours = true } );
        EXPECT_TRUE( errors.empty() );
        EXPECT_TRUE( res->topology.checkValidity() );
        EXPECT_FALSE( hasMultipleEdges( res->topology ) );
        EXPECT_EQ( res->topology.findNumHoles(), numHoles );
        return res->volume();
    };
    const auto plane = Plane3f::fromDirAndPt( Vector3f::plusZ(), Vector3f( 0, 0, 0.05f ) );
    auto check = [&] ( const Mesh& a, const Mesh& b )
    {
        Mesh ab = a;
        ab.addMesh( b );
        // the part on either side (for the cubes, a moved chord lands along an edge on one side and is dropped)
        for ( const auto& p : { plane, -plane } )
            EXPECT_NEAR( filled( ab, p ), filled( a, p ) + filled( b, p ), 1e-5 );
        filled( ab, -plane, 0, true ); // the fill subdivided too
        // without the flag, the error of the planar fill
        std::vector<std::string> errors;
        divide( ab, plane, { .errors = &errors } );
        EXPECT_EQ( errors.size(), 1 );
    };

    // the second cube is turned around z by the rotation with cosine 0.8 and sine 0.6, written out to be the same on every platform
    Mesh cube = makeCube();
    cube.transform( AffineXf3f( Matrix3f( { 0.8f, -0.6f, 0 }, { 0.6f, 0.8f, 0 }, { 0, 0, 1 } ), Vector3f( 0.55f, 0.3f, 0.13f ) ) );
    check( makeCube(), cube );
    // the normal decides where the chords go: around the outer normal of the cut on the positive side (-plane.n) they split it,
    // around the reversed one no region has a positive winding number and none are added
    Mesh cubes = makeCube();
    cubes.addMesh( cube );
    const auto cut = divide( cubes, plane, { .fillCut = false } );
    auto numChordEdges = [&] ( const Vector3f& normal )
    {
        Mesh m = *cut;
        EdgeLoops loops;
        for ( EdgeId e : m.topology.findHoleRepresentiveEdges() )
            loops.push_back( trackRightBoundaryLoop( m.topology, e ) );
        const int numEdges = int( m.topology.edgeSize() );
        PlanarTriangulation::addMonotoneChordsWithCrossings( m, loops, normal );
        return int( m.topology.edgeSize() ) - numEdges;
    };
    EXPECT_GT( numChordEdges( -plane.n ), 0 );
    EXPECT_EQ( numChordEdges( plane.n ), 0 );

    // a hollow sphere with the inner wall poking out: the inner contour is an island crossing the outer one
    Mesh inner = makeUVSphere( 0.7f, 16, 16 );
    inner.topology.flipOrientation();
    inner.transform( AffineXf3f::translation( Vector3f( 0.5f, 0.1f, 0 ) ) );
    check( makeUVSphere( 1.0f, 32, 32 ), inner );

    // a closed inner shell of the same orientation (the inner disc has winding number 2): no chords fit, and every contour is filled alone
    check( makeUVSphere( 1.0f, 16, 16 ), makeUVSphere( 0.5f, 8, 8 ) );

    // a prism over the polygon (0,0), (3,1), (3,0), (0,2), which crosses itself: one contour crossing itself
    const VertCoords pts{ { 0, 0, 0 }, { 3, 1, 0 }, { 3, 0, 0 }, { 0, 2, 0 }, { 0, 0, 1 }, { 3, 1, 1 }, { 3, 0, 1 }, { 0, 2, 1 } };
    const Triangulation t
    {
        { 0_v, 1_v, 5_v }, { 0_v, 5_v, 4_v }, { 1_v, 2_v, 6_v }, { 1_v, 6_v, 5_v },
        { 2_v, 3_v, 7_v }, { 2_v, 7_v, 6_v }, { 3_v, 0_v, 4_v }, { 3_v, 4_v, 7_v },
        { 0_v, 2_v, 1_v }, { 0_v, 3_v, 2_v }, { 4_v, 5_v, 6_v }, { 4_v, 6_v, 7_v },
    };
    const auto tilted = Plane3f::fromDirAndPt( Vector3f( 0.1f, 0.05f, 1 ).normalized(), Vector3f( 0, 0, 0.5f ) );
    Mesh prism = Mesh::fromTriangles( pts, t );
    for ( const auto& p : { tilted, -tilted } )
        filled( prism, p );
    // the prism inside out, whose inverted lobe (of area 2, the other one 0.5) is the larger one, is filled as well
    prism.topology.flipOrientation();
    for ( const auto& p : { tilted, -tilted } )
        filled( prism, p );

    // two hemispheres open at the rims, cut through both rims: a bridge edge closes each contour, and the rims stay two holes
    Mesh hemi = makeUVSphere( 1.0f, 16, 16 );
    trimWithPlane( hemi, TrimWithPlaneParams{ .plane = Plane3f::fromDirAndPt( Vector3f::plusZ(), Vector3f() ) } );
    Mesh hemis = hemi;
    hemi.transform( AffineXf3f::translation( Vector3f( 0, 0.5f, -0.2f ) ) );
    hemis.addMesh( hemi );
    const auto vertical = Plane3f::fromDirAndPt( Vector3f( 1, 0.05f, 0.03f ).normalized(), Vector3f() );
    for ( const auto& p : { vertical, -vertical } )
        filled( hemis, p, 2 );
}

}
