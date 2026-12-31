#include <MRMesh/MRClosedMeshAnalysis.h>
#include <MRMesh/MRAffineXf3.h>
#include <MRMesh/MRBox.h>
#include <MRMesh/MRCube.h>
#include <MRMesh/MRCylinder.h>
#include <MRMesh/MRMatrix3.h>
#include <MRMesh/MRMesh.h>
#include <MRMesh/MRMeshCollide.h>
#include <gtest/gtest.h>
#include <cmath>
#include <random>

namespace MR
{

namespace
{

Mesh box( const Vector3f& size, const Vector3f& center )
{
    return makeCube( size, center - 0.5f * size );
}

Mesh rod( float length, const Vector3f& base )
{
    auto res = makeCylinder( 1, length, 64 );
    res.transform( AffineXf3f::translation( base ) );
    return res;
}

Mesh insideOut( Mesh mesh )
{
    mesh.topology.flipOrientation();
    return mesh;
}

Mesh unite( const std::vector<Mesh>& parts )
{
    Mesh res;
    for ( const auto& p : parts )
        res.addMesh( p );
    return res;
}

} // anonymous namespace

// the results must not depend on rounding errors, so on the orientation and location of the mesh
TEST( MRMesh, ComponentPlacement )
{
    struct Properties
    {
        bool hidden = false; // or crossing
        bool insideOut = false;
        int numFlipped = 0; // the number of triangles in inside-out components
        bool negative = false;
    };
    const auto check = [] ( const char* name, const std::vector<Mesh>& parts, const Properties& expected )
    {
        SCOPED_TRACE( name );
        const Mesh mesh = unite( parts );
        std::mt19937 gen( 7 );
        // unlike std::uniform_real_distribution, it gives the same numbers on all platforms
        const auto rnd = [&gen] { return 2 * float( double( gen() ) / double( gen.max() ) ) - 1; };
        for ( int i = 0; i < 20; ++i )
        {
            SCOPED_TRACE( i );
            const float x = rnd(), y = rnd();
            const Vector3f axis( x, y, 2 );
            const float angle = 3 * rnd();
            const float dist = i < 10 ? 0.0f : 100.0f;
            Mesh m = mesh;
            m.transform( AffineXf3f( Matrix3f::rotation( axis, angle ), dist * axis.normalized() ) );

            const auto partInfo = getClosedPartInfo( m );
            EXPECT_EQ( partInfo.numComponents, int( parts.size() ) );
            EXPECT_EQ( partInfo.anyNegativeVolume, expected.negative );

            const auto colliding = findSelfCollidingTriangles( m, nullptr, {}, nullptr, true );
            ASSERT_TRUE( colliding.has_value() );
            for ( auto selfCollisions : { SelfCollisions::Possible, SelfCollisions::Absent } )
            {
                if ( *colliding && selfCollisions == SelfCollisions::Absent )
                    continue;
                SCOPED_TRACE( int( selfCollisions ) );
                const auto res = findComponentPlacement( m, selfCollisions );
                ASSERT_TRUE( res.has_value() );
                EXPECT_EQ( res->hidden || res->crossing, expected.hidden );
                EXPECT_EQ( res->insideOut, expected.insideOut );
                EXPECT_EQ( int( res->insideOutComponents.count() ), expected.numFlipped );
            }
        }
    };

    const Vector3f o;
    const auto cube = box( { 1, 1, 1 }, o ), plate = box( { 3, 3, 1 }, o ), bar = box( { 3, 1, 1 }, o ), block = box( { 40, 40, 40 }, o );
    check( "cube", { cube }, {} );
    check( "inside-out", { insideOut( cube ) }, { .insideOut = true, .numFlipped = 12, .negative = true } );
    check( "separate, one inside-out", { cube, insideOut( box( { 1, 1, 1 }, { 3, 0, 0 } ) ) }, { .insideOut = true, .numFlipped = 12, .negative = true } );
    check( "cavity", { plate, insideOut( box( { 0.5f, 0.5f, 0.5f }, o ) ) }, { .negative = true } );
    check( "cavity touches top", { plate, insideOut( box( { 1, 1, 0.5f }, { 0, 0, 0.25f } ) ) }, { .negative = true } );
    check( "solid in solid", { plate, box( { 0.5f, 0.5f, 0.5f }, o ) }, { .hidden = true } );

    check( "touching cubes", { cube, box( { 1, 1, 1 }, { 0, 0, 1 } ) }, {} );
    check( "cube on plate", { plate, box( { 1, 1, 1 }, { 0, 0, 1 } ) }, {} );
    check( "crossed bars", { bar, box( { 1, 3, 1 }, { 0, 0, 1 } ) }, {} );
    check( "cylinder on plate", { plate, rod( 1, { 0.1f, 0, 0.5f } ) }, {} );

    for ( float depth : { 0.3f, 0.002f } )
    {
        check( "cube in plate", { plate, box( { 1, 1, 1 }, { 0, 0, 1 - depth } ) }, { .hidden = true } );
        check( "overlapping bars", { bar, box( { 1, 3, 1 }, { 0, 0, 1 - depth } ) }, { .hidden = true } );
        check( "overlapping corners", { cube, box( { 1, 1, 1 }, Vector3f::diagonal( 1 - depth ) ) }, { .hidden = true } );
    }

    // long narrow triangles
    check( "rod beside block", { block, rod( 1000, { 30, 0, 0 } ) }, {} );
    check( "rod beside hollow block", { block, insideOut( box( { 20, 20, 20 }, o ) ), rod( 1000, { 30, 0, 0 } ) }, { .negative = true } );
    check( "rod through block", { block, rod( 1000, { 3, 2, -500 } ) }, { .hidden = true } );
    check( "rod in block", { box( { 40, 40, 1100 }, o ), rod( 1000, { 3, 2, -500 } ) }, { .hidden = true } );

    // rounding errors are larger far from narrow triangles
    const auto turned = [] ( const Vector3f& axis, const Mesh& mesh, const Vector3f& shift )
    {
        Mesh res = mesh;
        res.transform( AffineXf3f( Matrix3f::rotation( axis, PI2_F ), shift ) );
        return res;
    };
    const auto facetDist = std::cos( PI_F / 32 );
    auto cylinder = makeCylinder( 1, 20, 32 );
    cylinder.transform( AffineXf3f( Matrix3f::rotation( Vector3f::plusZ(), PI_F / 32 ), Vector3f( 0, 0, -10 ) ) ); // the facets are perpendicular to the axes
    const auto lying = turned( Vector3f::plusY(), cylinder, o );
    for ( float depth : { 0.0f, 0.1f } )
    {
        const Properties expected{ .hidden = depth > 0 };
        check( "narrow bars", { box( { 100, 0.5f, 0.5f }, o ), box( { 0.5f, 100, 0.5f }, { 0, 0, 0.5f - depth } ) }, expected );
        check( "crossed cylinders", { lying, turned( Vector3f::plusX(), cylinder, { 0, 0, 2 * facetDist - depth } ) }, expected );
        check( "cylinder lies on plate", { box( { 10, 10, 1 }, o ), turned( Vector3f::plusY(), cylinder, { 0, 0, 0.5f + facetDist - depth } ) }, expected );
    }

    // components completely in contact with the others
    check( "cube and its inside-out copy", { cube, insideOut( cube ) }, { .numFlipped = 12, .negative = true } );
    std::vector<Mesh> grid;
    for ( int i = 0; i < 27; ++i )
    {
        auto c = box( { 1, 1, 1 }, { float( i % 3 ), float( i / 3 % 3 ), float( i / 9 ) } );
        grid.push_back( i == 13 ? insideOut( std::move( c ) ) : std::move( c ) );
    }
    check( "3x3x3 cubes", grid, { .numFlipped = 12, .negative = true } );

    // in contact with two solids at once, an inside-out component has the triangles looking correct
    check( "inside-out on overlapping boxes", { box( { 2, 2, 2 }, { 1, 1, 1 } ), box( { 2, 2, 2 }, { 2, 1.5f, 1 } ), insideOut( box( { 0.8f, 1.1f, 1 }, { 1.5f, 1.25f, 2.5f } ) ) },
        { .hidden = true, .insideOut = true, .numFlipped = 12, .negative = true } );

    check( "inside-out plate between overlapping boxes", { box( { 2, 2, 1 }, { 1, 1, 0.5f } ), box( { 2.1f, 1.9f, 0.8f }, { 1.35f, 1.35f, 0.6f } ),
        box( { 2, 2, 0.9f }, { 1, 1, 1.55f } ), box( { 2.1f, 1.9f, 0.7f }, { 1.35f, 1.35f, 1.45f } ), insideOut( box( { 1.1f, 1.1f, 0.1f }, { 1.15f, 1.15f, 1.05f } ) ) },
        { .hidden = true, .insideOut = true, .numFlipped = 12, .negative = true } );

    // flat components can have small volume of any sign
    check( "cavity and flat box", { cube, insideOut( box( { 0.5f, 0.5f, 0.5f }, o ) ), insideOut( box( { 100, 100, 0.0005f }, { 0, 0, 5 } ) ) }, { .negative = true } );

    // crossing exactly along the edges of triangles
    check( "cut cube", { box( { 3, 3, 3 }, o ), insideOut( box( { 3, 3, 6 }, { 0, 0, 2.5f } ) ) }, { .hidden = true, .insideOut = true, .negative = true } );

    // a solid and an inside-out component crossing each other cannot be distinguished from a channel
    check( "crossing inside-out", { bar, insideOut( box( { 1, 3, 0.5f }, o ) ) }, { .hidden = true, .insideOut = true, .negative = true } );
}

// very far from the origin the walls are thinner than the tolerance
TEST( MRMesh, ComponentPlacementFarFromOrigin )
{
    const Vector3f center( 2e5f, 0, 0 );
    const auto mesh = unite( { box( { 20, 20, 10 }, center ), insideOut( box( { 19.5f, 19.5f, 9.5f }, center ) ) } );
    const auto res = findComponentPlacement( mesh, SelfCollisions::Absent );
    ASSERT_TRUE( res.has_value() );
    EXPECT_TRUE( res->insideOutComponents.none() );
}

} // namespace MR
