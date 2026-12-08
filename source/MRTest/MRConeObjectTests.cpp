#include <MRMesh/MRConeObject.h>
#include <MRMesh/MRMatrix3.h>
#include <MRMesh/MRAffineXf3.h>
#include <MRMesh/MRVector3.h>
#include <MRMesh/MRConeApproximator.h>
#include <MRMesh/MRCone3.h>
#include <MRMesh/MRConstants.h>
#include <gtest/gtest.h>
#include <cfloat>
#include <random>

namespace MR
{

namespace
{
constexpr float cBaseHeight = 1.0f;

float getNormalizedRadiusByAngle( float angle )
{
    return cBaseHeight * std::tan( angle );
}

}

TEST( MRMesh, ConeApproximation )
{
    float coneHeight = 10.0f;
    float startAngle = 0.0f;
    float archSize = PI_F / 1.5f;
    int  resolution = 100;
    float coneAngle = 12.0 * PI_F / 180.0; // 12 degree
    float noiseMaxV = 1e-3f;
    auto radius = getNormalizedRadiusByAngle( coneAngle );

    Vector3f coneApex{ 1,2,3 };
    Vector3f direction = ( Vector3f{ 3,2,1 } ).normalized();

    AffineXf3f testXf;
    testXf = AffineXf3f::translation( coneApex );
    testXf.A = Matrix3f::rotation( Vector3f::plusZ(), direction ) * Matrix3f::scale( { radius * coneHeight, radius * coneHeight, coneHeight } );

    // the points below are on the cone with this angle, because their radii are multiplied by cos( coneAngle )
    const float pointsAngle = std::atan( std::sin( coneAngle ) );

    std::vector<Vector3f> points;

    float angleStep = archSize / resolution;
    float zStep = 1.0f / resolution;
    for ( int i = 0; i < resolution; ++i )
    {
        float angle = startAngle + i * angleStep;
        float z = i * zStep;
        float radius1 = cos( coneAngle ) * z;
        float radius2 = cos( coneAngle ) * ( 1.0f - z );
        float noise = sin( z ) * noiseMaxV;   // use noise = 0 in case of test falling for more obviouse results.
        points.emplace_back( testXf( Vector3f{ cosf( angle ) * radius1 + noise , sinf( angle ) * radius1 - noise , z + noise } ) );
        points.emplace_back( testXf( Vector3f{ cosf( angle ) * radius2 - noise , sinf( angle ) * radius2 + noise ,  1.0f - z - noise } ) );
    }

    //////////////////
    // General test //
    //////////////////

    Cone3<float> resultCone;
    auto fit = Cone3Approximation<float>();

    Cone3ApproximationParams approxiamtorParams;
    approxiamtorParams.coneFitterType = ConeFitterType::ApproximationPCM;

    [[maybe_unused]] auto error = fit.solve( points, resultCone, approxiamtorParams );

    //for debug in case of test fail.
    //std::cout << "Cone apex: " << resultCone.center() << " direction:" << resultCone.direction() << " heigh:"
    //  << resultCone.height << " angle:" << resultCone.angle * 180.0f / PI_F << " (degree)" << " error:" << error << std::endl;

    EXPECT_NEAR( resultCone.angle, pointsAngle, 2e-3f );
    EXPECT_NEAR( resultCone.height, coneHeight, 0.02f );
    EXPECT_LE( ( resultCone.apex() - coneApex ).length(), 0.02f );
    EXPECT_GT( dot( direction, resultCone.direction() ), 0.99999f );

    //////////////////////////
    //    Hemisphere test   //
    //////////////////////////

    approxiamtorParams.coneFitterType = ConeFitterType::HemisphereSearchFit;

    error = fit.solve( points, resultCone, approxiamtorParams );

    //for debug in case of test fail.
    //std::cout << "Cone apex (Hem): " << resultCone.center() << " direction:" << resultCone.direction() << " heigh:"
    // << resultCone.height << " angle:" << resultCone.angle * 180.0f / PI_F << " (degree)" << " error:" << error << std::endl;

    EXPECT_NEAR( resultCone.angle, pointsAngle, 2e-3f );
    EXPECT_NEAR( resultCone.height, coneHeight, 0.02f );
    EXPECT_LE( ( resultCone.apex() - coneApex ).length(), 0.02f );
    EXPECT_GT( dot( direction, resultCone.direction() ), 0.99999f );

    //////////////////////////
    // Use cone params test //
    //////////////////////////

    Cone3<float> noicedCone;
    Vector3f noiceVector = { 0.3234f , -0.2341f, 0.1234f };
    noicedCone.direction() = ( direction + noiceVector ).normalized();
    const Vector3f noicedCone2Dir = noicedCone.direction();
    approxiamtorParams.coneFitterType = ConeFitterType::SpecificAxisFit;
    error = fit.solve( points, noicedCone, approxiamtorParams );

    //for debug in case of test fail.
    //std::cout << "Noiced cone apex: " << noicedCone.center() << " direction:" << noicedCone.direction() << " heigh:"
    //  << noicedCone.height << " angle:" << noicedCone.angle * 180.0f / PI_F << " (degree)" << " error:" << error << std::endl;

    EXPECT_NEAR( noicedCone.angle, pointsAngle, 2e-3f );
    EXPECT_NEAR( noicedCone.height, coneHeight, 0.02f );
    EXPECT_LE( ( noicedCone.apex() - coneApex ).length(), 0.02f );
    EXPECT_GT( dot( direction, noicedCone.direction() ), 0.99999f );

    // only the axis of the given cone is used: another apex, angle and height give the same result
    Cone3<float> otherCone( Line3f( Vector3f( 100, -50, 20 ), noicedCone2Dir ), 1.2f, 77 );
    error = fit.solve( points, otherCone, approxiamtorParams );
    EXPECT_EQ( otherCone.apex(), noicedCone.apex() );
    EXPECT_EQ( otherCone.direction(), noicedCone.direction() );
    EXPECT_EQ( otherCone.angle, noicedCone.angle );
    EXPECT_EQ( otherCone.height, noicedCone.height );
}

// the points of cylinders with axes in various directions and of various proportions: the fitted cone in float stays near them,
// since its apex is not placed so far that the rounding of the apex and of the direction moves it away, nor so near that the cone
// deviates from the cylinder more, both about sqrt( halfLength * radius * FLT_EPSILON ) (see refineCone)
TEST( MRMesh, ConeApproximationOnCylinder )
{
    std::mt19937 gen( 0 );
    // in [-1, 1] straight from mt19937, the same on all platforms, unlike std::uniform_real_distribution;
    // the braces call it in the order of the coordinates
    auto coord = [&] { return double( gen() ) / std::mt19937::max() * 2 - 1; };
    struct Shape
    {
        double radius, length;
    };
    // as long as wide, a short band of a wide cylinder, a long thin cylinder
    for ( const Shape& shape : { Shape{ 1, 1.8 }, Shape{ 100, 2 }, Shape{ 1, 100 } } )
    {
        const double tol = 5 * std::sqrt( shape.length / 2 * shape.radius * FLT_EPSILON );
        for ( int k = 0; k < 3; ++k )
        {
            const Vector3d a = Vector3d{ coord(), coord(), coord() }.normalized();
            const Vector3d c{ 5 * coord(), 5 * coord(), 5 * coord() };
            const auto [u, v] = a.perpendicular();
            std::vector<Vector3f> pts;
            for ( int i = 0; i < 20; ++i )
                for ( int j = 0; j < 10; ++j )
                    pts.emplace_back( c + shape.radius * ( std::cos( 0.3 * i ) * u + std::sin( 0.3 * i ) * v ) + ( j / 9.0 - 0.5 ) * shape.length * a );
            Cone3f cone;
            Cone3Approximation<float>().solve( pts, cone, { .coneFitterType = ConeFitterType::HemisphereSearchFit } );
            const Vector3d apex( cone.apex() ), dir = Vector3d( cone.direction() ).normalized();
            double maxDist = 0;
            for ( const auto& p : pts )
            {
                const Vector3d d = Vector3d( p ) - apex;
                const double h = dot( d, dir );
                maxDist = std::max( maxDist, std::abs( ( d - h * dir ).length() * std::cos( double( cone.angle ) ) - h * std::sin( double( cone.angle ) ) ) );
            }
            EXPECT_LT( maxDist, tol ) << "radius " << shape.radius << " length " << shape.length;
            // refineCone got FLT_EPSILON: the apex is about at its limit (1.2 of it on the wide band) from the center of the points
            EXPECT_LT( ( apex - c ).length(), 1.5 * std::sqrt( shape.length / 2 * shape.radius / FLT_EPSILON ) ) << "radius " << shape.radius << " length " << shape.length;
        }
    }
}

} //namespace MR
