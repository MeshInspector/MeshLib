#include "MRSvg.h"
#ifndef MRIOEXTRAS_NO_XML

#include "MRMesh/MRAtan2.h"
#include "MRMesh/MRBezier.h"
#include "MRMesh/MRBitCast.h"
#include "MRMesh/MRBox.h"
#include "MRMesh/MRContour.h"
#include "MRMesh/MRFinally.h"
#include "MRMesh/MRIOFormatsRegistry.h"
#include "MRMesh/MRIOParsing.h"
#include "MRMesh/MRIsNaN.h"
#include "MRMesh/MRMatrix2.h"
#include "MRMesh/MRphmap.h"
#include "MRMesh/MRString.h"
#include "MRMesh/MRStringConvert.h"

#include <boost/fusion/include/adapt_struct.hpp>
#include <boost/spirit/home/x3.hpp>

#ifndef MRIOEXTRAS_NO_FREETYPE
#include <ft2build.h>
#include FT_FREETYPE_H
#include FT_OUTLINE_H
#include FT_STROKER_H
#endif

#include <tinyxml2.h>

#include <array>
#include <bit>
#include <cfloat>
#include <charconv>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <span>

#include <variant>

// required for parsing lists of points
BOOST_FUSION_ADAPT_STRUCT( MR::Vector2f, x, y )

namespace MR::LinesLoad
{

namespace
{

using namespace tinyxml2;

struct EllipseParams
{
    float cx = 0.f;
    float cy = 0.f;
    float rx = 1.f;
    float ry = 1.f;
    float a0 = 0.f;
    float a1 = 2.f * PI_F;
    // the maximal distance from the ellipse to its segments; 0 gives 32 segments
    float tolerance = 0.f;
};

// the number of segments of a curve: n for the tolerance but at least minimum, which is below 32; 32 without tolerance or for n of 32 or more or NaN
int numSegments( float tolerance, float n, float minimum )
{
    return tolerance > 0.f && n < 32.f ? std::max( 1, int( std::ceil( std::max( n, minimum ) ) ) ) : 32;
}

Contour2f getEllipsePoints( const EllipseParams& params = {} )
{
    Contour2f results;
    // the angle of a segment whose sagitta is the tolerance; at least 16 segments per turn keep the area of small ellipses
    const auto sweep = std::abs( params.a1 - params.a0 );
    const auto resolution = numSegments( params.tolerance,
        sweep / ( 2.f * std::acos( std::max( -1.f, 1.f - params.tolerance / std::max( params.rx, params.ry ) ) ) ), 16.f * sweep / ( 2.f * PI_F ) );
    for ( auto i = 0; i <= resolution; ++i )
    {
        const auto a = params.a0 + ( params.a1 - params.a0 ) * (float)i / (float)resolution;
        const auto x = std::cos( a ), y = std::sin( a );
        results.push_back( {
            x * params.rx + params.cx,
            y * params.ry + params.cy,
        } );
    }
    return results;
}

namespace Path
{

struct MoveTo
{
    bool relative = false;
    Vector2f to;
};

struct ClosePath
{
    // this flag has no effect for ClosePath but allows to set it uniformly for other commands
    bool relative = false;
};

struct LineTo
{
    bool relative = false;
    enum Kind
    {
        Tangent,
        Horizontal,
        Vertical,
    } kind = Tangent;
    Vector2f to;
};

struct CubicBezier
{
    bool relative = false;
    bool shorthand = false;
    std::array<Vector2f, 2> controlPoints;
    Vector2f end;
};

std::vector<Vector2f> getPoints( Vector2f start, Vector2f& smoothControlPoint, const CubicBezier& cmd, float tolerance )
{
    const auto shift = cmd.relative ? start : Vector2f{};

    CubicBezierCurve2f curve;
    curve.p[0] = start;
    curve.p[1] = cmd.shorthand ? smoothControlPoint : cmd.controlPoints[0] + shift;
    curve.p[2] = cmd.controlPoints[1] + shift;
    curve.p[3] = cmd.end + shift;

    smoothControlPoint = curve.p[3] + ( curve.p[3] - curve.p[2] );

    std::vector<Vector2f> results;
    // Wang's formula; at least 4 segments keep the area of small curves
    const auto m = std::max( ( curve.p[0] - 2.f * curve.p[1] + curve.p[2] ).length(), ( curve.p[1] - 2.f * curve.p[2] + curve.p[3] ).length() );
    const auto resolution = numSegments( tolerance, std::sqrt( 0.75f * m / tolerance ), 4.f );
    for ( auto i = 1; i <= resolution; ++i )
    {
        const auto t = (float)i / (float)resolution;
        results.emplace_back( curve.getPoint( t ) );
    }
    return results;
}

struct QuadraticBezier
{
    bool relative = false;
    bool shorthand = false;
    Vector2f controlPoint;
    Vector2f end;
};

std::vector<Vector2f> getPoints( Vector2f start, Vector2f& smoothControlPoint, const QuadraticBezier& cmd, float tolerance )
{
    const auto shift = cmd.relative ? start : Vector2f{};

    std::array<Vector2f, 3> p;
    p[0] = start;
    p[1] = cmd.shorthand ? smoothControlPoint : cmd.controlPoint + shift;
    p[2] = cmd.end + shift;

    smoothControlPoint = p[2] + ( p[2] - p[1] );

    std::vector<Vector2f> results;
    const auto resolution = numSegments( tolerance, std::sqrt( 0.25f * ( p[0] - 2.f * p[1] + p[2] ).length() / tolerance ), 4.f );
    for ( auto i = 1; i <= resolution; ++i )
    {
        const auto t = (float)i / (float)resolution;
        const auto q0 = lerp( p[0], p[1], t );
        const auto q1 = lerp( p[1], p[2], t );
        const auto r = lerp( q0, q1, t );
        results.emplace_back( r );
    }
    return results;
}

struct EllipticalArc
{
    bool relative = false;
    Vector2f radii;
    float xAxisRot = 0.f;
    bool largeArc = false;
    bool sweep = false;
    Vector2f end;
};

std::vector<Vector2f> getPoints( Vector2f start, const EllipticalArc& cmd, float tolerance )
{
    const auto shift = cmd.relative ? start : Vector2f{};

    const auto p1 = start;
    const auto p2 = cmd.end + shift;
    const auto phi = cmd.xAxisRot * PI_F / 180.f;

    const auto rot = Matrix2f::rotation( phi );
    const auto p0_ = rot.transposed() * ( p1 - p2 ) / 2.f;

    // https://www.w3.org/TR/SVG/implnote.html#ArcCorrectionOutOfRangeRadii
    auto r = cmd.radii;
    // an arc with identical endpoints is omitted, and an arc with a zero radius is a straight line
    if ( p1 == p2 )
        return {};
    if ( r.x == 0.f || r.y == 0.f )
        return { p2 };
    if ( r.x < 0.f )
        r.x *= -1.f;
    if ( r.y < 0.f )
        r.y *= -1.f;
    const auto lam = div( p0_, r ).lengthSq();
    // not std::sqrt( lam ): lam overflows for tiny radii, e.g. 1e-20
    if ( lam > 1.f )
        r = r * std::hypot( p0_.x / r.x, p0_.y / r.y );

    // https://www.w3.org/TR/SVG/implnote.html#ArcConversionEndpointToCenter
    const auto rp_ = Vector2f { r.x * p0_.y, r.y * p0_.x };
    // slightly negative from rounding errors if the radius is half of the chord; NaN goes first, so std::max keeps it for the check below
    const auto k1Sq = std::max( sqr( r.x * r.y ) / rp_.lengthSq() - 1, 0.f );
    const auto k1 = std::sqrt( k1Sq ) * ( cmd.largeArc != cmd.sweep ? +1.f : -1.f );
    // the endpoints are too close for float, e.g. 1e-20 apart, or the radii are huge, e.g. 1e20 (inf / inf); non-finite radii or rotation give NaN, which the rasterizer rejects
    if ( !std::isfinite( k1 ) )
        return { cmd.radii.isFinite() && std::isfinite( cmd.xAxisRot ) ? p2 : Vector2f::diagonal( cQuietNan ) };
    const auto c_ = k1 * Vector2f { rp_.x / r.y, -rp_.y / r.x };
    const auto c = rot * c_ + ( p1 + p2 ) / 2.f;
    // a small arc is its chord if it deviates from it (by at most max radius * lam) less than its points are rounded, e.g. with a radius 1e8 times the chord
    if ( !cmd.largeArc && std::max( r.x, r.y ) * lam < std::numeric_limits<float>::epsilon() * ( c.length() + std::max( r.x, r.y ) ) )
        return { p2 };

    const auto u = div( +p0_ - c_, r );
    const auto v = div( -p0_ - c_, r );
    const auto th1 = MR::atan2( u.y, u.x );
    // the flags that chose the center give the size and direction of the arc, so only the unsigned angle is computed:
    // two atan2 calls, or the sign of a tiny cross product, may make a very flat arc a full circle
    auto dth = angle( u, v );
    if ( cmd.largeArc )
        dth = 2.f * PI_F - dth;
    if ( !cmd.sweep )
        dth = -dth;

    auto results = getEllipsePoints( {
        .cx = c.x,
        .cy = c.y,
        .rx = r.x,
        .ry = r.y,
        .a0 = th1,
        .a1 = th1 + dth,
        .tolerance = tolerance,
    } );
    if ( phi != 0.f )
    {
        const auto ellXfInv = AffineXf2f::xfAround( rot, c );
        for ( auto& p : results )
            p = ellXfInv( p );
    }
    // rounding errors grow with the magnitude of the center and the radii; NaN input gives NaN points, which the rasterizer rejects
    assert( !( ( p1 - results.front() ).lengthSq() >= 1e-6f + sqr( 1e-5f * ( c.length() + std::max( r.x, r.y ) ) ) ) );
    assert( !( ( p2 - results.back() ).lengthSq() >= 1e-6f + sqr( 1e-5f * ( c.length() + std::max( r.x, r.y ) ) ) ) );
    // the following commands start from the exact end
    results.back() = p2;
    results.erase( results.begin() );
    return results;
}

using Command = std::variant<MoveTo, ClosePath, LineTo, CubicBezier, QuadraticBezier, EllipticalArc>;

}

namespace parser
{

using namespace boost::spirit::x3;

constexpr auto point = rule<class point, MR::Vector2f>{ "point" }
                     = float_ >> -lit( ',' ) >> float_;
constexpr auto points = point % -lit( ',' );

Expected<std::vector<Vector2f>> parsePoints( std::string_view str )
{
    std::vector<Vector2f> results;
    if ( !phrase_parse( str.begin(), str.end(), points, space, results ) )
        return unexpected( "Failed to parse points" );
    return results;
}

Expected<AffineXf2f> parseTransform( std::string_view str )
{
#define _(...) ( [] ( auto& ctx ) { [[maybe_unused]] auto& xf = _val( ctx ); [[maybe_unused]] auto& A = xf.A; [[maybe_unused]] auto& b = xf.b; [[maybe_unused]] auto& val = _attr( ctx ); __VA_ARGS__; } )

    constexpr auto matrix
        = rule<class matrix, AffineXf2f>{ "matrix" }
        = lit( "matrix" ) >> '('
            >> float_[_( A.x.x = val )] >> -lit( ',' )
            >> float_[_( A.y.x = val )] >> -lit( ',' )
            >> float_[_( A.x.y = val )] >> -lit( ',' )
            >> float_[_( A.y.y = val )] >> -lit( ',' )
            >> float_[_( b.x = val )] >> -lit( ',' )
            >> float_[_( b.y = val )]
          >> ')';
    constexpr auto translate
        = rule<class translate, AffineXf2f>{ "translate" }
        = lit( "translate" ) >> '('
            >> float_[_( b.x = val )] >> -lit( ',' )
            >> -float_[_( b.y = val )]
          >> ')';
    constexpr auto scale
        = rule<class scale, AffineXf2f>{ "scale" }
        = lit( "scale" ) >> '('
            // uniform scaling by default
            >> float_[_( A.x.x = val, A.y.y = val )] >> -lit( ',' )
            >> -float_[_( A.y.y = val )]
          >> ')';
    constexpr auto rotate
        = rule<class rotate, AffineXf2f>{ "rotate" }
        = lit( "rotate" ) >> '('
            >> float_[_( A = Matrix2f::rotation( val * PI_F / 180.f ) )] >> -lit( ',' )
            // optional translation
            >> -( point[_( xf = AffineXf2f::translation( val ) * xf * AffineXf2f::translation( -val ) )])
          >> ')';
    constexpr auto skewX
        = rule<class skewX, AffineXf2f>{ "skewX" }
        = lit( "skewX" ) >> '('
            >> float_[_( A.x.y = std::tan( val * PI_F / 180.f ) )]
          >> ')';
    constexpr auto skewY
        = rule<class skewY, AffineXf2f>{ "skewY" }
        = lit( "skewY" ) >> '('
            >> float_[_( A.y.x = std::tan( val * PI_F / 180.f ) )]
          >> ')';

#undef _

    constexpr auto transform = ( matrix | translate | scale | rotate | skewX | skewY ) % -lit( ',' );

    std::vector<AffineXf2f> results;
    if ( !phrase_parse( str.begin(), str.end(), transform, space, results ) )
        return unexpected( "Failed to parse points" );

    AffineXf2f result;
    for ( auto xf : results )
        result = result * xf;

    return result;
}

#ifndef MRIOEXTRAS_NO_FREETYPE
// parses a finite number with an optional px unit; other units would be ignored, which gives wrong values, and float_ also reads nan and inf
Expected<float> parseNumber( std::string_view str )
{
    float result = 0.f;
    auto it = str.begin();
    if ( !phrase_parse( it, str.end(), float_ >> -lit( "px" ), space, result ) || it != str.end() || !std::isfinite( result ) )
        return unexpected( "Failed to parse number " + std::string( str ) );
    return result;
}

Expected<std::vector<float>> parseNumbers( std::string_view str )
{
    std::vector<float> results;
    auto it = str.begin();
    if ( !phrase_parse( it, str.end(), ( float_ >> -lit( "px" ) ) % -lit( ',' ), space, results ) || it != str.end()
        || !std::all_of( results.begin(), results.end(), [] ( float v ) { return std::isfinite( v ); } ) )
        return unexpected( "Failed to parse numbers " + std::string( str ) );
    return results;
}

// parses rgb(r, g, b)
Expected<std::vector<unsigned>> parseRgb( std::string_view str )
{
    std::vector<unsigned> results;
    if ( !phrase_parse( str.begin(), str.end(), lit( "rgb" ) >> '(' >> ( uint_ % ',' ) >> ')', space, results ) || results.size() != 3 )
        return unexpected( "Failed to parse color " + std::string( str ) );
    return results;
}
#endif

Expected<std::vector<Path::Command>> parsePath( std::string_view str )
{
#define _( ... ) ( [] ( auto& ctx ) { auto& cmd = _val( ctx ); [[maybe_unused]] auto& val = _attr( ctx ); __VA_ARGS__; } )

    constexpr auto closepath = rule<class closepath, Path::ClosePath>{ "closepath" }
                             = lit( 'Z' ) | lit( 'z' );

    constexpr auto moveto = rule<class moveto, Path::MoveTo>{ "moveto" }
                          = point[_( cmd.to = val )];

    constexpr auto lineto = rule<class lineto, Path::LineTo>{ "lineto" }
                          = point[_( cmd.to = val )];

    constexpr auto hlineto = rule<class hlineto, Path::LineTo>{ "hlineto" }
                           = eps[_( cmd.kind = Path::LineTo::Horizontal )] >> float_[_( cmd.to.x = val )];

    constexpr auto vlineto = rule<class vlineto, Path::LineTo>{ "vlineto" }
                           = eps[_( cmd.kind = Path::LineTo::Vertical )] >> float_[_( cmd.to.y = val )];

    constexpr auto curveto = rule<class curveto, Path::CubicBezier>{ "curveto" }
                           = point[_( cmd.controlPoints[0] = val )] >> point[_( cmd.controlPoints[1] = val )] >> point[_( cmd.end = val )];

    constexpr auto scurveto = rule<class scurveto, Path::CubicBezier>{ "scurveto" }
                            = eps[_( cmd.shorthand = true )] >> point[_( cmd.controlPoints[1] = val )] >> point[_( cmd.end = val )];

    constexpr auto qcurveto = rule<class qcurveto, Path::QuadraticBezier>{ "qcurveto" }
                            = point[_( cmd.controlPoint = val )] >> point[_( cmd.end = val )];

    constexpr auto qscurveto = rule<class qscurveto, Path::QuadraticBezier>{ "qscurveto" }
                             = eps[_( cmd.shorthand = true )] >> point[_( cmd.end = val )];

    // a flag is a single character, so "11" is two flags
    constexpr auto arc = rule<class arc, Path::EllipticalArc>{ "arc" }
                       = point[_( cmd.radii = val )] >> float_[_( cmd.xAxisRot = val )] >> char_( '0', '1' )[_( cmd.largeArc = val == '1' )] >> char_( '0', '1' )[_( cmd.sweep = val == '1' )] >> point[_( cmd.end = val )];

#undef _

    bool relative = false;
    std::vector<Path::Command> commands;
    const auto ABS = [&relative] ( auto& )
    {
        relative = false;
    };
    const auto REL = [&relative] ( auto& )
    {
        relative = true;
    };
    const auto ADD = [&relative, &commands] ( auto& ctx )
    {
        _attr( ctx ).relative = relative;
        commands.emplace_back( _attr( ctx ) );
    };
    const auto command = +(
        closepath[ADD]
        // "If a moveto is followed by multiple pairs of coordinates, the subsequent pairs are treated as implicit lineto commands."
        | ( ( lit( 'M' )[ABS] | lit( 'm' )[REL] ) >> moveto[ADD] >> *( lineto[ADD] ) )
        | ( ( lit( 'L' )[ABS] | lit( 'l' )[REL] ) >> +( lineto[ADD] ) )
        | ( ( lit( 'H' )[ABS] | lit( 'h' )[REL] ) >> +( hlineto[ADD] ) )
        | ( ( lit( 'V' )[ABS] | lit( 'v' )[REL] ) >> +( vlineto[ADD] ) )
        | ( ( lit( 'C' )[ABS] | lit( 'c' )[REL] ) >> +( curveto[ADD] ) )
        | ( ( lit( 'S' )[ABS] | lit( 's' )[REL] ) >> +( scurveto[ADD] ) )
        | ( ( lit( 'Q' )[ABS] | lit( 'q' )[REL] ) >> +( qcurveto[ADD] ) )
        | ( ( lit( 'T' )[ABS] | lit( 't' )[REL] ) >> +( qscurveto[ADD] ) )
        | ( ( lit( 'A' )[ABS] | lit( 'a' )[REL] ) >> +( arc[ADD] ) )
    );

    if ( !phrase_parse( str.begin(), str.end(), command, space | lit( ',' ) ) )
        return unexpected( "Failed to parse path" );
    return commands;
}

} // namespace parser

void close( Contour2f& contour )
{
    if ( contour.back() != contour.front() )
        contour.emplace_back( contour.front() );
}

#ifndef MRIOEXTRAS_NO_FREETYPE
// returns nullopt for none
Expected<std::optional<Color>> parseColor( std::string_view str )
{
    if ( str == "none" )
        return std::optional<Color>{};
    if ( str == "black" )
        return Color::black();
    if ( str == "white" )
        return Color::white();
    // #rgb or #rrggbb, whose at most 6 hex digits cannot overflow
    unsigned v = 0;
    const auto end = str.data() + str.size();
    if ( str.starts_with( '#' ) && ( str.size() == 4 || str.size() == 7 ) && std::from_chars( str.data() + 1, end, v, 16 ).ptr == end )
        return str.size() == 4 ? Color( int( v >> 8 ) * 17, int( ( v >> 4 ) & 0xF ) * 17, int( v & 0xF ) * 17 )
            : Color( int( v >> 16 ), int( ( v >> 8 ) & 0xFF ), int( v & 0xFF ) );
    if ( const auto rgb = parser::parseRgb( str ) )
        return Color( int( std::min( ( *rgb )[0], 255u ) ), int( std::min( ( *rgb )[1], 255u ) ), int( std::min( ( *rgb )[2], 255u ) ) );
    return unexpected( "Unsupported paint " + std::string( str ) );
}

// inherited presentation properties
struct Style
{
    std::optional<Color> fill = Color::black();
    // the id in fill url(#id) of a gradient, instead of a color
    std::string_view fillGradient;
    float fillOpacity = 1.f;
    bool evenOdd = false;
    std::optional<Color> stroke;
    float strokeOpacity = 1.f;
    float strokeWidth = 1.f;
    FT_Stroker_LineCap lineCap = FT_STROKER_LINECAP_BUTT;
    FT_Stroker_LineJoin lineJoin = FT_STROKER_LINEJOIN_MITER_FIXED;
    float miterLimit = 4.f;
    // lengths of dashes and gaps, empty for a solid line
    std::vector<float> dashes;
    float dashOffset = 0.f;
    // the color property, and whether fill and stroke are currentColor, which is resolved with the color of the drawn element
    Color color = Color::black();
    bool currentFill = false, currentStroke = false;
    // display none, which is not inherited, but children of a hidden element are not drawn either
    bool hidden = false;
};

// applies a presentation attribute or a style declaration of an element with or without a transform; opacity is not inherited so it is returned separately
Expected<void> applyProperty( Style& style, float& opacity, bool transformed, std::string_view name, std::string_view value )
{
    value = trim( value );
    // the style passed down from the parent keeps the inherited value; display of a drawn parent is not none, and opacity and transform-origin of the parent are unknown here
    if ( value == "inherit" && name != "display" && name != "opacity" && name != "transform-origin" )
        return {};
    // an empty value leaves no trailing space
    const auto invalid = [name, value] { return unexpected( "Invalid " + std::string( name ) + ( value.empty() ? "" : " " ) + std::string( value ) ); };
    const auto color = [value] ( std::optional<Color>& target, bool& current )
    {
        current = value == "currentColor";
        return current ? Expected<void>{} : parseColor( value ).transform( [&target] ( std::optional<Color> c ) { target = c; } );
    };
    // ignoring them would give a wrong image
    if ( ( ( name == "mask" || name == "filter" || name == "marker" || name.starts_with( "marker-" ) || name == "vector-effect" ) && value != "none" )
        || ( name == "mix-blend-mode" && value != "normal" ) || ( name == "paint-order" && value != "normal" && !value.starts_with( "fill" ) ) )
        return unexpected( "Unsupported SVG attribute " + std::string( name ) );
    // only an origin of zeros keeps the transform, and a single value is followed by center
    if ( name == "transform-origin" && transformed )
        if ( const auto origin = parser::parseNumbers( value ); !origin || origin->size() < 2 || std::any_of( origin->begin(), origin->end(), [] ( float v ) { return v != 0.f; } ) )
            return unexpected( "Unsupported SVG attribute transform-origin" );
    if ( value.empty() && ( name == "fill" || name == "stroke" || name == "color" ) )
        return invalid();
    if ( name == "fill" )
    {
        style.fillGradient = value.starts_with( "url(#" ) && value.ends_with( ')' ) ? value.substr( 5, value.size() - 6 ) : std::string_view{};
        if ( style.fillGradient.empty() )
            return color( style.fill, style.currentFill );
        style.fill.reset();
        style.currentFill = false;
        return {};
    }
    if ( name == "stroke" )
        return color( style.stroke, style.currentStroke );
    // currentColor keeps the inherited color
    if ( name == "color" && value != "currentColor" )
        return parseColor( value ).transform( [&style] ( std::optional<Color> c ) { style.color = c.value_or( style.color ); } );
    const std::pair<std::string_view, float*> numbers[] = { { "opacity", &opacity }, { "fill-opacity", &style.fillOpacity }, { "stroke-opacity", &style.strokeOpacity },
        { "stroke-width", &style.strokeWidth }, { "stroke-miterlimit", &style.miterLimit }, { "stroke-dashoffset", &style.dashOffset } };
    for ( const auto& number : numbers )
        if ( name == number.first )
        {
            const auto v = parser::parseNumber( value );
            // negative widths and miter limits below 1 are invalid in SVG, and browsers ignore them
            if ( !v || ( name == "stroke-width" && *v < 0.f ) || ( name == "stroke-miterlimit" && *v < 1.f ) )
                return invalid();
            *number.second = *v;
            return {};
        }
    if ( name == "stroke-dasharray" )
    {
        style.dashes.clear();
        if ( value == "none" )
            return {};
        const auto dashes = parser::parseNumbers( value );
        if ( !dashes || std::any_of( dashes->begin(), dashes->end(), [] ( float d ) { return !( d >= 0.f ); } ) )
            return invalid();
        // all zeros give a solid line, and a list of odd length is repeated
        if ( std::accumulate( dashes->begin(), dashes->end(), 0.f ) > 0.f )
        {
            style.dashes = *dashes;
            if ( dashes->size() % 2 == 1 )
                style.dashes.insert( style.dashes.end(), dashes->begin(), dashes->end() );
        }
        return {};
    }
    if ( name == "fill-rule" && ( value == "nonzero" || value == "evenodd" ) )
        style.evenOdd = value == "evenodd";
    else if ( name == "stroke-linecap" && ( value == "butt" || value == "round" || value == "square" ) )
        style.lineCap = value == "round" ? FT_STROKER_LINECAP_ROUND : value == "square" ? FT_STROKER_LINECAP_SQUARE : FT_STROKER_LINECAP_BUTT;
    else if ( name == "stroke-linejoin" && ( value == "miter" || value == "round" || value == "bevel" ) )
        style.lineJoin = value == "round" ? FT_STROKER_LINEJOIN_ROUND : value == "bevel" ? FT_STROKER_LINEJOIN_BEVEL : FT_STROKER_LINEJOIN_MITER_FIXED;
    else if ( name == "fill-rule" || name == "stroke-linecap" || name == "stroke-linejoin" )
        return invalid();
    // any other value of the many valid ones shows the element
    else if ( name == "display" )
        style.hidden = value == "none";
    return {};
}

// the names and values of the declarations in the style attribute; those with empty values are invalid, and browsers ignore them
using Declarations = Vector<std::pair<std::string_view, std::string_view>>;
Declarations styleDeclarations( const tinyxml2::XMLElement* elem )
{
    Declarations res;
    if ( const char* style = elem->Attribute( "style" ) )
        split( style, ";", [&res] ( std::string_view decl )
        {
            const auto colon = decl.find( ':' );
            if ( const auto value = colon != decl.npos ? trim( decl.substr( colon + 1 ) ) : std::string_view{}; !value.empty() )
                res.emplace_back( trim( decl.substr( 0, colon ) ), value );
            return false;
        } );
    return res;
}

// the geometry attributes that an element reads, of which the first numSizes can give an empty shape a size; all but those of line are SVG 2 geometry properties,
// and use reads only x and y, as its width and height apply only to symbol and svg
struct Geometry
{
    std::string_view element;
    std::span<const std::string_view> attributes;
    size_t numSizes;
};
constexpr std::string_view cRectGeometry[] = { "width", "height", "x", "y", "rx", "ry" }, cEllipseGeometry[] = { "rx", "ry", "cx", "cy" }, cCircleGeometry[] = { "r", "cx", "cy" },
    cLineGeometry[] = { "x1", "y1", "x2", "y2" }, cPathGeometry[] = { "d" };
constexpr Geometry cGeometry[] = { { "rect", cRectGeometry, 2 }, { "use", { cRectGeometry + 2, 2 }, 0 }, { "ellipse", cEllipseGeometry, 2 },
    { "circle", cCircleGeometry, 1 }, { "path", cPathGeometry, 1 }, { "line", cLineGeometry, 0 } };

// returns the first error unless the element is hidden, which is known only after all properties
Expected<void> applyStyle( const tinyxml2::XMLElement* elem, const Declarations& declarations, bool transformed, Style& style, float& opacity )
{
    Expected<void> res;
    const auto apply = [&] ( std::string_view name, std::string_view value )
    {
        if ( auto r = applyProperty( style, opacity, transformed, name, value ); !r && res )
            res = std::move( r );
    };
    // style declarations take precedence over presentation attributes, so the overridden attributes give no errors and no values that inherit would keep;
    // the sorted names find them in logarithmic time
    Vector<std::string_view> declared( declarations.size() );
    std::transform( declarations.begin(), declarations.end(), declared.begin(), [] ( const auto& d ) { return d.first; } );
    std::sort( declared.begin(), declared.end() );
    for ( auto* attr = elem->FirstAttribute(); attr; attr = attr->Next() )
        if ( !std::binary_search( declared.begin(), declared.end(), std::string_view( attr->Name() ) ) )
            apply( attr->Name(), attr->Value() );
    for ( const auto& [name, value] : declarations )
        apply( name, value );
    return style.hidden ? Expected<void>{} : res;
}

static_assert( std::endian::native == std::endian::little, "packed colors have alpha in the high byte" );

// multiplies all four 8-bit channels of a packed color by a / 255, rounded to nearest
std::uint32_t byteMul( std::uint32_t x, std::uint32_t a )
{
    auto t = ( x & 0xff00ff ) * a + 0x800080;
    t = ( ( t + ( ( t >> 8 ) & 0xff00ff ) ) >> 8 ) & 0xff00ff;
    x = ( ( x >> 8 ) & 0xff00ff ) * a + 0x800080;
    x = ( x + ( ( x >> 8 ) & 0xff00ff ) ) & 0xff00ff00;
    return x | t;
}

// premultiplied color over premultiplied color, both packed with alpha in the high byte
std::uint32_t over( std::uint32_t src, std::uint32_t dst )
{
    return src + byteMul( dst, 255 - ( src >> 24 ) );
}

// a transparent image to draw premultiplied colors in, rows go from bottom to top
Image transparentImage( const Vector2i& resolution )
{
    return { std::vector<Color>( size_t( resolution.x ) * resolution.y, Color::transparent() ), resolution };
}

void blendLayer( Image& image, const Image& layer, float opacity )
{
    const auto o = std::uint32_t( std::lround( opacity * 255.f ) );
    for ( size_t i = 0; i < image.pixels.size(); ++i )
        if ( const auto s = bit_cast<std::uint32_t>( layer.pixels[i] ) )
            image.pixels[i] = bit_cast<Color>( over( byteMul( s, o ), bit_cast<std::uint32_t>( image.pixels[i] ) ) );
}

// the color with its alpha multiplied by the opacity of the paint, clamped as in SVG, and by the opacity of a shape drawn without a layer
std::uint32_t premultiplied( const Color& color, float opacity, float shapeOpacity )
{
    const auto a = std::uint32_t( std::lround( color.a * std::clamp( opacity, 0.f, 1.f ) * shapeOpacity ) );
    return byteMul( bit_cast<std::uint32_t>( Color( color.r, color.g, color.b, 255 ) ), a );
}

// converts premultiplied colors to straight ones
void unpremultiply( Image& image )
{
    for ( auto& p : image.pixels )
        if ( p.isTranslucent() )
            p = Color( ( p.r * 255 + p.a / 2 ) / p.a, ( p.g * 255 + p.a / 2 ) / p.a, ( p.b * 255 + p.a / 2 ) / p.a, int( p.a ) );
}

// FreeType library and stroker of the calling thread, made at its first rasterization
struct FreeType
{
    FT_Library library = nullptr;
    FT_Stroker stroker = nullptr;

    FreeType()
    {
        if ( !FT_Init_FreeType( &library ) )
            FT_Stroker_New( library, &stroker );
    }
    ~FreeType()
    {
        if ( stroker )
            FT_Stroker_Done( stroker );
        if ( library )
            FT_Done_FreeType( library );
    }
    // frees the arrays that the stroker keeps at their peak size; the stroker stays null if a new one cannot be made
    void resetStroker()
    {
        FT_Stroker_Done( stroker );
        stroker = nullptr;
        FT_Stroker_New( library, &stroker );
    }
};

FreeType& freeType()
{
    thread_local FreeType ft;
    return ft;
}

// FreeType's limit of coordinates in pixels, 0x1000000 in 26.6 fixed-point format
constexpr float cMaxPixelCoord = 262144.f;

// point in 26.6 fixed-point format
FT_Vector toFt( const Vector2f& p )
{
    return { FT_Pos( std::lround( p.x * 64.f ) ), FT_Pos( std::lround( p.y * 64.f ) ) };
}

bool same( const FT_Vector& a, const FT_Vector& b )
{
    return a.x == b.x && a.y == b.y;
}

struct SpanPaint
{
    Image& image;
    // premultiplied
    std::uint32_t color;
};

void blendSpans( int y, int count, const FT_Span* spans, void* user )
{
    const auto& paint = *static_cast<const SpanPaint*>( user );
    auto* row = paint.image.pixels.data() + size_t( y ) * paint.image.resolution.x;
    for ( int i = 0; i < count; ++i )
    {
        const auto s = spans[i].coverage == 255 ? paint.color : byteMul( paint.color, spans[i].coverage );
        if ( ( s >> 24 ) == 255 )
            std::fill_n( row + spans[i].x, spans[i].len, bit_cast<Color>( s ) );
        else
            for ( int x = spans[i].x; x < spans[i].x + spans[i].len; ++x )
                row[x] = bit_cast<Color>( over( s, bit_cast<std::uint32_t>( row[x] ) ) );
    }
}

// a gradient: its position from 0 to 1 at a pixel gives the premultiplied color
struct GradientPaint
{
    Image& image;
    // from pixels to the space of the gradient, where a linear one goes from x = 0 to x = 1 and a radial one from the origin to the unit circle
    AffineXf2f xf;
    bool radial = false;
    std::array<std::uint32_t, 256> colors{};
    // the color before the start, of the first stop, while colors[0] is of the last stop at offset 0
    std::uint32_t before = 0;
};

void blendGradientSpans( int y, int count, const FT_Span* spans, void* user )
{
    const auto& paint = *static_cast<const GradientPaint*>( user );
    auto* row = paint.image.pixels.data() + size_t( y ) * paint.image.resolution.x;
    for ( int i = 0; i < count; ++i )
        for ( int x = spans[i].x; x < spans[i].x + spans[i].len; ++x )
        {
            const auto p = paint.xf( Vector2f( x + 0.5f, y + 0.5f ) );
            // the end colors spread beyond the ends
            const auto t = paint.radial ? p.length() : p.x;
            const auto c = t < 0.f ? paint.before : paint.colors[std::lround( std::min( t, 1.f ) * 255.f )];
            const auto s = spans[i].coverage == 255 ? c : byteMul( c, spans[i].coverage );
            row[x] = bit_cast<Color>( over( s, bit_cast<std::uint32_t>( row[x] ) ) );
        }
}

// draws the outline with the span function, which gets the paint
Expected<void> render( FT_Outline& outline, Image& image, FT_SpanFunc blend, void* paint )
{
    FT_Raster_Params params{ .flags = FT_RASTER_FLAG_AA | FT_RASTER_FLAG_DIRECT | FT_RASTER_FLAG_CLIP, .gray_spans = blend, .user = paint,
        .clip_box = { 0, 0, image.resolution.x, image.resolution.y } };
    // FreeType's rasterizer overflows 32-bit long on an edge of 32768 pixels or longer and never ends
    FT_BBox box;
    FT_Outline_Get_CBox( &outline, &box );
    if ( std::max( std::int64_t( box.xMax ) - box.xMin, std::int64_t( box.yMax ) - box.yMin ) >= 32768 * 64 )
        return unexpected( "SVG coordinates out of range" );
    if ( const auto error = FT_Outline_Render( freeType().library, &outline, &params ) )
        return unexpected( "FreeType rendering error " + std::to_string( error ) );
    return {};
}

Expected<void> fill( const Contours2f& contours, bool evenOdd, Image& image, FT_SpanFunc blend, void* paint )
{
    FT_Library library = freeType().library;
    const auto numPoints = std::accumulate( contours.begin(), contours.end(), size_t( 0 ), [] ( size_t s, const Contour2f& c ) { return s + c.size(); } );
    // FreeType checks the limits of point and contour counts, whose types differ between its versions
    FT_Outline outline;
    if ( FT_Outline_New( library, FT_UInt( numPoints ), FT_Int( contours.size() ), &outline ) )
        return unexpected( "Too many points or contours in SVG shape" );
    MR_FINALLY { FT_Outline_Done( library, &outline ); };
    // zero tags of a new outline are off-curve points
    std::memset( outline.tags, FT_CURVE_TAG_ON, numPoints );
    size_t n = 0;
    for ( size_t i = 0; i < contours.size(); ++i )
    {
        for ( const auto& p : contours[i] )
            outline.points[n++] = toFt( p );
        outline.contours[i] = std::remove_pointer_t<decltype( outline.contours )>( n - 1 );
    }
    outline.flags |= evenOdd ? FT_OUTLINE_EVEN_ODD_FILL : FT_OUTLINE_NONE;
    return render( outline, image, blend, paint );
}

// splits the contours into dashes by the pattern of dash and gap lengths, multiplied by scale; each contour starts the pattern at the offset
Contours2f dash( const Contours2f& contours, const std::vector<float>& pattern, float offset, float scale )
{
    // in double, so that adding short dashes to long distances makes progress
    const auto length = [&] ( size_t i ) { return double( pattern[i] ) * scale; };
    const auto period = std::accumulate( pattern.begin(), pattern.end(), 0. ) * scale;
    Contours2f res;
    for ( const auto& contour : contours )
    {
        size_t i = 0;
        auto pos = std::fmod( double( offset ) * scale, period );
        if ( pos < 0 )
            pos += period;
        // a zero-length dash at the offset is not skipped
        for ( ; pos > length( i ) || ( pos == length( i ) && pos > 0 ); i = ( i + 1 ) % pattern.size() )
            pos -= length( i );
        // where the current dash or gap ends from the start of the current segment, dashes have even indices
        auto end = length( i ) - pos;
        const auto first = res.size();
        const bool startsWithDash = i % 2 == 0;
        if ( startsWithDash )
            res.push_back( { contour.front() } );
        for ( size_t j = 1; j < contour.size(); ++j )
        {
            const auto a = contour[j - 1], b = contour[j];
            const double segment = ( b - a ).length();
            // what ends at b is cut at the start of the next segment, so no dash starts at the end of the contour
            for ( ; end < segment; end += length( i ) )
            {
                const auto p = a + ( b - a ) * float( end / segment );
                if ( i % 2 == 0 )
                    res.back().push_back( p );
                i = ( i + 1 ) % pattern.size();
                if ( i % 2 == 0 )
                    res.push_back( { p } );
            }
            end -= segment;
            if ( i % 2 == 0 )
                res.back().push_back( b );
        }
        // a dash through the start of a closed contour is one dash with a join there
        if ( startsWithDash && i % 2 == 0 && res.size() > first + 1 && same( toFt( contour.front() ), toFt( contour.back() ) ) )
        {
            res.back().insert( res.back().end(), res[first].begin() + 1, res[first].end() );
            res.erase( res.begin() + first );
        }
    }
    return res;
}

// scale converts the stroke width and dash lengths to pixels
Expected<void> stroke( const Contours2f& contours, const Style& style, float scale, std::uint32_t color, Image& image )
{
    FT_Library library = freeType().library;
    const auto width = style.strokeWidth * scale;
    if ( !( std::abs( width ) <= cMaxPixelCoord ) )
        return unexpected( "SVG coordinates out of range" );
    if ( !style.dashes.empty() )
    {
        const auto length = std::accumulate( contours.begin(), contours.end(), 0., [] ( double s, const Contour2f& c ) { return s + calcLength<Vector2f, double>( c ); } );
        // fails early if the dashes would exceed 65535 outline points, estimating 4 points for each of length / period * size / 2 dashes
        if ( !( length / ( std::accumulate( style.dashes.begin(), style.dashes.end(), 0. ) * scale ) * double( style.dashes.size() / 2 * 4 ) <= 65535 ) )
            return unexpected( "Too many points or contours in SVG shape" );
    }
    // setting the stroker rewinds it
    FT_Stroker stroker = freeType().stroker;
    // the radius is in 26.6 and the miter limit is in 16.16 fixed-point format of 32 bits
    FT_Stroker_Set( stroker, FT_Fixed( std::lround( width * 32.f ) ), style.lineCap, style.lineJoin, FT_Fixed( std::lround( std::min( style.miterLimit, 32767.f ) * 65536.f ) ) );
    // a failed stroke would leave the stroker's arrays at their peak size until the thread exits
    bool stroked = false;
    MR_FINALLY { if ( !stroked ) freeType().resetStroker(); };
    std::vector<FT_Vector> points;
    const auto dashed = style.dashes.empty() ? Contours2f{} : dash( contours, style.dashes, style.dashOffset, scale );
    for ( const auto& contour : style.dashes.empty() ? contours : dashed )
    {
        // a single point, as in a polyline or polygon of one point, draws nothing like a lone moveto in a path
        if ( contour.size() < 2 )
            continue;
        // FreeType stroker crashes on a subpath without a segment of nonzero length
        points.clear();
        for ( const auto& p : contour )
            if ( const auto q = toFt( p ); points.empty() || !same( q, points.back() ) )
                points.push_back( q );
        // a closed contour repeats its first point in the end
        const bool closed = points.size() > 2 && same( points.front(), points.back() );
        if ( closed )
            points.pop_back();
        if ( points.size() < 2 )
        {
            // a zero-length subpath draws only its caps, nothing for butt caps
            if ( style.lineCap == FT_STROKER_LINECAP_BUTT )
                continue;
            points.push_back( { points[0].x + 1, points[0].y } );
        }
        auto error = FT_Stroker_BeginSubPath( stroker, &points[0], !closed );
        for ( size_t i = 1; !error && i < points.size(); ++i )
            error = FT_Stroker_LineTo( stroker, &points[i] );
        if ( error || FT_Stroker_EndSubPath( stroker ) )
            return unexpected( "FreeType stroking error" );
    }
    FT_UInt numPoints = 0, numContours = 0;
    if ( FT_Stroker_GetCounts( stroker, &numPoints, &numContours ) )
        return unexpected( "FreeType stroking error" );
    FT_Outline outline;
    if ( FT_Outline_New( library, numPoints, FT_Int( numContours ), &outline ) )
        return unexpected( "Too many points or contours in SVG shape" );
    MR_FINALLY { FT_Outline_Done( library, &outline ); };
    // export appends to the outline
    outline.n_points = 0;
    outline.n_contours = 0;
    FT_Stroker_Export( stroker, &outline );
    SpanPaint paint{ image, color };
    auto res = render( outline, image, blendSpans, &paint );
    stroked = res.has_value();
    return res;
}
#endif

class SvgLoader
{
public:
    explicit SvgLoader( const char* data, size_t size )
    {
        if ( doc_.Parse( data, size ) == XML_SUCCESS && doc_.RootElement() && doc_.RootElement()->Name() == std::string_view{ "svg" } )
            svg_ = doc_.RootElement();
    }

    explicit operator bool () const { return svg_ != nullptr; }
    std::string error() const { return doc_.Error() ? doc_.ErrorStr() : "Not an SVG document"; }

    Expected<Polyline2> parse()
    {
        if ( auto contours = parseChildren_( svg_ ) )
        {
            Polyline2 result{ *contours };
            // flip Y axis
            for ( auto& p : result.points )
                p.y *= -1.f;
            return result;
        }
        else
        {
            return unexpected( std::move( contours.error() ) );
        }
    }

#ifndef MRIOEXTRAS_NO_FREETYPE
    Expected<Image> rasterize( const Vector2i& resolution )
    {
        if ( !( resolution.x > 0 && resolution.y > 0 ) )
            return unexpected( "Invalid image resolution" );
        // FT_Span.x is short in older FreeType versions
        if ( resolution.x > 32767 || resolution.y > 32767 )
            return unexpected( "Image resolution above 32767" );
        // collects the elements that use can draw; style sheets restyle the drawn elements, so ignoring them would give a wrong image
        bool styleSheet = false;
        const auto collect = [&] ( const auto& self, XMLElement* elem ) -> void
        {
            for ( auto* child = elem->FirstChildElement(); child; child = child->NextSiblingElement() )
            {
                styleSheet = styleSheet || child->Name() == std::string_view{ "style" };
                if ( const char* id = child->Attribute( "id" ) )
                    ids_.emplace( id, child );
                self( self, child );
            }
        };
        collect( collect, svg_ );
        if ( styleSheet )
            return unexpected( "Unsupported SVG element style" );
        const auto viewBox = this->viewBox();
        if ( !viewBox )
            return unexpected( viewBox.error() );
        const auto size = viewBox->size();

        // fit the view box in the center keeping its aspect ratio; flip Y axis since image rows go from bottom to top
        const auto scale = std::min( float( resolution.x ) / size.x, float( resolution.y ) / size.y );
        const auto xf = AffineXf2f::translation( Vector2f( resolution ) / 2.f ) * AffineXf2f::linear( Matrix2f::scale( scale, -scale ) )
            * AffineXf2f::translation( -viewBox->center() );

        if ( !freeType().stroker )
            return unexpected( "Cannot initialize FreeType" );

        auto image = transparentImage( resolution );
        if ( auto res = render_( svg_, xf, {}, image, 0 ); !res )
            return unexpected( std::move( res.error() ) );
        unpremultiply( image );
        return image;
    }

    // the view box of the drawing, or its width and height if it has none; never empty
    Expected<Box2f> viewBox() const
    {
        // the view box is always fitted uniformly in the center
        if ( const char* aspect = svg_->Attribute( "preserveAspectRatio" ); aspect && trim( aspect ) != "xMidYMid" && trim( aspect ) != "xMidYMid meet" )
            return unexpected( "Unsupported SVG attribute preserveAspectRatio" );

        Box2f viewBox;
        if ( const char* attr = svg_->Attribute( "viewBox" ) )
        {
            // min and size
            const auto points = parser::parsePoints( attr );
            if ( !points || points->size() != 2 )
                return unexpected( "Invalid viewBox " + std::string( attr ) );
            viewBox = Box2f::fromMinAndSize( ( *points )[0], ( *points )[1] );
        }
        else
        {
            const char* width = svg_->Attribute( "width" );
            const char* height = svg_->Attribute( "height" );
            if ( !width || !height )
                return unexpected( "SVG has neither viewBox nor width and height" );
            const auto w = parser::parseNumber( width );
            const auto h = parser::parseNumber( height );
            if ( !w || !h )
                return unexpected( !w ? w.error() : h.error() );
            viewBox = { Vector2f{}, Vector2f{ *w, *h } };
        }
        const auto size = viewBox.valid() ? viewBox.size() : Vector2f{};
        if ( !( size.x > 0.f && size.y > 0.f ) )
            return unexpected( "Empty SVG view box" );
        return viewBox;
    }

private:
    // draws the element with its children over the image of premultiplied colors
    Expected<void> render_( XMLElement* elem, AffineXf2f xf, Style style, Image& image, int depth )
    {
        // use nests elements deeper than XML does, which would overflow the stack, and can multiply them without bound
        if ( depth >= 128 )
            return unexpected( "SVG nesting is too deep" );
        if ( ++numDrawn_ > 100000 )
            return unexpected( "SVG has too many elements to draw" );
        const std::string_view name = elem->Name();
        // use draws the element it references as its only child
        const bool use = name == "use";
        const bool group = elem == svg_ || name == "g" || name == "a" || use;
        // drawing them is not supported, and omitting them would give a wrong image; text without content draws nothing
        const bool unsupported = !group && ( name == "image" || ( name == "text" && elem->FirstChild() ) || name == "svg" || name == "switch" || name == "foreignObject" );
        const bool shape = !group && !unsupported;
        // a transform in style replaces the attribute
        const auto declarations = styleDeclarations( elem );
        const char* t = std::none_of( declarations.begin(), declarations.end(), [] ( const auto& d ) { return d.first == "transform"; } ) ? elem->Attribute( "transform" ) : nullptr;
        const auto elemXf = t ? parser::parseTransform( t ) : AffineXf2f{};
        if ( elemXf )
            xf = xf * *elemXf;
        // curves get fewer than 32 segments where that keeps them within 0.05 pixels, since the Frobenius norm bounds the scale from above
        auto contours = shape ? parseElement_( elem, 0.05f / xf.A.norm() ) : Expected<Contours2f>{};
        if ( !contours )
            return unexpected( std::move( contours.error() ) );
        const auto geometryIt = std::find_if( std::begin( cGeometry ), std::end( cGeometry ), [name] ( const Geometry& g ) { return g.element == name; } );
        const auto geometry = geometryIt != std::end( cGeometry ) ? *geometryIt : Geometry{};
        // omitting unknown elements and empty shapes, unless style can give them a size
        const auto sizes = geometry.attributes.first( geometry.numSizes );
        if ( shape && contours->empty() && std::none_of( declarations.begin(), declarations.end(), [sizes] ( const auto& d ) { return std::find( sizes.begin(), sizes.end(), d.first ) != sizes.end(); } ) )
            return {};

        if ( !elemXf )
            return unexpected( std::move( elemXf.error() ) );
        if ( use )
            xf = xf * AffineXf2f::translation( { elem->FloatAttribute( "x" ), elem->FloatAttribute( "y" ) } );
        float opacity = 1.f;
        if ( auto res = applyStyle( elem, declarations, t != nullptr, style, opacity ); !res || style.hidden )
            return res;
        if ( unsupported )
            return unexpected( "Unsupported SVG element " + std::string( name ) );
        // SVG 2 geometry properties, which line has none of, and transform other than none in style would replace the attributes, which are read instead
        const auto styleGeometry = std::find_if( declarations.begin(), declarations.end(), [&] ( const auto& d )
        {
            return d.first == "transform" ? d.second != "none"
                : name != "line" && std::find( geometry.attributes.begin(), geometry.attributes.end(), d.first ) != geometry.attributes.end();
        } );
        if ( styleGeometry != declarations.end() )
            return unexpected( "Unsupported SVG style property " + std::string( styleGeometry->first ) );
        // the shared readers of geometry attributes ignore units, which would give a wrong size, and accept negative sizes and radii, which are errors in SVG; path data has its own parser
        if ( name != "path" )
            for ( auto attr : geometry.attributes )
                if ( const char* value = elem->Attribute( attr.data() ) )
                {
                    auto number = parser::parseNumber( value );
                    if ( !number )
                        return unexpected( std::move( number.error() ) );
                    // the sizes and radii are the only attributes here starting with w, h or r
                    if ( ( attr[0] == 'w' || attr[0] == 'h' || attr[0] == 'r' ) && *number < 0.f )
                        return unexpected( "Invalid " + std::string( attr ) + " " + value );
                }

        // an element with opacity is drawn in a separate layer; a shape with only a fill or only a stroke, as a line whose fill draws nothing, gets the same image faster by taking the opacity into its paint
        opacity = std::clamp( opacity, 0.f, 1.f );
        float shapeOpacity = 1.f;
        if ( shape && !( name != "line" && ( style.currentFill || style.fill || !style.fillGradient.empty() ) && ( style.currentStroke || style.stroke ) ) )
            std::swap( opacity, shapeOpacity );
        std::optional<Image> layer;
        Image& target = opacity < 1.f ? layer.emplace( transparentImage( image.resolution ) ) : image;
        if ( use )
        {
            const char* href = elem->Attribute( "href" ) ? elem->Attribute( "href" ) : elem->Attribute( "xlink:href" );
            if ( href && *href != '#' )
                return unexpected( "Unsupported SVG use reference " + std::string( href ) );
            // a reference to a missing element draws nothing, as in browsers
            if ( const auto it = href ? ids_.find( href + 1 ) : ids_.end(); it != ids_.end() )
            {
                // a symbol is drawn only by use, which is not supported for it
                if ( it->second->Name() == std::string_view{ "symbol" } )
                    return unexpected( "Unsupported SVG element symbol" );
                if ( std::find( useTargets_.begin(), useTargets_.end(), it->second ) != useTargets_.end() )
                    return unexpected( "SVG use references form a cycle" );
                useTargets_.push_back( it->second );
                MR_FINALLY { useTargets_.pop_back(); };
                if ( auto res = render_( it->second, xf, style, target, depth + 1 ); !res )
                    return res;
            }
        }
        else if ( group )
        {
            for ( auto* child = elem->FirstChildElement(); child; child = child->NextSiblingElement() )
                if ( auto res = render_( child, xf, style, target, depth + 1 ); !res )
                    return res;
        }
        else
        {
            // the bounding box in user space, which a gradient spans
            Box2f box;
            for ( const auto& contour : *contours )
                for ( const auto& p : contour )
                    box.include( p );
            for ( auto& contour : *contours )
                for ( auto& p : contour )
                {
                    p = xf( p );
                    // NaN fails the check too
                    if ( !( std::abs( p.x ) <= cMaxPixelCoord && std::abs( p.y ) <= cMaxPixelCoord ) )
                        return unexpected( "SVG coordinates out of range" );
                }
            if ( const auto color = style.currentFill ? style.color : style.fill )
            {
                SpanPaint paint{ target, premultiplied( *color, style.fillOpacity, shapeOpacity ) };
                if ( auto res = fill( *contours, style.evenOdd, target, blendSpans, &paint ); !res )
                    return res;
            }
            else if ( !style.fillGradient.empty() )
            {
                if ( auto res = fillGradient_( *contours, style, box, xf, shapeOpacity, target ); !res )
                    return res;
            }
            if ( const auto color = style.currentStroke ? style.color : style.stroke )
            {
                // pathLength rescales the dashes
                if ( !style.dashes.empty() && elem->Attribute( "pathLength" ) )
                    return unexpected( "Unsupported SVG attribute pathLength" );
                // the stroke is drawn with a round pen in pixels, which is right only if the transform keeps circles
                const auto n = xf.A.x.lengthSq() + xf.A.y.lengthSq();
                if ( std::abs( xf.A.x.lengthSq() - xf.A.y.lengthSq() ) > 1e-4f * n || std::abs( dot( xf.A.x, xf.A.y ) ) > 1e-4f * n )
                    return unexpected( "Unsupported SVG stroke under non-uniform scale or skew" );
                // FreeType can leave holes in strokes reaching the center of a circle or an ellipse, and in rect strokes wider than the smaller size within about 0.1 pixels of the larger one, which 2% covers for rects of at least 5 pixels
                const auto width = elem->FloatAttribute( "width" ), height = elem->FloatAttribute( "height" );
                const auto size = name == "rect" ? std::max( std::min( width, height ), 0.98f * std::max( width, height ) )
                    : name == "ellipse" ? 2.f * std::min( elem->FloatAttribute( "rx" ), elem->FloatAttribute( "ry" ) ) : name == "circle" ? 2.f * elem->FloatAttribute( "r" ) : FLT_MAX;
                if ( style.strokeWidth > size )
                    return unexpected( "Unsupported SVG stroke wider than its shape" );
                const auto pixelScale = std::sqrt( std::abs( xf.A.det() ) );
                if ( auto res = stroke( *contours, style, pixelScale, premultiplied( *color, style.strokeOpacity, shapeOpacity ), target ); !res )
                    return res;
            }
        }
        if ( layer )
            blendLayer( image, *layer, opacity );
        return {};
    }

    // fills the contours in pixels with the gradient of style.fillGradient, which spans the bounding box of the shape in user space;
    // only linear and radial gradients in bounding box units with the end colors spread beyond the ends are supported
    Expected<void> fillGradient_( const Contours2f& contours, const Style& style, const Box2f& box, const AffineXf2f& xf, float shapeOpacity, Image& image ) const
    {
        const auto it = ids_.find( style.fillGradient );
        const std::string_view name = it != ids_.end() ? it->second->Name() : "";
        if ( name != "linearGradient" && name != "radialGradient" )
            return unexpected( "Unsupported paint url(#" + std::string( style.fillGradient ) + ")" );
        const XMLElement& gradient = *it->second;
        for ( std::string_view attr : { "gradientUnits", "gradientTransform", "spreadMethod", "href", "xlink:href", "fr" } )
            if ( const char* value = gradient.Attribute( attr.data() ) )
                if ( !( attr == "gradientUnits" && trim( value ) == "objectBoundingBox" ) && !( attr == "spreadMethod" && trim( value ) == "pad" ) )
                    return unexpected( "Unsupported SVG attribute " + std::string( attr ) );
        // colors are interpolated in sRGB; the gradient inherits the property from its ancestors, and style declarations take precedence over attributes
        for ( const XMLNode* node = &gradient; node && node->ToElement(); node = node->Parent() )
        {
            const auto* elem = node->ToElement();
            std::string_view value = elem->Attribute( "color-interpolation" ) ? elem->Attribute( "color-interpolation" ) : "";
            for ( const auto& [prop, v] : styleDeclarations( elem ) )
                if ( prop == "color-interpolation" )
                    value = v;
            value = trim( value );
            if ( value.empty() || value == "inherit" )
                continue;
            if ( value != "sRGB" && value != "auto" )
                return unexpected( "Unsupported SVG attribute color-interpolation" );
            break;
        }
        // a number or a percentage
        const auto fraction = [] ( std::string_view value ) -> Expected<float>
        {
            value = trim( value );
            const bool percent = value.ends_with( '%' );
            return parser::parseNumber( percent ? value.substr( 0, value.size() - 1 ) : value ).transform( [percent] ( float v ) { return percent ? v / 100.f : v; } );
        };
        const auto attribute = [&] ( const char* attr, float def ) { const char* v = gradient.Attribute( attr ); return v ? fraction( v ) : def; };

        // the colors with opacities at the offsets, which do not decrease
        struct Stop { float offset; Color color; };
        std::vector<Stop> stops;
        for ( const auto* elem = gradient.FirstChildElement( "stop" ); elem; elem = elem->NextSiblingElement( "stop" ) )
        {
            std::string_view color = "black", opacity = "1";
            if ( const char* v = elem->Attribute( "stop-color" ) )
                color = v;
            if ( const char* v = elem->Attribute( "stop-opacity" ) )
                opacity = v;
            for ( const auto& [prop, value] : styleDeclarations( elem ) )
            {
                if ( prop == "stop-color" )
                    color = value;
                else if ( prop == "stop-opacity" )
                    opacity = value;
            }
            const auto offset = fraction( elem->Attribute( "offset" ) ? elem->Attribute( "offset" ) : "0" );
            const auto c = parseColor( trim( color ) );
            const auto a = parser::parseNumber( trim( opacity ) );
            if ( !offset || !c || !*c || !a )
                return unexpected( !offset ? offset.error() : !c ? c.error() : !a ? a.error() : "Invalid stop-color none" );
            stops.push_back( { std::max( std::clamp( *offset, 0.f, 1.f ), stops.empty() ? 0.f : stops.back().offset ),
                Color( ( *c )->r, ( *c )->g, ( *c )->b, int( std::lround( 255.f * std::clamp( *a, 0.f, 1.f ) ) ) ) } );
        }
        // nothing is drawn without stops, or in an empty bounding box
        if ( stops.empty() || !box.valid() || !( box.size().x > 0.f && box.size().y > 0.f ) )
            return {};

        // from the space of the gradient to that of the bounding box, which is mapped on the unit square
        AffineXf2f toBox;
        if ( name == "linearGradient" )
        {
            const auto x1 = attribute( "x1", 0.f ), y1 = attribute( "y1", 0.f ), x2 = attribute( "x2", 1.f ), y2 = attribute( "y2", 0.f );
            if ( !x1 || !y1 || !x2 || !y2 )
                return unexpected( !x1 ? x1.error() : !y1 ? y1.error() : !x2 ? x2.error() : y2.error() );
            const Vector2f d( *x2 - *x1, *y2 - *y1 );
            toBox = { Matrix2f::fromColumns( d, Vector2f( -d.y, d.x ) ), Vector2f( *x1, *y1 ) };
        }
        else
        {
            const auto cx = attribute( "cx", 0.5f ), cy = attribute( "cy", 0.5f ), r = attribute( "r", 0.5f );
            if ( !cx || !cy || !r )
                return unexpected( !cx ? cx.error() : !cy ? cy.error() : r.error() );
            // a focal point off the center is not supported
            const auto fx = attribute( "fx", *cx ), fy = attribute( "fy", *cy );
            if ( !fx || !fy || *fx != *cx || *fy != *cy )
                return unexpected( std::string( "Unsupported SVG attribute " ) + ( !fx || *fx != *cx ? "fx" : "fy" ) );
            if ( *r < 0.f )
                return unexpected( "Invalid r " + std::string( gradient.Attribute( "r" ) ) );
            toBox = { Matrix2f::scale( *r ), Vector2f( *cx, *cy ) };
        }
        const auto toPixels = xf * AffineXf2f::translation( box.min ) * AffineXf2f::linear( Matrix2f::scale( box.size() ) ) * toBox;
        // a gradient of zero length or radius has the last color, as one so small that the inverse transform overflows
        const auto toGradient = toPixels.inverse();
        const auto finite = [] ( const Vector2f& v ) { return std::isfinite( v.x ) && std::isfinite( v.y ); };
        if ( toPixels.A.det() == 0.f || !finite( toGradient.A.x ) || !finite( toGradient.A.y ) || !finite( toGradient.b ) )
        {
            SpanPaint paint{ image, premultiplied( stops.back().color, style.fillOpacity, shapeOpacity ) };
            return fill( contours, style.evenOdd, image, blendSpans, &paint );
        }
        GradientPaint paint{ image, toGradient, name == "radialGradient" };
        paint.before = premultiplied( stops.front().color, style.fillOpacity, shapeOpacity );
        for ( int i = 0; i < int( paint.colors.size() ); ++i )
        {
            // the last stop at or before t, interpolated to the next one
            const float t = float( i ) / ( paint.colors.size() - 1 );
            size_t k = 0;
            while ( k + 1 < stops.size() && stops[k + 1].offset <= t )
                ++k;
            auto c = stops[k].color;
            if ( k + 1 < stops.size() && t > stops[k].offset )
            {
                const auto f = ( t - stops[k].offset ) / ( stops[k + 1].offset - stops[k].offset );
                const auto& n = stops[k + 1].color;
                const auto mix = [f] ( int a, int b ) { return int( std::lround( a + f * ( b - a ) ) ); };
                c = Color( mix( c.r, n.r ), mix( c.g, n.g ), mix( c.b, n.b ), mix( c.a, n.a ) );
            }
            paint.colors[i] = premultiplied( c, style.fillOpacity, shapeOpacity );
        }
        return fill( contours, style.evenOdd, image, blendGradientSpans, &paint );
    }
#endif

private:
    Expected<Contours2f> parseChildren_( XMLElement* group ) const
    {
        Contours2f results;
        for ( auto* child = group->FirstChildElement(); child != nullptr; child = child->NextSiblingElement() )
        {
            auto contours = parseElement_( child, 0.f );
            if ( !contours )
                return contours;

            // https://developer.mozilla.org/en-US/docs/Web/SVG/Reference/Attribute/transform
            if ( const auto* transform = child->FindAttribute( "transform" ) )
            {
                const auto xf = parser::parseTransform( transform->Value() );
                if ( !xf )
                    return unexpected( std::move( xf.error() ) );

                for ( auto& contour : *contours )
                    for ( auto& p : contour )
                        p = (*xf)( p );
            }

            for ( auto&& contour : *contours )
                results.emplace_back( std::move( contour ) );
        }
        return results;
    }

    // tolerance is the maximal distance from curves to their segments, 0 gives 32 segments for each curve
    Expected<Contours2f> parseElement_( XMLElement* elem, float tolerance ) const
    {
        const std::string_view name = elem->Name();

        // group
        if ( name == "g" )
            return parseChildren_( elem );
        // path
        if ( name == "path" )
            return parsePath_( elem, tolerance );
        // basic shapes
        if ( name == "circle" )
            return parseCircle_( elem, tolerance );
        if ( name == "ellipse" )
            return parseEllipse_( elem, tolerance );
        if ( name == "line" )
            return parseLine_( elem );
        if ( name == "polygon" )
            return parsePolygon_( elem );
        if ( name == "polyline" )
            return parsePolyline_( elem );
        if ( name == "rect" )
            return parseRect_( elem, tolerance );

        // omitting unknown element
        return {};
    }

    Expected<Contours2f> parsePath_( XMLElement* elem, float tolerance ) const
    {
        // an empty path is valid and draws nothing
        const char* d = elem->Attribute( "d" );
        if ( !d || trim( d ).empty() )
            return {};
        const auto commands = parser::parsePath( d );
        if ( !commands )
            return unexpected( std::move( commands.error() ) );

        Contours2f results;
        Vector2f pos{};
        // a smooth curve reflects the control point of the previous curve only if it is of the same kind
        std::optional<Vector2f> nextCurveControlPoint{};
        bool cubicControlPoint = false;
        results.emplace_back();
        for ( const auto& command : *commands )
        {
            std::visit( overloaded {
                [&] ( Path::ClosePath )
                {
                    if ( results.back().empty() )
                        return;

                    close( results.back() );

                    pos = results.back().back();
                    nextCurveControlPoint.reset();

                    results.emplace_back();
                },
                [&] ( const Path::MoveTo& cmd )
                {
                    if ( !results.back().empty() )
                        results.emplace_back();

                    const auto shift = cmd.relative ? pos : Vector2f{};
                    pos = cmd.to + shift;

                    results.back().emplace_back( pos );
                    nextCurveControlPoint.reset();
                },
                [&] ( const Path::LineTo& cmd )
                {
                    if ( results.back().empty() )
                        results.back().emplace_back( pos );

                    const auto shift = cmd.relative ? pos : Vector2f{};
                    switch ( cmd.kind )
                    {
                    case Path::LineTo::Tangent:
                        pos = cmd.to + shift;
                        break;
                    case Path::LineTo::Horizontal:
                        pos.x = cmd.to.x + shift.x;
                        break;
                    case Path::LineTo::Vertical:
                        pos.y = cmd.to.y + shift.y;
                        break;
                    }

                    results.back().emplace_back( pos );
                    nextCurveControlPoint.reset();
                },
                [&] ( const Path::CubicBezier& cmd )
                {
                    if ( results.back().empty() )
                        results.back().emplace_back( pos );

                    if ( !nextCurveControlPoint || !cubicControlPoint )
                        nextCurveControlPoint = pos;
                    cubicControlPoint = true;
                    for ( auto p : Path::getPoints( pos, *nextCurveControlPoint, cmd, tolerance ) )
                        results.back().emplace_back( p );

                    pos = results.back().back();
                },
                [&] ( const Path::QuadraticBezier& cmd )
                {
                    if ( results.back().empty() )
                        results.back().emplace_back( pos );

                    if ( !nextCurveControlPoint || cubicControlPoint )
                        nextCurveControlPoint = pos;
                    cubicControlPoint = false;
                    for ( auto p : Path::getPoints( pos, *nextCurveControlPoint, cmd, tolerance ) )
                        results.back().emplace_back( p );

                    pos = results.back().back();
                },
                [&] ( const Path::EllipticalArc& cmd )
                {
                    if ( results.back().empty() )
                        results.back().emplace_back( pos );

                    for ( auto p : Path::getPoints( pos, cmd, tolerance ) )
                        results.back().emplace_back( p );

                    pos = results.back().back();
                    nextCurveControlPoint.reset();
                },
            }, command );
        }
        // remove degenerate contours
        std::erase_if( results, [] ( auto&& contour )
        {
            return contour.size() <= 1;
        } );
        return results;
    }

    Expected<Contours2f> parseCircle_( XMLElement* elem, float tolerance ) const
    {
        const auto cx = elem->FloatAttribute( "cx", 0.f );
        const auto cy = elem->FloatAttribute( "cy", 0.f );
        const auto r = elem->FloatAttribute( "r", 0.f );
        if ( r == 0.f )
            return {};
        auto points = getEllipsePoints( {
            .cx = cx,
            .cy = cy,
            .rx = r,
            .ry = r,
            .tolerance = tolerance,
        } );
        return { { std::move( points ) } };
    }

    Expected<Contours2f> parseEllipse_( XMLElement* elem, float tolerance ) const
    {
        const auto cx = elem->FloatAttribute( "cx", 0.f );
        const auto cy = elem->FloatAttribute( "cy", 0.f );
        const auto rx = elem->FloatAttribute( "rx", 0.f );
        const auto ry = elem->FloatAttribute( "ry", 0.f );
        if ( rx == 0.f || ry == 0.f )
            return {};
        auto points = getEllipsePoints( {
            .cx = cx,
            .cy = cy,
            .rx = rx,
            .ry = ry,
            .tolerance = tolerance,
        } );
        return { { std::move( points ) } };
    }

    Expected<Contours2f> parseLine_( XMLElement* elem ) const
    {
        const auto x1 = elem->FloatAttribute( "x1", 0.f );
        const auto y1 = elem->FloatAttribute( "y1", 0.f );
        const auto x2 = elem->FloatAttribute( "x2", 0.f );
        const auto y2 = elem->FloatAttribute( "y2", 0.f );
        Contour2f line {
            Vector2f { x1, y1 },
            Vector2f { x2, y2 },
        };
        return { { std::move( line ) } };
    }

    Expected<Contours2f> parsePolygon_( XMLElement* elem ) const
    {
        auto res = parsePolyline_( elem );
        if ( res && !res->empty() )
            close( res->front() );
        return res;
    }

    Expected<Contours2f> parsePolyline_( XMLElement* elem ) const
    {
        const char* pointsStr = elem->Attribute( "points" );
        if ( !pointsStr || trim( pointsStr ).empty() )
            return {};
        auto points = parser::parsePoints( pointsStr );
        if ( !points )
            return unexpected( std::move( points.error() ) );
        return { { std::move( *points ) } };
    }

    Expected<Contours2f> parseRect_( XMLElement* elem, float tolerance ) const
    {
        const auto x = elem->FloatAttribute( "x", 0.f );
        const auto y = elem->FloatAttribute( "y", 0.f );
        const auto width = elem->FloatAttribute( "width", 0.f );
        const auto height = elem->FloatAttribute( "height", 0.f );
        auto rx = elem->FloatAttribute( "rx", 0.f );
        auto ry = elem->FloatAttribute( "ry", 0.f );
        if ( width == 0.f || height == 0.f )
            return {};
        // like its equivalent path in SVG, which sets the dash pattern, the rect starts at ( x + rx, y ) and goes in +x direction
        if ( rx == 0.f && ry == 0.f )
        {
            Contour2f rect {
                { x, y },
                { x + width, y },
                { x + width, y + height },
                { x, y + height },
                { x, y },
            };
            return { { std::move( rect ) } };
        }
        else
        {
            // SVG requirements
            if ( rx == 0.f )
                rx = ry;
            else if ( ry == 0.f )
                ry = rx;
            if ( width / 2.f < rx )
                rx = width / 2.f;
            if ( height / 2.f < ry )
                ry = height / 2.f;

            Contour2f points{ Vector2f{ x + rx, y } };
            for ( auto p : getEllipsePoints( {
                .cx = x + width - rx,
                .cy = y + ry,
                .rx = rx,
                .ry = ry,
                .a0 = -PI2_F,
                .a1 = 0.f,
                .tolerance = tolerance,
            } ) )
                points.emplace_back( p );
            for ( auto p : getEllipsePoints( {
                .cx = x + width - rx,
                .cy = y + height - ry,
                .rx = rx,
                .ry = ry,
                .a0 = 0.f,
                .a1 = PI2_F,
                .tolerance = tolerance,
            } ) )
                points.emplace_back( p );
            for ( auto p : getEllipsePoints( {
                .cx = x + rx,
                .cy = y + height - ry,
                .rx = rx,
                .ry = ry,
                .a0 = PI2_F,
                .a1 = PI_F,
                .tolerance = tolerance,
            } ) )
                points.emplace_back( p );
            for ( auto p : getEllipsePoints( {
                .cx = x + rx,
                .cy = y + ry,
                .rx = rx,
                .ry = ry,
                .a0 = -PI_F,
                .a1 = -PI2_F,
                .tolerance = tolerance,
            } ) )
                points.emplace_back( p );
            // the last arc ends at the start up to rounding errors
            points.back() = points.front();
            return { { std::move( points ) } };
        }
    }

private:
    tinyxml2::XMLDocument doc_;
    // the root element if it is svg
    XMLElement* svg_ = nullptr;
#ifndef MRIOEXTRAS_NO_FREETYPE
    // elements by their ids, the elements being drawn by use to detect cycles, and the number of drawn elements
    HashMap<std::string_view, XMLElement*> ids_;
    std::vector<const XMLElement*> useTargets_;
    size_t numDrawn_ = 0;
#endif
};

} // namespace

Expected<Polyline3> fromSvg( const std::filesystem::path& file, const LinesLoadSettings& settings )
{
    // tinyxml2 opens a file by narrow name, which does not support Unicode names on Windows
    std::ifstream in( file, std::ifstream::binary );
    if ( !in )
        return unexpected( std::string( "Cannot open file for reading " ) + utf8string( file ) );

    return addFileNameInError( fromSvg( in, settings ), file );
}

Expected<Polyline3> fromSvg( std::istream& in, const LinesLoadSettings& settings )
{
    return readCharBuffer( in ).and_then( [&] ( Buffer<char>&& buf )
    {
        return fromSvg( buf.data(), buf.size(), settings );
    } );
}

Expected<Polyline3> fromSvg( const char* data, size_t size, const LinesLoadSettings& )
{
    SvgLoader loader( data, size );
    if ( !loader )
        return unexpected( loader.error() );

    return loader.parse().transform( [] ( Polyline2&& polyline2 )
    {
        return polyline2.toPolyline<Vector3f>();
    } );
}

MR_ADD_LINES_LOADER(IOFilter( "SVG (.svg)", "*.svg" ), fromSvg)

} // namespace MR::LinesLoad

#ifndef MRIOEXTRAS_NO_FREETYPE
namespace MR::ImageLoad
{

Expected<Image> fromSvg( const std::filesystem::path& file, const Vector2i& resolution )
{
    std::ifstream in( file, std::ifstream::binary );
    if ( !in )
        return unexpected( std::string( "Cannot open file for reading " ) + utf8string( file ) );

    return addFileNameInError( readCharBuffer( in ).and_then( [&] ( Buffer<char>&& buf )
    {
        return fromSvg( buf.data(), buf.size(), resolution );
    } ), file );
}

Expected<Image> fromSvg( const char* data, size_t size, const Vector2i& resolution )
{
    LinesLoad::SvgLoader loader( data, size );
    if ( !loader )
        return unexpected( loader.error() );
    return loader.rasterize( resolution );
}

Expected<Vector2f> getSvgViewBoxSize( const char* data, size_t size )
{
    LinesLoad::SvgLoader loader( data, size );
    if ( !loader )
        return unexpected( loader.error() );
    return loader.viewBox().transform( [] ( const Box2f& box ) { return box.size(); } );
}

} // namespace MR::ImageLoad
#endif
#endif
