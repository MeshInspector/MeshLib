#include "MRSvg.h"
#ifndef MRIOEXTRAS_NO_XML

#include "MRMesh/MRAtan2.h"
#include "MRMesh/MRBezier.h"
#include "MRMesh/MRIOFormatsRegistry.h"
#include "MRMesh/MRIOParsing.h"
#include "MRMesh/MRMatrix2.h"
#include "MRMesh/MRString.h"
#include "MRMesh/MRStringConvert.h"

#include <boost/fusion/include/adapt_struct.hpp>
#include <boost/spirit/home/x3.hpp>

#include <tinyxml2.h>

#include <fstream>
#include <limits>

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
    int resolution = 32;
};

Contour2f getEllipsePoints( const EllipseParams& params = {} )
{
    Contour2f results;
    for ( auto i = 0; i <= params.resolution; ++i )
    {
        const auto a = params.a0 + ( params.a1 - params.a0 ) * (float)i / (float)params.resolution;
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

std::vector<Vector2f> getPoints( Vector2f start, Vector2f& smoothControlPoint, const CubicBezier& cmd )
{
    const auto shift = cmd.relative ? start : Vector2f{};

    CubicBezierCurve2f curve;
    curve.p[0] = start;
    curve.p[1] = cmd.shorthand ? smoothControlPoint : cmd.controlPoints[0] + shift;
    curve.p[2] = cmd.controlPoints[1] + shift;
    curve.p[3] = cmd.end + shift;

    smoothControlPoint = curve.p[3] + ( curve.p[3] - curve.p[2] );

    std::vector<Vector2f> results;
    constexpr auto cResolution = 32;
    for ( auto i = 1; i <= cResolution; ++i )
    {
        const auto t = (float)i / (float)cResolution;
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

std::vector<Vector2f> getPoints( Vector2f start, Vector2f& smoothControlPoint, const QuadraticBezier& cmd )
{
    const auto shift = cmd.relative ? start : Vector2f{};

    std::array<Vector2f, 3> p;
    p[0] = start;
    p[1] = cmd.shorthand ? smoothControlPoint : cmd.controlPoint + shift;
    p[2] = cmd.end + shift;

    smoothControlPoint = p[2] + ( p[2] - p[1] );

    std::vector<Vector2f> results;
    constexpr auto cResolution = 32;
    for ( auto i = 1; i <= cResolution; ++i )
    {
        const auto t = (float)i / (float)cResolution;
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

std::vector<Vector2f> getPoints( Vector2f start, const EllipticalArc& cmd )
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
    // the endpoints are too close for float, e.g. 1e-20 apart, or the radii are huge, e.g. 1e20 (inf / inf)
    if ( !std::isfinite( k1 ) )
        return { p2 };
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
    } );
    if ( phi != 0.f )
    {
        const auto ellXfInv = AffineXf2f::xfAround( rot, c );
        for ( auto& p : results )
            p = ellXfInv( p );
    }
    // rounding errors grow with the magnitude of the center and the radii
    assert( ( p1 - results.front() ).lengthSq() < 1e-6f + sqr( 1e-5f * ( c.length() + std::max( r.x, r.y ) ) ) );
    assert( ( p2 - results.back() ).lengthSq() < 1e-6f + sqr( 1e-5f * ( c.length() + std::max( r.x, r.y ) ) ) );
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

class SvgLoader
{
public:
    explicit SvgLoader( const char* data, size_t size )
    {
        doc_.Parse( data, size );
    }

    explicit operator bool () const { return !doc_.Error(); }
    std::string error() const { return doc_.ErrorStr(); }

    Expected<Polyline2> parse()
    {
        auto* svg = doc_.RootElement();
        if ( !svg || svg->Name() != std::string_view{ "svg" } )
            return unexpected( "Not an SVG document" );

        if ( auto contours = parseChildren_( svg ) )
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

private:
    Expected<Contours2f> parseChildren_( XMLElement* group ) const
    {
        Contours2f results;
        for ( auto* child = group->FirstChildElement(); child != nullptr; child = child->NextSiblingElement() )
        {
            auto contours = parseElement_( child );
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

    Expected<Contours2f> parseElement_( XMLElement* elem ) const
    {
        const std::string_view name = elem->Name();

        // group
        if ( name == "g" )
            return parseChildren_( elem );
        // path
        if ( name == "path" )
            return parsePath_( elem );
        // basic shapes
        if ( name == "circle" )
            return parseCircle_( elem );
        if ( name == "ellipse" )
            return parseEllipse_( elem );
        if ( name == "line" )
            return parseLine_( elem );
        if ( name == "polygon" )
            return parsePolygon_( elem );
        if ( name == "polyline" )
            return parsePolyline_( elem );
        if ( name == "rect" )
            return parseRect_( elem );

        // omitting unknown element
        return {};
    }

    Expected<Contours2f> parsePath_( XMLElement* elem ) const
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
                    for ( auto p : Path::getPoints( pos, *nextCurveControlPoint, cmd ) )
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
                    for ( auto p : Path::getPoints( pos, *nextCurveControlPoint, cmd ) )
                        results.back().emplace_back( p );

                    pos = results.back().back();
                },
                [&] ( const Path::EllipticalArc& cmd )
                {
                    if ( results.back().empty() )
                        results.back().emplace_back( pos );

                    for ( auto p : Path::getPoints( pos, cmd ) )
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

    Expected<Contours2f> parseCircle_( XMLElement* elem ) const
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
        } );
        return { { std::move( points ) } };
    }

    Expected<Contours2f> parseEllipse_( XMLElement* elem ) const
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

    Expected<Contours2f> parseRect_( XMLElement* elem ) const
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
            } ) )
                points.emplace_back( p );
            for ( auto p : getEllipsePoints( {
                .cx = x + width - rx,
                .cy = y + height - ry,
                .rx = rx,
                .ry = ry,
                .a0 = 0.f,
                .a1 = PI2_F,
            } ) )
                points.emplace_back( p );
            for ( auto p : getEllipsePoints( {
                .cx = x + rx,
                .cy = y + height - ry,
                .rx = rx,
                .ry = ry,
                .a0 = PI2_F,
                .a1 = PI_F,
            } ) )
                points.emplace_back( p );
            for ( auto p : getEllipsePoints( {
                .cx = x + rx,
                .cy = y + ry,
                .rx = rx,
                .ry = ry,
                .a0 = -PI_F,
                .a1 = -PI2_F,
            } ) )
                points.emplace_back( p );
            // the last arc ends at the start up to rounding errors
            points.back() = points.front();
            return { { std::move( points ) } };
        }
    }

private:
    tinyxml2::XMLDocument doc_;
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
#endif
