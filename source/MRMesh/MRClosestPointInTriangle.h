// ======================================================================== //
// Copyright 2009-2020 Intel Corporation                                    //
//                                                                          //
// Licensed under the Apache License, Version 2.0 (the "License");          //
// you may not use this file except in compliance with the License.         //
// You may obtain a copy of the License at                                  //
//                                                                          //
//     http://www.apache.org/licenses/LICENSE-2.0                           //
//                                                                          //
// Unless required by applicable law or agreed to in writing, software      //
// distributed under the License is distributed on an "AS IS" BASIS,        //
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. //
// See the License for the specific language governing permissions and      //
// limitations under the License.                                           //
// ======================================================================== //
#pragma once

#include "MRVector3.h"
#include "MRTriPoint.h"
#include "MRMacros.h"
#include "MRPch/MRBindingMacros.h"

#include <cassert>

namespace MR
{

/// returns the point on the edges of triangle abc closest to p, and its barycentric coordinates;
/// unlike closestPointInTriangle, it is accurate for thin triangles, where rounding errors are comparable with the triangle's height
template <typename T>
std::pair<Vector3<T>, TriPoint<T>> closestPointOnTriangleEdges( const Vector3<T>& p, const Vector3<T>& a, const Vector3<T>& b, const Vector3<T>& c )
{
    // the position in [0,1] on segment xy closest to p
    auto param = [&p]( const Vector3<T>& x, const Vector3<T>& y )
    {
        const T num = dot( y - x, p - x );
        const T den = ( y - x ).lengthSq();
        return num <= 0 ? T( 0 ) : num >= den ? T( 1 ) : num / den;
    };
    const T ab = param( a, b );
    const T ac = param( a, c );
    const T bc = param( b, c );
    std::pair<Vector3<T>, TriPoint<T>> res{ a + ab * ( b - a ), { ab, 0 } };
    auto update = [&]( const Vector3<T>& x, const TriPoint<T>& tp )
    {
        if ( ( x - p ).lengthSq() < ( res.first - p ).lengthSq() )
            res = { x, tp };
    };
    update( a + ac * ( c - a ), { 0, ac } );
    update( b + bc * ( c - b ), { 1 - bc, bc } );
    return res;
}

// forced inline: through a call, the vertices are stored in memory and reloaded, which can stall on store forwarding
template <typename T>
MR_FORCE_INLINE std::pair<Vector3<T>, TriPoint<T>> closestPointInTriangle( const Vector3<T>& p, const Vector3<T>& a, const Vector3<T>& b, const Vector3<T>& c )
{
    // https://stackoverflow.com/a/74395029/7325599
    const Vector3<T> ab = b - a;
    const Vector3<T> ac = c - a;
    const Vector3<T> ap = p - a;

    const T d1 = dot( ab, ap );
    const T d2 = dot( ac, ap );
    if ( d1 <= 0 && d2 <= 0 ) 
        return { a, { 0, 0 } }; //#1

    const Vector3<T> bp = p - b;
    const T d3 = dot( ab, bp );
    const T d4 = dot( ac, bp );
    if ( d3 >= 0 && d4 <= d3 ) 
        return { b, { 1, 0 } }; //#2

    const Vector3<T> cp = p - c;
    const T d5 = dot( ab, cp );
    const T d6 = dot( ac, cp );
    if ( d6 >= 0 && d5 <= d6 ) 
        return { c, { 0, 1 } }; //#3

    const T vc = d1 * d4 - d3 * d2;
    const T vb = d5 * d2 - d1 * d6;
    const T va = d3 * d6 - d5 * d4;
    const T sum = va + vb + vc; // the squared doubled area of the triangle

    // in a needle triangle (or if some vertices coincide) the rounding errors in va, vb, vc are comparable with their values, and their signs can be wrong,
    // but the edges are close to all points of the triangle; the limit is much above the rounding errors and yet below the usual long triangles
    const T edgesSq = ( d1 - d3 ) + ( d2 - d6 ); // ab^2 + ac^2
    constexpr T cThin = sizeof( T ) <= sizeof( float ) ? T( 1e-4 ) : T( 1e-9 );
    if ( sum <= cThin * edgesSq * edgesSq ) [[unlikely]]
    {
        const auto onEdges = closestPointOnTriangleEdges( p, a, b, c );
        if ( va > 0 && vb > 0 && vc > 0 )
        {
            const T v = vb / sum;
            const T w = vc / sum;
            const auto inside = a + v * ab + w * ac;
            if ( ( inside - p ).lengthSq() < ( onEdges.first - p ).lengthSq() )
                return { inside, { v, w } };
        }
        return onEdges;
    }

    if ( vc <= 0 && d1 >= 0 && d3 <= 0 )
    {
        const T v = d1 / ( d1 - d3 );
        return { a + v * ab, { v, 0 } }; //#4
    }

    if ( vb <= 0 && d6 <= 0 && d2 >= 0 )
    {
        const T v = d2 / ( d2 - d6 );
        return { a + v * ac, { 0, v } }; //#5
    }

    if ( va <= 0 )
    {
        // d4-d3 = dot(bc,bp) >= 0 in #6
        if ( d4 < d3 ) // floating-point rounding errors
            return { b, { 1, 0 } }; //#2

        // d5-d6 = dot(cb,cp) >= 0 in #6
        if ( d5 < d6 ) // floating-point rounding errors
            return { c, { 0, 1 } }; //#3

        // ( d4 - d3 ) + ( d5 - d6 ) = bc^2 >= 0
        const T v = ( d4 - d3 ) / ( ( d4 - d3 ) + ( d5 - d6 ) );
        return { b + v * ( c - b ), { 1 - v, v } }; //#6
    }

    if ( vb <= 0 || vc <= 0 ) // floating-point rounding errors
        return closestPointOnTriangleEdges( p, a, b, c );

    assert( va > 0 && vb > 0 && vc > 0 );
    const T denom = 1 / sum;
    const T v = vb * denom;
    const T w = vc * denom;
    return { a + v * ab + w * ac, { v, w } }; //#0
}

MR_BIND_TEMPLATE( std::pair<Vector3f, TriPointf> closestPointInTriangle( const Vector3f& p, const Vector3f& a, const Vector3f& b, const Vector3f& c ) );
MR_BIND_TEMPLATE( std::pair<Vector3d, TriPointd> closestPointInTriangle( const Vector3d& p, const Vector3d& a, const Vector3d& b, const Vector3d& c ) );

} //namespace MR
