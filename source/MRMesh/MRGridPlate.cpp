#include "MRGridPlate.h"
#include "MRMesh.h"
#include "MRVector2.h"

namespace MR
{

Mesh makeGridPlate( const Vector2f& holeSize, const Vector2f& wallThickness, float height, const Vector2i& numHoles )
{
    assert( numHoles.x >= 1 && numHoles.y >= 1 );
    // coordinates of the lines separating walls and holes along one axis
    const auto makeCoords = [] ( float hole, float wall, int num )
    {
        std::vector<float> res{ 0 };
        for ( int i = 0; i < num; ++i )
        {
            res.push_back( res.back() + wall );
            res.push_back( res.back() + hole );
        }
        res.push_back( res.back() + wall );
        return res;
    };
    const auto xs = makeCoords( holeSize.x, wallThickness.x, numHoles.x );
    const auto ys = makeCoords( holeSize.y, wallThickness.y, numHoles.y );
    const int nx = int( xs.size() );
    const int ny = int( ys.size() );

    VertCoords points;
    points.reserve( size_t( 2 ) * nx * ny );
    for ( int j = 0; j < ny; ++j )
        for ( int i = 0; i < nx; ++i )
        {
            points.push_back( { xs[i], ys[j], 0 } );
            points.push_back( { xs[i], ys[j], height } );
        }
    const auto vert = [nx] ( int i, int j, int top ) { return VertId( 2 * ( j * nx + i ) + top ); };
    // cells with odd indices in both directions are holes
    const auto isSolid = [nx, ny] ( int i, int j ) { return i >= 0 && j >= 0 && i + 1 < nx && j + 1 < ny && !( ( i & 1 ) && ( j & 1 ) ); };

    Triangulation tris;
    const auto addQuad = [&] ( VertId a, VertId b, VertId c, VertId d )
    {
        tris.push_back( { a, b, c } );
        tris.push_back( { a, c, d } );
    };
    for ( int j = 0; j + 1 < ny; ++j )
        for ( int i = 0; i + 1 < nx; ++i )
        {
            if ( !isSolid( i, j ) )
                continue;
            addQuad( vert( i, j, 1 ), vert( i + 1, j, 1 ), vert( i + 1, j + 1, 1 ), vert( i, j + 1, 1 ) ); // top
            addQuad( vert( i, j, 0 ), vert( i, j + 1, 0 ), vert( i + 1, j + 1, 0 ), vert( i + 1, j, 0 ) ); // bottom
            if ( !isSolid( i + 1, j ) )
                addQuad( vert( i + 1, j, 0 ), vert( i + 1, j + 1, 0 ), vert( i + 1, j + 1, 1 ), vert( i + 1, j, 1 ) );
            if ( !isSolid( i - 1, j ) )
                addQuad( vert( i, j + 1, 0 ), vert( i, j, 0 ), vert( i, j, 1 ), vert( i, j + 1, 1 ) );
            if ( !isSolid( i, j + 1 ) )
                addQuad( vert( i + 1, j + 1, 0 ), vert( i, j + 1, 0 ), vert( i, j + 1, 1 ), vert( i + 1, j + 1, 1 ) );
            if ( !isSolid( i, j - 1 ) )
                addQuad( vert( i, j, 0 ), vert( i + 1, j, 0 ), vert( i + 1, j, 1 ), vert( i, j, 1 ) );
        }
    return Mesh::fromTriangles( std::move( points ), tris );
}

} //namespace MR
