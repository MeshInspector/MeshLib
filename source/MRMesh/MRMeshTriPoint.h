#pragma once

#include "MRId.h"
#include "MRTriPoint.h"
#include "MREdgePoint.h"

namespace MR
{

template <typename T>
struct WeightedVertexT
{
    VertId v;
    T weight = 0;
};

/// encodes a point inside a triangular mesh face using barycentric coordinates
/// \ingroup MeshGroup
/// \details Notations used below: \n
///   v0 - the value in org( e ) \n
///   v1 - the value in dest( e ) \n
///   v2 - the value in dest( next( e ) )
template <typename T>
struct MeshTriPointT
{
    EdgeId e; ///< left face of this edge is considered
    /// barycentric coordinates
    /// \details a in [0,1], a=0 => point is on next( e ) edge, a=1 => point is in dest( e )
    /// b in [0,1], b=0 => point is on e edge, b=1 => point is in dest( next( e ) )
    /// a+b in [0,1], a+b=0 => point is in org( e ), a+b=1 => point is on prev( e.sym() ) edge
    TriPoint<T> bary;

    [[nodiscard]] MeshTriPointT() = default;
    [[nodiscard]] MeshTriPointT( NoInit ) : e( noInit ), bary( noInit ) { }
    [[nodiscard]] MeshTriPointT( EdgeId e, TriPoint<T> bary ) : e( e ), bary( bary ) { }
    [[nodiscard]] MeshTriPointT( const MeshEdgePointT<T> & ep ) : e( ep.e ), bary( ep.a, 0 ) { }
    [[nodiscard]] MeshTriPointT( const MeshTopology & topology, VertId v ) : MeshTriPointT( MeshEdgePointT<T>( topology, v ) ) { }

    /// given a point coordinates computes its barycentric coordinates
    template< typename U >
    [[nodiscard]] MeshTriPointT( EdgeId e, const Vector3<U> & p, const Vector3<U> & v0, const Vector3<U> & v1, const Vector3<U> & v2 ) : e( e ), bary( p, v0, v1, v2 ) { }

    /// returns valid vertex id if the point is in vertex, otherwise returns invalid id
    [[nodiscard]] MRMESH_API VertId inVertex( const MeshTopology & topology ) const;

    /// returns true if the point is in a vertex
    [[nodiscard]] bool inVertex() const { return bary.inVertex() >= 0; }

    /// returns valid value if the point is on edge and topology.left(result.e) == topology.left(this->e),
    /// otherwise returns invalid MeshEdgePointT
    [[nodiscard]] MRMESH_API MeshEdgePointT<T> onEdge( const MeshTopology & topology ) const;

    /// returns true if the point is in vertex or on edge, and that location is on the boundary of the region
    [[nodiscard]] MRMESH_API bool isBd( const MeshTopology & topology, const FaceBitSet * region = nullptr ) const;

    /// returns true if the point is inside or on the boundary of given triangular face
    [[nodiscard]] MRMESH_API bool fromTriangle( const MeshTopology & topology, FaceId f ) const;

    /// consider this valid if the edge ID is valid
    [[nodiscard]] bool valid() const { return e.valid(); }
    [[nodiscard]] explicit operator bool() const { return e.valid(); }

    /// represents the same point relative to next edge in the same triangle
    [[nodiscard]] MRMESH_API MeshTriPointT lnext( const MeshTopology & topology ) const;

    /// represents the same point relative to the topology.edgeWithLeft( topology.left( e ) )
    [[nodiscard]] MRMESH_API MeshTriPointT canonical( const MeshTopology & topology ) const;

    /// returns three weighted triangle's vertices with the sum of not-negative weights equal to 1, and the largest weight in the closest vertex
    [[nodiscard]] MRMESH_API std::array<WeightedVertexT<T>, 3> getWeightedVerts( const MeshTopology & topology ) const;

    /// linearly interpolates the values given in vertices to find the field's value at this point
    [[nodiscard]] MRMESH_API T interpolate( const MeshTopology & topology, const VertScalars & field ) const;

    /// returns true if two points are equal including equal not-unique representation
    [[nodiscard]] friend bool operator==( const MeshTriPointT& a, const MeshTriPointT& b ) = default;
};

/// \related MeshTriPoint
/// \{

/// returns true if two points are equal considering different representations
template <typename T>
[[nodiscard]] MRMESH_API bool same( const MeshTopology & topology, const MeshTriPointT<T>& lhs, const MeshTriPointT<T> & rhs );
MR_BIND_TEMPLATE( bool same( const MeshTopology & topology, const MeshTriPointT<float>& lhs, const MeshTriPointT<float> & rhs ) )
MR_BIND_TEMPLATE( bool same( const MeshTopology & topology, const MeshTriPointT<double>& lhs, const MeshTriPointT<double> & rhs ) )

/// returns true if points a and b are located insides or on a boundary of the same triangle;
/// if true a.e and b.e are updated to have that triangle on the left
template <typename T>
[[nodiscard]] MRMESH_API bool fromSameTriangle( const MeshTopology & topology, MeshTriPointT<T> & a, MeshTriPointT<T> & b );
MR_BIND_TEMPLATE( bool fromSameTriangle( const MeshTopology & topology, MeshTriPointT<float> & a, MeshTriPointT<float> & b ) )
MR_BIND_TEMPLATE( bool fromSameTriangle( const MeshTopology & topology, MeshTriPointT<double> & a, MeshTriPointT<double> & b ) )

/// returns true if points a and b are located insides or on a boundary of the same triangle;
/// if true a.e and b.e are updated to have that triangle on the left
template <typename T>
[[nodiscard]] inline bool fromSameTriangle( const MeshTopology & topology, MeshTriPointT<T> && a, MeshTriPointT<T> && b ) { return fromSameTriangle( topology, a, b ); }
MR_BIND_TEMPLATE( bool fromSameTriangle( const MeshTopology & topology, MeshTriPointT<float> && a, MeshTriPointT<float> && b ) )
MR_BIND_TEMPLATE( bool fromSameTriangle( const MeshTopology & topology, MeshTriPointT<double> && a, MeshTriPointT<double> && b ) )

/// returns MeshTriPoint representation of given vertex with given edge field; or invalid MeshTriPoint if it is not possible
template <typename T = float>
[[nodiscard]] MRMESH_API MeshTriPointT<T> getVertexAsMeshTriPoint( const MeshTopology & topology, EdgeId e, VertId v );
MR_BIND_TEMPLATE( MeshTriPointT<float> getVertexAsMeshTriPoint<float>( const MeshTopology & topology, EdgeId e, VertId v ) )

/// \}

} // namespace MR
