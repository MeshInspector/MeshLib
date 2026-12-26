#pragma once

#include "MRVector3.h"
#include <cmath>

namespace MR
{

/// Single oriented point or two oppositely charged points close together, representing a mesh part (one or more triangles)
/// https://www.dgp.toronto.edu/projects/fast-winding-numbers/fast-winding-numbers-for-soups-and-clouds-siggraph-2018-barill-et-al.pdf
struct Dipole
{
    Vector3f pos;
    float area = 0;
    Vector3f dirArea;
    float rr = 0; // maximum squared distance from pos to any corner of the bounding box
    /// returns true if this dipole is good approximation for a point \p q;
    /// and adds the contribution of this dipole to the winding number at point \p q to \p addTo
    [[nodiscard]] bool addIfGoodApprox( const Vector3f& q, float betaSq, float& addTo ) const
    {
        const auto dp = pos - q;
        const auto dd = dp.lengthSq();
        if ( dd <= betaSq * rr )
            return false;
        if ( const auto d = std::sqrt( dd ); d > 0 )
            addTo += dot( dp, dirArea ) / ( d * dd );
        return true;
    }
};

static_assert( sizeof( Dipole ) == 8 * sizeof( float ) );

/// calculates the dipoles of all nodes of given AABBTree of the mesh, a leaf has one dipole for all its triangles
MRMESH_API void calcDipoles( Dipoles& dipoles, const AABBTree& tree, const Mesh& mesh );
[[nodiscard]] MRMESH_API Dipoles calcDipoles( const AABBTree& tree, const Mesh& mesh );

/// compute approximate winding number at \p q;
/// \param beta determines the precision of the approximation: the more the better, recommended value 2 or more;
/// if distance from q to the center of some triangle group is more than beta times the distance from the center to most distance triangle in the group then we use approximate formula
/// the triangles of a leaf with not good enough approximation by its dipole are summed exactly;
/// \param skipFace this triangle (if it is close to \p q) will be skipped from summation
[[nodiscard]] MRMESH_API float calcFastWindingNumber( const Dipoles& dipoles, const AABBTree& tree, const Mesh& mesh,
    const Vector3f & q, float beta, FaceId skipFace );

/// the limits of winding number in a ball
struct WindingNumberInBall
{
    float center = 0;  ///< the winding number in the center of the ball
    float maxDiff = 0; ///< maximal difference between the winding numbers in any point of the ball and in its center, if they were computed precisely

    /// the margin for the errors of fast winding number in the center and in any other point of the ball, and of its gradient;
    /// it was selected experimentally for a surface with one layer and depends only on beta, but the errors also grow with the number
    /// of overlapping layers, so for them and beta near 1 calcFastWindingNumber in some points can be on another side of the threshold
    /// than \ref isSameSide promises; the precise winding number was on the promised side in all such points found
    float approxError = 0;

    /// returns true if the winding number is on the same side of given threshold in all points of the ball, see the limitation in \ref approxError
    [[nodiscard]] bool isSameSide( float threshold ) const { return std::abs( center - threshold ) > maxDiff + approxError; }
};

/// computes approximate winding number at \p q as \ref calcFastWindingNumber does,
/// and estimates how much it can change within given radius from \p q
/// \param distToMesh the distance from \p q to the mesh, must be more than radius
[[nodiscard]] MRMESH_API WindingNumberInBall calcFastWindingNumberInBall( const Dipoles& dipoles, const AABBTree& tree, const Mesh& mesh,
    const Vector3f & q, float radius, float distToMesh, float beta );

} //namespace MR
