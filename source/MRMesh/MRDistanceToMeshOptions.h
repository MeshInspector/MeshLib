#pragma once

#include "MRSignDetectionMode.h"
#include <algorithm>
#include <cfloat>

namespace MR
{

/// options determining computation of distance from a point to a mesh
struct DistanceToMeshOptions
{
    /// minimum signed distance from a point to mesh to be computed precisely (negative distances are inside the mesh);
    /// for the band of given half-width around the surface, set both minDist = -halfWidth and maxDist = halfWidth;
    /// if the distance is computed without sign, then negative minDist is the same as zero
    float minDist{ -FLT_MAX };

    /// maximum signed distance from a point to mesh to be computed precisely
    float maxDist{ FLT_MAX };

    /// what to do if actual distance is outside [minDist, maxDist] range (where the limit with larger absolute value is excluded):
    /// true - return std::nullopt for std::optional<float> or NaN for float,
    /// false - return approximate value of the distance (with correct sign in case of SignDetectionMode::HoleWindingRule);
    /// please note that in HoleWindingRule the sign can change even for too small or too large distances,
    /// so if you would like to get closed mesh from marching cubes, set false here
    bool nullOutsideMinMax = true;

    /// only for SignDetectionMode::HoleWindingRule:
    /// positive distance if winding number below or equal this threshold;
    /// ideal threshold: 0.5 for closed meshes; 0.0 for planar meshes
    float windingNumberThreshold = 0.5f;

    /// only for SignDetectionMode::HoleWindingRule:
    /// determines the precision of fast approximation: the more the better, minimum value is 1
    float windingNumberBeta = 2;

    /// minimum squared distance among all signed distances in [minDist, maxDist] range
    [[nodiscard]] float minDistSq() const
    {
        const auto d = std::max( { minDist, -maxDist, 0.0f } );
        return std::min( d * d, FLT_MAX ); // no infinity
    }

    /// maximum squared distance among all signed distances in [minDist, maxDist] range
    [[nodiscard]] float maxDistSq() const
    {
        const auto d = std::max( { -minDist, maxDist, 0.0f } );
        return std::min( d * d, FLT_MAX ); // no infinity
    }
};

/// options determining computation of signed distance from a point to a mesh
struct SignedDistanceToMeshOptions : DistanceToMeshOptions
{
    /// the method to compute distance sign
    SignDetectionMode signMode{ SignDetectionMode::ProjectionNormal };
};

} //namespace MR
