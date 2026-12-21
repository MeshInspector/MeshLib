// compiled without SLP vectorization in Clang (see CMakeLists.txt and MRMesh.vcxproj):
// it makes this function slower, https://github.com/llvm/llvm-project/issues/253696
#include "MRQuadraticForm.h"
#include <algorithm>
#include <limits>

namespace MR
{

float sumMinValue(
    const QuadraticForm3f & q0, const Vector3f & x0,
    const QuadraticForm3f & q1, const Vector3f & x1 )
{
    // with A = A0 + A1, h = ( x0 - x1 ) / 2, b = ( A0 - A1 ) * h, the minimum is c0 + c1 + h^T A h - b^T A^-1 b;
    // in double, since the cofactors and the determinant of nearly singular A are too imprecise in float
    const auto A0 = SymMatrix3d( q0.A );
    const auto A1 = SymMatrix3d( q1.A );
    const auto h = 0.5 * ( Vector3d( x0 ) - Vector3d( x1 ) );
    const auto a0h = A0 * h;
    const auto a1h = A1 * h;
    const auto b = a0h - a1h;
    double res = double( q0.c ) + double( q1.c ) + dot( h, a0h + a1h );

    // the same regularization as in sum()
    auto A = A0 + A1;
    A += SymMatrix3d::diagonal( 8 * std::numeric_limits<float>::epsilon() * A.trace() + 1e-100 ); // 1e-100 makes det > 0 even for zero forms

    // b^T A^-1 b = b^T adj(A) b / det(A); faster than by adjugate() and det(), since the determinant reuses the cofactors
    const auto cxx = A.yy * A.zz - A.yz * A.yz;
    const auto cxy = A.xz * A.yz - A.xy * A.zz;
    const auto cxz = A.xy * A.yz - A.xz * A.yy;
    const auto cyy = A.xx * A.zz - A.xz * A.xz;
    const auto cyz = A.xz * A.xy - A.xx * A.yz;
    const auto czz = A.xx * A.yy - A.xy * A.xy;
    const auto det = A.xx * cxx + A.xy * cxy + A.xz * cxz;
    res -= ( cxx * b.x * b.x + cyy * b.y * b.y + czz * b.z * b.z
        + 2 * ( cxy * b.x * b.y + cxz * b.x * b.z + cyz * b.y * b.z ) ) / det;
    return float( std::max( res, 0.0 ) );
}

} //namespace MR
