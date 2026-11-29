#include "MRMeshToStepSurf.hpp"
#include "MRLine3.h"
#include "MRMeshSmoothSurfaces.h"
#include "MRPlane3.h"

namespace MR
{

namespace MeshToStep
{

namespace
{

Surf toSurf( const Plane3d& plane )
{
    Surf res;
    res.a = plane.n;
    res.c = plane.n * plane.d;
    return res;
}

Surf toSurf( const Sphere3d& sphere )
{
    Surf res;
    res.type = SurfType::Sphere;
    res.c = sphere.center;
    res.r = sphere.radius;
    return res;
}

Surf toSurf( const Cylinder3d& cyl )
{
    Surf res;
    res.type = SurfType::Cyl;
    res.a = cyl.direction();
    res.c = cyl.center() - res.a * dot( cyl.center(), res.a );
    res.r = cyl.radius;
    return res;
}

Surf toSurf( const Cone3d& cone )
{
    Surf res;
    res.type = SurfType::Cone;
    res.c = cone.center();
    res.a = cone.direction();
    res.r = cone.angle;
    return res;
}

Surf toSurf( const Torus3d& torus )
{
    Surf res;
    res.type = SurfType::Torus;
    res.c = torus.center;
    res.a = torus.axis;
    res.R = torus.majorRadius;
    res.r = torus.minorRadius;
    return res;
}

Surf toSurf( const std::shared_ptr<const FittedBSplineSurface>& bs )
{
    Surf res;
    res.type = SurfType::BSpline;
    res.bs = bs;
    return res;
}

} //anonymous namespace

Surf toSurf( const SmoothSurface& s )
{
    return std::visit( []( const auto& x ) { return toSurf( x ); }, s );
}

V3 centroid( const Vector<V3>& pts )
{
    V3 res;
    for ( const auto& p : pts )
        res += p;
    return pts.empty() ? res : res / double( pts.size() );
}

} //namespace MeshToStep

} //namespace MR
