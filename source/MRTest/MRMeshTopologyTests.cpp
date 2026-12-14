#include <MRMesh/MRMeshTopology.h>
#include <gtest/gtest.h>

namespace MR
{

TEST( MRMesh, splitEdge )
{
    MeshTopology topology;
    EdgeId a = topology.makeEdge();
    EdgeId b = topology.makeEdge();
    EdgeId c = topology.makeEdge();
    EdgeId d = topology.makeEdge();
    topology.splice( b, a.sym() );
    topology.splice( c, b.sym() );
    topology.splice( d, c.sym() );
    topology.splice( a, d.sym() );
    EXPECT_TRUE( topology.isLeftQuad( a ) );
    EXPECT_TRUE( topology.isLeftQuad( a.sym() ) );
    topology.setLeft( a, topology.addFaceId() );
    EdgeId a0 = topology.splitEdge( a );
    EXPECT_TRUE( topology.isLeftTri( a0 ) );
    EXPECT_TRUE( topology.isLeftQuad( a ) );
    EXPECT_EQ( topology.getLeftDegree( a.sym() ), 5 );
    EdgeId a1 = topology.splitEdge( a.sym() );
    EXPECT_TRUE( topology.isLeftTri( a1.sym() ) );
    EXPECT_TRUE( topology.isLeftQuad( a ) );
    EXPECT_EQ( topology.getLeftDegree( a.sym() ), 6 );
}

TEST( MRMesh, ResumeUpdatingValids )
{
    // a quad face with its vertices
    MeshTopology topology;
    EdgeId a = topology.makeEdge();
    EdgeId b = topology.makeEdge();
    EdgeId c = topology.makeEdge();
    EdgeId d = topology.makeEdge();
    topology.splice( b, a.sym() );
    topology.splice( c, b.sym() );
    topology.splice( d, c.sym() );
    topology.splice( a, d.sym() );
    for ( auto e : { a, b, c, d } )
        topology.setOrg( e, topology.addVertId() );
    topology.setLeft( a, topology.addFaceId() );

    topology.stopUpdatingValids();
    const VertId firstNewVert( topology.vertSize() );
    const FaceId firstNewFace( topology.faceSize() );
    topology.splitEdge( a ); // a new vertex, and the quad split in a triangle and a quad
    topology.setLeft( a.sym(), topology.addFaceId() ); // the pentagon on the other side
    auto recomputed = topology;
    recomputed.computeValidsFromEdges();
    topology.resumeUpdatingValids( firstNewVert, firstNewFace );

    EXPECT_TRUE( topology.updatingValids() );
    EXPECT_EQ( topology.numValidVerts(), 5 );
    EXPECT_EQ( topology.numValidFaces(), 3 );
    EXPECT_EQ( topology.getValidVerts(), recomputed.getValidVerts() );
    EXPECT_EQ( topology.getValidFaces(), recomputed.getValidFaces() );
    EXPECT_TRUE( topology.checkValidity() );
}

} //namespace MR
