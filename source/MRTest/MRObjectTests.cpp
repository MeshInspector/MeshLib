#include "MRMesh/MRObject.h"
#include <gtest/gtest.h>

namespace MR
{

TEST( MRMesh, DataModelRemoveChild )
{
    auto child2 = std::make_shared<Object>();
    Object root;
    {
        EXPECT_EQ( root.children().size(), 0 );

        auto child1 = std::make_shared<Object>();
        EXPECT_TRUE( root.addChild( child1 ) );
        EXPECT_FALSE( root.addChild( child1 ) );
        EXPECT_EQ( &root, child1->parent() );
        EXPECT_EQ( root.children().size(), 1 );


        EXPECT_TRUE( child1->addChild( child2 ) );
        EXPECT_FALSE( child1->addChild( child2 ) );
        EXPECT_EQ( child1.get(), child2->parent() );
        EXPECT_EQ( child1->children().size(), 1 );

        EXPECT_TRUE( root.removeChild( child1 ) );
        EXPECT_FALSE( root.removeChild( child1 ) );
        EXPECT_EQ( nullptr, child1->parent() );
        EXPECT_EQ( root.children().size(), 0 );
    }

    auto parent = child2->parent();
    EXPECT_EQ( parent, nullptr );
}

TEST( MRMesh, ObjectChangeLengthUnits )
{
    Object obj;
    const AffineXf3f xf( Matrix3f::rotation( Vector3f::plusZ(), 1.f ), Vector3f( 0.01f, 0.02f, 0.03f ) );
    obj.setXf( xf );
    obj.changeLengthUnits( 1000 );
    EXPECT_NEAR( ( obj.xf().b - 1000.f * xf.b ).length(), 0, 1e-4f );
    for ( int i = 0; i < 3; ++i )
        EXPECT_NEAR( ( obj.xf().A[i] - 1000.f * xf.A[i] ).length(), 0, 1e-3f );
}

} //namespace MR
