using System;
using System.IO;
using NUnit.Framework;
using static MR;

namespace MRTest
{
    [TestFixture]
    internal class OffsetTests
    {
        [Test]
        public void TestOffsets()
        {
            var mesh = makeCube(Vector3f.diagonal(1), Vector3f.diagonal(-0.5f));

            var parameters = new OffsetParameters();
            parameters.voxelSize = suggestVoxelSize(mesh, 8000);

            // the surface of 0.5 offset passes exactly via voxel centers, where the number of points depends on rounding errors
            var offset = offsetMesh(mesh, 0.49f, parameters);
            Assert.That( offset.points.size() == 8720 );

            offset = mcOffsetMesh(mesh, 0.49f, parameters);
            Assert.That( offset.points.size() == 8718 );

            offset = doubleOffsetMesh(mesh, 0.5f, -0.5f, parameters);
            Assert.That( offset.points.size() == 2408 );

            var sharpParameters = new SharpOffsetParameters();
            sharpParameters.voxelSize = suggestVoxelSize(mesh, 8000);

            offset = sharpOffsetMesh(mesh, 0.49f, sharpParameters);
            Assert.That( offset.points.size() == 8718 );

            var generalParameters = new GeneralOffsetParameters();
            generalParameters.voxelSize = suggestVoxelSize(mesh, 8000);

            offset = generalOffsetMesh(mesh, 0.49f, generalParameters);
            Assert.That( offset.points.size() == 8718 );
        }

        [Test]
        public void TestThickenMesh()
        {
            var mesh = makeCube(Vector3f.diagonal(1), Vector3f.diagonal(-0.5f));

            var parameters = new GeneralOffsetParameters();
            parameters.voxelSize = suggestVoxelSize(mesh, 8000);

            var offset = thickenMesh(mesh, 0.49f, parameters);

            Assert.That( offset.points.size() == 8726 );
        }
    }
}
