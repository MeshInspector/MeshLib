#include "MRCudaAccessor.h"
#include "MRMesh/MRPointsToMeshProjector.h"
#include "MRMesh/MRPointsProject.h"
#include "MRMesh/MRFastWindingNumber.h"
#include "MRMesh/MRAABBTree.h"
#include "MRMesh/MRMesh.h"
#include "MRMesh/MRAABBTreeMaker.h"
#include "MRMesh/MRDipole.h"

#ifndef MRVIEWER_NO_VOXELS
#include "MRVoxels/MRPointsToDistanceVolume.h"
#include "MRVoxels/MRVoxelsVolume.h"
#endif

namespace MR
{

void CudaAccessor::setCudaAvailable( bool val, int maxDriverVersion, int runtimeVersion, int computeMajor, int computeMinor )
{
    auto& inst = instance_();
    inst.isCudaAvailable_ = val;
    inst.maxDriverVersion_ = maxDriverVersion;
    inst.runtimeVersion_ = runtimeVersion;
    inst.computeMajor_ = computeMajor;
    inst.computeMinor_ = computeMinor;
}

void CudaAccessor::setCudaFreeMemoryFunc( CudaFreeMemoryFunc freeMemFunc )
{
    instance_().freeMemFunc_ = freeMemFunc;
}

void CudaAccessor::setCudaFastWindingNumberConstructor( CudaFwnConstructor fwnCtor )
{
    instance_().fwnCtor_ = fwnCtor;
}

void CudaAccessor::setCudaMeshProjectorConstructor( CudaMeshProjectorConstructor mpCtor )
{
    instance_().mpCtor_ = mpCtor;
}

void CudaAccessor::setCudaPointsProjectorConstructor( CudaPointsProjectorConstructor ppCtor )
{
    instance_().ppCtor_ = ppCtor;
}

#ifndef MRVIEWER_NO_VOXELS
void CudaAccessor::setCudaComputePointsToDistanceVolumeConstructor( CudaComputePointsToDistanceVolumeConstructor cpdvCtor )
{
    instance_().cpdvCtor_ = std::move( cpdvCtor );
}

void CudaAccessor::setCudaComputeToolDistanceConstructor( CudaComputeToolDistanceConstructor ctdCtor )
{
    instance_().ctdCtor_ = std::move( ctdCtor );
}
#endif

bool CudaAccessor::isCudaSupportedByPlarform()
{
#if defined(__APPLE__) || defined(__EMSCRIPTEN__)
    return false;
#else
    return true;
#endif
}

bool CudaAccessor::isCudaAvailable()
{
    auto& inst = instance_();
    return inst.isCudaAvailable_;
}

int CudaAccessor::getCudaMaxDriverSupportedVersion()
{
    return instance_().maxDriverVersion_;
}

int CudaAccessor::getCudaRuntimeVersion()
{
    return instance_().runtimeVersion_;
}

int CudaAccessor::getComputeCapabilityMajor()
{
    return instance_().computeMajor_;
}

int CudaAccessor::getComputeCapabilityMinor()
{
    return instance_().computeMinor_;
}

// The CUDA functors below are registered whether or not CUDA turned out to be usable, so every
// getter checks availability itself: otherwise the plugins' capability checks call into CUDA on a
// machine with no driver, and each call logs an error that reads as an outdated driver.
size_t CudaAccessor::getCudaFreeMemory()
{
    auto& inst = instance_();
    if ( !inst.isCudaAvailable_ || !inst.freeMemFunc_ )
        return 0;
    return inst.freeMemFunc_();
}

std::unique_ptr<IFastWindingNumber> CudaAccessor::getCudaFastWindingNumber( const Mesh& mesh )
{
    auto& inst = instance_();
    if ( !inst.isCudaAvailable_ || !inst.fwnCtor_ )
        return {};
    return inst.fwnCtor_( mesh );
}

std::function<std::shared_ptr<IFastWindingNumber>( const Mesh& )> CudaAccessor::getCudaFastWindingNumberFactory()
{
    auto& inst = instance_();
    if ( !inst.isCudaAvailable_ || !inst.fwnCtor_ )
        return {};
    return [ctor = inst.fwnCtor_] ( const Mesh& mesh ) { return std::shared_ptr<IFastWindingNumber>( ctor( mesh ) ); };
}

std::unique_ptr<IPointsToMeshProjector> CudaAccessor::getCudaPointsToMeshProjector()
{
    auto& inst = instance_();
    if ( !inst.isCudaAvailable_ || !inst.mpCtor_ )
        return {};
    return inst.mpCtor_();
}

std::unique_ptr<MR::IPointsProjector> CudaAccessor::getCudaPointsProjector()
{
    auto& inst = instance_();
    if ( !inst.isCudaAvailable_ || !inst.ppCtor_ )
        return {};
    return inst.ppCtor_();
}

#ifndef MRVIEWER_NO_VOXELS
std::unique_ptr<IComputePointsToDistanceVolume> CudaAccessor::getCudaComputePointsToDistanceVolume()
{
    auto& inst = instance_();
    if ( !inst.isCudaAvailable_ || !inst.cpdvCtor_ )
        return {};

    return inst.cpdvCtor_();
}

std::unique_ptr<IComputeToolDistance> CudaAccessor::getCudaComputeToolDistance()
{
    auto& inst = instance_();
    if ( !inst.isCudaAvailable_ || !inst.ctdCtor_ )
        return {};

    return inst.ctdCtor_();
}
#endif

size_t CudaAccessor::fastWindingNumberMeshMemory( const Mesh& mesh )
{
    const size_t numFaces = mesh.topology.numValidFaces();
    const size_t treeNodesSize = 2 * numFaces / 3 + 1; // AABBTree has at most 2 nodes per 3 triangles (leaves of 2 and 3 when halving 5)
    size_t memoryAmount = treeNodesSize * sizeof( Dipole );
    memoryAmount += mesh.points.size() * sizeof( Vector3f );
    // every internal node has at least 2 children, and every leaf has MaxLeafTris slots for at least 2 triangles (if the mesh has more than 1)
    memoryAmount += ( treeNodesSize / 2 + 1 ) * sizeof( AABBTree::SimdNode );
    memoryAmount += ( numFaces / 2 + 1 ) * AABBTree::MaxLeafTris * sizeof( AABBTree::LeafTri );
    memoryAmount += mesh.topology.faceSize() * sizeof( Vector3i );
    return memoryAmount;
}

size_t CudaAccessor::fromGridMemory( const Mesh& mesh, const Vector3i& dims )
{
    constexpr size_t cMinLayerCount = 10;
    return
        fastWindingNumberMeshMemory( mesh )
        + std::min( (size_t)dims.z, cMinLayerCount ) * dims.x * dims.y * sizeof( float );
}

size_t CudaAccessor::fromVectorMemory( const Mesh& mesh, size_t inputSize )
{
    constexpr size_t cMinCudaBufferSize = 1 << 24; // 16 MiB
    return
        fastWindingNumberMeshMemory( mesh )
        + std::min( inputSize * ( sizeof( float ) + sizeof( Vector3f ) ), cMinCudaBufferSize );
}

size_t CudaAccessor::selfIntersectionsMemory( const Mesh& mesh )
{
    constexpr size_t cMinCudaBufferSize = 1 << 24; // 16 MiB
    return
        fastWindingNumberMeshMemory( mesh )
        + std::min( mesh.topology.faceSize() * sizeof( float ), cMinCudaBufferSize );
}

CudaAccessor& CudaAccessor::instance_()
{
    static CudaAccessor instance;
    return instance;
}

}