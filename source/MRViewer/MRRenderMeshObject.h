#pragma once
#include "exports.h"
#include "MRMesh/MRIRenderObject.h"
#include "MRMesh/MRMeshTexture.h"
#include "MRMesh/MRBuffer.h"
#include "MRGLStaticHolder.h"
#include "MRRenderGLHelpers.h"
#include "MRRenderHelpers.h"

namespace MR
{
class MRVIEWER_CLASS RenderMeshObject : public virtual IRenderObject
{
public:
    MRVIEWER_API RenderMeshObject( const VisualObject& visObj );
    MRVIEWER_API virtual ~RenderMeshObject();

    MRVIEWER_API virtual bool render( const ModelRenderParams& params ) override;
    MRVIEWER_API virtual void renderPicker( const ModelBaseRenderParams& params, unsigned geomId ) override;
    MRVIEWER_API virtual size_t heapBytes() const override;
    MRVIEWER_API virtual size_t glBytes() const override;
    MRVIEWER_API virtual void forceBindAll() override;
protected:
    const ObjectMeshHolder* objMesh_;

    int vertPosSize_{ 0 };
    int vertNormalsSize_{ 0 };
    int vertColorsSize_{ 0 };
    int vertUVSize_{ 0 };
    int faceIndicesSize_{ 0 };
    int edgeSize_{ 0 };
    int edgeIndicesSize_{ 0 };
    int selEdgeSize_{ 0 };
    int bordersSize_{ 0 };
    int pointSize_{ 0 };
    int pointValidSize_{ 0 };
    Vector2i faceSelectionTextureSize_;
    Vector2i faceNormalsTextureSize_;
    Vector2i texturePerFaceSize_;

    MRVIEWER_API RenderBufferRef<Vector3f> loadVertPosBuffer_();
    MRVIEWER_API RenderBufferRef<Vector3f> loadVertNormalsBuffer_();
    MRVIEWER_API RenderBufferRef<Color> loadVertColorsBuffer_();
    MRVIEWER_API RenderBufferRef<UVCoord> loadVertUVBuffer_();
    MRVIEWER_API RenderBufferRef<Vector3i> loadFaceIndicesBuffer_();
    MRVIEWER_API RenderBufferRef<unsigned> loadFaceSelectionTextureBuffer_();
    MRVIEWER_API RenderBufferRef<Vector4f> loadFaceNormalsTextureBuffer_();
    MRVIEWER_API RenderBufferRef<uint8_t> loadTexturePerFaceTextureBuffer_();
    MRVIEWER_API RenderBufferRef<VertId> loadPointValidIndicesBuffer_();

    typedef unsigned int GLuint;

    GLuint edgesArrayObjId_{ 0 };
    GLuint thinEdgesArrayObjId_{ 0 };
    GlBuffer edgesIndicesBuffer_;
    GLuint borderArrayObjId_{ 0 };
    GlBuffer borderBuffer_;

    GLuint selectedEdgesArrayObjId_{ 0 };
    GlBuffer selectedEdgesBuffer_;

    GLuint meshArrayObjId_{ 0 };
    GLuint meshPickerArrayObjId_{ 0 };

    GlBuffer vertPosBuffer_;
    GlBuffer vertUVBuffer_;
    GlBuffer vertNormalsBuffer_;
    GlBuffer vertColorsBuffer_;

    GlBuffer facesIndicesBuffer_;

    GlTexture2 faceSelectionTex_;
    GlTexture2 faceColorsTex_;
    GlTexture2 facesNormalsTex_;
    GlTexture2 texturePerFace_;

    GlTexture2DArray textureArray_;

    GlTexture2 edgesTexture_;
    GlTexture2 selEdgesTexture_;
    GlTexture2 borderTexture_;
    GlTexture2 emptyVertsColorTexture_;
    GlTexture2 emptyLinesColorTexture_;
    GlTexture2 emptyScnLengthColorTexture_;

    int maxTexSize_{ 0 };
    float minSmoothLineWidth_{ 1 };

    GLuint pointsArrayObjId_{ 0 };
    GlBuffer pointValidBuffer_;
    bool dirtyPointPos_ = false;

    MRVIEWER_API virtual void renderEdges_( const ModelRenderParams& parameters, RenderModelPassMask desiredPass, GLuint vao, const Color& color, uint32_t dirtyFlag );

    MRVIEWER_API virtual void renderMeshEdges_( const ModelRenderParams& parameters, RenderModelPassMask desiredPass );
    /// returns true if mesh edges can be drawn by GL_LINES looking the same as by quads
    MRVIEWER_API bool canRenderThinMeshEdges_( RenderModelPassMask desiredPass ) const;
    /// draws mesh edges by indexed GL_LINES, it is several times faster than by quads in \ref renderMeshEdges_
    MRVIEWER_API void renderThinMeshEdges_( const ModelRenderParams& parameters );
    MRVIEWER_API virtual void renderMeshVerts_( const ModelRenderParams& parameters, RenderModelPassMask desiredPass );

    MRVIEWER_API virtual void bindMesh_( GLStaticHolder::ShaderType shaderType );

    MRVIEWER_API virtual void bindMeshPicker_();

    MRVIEWER_API virtual void bindEdges_();
    MRVIEWER_API void bindThinEdges_( GLuint shaderId );
    MRVIEWER_API virtual void bindBorders_();
    MRVIEWER_API virtual void bindSelectedEdges_();
    MRVIEWER_API virtual void bindEmptyTextures_( GLuint shaderId );
    MRVIEWER_API virtual void bindPoints_( GLStaticHolder::ShaderType shaderType );

    MRVIEWER_API virtual void drawMesh_( bool solid, ViewportId viewportId, bool picker = false ) const;

    // Create a new set of OpenGL buffer objects
    MRVIEWER_API virtual void initBuffers_();

    // Release the OpenGL buffer objects
    MRVIEWER_API virtual void freeBuffers_();

    MRVIEWER_API virtual void update_( ViewportMask mask );

    // Marks dirty buffers that need to be uploaded to OpenGL
    uint32_t dirty_{ 0 };
    // ...
    bool dirtyEdges_{ false };
    bool dirtyEdgesIndices_{ false };

#ifdef __EMSCRIPTEN__
    bool cornerMode_ = true;
#else
    bool cornerMode_ = false;
#endif
};

}
