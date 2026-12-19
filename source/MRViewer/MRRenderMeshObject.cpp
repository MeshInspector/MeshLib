#include "MRRenderMeshObject.h"
#include "MRMesh/MRObjectMesh.h"
#include "MRMesh/MRTimer.h"
#include "MRMesh/MRMesh.h"
#include "MRMesh/MRBitSet.h"
#include "MRMesh/MRMeshNormals.h"
#include "MRGLMacro.h"
#include "MRRenderGLHelpers.h"
#include "MRRenderHelpers.h"
#include "MRViewer.h"
#include "MRGladGlfw.h"
#include "MRPch/MRTBB.h"
#include "MRMesh/MRRegionBoundary.h"
#include "MRMesh/MRMatrix4.h"
#include "MRMesh/MRPlane3.h"
#include "MRMesh/MRSceneSettings.h"
#include "MRViewer/MRRenderDefaultObjects.h"
#include "MRMesh/MRParallelFor.h"

namespace MR
{

/// enables culling of back faces if the object requests it in the viewport; the caller disables GL_CULL_FACE after drawing
static void enableBackFacesCulling( const ObjectMeshHolder& objMesh, const ModelBaseRenderParams& params )
{
    if ( !objMesh.getVisualizeProperty( MeshVisualizePropertyType::CullBackFaces, params.viewportId ) )
        return;
    GL_EXEC( glEnable( GL_CULL_FACE ) );
    // mirroring model transformation swaps front and back faces as in the shader
    GL_EXEC( glCullFace( params.modelMatrix.det() < 0.0f ? GL_FRONT : GL_BACK ) );
}

RenderMeshObject::RenderMeshObject( const VisualObject& visObj )
{
    objMesh_ = dynamic_cast< const ObjectMeshHolder* >( &visObj );
    assert( objMesh_ );
    if ( Viewer::constInstance()->isGLInitialized() )
        initBuffers_();
}

RenderMeshObject::~RenderMeshObject()
{
    freeBuffers_();
}

bool RenderMeshObject::render( const ModelRenderParams& renderParams )
{
    MR_TIMER;
    bool depthTest = objMesh_->getVisualizeProperty( VisualizeMaskType::DepthTest, renderParams.viewportId );
    // the shader discards fully transparent fragments, so a fully transparent color needs no transparent pass, except:
    // a texture is composited over the colors on both sides, so their alpha < 255 lets translucent texels through;
    // a color map fully replaces the front color, then its alpha < 255 is the way to request the transparent pass for translucent map colors
    const bool textured = objMesh_->getVisualizeProperty( MeshVisualizePropertyType::Texture, renderParams.viewportId ) || objMesh_->hasAncillaryTexture();
    const bool solidFront = !textured && objMesh_->getColoringType() == ColoringType::SolidColor;
    const auto front = objMesh_->getFrontColor( objMesh_->isSelected(), renderParams.viewportId );
    const auto back = objMesh_->getBackColor( renderParams.viewportId );
    RenderModelPassMask desiredPass =
        !depthTest ? RenderModelPassMask::NoDepthTest :
        ( objMesh_->getGlobalAlpha( renderParams.viewportId ) < 255
            || ( solidFront ? front.isTranslucent() : front.a < 255 )
            || ( ( textured ? back.a < 255 : back.isTranslucent() )
                && !objMesh_->getVisualizeProperty( MeshVisualizePropertyType::CullBackFaces, renderParams.viewportId ) ) ) ? RenderModelPassMask::Transparent :
        RenderModelPassMask::Opaque;
    if ( !bool( renderParams.passMask & desiredPass ) )
        return false; // Nothing to draw in this pass.

    if ( !Viewer::constInstance()->isGLInitialized() )
    {
        objMesh_->resetDirty();
        return false;
    }

    GLStaticHolder::ShaderType shaderType = GLStaticHolder::Mesh;
    if ( desiredPass == RenderModelPassMask::Transparent )
        shaderType = GLStaticHolder::getTransparentMeshShader( renderParams.transparencyMode );

    update_( renderParams.viewportId );

    objectPreRenderSetup( renderParams.transparencyMode, desiredPass, depthTest );

    // Initialize uniform
    GL_EXEC( glViewport( ( GLsizei )renderParams.viewport.x, ( GLsizei )renderParams.viewport.y,
        ( GLsizei )renderParams.viewport.z, ( GLsizei )renderParams.viewport.w ) );

    bindMesh_( shaderType );

    auto shader = GLStaticHolder::getShaderId( shaderType );

    if ( shaderType == GLStaticHolder::DepthPeelMesh )
        bindDepthPeelingTextures( shader, renderParams.transparencyMode, GL_TEXTURE5 );

    // Send transformations to the GPU
    GL_EXEC( glUniformMatrix4fv( glGetUniformLocation( shader, "model" ), 1, GL_TRUE, renderParams.modelMatrix.data() ) );
    GL_EXEC( glUniformMatrix4fv( glGetUniformLocation( shader, "view" ), 1, GL_TRUE, renderParams.viewMatrix.data() ) );
    GL_EXEC( glUniformMatrix4fv( glGetUniformLocation( shader, "proj" ), 1, GL_TRUE, renderParams.projMatrix.data() ) );
    if ( renderParams.normMatrixPtr )
    {
        GL_EXEC( glUniformMatrix4fv( glGetUniformLocation( shader, "normal_matrix" ), 1, GL_TRUE, renderParams.normMatrixPtr->data() ) );
    }

    GL_EXEC( glUniform1i( glGetUniformLocation( shader, "onlyOddFragments" ), objMesh_->getVisualizeProperty( MeshVisualizePropertyType::OnlyOddFragments, renderParams.viewportId ) ) );
    GL_EXEC( glUniform1i( glGetUniformLocation( shader, "mirrored" ), renderParams.modelMatrix.det() < 0.0f ) );
    GL_EXEC( glUniform1i( glGetUniformLocation( shader, "enableShading" ), objMesh_->getVisualizeProperty( MeshVisualizePropertyType::EnableShading, renderParams.viewportId ) ) );
    GL_EXEC( glUniform1i( glGetUniformLocation( shader, "flatShading" ), objMesh_->getVisualizeProperty( MeshVisualizePropertyType::FlatShading, renderParams.viewportId ) ) );
    GL_EXEC( glUniform1i( glGetUniformLocation( shader, "perVertColoring" ), objMesh_->getColoringType() == ColoringType::VertsColorMap ) );
    GL_EXEC( glUniform1i( glGetUniformLocation( shader, "perFaceColoring" ), objMesh_->getColoringType() == ColoringType::FacesColorMap ) );

    GL_EXEC( glUniform1i( glGetUniformLocation( shader, "useClippingPlane" ), objMesh_->globalClippedByPlane( renderParams.viewportId ) ) );
    GL_EXEC( glUniform4f( glGetUniformLocation( shader, "clippingPlane" ),
        renderParams.clipPlane.n.x, renderParams.clipPlane.n.y,
        renderParams.clipPlane.n.z, renderParams.clipPlane.d ) );

    auto fixed_colori = GL_EXEC( glGetUniformLocation( shader, "fixed_color" ) );
    GL_EXEC( glUniform1f( glGetUniformLocation( shader, "specExp" ), objMesh_->getShininess() ) );
    GL_EXEC( glUniform1f( glGetUniformLocation( shader, "specularStrength" ), objMesh_->getSpecularStrength() ) );
    float ambient = objMesh_->getAmbientStrength() * ( objMesh_->isSelected() ? SceneSettings::get( SceneSettings::FloatType::AmbientCoefSelectedObj ) : 1.0f );
    GL_EXEC( glUniform1f( glGetUniformLocation( shader, "ambientStrength" ), ambient ) );
    GL_EXEC( glUniform1f( glGetUniformLocation( shader, "globalAlpha" ), objMesh_->getGlobalAlpha( renderParams.viewportId ) / 255.0f ) );
    GL_EXEC( glUniform3fv( glGetUniformLocation( shader, "ligthPosEye" ), 1, &renderParams.lightPos.x ) );
    GL_EXEC( glUniform4f( fixed_colori, 0.0, 0.0, 0.0, 0.0 ) );

    const auto mainColor = Vector4f( front );
    GL_EXEC( glUniform4f( glGetUniformLocation( shader, "mainColor" ), mainColor[0], mainColor[1], mainColor[2], mainColor[3] ) );
    GL_EXEC( glUniform1i( glGetUniformLocation( shader, "showSelFaces" ), objMesh_->getVisualizeProperty( MeshVisualizePropertyType::SelectedFaces, renderParams.viewportId ) ) );
    const auto selectionColor = Vector4f( objMesh_->getSelectedFacesColor( renderParams.viewportId ) );
    const auto backColor = Vector4f( back );
    const auto selectionBackfacesColor = Vector4f( backColor.x * selectionColor.x, backColor.y * selectionColor.y, backColor.z * selectionColor.z, backColor.w * selectionColor.w );
    GL_EXEC( glUniform4f( glGetUniformLocation( shader, "selectionColor" ), selectionColor[0], selectionColor[1], selectionColor[2], selectionColor[3] ) );
    GL_EXEC( glUniform4f( glGetUniformLocation( shader, "selBackColor" ), selectionBackfacesColor[0], selectionBackfacesColor[1], selectionBackfacesColor[2], selectionBackfacesColor[3] ) );

    // Render fill
    if ( objMesh_->getVisualizeProperty( MeshVisualizePropertyType::Faces, renderParams.viewportId ) )
    {
        GL_EXEC( glUniform4f( glGetUniformLocation( shader, "backColor" ), backColor[0], backColor[1], backColor[2], backColor[3] ) );

        // Texture
        GL_EXEC( glUniform1i( glGetUniformLocation( shader, "useTexture" ), textured ) );

        GL_EXEC( glDepthFunc( getDepthFunctionLess( renderParams.depthFunction ) ) );
        enableBackFacesCulling( *objMesh_, renderParams );
        drawMesh_( true, renderParams.viewportId );
        GL_EXEC( glDisable( GL_CULL_FACE ) );
        GL_EXEC( glDepthFunc( getDepthFunctionLess( DepthFunction::Default ) ) );
    }
    // Render wireframe
    if ( objMesh_->getVisualizeProperty( MeshVisualizePropertyType::Edges, renderParams.viewportId ) )
        renderMeshEdges_( renderParams, desiredPass );
    if ( objMesh_->getVisualizeProperty( MeshVisualizePropertyType::BordersHighlight, renderParams.viewportId ) )
        renderEdges_( renderParams, desiredPass, borderArrayObjId_, objMesh_->getBordersColor( renderParams.viewportId ), DIRTY_BORDER_LINES );
    if ( objMesh_->getVisualizeProperty( MeshVisualizePropertyType::SelectedEdges, renderParams.viewportId ) )
        renderEdges_( renderParams, desiredPass, selectedEdgesArrayObjId_, objMesh_->getSelectedEdgesColor( renderParams.viewportId ), DIRTY_EDGES_SELECTION );
    // Render vertices
    if ( objMesh_->getVisualizeProperty( MeshVisualizePropertyType::Points, renderParams.viewportId ) )
        renderMeshVerts_( renderParams, desiredPass );

    objectPostRenderSetup( renderParams.transparencyMode, desiredPass, depthTest );

    return true;
}

void RenderMeshObject::renderPicker( const ModelBaseRenderParams& parameters, unsigned geomId )
{
    MR_TIMER;
    if ( !Viewer::constInstance()->isGLInitialized() )
    {
        objMesh_->resetDirty();
        return;
    }
    update_( parameters.viewportId );

    GL_EXEC( glViewport( ( GLsizei )0, ( GLsizei )0, ( GLsizei )parameters.viewport.z, ( GLsizei )parameters.viewport.w ) );

    bindMeshPicker_();
#ifdef __EMSCRIPTEN__
    auto shader = GLStaticHolder::getShaderId( GLStaticHolder::Picker );
#else
    auto shader = GLStaticHolder::getShaderId( GLStaticHolder::MeshDesktopPicker );
#endif

    GL_EXEC( glUniformMatrix4fv( glGetUniformLocation( shader, "model" ), 1, GL_TRUE, parameters.modelMatrix.data() ) );
    GL_EXEC( glUniformMatrix4fv( glGetUniformLocation( shader, "view" ), 1, GL_TRUE, parameters.viewMatrix.data() ) );
    GL_EXEC( glUniformMatrix4fv( glGetUniformLocation( shader, "proj" ), 1, GL_TRUE, parameters.projMatrix.data() ) );

    GL_EXEC( glUniform1ui( glGetUniformLocation( shader, "primBucketSize" ), 3 ) );

    GL_EXEC( glUniform1i( glGetUniformLocation( shader, "useClippingPlane" ), objMesh_->globalClippedByPlane( parameters.viewportId ) ) );
    GL_EXEC( glUniform4f( glGetUniformLocation( shader, "clippingPlane" ),
        parameters.clipPlane.n.x, parameters.clipPlane.n.y, parameters.clipPlane.n.z, parameters.clipPlane.d ) );
    GL_EXEC( glUniform1ui( glGetUniformLocation( shader, "uniGeomId" ), geomId ) );

    GL_EXEC( glDepthFunc( getDepthFunctionLess( parameters.depthFunction ) ) );
    enableBackFacesCulling( *objMesh_, parameters );
    drawMesh_( true, parameters.viewportId, true );
    GL_EXEC( glDisable( GL_CULL_FACE ) );
    GL_EXEC( glDepthFunc( getDepthFunctionLess( DepthFunction::Default ) ) );
}

size_t RenderMeshObject::heapBytes() const
{
    return 0;
}

size_t RenderMeshObject::glBytes() const
{
    return borderBuffer_.size()
        + selectedEdgesBuffer_.size()
        + vertPosBuffer_.size()
        + vertUVBuffer_.size()
        + vertNormalsBuffer_.size()
        + vertColorsBuffer_.size()
        + facesIndicesBuffer_.size()
        + edgesIndicesBuffer_.size()
        + textureArray_.size()
        + faceSelectionTex_.size()
        + faceSelectionTex_.size()
        + facesNormalsTex_.size()
        + edgesTexture_.size()
        + selEdgesTexture_.size()
        + borderTexture_.size()
        + pointValidBuffer_.size();
}

void RenderMeshObject::forceBindAll()
{
    update_( ViewportMask::all() );
    bindMesh_( GLStaticHolder::Mesh );
    bindEdges_();
    bindSelectedEdges_();
    bindBorders_();
    bindPoints_( GLStaticHolder::Points );
}

void RenderMeshObject::renderEdges_( const ModelRenderParams& renderParams, RenderModelPassMask desiredPass, GLuint vao, const Color& colorChar, uint32_t dirtyFlag )
{
    // Send lines data to GL, install lines properties
    GL_EXEC( glBindVertexArray( vao ) );

    auto shaderType = GLStaticHolder::Lines;
    if ( desiredPass == RenderModelPassMask::Transparent )
        shaderType = GLStaticHolder::getTransparentLinesShader( renderParams.transparencyMode );

    auto shader = GLStaticHolder::getShaderId( shaderType );

    GL_EXEC( glUseProgram( shader ) );
    GL_EXEC( glActiveTexture( GL_TEXTURE0 ) );
    int size = 0;
    switch ( dirtyFlag )
    {
    case DIRTY_BORDER_LINES:
        bindBorders_();
        size = bordersSize_;
        break;
    case DIRTY_EDGES_SELECTION:
        bindSelectedEdges_();
        size = selEdgeSize_;
        break;
    default:
        break;
    }
    GL_EXEC( glUniform1i( glGetUniformLocation( shader, "vertices" ), 0 ) );
    bindEmptyTextures_( shader );

    if ( shaderType == GLStaticHolder::DepthPeelLines )
        bindDepthPeelingTextures( shader, renderParams.transparencyMode, GL_TEXTURE4 );

    GL_EXEC( glUniformMatrix4fv( glGetUniformLocation( shader, "view" ), 1, GL_TRUE, renderParams.viewMatrix.data() ) );
    GL_EXEC( glUniformMatrix4fv( glGetUniformLocation( shader, "proj" ), 1, GL_TRUE, renderParams.projMatrix.data() ) );
    GL_EXEC( glUniformMatrix4fv( glGetUniformLocation( shader, "model" ), 1, GL_TRUE, renderParams.modelMatrix.data() ) );

    GL_EXEC( glUniform4f( glGetUniformLocation( shader, "viewport" ),
        float( renderParams.viewport.x ), float( renderParams.viewport.y ),
        float( renderParams.viewport.z ), float( renderParams.viewport.w ) ) );
    GL_EXEC( glUniform1f( glGetUniformLocation( shader, "width" ), objMesh_->getEdgeWidth() * 5 ) );

    GL_EXEC( glUniform1i( glGetUniformLocation( shader, "perVertColoring" ), false ) );
    GL_EXEC( glUniform1i( glGetUniformLocation( shader, "perLineColoring" ), false ) );
    GL_EXEC( glUniform1i( glGetUniformLocation( shader, "dashed" ), false ) );
    GL_EXEC( glUniform1i( glGetUniformLocation( shader, "dashPattern" ), 0 ) );


    GL_EXEC( glUniform1i( glGetUniformLocation( shader, "useClippingPlane" ), objMesh_->globalClippedByPlane( renderParams.viewportId ) ) );
    GL_EXEC( glUniform4f( glGetUniformLocation( shader, "clippingPlane" ),
        renderParams.clipPlane.n.x, renderParams.clipPlane.n.y, renderParams.clipPlane.n.z, renderParams.clipPlane.d ) );

    // colors
    auto color = Vector4f( colorChar );
    GL_EXEC( glUniform4f( glGetUniformLocation( shader, "mainColor" ),
        color[0], color[1], color[2], color[3] ) );

    GL_EXEC( glUniform1f( glGetUniformLocation( shader, "globalAlpha" ), objMesh_->getGlobalAlpha( renderParams.viewportId ) / 255.0f ) );

    getViewerInstance().incrementThisFrameGLPrimitivesCount( Viewer::GLPrimitivesType::TriangleArraySize, 2 * size );

    GL_EXEC( glDepthFunc( getDepthFunctionLEqual( renderParams.depthFunction ) ) );
    GL_EXEC( glDrawArrays( GL_TRIANGLES, 0, size * 6 ) );
    GL_EXEC( glDepthFunc( getDepthFunctionLess( DepthFunction::Default ) ) );

    dirty_ &= ~dirtyFlag;
}

bool RenderMeshObject::canRenderThinMeshEdges_( [[maybe_unused]] RenderModelPassMask desiredPass ) const
{
#ifdef __EMSCRIPTEN__
    return false; // WebGL always draws lines at least one pixel wide
#else
    // in corner mode vertex buffer is not indexed by VertId
    if ( cornerMode_ || desiredPass == RenderModelPassMask::Transparent )
        return false;
    // wider lines are not supported everywhere
    const auto width = objMesh_->getEdgeWidth();
    if ( width < minSmoothLineWidth_ || width > 1 )
        return false;
    // only multisampled lines are rasterized as rectangles of given width
    GLint samples = 0;
    GL_EXEC( glGetIntegerv( GL_SAMPLES, &samples ) );
    return samples > 1 && glIsEnabled( GL_MULTISAMPLE );
#endif
}

void RenderMeshObject::renderThinMeshEdges_( const ModelRenderParams& renderParams )
{
    auto shader = GLStaticHolder::getShaderId( GLStaticHolder::MeshEdges );
    bindThinEdges_( shader );

    GL_EXEC( glUniformMatrix4fv( glGetUniformLocation( shader, "model" ), 1, GL_TRUE, renderParams.modelMatrix.data() ) );
    GL_EXEC( glUniformMatrix4fv( glGetUniformLocation( shader, "view" ), 1, GL_TRUE, renderParams.viewMatrix.data() ) );
    GL_EXEC( glUniformMatrix4fv( glGetUniformLocation( shader, "proj" ), 1, GL_TRUE, renderParams.projMatrix.data() ) );

    GL_EXEC( glUniform1i( glGetUniformLocation( shader, "useClippingPlane" ), objMesh_->globalClippedByPlane( renderParams.viewportId ) ) );
    GL_EXEC( glUniform4f( glGetUniformLocation( shader, "clippingPlane" ),
        renderParams.clipPlane.n.x, renderParams.clipPlane.n.y, renderParams.clipPlane.n.z, renderParams.clipPlane.d ) );

    const auto color = Vector4f( objMesh_->getEdgesColor( renderParams.viewportId ) );
    GL_EXEC( glUniform4f( glGetUniformLocation( shader, "mainColor" ), color[0], color[1], color[2], color[3] ) );
    GL_EXEC( glUniform1f( glGetUniformLocation( shader, "globalAlpha" ), objMesh_->getGlobalAlpha( renderParams.viewportId ) / 255.0f ) );

    getViewerInstance().incrementThisFrameGLPrimitivesCount( Viewer::GLPrimitivesType::LineElementsNum, edgeIndicesSize_ );

    GL_EXEC( glLineWidth( objMesh_->getEdgeWidth() ) );
    GL_EXEC( glDepthFunc( getDepthFunctionLess( renderParams.depthFunction ) ) );
    GL_EXEC( glDrawElements( GL_LINES, 2 * edgeIndicesSize_, GL_UNSIGNED_INT, nullptr ) );
    GL_EXEC( glDepthFunc( getDepthFunctionLess( DepthFunction::Default ) ) );
    GL_EXEC( glLineWidth( 1.0f ) );
}

void RenderMeshObject::renderMeshEdges_( const ModelRenderParams& renderParams, RenderModelPassMask desiredPass )
{
    if ( canRenderThinMeshEdges_( desiredPass ) )
    {
        renderThinMeshEdges_( renderParams );
        return;
    }

    // Send lines data to GL, install lines properties
    GL_EXEC( glBindVertexArray( edgesArrayObjId_ ) );

    auto shaderType = GLStaticHolder::Lines;
    if ( desiredPass == RenderModelPassMask::Transparent )
        shaderType = GLStaticHolder::getTransparentLinesShader( renderParams.transparencyMode );

    auto shader = GLStaticHolder::getShaderId( shaderType );

    GL_EXEC( glUseProgram( shader ) );

    // Positions
    GL_EXEC( glActiveTexture( GL_TEXTURE0 ) );
    bindEdges_();
    GL_EXEC( glUniform1i( glGetUniformLocation( shader, "vertices" ), 0 ) );
    bindEmptyTextures_( shader );

    if ( shaderType == GLStaticHolder::DepthPeelLines )
        bindDepthPeelingTextures( shader, renderParams.transparencyMode, GL_TEXTURE4 );

    GL_EXEC( glUniformMatrix4fv( glGetUniformLocation( shader, "view" ), 1, GL_TRUE, renderParams.viewMatrix.data() ) );
    GL_EXEC( glUniformMatrix4fv( glGetUniformLocation( shader, "proj" ), 1, GL_TRUE, renderParams.projMatrix.data() ) );
    GL_EXEC( glUniformMatrix4fv( glGetUniformLocation( shader, "model" ), 1, GL_TRUE, renderParams.modelMatrix.data() ) );

    GL_EXEC( glUniform4f( glGetUniformLocation( shader, "viewport" ),
        float( renderParams.viewport.x ), float( renderParams.viewport.y ),
        float( renderParams.viewport.z ), float( renderParams.viewport.w ) ) );
    GL_EXEC( glUniform1f( glGetUniformLocation( shader, "width" ), objMesh_->getEdgeWidth() ) );

    GL_EXEC( glUniform1i( glGetUniformLocation( shader, "perVertColoring" ), false ) );
    GL_EXEC( glUniform1i( glGetUniformLocation( shader, "perLineColoring" ), false ) );

    GL_EXEC( glUniform1i( glGetUniformLocation( shader, "useClippingPlane" ), objMesh_->globalClippedByPlane( renderParams.viewportId ) ) );
    GL_EXEC( glUniform4f( glGetUniformLocation( shader, "clippingPlane" ),
        renderParams.clipPlane.n.x, renderParams.clipPlane.n.y, renderParams.clipPlane.n.z, renderParams.clipPlane.d ) );

    // colors
    auto color = Vector4f( objMesh_->getEdgesColor( renderParams.viewportId ) );
    GL_EXEC( glUniform4f( glGetUniformLocation( shader, "mainColor" ),
        color[0], color[1], color[2], color[3] ) );

    GL_EXEC( glUniform1f( glGetUniformLocation( shader, "globalAlpha" ), objMesh_->getGlobalAlpha( renderParams.viewportId ) / 255.0f ) );

    getViewerInstance().incrementThisFrameGLPrimitivesCount( Viewer::GLPrimitivesType::TriangleArraySize, 2 * edgeSize_ );

    GL_EXEC( glDepthFunc( getDepthFunctionLess( renderParams.depthFunction ) ) );
    GL_EXEC( glDrawArrays( GL_TRIANGLES, 0, edgeSize_ * 6 ) );
    GL_EXEC( glDepthFunc( getDepthFunctionLess( DepthFunction::Default ) ) );
}

void RenderMeshObject::renderMeshVerts_( const ModelRenderParams& renderParams, RenderModelPassMask desiredPass )
{
    auto shaderType = GLStaticHolder::Points;
    if ( desiredPass == RenderModelPassMask::Transparent )
        shaderType = GLStaticHolder::getTransparentPointsShader( renderParams.transparencyMode );

    bindPoints_( shaderType );

    // Send transformations to the GPU
    auto shader = GLStaticHolder::getShaderId( shaderType );

    if ( shaderType == GLStaticHolder::DepthPeelPoints )
        bindDepthPeelingTextures( shader, renderParams.transparencyMode, GL_TEXTURE1 );

    GL_EXEC( glUniformMatrix4fv( glGetUniformLocation( shader, "model" ), 1, GL_TRUE, renderParams.modelMatrix.data() ) );
    GL_EXEC( glUniformMatrix4fv( glGetUniformLocation( shader, "view" ), 1, GL_TRUE, renderParams.viewMatrix.data() ) );
    GL_EXEC( glUniformMatrix4fv( glGetUniformLocation( shader, "proj" ), 1, GL_TRUE, renderParams.projMatrix.data() ) );
    if ( renderParams.normMatrixPtr )
    {
        GL_EXEC( glUniformMatrix4fv( glGetUniformLocation( shader, "normal_matrix" ), 1, GL_TRUE, renderParams.normMatrixPtr->data() ) );
    }

    GL_EXEC( glUniform1i( glGetUniformLocation( shader, "perVertColoring" ), objMesh_->getColoringType() == ColoringType::VertsColorMap ) );

    GL_EXEC( glUniform1i( glGetUniformLocation( shader, "useClippingPlane" ), objMesh_->globalClippedByPlane( renderParams.viewportId ) ) );
    GL_EXEC( glUniform4f( glGetUniformLocation( shader, "clippingPlane" ),
        renderParams.clipPlane.n.x, renderParams.clipPlane.n.y,
        renderParams.clipPlane.n.z, renderParams.clipPlane.d ) );

    GL_EXEC( glUniform1i( glGetUniformLocation( shader, "hasNormals" ), 1 ) );

    GL_EXEC( glUniform1f( glGetUniformLocation( shader, "specExp" ), objMesh_->getShininess() ) );
    GL_EXEC( glUniform1f( glGetUniformLocation( shader, "specularStrength" ), objMesh_->getSpecularStrength() ) );
    float ambient = objMesh_->getAmbientStrength() * ( objMesh_->isSelected() ? SceneSettings::get( SceneSettings::FloatType::AmbientCoefSelectedObj ) : 1.0f );
    GL_EXEC( glUniform1f( glGetUniformLocation( shader, "ambientStrength" ), ambient ) );
    GL_EXEC( glUniform1f( glGetUniformLocation( shader, "globalAlpha" ), objMesh_->getGlobalAlpha( renderParams.viewportId ) / 255.0f ) );
    GL_EXEC( glUniform3fv( glGetUniformLocation( shader, "ligthPosEye" ), 1, &renderParams.lightPos.x ) );

    const auto& mainColor = Vector4f( objMesh_->getPointsColor( renderParams.viewportId ) );
    GL_EXEC( glUniform4f( glGetUniformLocation( shader, "mainColor" ), mainColor[0], mainColor[1], mainColor[2], mainColor[3] ) );

    const auto& backColor = mainColor;
    GL_EXEC( glUniform4f( glGetUniformLocation( shader, "backColor" ), backColor[0], backColor[1], backColor[2], backColor[3] ) );

    GL_EXEC( glUniform1i( glGetUniformLocation( shader, "showSelVerts" ), false ) );
    const auto emptyColor = Vector4f();
    GL_EXEC( glUniform4f( glGetUniformLocation( shader, "selectionColor" ), emptyColor[0], emptyColor[1], emptyColor[2], emptyColor[3] ) );
    GL_EXEC( glUniform4f( glGetUniformLocation( shader, "selBackColor" ), emptyColor[0], emptyColor[1], emptyColor[2], emptyColor[3] ) );

    GL_EXEC( glUniform1ui( glGetUniformLocation( shader, "primBucketSize" ), 1 ) );

    getViewerInstance().incrementThisFrameGLPrimitivesCount( Viewer::GLPrimitivesType::PointElementsNum, pointValidSize_ );

#ifdef __EMSCRIPTEN__
    GL_EXEC( glUniform1f( glGetUniformLocation( shader, "pointSize" ), objMesh_->getPointSize() ) );
#else
    GL_EXEC( glPointSize( objMesh_->getPointSize() ) );
#endif
    GL_EXEC( glDepthFunc( getDepthFunctionLess( renderParams.depthFunction ) ) );
    GL_EXEC( glDrawElements( GL_POINTS, ( GLsizei ) pointValidSize_, GL_UNSIGNED_INT, 0 ) );
    GL_EXEC( glDepthFunc( getDepthFunctionLess( DepthFunction::Default ) ) );
}

void RenderMeshObject::bindMesh_( GLStaticHolder::ShaderType shaderType )
{
    MR_TIMER;
    auto shader = GLStaticHolder::getShaderId( shaderType );
    GL_EXEC( glBindVertexArray( meshArrayObjId_ ) );
    GL_EXEC( glUseProgram( shader ) );

    auto positions = loadVertPosBuffer_();
    bindVertexAttribArray( shader, "position", vertPosBuffer_, positions, 3, positions.dirty(), positions.glSize() != 0 );

    auto normals = loadVertNormalsBuffer_();
    bindVertexAttribArray( shader, "normal", vertNormalsBuffer_, normals, 3, normals.dirty(), normals.glSize() != 0 );

    auto colormaps = loadVertColorsBuffer_();
    bindVertexAttribArray( shader, "K", vertColorsBuffer_, colormaps, 4, colormaps.dirty(), colormaps.glSize() != 0 );

    auto uvs = loadVertUVBuffer_();
    bindVertexAttribArray( shader, "texcoord", vertUVBuffer_, uvs, 2, uvs.dirty(), uvs.glSize() != 0 );

    auto faces = loadFaceIndicesBuffer_();
    facesIndicesBuffer_.loadDataOpt( GL_ELEMENT_ARRAY_BUFFER, faces.dirty(), faces );

    GL_EXEC( glActiveTexture( GL_TEXTURE0 ) );

    if ( bool( dirty_ & DIRTY_TEXTURE ) )
    {
        dirty_ &= ~DIRTY_TEXTURE;
        if ( objMesh_->hasAncillaryTexture() )
        {
            const auto& texture = objMesh_->getAncillaryTexture();

            textureArray_.loadDataOpt( true,
                {
                    .resolution = GlTexture2::ToResolution( texture.resolution ),
                    .internalFormat = GL_RGBA,
                    .format = GL_RGBA,
                    .type = GL_UNSIGNED_BYTE,
                    .wrap = texture.wrap,
                    .filter = texture.filter
                },
                texture.pixels );
        }
        else
        {
            const auto& textures = objMesh_->getTextures();

            auto res = textures.empty() ? Vector2i() : textures.front().resolution;
            auto wrap = textures.empty() ? WrapType::Clamp : textures.front().wrap;
            auto filter = textures.empty() ? FilterType::Linear : textures.front().filter;

            auto& buffer = GLStaticHolder::getStaticGLBuffer();
            auto texSize = res.x * res.y;
            auto pixels = buffer.prepareBuffer<Color>( size_t( texSize * textures.size() ) );
            size_t numTex = 0;
            for ( const auto& tex : textures )
                std::copy( tex.pixels.begin(), tex.pixels.end(), &pixels[texSize * numTex++] );

            GlTexture2DArray::Settings settings;
            settings.resolution = Vector3i{ res.x, res.y, int( textures.size() ) };
            settings.internalFormat = GL_RGBA;
            settings.format = GL_RGBA;
            settings.type = GL_UNSIGNED_BYTE;
            settings.wrap = wrap;
            settings.filter = filter;

            textureArray_.loadData( settings, pixels );
        }
    }
    else
        textureArray_.bind();
    GL_EXEC( glUniform1i( glGetUniformLocation( shader, "tex" ), 0 ) );

    // Diffuse
    GL_EXEC( glActiveTexture( GL_TEXTURE1 ) );
    if ( dirty_ & DIRTY_PRIMITIVE_COLORMAP )
    {
        dirty_ &= ~DIRTY_PRIMITIVE_COLORMAP;
        // TODO: avoid copying if no need to resize, and avoid double copying if resize is needed
        auto facesColorMap = objMesh_->getFacesColorMap();
        auto res = calcTextureRes( int( facesColorMap.size() ), maxTexSize_ );
        facesColorMap.resize( res.x * res.y );
        faceColorsTex_.loadData(
            { .resolution = GlTexture2::ToResolution( res ), .internalFormat = GL_RGBA8, .format = GL_RGBA, .type = GL_UNSIGNED_BYTE },
            facesColorMap );
    }
    else
        faceColorsTex_.bind();
    GL_EXEC( glUniform1i( glGetUniformLocation( shader, "faceColors" ), 1 ) );

    // Normals
    auto faceNormals = loadFaceNormalsTextureBuffer_();
    GL_EXEC( glActiveTexture( GL_TEXTURE2 ) );
    facesNormalsTex_.loadDataOpt( faceNormals.dirty(),
        { .resolution = GlTexture2::ToResolution( faceNormalsTextureSize_ ), .internalFormat = GL_RGBA32F, .format = GL_RGBA, .type = GL_FLOAT },
        faceNormals );
    GL_EXEC( glUniform1i( glGetUniformLocation( shader, "faceNormals" ), 2 ) );

    // Selection
    auto faceSelection = loadFaceSelectionTextureBuffer_();
    GL_EXEC( glActiveTexture( GL_TEXTURE3 ) );
    faceSelectionTex_.loadDataOpt( faceSelection.dirty(),
        { .resolution = GlTexture2::ToResolution( faceSelectionTextureSize_ ), .internalFormat = GL_R32UI, .format = GL_RED_INTEGER, .type = GL_UNSIGNED_INT },
        faceSelection );
    GL_EXEC( glUniform1i( glGetUniformLocation( shader, "selection" ), 3 ) );

    // Texture per faces
    auto texturePerFaces = loadTexturePerFaceTextureBuffer_();
    GL_EXEC( glActiveTexture( GL_TEXTURE4 ) );
    texturePerFace_.loadDataOpt(
        texturePerFaces.dirty(),
        { .resolution = GlTexture2::ToResolution( texturePerFaceSize_ ), .internalFormat = GL_R8UI, .format = GL_RED_INTEGER, .type = GL_UNSIGNED_BYTE },
        texturePerFaces );
    GL_EXEC( glUniform1i( glGetUniformLocation( shader, "texturePerFace" ), 4 ) );
}

void RenderMeshObject::bindMeshPicker_()
{
    MR_TIMER;
#ifdef __EMSCRIPTEN__
    auto shader = GLStaticHolder::getShaderId( GLStaticHolder::Picker );
#else
    auto shader = GLStaticHolder::getShaderId( GLStaticHolder::MeshDesktopPicker );
#endif

    GL_EXEC( glBindVertexArray( meshPickerArrayObjId_ ) );
    GL_EXEC( glUseProgram( shader ) );

    auto positions = loadVertPosBuffer_();
    bindVertexAttribArray( shader, "position", vertPosBuffer_, positions, 3, positions.dirty(), positions.glSize() != 0 );

    auto faces = loadFaceIndicesBuffer_();
    facesIndicesBuffer_.loadDataOpt( GL_ELEMENT_ARRAY_BUFFER, faces.dirty(), faces );
}

void RenderMeshObject::bindEdges_()
{
    if ( !dirtyEdges_ || !objMesh_->meshPtr() )
    {
        edgesTexture_.bind();
        return;
    }
    auto& glBuffer = GLStaticHolder::getStaticGLBuffer();
    const auto& mesh = *objMesh_->meshPtr();
    const auto& topology = mesh.topology;
    auto lastValid = topology.lastNotLoneEdge();
    edgeSize_ = lastValid.valid() ? lastValid.undirected() + 1 : 0;
    auto res = calcTextureRes( int( edgeSize_ * 2 ), maxTexSize_ );
    auto positions = glBuffer.prepareBuffer<Vector3f>( res.x * res.y );
    ParallelFor( 0, edgeSize_, [&] ( int ue )
    {
        auto uEId = UndirectedEdgeId( ue );
        if ( topology.hasEdge( uEId ) )
        {
            positions[2 * ue] = mesh.orgPnt( uEId );
            positions[2 * ue + 1] = mesh.destPnt( uEId );
        }
        else
        {
            // important to be the same point so renderer does not rasterize these edges
            positions[2 * ue] = positions[2 * ue + 1] = Vector3f();
        }
    } );
    edgesTexture_.loadData(
        { .resolution = GlTexture2::ToResolution( res ), .internalFormat = GL_RGB32UI, .format = GL_RGB_INTEGER, .type = GL_UNSIGNED_INT },
        positions );
    dirtyEdges_ = false;
}

void RenderMeshObject::bindThinEdges_( GLuint shaderId )
{
    GL_EXEC( glBindVertexArray( thinEdgesArrayObjId_ ) );
    GL_EXEC( glUseProgram( shaderId ) );

    const auto positions = loadVertPosBuffer_();
    bindVertexAttribArray( shaderId, "position", vertPosBuffer_, positions, 3, positions.dirty(), positions.glSize() != 0 );

    if ( !dirtyEdgesIndices_ || !objMesh_->meshPtr() )
    {
        edgesIndicesBuffer_.bind( GL_ELEMENT_ARRAY_BUFFER );
        return;
    }
    MR_TIMER;
    const auto& topology = objMesh_->meshPtr()->topology;
    const auto lastValid = topology.lastNotLoneEdge();
    edgeIndicesSize_ = lastValid.valid() ? lastValid.undirected() + 1 : 0;
    auto buffer = GLStaticHolder::getStaticGLBuffer().prepareBuffer<Vector2i>( edgeIndicesSize_ );
    ParallelFor( 0, edgeIndicesSize_, [&] ( int ue )
    {
        const EdgeId e = UndirectedEdgeId( ue );
        const auto o = topology.org( e );
        const auto d = topology.dest( e );
        // the same vertex twice, so renderer does not rasterize missing edges
        buffer[ue] = o && d ? Vector2i( o, d ) : Vector2i();
    } );
    edgesIndicesBuffer_.loadData( GL_ELEMENT_ARRAY_BUFFER, buffer );
    dirtyEdgesIndices_ = false;
}

void RenderMeshObject::bindBorders_()
{
    if ( !( dirty_ & DIRTY_BORDER_LINES ) || !objMesh_->meshPtr() )
    {
        borderTexture_.bind();
        return;
    }
    MR_TIMER;
    dirty_ &= ~DIRTY_BORDER_LINES;
    auto& glBuffer = GLStaticHolder::getStaticGLBuffer();
    const auto* mesh = objMesh_->meshPtr();
    const auto& topology = mesh->topology;
    auto boundary = findRightBoundary( topology );
    bordersSize_ = 0;
    for ( const auto& b : boundary )
        bordersSize_ += ( int )b.size();
    auto res = calcTextureRes( 2 * bordersSize_, maxTexSize_ );
    auto positions = glBuffer.prepareBuffer<Vector3f>( res.x * res.y );

    int i = 0;
    for ( const auto& b : boundary )
    {
        for ( auto e : b )
        {
            positions[i++] = mesh->orgPnt( e );
            positions[i++] = mesh->destPnt( e );
        }
    }
    borderTexture_.loadData(
        { .resolution = GlTexture2::ToResolution( res ), .internalFormat = GL_RGB32UI, .format = GL_RGB_INTEGER, .type = GL_UNSIGNED_INT },
        positions );
}

void RenderMeshObject::bindSelectedEdges_()
{
    if ( !( dirty_ & DIRTY_EDGES_SELECTION ) || !objMesh_->meshPtr() )
    {
        if ( !selEdgesTexture_.valid() )
            selEdgesTexture_.gen();
        selEdgesTexture_.bind();
        return;
    }
    MR_TIMER;
    dirty_ &= ~DIRTY_EDGES_SELECTION;
    auto& glBuffer = GLStaticHolder::getStaticGLBuffer();
    const auto* mesh = objMesh_->meshPtr();
    const auto& topology = mesh->topology;
    auto selectedEdges = objMesh_->getSelectedEdges();
    for ( auto e : selectedEdges )
        if ( !topology.hasEdge( e ) )
            selectedEdges.reset( e );
    selEdgeSize_ = int( selectedEdges.count() );
    auto res = calcTextureRes( 2 * selEdgeSize_, maxTexSize_ );
    auto positions = glBuffer.prepareBuffer<Vector3f>( res.x * res.y );
    int i = 0;
    for ( auto e : selectedEdges )
    {
        positions[i++] = mesh->orgPnt( e );
        positions[i++] = mesh->destPnt( e );
    }
    selEdgesTexture_.loadData(
        { .resolution = GlTexture2::ToResolution( res ), .internalFormat = GL_RGB32UI, .format = GL_RGB_INTEGER, .type = GL_UNSIGNED_INT },
        positions );
}

void RenderMeshObject::bindEmptyTextures_(GLuint shaderId)
{
    // VertColors
    GL_EXEC( glActiveTexture( GL_TEXTURE1 ) );
    if ( !emptyVertsColorTexture_.valid() )
        emptyVertsColorTexture_.gen();
    emptyVertsColorTexture_.bind();
    GL_EXEC( glUniform1i( glGetUniformLocation( shaderId, "vertColors" ), 1 ) );

    // LineColors
    GL_EXEC( glActiveTexture( GL_TEXTURE2 ) );
    // bind empty texture
    if ( !emptyLinesColorTexture_.valid() )
        emptyLinesColorTexture_.gen();
    emptyLinesColorTexture_.bind();
    GL_EXEC( glUniform1i( glGetUniformLocation( shaderId, "lineColors" ), 2 ) );

    // Screen Length
    GL_EXEC( glActiveTexture( GL_TEXTURE3 ) );
    // bind empty texture
    if ( !emptyScnLengthColorTexture_.valid() )
        emptyScnLengthColorTexture_.gen();
    emptyScnLengthColorTexture_.bind();
    GL_EXEC( glUniform1i( glGetUniformLocation( shaderId, "accumScnLength" ), 3 ) );
}

void RenderMeshObject::bindPoints_( GLStaticHolder::ShaderType shaderType )
{
    auto shader = GLStaticHolder::getShaderId( shaderType );
    GL_EXEC( glBindVertexArray( pointsArrayObjId_ ) );
    GL_EXEC( glUseProgram( shader ) );

    const auto positions = loadVertPosBuffer_();
    bindVertexAttribArray( shader, "position", vertPosBuffer_, positions, 3, positions.dirty(), positions.glSize() != 0 );

    const auto normals = loadVertNormalsBuffer_();
    bindVertexAttribArray( shader, "normal", vertNormalsBuffer_, normals, 3, normals.dirty(), normals.glSize() != 0 );

    const auto colors = loadVertColorsBuffer_();
    bindVertexAttribArray( shader, "K", vertColorsBuffer_, colors, 4, colors.dirty(), colors.glSize() != 0 );

    auto validIndices = loadPointValidIndicesBuffer_();
    pointValidBuffer_.loadDataOpt( GL_ELEMENT_ARRAY_BUFFER, validIndices.dirty(), validIndices );

    // VertColors
    GL_EXEC( glActiveTexture( GL_TEXTURE0 ) );
    if ( !emptyVertsColorTexture_.valid() )
        emptyVertsColorTexture_.gen();
    emptyVertsColorTexture_.bind();
    GL_EXEC( glUniform1i( glGetUniformLocation( shader, "selection" ), 0 ) );

    dirtyPointPos_ = false;
}

void RenderMeshObject::drawMesh_( bool /*solid*/, ViewportId viewportId, bool picker ) const
{
    /* Avoid Z-buffer fighting between filled triangles & wireframe lines */
    GL_EXEC( glEnable( GL_POLYGON_OFFSET_FILL ) );
    if ( ( objMesh_->getVisualizePropertyMask( MeshVisualizePropertyType::Edges )
         | objMesh_->getVisualizePropertyMask( MeshVisualizePropertyType::PolygonOffsetFromCamera )
       // intentionally do not check selected edges and borders since they are typically thicker and include not all edges
       //  | objMesh_->getVisualizePropertyMask( MeshVisualizePropertyType::SelectedEdges )
       //  | objMesh_->getVisualizePropertyMask( MeshVisualizePropertyType::BordersHighlight )
        ).contains( viewportId ) )
    {
        // offset triangles further with factor depending on triangle orientation to clearly see edges on top of them
        GL_EXEC( glPolygonOffset( 1.0, 1.0 ) );
    }
    else
    {
        // offset all triangles on fixed amount to avoid halo effect in flat shading mode
        GL_EXEC( glPolygonOffset( 0.0, 1.0 ) );
    }

    if ( !picker )
        getViewerInstance().incrementThisFrameGLPrimitivesCount( Viewer::GLPrimitivesType::TriangleElementsNum, faceIndicesSize_ );

    GL_EXEC( glDrawElements( GL_TRIANGLES, int( 3 * faceIndicesSize_ ), GL_UNSIGNED_INT, nullptr ) );

    GL_EXEC( glDisable( GL_POLYGON_OFFSET_FILL ) );
}

void RenderMeshObject::initBuffers_()
{
    // Mesh: Vertex Array Object & Buffer objects
    GL_EXEC( glGenVertexArrays( 1, &meshArrayObjId_ ) );
    GL_EXEC( glBindVertexArray( meshArrayObjId_ ) );

    GL_EXEC( glGenVertexArrays( 1, &edgesArrayObjId_ ) );
    GL_EXEC( glBindVertexArray( edgesArrayObjId_ ) );

    GL_EXEC( glGenVertexArrays( 1, &thinEdgesArrayObjId_ ) );
    GL_EXEC( glBindVertexArray( thinEdgesArrayObjId_ ) );

    GL_EXEC( glGenVertexArrays( 1, &meshPickerArrayObjId_ ) );
    GL_EXEC( glBindVertexArray( meshPickerArrayObjId_ ) );

    GL_EXEC( glGenVertexArrays( 1, &borderArrayObjId_ ) );
    GL_EXEC( glBindVertexArray( borderArrayObjId_ ) );

    GL_EXEC( glGenVertexArrays( 1, &selectedEdgesArrayObjId_ ) );
    GL_EXEC( glBindVertexArray( selectedEdgesArrayObjId_ ) );

    GL_EXEC( glGenVertexArrays( 1, &pointsArrayObjId_ ) );
    GL_EXEC( glBindVertexArray( pointsArrayObjId_ ) );

    GL_EXEC( glGetIntegerv( GL_MAX_TEXTURE_SIZE, &maxTexSize_ ) );
    assert( maxTexSize_ > 0 );

#ifndef __EMSCRIPTEN__
    GLfloat smoothLineWidthRange[2] = { 1, 1 };
    GL_EXEC( glGetFloatv( GL_SMOOTH_LINE_WIDTH_RANGE, smoothLineWidthRange ) );
    minSmoothLineWidth_ = smoothLineWidthRange[0];
#endif

    dirty_ = DIRTY_ALL;
}

void RenderMeshObject::freeBuffers_()
{
    if ( !Viewer::constInstance()->isGLInitialized() || !loadGL() )
        return;
    GL_EXEC( glDeleteVertexArrays( 1, &meshArrayObjId_ ) );
    GL_EXEC( glDeleteVertexArrays( 1, &edgesArrayObjId_ ) );
    GL_EXEC( glDeleteVertexArrays( 1, &thinEdgesArrayObjId_ ) );
    GL_EXEC( glDeleteVertexArrays( 1, &meshPickerArrayObjId_ ) );
    GL_EXEC( glDeleteVertexArrays( 1, &borderArrayObjId_ ) );
    GL_EXEC( glDeleteVertexArrays( 1, &selectedEdgesArrayObjId_ ) );
    GL_EXEC( glDeleteVertexArrays( 1, &pointsArrayObjId_ ) );
}

void RenderMeshObject::update_( ViewportMask )
{
    auto objDirty = objMesh_->getDirtyFlags();
    objMesh_->resetDirty();
    if ( cornerMode_ )
    {
        // DIRTY_POSITION because we use corner rendering and need to update render verts
        // DIRTY_UV because we need to update UV coordinates
        if ( objDirty & DIRTY_FACE ) // first to also activate all flags due to DIRTY_POSITION later
            objDirty |= DIRTY_POSITION | DIRTY_UV | DIRTY_VERTS_COLORMAP;
    }
    if ( objDirty & ( DIRTY_FACE | DIRTY_POSITION ) )
        objDirty |= DIRTY_RENDER_NORMALS | DIRTY_BORDER_LINES | DIRTY_EDGES_SELECTION;
    dirty_ |= objDirty;

    if ( dirty_ & DIRTY_FACE || dirty_ & DIRTY_POSITION )
    {
        dirtyEdges_ = true;
        dirtyPointPos_ = true;
    }
    if ( dirty_ & DIRTY_FACE )
        dirtyEdgesIndices_ = true;

#ifndef __EMSCRIPTEN__
    if ( !cornerMode_ && objMesh_->creases().any() )
    {
        // always need corner mode for creases
        // it should not affect dirtyEdges_
        cornerMode_ = true;
        dirty_ |= DIRTY_POSITION;
        dirty_ |= DIRTY_VERTS_COLORMAP;
        dirty_ |= DIRTY_UV;
        dirty_ |= DIRTY_FACE;
        dirtyPointPos_ = true;
    }
    else if ( cornerMode_ && objMesh_->creases().none() )
    {
        // disable corner mode if no creases
        // it should not affect dirtyEdges_
        cornerMode_ = false;
        dirty_ |= DIRTY_POSITION;
        dirty_ |= DIRTY_VERTS_COLORMAP;
        dirty_ |= DIRTY_UV;
        dirty_ |= DIRTY_FACE;
        dirtyPointPos_ = true;
    }
#endif
}

RenderBufferRef<Vector3f> RenderMeshObject::loadVertPosBuffer_()
{
    auto& glBuffer = GLStaticHolder::getStaticGLBuffer();
    if ( !( dirty_ & DIRTY_POSITION ) || !objMesh_->meshPtr() )
        return glBuffer.prepareBuffer<Vector3f>( vertPosSize_, false );

    MR_TIMER;
    dirty_ &= ~DIRTY_POSITION;

    const auto* mesh = objMesh_->meshPtr();
    const auto& topology = mesh->topology;
    if ( cornerMode_ )
    {
        auto numF = topology.lastValidFace() + 1;
        auto buffer = glBuffer.prepareBuffer<Vector3f>( vertPosSize_ = 3 * numF );

        ParallelFor( 0_f, numF, [&] ( FaceId f )
        {
            if ( !mesh->topology.hasFace( f ) )
                return;
            auto ind = 3 * f;
            Vector3f v[3];
            mesh->getTriPoints( f, v[0], v[1], v[2] );
            for ( int i = 0; i < 3; ++i )
                buffer[ind + i] = v[i];
        } );

        return buffer;
    }
    else
    {
        vertPosSize_ = topology.lastValidVert() + 1;
        if ( vertPosSize_ > mesh->points.size() )
        {
            assert( false );
            vertPosSize_ = (int)mesh->points.size();
        }
        auto buffer = glBuffer.prepareBuffer<Vector3f>( vertPosSize_ );
        std::copy( begin( mesh->points ), begin( mesh->points ) + vertPosSize_, buffer.data() );
        return buffer;
    }
}

RenderBufferRef<Vector3f> RenderMeshObject::loadVertNormalsBuffer_()
{
    auto& glBuffer = GLStaticHolder::getStaticGLBuffer();
    if ( !( dirty_ & DIRTY_VERTS_RENDER_NORMAL ) || !objMesh_->meshPtr() )
        return glBuffer.prepareBuffer<Vector3f>( vertNormalsSize_, false );

    MR_TIMER;
    dirty_ &= ~DIRTY_VERTS_RENDER_NORMAL;

    const auto* mesh = objMesh_->meshPtr();
    const auto& topology = mesh->topology;
    auto numF = topology.lastValidFace() + 1;
    const auto& creases = objMesh_->creases();

    if ( creases.any() )
    {
        assert( cornerMode_ );

        auto buffer = glBuffer.prepareBuffer<Vector3f>( vertNormalsSize_ = 3 * numF );

        const auto cornerNormals = computePerCornerNormals( *mesh, &creases );
        ParallelFor( 0_f, numF, [&] ( FaceId f )
        {
            if ( !mesh->topology.hasFace( f ) )
                return;
            auto ind = 3 * f;
            const auto& cornerN = getAt( cornerNormals, f );
            for ( int i = 0; i < 3; ++i )
                buffer[ind + i] = cornerN[i];
        } );

        return buffer;
    }

    assert( creases.none() );
    const auto vertNormals = computePerVertNormals( *mesh );
    if ( cornerMode_ )
    {
        auto buffer = glBuffer.prepareBuffer<Vector3f>( vertNormalsSize_ = 3 * numF );

        ParallelFor( 0_f, numF, [&] ( FaceId f )
        {
            if ( !mesh->topology.hasFace( f ) )
                return;
            auto ind = 3 * f;
            VertId v[3];
            topology.getTriVerts( f, v );
            for ( int i = 0; i < 3; ++i )
            {
                const auto& norm = getAt( vertNormals, v[i] );
                buffer[ind + i] = norm;
            }
        } );

        return buffer;
    }
    else
    {
        vertNormalsSize_ = topology.lastValidVert() + 1;
        if ( vertNormalsSize_ > vertNormals.size() )
        {
            assert( false && "lastValidVert() + 1 > computed normals amount" );
            vertNormalsSize_ = (int)vertNormals.size();
        }
        auto buffer = glBuffer.prepareBuffer<Vector3f>( vertNormalsSize_ );
        std::copy_n( vertNormals.data(), vertNormalsSize_, buffer.data() );
        return buffer;
    }
}

RenderBufferRef<Color> RenderMeshObject::loadVertColorsBuffer_()
{
    auto& glBuffer = GLStaticHolder::getStaticGLBuffer();
    if ( !( dirty_ & DIRTY_VERTS_COLORMAP ) || !objMesh_->meshPtr() )
        return glBuffer.prepareBuffer<Color>( vertColorsSize_, false ); // use updated color map
    if ( objMesh_->getColoringType() != ColoringType::VertsColorMap )
        return glBuffer.prepareBuffer<Color>( vertColorsSize_ = 0 ); // clear color map if not used

    MR_TIMER;
    dirty_ &= ~DIRTY_VERTS_COLORMAP;
    const auto* mesh = objMesh_->meshPtr();
    const auto& topology = mesh->topology;
    const auto& vertsColorMap = objMesh_->getVertsColorMap();

    if ( cornerMode_ )
    {
        auto numF = topology.lastValidFace() + 1;
        auto buffer = glBuffer.prepareBuffer<Color>( vertColorsSize_ = 3 * numF );

        ParallelFor( 0_f, numF, [&] ( FaceId f )
        {
            if ( !mesh->topology.hasFace( f ) )
                return;
            auto ind = 3 * f;
            VertId v[3];
            topology.getTriVerts( f, v );
            for ( int i = 0; i < 3; ++i )
                buffer[ind + i] = getAt( vertsColorMap, v[i] );
        } );

        return buffer;
    }
    else
    {
        vertColorsSize_ = topology.lastValidVert() + 1;
        if ( vertColorsSize_ > vertsColorMap.size() )
        {
            assert( false );
            vertColorsSize_ = (int)vertsColorMap.size();
        }
        auto buffer = glBuffer.prepareBuffer<Color>( vertColorsSize_ );
        std::copy( begin( vertsColorMap ), begin( vertsColorMap ) + vertColorsSize_, buffer.data() );
        return buffer;
    }
}

RenderBufferRef<UVCoord> RenderMeshObject::loadVertUVBuffer_()
{
    auto& glBuffer = GLStaticHolder::getStaticGLBuffer();
    if ( !( dirty_ & DIRTY_UV ) || !objMesh_->meshPtr() )
        return glBuffer.prepareBuffer<UVCoord>( vertUVSize_, false );

    MR_TIMER;
    dirty_ &= ~DIRTY_UV;
    const auto* mesh = objMesh_->meshPtr();
    const auto& topology = mesh->topology;
    auto numF = topology.lastValidFace() + 1;
    auto numV = topology.lastValidVert() + 1;

    const auto& uvCoords = objMesh_->hasAncillaryTexture() ? objMesh_->getAncillaryUVCoords() : objMesh_->getUVCoords();
    bool textureEnabled = objMesh_->getVisualizeProperty( MeshVisualizePropertyType::Texture, ViewportMask::any() ) || objMesh_->hasAncillaryTexture();
    if ( textureEnabled )
    {
        if ( cornerMode_ )
        {
            auto buffer = glBuffer.prepareBuffer<UVCoord>( vertUVSize_ = 3 * numF );

            ParallelFor( 0_f, numF, [&] ( FaceId f )
            {
                if ( !mesh->topology.hasFace( f ) )
                    return;
                auto ind = 3 * f;
                VertId v[3];
                topology.getTriVerts( f, v );
                for ( int i = 0; i < 3; ++i )
                    buffer[ind + i] = getAt( uvCoords, v[i] );
            } );

            return buffer;
        }
        else
        {
            auto buffer = glBuffer.prepareBuffer<UVCoord>( vertUVSize_ = numV );
            std::copy( uvCoords.data(), uvCoords.data() + std::min( (size_t)numV, uvCoords.size() ), buffer.data() );
            // even if some plugin incorrectly made too short uvCoords, fill remaining elements with zeros
            if ( uvCoords.size() < numV )
                std::fill( buffer.data() + uvCoords.size(), buffer.data() + numV, UVCoord{} );
            return buffer;
        }
    }
    else
    {
        return glBuffer.prepareBuffer<UVCoord>( vertUVSize_ = 0 );
    }
}

RenderBufferRef<Vector3i> RenderMeshObject::loadFaceIndicesBuffer_()
{
    auto& glBuffer = GLStaticHolder::getStaticGLBuffer();
    if ( !( dirty_ & DIRTY_FACE ) || !objMesh_->meshPtr() )
        return glBuffer.prepareBuffer<Vector3i>( faceIndicesSize_, !facesIndicesBuffer_.valid() );

    // CORNDER BASED
    MR_TIMER;
    dirty_ &= ~DIRTY_FACE;

    const auto* mesh = objMesh_->meshPtr();
    const auto& topology = mesh->topology;
    auto numF = topology.lastValidFace() + 1;
    auto buffer = glBuffer.prepareBuffer<Vector3i>( faceIndicesSize_ = numF );

    ParallelFor( 0_f, numF, [&] ( FaceId f )
    {
        if ( !topology.hasFace( f ) )
            buffer[f] = Vector3i();
        else
        {
            if ( cornerMode_ )
            {
                auto ind = 3 * f;
                buffer[f] = Vector3i{ ind, ind + 1, ind + 2 };
            }
            else
            {
                topology.getTriVerts( f, ( ThreeVertIds& )buffer[f] );
            }
        }
    } );

    return buffer;
}

RenderBufferRef<unsigned> RenderMeshObject::loadFaceSelectionTextureBuffer_()
{
    auto& glBuffer = GLStaticHolder::getStaticGLBuffer();
    if ( !( dirty_ & DIRTY_SELECTION ) || !objMesh_->meshPtr() )
        return glBuffer.prepareBuffer<unsigned>( faceSelectionTextureSize_.x * faceSelectionTextureSize_.y, !faceSelectionTex_.valid() );

    MR_TIMER;
    dirty_ &= ~DIRTY_SELECTION;

    const auto* mesh = objMesh_->meshPtr();
    const auto& topology = mesh->topology;
    auto numF = topology.lastValidFace() + 1;

    auto size = numF / 32 + 1;
    faceSelectionTextureSize_ = calcTextureRes( size, maxTexSize_ );
    assert( faceSelectionTextureSize_.x * faceSelectionTextureSize_.y >= size );
    auto buffer = glBuffer.prepareBuffer<unsigned>( faceSelectionTextureSize_.x * faceSelectionTextureSize_.y );

    const auto& selection = objMesh_->getSelectedFaces().bits();
    const unsigned* selectionData = ( unsigned* )selection.data();
    ParallelFor( (size_t)0, buffer.size(), [&] ( size_t r )
    {
        auto& block = buffer[r];
        if ( r / 2 >= selection.size() )
        {
            block = 0;
            return;
        }
        block = selectionData[r];
    } );

    return buffer;
}

RenderBufferRef<Vector4f> RenderMeshObject::loadFaceNormalsTextureBuffer_()
{
    auto& glBuffer = GLStaticHolder::getStaticGLBuffer();
    if ( !( dirty_ & DIRTY_FACES_RENDER_NORMAL ) || !objMesh_->meshPtr() )
        return glBuffer.prepareBuffer<Vector4f>( faceNormalsTextureSize_.x * faceNormalsTextureSize_.y, !facesNormalsTex_.valid() );

    MR_TIMER;
    dirty_ &= ~DIRTY_FACES_RENDER_NORMAL;

    const auto* mesh = objMesh_->meshPtr();
    const auto& topology = mesh->topology;
    auto numF = topology.lastValidFace() + 1;

    faceNormalsTextureSize_ = calcTextureRes( numF, maxTexSize_ );
    assert( faceNormalsTextureSize_.x * faceNormalsTextureSize_.y >= numF );
    auto buffer = glBuffer.prepareBuffer<Vector4f>( faceNormalsTextureSize_.x * faceNormalsTextureSize_.y );

    computePerFaceNormals4( *mesh, buffer.data(), buffer.size() );

    return buffer;
}

RenderBufferRef<uint8_t> RenderMeshObject::loadTexturePerFaceTextureBuffer_()
{
    auto& glBuffer = GLStaticHolder::getStaticGLBuffer();
    if ( !( dirty_ & DIRTY_TEXTURE_PER_FACE ) || !objMesh_->meshPtr() )
        return glBuffer.prepareBuffer<uint8_t>( texturePerFaceSize_.x * texturePerFaceSize_.y, !texturePerFace_.valid() );

    MR_TIMER;
    dirty_ &= ~DIRTY_TEXTURE_PER_FACE;

    const auto* mesh = objMesh_->meshPtr();
    const auto& topology = mesh->topology;
    auto numF = topology.lastValidFace() + 1;

    auto size = numF;
    texturePerFaceSize_ = calcTextureRes( size, maxTexSize_ );
    assert( texturePerFaceSize_.x * texturePerFaceSize_.y >= size );
    auto buffer = glBuffer.prepareBuffer<uint8_t >( texturePerFaceSize_.x * texturePerFaceSize_.y );

    const auto& texPerFace = objMesh_->getTexturePerFace();
    ParallelFor( 0, ( int )buffer.size(), [&] ( size_t r )
    {
        if ( r < texPerFace.size() )
            buffer[r] = static_cast<uint8_t>(texPerFace[FaceId( r )]);
        else
            buffer[r] = 0;
    } );

    return buffer;
}

RenderBufferRef<VertId> RenderMeshObject::loadPointValidIndicesBuffer_()
{
    auto& glBuffer = GLStaticHolder::getStaticGLBuffer();
    if ( !dirtyPointPos_ || !objMesh_->meshPtr() )
        return glBuffer.prepareBuffer<VertId>( pointValidSize_, !pointValidBuffer_.valid() );

    MR_NAMED_TIMER( "mesh_points_dirty_valid_indices" );

    const auto& topology = objMesh_->meshPtr()->topology;
    const auto& validPoints = topology.getValidVerts();
    pointValidSize_ = int( validPoints.count() );
    auto buffer = glBuffer.prepareBuffer<VertId>( pointValidSize_ );
    if ( cornerMode_ )
    {
        auto unprocessedPoints = validPoints;
        const auto& validFaces = topology.getValidFaces();
        VertId verts[3];
        size_t out = 0;
        for ( auto f : validFaces )
        {
            topology.getTriVerts( f, verts );
            for ( int i = 0; i < 3; ++i )
            {
                if ( unprocessedPoints.test_set( VertId( verts[i] ), false ) )
                    buffer[out++] = VertId( int( f ) * 3 + i );
            }
        }
    }
    else
    {
        size_t out = 0;
        for ( auto v : validPoints )
            buffer[out++] = v;
    }
    return buffer;
}

MR_REGISTER_RENDER_OBJECT_IMPL( ObjectMeshHolder, RenderObjectCombinator<RenderDefaultUiObject, RenderMeshObject> )

}
