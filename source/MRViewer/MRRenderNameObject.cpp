#include "MRRenderNameObject.h"
#include "MRColorTheme.h"
#include "MRImGuiVectorOperators.h"
#include "MRRibbonMenu.h"
#include "MRViewport.h"
#include "MRImGuiMultiViewport.h"

#include "MRMesh/MRFinally.h"
#include "MRMesh/MRSceneRoot.h"
#include "MRMesh/MRString.h"
#include "MRMesh/MRVisualObject.h"

#include "MRUIStyle.h"
#include "ImGuiHelpers.h"
#include <imgui.h>

namespace MR
{

void RenderNameObject::Task::renderPass()
{
    // Set `text.computedSize`.
    text.update();

    const float
        // Button rounding.
        rounding = 4 * UI::scale(),
        lineWidth = 2 * UI::scale(),
        lineOutlineWidth = 1 * UI::scale(),
        buttonOutlineWidth = 1 * UI::scale();

    const ImU32 colorOutline = ImGui::ColorConvertFloat4ToU32( ImVec4( 0, 0, 0, 0.5f ) );

    ImVec4 colorMainFloat = ImVec4( object->getFrontColor( object->isSelected() ) );
    colorMainFloat = ImGuiMath::mix( 0.1f, colorMainFloat, ImVec4( 0, 0, 0, 1 ) );
    colorMainFloat.w = 1;
    ImU32 colorMain = ImGui::ColorConvertFloat4ToU32( colorMainFloat );

    ImVec4 colorHoveredFloat = ImVec4( object->getFrontColor( object->isSelected() ) );
    colorHoveredFloat = ImGuiMath::mix( 0.2f, colorHoveredFloat, ImVec4( 0, 0, 0, 1 ) );
    colorHoveredFloat.w = 1;
    ImU32 colorHovered = ImGui::ColorConvertFloat4ToU32( colorHoveredFloat );

    ImU32 colorText = ImGui::ColorConvertFloat4ToU32( ImGui::getLuminance( colorMainFloat ) > 0.5f ? ImVec4( 0, 0, 0, 1 ) : ImVec4( 1, 1, 1, 1 ) );

    ImDrawList& drawList = *ImGui::GetBackgroundDrawList();

    auto makeLinePath = [&]( bool isOutline )
    {
        if ( point != point2 || point2 != textCenter )
        {
            ImVec2 firstPointOffset;
            if ( isOutline )
            {
                if ( point != point2 )
                    firstPointOffset = ImGuiMath::normalize( point - point2 );
                else
                    firstPointOffset = ImGuiMath::normalize( point2 - textCenter );

                firstPointOffset *= lineOutlineWidth * 0.5f; // An arbitrary factor.
            }

            drawList.PathLineTo( point + firstPointOffset );
            if ( point2 != point )
                drawList.PathLineTo( point2 );
            if ( textCenter != point2 )
                drawList.PathLineTo( textCenter );
        }
    };

    // Line outline.
    makeLinePath( true );
    drawList.PathStroke( colorOutline, 0, lineWidth + lineOutlineWidth * 2 );

    // Button outline.
    drawList.AddRectFilled( textPos - paddingA - buttonOutlineWidth, textPos + text.computedSize + paddingB + buttonOutlineWidth, colorOutline, rounding + buttonOutlineWidth );

    // The line itself.
    makeLinePath( false );
    drawList.PathStroke( colorMain, 0, lineWidth );

    // The background rect.
    drawList.AddRectFilled( textPos - paddingA, textPos + text.computedSize + paddingB, isHovered && !isActive ? colorHovered : colorMain, rounding );

    // The text.
    text.draw( drawList, textPos, colorText );

    // The extra text.
    if ( !textExtra.isEmpty() )
    {
        ImGuiMeasurementIndicators::text( ImGuiMeasurementIndicators::Element::both, {}, textPos + ImVec2( std::round( -buttonOutlineWidth ), text.computedSize.y + textToExtraTextSpacing ), textExtra, {}, {}, ImVec2( 0, 0 ) );
    }
}

void RenderNameObject::Task::onClick()
{
    // Yes, a dumb cast. We could find the same object in the scene, but it's a waste of time.
    // Changing the `RenderObject` constructor parameter to accept a non-const reference requires changing a lot of stuff.
    RibbonMenu::instance()->simulateNameTagClickWithKeyboardModifiers( *const_cast<VisualObject*>( object ) );
}

void RenderNameObject::renderUi( const UiRenderParams& params )
{
    task_.params = &params;

    if ( !task_.object->getVisualizeProperty( VisualizeMaskType::Name, params.viewportId ) )
        return; // The name is hidden in this viewport.

    const float
        // When offsetting the button relative to a point, this is the gap to the point (or rather to an imaginary line passing through the point,
        //   perpendicular to the offset direction).
        buttonSpacingToPoint = 30 * UI::scale();


    task_.paddingA = ImGuiMath::round( ImVec2( 4, 2 ) * UI::scale() ),
    task_.paddingB = ImGuiMath::round( ImVec2( 4, 4 ) * UI::scale() );

    Viewport& viewportRef = Viewport::get( params.viewportId );

    // to local space of the viewport and not to world space, where the points far from its origin are rounded
    const auto localXf = viewportRef.getLocalXf( task_.object->worldXf() );

    Vector3f objPoint = nameUiPoint;
    if ( nameUiPointIsRelativeToBoundingBoxCenter )
    {
        Box3f box = task_.object->getBoundingBox();
        assert(box.valid());
        if ( box.valid() )
            objPoint += box.center();
    }

    Vector3f localPoint = localXf( objPoint );
    Vector3f localPoint2 = localXf( objPoint + nameUiLocalOffset );
    ImVec2 point3Offset = ImVec2( nameUiScreenOffset ) * UI::scale();

    task_.text = getObjectNameText( *task_.object, params.viewportId );

    task_.textExtra = getObjectNameExtraText( *task_.object, params.viewportId );
    task_.textToExtraTextSpacing = std::round( 11 * UI::scale() );

    ImVec2 viewportCornerA( float( params.viewport.x ), float( ImGui::GetIO().DisplaySize.y - params.viewport.y - params.viewport.w ) );
    ImVec2 viewportCornerB( float( params.viewport.x + params.viewport.z ), float( ImGui::GetIO().DisplaySize.y - params.viewport.y ) );

    auto toScreenCoords = [&]( Vector3f point, float* depthOutput = nullptr ) -> ImVec2
    {
        auto result = viewportRef.projectLocalToViewportSpace( point );
        if ( depthOutput )
            *depthOutput = result.z;

        return ImGuiMV::Window2ScreenSpaceImVec2( ImVec2( result.x, result.y ) + viewportCornerA );
    };

    if ( nameUiRotateToScreenPlaneAroundSphereCenter )
    {
        Vector3f center = localXf( *nameUiRotateToScreenPlaneAroundSphereCenter );

        Vector3f delta = localPoint - center;
        float deltaLen = delta.lengthSq();
        if ( deltaLen > 0 )
        {
            deltaLen = std::sqrt( deltaLen );

            Vector3f dirTowardsCamera = Vector3f( params.viewMatrix.z.x, params.viewMatrix.z.y, params.viewMatrix.z.z ).normalized();

            Vector3f fixedDelta;
            fixedDelta = delta - dot( delta, dirTowardsCamera ) * dirTowardsCamera;
            fixedDelta = fixedDelta.normalized() * deltaLen;
            localPoint = center + fixedDelta;

            localPoint2 = center +
                Matrix3f::rotation( delta, fixedDelta ) * ( localPoint2 - center );
        }
    }

    task_.point = toScreenCoords( localPoint );
    task_.point2 = toScreenCoords( localPoint2, &task_.renderTaskDepth );

    if ( nameUiRotateLocalOffset90Degrees )
        task_.point2 = task_.point + ImGuiMath::rot90( task_.point2 - task_.point );

    ImVec2 point3 = task_.point2 + point3Offset;

    ImVec2 lastSegmentOffset;
    if ( point3Offset != ImVec2{} )
        lastSegmentOffset = point3Offset;
    else if ( ImVec2 d = point3 - task_.point; d != ImVec2{} )
        lastSegmentOffset = d;

    task_.textCenter = point3;

    task_.text.update();
    task_.textPos = task_.textCenter - task_.text.computedSize / 2;

    if ( lastSegmentOffset != ImVec2{} )
    {
        ImVec2 prevPoint = point3 - lastSegmentOffset;

        ImVec2 pointA = task_.textPos - task_.paddingA - buttonSpacingToPoint;
        ImVec2 pointB = task_.textPos + task_.text.computedSize + task_.paddingB + buttonSpacingToPoint;

        if ( ImGuiMath::CompareAll( prevPoint ) >= pointA && ImGuiMath::CompareAll( prevPoint ) < pointB )
        {
            ImVec2 offsetDir = ImGuiMath::normalize( lastSegmentOffset );

            ImVec2 absOffset(
                std::abs( ( offsetDir.x < 0 ? pointB.x : offsetDir.x > 0 ? pointA.x : 0 ) - prevPoint.x ),
                std::abs( ( offsetDir.y < 0 ? pointB.y : offsetDir.y > 0 ? pointA.y : 0 ) - prevPoint.y )
            );
            if ( offsetDir.x == 0 || ( std::abs( absOffset.y / offsetDir.y ) < std::abs( absOffset.x / offsetDir.x ) ) )
                absOffset.x = std::abs( absOffset.y / offsetDir.y * offsetDir.x );
            else
                absOffset.y = std::abs( absOffset.x / offsetDir.x * offsetDir.y );

            ImVec2 delta;

            if ( offsetDir.x > 0 )
                delta.x = absOffset.x;
            else if ( offsetDir.x < 0 )
                delta.x = -absOffset.x;

            if ( offsetDir.y > 0 )
                delta.y = absOffset.y;
            else if ( offsetDir.y < 0 )
                delta.y = -absOffset.y;

            task_.textPos += delta;
            task_.textCenter += delta;
        }
    }

    task_.textPos = ImGuiMath::round( task_.textPos );

    task_.clickableCornerA = task_.textPos - task_.paddingA;
    task_.clickableCornerB = task_.textPos + task_.text.computedSize + task_.paddingB;
    task_.enabled = !task_.object->isGlobalAncillary();

    // A non-owning pointer to our task_.
    params.tasks->push_back( { std::shared_ptr<void>{}, &task_ } );
}

ImGuiMeasurementIndicators::Text RenderNameObject::getObjectNameText( const VisualObject& object, ViewportId viewportId ) const
{
    (void)viewportId;
    return object.name();
}

ImGuiMeasurementIndicators::Text RenderNameObject::getObjectNameExtraText( const VisualObject& object, ViewportId viewportId ) const
{
    (void)object;
    (void)viewportId;
    return {};
}

}
