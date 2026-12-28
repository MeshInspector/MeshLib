#include "MRUIStyle.h"
#include "MRImGuiImage.h"
#include "MRRibbonButtonDrawer.h"
#include "MRColorTheme.h"
#include "MRRibbonConstants.h"
#include "MRViewer/MRUITestEngine.h"
#include "MRRibbonFontManager.h"
#include "ImGuiHelpers.h"
#include "ImGuiMenu.h"
#include "MRModalDialog.h"
#include "MRViewer/MRViewer.h"
#include "MRViewer/MRImGuiVectorOperators.h"
#include "MRRibbonFontHolder.h"
#include "MRI18n.h"
#include "MRMesh/MRSceneSettings.h"
#include "MRMesh/MRVector4.h"
#include "MRMesh/MRString.h"
#include "MRMesh/MRStringConvert.h"

#include <imgui_internal.h>


namespace MR
{

namespace UI
{

namespace detail
{
    static float sScale =
        #ifdef NDEBUG
        1;
        #else
        -1; // Use an invalid value to catch missing `setScale()`.
        #endif
}

float scale()
{
    assert( detail::sScale > 0 );
    return detail::sScale;
}

void detail::setScale( float newScale )
{
    detail::sScale = newScale;
    SceneSettings::setUIScale( newScale );
}

bool isItemActive( const char* name )
{
    return ImGui::GetActiveID() == ImGui::GetID( name );
}

[[nodiscard]] static ImGuiID stringToId( std::string_view key )
{
    return ImGui::GetID( key.data(), key.data() + key.size() );
}

bool StateStorage::readBool( std::string_view key, bool defaultValue )
{
    return ImGui::GetStateStorage()->GetBool( stringToId( key ), defaultValue );
}

void StateStorage::writeBool( std::string_view key, bool value )
{
    ImGui::GetStateStorage()->SetBool( stringToId( key ), value );
}

std::vector<std::unique_ptr<MR::ImGuiImage>> textures = std::vector<std::unique_ptr<MR::ImGuiImage>>( int( TextureType::Count ) );

std::unique_ptr<MR::ImGuiImage>& getTexture( TextureType type )
{
    const int typeInt = int( type );
    assert( typeInt < textures.size() && typeInt >= 0 );
    return textures[typeInt];
}

//////////////////////////////////////////////////////////////////////////

class StyleParamHolder
{
public:
    ~StyleParamHolder()
    {
        ImGui::PopStyleVar( varCount );
        ImGui::PopStyleColor( colorCount );
    }

    void addVar( ImGuiStyleVar var, float val )
    {
        ImGui::PushStyleVar( var, val );
        ++varCount;
    }
    void addVar( ImGuiStyleVar var, const ImVec2& val )
    {
        ImGui::PushStyleVar( var, val );
        ++varCount;
    }
    void addColor( ImGuiCol colorName, const Color& val )
    {
        ImGui::PushStyleColor( colorName, val.getUInt32() );
        ++colorCount;
    }

private:
    int varCount{ 0 };
    int colorCount{ 0 };
};

//////////////////////////////////////////////////////////////////////////

bool checkKey( ImGuiKey passedKey )
{
    if ( passedKey == ImGuiKey_None || ImGui::GetIO().KeyMods != ImGuiMod_None )
        return false;

    // if modal is open ImGui::GetIO().WantCaptureKeyboard will be always true,
    // so use special case for modals
    bool isAnyOpen = bool( ImGui::GetTopMostPopupModal() );
    if ( ( isAnyOpen && ImGui::IsAnyItemActive() ) || ( !isAnyOpen && ImGui::GetIO().WantCaptureKeyboard ) )
        return false;

    reserveKeyEvent( passedKey );
    bool pressed = false;
    if ( passedKey == ImGuiKey_Enter || passedKey == ImGuiKey_KeypadEnter )
        pressed = ImGui::IsKeyPressed( ImGuiKey_Enter ) || ImGui::IsKeyPressed( ImGuiKey_KeypadEnter );
    else
        pressed = ImGui::IsKeyPressed( passedKey );
    return pressed;
}

//////////////////////////////////////////////////////////////////////////


void init()
{
    auto& textureM = getTexture( TextureType::Mono );
    if ( !textureM )
        textureM = std::make_unique<ImGuiImage>();
    MeshTexture data;
    data.resolution = Vector2i( 1, 1 );
    data.pixels = { Color::white() };
    data.filter = FilterType::Linear;
    textureM->update( data );


    auto& textureG = getTexture( TextureType::Gradient );
    if ( !textureG )
        textureG = std::make_unique<ImGuiImage>();
    data.resolution = Vector2i( 1, 2 );
    data.pixels = {
        ColorTheme::getRibbonColor( ColorTheme::RibbonColorsType::GradientStart ),
        ColorTheme::getRibbonColor( ColorTheme::RibbonColorsType::GradientEnd )
    };
    data.filter = FilterType::Linear;
    textureG->update( data );


    auto& textureGb = getTexture( TextureType::GradientBtn );
    if ( !textureGb )
        textureGb = std::make_unique<ImGuiImage>();
    data.resolution = Vector2i( 4, 2 );
    data.pixels = {
        ColorTheme::getRibbonColor( ColorTheme::RibbonColorsType::GradBtnStart ),
        ColorTheme::getRibbonColor( ColorTheme::RibbonColorsType::GradBtnHoverStart ),
        ColorTheme::getRibbonColor( ColorTheme::RibbonColorsType::GradBtnActiveStart ),
        ColorTheme::getRibbonColor( ColorTheme::RibbonColorsType::GradBtnDisableStart ),
        ColorTheme::getRibbonColor( ColorTheme::RibbonColorsType::GradBtnEnd ),
        ColorTheme::getRibbonColor( ColorTheme::RibbonColorsType::GradBtnHoverEnd ),
        ColorTheme::getRibbonColor( ColorTheme::RibbonColorsType::GradBtnActiveEnd ),
        ColorTheme::getRibbonColor( ColorTheme::RibbonColorsType::GradBtnDisableEnd ),
    };
    data.filter = FilterType::Linear;
    textureGb->update( data );


    auto& textureGbSec = getTexture( TextureType::GradientBtnSecond );
    if ( !textureGbSec )
        textureGbSec = std::make_unique<ImGuiImage>();
    data.resolution = Vector2i( 4, 2 );
    data.pixels = {
        ColorTheme::getRibbonColor( ColorTheme::RibbonColorsType::GradBtnSecStyleStart ),
        ColorTheme::getRibbonColor( ColorTheme::RibbonColorsType::GradBtnSecStyleHoverStart ),
        ColorTheme::getRibbonColor( ColorTheme::RibbonColorsType::GradBtnSecStyleActiveStart ),
        ColorTheme::getRibbonColor( ColorTheme::RibbonColorsType::GradBtnDisableStart ),
        ColorTheme::getRibbonColor( ColorTheme::RibbonColorsType::GradBtnSecStyleEnd ),
        ColorTheme::getRibbonColor( ColorTheme::RibbonColorsType::GradBtnSecStyleHoverEnd ),
        ColorTheme::getRibbonColor( ColorTheme::RibbonColorsType::GradBtnSecStyleActiveEnd ),
        ColorTheme::getRibbonColor( ColorTheme::RibbonColorsType::GradBtnDisableEnd ),
    };
    data.filter = FilterType::Linear;
    textureGbSec->update( data );

    auto& textureGbGray = getTexture( TextureType::GradientBtnGray );
    if ( !textureGbGray )
        textureGbGray = std::make_unique<ImGuiImage>();
    auto grayStartColor = ColorTheme::getRibbonColor( ColorTheme::RibbonColorsType::RibbonButtonClicked );
    auto grayEndColor = grayStartColor - Color( 13, 13, 11, 0 );
    data.resolution = Vector2i( 4, 2 );
    data.pixels = {
        grayStartColor,
        grayStartColor + Color( 15, 15, 15, 0 ),
        grayStartColor - Color( 10, 10, 10, 0 ),
        ColorTheme::getRibbonColor( ColorTheme::RibbonColorsType::GradBtnDisableStart ),
        grayEndColor,
        grayEndColor + Color( 15, 15, 15, 0 ),
        grayEndColor - Color( 10, 10, 10, 0 ),
        ColorTheme::getRibbonColor( ColorTheme::RibbonColorsType::GradBtnDisableEnd ),
    };
    data.filter = FilterType::Linear;
    textureGbGray->update( data );

    auto& textureR = getTexture( TextureType::RainbowRect );
    if ( !textureR )
        textureR = std::make_unique<ImGuiImage>();
    const int resX = 4;
    const int resY = 2;
    data.resolution = Vector2i( resX, resY );
    data.pixels.resize( resX * resY );
    float h, r, g, b;
    for ( int i = 0; i < resX; ++i )
    {
        h = ( 3.5f - 2.f * i / ( resX - 1.f ) ) / 6.f;
        ImGui::ColorConvertHSVtoRGB( h, 1.f, 1.f, r, g, b );
        data.pixels[i] = Color( r, g, b );

        h = ( 5.f + 2.f * i / ( resX - 1.f ) ) / 6.f;
        if ( h > 1.f ) h -= 1.f;
        ImGui::ColorConvertHSVtoRGB( h, 1.f, 1.f, r, g, b );
        data.pixels[i + resX] = Color( r, g, b );
    }
    data.filter = FilterType::Linear;
    textureR->update( data );
}

ImGuiKey getImGuiModPrimaryCtrl()
{
    if ( getGlfwModPrimaryCtrl() == GLFW_MOD_CONTROL ||
        ( getGlfwModPrimaryCtrl() == GLFW_MOD_SUPER && ImGui::GetIO().ConfigMacOSXBehaviors ) ) // In new version of ImGui ImGuiMod_Ctrl is already swapped with ImGuiMod_Super internally, so we don't swap it on our end
    {
        return ImGuiMod_Ctrl;
    }
    else
        return ImGuiMod_Super;
}

ImGuiKey getImGuiModPrimarySuper()
{
    return getImGuiModPrimaryCtrl() == ImGuiMod_Ctrl ? ImGuiMod_Super : ImGuiMod_Ctrl;
}

const char* getImGuiPrimaryCtrlName()
{
    if ( ImGui::GetIO().ConfigMacOSXBehaviors )
        return getSuperModName();
    else
        return "Ctrl";
}

bool buttonEx( const char* label, const Vector2f& size_arg /*= Vector2f( 0, 0 )*/, const ButtonCustomizationParams& customParams )
{
    TestEngine::EntryAttributes attrs;
    if ( !customParams.enabled )
        attrs.disabledReason = "inactive";
    bool simulateClick = customParams.enableTestEngine && TestEngine::createButton(
        customParams.testEngineName.empty() ? label : customParams.testEngineName, attrs );
    assert( ( simulateClick <= customParams.enabled ) && "Trying to programmatically press a button, but it's inactive!" );
    if ( !customParams.enabled )
        simulateClick = false;

    // copy from ImGui::ButtonEx and replaced visualize part
    ImGuiWindow* window = ImGui::GetCurrentWindow();
    if ( window->SkipItems )
        return simulateClick;

    ImGuiContext& g = *GImGui;
    const ImGuiStyle& style = ImGui::GetStyle();
    const ImGuiID id = window->GetID( label );
    const ImVec2 label_size = ImGui::CalcTextSize( label, NULL, true );

    auto flags = customParams.flags;

    ImVec2 pos = window->DC.CursorPos;
    if ( ( flags & ImGuiButtonFlags_AlignTextBaseLine ) && style.FramePadding.y < window->DC.CurrLineTextBaseOffset ) // Try to vertically align buttons that are smaller/have no padding so that text baseline matches (bit hacky, since it shouldn't be a flag)
        pos.y += window->DC.CurrLineTextBaseOffset - style.FramePadding.y;
    ImVec2 size = ImGui::CalcItemSize( ImVec2(size_arg), label_size.x + style.FramePadding.x * 2.0f, label_size.y + style.FramePadding.y * 2.0f );

    const ImRect bb( pos, pos + size );
    ImGui::ItemSize( size, style.FramePadding.y );
    if ( !ImGui::ItemAdd( bb, id ) )
        return simulateClick;

    if ( g.LastItemData.ItemFlags & ImGuiItemFlags_ButtonRepeat )
        flags |= ImGuiItemFlags_ButtonRepeat;

    bool hovered, held;
    bool pressed = ImGui::ButtonBehavior( bb, id, &hovered, &held, flags );

    // Render
    ImGui::RenderNavCursor( bb, id );

    // replaced part
    // potential fail. need check that customTexture is good
    auto texture = ( customParams.customTexture || customParams.forceImGuiBackground ) ? customParams.customTexture : getTexture( TextureType::GradientBtn ).get();
    if ( texture )
    {
        const float textureU = 0.125f + ( !customParams.enabled ? 0.75f : ( held && hovered ) ? 0.5f : hovered ? 0.25f : 0.f );
        window->DrawList->AddImageRounded(
            texture->getImTextureId(),
            bb.Min, bb.Max,
            ImVec2( textureU, 0.25f ), ImVec2( textureU, 0.75f ),
            Color::white().getUInt32(), style.FrameRounding );
        if ( customParams.border )
            ImGui::RenderFrameBorder( bb.Min, bb.Max, style.FrameRounding );
    }
    else
    {
        ImGuiCol colIdx = ImGuiCol_Button;
        if ( !customParams.enabled )
        {
            if ( !customParams.forceImGuiBackground )
                colIdx = ImGuiCol_TextDisabled;
            else
                ImGui::BeginDisabled(); // correct mimic Dear ImGui behavior
        }
        else if ( hovered )
        {
            colIdx = held ? ImGuiCol_ButtonActive : ImGuiCol_ButtonHovered;
        }
        const ImU32 col = ImGui::GetColorU32( colIdx );
        if ( !customParams.enabled && customParams.forceImGuiBackground )
            ImGui::EndDisabled(); // correct mimic Dear ImGui behavior
        ImGui::RenderFrame( bb.Min, bb.Max, col, true, style.FrameRounding );
    }

    if ( g.LogEnabled )
        ImGui::LogSetNextTextDecoration( "[", "]" );
    StyleParamHolder sh;
    if ( !customParams.forceImguiTextColor )
        sh.addColor( ImGuiCol_Text, ColorTheme::getRibbonColor( ColorTheme::RibbonColorsType::GradBtnText ) );
    else if ( !customParams.enabled )
        ImGui::BeginDisabled(); // correct mimic Dear ImGui behavior

    ImGui::RenderTextClipped( bb.Min, bb.Max, label, NULL, &label_size, style.ButtonTextAlign, &bb );

    if ( customParams.underlineFirstLetter )
        ImGui::RenderTextClipped( bb.Min, bb.Max, "_", NULL, &label_size, style.ButtonTextAlign, &bb);

    if ( !customParams.enabled && customParams.forceImguiTextColor )
        ImGui::EndDisabled(); // correct mimic Dear ImGui behavior

    IMGUI_TEST_ENGINE_ITEM_INFO( id, label, g.LastItemData.StatusFlags );

    return ( pressed || simulateClick ) && customParams.enabled;
}

bool buttonEx( const char* label, bool active, const Vector2f& size /*= Vector2f( 0, 0 )*/, ImGuiButtonFlags flags /*= ImGuiButtonFlags_None*/, const ButtonCustomizationParams& customParams /*= {} */ )
{
    auto paramscpy = customParams;
    paramscpy.enabled = active;
    paramscpy.flags = flags;
    return buttonEx( label, size, paramscpy );
}

bool button( const char* label, bool active, const Vector2f& size /*= Vector2f( 0, 0 )*/, ImGuiKey key /*= ImGuiKey_None */ )
{
    const ImGuiStyle& style = ImGui::GetStyle();
    StyleParamHolder sh;
    sh.addVar( ImGuiStyleVar_FramePadding, ImVec2( style.FramePadding.x, cGradientButtonFramePadding * UI::scale() ) );

    bool sameKey = std::string_view( ImGui::GetKeyName( key ) ) == std::string_view( label, 1 );
    return buttonEx( label, size, { .enabled = active, .underlineFirstLetter = sameKey } ) || ( active && checkKey( key ) );
}

bool buttonCommonSize( const char* label, const Vector2f& size /*= Vector2f( 0, 0 )*/, ImGuiKey key /*= ImGuiKey_None */ )
{
    bool sameKey = std::string_view( ImGui::GetKeyName( key ) ) == std::string_view( label, 1 );
    return buttonEx( label, size, { .underlineFirstLetter = sameKey } ) || checkKey( key );
}

bool buttonUnique( const char* label, int* value, int ownValue, const Vector2f& size /*= Vector2f( 0, 0 )*/, ImGuiKey key /*= ImGuiKey_None*/ )
{
    Color clearBlue = ColorTheme::getRibbonColor( ColorTheme::RibbonColorsType::SelectedObjectFrame );
    Color bgColor = ColorTheme::getRibbonColor( ColorTheme::RibbonColorsType::BackgroundSecStyle );
    Color textColor = ColorTheme::getRibbonColor( ColorTheme::RibbonColorsType::Text );

    StyleParamHolder sh;
    sh.addVar( ImGuiStyleVar_FramePadding, { ( cButtonPadding + 1 ) * UI::scale(), cButtonPadding * UI::scale() } );
    sh.addVar( ImGuiStyleVar_ItemSpacing, { ImGui::GetStyle().ItemSpacing.x * 0.7f,  cDefaultItemSpacing * 2 * UI::scale() } );

    sh.addColor( ImGuiCol_Button, *value == ownValue ? clearBlue : bgColor );
    sh.addColor( ImGuiCol_Text, *value == ownValue ? Color::white() : textColor );

    ButtonCustomizationParams params;
    params.forceImGuiBackground = true;
    params.forceImguiTextColor = true;
    params.underlineFirstLetter = std::string_view( ImGui::GetKeyName( key ) ) == std::string_view( label, 1 );

    auto res = buttonEx( label, ImVec2( size.x, size.y ), params ) || checkKey( key );
    if ( res )
        value[0] = ownValue;

    return res;
}

void drawPoltHorizontalAxis( const PlotAxis& plotAxis )
{
    auto drawList = ImGui::GetWindowDrawList();

    const auto font = ImGui::GetFont();
    const ImU32 color = ImGui::GetColorU32( ImGui::GetStyle().Colors[ImGuiCol_Text] );
    const auto fontSize = ImGui::GetFontSize();

    const float scrollY = ImGui::GetScrollY();

    float length = plotAxis.maxValue - plotAxis.minValue;
    int numDashes = std::max( 1, int( plotAxis.size / ( plotAxis.optimalLenth * UI::scale() ) ) ) + 1;
    float axisStep = std::max( 1.0f, float( int( length / ( numDashes - 1 ) ) ) );
    numDashes = int( length / axisStep + 1 );
    float step = plotAxis.size / length * axisStep;

    float len = 0;

    float padding = plotAxis.textPadding * UI::scale();
    float lenDash = plotAxis.lenDash * UI::scale();
    float lenDashWithText = plotAxis.lenDashWithText * UI::scale();

    for ( size_t i = 0; i < numDashes; i++ )
    {
        float x = plotAxis.startAxisPoint.x + step * i;
        const auto value = plotAxis.minValue + axisStep * i;

        auto text = valueToImGuiFormatString( value, plotAxis.labelFormatParams );
        auto end = text.find("#");
        auto textSize = ImGui::CalcTextSize( text.c_str(), text.c_str() + end );

        auto withText = i % plotAxis.textDashIndicesStep == 0;
        if ( withText )
            len = lenDashWithText;
        else
            len = lenDash;

        ImVec2 pos( x, plotAxis.startAxisPoint.y - len - scrollY );
        drawList->AddLine( ImVec2( x, plotAxis.startAxisPoint.y - scrollY ), pos, color );
        if ( withText )
            drawList->AddText(
                font,
                fontSize,
                ImVec2( pos.x - textSize.x / 2.0f, pos.y - textSize.y - padding ),
                color,
                text.c_str(),
                text.c_str() + end );
    }
}

void drawPoltVerticalAxis( const PlotAxis& plotAxis )
{
    auto drawList = ImGui::GetWindowDrawList();

    const auto font = ImGui::GetFont();
    const ImU32 color = ImGui::GetColorU32( ImGui::GetStyle().Colors[ImGuiCol_Text] );
    const auto fontSize = ImGui::GetFontSize();

    float length = plotAxis.maxValue - plotAxis.minValue;
    int numDashes = std::max( 1, int( plotAxis.size / ( plotAxis.optimalLenth * UI::scale() ) ) ) + 1;
    float axisStep = float( length / ( numDashes - 1 ) );
    float step = plotAxis.size / length * axisStep;

    float len = 0;

    float padding = plotAxis.textPadding * UI::scale();
    float lenDash = plotAxis.lenDash * UI::scale();
    float lenDashWithText = plotAxis.lenDashWithText * UI::scale();

    for ( size_t i = 0; i < numDashes; i++ )
    {
        float y = plotAxis.startAxisPoint.y - step * i;
        const auto value = plotAxis.minValue + axisStep * i;

        auto text = valueToImGuiFormatString( value, plotAxis.labelFormatParams );
        auto end = text.find( "#" );
        auto textSize = ImGui::CalcTextSize( text.c_str(), text.c_str() + end );

        auto withText = i % plotAxis.textDashIndicesStep == 0;
        if ( withText )
            len = lenDashWithText;
        else
            len = lenDash;

        ImVec2 pos( plotAxis.startAxisPoint.x + len, y );
        drawList->AddLine( ImVec2( plotAxis.startAxisPoint.x, y ), pos, color );
        if ( withText )
            drawList->AddText(
                font,
                fontSize,
                ImVec2( pos.x + padding, pos.y - textSize.y / 2.0f ),
                color,
                text.c_str(),
                text.c_str() + end );
    }
}

bool buttonIconEx(
    const std::string& name,
    const Vector2f& iconSize,
    const std::string& text,
    const ImVec2& buttonSize,
    const ButtonIconCustomizationParams& params )
{
    ImGui::BeginGroup();
    const auto scroll = ImVec2( ImGui::GetScrollX(), ImGui::GetScrollY() );
    const auto startButtonPos = ImGui::GetCursorPos();
    ImVec2 endButtonPos( startButtonPos.x + buttonSize.x, startButtonPos.y + buttonSize.y );
    const auto winPos = ImGui::GetWindowPos();
    const auto& style = ImGui::GetStyle();

    ImVec2 minClip = winPos + startButtonPos - scroll;
    ImVec2 maxClip( minClip.x + buttonSize.x, minClip.y + buttonSize.y );

    std::string buttonText = "##" + text;

    auto backupUnderline = params.baseParams.underlineFirstLetter;
    // we will `underlineFirstLetter` later in this function, so disable it, not to have floating underline (along with correct one that we will render later)
    // const_cast to avoid full params copy for simple change of `underlineFirstLetter`
    if ( backupUnderline ) const_cast< ButtonIconCustomizationParams& >( params ).baseParams.underlineFirstLetter = false;
    bool res = UI::buttonEx( buttonText.c_str(), Vector2f( buttonSize.x, buttonSize.y ), params.baseParams );
    if ( backupUnderline ) const_cast< ButtonIconCustomizationParams& >( params ).baseParams.underlineFirstLetter = true;
    ImGui::SameLine();

    ImGui::GetWindowDrawList()->PushClipRect( minClip, maxClip, true );

    const auto cFontSize = ImGui::GetFontSize();
    const char* startWord = 0;
    const char* endWord = 0;

    struct StringDetail
    {
        float lenght = 0;
        const char* start = 0;
        const char* end = 0;
    };
    std::vector<StringDetail> vecDetail;

    StringDetail curDetail;
    curDetail.start = text.data();
    float maxLineLength = 0.0f;

    const float cLineAvailableWidth = params.textUnderImage ? buttonSize.x - 2.0f * style.FramePadding.x : buttonSize.x - iconSize.x - style.ItemInnerSpacing.x;
    const float cSpaceWidth = ImGui::CalcTextSize( " " ).x;

    auto printLine = [&] ( const StringDetail& strDetail )
    {
        vecDetail.push_back( strDetail );
        if ( strDetail.lenght > maxLineLength )
            maxLineLength = strDetail.lenght;
    };
    auto sumLength = [&] ( float oldLength, float additionalLength )
    {
        if ( oldLength == 0 )
            return additionalLength;
        else
            return oldLength + cSpaceWidth + additionalLength;
    };

    auto sharpsPos = text.find( "##" );
    std::string_view textView = std::string_view( text.c_str(), sharpsPos == std::string::npos ? text.size() : sharpsPos );
    auto endText = textView.end();
    if ( textView.begin() != endText )
    {
        split( textView, " ", [&] ( std::string_view str )
        {
            startWord = str.data();
            endWord = &str.back() + 1;
            bool forcePrint = endText == str.end();
            auto curTextSize = ImGui::CalcTextSize( startWord, endWord );
            if ( sumLength( curDetail.lenght, curTextSize.x ) > cLineAvailableWidth )
            {
                curDetail.end = startWord;
                if ( curDetail.lenght == 0 )
                {
                    curDetail.end = endWord;
                    curDetail.lenght = curTextSize.x;
                }
                printLine( curDetail );
                curDetail = { curTextSize.x, startWord, endWord };
                if ( forcePrint && vecDetail.back().end != endWord )
                    printLine( curDetail );
            }
            else if ( forcePrint )
            {
                curDetail.end = endWord;
                curDetail.lenght = sumLength( curDetail.lenght, curTextSize.x );
                printLine( curDetail );
            }
            else
            {
                curDetail.lenght = sumLength( curDetail.lenght, curTextSize.x );
            }
            startWord = endWord;

            return false;
        } );
    }

    ImVec2 startPosIcon;
    ImVec2 startPosText;
    if ( params.textUnderImage )
    {
        float iconYPadding = 0.0f;
        float textYPadding = 0.0f;
        if ( vecDetail.empty() )
        {
            iconYPadding = ( buttonSize.y - iconSize.y ) / 2.0f;
            iconYPadding = std::max( iconYPadding, style.FramePadding.y );
        }
        else
        {
            auto freeYSpace = std::max( 0.0f, buttonSize.y - iconSize.y - vecDetail.size() * cFontSize );
            textYPadding = std::clamp( freeYSpace - 2 * style.FramePadding.y - 1, 0.0f, freeYSpace / 3.0f );
            iconYPadding = textYPadding > style.FramePadding.y ? textYPadding : style.FramePadding.y;
        }
        startPosIcon = ImVec2( ( startButtonPos.x + endButtonPos.x - iconSize.x ) / 2.0f, startButtonPos.y + iconYPadding );
        startPosText = ImVec2( ( startButtonPos.x + endButtonPos.x ) / 2.0f, startPosIcon.y + iconSize.y + textYPadding );
    }
    else
    {
        maxLineLength += cSpaceWidth; // to compensate icon inner spacing
        auto localPadding = ( buttonSize.x - iconSize.x - maxLineLength - style.ItemInnerSpacing.x ) / 2.0f;
        localPadding = std::max( localPadding, style.FramePadding.x );
        if ( vecDetail.empty() )
            startPosIcon = ImVec2( ( startButtonPos.x + endButtonPos.x - iconSize.x ) / 2.0f, ( startButtonPos.y + endButtonPos.y - iconSize.y ) / 2.0f );
        else
            startPosIcon = ImVec2( startButtonPos.x + localPadding, ( startButtonPos.y + endButtonPos.y - iconSize.y ) / 2.0f );
        startPosText = ImVec2( startPosIcon.x + iconSize.x + style.ItemInnerSpacing.x + maxLineLength * 0.5f, ( startButtonPos.y + endButtonPos.y - vecDetail.size() * cFontSize ) / 2.0f );
    }
    ImGui::SetCursorPos( startPosIcon );

    const float maxSize = std::max( iconSize.x, iconSize.y );
    auto icon = RibbonIcons::findByName( name, maxSize, RibbonIcons::ColorType::White, RibbonIcons::IconType::IndependentIcons );

    StyleParamHolder sh;
    if ( !params.baseParams.forceImguiTextColor )
        sh.addColor( ImGuiCol_Text, ColorTheme::getRibbonColor( ColorTheme::RibbonColorsType::GradBtnText ) );

    const ImVec4 multColor = params.iconColor ? *params.iconColor : ImGui::GetStyleColorVec4( ImGuiCol_Text );

    if ( icon )
        ImGui::Image( *icon, { iconSize.x , iconSize.y }, multColor );
    else
    {
        assert( false );
        ImGui::Dummy( iconSize );
    }

    ImGui::SameLine();

    const auto font = ImGui::GetFont();
    const ImU32 color = ImGui::GetColorU32( style.Colors[ImGuiCol_Text] );

    size_t numStr = 0;
    for ( const auto& detail : vecDetail )
    {
        ImVec2 screenPos = winPos - scroll;
        screenPos.x += startPosText.x - detail.lenght / 2.0f;
        screenPos.y += startPosText.y + ( cFontSize )*numStr;
        ImGui::GetWindowDrawList()->AddText(
                font,
                cFontSize,
                screenPos,
                color,
                detail.start,
                detail.end );
        if ( numStr == 0 && params.baseParams.underlineFirstLetter )
            ImGui::GetWindowDrawList()->AddText( font, cFontSize, screenPos, color, "_" );

        numStr++;
    }

    ImGui::GetWindowDrawList()->PopClipRect();
    ImGui::EndGroup();

    return res;
}

bool buttonUniqueIcon(
    const std::string& iconName,
    const Vector2f& iconSize,
    const std::string& text,
    const ImVec2& buttonSize,
    int* value,
    int ownValue,
    bool textUnderIcon /*= true*/,
    ImGuiKey key /*= ImGuiKey_None*/ )
{
    StyleParamHolder sh;
    if ( *value == ownValue )
    {
        sh.addColor( ImGuiCol_Text, Color::white() );
        sh.addColor( ImGuiCol_Button, ColorTheme::instance().getRibbonColor( ColorTheme::RibbonColorsType::SelectedObjectFrame ) );
    }
    else
    {
        sh.addColor( ImGuiCol_Text, ColorTheme::getRibbonColor( ColorTheme::RibbonColorsType::Text ) );
        sh.addColor( ImGuiCol_Button, ColorTheme::getRibbonColor( ColorTheme::RibbonColorsType::BackgroundSecStyle ) );
    }
    auto res = UI::buttonIconFlatBG( iconName, iconSize, text, buttonSize, textUnderIcon, key ) || checkKey( key );
    if ( res )
        value[0] = ownValue;

    return res;
}

bool toggle( const char* label, bool* value )
{
    // mostly copy-pasted from ImGui::Checkbox
    ImGuiContext& g = *ImGui::GetCurrentContext();
    ImGuiWindow* window = g.CurrentWindow;
    if ( !window || window->SkipItems || !value )
        return false;
    const ImGuiStyle& style = ImGui::GetStyle();

    StyleParamHolder sh;
    sh.addVar( ImGuiStyleVar_ItemInnerSpacing, ImVec2( cRadioInnerSpacingX * UI::scale(), style.ItemInnerSpacing.y * UI::scale() ) );
    sh.addVar( ImGuiStyleVar_FramePadding, { cCheckboxPadding * UI::scale(), cCheckboxPadding * UI::scale() } );


    const ImGuiID id = window->GetID( label );
    const ImVec2 label_size = ImGui::CalcTextSize( label, NULL, true );

    const float height = ImGui::GetFrameHeight();
    const float width = 1.8f * height;
    const ImVec2 pos = window->DC.CursorPos;
    const ImRect total_bb( pos, ImVec2( pos.x + width + ( label_size.x > 0.0f ? style.ItemInnerSpacing.x + label_size.x : 0.0f ), pos.y + label_size.y + style.FramePadding.y * 2.0f ) );
    ImGui::ItemSize( total_bb, style.FramePadding.y );
    if ( !ImGui::ItemAdd( total_bb, id ) )
    {
        IMGUI_TEST_ENGINE_ITEM_INFO( id, label, g.LastItemData.StatusFlags | ImGuiItemStatusFlags_Checkable | ( *v ? ImGuiItemStatusFlags_Checked : 0 ) );
        return false;
    }
    bool hovered, held;
    bool pressed = ImGui::ButtonBehavior( total_bb, id, &hovered, &held );
    if ( pressed )
    {
        *value = !( *value );
        ImGui::MarkItemEdited( id );
    }
    const ImRect check_bb( pos, ImVec2( pos.x + width, pos.y + height ) );

    // draw toggle instead of checkbox
    Color bgColor;
    if ( hovered )
        bgColor = ColorTheme::getRibbonColor( ColorTheme::RibbonColorsType::DialogTabActiveHovered );
    else
        bgColor = ColorTheme::getRibbonColor( *value ? ColorTheme::RibbonColorsType::DialogTabActive : ColorTheme::RibbonColorsType::Borders );
    Color toggleColor = *value ? Color::white() : ColorTheme::getRibbonColor( ColorTheme::RibbonColorsType::Text );

    auto drawList = window->DrawList;
    const float radius = height * 0.5f;
    drawList->AddRectFilled( check_bb.Min, check_bb.Max, bgColor.getUInt32(), radius );
    drawList->AddCircleFilled( pos + ImVec2( *value ? width - radius : radius, radius ), radius - 2 * UI::scale(), toggleColor.getUInt32() );

    ImVec2 label_pos = ImVec2( check_bb.Max.x + style.ItemInnerSpacing.x, check_bb.Min.y + style.FramePadding.y );
    if ( g.LogEnabled )
        ImGui::LogRenderedText( &label_pos, *value ? "[x]" : "[ ]" );
    if ( label_size.x > 0.0f )
        ImGui::RenderText( label_pos, label );

    IMGUI_TEST_ENGINE_ITEM_INFO( id, label, g.LastItemData.StatusFlags | ImGuiItemStatusFlags_Checkable | ( *v ? ImGuiItemStatusFlags_Checked : 0 ) );
    return pressed;
}

static bool checkboxWithoutTestEngine( const char* label, bool* value )
{
    const ImGuiStyle& style = ImGui::GetStyle();

    StyleParamHolder sh;
    sh.addVar( ImGuiStyleVar_ItemInnerSpacing, ImVec2( cRadioInnerSpacingX * UI::scale(), style.ItemInnerSpacing.y * UI::scale() ) );
    auto& texture = getTexture( TextureType::Gradient );
    if ( !texture )
        return ImGui::Checkbox( label, value );

    if ( *value )
        sh.addColor( ImGuiCol_FrameBg, Color::transparent() );
    sh.addColor( ImGuiCol_CheckMark, Color::white() );
    sh.addVar( ImGuiStyleVar_FrameBorderSize, 1.5f );
    sh.addVar( ImGuiStyleVar_FramePadding, { cCheckboxPadding * UI::scale(), cCheckboxPadding * UI::scale() } );

    auto window = ImGui::GetCurrentContext()->CurrentWindow;
    const float clickSize = ImGui::GetFrameHeight();

    ImVec2 pos = window->DC.CursorPos;
    const ImRect bb( pos, ImVec2( pos.x + clickSize, pos.y + clickSize ) );

    if ( value && *value )
        ImGui::GetCurrentContext()->CurrentWindow->DrawList->AddImageRounded(
            texture->getImTextureId(),
            bb.Min, bb.Max,
            ImVec2( 0.5f, 0.25f ), ImVec2( 0.5f, 0.75f ),
            Color::white().getUInt32(), style.FrameRounding * 0.5f );

    //code of this lambda is copied from ImGui::Checkbox in order to decrease thickness and change appearance of the check mark
    auto drawCustomCheckbox = [] ( const char* label, bool* v )
    {
        if ( !ImGui::GetCurrentContext() || !v )
            return false;

        ImGuiContext& g = *ImGui::GetCurrentContext();
        ImGuiWindow* window = g.CurrentWindow;
        if ( !window || window->SkipItems )
            return false;

        const ImGuiStyle& style = ImGui::GetStyle();
        const ImGuiID id = window->GetID( label );
        const ImVec2 label_size = ImGui::CalcTextSize( label, NULL, true );

        const float square_sz = ImGui::GetFrameHeight();
        const ImVec2 pos = window->DC.CursorPos;
        const ImRect total_bb( pos, ImVec2( pos.x + square_sz + ( label_size.x > 0.0f ? style.ItemInnerSpacing.x + label_size.x : 0.0f ), pos.y + label_size.y + style.FramePadding.y * 2.0f ) );
        ImGui::ItemSize( total_bb, style.FramePadding.y );
        if ( !ImGui::ItemAdd( total_bb, id ) )
        {
            IMGUI_TEST_ENGINE_ITEM_INFO( id, label, g.LastItemData.StatusFlags | ImGuiItemStatusFlags_Checkable | ( *v ? ImGuiItemStatusFlags_Checked : 0 ) );
            return false;
        }

        bool hovered, held;
        bool pressed = ImGui::ButtonBehavior( total_bb, id, &hovered, &held );
        if ( pressed )
        {
            *v = !( *v );
            ImGui::MarkItemEdited( id );
        }

        const ImRect check_bb( pos, ImVec2( pos.x + square_sz, pos.y + square_sz ) );
        ImGui::RenderNavCursor( total_bb, id );

        if ( !*v )
            ImGui::RenderFrame( check_bb.Min, check_bb.Max, ImGui::GetColorU32( ( held && hovered ) ? ImGuiCol_FrameBgActive : hovered ? ImGuiCol_FrameBgHovered : ImGuiCol_FrameBg ), true, style.FrameRounding * 0.5f );

        ImU32 check_col = ImGui::GetColorU32( ImGuiCol_CheckMark );
        bool mixed_value = ( g.LastItemData.ItemFlags & ImGuiItemFlags_MixedValue ) != 0;
        if ( mixed_value )
        {
            // Undocumented tristate/mixed/indeterminate checkbox (#2644)
            // This may seem awkwardly designed because the aim is to make ImGuiItemFlags_MixedValue supported by all widgets (not just checkbox)
            ImVec2 pad( ImMax( 1.0f, IM_TRUNC( square_sz / 3.6f ) ), ImMax( 1.0f, IM_TRUNC( square_sz / 3.6f ) ) );
            window->DrawList->AddRectFilled( { check_bb.Min.x + pad.x,  check_bb.Min.y + pad.y }, { check_bb.Max.x - pad.x, check_bb.Max.y - pad.y }, check_col, style.FrameRounding );
        }
        else if ( *v )
        {
            const float pad = ImMax( 1.0f, IM_TRUNC( square_sz / 6.0f ) );
            auto renderCustomCheckmark = [] ( ImDrawList* draw_list, ImVec2 pos, ImU32 col, float sz )
            {
                const float thickness = ImMax( sz * 0.15f, 1.0f );
                sz -= thickness * 0.5f;
                pos = ImVec2( pos.x + thickness * 0.25f, pos.y + thickness * 0.25f );

                const float half = sz * 0.5f;
                const float ninth = sz / 9.0f;
                const ImVec2 startPoint{ pos.x + ninth, pos.y + half };
                const ImVec2 anglePoint{ pos.x + half, pos.y + sz - ninth };
                const ImVec2 endPoint{ pos.x + sz - ninth, pos.y + ninth * 2.0f };

                draw_list->PathLineTo( startPoint );
                draw_list->PathLineTo( anglePoint );
                draw_list->PathLineTo( endPoint );
                draw_list->PathStroke( col, 0, thickness );

                const float radius = thickness * 0.5f;
                draw_list->AddCircleFilled( startPoint, radius, col );
                draw_list->AddCircleFilled( anglePoint, radius, col );
                draw_list->AddCircleFilled( endPoint, radius, col );
            };
            renderCustomCheckmark( window->DrawList, { check_bb.Min.x + pad, check_bb.Min.y + pad }, check_col, square_sz - pad * 2.0f );
        }

        ImVec2 label_pos = ImVec2( check_bb.Max.x + style.ItemInnerSpacing.x, check_bb.Min.y + style.FramePadding.y );
        if ( g.LogEnabled )
            ImGui::LogRenderedText( &label_pos, mixed_value ? "[~]" : *v ? "[x]" : "[ ]" );
        if ( label_size.x > 0.0f )
            ImGui::RenderText( label_pos, label );

        IMGUI_TEST_ENGINE_ITEM_INFO( id, label, g.LastItemData.StatusFlags | ImGuiItemStatusFlags_Checkable | ( *v ? ImGuiItemStatusFlags_Checked : 0 ) );
        return pressed;
    };

    bool res = drawCustomCheckbox( label, value );

    return res;
}

bool checkbox( const char* label, bool* value )
{
    bool ret = checkboxWithoutTestEngine( label, value );

    if ( auto opt = TestEngine::createValue( label, *value, false, true ) )
    {
        *value = *opt;
        ret = true;
        ImGui::MarkItemEdited( ImGui::GetID( label ) );
    }

    return ret;
}

bool checkboxOrFixedValue( const char* label, bool* value, std::optional<bool> valueOverride )
{
    if ( !valueOverride )
        return checkbox( label, value );

    StyleParamHolder sh;
    const auto disColor = ImGui::GetStyleColorVec4( ImGuiCol_TextDisabled );
    sh.addColor( ImGuiCol_Text, Color( disColor.x, disColor.y, disColor.z, disColor.w ) );

    ImGui::PushItemFlag( ImGuiItemFlags_Disabled, true );
    checkboxWithoutTestEngine( label, &*valueOverride );
    ImGui::PopItemFlag();
    return false;
}

bool checkboxValid( const char* label, bool* value, bool valid )
{
    return checkboxOrFixedValue( label, value, valid ? std::nullopt : std::optional( false ) );
}

bool checkboxMixed( const char* label, bool* value, bool mixed )
{
    if ( mixed )
    {
        ImGui::PushItemFlag( ImGuiItemFlags_MixedValue, true );
        bool ret = checkboxWithoutTestEngine( label, value );
        ImGui::PopItemFlag();

        // Allow resetting from -1 to either 0 or 1.
        if ( int fakeValue = -1; auto opt = TestEngine::createValue( label, fakeValue, -1, 1 ) )
        {
            if ( *opt != -1 )
            {
                *value = bool( *opt );
                ret = true;
                ImGui::MarkItemEdited( ImGui::GetID( label ) );
            }
        }

        return ret;
    }
    else
    {
        return checkbox( label, value );
    }
}

// Helper function for `checkboxOrModifier` and `radioButtonOrModifier`
static std::string modifiersToString( int modifiers )
{
    std::string modsText;
    for ( const auto& [bit, name] : {
        std::pair( ImGuiMod_Ctrl, getImGuiPrimaryCtrlName() ),
        std::pair( ImGuiMod_Super, getSuperModName() ),
        std::pair( ImGuiMod_Shift, "Shift" ),
        std::pair( ImGuiMod_Alt, getAltModName() ),
    } )
    {
        if ( modifiers & bit )
        {
            modifiers &= ~bit;
            if ( !modsText.empty() )
                modsText += '+';
            modsText += name;
        }
    }
    assert( modifiers == 0 && "Don't know the name of this modifier!" );
    return modsText;
}

bool checkboxOrModifier( const char* label, CheckboxOrModifierState& value, int modifiers, int respectedModifiers, std::optional<bool> valueOverride )
{
    assert( modifiers != 0 );

    if ( respectedModifiers == -1 )
        respectedModifiers = modifiers;

    assert( ( respectedModifiers & modifiers ) == modifiers && "`respectedModifiers` must be a superset of `modifiers`." );

    // Unsure if `!valueOverride &&` is a good idea here. Sounds good on the surface, to prevent silent value modifications via the modifier while
    //   the override is active. And delaying it until it becomes inactive would be weird too.
    bool modHeld = !valueOverride && ( ImGui::GetIO().KeyMods & respectedModifiers ) == modifiers;

    bool modChanged = value.modifierHeld != modHeld;
    value.modifierHeld = modHeld;

    bool ret = checkboxOrFixedValue( label, &value.baseValue, valueOverride ? valueOverride : modHeld ? std::optional( bool( value ) ) : std::nullopt );

    { // Modifiers hint.
        std::string modsText = modifiersToString( modifiers );
        ImGui::SameLine();
        // ImGui::SetCursorPosY( ImGui::GetCursorPosY() + cCheckboxPadding * ImGuiMenu::instance()->menu_scaling() );
        // alignTextToCheckBox( ImGuiMenu::instance()->menu_scaling() );
        // Neither of above is needed, the UI::checkbox... functions align the following text automatically
        ImGui::TextDisabled( "[%s]", modsText.c_str() );
    }

    if ( modChanged )
    {
        ret = true;
        // Consider changes made with modifiers not permanent, IsItemDeactivatedAfterEdit() not affected
        // Actually, having two active elements (activated with mouse and with mods) confuses ImGui, better avoid it
        // detail::markItemEdited( ImGui::GetID( label ) );
    }

    return ret;
}

bool radioButton( const char* label, int* value, int valButton )
{
    const bool simulateClick = TestEngine::createButton( label );
    if ( simulateClick )
        *value = valButton;

    const ImGuiStyle& style = ImGui::GetStyle();

    StyleParamHolder sh;
    sh.addVar( ImGuiStyleVar_ItemInnerSpacing, ImVec2( cRadioInnerSpacingX * UI::scale(), style.ItemInnerSpacing.y * UI::scale() ) );

    auto& texture = getTexture( TextureType::Gradient );
    if ( !texture )
    {
        const bool res = ImGui::RadioButton( label, value, valButton );
        return res;
    }

    sh.addColor( ImGuiCol_FrameBg, Color::transparent() );
    sh.addColor( ImGuiCol_CheckMark, Color::white() );
    sh.addVar( ImGuiStyleVar_FrameBorderSize, 1.0f );

    auto window = ImGui::GetCurrentContext()->CurrentWindow;

    const float clickSize = cRadioButtonSize * UI::scale();

    ImVec2 pos = window->DC.CursorPos;
    const ImRect bb( pos, ImVec2( pos.x + clickSize, pos.y + clickSize ) );

    if ( value && *value == valButton )
        ImGui::GetCurrentContext()->CurrentWindow->DrawList->AddImageRounded(
            texture->getImTextureId(),
            bb.Min, bb.Max,
            ImVec2( 0.5f, 0.25f ), ImVec2( 0.5f, 0.75f ),
            Color::white().getUInt32(), clickSize * 0.5f );

    //code of this lambda is copied from ImGui::RadioBitton in order to decrease size of the central circle
    auto drawCustomRadioButton = [clickSize, &style] ( const char* label, int* v, int v_button )
    {
        if ( !ImGui::GetCurrentContext() || !v )
            return false;

        ImGuiContext& g = *ImGui::GetCurrentContext();
        ImGuiWindow* window = g.CurrentWindow;
        if ( !window || window->SkipItems )
            return false;

        const ImGuiID id = window->GetID( label );
        const ImVec2 label_size = ImGui::CalcTextSize( label, NULL, true );

        const ImVec2 pos = window->DC.CursorPos;
        const ImRect check_bb( pos, ImVec2( pos.x + clickSize, pos.y + clickSize ) );
        const ImRect total_bb( pos, ImVec2( pos.x + clickSize + ( label_size.x > 0.0f ? style.ItemInnerSpacing.x + label_size.x : 0.0f ), pos.y + label_size.y + style.FramePadding.y * 2.0f ) );
        ImGui::ItemSize( total_bb, std::ceil( ( clickSize - label_size.y ) * 0.5f ) );
        if ( !ImGui::ItemAdd( total_bb, id ) )
            return false;

        ImVec2 center = check_bb.GetCenter();
        const float radius = clickSize * 0.5f;

        bool hovered, held;
        bool pressed = ImGui::ButtonBehavior( total_bb, id, &hovered, &held );
        if ( pressed )
        {
            ImGui::MarkItemEdited( id );
            *v = v_button;
        }

        ImGui::RenderNavCursor( total_bb, id );

        const bool active = *v == v_button;
        if ( active )
        {
            window->DrawList->AddCircleFilled( center, radius, ImGui::GetColorU32( ( held && hovered ) ? ImGuiCol_FrameBgActive : hovered ? ImGuiCol_FrameBgHovered : ImGuiCol_FrameBg ), 16 );
            const float pad = ImMax( 1.0f, IM_TRUNC( clickSize * 0.3f ) );
            window->DrawList->AddCircleFilled( center, radius - pad, ImGui::GetColorU32( ImGuiCol_CheckMark ), 16 );
        }
        else
        {
            window->DrawList->AddCircleFilled( center, radius, ImGui::GetColorU32( ( held && hovered ) ? ImGuiCol_FrameBgActive : hovered ? ImGuiCol_FrameBgHovered : ImGuiCol_FrameBg ), 16 );
            if ( style.FrameBorderSize > 0.0f )
            {
                const float thickness = 1.5f * UI::scale();
                window->DrawList->AddCircle( center, radius, ImGui::GetColorU32( ImGuiCol_Border ), 16, style.FrameBorderSize * thickness );
            }
        }

        const float textHeight = ImGui::GetTextLineHeight();
        const float textCenterToY = textHeight - std::ceil( textHeight / 2.f );
        ImVec2 label_pos = ImVec2( check_bb.Max.x + style.ItemInnerSpacing.x, ( check_bb.Min.y + check_bb.Max.y ) / 2.f - textCenterToY );
        ImGui::RenderText( label_pos, label );

        IMGUI_TEST_ENGINE_ITEM_INFO( id, label, g.LastItemData.StatusFlags );
        return pressed;
    };

    return drawCustomRadioButton( label, value, valButton ) || simulateClick;
}

bool radioButtonOrFixedValue( const char* label, int* value, int valButton, std::optional<int> valueOverride )
{
    if ( !valueOverride )
        return radioButton( label, value, valButton );

    StyleParamHolder sh;
    const auto disColor = ImGui::GetStyleColorVec4( ImGuiCol_TextDisabled );
    sh.addColor( ImGuiCol_Text, Color( disColor.x, disColor.y, disColor.z, disColor.w ) );

    ImGui::PushItemFlag( ImGuiItemFlags_Disabled, true );
    radioButton( label, &*valueOverride, valButton );
    ImGui::PopItemFlag();
    return false;
}

bool radioButtonOrModifier( const char* label, RadioButtonOrModifierState& value, int valButton, int modifiers, int respectedModifiers, std::optional<int> valueOverride )
{
    // See `checkboxOrModifier` for detailed comments
    if ( respectedModifiers == -1 )
        respectedModifiers = modifiers;
    assert( ( respectedModifiers & modifiers ) == modifiers && "`respectedModifiers` must be a superset of `modifiers`." );
    int modsPressed = ImGui::GetIO().KeyMods & respectedModifiers;

    bool modAnyHeld = !valueOverride && modsPressed != 0; // Any nonzero combination of relevant modifiers is pressed
    bool modActivated = !valueOverride && value.effectiveValue != valButton &&
        // Return to base value if no modifiers pressed
        ( modsPressed != 0 ? modsPressed == modifiers : value.value == valButton );
    if ( modActivated )
        value.effectiveValue = valButton;
    // If no modifiers combination matches any button, a previous effective value remains

    bool buttonActivated = radioButtonOrFixedValue( label, &value.effectiveValue, valButton,
        valueOverride ? valueOverride : modAnyHeld ? std::optional( int( value ) ) : std::nullopt );
    if ( modifiers != 0 )
    {
        ImGui::SameLine();
        ImGui::TextDisabled( "[%s]", modifiersToString( modifiers ).c_str() );
    }

    if ( buttonActivated )
        value.value = valButton;
    //if ( modActivated )
    //    detail::markItemEdited( ImGui::GetID( label ) );

    return buttonActivated || modActivated;
}


/// copy of internal ImGui method
void ColorEditRestoreHS( const float* col, float* H, float* S, float* V )
{
    ImGuiContext& g = *ImGui::GetCurrentContext();
    if ( g.ColorEditSavedColor != ImGui::ColorConvertFloat4ToU32( ImVec4( col[0], col[1], col[2], 0 ) ) )
        return;

    if ( *S == 0.0f || ( *H == 0.0f && g.ColorEditSavedHue == 1 ) )
        *H = g.ColorEditSavedHue;

    if ( *V == 0.0f )
        *S = g.ColorEditSavedSat;
}

bool colorEdit4( const char* label, Vector4f& color, ImGuiColorEditFlags flags /*= ImGuiColorEditFlags_None*/ )
{
    using namespace ImGui;
    const auto& style = GetStyle();

    StyleParamHolder sh;
    sh.addVar( ImGuiStyleVar_FramePadding, { 8.f, 3.f } );
    sh.addVar( ImGuiStyleVar_FrameRounding, 2.f );
    sh.addVar( ImGuiStyleVar_ItemInnerSpacing, { cRadioInnerSpacingX, style.ItemInnerSpacing.y } );

    /// Copy of ImGui code. Required to implement own code
    float* col = &color.x;

    ImGuiContext& g = *GetCurrentContext();
    ImGuiWindow* window = g.CurrentWindow;
    if ( window->SkipItems )
        return false;

    const float square_sz = GetFrameHeight();
    const float w_full = CalcItemWidth();
    const float w_button = ( flags & ImGuiColorEditFlags_NoSmallPreview ) ? 0.0f : ( square_sz * 1.5f + style.ItemInnerSpacing.x );
    const float w_inputs = w_full - w_button;
    const char* label_display_end = FindRenderedTextEnd( label );
    g.NextItemData.ClearFlags();

    BeginGroup();
    PushID( label );

    // If we're not showing any slider there's no point in doing any HSV conversions
    const ImGuiColorEditFlags flags_untouched = flags;
    if ( flags & ImGuiColorEditFlags_NoInputs )
        flags = ( flags & ( ~ImGuiColorEditFlags_DisplayMask_ ) ) | ImGuiColorEditFlags_DisplayRGB | ImGuiColorEditFlags_NoOptions;

    // Context menu: display and modify options (before defaults are applied)
    if ( !( flags & ImGuiColorEditFlags_NoOptions ) )
        ColorEditOptionsPopup( col, flags );

    // Read stored options
    if ( !( flags & ImGuiColorEditFlags_DisplayMask_ ) )
        flags |= ( g.ColorEditOptions & ImGuiColorEditFlags_DisplayMask_ );
    if ( !( flags & ImGuiColorEditFlags_DataTypeMask_ ) )
        flags |= ( g.ColorEditOptions & ImGuiColorEditFlags_DataTypeMask_ );
    if ( !( flags & ImGuiColorEditFlags_PickerMask_ ) )
        flags |= ( g.ColorEditOptions & ImGuiColorEditFlags_PickerMask_ );
    if ( !( flags & ImGuiColorEditFlags_InputMask_ ) )
        flags |= ( g.ColorEditOptions & ImGuiColorEditFlags_InputMask_ );
    flags |= ( g.ColorEditOptions & ~( ImGuiColorEditFlags_DisplayMask_ | ImGuiColorEditFlags_DataTypeMask_ | ImGuiColorEditFlags_PickerMask_ | ImGuiColorEditFlags_InputMask_ ) );
    IM_ASSERT( ImIsPowerOfTwo( flags & ImGuiColorEditFlags_DisplayMask_ ) ); // Check that only 1 is selected
    IM_ASSERT( ImIsPowerOfTwo( flags & ImGuiColorEditFlags_InputMask_ ) );   // Check that only 1 is selected

    const bool alpha = ( flags & ImGuiColorEditFlags_NoAlpha ) == 0;
    const bool hdr = ( flags & ImGuiColorEditFlags_HDR ) != 0;
    const int components = alpha ? 4 : 3;

    // Convert to the formats we need
    float f[4] = { col[0], col[1], col[2], alpha ? col[3] : 1.0f };
    if ( ( flags & ImGuiColorEditFlags_InputHSV ) && ( flags & ImGuiColorEditFlags_DisplayRGB ) )
        ColorConvertHSVtoRGB( f[0], f[1], f[2], f[0], f[1], f[2] );
    else if ( ( flags & ImGuiColorEditFlags_InputRGB ) && ( flags & ImGuiColorEditFlags_DisplayHSV ) )
    {
        // Hue is lost when converting from greyscale rgb (saturation=0). Restore it.
        ColorConvertRGBtoHSV( f[0], f[1], f[2], f[0], f[1], f[2] );
        ColorEditRestoreHS( col, &f[0], &f[1], &f[2] );
    }
    int i[4] = { IM_F32_TO_INT8_UNBOUND( f[0] ), IM_F32_TO_INT8_UNBOUND( f[1] ), IM_F32_TO_INT8_UNBOUND( f[2] ), IM_F32_TO_INT8_UNBOUND( f[3] ) };

    bool value_changed = false;
    bool value_changed_as_float = false;

    const ImVec2 pos = window->DC.CursorPos;
    const float inputs_offset_x = ( style.ColorButtonPosition == ImGuiDir_Left ) ? w_button : 0.0f;
    window->DC.CursorPos.x = pos.x + inputs_offset_x;

    if ( ( flags & ( ImGuiColorEditFlags_DisplayRGB | ImGuiColorEditFlags_DisplayHSV ) ) != 0 && ( flags & ImGuiColorEditFlags_NoInputs ) == 0 )
    {
        // RGB/HSV 0..255 Sliders
        const float w_item_one = ImMax( 1.0f, IM_TRUNC( ( w_inputs - ( style.ItemInnerSpacing.x ) * ( components - 1 ) ) / ( float )components ) );
        const float w_item_last = ImMax( 1.0f, IM_TRUNC( w_inputs - ( w_item_one + style.ItemInnerSpacing.x ) * ( components - 1 ) ) );

        const bool hide_prefix = ( w_item_one <= CalcTextSize( ( flags & ImGuiColorEditFlags_Float ) ? "M:0.000" : "M:000" ).x );
        static const char* ids[4] = { "##X", "##Y", "##Z", "##W" };
        static const char* fmt_table_int[3][4] =
        {
            {   "%3d",   "%3d",   "%3d",   "%3d" }, // Short display
            { "R:%3d", "G:%3d", "B:%3d", "A:%3d" }, // Long display for RGBA
            { "H:%3d", "S:%3d", "V:%3d", "A:%3d" }  // Long display for HSVA
        };
        static const char* fmt_table_float[3][4] =
        {
            {   "%0.3f",   "%0.3f",   "%0.3f",   "%0.3f" }, // Short display
            { "R:%0.3f", "G:%0.3f", "B:%0.3f", "A:%0.3f" }, // Long display for RGBA
            { "H:%0.3f", "S:%0.3f", "V:%0.3f", "A:%0.3f" }  // Long display for HSVA
        };
        const int fmt_idx = hide_prefix ? 0 : ( flags & ImGuiColorEditFlags_DisplayHSV ) ? 2 : 1;

        for ( int n = 0; n < components; n++ )
        {
            if ( n > 0 )
                SameLine( 0, style.ItemInnerSpacing.x );
            SetNextItemWidth( ( n + 1 < components ) ? w_item_one : w_item_last );

            // FIXME: When ImGuiColorEditFlags_HDR flag is passed HS values snap in weird ways when SV values go below 0.
            if ( flags & ImGuiColorEditFlags_Float )
            {
                value_changed |= DragFloat( ids[n], &f[n], 1.0f / 255.0f, 0.0f, hdr ? 0.0f : 1.0f, fmt_table_float[fmt_idx][n] );
                value_changed_as_float |= value_changed;
            }
            else
            {
                value_changed |= DragInt( ids[n], &i[n], 1.0f, 0, hdr ? 0 : 255, fmt_table_int[fmt_idx][n] );
            }
            if ( !( flags & ImGuiColorEditFlags_NoOptions ) )
                OpenPopupOnItemClick( "context", ImGuiPopupFlags_MouseButtonRight );
        }
    }
    else if ( ( flags & ImGuiColorEditFlags_DisplayHex ) != 0 && ( flags & ImGuiColorEditFlags_NoInputs ) == 0 )
    {
        // RGB Hexadecimal Input
        char buf[64];
        if ( alpha )
            ImFormatString( buf, IM_ARRAYSIZE( buf ), "#%02X%02X%02X%02X", ImClamp( i[0], 0, 255 ), ImClamp( i[1], 0, 255 ), ImClamp( i[2], 0, 255 ), ImClamp( i[3], 0, 255 ) );
        else
            ImFormatString( buf, IM_ARRAYSIZE( buf ), "#%02X%02X%02X", ImClamp( i[0], 0, 255 ), ImClamp( i[1], 0, 255 ), ImClamp( i[2], 0, 255 ) );
        SetNextItemWidth( w_inputs );
        if ( InputText( "##Text", buf, IM_ARRAYSIZE( buf ), ImGuiInputTextFlags_CharsHexadecimal | ImGuiInputTextFlags_CharsUppercase ) )
        {
            value_changed = true;
            char* p = buf;
            while ( *p == '#' || ImCharIsBlankA( *p ) )
                p++;
            i[0] = i[1] = i[2] = 0;
            i[3] = 0xFF; // alpha default to 255 is not parsed by scanf (e.g. inputting #FFFFFF omitting alpha)
            int r;
            if ( alpha )
                r = sscanf( p, "%02X%02X%02X%02X", ( unsigned int* )&i[0], ( unsigned int* )&i[1], ( unsigned int* )&i[2], ( unsigned int* )&i[3] ); // Treat at unsigned (%X is unsigned)
            else
                r = sscanf( p, "%02X%02X%02X", ( unsigned int* )&i[0], ( unsigned int* )&i[1], ( unsigned int* )&i[2] );
            IM_UNUSED( r ); // Fixes C6031: Return value ignored: 'sscanf'.
        }
        if ( !( flags & ImGuiColorEditFlags_NoOptions ) )
            OpenPopupOnItemClick( "context", ImGuiPopupFlags_MouseButtonRight );
    }

    ImGuiWindow* picker_active_window = NULL;
    if ( !( flags & ImGuiColorEditFlags_NoSmallPreview ) )
    {
        const float button_offset_x = ( ( flags & ImGuiColorEditFlags_NoInputs ) || ( style.ColorButtonPosition == ImGuiDir_Left ) ) ? 0.0f : w_inputs + style.ItemInnerSpacing.x;
        window->DC.CursorPos = ImVec2( pos.x + button_offset_x, pos.y );

        const ImVec4 col_v4( col[0], col[1], col[2], alpha ? col[3] : 1.0f );

        const float frameH = GetFrameHeight();
        float off = 0.f;
        ImRect bb( window->DC.CursorPos, ImVec2( window->DC.CursorPos.x + frameH * 1.5f, window->DC.CursorPos.y + frameH ) );
        if ( !( flags & ImGuiColorEditFlags_NoBorder ) )
        {
            off = 2.f;
            Vector3f hsv, hsvBg;
            ImGui::ColorConvertRGBtoHSV( col[0], col[1], col[2], hsv[0], hsv[1], hsv[2] );
            const Vector4f bgColor = Vector4f( ColorTheme::getRibbonColor( ColorTheme::RibbonColorsType::Background ) );
            ImGui::ColorConvertRGBtoHSV( bgColor[0], bgColor[1], bgColor[2], hsvBg[0], hsvBg[1], hsvBg[2] );
            const bool isRainbow = std::fabs( hsv[2] - hsvBg[2] ) < 0.5 && ( hsv[1] < 0.5f || hsv[2] < 0.5f );
            const Color imageColor = isRainbow ? Color::white() : ColorTheme::getRibbonColor( ColorTheme::RibbonColorsType::Borders );
            auto& texture = getTexture( isRainbow ? TextureType::RainbowRect : TextureType::Mono );
            ImGui::GetCurrentContext()->CurrentWindow->DrawList->AddImageRounded( texture->getImTextureId(),
                bb.Min, bb.Max, ImVec2( 0.f, 0.f ), ImVec2( 1.f, 1.f ), imageColor.getUInt32(), style.FrameRounding );
            bb.Expand( -off );
        }

        const ImVec2 btnSize = bb.GetSize();
        window->DC.CursorPos.x += off;
        window->DC.CursorPos.y += off;
        if ( ColorButton( "##ColorButton", col_v4, flags | ImGuiColorEditFlags_NoBorder, btnSize ) )
        {
            if ( !( flags & ImGuiColorEditFlags_NoPicker ) )
            {
                // Store current color and open a picker
                g.ColorPickerRef = col_v4;
                OpenPopup( "picker" );
                ImVec2 winPos = g.LastItemData.Rect.GetBL();
                winPos.y += style.ItemSpacing.y;
                SetNextWindowPos( winPos );
            }
        }
        window->DC.CursorPos.x += off;
        window->DC.CursorPos.y -= off;
        if ( !( flags & ImGuiColorEditFlags_NoOptions ) )
            OpenPopupOnItemClick( "context", ImGuiPopupFlags_MouseButtonRight );

        if ( BeginPopup( "picker" ) )
        {
            if ( g.CurrentWindow->BeginCount == 1 )
            {
                picker_active_window = g.CurrentWindow;
                if ( label != label_display_end )
                {
                    TextEx( label, label_display_end );
                    Spacing();
                }
                ImGuiColorEditFlags picker_flags_to_forward = ImGuiColorEditFlags_DataTypeMask_ | ImGuiColorEditFlags_PickerMask_ | ImGuiColorEditFlags_InputMask_ | ImGuiColorEditFlags_HDR | ImGuiColorEditFlags_NoAlpha | ImGuiColorEditFlags_AlphaBar;
                ImGuiColorEditFlags picker_flags = ( flags_untouched & picker_flags_to_forward ) | ImGuiColorEditFlags_DisplayMask_ | ImGuiColorEditFlags_NoLabel | ImGuiColorEditFlags_AlphaPreviewHalf;
                SetNextItemWidth( square_sz * 12.0f ); // Use 256 + bar sizes?
                value_changed |= ColorPicker4( "##picker", col, picker_flags, &g.ColorPickerRef.x );
            }
            EndPopup();
        }
    }

    if ( label != label_display_end && !( flags & ImGuiColorEditFlags_NoLabel ) )
    {
        // Position not necessarily next to last submitted button (e.g. if style.ColorButtonPosition == ImGuiDir_Left),
        // but we need to use SameLine() to setup baseline correctly. Might want to refactor SameLine() to simplify this.
        SameLine( 0.0f, style.ItemInnerSpacing.x );
        window->DC.CursorPos.x = pos.x + ( ( flags & ImGuiColorEditFlags_NoInputs ) ? w_button : w_full + style.ItemInnerSpacing.x );
        TextEx( label, label_display_end );
    }

    // Convert back
    if ( value_changed && picker_active_window == NULL )
    {
        if ( !value_changed_as_float )
            for ( int n = 0; n < 4; n++ )
                f[n] = i[n] / 255.0f;
        if ( ( flags & ImGuiColorEditFlags_DisplayHSV ) && ( flags & ImGuiColorEditFlags_InputRGB ) )
        {
            g.ColorEditSavedHue = f[0];
            g.ColorEditSavedSat = f[1];
            ColorConvertHSVtoRGB( f[0], f[1], f[2], f[0], f[1], f[2] );
            g.ColorEditSavedColor = ColorConvertFloat4ToU32( ImVec4( f[0], f[1], f[2], 0 ) );
        }
        if ( ( flags & ImGuiColorEditFlags_DisplayRGB ) && ( flags & ImGuiColorEditFlags_InputHSV ) )
            ColorConvertRGBtoHSV( f[0], f[1], f[2], f[0], f[1], f[2] );

        col[0] = f[0];
        col[1] = f[1];
        col[2] = f[2];
        if ( alpha )
            col[3] = f[3];
    }

    PopID();
    EndGroup();

    // Drag and Drop Target
    // NB: The flag test is merely an optional micro-optimization, BeginDragDropTarget() does the same test.
    if ( ( g.LastItemData.StatusFlags & ImGuiItemStatusFlags_HoveredRect ) && !( flags & ImGuiColorEditFlags_NoDragDrop ) && BeginDragDropTarget() )
    {
        bool accepted_drag_drop = false;
        if ( const ImGuiPayload* payload = AcceptDragDropPayload( IMGUI_PAYLOAD_TYPE_COLOR_3F ) )
        {
            memcpy( ( float* )col, payload->Data, sizeof( float ) * 3 ); // Preserve alpha if any //-V512 //-V1086
            value_changed = accepted_drag_drop = true;
        }
        if ( const ImGuiPayload* payload = AcceptDragDropPayload( IMGUI_PAYLOAD_TYPE_COLOR_4F ) )
        {
            memcpy( ( float* )col, payload->Data, sizeof( float ) * components );
            value_changed = accepted_drag_drop = true;
        }

        // Drag-drop payloads are always RGB
        if ( accepted_drag_drop && ( flags & ImGuiColorEditFlags_InputHSV ) )
            ColorConvertRGBtoHSV( col[0], col[1], col[2], col[0], col[1], col[2] );
        EndDragDropTarget();
    }

    // When picker is being actively used, use its active id so IsItemActive() will function on ColorEdit4().
    if ( picker_active_window && g.ActiveId != 0 && g.ActiveIdWindow == picker_active_window )
        g.LastItemData.ID = g.ActiveId;

    if ( value_changed && g.LastItemData.ID != 0 ) // In case of ID collision, the second EndGroup() won't catch g.ActiveId
        MarkItemEdited( g.LastItemData.ID );

    return value_changed;
}

bool colorEdit4( const char* label, Color& color, ImGuiColorEditFlags flags /*= ImGuiColorEditFlags_None */ )
{
    Vector4f color4f( color );
    const bool res = colorEdit4( label, color4f, flags );
    color = Color( color4f );
    return res;
}

void DrawCustomArrow( ImDrawList* drawList, const ImVec2& startPoint, const ImVec2& midPoint, const ImVec2& endPoint, ImU32 col, float thickness )
{
    drawList->PathLineTo( startPoint );
    drawList->PathLineTo( midPoint );
    drawList->PathLineTo( endPoint );
    drawList->PathStroke( col, 0, thickness );

    const float radius = thickness * 0.5f;
    drawList->AddCircleFilled( startPoint, radius, col );
    drawList->AddCircleFilled( midPoint, radius, col );
    drawList->AddCircleFilled( endPoint, radius, col );
}

bool combo( const char* label, int* v, const std::vector<std::string>& options, bool showPreview /*= true*/,
    const std::vector<std::string>& tooltips /*= {}*/, const std::string& defaultText /*= "Not selected" */ )
{
    return combo( label, v, options, ComboParams{ .showPreview = showPreview, .tooltips = tooltips, .defaultText = defaultText } );
}

bool combo( const char* label, int* v, const std::vector<std::string>& options, const ComboParams& params )
{
    assert( params.tooltips.empty() || params.tooltips.size() == options.size() );

    bool valueOverridden = false;
    if ( auto opt = TestEngine::createValue( label, std::size_t( *v ) < options.size() ? options[*v] : params.defaultText, true, options ) )
    {
        if ( auto it = std::find( options.begin(), options.end(), *opt ); it != options.end() )
        {
            *v = int( it - options.begin() );
            valueOverridden = true;
            detail::markItemEdited( ImGui::GetID( label ) );
        }
    }

    StyleParamHolder sh;
    sh.addVar( ImGuiStyleVar_FramePadding, UI::scale() * StyleConsts::CustomCombo::framePadding );

    auto context = ImGui::GetCurrentContext();
    ImGuiWindow* window = context->CurrentWindow;
    const auto& style = ImGui::GetStyle();
    const ImVec2 pos = window->DC.CursorPos;
    const float arrowSize = 2 * style.FramePadding.y + ImGui::GetTextLineHeight();
    if ( !params.showPreview )
        ImGui::PushItemWidth( arrowSize + style.FramePadding.x * 0.5f );

    float itemWidth = ( context->NextItemData.HasFlags & ImGuiNextItemDataFlags_HasWidth ) ? context->NextItemData.Width : window->DC.ItemWidth;
    const ImRect boundingBox( pos, { pos.x + itemWidth, pos.y + arrowSize } );
    const ImRect arrowBox( { pos.x + boundingBox.GetWidth() - boundingBox.GetHeight() * 6.0f / 7.0f, pos.y }, boundingBox.Max );

    // the list of a searchable combo has its own scrolling below the search field, so the popup itself must not limit the height
    auto res = ImGui::BeginCombo( label, nullptr, ImGuiComboFlags_NoArrowButton | ( params.searchable ? ImGuiComboFlags_HeightLargest : 0 ) );
    if ( params.showPreview )
    {
        const char* previewText = ( v && *v >= 0 ) ? options[*v].data() : params.defaultText.data();
        ImGui::RenderTextClipped( { boundingBox.Min.x + style.FramePadding.x, boundingBox.Min.y + style.FramePadding.y }, { boundingBox.Max.x - arrowSize, boundingBox.Max.y }, previewText, nullptr, nullptr );
    }

    const float halfHeight = arrowBox.GetHeight() * 0.5f;
    const float arrowHeight = arrowBox.GetHeight() * 5.0f / 42.0f;
    const float arrowWidth = arrowBox.GetWidth() * 2.0f / 15.0f;

    const float thickness = ImMax( arrowBox.GetHeight() * 0.075f, 1.0f );

    const ImVec2 arrowPos{ arrowBox.Min.x, arrowBox.Min.y - thickness };
    const ImVec2 startPoint{ arrowPos.x + arrowWidth, arrowPos.y + halfHeight };
    const ImVec2 midPoint{ arrowPos.x + 2 * arrowWidth, arrowPos.y + halfHeight + arrowHeight };
    const ImVec2 endPoint{ arrowPos.x + 3 * arrowWidth, arrowPos.y + halfHeight };

    DrawCustomArrow( window->DrawList, startPoint, midPoint, endPoint, ImGui::GetColorU32( ImGuiCol_Text ), thickness );

    if ( !res )
        return valueOverridden;

    bool selected = false;
    {
        StyleParamHolder shPopup;
        shPopup.addVar( ImGuiStyleVar_ItemSpacing, { style.ItemSpacing.x, StyleConsts::CustomCombo::popupItemSpacingY * UI::scale() } );

        const bool appearing = ImGui::IsWindowAppearing();
        bool selectFirstFound = false;
        std::u32string foldedSearch;
        if ( params.searchable )
        {
            static std::string searchStr; // shared by all combos, since only one of them can be open
            if ( appearing )
                searchStr.clear();
            // return the focus to the field after Enter, dragging the scrollbar, or a click in a blank area
            if ( !ImGui::IsAnyItemActive() )
                ImGui::SetKeyboardFocusHere();
            // the field gets the focus with a delay, do not let the viewer process the keys meanwhile
            ImGui::SetNextFrameWantCaptureKeyboard( true );

            // the size does not depend on the search string, otherwise the popup would jump during typing
            constexpr int cMaxVisibleOptions = 8;
            float listWidth = boundingBox.GetWidth() - 2 * ImGui::GetCurrentWindow()->WindowPadding.x;
            for ( const auto& option : options )
                listWidth = std::max( listWidth, ImGui::CalcTextSize( option.c_str() ).x + ImGui::GetStyle().ScrollbarSize );
            const float listHeight = std::clamp( int( options.size() ), 1, cMaxVisibleOptions ) * ImGui::GetTextLineHeightWithSpacing();

            ImGui::SetNextItemWidth( listWidth );
            const bool enterPressed = ImGui::InputTextWithHint( "##Search", _tr( "Type to search..." ), &searchStr, ImGuiInputTextFlags_EnterReturnsTrue );
            selectFirstFound = enterPressed && !searchStr.empty();
            foldedSearch = foldToUtf32( searchStr );
            const bool searchEdited = ImGui::IsItemEdited();

            // hides the key from other code until it is released, e.g. from a default button or from closing the tool by Escape
            auto consumeKey = []( ImGuiKey key ) { ImGui::SetKeyOwner( key, ImGuiKeyOwner_Any, ImGuiInputFlags_LockUntilRelease ); };
            if ( enterPressed )
            {
                consumeKey( ImGuiKey_Enter );
                consumeKey( ImGuiKey_KeypadEnter );
            }
            if ( ImGui::IsKeyPressed( ImGuiKey_Escape ) )
            {
                ImGui::CloseCurrentPopup();
                consumeKey( ImGuiKey_Escape );
            }

            ImGui::BeginChild( "##Options", { listWidth, listHeight } );
            if ( appearing || searchEdited )
                ImGui::SetScrollY( 0 ); // the popup window is shared by all combos and keeps its scroll position
        }
        MR_FINALLY{ if ( params.searchable ) ImGui::EndChild(); };

        for ( int i = 0; i < int( options.size() ); ++i )
        {
            if ( !foldedSearch.empty() && foldToUtf32( options[i] ).find( foldedSearch ) == std::u32string::npos )
                continue;

            ImGui::PushID( ( label + std::to_string( i ) ).c_str() );
            MR_FINALLY{ ImGui::PopID(); };

            // Not using `comboElem()`, because that would add Test Engine integration, and we already have our own here.
            if ( ImGui::Selectable( options[i].c_str(), *v == i ) || selectFirstFound )
            {
                selected = true;
                selectFirstFound = false;
                *v = i;
                if ( params.searchable )
                    ImGui::CloseCurrentPopup(); // Selectable closes the popup by itself only if located directly in it, not in a child window
            }
            if ( params.searchable && appearing && *v == i )
                ImGui::SetScrollHereY();

            if ( !params.tooltips.empty() )
                UI::setTooltipIfHovered( params.tooltips[i] );
        }
    }

    ImGui::EndCombo();
    if ( !params.showPreview )
        ImGui::PopItemWidth();
    return selected || valueOverridden;
}


namespace
{
    struct ActiveCombo
    {
        std::string label;
        std::string value;

        std::optional<std::string> simulateClickForElem;

        // Don't render the UI, but collect the calls to `comboElem()`, and possibly override their return values.
        bool uiIsHidden = false;

        bool itemSpacingPushed = false;

        bool testEngineEnabled = false;

        // This could eventually be made a set. Then you'd need to change `allowedValue` in the test engine to a set too.
        std::vector<std::string> collectedElems;
    };

    thread_local std::vector<ActiveCombo> activeCombos;
}

bool beginCombo( const char* label, const std::string& text, bool enableTestEngine /*= true*/ )
{
    StyleParamHolder sh;
    sh.addVar( ImGuiStyleVar_FramePadding, StyleConsts::CustomCombo::framePadding );

    auto context = ImGui::GetCurrentContext();
    ImGuiWindow* window = context->CurrentWindow;
    const auto& style = ImGui::GetStyle();
    const ImVec2 pos = window->DC.CursorPos;
    const float arrowSize = 2 * style.FramePadding.y + ImGui::GetTextLineHeight();

    float itemWidth = ( context->NextItemData.HasFlags & ImGuiNextItemDataFlags_HasWidth ) ? context->NextItemData.Width : window->DC.ItemWidth;
    const ImRect boundingBox( pos, { pos.x + itemWidth, pos.y + arrowSize } );
    const ImRect arrowBox( { pos.x + boundingBox.GetWidth() - boundingBox.GetHeight() * 6.0f / 7.0f, pos.y }, boundingBox.Max );

    auto res = ImGui::BeginCombo( label, nullptr, ImGuiComboFlags_NoArrowButton );
    ImGui::RenderTextClipped( { boundingBox.Min.x + style.FramePadding.x, boundingBox.Min.y + style.FramePadding.y }, { boundingBox.Max.x - arrowSize, boundingBox.Max.y }, text.c_str(), nullptr, nullptr );

    const float halfHeight = arrowBox.GetHeight() * 0.5f;
    const float arrowHeight = arrowBox.GetHeight() * 5.0f / 42.0f;
    const float arrowWidth = arrowBox.GetWidth() * 2.0f / 15.0f;

    const float thickness = ImMax( arrowBox.GetHeight() * 0.075f, 1.0f );

    const ImVec2 arrowPos{ arrowBox.Min.x, arrowBox.Min.y - thickness };
    const ImVec2 startPoint{ arrowPos.x + arrowWidth, arrowPos.y + halfHeight };
    const ImVec2 midPoint{ arrowPos.x + 2 * arrowWidth, arrowPos.y + halfHeight + arrowHeight };
    const ImVec2 endPoint{ arrowPos.x + 3 * arrowWidth, arrowPos.y + halfHeight };

    DrawCustomArrow( window->DrawList, startPoint, midPoint, endPoint, ImGui::GetColorU32( ImGuiCol_Text ), thickness );

    { // Test engine integration.
        ActiveCombo &activeCombo = activeCombos.emplace_back();
        activeCombo.label = label;
        activeCombo.value = text;

        if ( res )
        {
            // popped in `endCombo()`, the drop-down list is open in between
            ImGui::PushStyleVar( ImGuiStyleVar_ItemSpacing, { style.ItemSpacing.x, StyleConsts::CustomCombo::popupItemSpacingY * UI::scale() } );
            activeCombo.itemSpacingPushed = true;
        }

        if ( enableTestEngine )
        {
            activeCombo.simulateClickForElem = TestEngine::createValueTentative<std::string>( label );
            activeCombo.uiIsHidden = !res;
            activeCombo.testEngineEnabled = true;

            // Force return true to discover the contents.
            res = true;
        }
    }

    return res;
}

void endCombo()
{
    bool callEndCombo = true;

    { // Test engine integration.
        assert( !activeCombos.empty() );
        ActiveCombo& active = activeCombos.back();

        // This assert shouldn't happen often, since we also collect the list of known elements and give them to the test engine.
        // I think this can only trigger if the offending element disappears from the list on the same frame as it's clicked through the test engine.
        assert( !active.simulateClickForElem && "A non-existing element was clicked through the test engine." );

        if ( active.testEngineEnabled )
            (void)TestEngine::createValue( active.label, active.value, true, active.collectedElems );

        callEndCombo = !active.uiIsHidden;

        if ( active.itemSpacingPushed )
            ImGui::PopStyleVar();

        activeCombos.pop_back();
    }

    if ( callEndCombo )
        ImGui::EndCombo();
}

bool comboElem( const char* label, bool selected )
{
    assert( !activeCombos.empty() );

    ActiveCombo& active = activeCombos.back();
    if ( active.testEngineEnabled )
        active.collectedElems.push_back( label );

    bool ret = false;
    if ( active.simulateClickForElem && *active.simulateClickForElem == label )
    {
        ret = true;
        active.simulateClickForElem = {};
    }

    if ( !active.uiIsHidden && ImGui::Selectable( label, selected ) )
        ret = true;

    return ret;
}


// copied from ImGui::SliderScalar with some visual changes
bool detail::genericSlider( const char* label, ImGuiDataType data_type, void* p_data, const void* p_min, const void* p_max, const char* format, ImGuiSliderFlags flags )
{
    using namespace ImGui;
    ImGuiWindow* window = GetCurrentWindow();
    if ( window->SkipItems )
        return false;

    ImGuiContext& g = *GImGui;
    const ImGuiStyle& style = g.Style;
    const float styleFramePaddingY = style.FramePadding.y + 2.5f; // EDITED
    const ImGuiID id = window->GetID( label );
    const float w = CalcItemWidth();

    const ImVec2 label_size = CalcTextSize( label, NULL, true );
    const ImRect frame_bb( window->DC.CursorPos, window->DC.CursorPos + ImVec2( w, label_size.y + styleFramePaddingY * 2.0f ) );
    const ImRect total_bb( frame_bb.Min, frame_bb.Max + ImVec2( label_size.x > 0.0f ? style.ItemInnerSpacing.x + label_size.x : 0.0f, 0.0f ) );

    const bool temp_input_allowed = ( flags & ImGuiSliderFlags_NoInput ) == 0;
    ItemSize( total_bb, styleFramePaddingY );
    if ( !ItemAdd( total_bb, id, &frame_bb, temp_input_allowed ? ImGuiItemFlags_Inputable : 0 ) )
        return false;

    // Default format string when passing NULL
    if ( format == NULL )
        format = DataTypeGetInfo( data_type )->PrintFmt;

    const bool hovered = ItemHoverable( frame_bb, id, g.LastItemData.ItemFlags );
    bool temp_input_is_active = temp_input_allowed && TempInputIsActive( id );
    if ( !temp_input_is_active )
    {
        // Tabbing or CTRL-clicking on Slider turns it into an input box
        // const bool input_requested_by_tabbing = temp_input_allowed && ( g.LastItemData.StatusFlags & ImGuiItemStatusFlags_FocusedByTabbing ) != 0; // ImGuiItemStatusFlags_FocusedByTabbing removed in 1.90.1
        const bool clicked = hovered && IsMouseClicked( 0, ImGuiInputFlags_None, id );
        const bool make_active = ( clicked || g.NavActivateId == id );
        if ( make_active && clicked )
            SetKeyOwner( ImGuiKey_MouseLeft, id );
        if ( make_active && temp_input_allowed )
            if ( ( clicked && g.IO.KeyCtrl ) || ( g.NavActivateId == id && ( g.NavActivateFlags & ImGuiActivateFlags_PreferInput ) ) )
                temp_input_is_active = true;

        if ( make_active && !temp_input_is_active )
        {
            SetActiveID( id, window );
            SetFocusID( id, window );
            FocusWindow( window );
            g.ActiveIdUsingNavDirMask |= ( 1 << ImGuiDir_Left ) | ( 1 << ImGuiDir_Right );
        }
    }

    if ( temp_input_is_active )
    {
        // Only clamp CTRL+Click input when ImGuiSliderFlags_AlwaysClamp is set
        const bool is_clamp_input = ( flags & ImGuiSliderFlags_AlwaysClamp ) != 0;
        return TempInputScalar( frame_bb, id, label, data_type, p_data, format, is_clamp_input ? p_min : NULL, is_clamp_input ? p_max : NULL );
    }

    // Draw frame
    const ImU32 frame_col = GetColorU32( g.ActiveId == id ? ImGuiCol_FrameBgActive : hovered ? ImGuiCol_FrameBgHovered : ImGuiCol_FrameBg );
    RenderNavCursor( frame_bb, id );
    RenderFrame( frame_bb.Min, frame_bb.Max, frame_col, true, g.Style.FrameRounding );

    // Slider behavior
    ImRect grab_bb;
    const bool value_changed = SliderBehavior( frame_bb, id, data_type, p_data, p_min, p_max, format, flags, &grab_bb );
    if ( value_changed )
        MarkItemEdited( id );

    // EDITED: Render grab
    grab_bb.Min.y += 1.0f;
    grab_bb.Max.y -= 1.0f;
    if ( grab_bb.Max.x <= grab_bb.Min.x )
        grab_bb.Max.x = grab_bb.Min.x + 1.0f;
    auto& texture = getTexture( TextureType::GradientBtn );
    if ( texture )
    {
        const float textureU = 0.125f + ( g.ActiveId == id ? 0.5f : hovered ? 0.25f : 0.f );
        window->DrawList->AddImageRounded(
            texture->getImTextureId(),
            grab_bb.Min, grab_bb.Max,
            ImVec2( textureU, 0.25f ), ImVec2( textureU, 0.75f ),
            Color::white().getUInt32(), style.GrabRounding );
    }
    else
    {
        window->DrawList->AddRectFilled( grab_bb.Min, grab_bb.Max, GetColorU32( g.ActiveId == id ? ImGuiCol_SliderGrabActive : ImGuiCol_SliderGrab ), style.GrabRounding );
        const ImGuiCol colIdx = ( g.ActiveId != id ? ImGuiCol_TextDisabled : ( temp_input_is_active && hovered ) ? ImGuiCol_ButtonActive : hovered ? ImGuiCol_ButtonHovered : ImGuiCol_Button );
        const ImU32 col = ImGui::GetColorU32( colIdx );
        ImGui::RenderFrame( grab_bb.Min, grab_bb.Max, col, true, style.FrameRounding );
    }

    // Display value using user-provided display format so user can add prefix/suffix/decorations to the value.
    // EDITED: added small rectangle under text
    char value_buf[64];
    const char* value_buf_end = value_buf + DataTypeFormatString( value_buf, IM_ARRAYSIZE( value_buf ), data_type, p_data, format );
    const ImVec2 text_size = CalcTextSize( value_buf, value_buf_end, true );
    const ImVec2 text_rect_half_size{ text_size.x * 0.5f + 4.0f, frame_bb.GetHeight() * 0.5f - 4.0f };
    window->DrawList->AddRectFilled( frame_bb.GetCenter() - text_rect_half_size, frame_bb.GetCenter() + text_rect_half_size,
        ColorTheme::getRibbonColor( ColorTheme::RibbonColorsType::TextContrastBackground ).getUInt32(),
        style.FrameRounding );
    if ( g.LogEnabled )
        LogSetNextTextDecoration( "{", "}" );
    RenderTextClipped( frame_bb.Min, frame_bb.Max, value_buf, value_buf_end, &text_size, ImVec2( 0.5f, 0.5f ) );

    if ( label_size.x > 0.0f )
        RenderText( ImVec2( frame_bb.Max.x + style.ItemInnerSpacing.x, frame_bb.Min.y + styleFramePaddingY ), label );

    IMGUI_TEST_ENGINE_ITEM_INFO( id, label, g.LastItemData.StatusFlags | ( temp_input_allowed ? ImGuiItemStatusFlags_Inputable : 0 ) );
    return value_changed;
}

static void drawDragCursor()
{
    auto drawList = ImGui::GetForegroundDrawList();
    auto mousePos = ImGui::GetMousePos();
    mousePos.x += 5.f;

    const float scale = UI::scale();

    const float spaceX = 10 * scale;
    const float sizeX = 12 * scale;
    const float sizeY_2 = 5 * scale;
    // values are calculated so that width of the border line is 1 pixel
    const float shiftLeftX = 2.6f * scale;
    const float shiftRightX = 1.f * scale;
    const float shiftRightY = 1.5f * scale;

    drawList->AddTriangleFilled( ImVec2( mousePos.x - spaceX - sizeX - shiftLeftX, mousePos.y + sizeY_2 ),
                                 ImVec2( mousePos.x - spaceX + shiftRightX, mousePos.y - shiftRightY ),
                                 ImVec2( mousePos.x - spaceX + shiftRightX, mousePos.y + sizeY_2 * 2.f + shiftRightY ), 0xFF000000 );
    drawList->AddTriangleFilled( ImVec2( mousePos.x - spaceX - sizeX, mousePos.y + sizeY_2 ),
                                 ImVec2( mousePos.x - spaceX, mousePos.y ),
                                 ImVec2( mousePos.x - spaceX, mousePos.y + sizeY_2 * 2.f ), 0xFFFFFFFF );

    drawList->AddTriangleFilled( ImVec2( mousePos.x + spaceX - shiftRightX, mousePos.y - shiftRightY ),
                                 ImVec2( mousePos.x + spaceX + sizeX + shiftLeftX, mousePos.y + sizeY_2 ),
                                 ImVec2( mousePos.x + spaceX - shiftRightX, mousePos.y + sizeY_2 * 2.f + shiftRightY ), 0xFF000000 );
    drawList->AddTriangleFilled( ImVec2( mousePos.x + spaceX, mousePos.y ),
                                 ImVec2( mousePos.x + spaceX + sizeX, mousePos.y + sizeY_2 ),
                                 ImVec2( mousePos.x + spaceX, mousePos.y + sizeY_2 * 2.f ), 0xFFFFFFFF );
}

void detail::drawDragTooltip( std::string rangeText )
{
    if ( ImGui::IsItemActive() && !ImGui::TempInputIsActive( ImGui::GetItemID() ) )
    {
        ImGui::SetMouseCursor( ImGuiMouseCursor_None );
        drawDragCursor();
        ImGui::BeginTooltip();
        ImGui::Text( "Drag with Shift - faster, %s - slower", getAltModName() );
        ImGui::EndTooltip();

        if ( !rangeText.empty() )
        {
            ImGui::BeginTooltip();
            ImGui::TextUnformatted( rangeText.c_str() );
            ImGui::EndTooltip();
        }
    }
}

void detail::markItemEdited( ImGuiID id )
{
    ImGui::MarkItemEdited( id );
}

static bool shouldExposeTextInputToTestEngine( ImGuiInputTextFlags flags )
{
    return !bool( flags & ( ImGuiInputTextFlags_ReadOnly | ImGuiInputTextFlags_Password ) );
}

static bool basicTextInput( const char* label, std::string& str, ImGuiInputTextFlags flags, auto &&func )
{
    if ( isItemActive( label ) && TestEngine::createValueTentative<std::string>( label, false ) )
        ImGui::ClearActiveID();

    bool ret = func();

    if ( shouldExposeTextInputToTestEngine( flags ) )
    {
        std::optional<std::string> valueOverride = TestEngine::createValue( label, str );
        if ( valueOverride )
        {
            str = std::move( *valueOverride );
            detail::markItemEdited( ImGui::GetID( label ) );
            ret = true;
        }
    }

    return ret;
}

static bool basicTextInputIntoArray( const char* label, char* array, std::size_t size, ImGuiInputTextFlags flags, auto &&func )
{
    std::optional<std::string> valueOverride;
    if ( shouldExposeTextInputToTestEngine( flags ) )
    {
        valueOverride = TestEngine::createValue( label, array );
        if ( valueOverride && size > 0 )
        {
            // How many bytes (excluding `\0`) can we emit?
            std::size_t n = std::min( size - 1, valueOverride->size() );
            std::memcpy( array, valueOverride->c_str(), n );
            array[n] = '\0';
        }
    }

    bool ret = func();

    if ( valueOverride )
    {
        detail::markItemEdited( ImGui::GetID( label ) );
        ret = true;
    }

    return ret;
}

bool inputText( const char* label, std::string& str, ImGuiInputTextFlags flags, ImGuiInputTextCallback callback, void* user_data )
{
    return basicTextInput( label, str, flags, [&]{ return ImGui::InputText( label, &str, flags, callback, user_data ); } );
}

bool inputTextIntoArray( const char* label, char* array, std::size_t size, ImGuiInputTextFlags flags, ImGuiInputTextCallback callback, void* user_data )
{
    return basicTextInputIntoArray( label, array, size, flags, [&]{ return ImGui::InputText( label, array, size, flags, callback, user_data ); } );
}

bool inputTextMultiline( const char* label, std::string& str, const ImVec2& size, ImGuiInputTextFlags flags, ImGuiInputTextCallback callback, void* user_data )
{
    return basicTextInput( label, str, flags, [&]{ return ImGui::InputTextMultiline( label, &str, size, flags, callback, user_data ); } );
}

bool inputTextIntoArrayMultiline( const char* label, char* buf, size_t buf_size, const ImVec2& size, ImGuiInputTextFlags flags, ImGuiInputTextCallback callback, void* user_data )
{
    return basicTextInputIntoArray( label, buf, buf_size, flags, [&]{ return ImGui::InputTextMultiline( label, buf, buf_size, size, flags, callback, user_data ); } );
}

// ImGui::InputTextWithHint() does not accept the multiline flag, and ImGui::InputTextMultiline() does not accept a hint,
// so these two call ImGui::InputTextEx() as ImGui::InputTextMultiline() does
bool inputTextMultilineWithHint( const char* label, const char* hint, std::string& str, const ImVec2& size, ImGuiInputTextFlags flags, ImGuiInputTextCallback callback, void* user_data )
{
    assert( !( flags & ImGuiInputTextFlags_CallbackResize ) );
    struct ResizeData
    {
        std::string* str = nullptr;
        ImGuiInputTextCallback chain = nullptr;
        void* chainData = nullptr;
    } resizeData{ &str, callback, user_data };
    // the same resizing callback as in imgui_stdlib.cpp, which does not expose it
    ImGuiInputTextCallback resizeCallback = []( ImGuiInputTextCallbackData* data ) -> int
    {
        auto& d = *static_cast<ResizeData*>( data->UserData );
        if ( data->EventFlag == ImGuiInputTextFlags_CallbackResize )
        {
            d.str->resize( size_t( data->BufTextLen ) );
            data->Buf = d.str->data();
            return 0;
        }
        if ( !d.chain )
            return 0;
        data->UserData = d.chainData;
        return d.chain( data );
    };
    return basicTextInput( label, str, flags, [&]
    {
        return ImGui::InputTextEx( label, hint, str.data(), int( str.capacity() + 1 ), size,
            flags | ImGuiInputTextFlags_Multiline | ImGuiInputTextFlags_CallbackResize, resizeCallback, &resizeData );
    } );
}

bool inputTextIntoArrayMultilineWithHint( const char* label, const char* hint, char* buf, size_t buf_size, const ImVec2& size, ImGuiInputTextFlags flags, ImGuiInputTextCallback callback, void* user_data )
{
    return basicTextInputIntoArray( label, buf, buf_size, flags, [&]
    {
        return ImGui::InputTextEx( label, hint, buf, int( buf_size ), size, flags | ImGuiInputTextFlags_Multiline, callback, user_data );
    } );
}

static bool basicTextInputMultilineFullyScrollable( CachedTextSize& cache, const char *label, const char* buf, ImVec2 size, auto &&func )
{
    auto calcSize = [&]
    {
        cache.cachedSize = ImGui::CalcTextSize( buf ) + ( ImGui::GetStyle().FramePadding + ImGui::GetStyle().WindowPadding ) * 2;
    };
    if ( !cache.cachedSize )
        calcSize();

    // Default size.
    // Height is taken from `ImGui::TextInputEx()`, from `const ImVec2 frame_size = ...`,
    //   but it can be anything, we don't rely on it matching the default height.
    // Width is completely arbitrary.
    size = ImGui::CalcItemSize( size, ImGui::GetContentRegionAvail().x, ImGui::GetFontSize() * 8 + ImGui::GetStyle().FramePadding.y * 2 );

    // We could always enable the horizontal scrollbar, but then it flashes for 1 frame when you add enough lines
    //   to enable the VERTICAL scrollbar (both flash for 1 frame, then only the vertical one remains)
    ImGui::BeginChild( label, size, ImGuiChildFlags_None, ( cache.cachedSize->x > size.x ) * ImGuiWindowFlags_HorizontalScrollbar );
    MR_FINALLY{ ImGui::EndChild(); };

    bool ret = func( ImGuiMath::max( *cache.cachedSize, ImGui::GetContentRegionAvail() ) );

    if ( ImGui::IsItemEdited() )
        calcSize();

    return ret;
}

bool inputTextMultilineFullyScrollable( CachedTextSize& cache, const char* label, std::string& str, const ImVec2& size, ImGuiInputTextFlags flags, ImGuiInputTextCallback callback, void* user_data )
{
    return basicTextInputMultilineFullyScrollable(
        cache, label, str.c_str(), size,
        // Since the textbox is inside a child window, we don't pass the actual label. It wouldn't fit anyway.
        [&]( ImVec2 size ){ return inputTextMultiline( "###textbox", str, size, flags | ImGuiInputTextFlags_NoHorizontalScroll, callback, user_data ); }
    );
}

bool inputTextIntoArrayMultilineFullyScrollable( CachedTextSize& cache, const char* label, char* buf, size_t buf_size, const ImVec2& size, ImGuiInputTextFlags flags, ImGuiInputTextCallback callback, void* user_data )
{
    return basicTextInputMultilineFullyScrollable(
        cache, label, buf, size,
        // Since the textbox is inside a child window, we don't pass the actual label. It wouldn't fit anyway.
        [&]( ImVec2 size ){ return inputTextIntoArrayMultiline( "###textbox", buf, buf_size, size, flags | ImGuiInputTextFlags_NoHorizontalScroll, callback, user_data ); }
    );
}

bool inputTextCentered( const char* label, std::string& str, float width /*= 0.0f*/,
    ImGuiInputTextFlags flags /*= 0*/, ImGuiInputTextCallback callback /*= nullptr*/, void* user_data /*= nullptr */ )
{
    const auto& style = ImGui::GetStyle();
    const auto estimatedSize = ImGui::CalcTextSize( str.c_str() );
    const ImVec2 padding{ 2 * style.FramePadding.x * UI::scale() , 2 * style.FramePadding.y * UI::scale() };
    const auto actualWidth = ( width == 0.0f ) ? estimatedSize.x + padding.x : width;

    ImGui::SetNextItemWidth( actualWidth );
    StyleParamHolder sh;
    if ( actualWidth > estimatedSize.x )
        sh.addVar( ImGuiStyleVar_FramePadding, { ( actualWidth - estimatedSize.x ) * 0.5f, style.FramePadding.y } );

    return inputText( label, str, flags, callback, user_data );
}

bool inputTextCenteredReadOnly( const char* label, const std::string& str, float width /*= 0.0f*/, const std::optional<ImVec4>& textColor /*= {} */, const std::optional<ImVec4>& labelColor /*= {}*/, bool selectable /*= true*/, const std::string& tooltip /*= {}*/ )
{
    const auto& style = ImGui::GetStyle();
    const auto estimatedSize = ImGui::CalcTextSize( str.c_str() );
    const ImVec2 padding( 2 * style.FramePadding.x, 2 * style.FramePadding.y );
    const auto actualWidth = ( width == 0.0f ) ? estimatedSize.x + padding.x : width;

    ImGui::SetNextItemWidth( actualWidth );
    StyleParamHolder sh;
    if ( actualWidth > estimatedSize.x )
        sh.addVar( ImGuiStyleVar_FramePadding, { std::floor( ( actualWidth - estimatedSize.x ) * 0.5f ), style.FramePadding.y } );

    if ( textColor )
    {
        ImGui::PushStyleColor( ImGuiCol_Text, *textColor );
    }
    else
    {
        auto transparentColor = ImGui::GetStyleColorVec4( ImGuiCol_Text );
        transparentColor.w *= 0.5f;
        ImGui::PushStyleColor( ImGuiCol_Text, transparentColor );
    }
    if ( selectable )
        inputText( ( std::string( "##" ) + label ).c_str(), const_cast< std::string& >( str ), ImGuiInputTextFlags_ReadOnly | ImGuiInputTextFlags_AutoSelectAll );
    else
        // non-selectable variant: LabelText draws its value at pos + FramePadding, so the centering trick above carries over
        ImGui::LabelText( ( std::string( "##" ) + label ).c_str(), "%s", str.c_str() );
    ImGui::PopStyleColor();
    const bool tooltipShown = !tooltip.empty() && setTooltipIfHovered( tooltip );

    std::size_t endOfLabel = std::string_view( label ).find( "##" );

    if ( endOfLabel > 0 )
    {
        ImGui::SameLine( 0, ImGui::GetStyle().ItemInnerSpacing.x );
        if ( labelColor )
            ImGui::PushStyleColor( ImGuiCol_Text, *labelColor );
        ImGui::TextUnformatted( label, endOfLabel != std::string_view::npos ? label + endOfLabel : nullptr );
        if ( labelColor )
            ImGui::PopStyleColor();
    }
    return tooltipShown;
}

const std::pair<const char*, ImU32>& notificationChar( NotificationType type )
{
    static constexpr std::array< std::pair<const char*, ImU32>, int( MR::NotificationType::Count )> notificationParams
    {
        std::pair<const char*, ImU32> { "\xef\x81\xaa", 0xff4444e2 },
        std::pair<const char*, ImU32> { "\xef\x81\xb1", 0xff0092ff },
        std::pair<const char*, ImU32> { "\xef\x83\xb3", 0xffff831b },
        std::pair<const char*, ImU32> { "\xef\x8b\xb2", 0xff0092ff }
    };
    return notificationParams[int( type )];
}

void mouseControlHint( ImGuiMouseButton btn, const std::string& hint )
{
    std::string btnIconName;
    switch ( btn )
    {
    default:
    case ImGuiMouseButton_Left:
        btnIconName = "mouse left";
        break;
    case ImGuiMouseButton_Right:
        btnIconName = "mouse right";
        break;
    case ImGuiMouseButton_Middle:
        btnIconName = "mouse scroll";
        break;
    }
    ImVec2 iconSize = ImVec2( 24, 24 ) * UI::scale();
    auto icon = RibbonIcons::findByName( btnIconName, iconSize.x, RibbonIcons::ColorType::White, RibbonIcons::IconType::IndependentIcons );
    if ( icon )
    {
        ImGui::Image( *icon, iconSize, ImGui::GetStyleColorVec4( ImGuiCol_Text ) );
    }
    else
    {
        assert( false );
        ImGui::Dummy( iconSize );
    }

    ImGui::SameLine();
    ImGui::SetCursorPosX( ImGui::GetCursorPosX() - ImGui::GetStyle().ItemSpacing.x + 8 * UI::scale() );
    UI::alignTextToControl( iconSize.y );
    UI::transparentText( "%s", hint.c_str() );
}

void transparentText( const char* fmt, ... )
{
    auto transparentColor = ImGui::GetStyleColorVec4( ImGuiCol_Text );
    transparentColor.w *= 0.5f;
    ImGui::PushStyleColor( ImGuiCol_Text, transparentColor );
    va_list args;
    va_start( args, fmt );
    ImGui::TextV( fmt, args );
    va_end( args );
    ImGui::PopStyleColor();
}

void transparentTextWrapped( const char* fmt, ... )
{
    auto transparentColor = ImGui::GetStyleColorVec4( ImGuiCol_Text );
    transparentColor.w *= 0.5f;
    ImGui::PushStyleColor( ImGuiCol_Text, transparentColor );
    va_list args;
    va_start( args, fmt );
    ImGui::TextWrappedV( fmt, args );
    va_end( args );
    ImGui::PopStyleColor();
}

void notificationFrame( NotificationType type, const std::string& str )
{
    auto drawList = ImGui::GetWindowDrawList();
    if ( !drawList )
        return;

    auto width = ImGui::GetContentRegionAvail().x;
    Color bgColor = ColorTheme::getRibbonColor( ColorTheme::RibbonColorsType::BackgroundSecStyle );
    auto textSize = ImGui::CalcTextSize( str.c_str(), nullptr, false, width - StyleConsts::Notification::cTextFramePadding.x * UI::scale() );

    auto pos = ImGui::GetCursorPos();
    auto sPos = ImGui::GetCursorScreenPos();
    drawList->AddRectFilled( sPos, sPos + ImVec2( width, textSize.y + 2 * StyleConsts::Notification::cTextFramePadding.y * UI::scale() ), bgColor.getUInt32(),
        UI::scale() * StyleConsts::Notification::cTextFrameRounding );
    ImGui::SetCursorPos( pos + StyleConsts::Notification::cTextFramePadding * UI::scale() );
    transparentTextWrapped( "%s", str.c_str() );

    RibbonFontHolder iconsFont( RibbonFontManager::FontType::Icons, 0.7f );

    ImGui::SetCursorPos( pos + ImVec2( StyleConsts::Notification::cTextFramePadding.y * UI::scale(), StyleConsts::Notification::cTextFramePadding.y * UI::scale() ) );
    ImGui::PushStyleColor( ImGuiCol_Text, UI::notificationChar( type ).second );
    ImGui::Text( "%s", UI::notificationChar( type ).first );
    ImGui::PopStyleColor();

    iconsFont.popFont();

    ImGui::SetCursorPos( pos );
    ImGui::Dummy( ImVec2( width, textSize.y + 2 * StyleConsts::Notification::cTextFramePadding.y * UI::scale() ) );
}

namespace detail
{

bool textFits( const std::string& text, float width )
{
    return ImGui::CalcTextSize( text.c_str() ).x < width;
}

bool rightAlignedText( const std::string& text, const std::string& tooltip )
{
    const float textWidth = ImGui::CalcTextSize( text.c_str() ).x;
    ImGui::SetCursorPosX( ImGui::GetCursorPosX() + std::max( 0.f, ImGui::GetContentRegionAvail().x - textWidth ) );
    ImGui::TextUnformatted( text.c_str() );
    return !tooltip.empty() && setTooltipIfHovered( tooltip );
}

}

bool setTooltipIfHovered( const std::string& text )
{
    if ( !ImGui::IsItemHovered( ImGuiHoveredFlags_AllowWhenDisabled ) || ImGui::IsItemActive() )
        return false;

    // default ImGui values
    StyleParamHolder sh;
    sh.addVar( ImGuiStyleVar_FramePadding, { 4.0f * UI::scale(), 5.0f * UI::scale() } );
    sh.addVar( ImGuiStyleVar_WindowPadding, { 8.0f * UI::scale(), 8.0f * UI::scale() } );

    constexpr float cMaxWidth = 400.f;
    const auto& style = ImGui::GetStyle();
    auto textSize = ImGui::CalcTextSize( text.c_str(), nullptr, false, cMaxWidth * UI::scale() - style.WindowPadding.x * 2 );
    ImGui::SetNextWindowSize( ImVec2{ textSize.x + style.WindowPadding.x * 2, 0 } );

    ImGui::BeginTooltip();
    ImGui::TextWrapped( "%s", text.c_str() );
    ImGui::EndTooltip();
    return true;
}

void separator( const std::string& text /*= ""*/, int issueCount /*= -1 */ )
{
    separator(
        text,
        issueCount > 0 ? ImVec4{ 0.886f, 0.267f, 0.267f, 1.0f } : ImVec4{ 0.235f, 0.663f, 0.078f, 1.0f },
        issueCount >= 0 ? std::to_string( issueCount ) : "");
}

void separator(
    const std::string& text,
    const ImVec4& color,
    const std::string& issue )
{
    return separator( SeparatorParams{ .label = text,.suffix = issue,.suffixFrameColor = Color( color.x,color.y,color.z,color.w ) } );
}

void separator( const ImGuiImage& icon, const std::string& text, const Vector2f& iconSize /*= { 24.f, 24.f } */ )
{
    return separator( SeparatorParams{ .icon = &icon,.iconSize = iconSize,.label = text } );
}

void separator( const std::string& textureName, const std::string& text, const Vector2f& iconSize /*= { 24.f, 24.f }*/ )
{
    const auto icon = RibbonIcons::findByName( textureName, iconSize.x * UI::scale(), RibbonIcons::ColorType::White, RibbonIcons::IconType::IndependentIcons );
    assert( icon );
    if ( icon )
        separator( *icon, text, iconSize );
    else
        separator( text );
}

void separator( const SeparatorParams& params )
{
    float scaling = UI::scale() * params.extraScale;

    const auto& style = ImGui::GetStyle();
    if ( !params.forceImGuiSpacing && style.ItemSpacing.y < MR::cSeparateBlocksSpacing * scaling )
    {
        ImGui::SetCursorPosY( ImGui::GetCursorPosY() + MR::cSeparateBlocksSpacing * scaling );
    }

    if ( params.label.empty() && !params.icon && params.suffix.empty() )
    {
        ImGui::Separator();
    }
    else
    {
        const float iconWidth = params.iconSize.x * scaling;
        const float iconHeight = params.iconSize.y * scaling;
        const float shiftPosY = ( ImGui::GetTextLineHeight() - iconHeight ) / 2.f;
        const int elementsCount = 1 + ( params.icon ? 1 : 0 ) + ( ( !params.label.empty() || !params.suffix.empty() ) ? 1 : 0 );
        if ( ImGui::BeginTable( ( std::string( "SeparatorTable_" ) + params.label ).c_str(), elementsCount, ImGuiTableFlags_SizingFixedFit ) )
        {
            if ( params.icon )
                ImGui::TableSetupColumn( "##icon" );
            if ( !params.label.empty() || !params.suffix.empty() )
                ImGui::TableSetupColumn( "##text" );
            ImGui::TableSetupColumn( "##separator", ImGuiTableColumnFlags_WidthStretch );
            // icon
            if ( params.icon )
            {
                ImGui::TableNextColumn();
                ImGui::SetCursorPosY( ImGui::GetCursorPosY() + shiftPosY );
                ImGui::Image( *params.icon, { iconWidth, iconHeight }, ColorTheme::getRibbonColor( ColorTheme::RibbonColorsType::TabActiveText ) );
            }
            // text
            if ( !params.label.empty() || !params.suffix.empty() )
            {
                ImGui::TableNextColumn();
                RibbonFontHolder sbFont( MR::RibbonFontManager::FontType::SemiBold );
                if ( !params.label.empty() )
                    ImGui::Text( "%s", params.label.c_str() );
                ImGui::SameLine();
                if ( !params.suffix.empty() )
                {
                    if ( params.suffixFrameColor )
                        ImGui::PushStyleColor( ImGuiCol_FrameBg, params.suffixFrameColor->getUInt32() );
                    ImGui::SetCursorPosY( ImGui::GetCursorPosY() - ImGui::GetTextLineHeight() * 0.5f + style.FramePadding.y * 0.5f );
                    const float width = std::max( 20.0f * scaling, ImGui::CalcTextSize( params.suffix.c_str() ).x + 2.0f * style.FramePadding.x );
                    UI::inputTextCenteredReadOnly( "##Issue", params.suffix, width, ImGui::GetStyleColorVec4( ImGuiCol_Text ) );
                    if ( params.suffixFrameColor )
                        ImGui::PopStyleColor();
                }
                sbFont.popFont();
            }

            // separator
            ImGui::TableNextColumn();
            ImGui::SetCursorPosY( ImGui::GetCursorPosY() + std::round( ImGui::GetTextLineHeight() * 0.5f ) );
            ImGui::Separator();

            ImGui::EndTable();
        }
        if ( params.icon && shiftPosY < 0.f )
            ImGui::SetCursorPosY( ImGui::GetCursorPosY() + shiftPosY );
    }

    if ( !params.forceImGuiSpacing && style.ItemSpacing.y < MR::cSeparateBlocksSpacing * scaling )
    {
        ImGui::SetCursorPosY( ImGui::GetCursorPosY() + MR::cSeparateBlocksSpacing * scaling - ImGui::GetStyle().ItemSpacing.y );
    }

    ImGui::Dummy( ImVec2( 0, 0 ) );
}

void progressBar( float fraction, const Vector2f& sizeArg /*= Vector2f( -1, 0 ) */ )
{
    auto& textureG = getTexture( TextureType::Gradient );
    if ( !textureG )
        return ImGui::ProgressBar( fraction, sizeArg );
    auto* context = ImGui::GetCurrentContext();
    if ( !context )
        return;
    ImGuiWindow* window = context->CurrentWindow;
    if ( !window || window->SkipItems )
        return;

    auto* drawList = window->DrawList;
    if ( !drawList )
        return;

    const ImGuiStyle& style = context->Style;

    ImVec2 pos = window->DC.CursorPos;
    ImVec2 size = ImGui::CalcItemSize( sizeArg, ImGui::CalcItemWidth(), ImGui::GetFrameHeight() );
    ImRect bb( pos, pos + size );
    ImGui::ItemSize( size, style.FramePadding.y );
    if ( !ImGui::ItemAdd( bb, 0 ) )
        return;

    auto textWidth = ImGui::CalcTextSize( "65%" ).x; // text given for reference in design

    auto pgWidth = size.x - textWidth - StyleConsts::ProgressBar::internalSpacing * UI::scale();

    const auto& bgColor = ColorTheme::getRibbonColor( ColorTheme::RibbonColorsType::ProgressBarBackground );
    drawList->AddRectFilled( bb.Min, ImVec2( bb.Min.x + pgWidth, bb.Max.y ), bgColor.getUInt32(), StyleConsts::ProgressBar::rounding * UI::scale() );
    if ( fraction > 0.0f )
    {
        drawList->AddImageRounded(
            textureG->getImTextureId(),
            bb.Min,
            ImVec2( bb.Min.x + pgWidth * std::clamp( fraction, 0.0f, 1.0f ), bb.Max.y ),
            ImVec2( 0.5f, 0.25f ), ImVec2( 0.5f, 0.75f ),
            Color::white().getUInt32(), StyleConsts::ProgressBar::rounding * UI::scale() );
    }
    // Default displaying the fraction as percentage string, but user can override it
    char textBuf[8];
    ImFormatString( textBuf, IM_ARRAYSIZE( textBuf ), "%d%%", int( fraction * 100 ) );
    ImVec2 realTextSize = ImGui::CalcTextSize( textBuf );

    ImGui::RenderText( ImVec2( bb.Max.x - realTextSize.x, bb.Min.y + ( size.y - realTextSize.y ) * 0.5f ), textBuf );
}

bool beginTabBar( const char* str_id, ImGuiTabBarFlags flags )
{
    const auto& style = ImGui::GetStyle();
    // Adjust tabs size
    ImGui::PushStyleVar( ImGuiStyleVar_FramePadding, ImVec2( style.FramePadding.x + 2, style.FramePadding.y + 4 ) );
    ImGui::PushStyleVar( ImGuiStyleVar_ItemSpacing, MR::StyleConsts::pluginItemSpacing );

    bool result = ImGui::BeginTabBar( str_id, flags );

    ImGui::PopStyleVar( 2 );
    return result;
}

void endTabBar()
{
    ImGui::EndTabBar();
}

bool beginTabItem( const char* label, bool* p_open, ImGuiTabItemFlags flags )
{
    // Set colors
    ImGuiTabBar* tab_bar = ImGui::GetCurrentTabBar();
    assert( tab_bar );
    ImGuiID itemId = ImGui::GetCurrentWindowRead()->GetID( label );
    bool active = tab_bar->VisibleTabId == itemId;
    ImGui::PushStyleColor( ImGuiCol_Text,
        ColorTheme::getRibbonColor( active ? ColorTheme::RibbonColorsType::DialogTabText :
                                             ColorTheme::RibbonColorsType::TabActiveText ) );
    ImGui::PushStyleColor( ImGuiCol_TabHovered,
        ColorTheme::getRibbonColor( active ? ColorTheme::RibbonColorsType::DialogTabActiveHovered :
                                             ColorTheme::RibbonColorsType::DialogTabHovered ) );
    ImGui::PushStyleColor( ImGuiCol_Tab,
        ColorTheme::getRibbonColor( active ? ColorTheme::RibbonColorsType::TabActive :
                                             ColorTheme::RibbonColorsType::Borders ) );

    const auto& style = ImGui::GetStyle();
    // Adjust tab size
    ImGui::PushStyleVar( ImGuiStyleVar_FramePadding, ImVec2( style.FramePadding.x + 2, style.FramePadding.y + 4 ) );
    // Set spacing between tabs
    ImGui::PushStyleVar( ImGuiStyleVar_ItemInnerSpacing, ImVec2( style.ItemInnerSpacing.x - 1, style.ItemInnerSpacing.y ) );

    if ( auto opt = TestEngine::createValueTentative<bool>( label ); opt && *opt )
        flags |= ImGuiTabItemFlags_SetSelected;

    bool result = ImGui::BeginTabItem( label, p_open, flags );

    (void)TestEngine::createValue( label, result, false, true );

    ImGui::PopStyleVar( 2 );
    ImGui::PopStyleColor( 3 );
    return result;
}

void endTabItem()
{
    ImGui::EndTabItem();
}


void alignTextToFramePadding( float padding )
{
    ImGuiWindow* window = ImGui::GetCurrentWindow();
    ImGuiContext& g = *GImGui;
    window->DC.CurrLineSize.y = ImMax( window->DC.CurrLineSize.y, g.FontSize + 2 * padding );
    window->DC.CurrLineTextBaseOffset = ImMax( window->DC.CurrLineTextBaseOffset, padding );
}

void alignTextToControl( float controlHeight )
{
    alignTextToFramePadding( std::floor( ( controlHeight - GImGui->FontSize ) * 0.5f ) );
}

void alignTextToRadioButton()
{
    // Radio button text position is rounded up
    alignTextToFramePadding( std::ceil( ( cRadioButtonSize * UI::scale() - GImGui->FontSize ) * 0.5f ) );
}

void alignTextToCheckBox()
{
    alignTextToFramePadding( cCheckboxPadding * UI::scale() );
}

void alignTextToButton()
{
    alignTextToFramePadding( cGradientButtonFramePadding * UI::scale() );
}

void alignCheckBoxToFramePadding( float padding )
{
    // zero-width item of the control's height: anchors the line's top and height before the checkbox is shifted down
    ImGui::Dummy( ImVec2( 0, ImGui::GetFontSize() + 2 * padding ) );
    ImGui::SameLine( 0, 0 );
    ImGui::SetCursorPosY( ImGui::GetCursorPosY() + padding - cCheckboxPadding * UI::scale() );
}

void alignCheckBoxToControl( float controlHeight )
{
    alignCheckBoxToFramePadding( ( controlHeight - ImGui::GetFontSize() ) * 0.5f );
}


void highlightWindowArea( const ImVec2& min, const ImVec2& max )
{
    const ImGuiStyle& style = ImGui::GetStyle();
    ImVec2 boxMin;
    auto windowPos = ImGui::GetWindowPos();
    if ( min.x < 0.0f || min.y < 0.0f )
    {
        boxMin = ImGui::GetCurrentWindowRead()->DC.CursorPos;
        boxMin.x -= style.WindowPadding.x;
    }
    else
    {
        boxMin = windowPos + min;
        boxMin.y -= ImGui::GetScrollY();
    }

    ImVec2 boxMax;
    if ( max.x < 0.0f || max.y < 0.0f )
    {
        auto region = ImGui::GetContentRegionMax();
        boxMax = windowPos;
        boxMax.x += region.x + style.WindowPadding.x * 2.f;
        boxMax.y += region.y + ImGui::GetScrollMaxY() + style.WindowPadding.y * 2.f;
    }
    else
    {
        boxMax = windowPos + max;
        boxMax.y -= ImGui::GetScrollY();
    }

    ImGui::SetCursorPosY( ImGui::GetCursorPosY() + cSeparateBlocksSpacing * UI::scale() );
    ImGui::GetCurrentWindow()->DrawList->AddRectFilled( boxMin, boxMax, Color( ImGui::GetStyleColorVec4( ImGuiCol_Header ) ).getUInt32() );
}

std::string CustomConfigModalSettings::popupName() const
{
    return "Save " + configName + "##Config" + imGuiIdKey;
}

void saveCustomConfigModal( const CustomConfigModalSettings& settings )
{
    const auto& style = ImGui::GetStyle();

    static std::string currentConfigName;

    auto existingPopupName = settings.configName + " already exists##" + settings.configName + "Helper";
    auto overrideExistingModal = [&] ()->bool
    {
        ModalDialog warningPopup( existingPopupName, {
            .text = settings.configName + " preset with this name already exists, override?",
        } );
        if ( !warningPopup.beginPopup() )
            return false;
        auto w = ImGui::GetContentRegionAvail().x;
        auto p = style.FramePadding.x;
        bool saved = false;
        if ( UI::buttonCommonSize( "Yes", Vector2f( ( w - p ) * 0.5f, 0 ), ImGuiKey_Enter ) )
        {
            assert( settings.onSave );
            saved = settings.onSave && settings.onSave( currentConfigName );
            if ( saved )
                ImGui::CloseCurrentPopup();
        }
        ImGui::SameLine( 0, p );
        if ( UI::buttonCommonSize( "No", Vector2f( ( w - p ) * 0.5f, 0 ), ImGuiKey_Escape ) )
        {
            ImGui::CloseCurrentPopup();
        }
        warningPopup.endPopup();
        return saved;
    };

    if ( settings.inputNameDialog || !settings.inputName )
    {
        auto popupName = settings.popupName();

        if ( settings.triggerSave )
        {
            ImGui::EnqueuePopup( popupName.c_str() );
        }

        ModalDialog saveDialog( popupName.c_str(), {
            .headline = "Save " + settings.configName,
        } );
        if ( !saveDialog.beginPopup() )
            return;

        ImGui::PushStyleVar( ImGuiStyleVar_FramePadding, { style.FramePadding.x, cInputPadding * UI::scale() } );

        ImGui::SetNextItemWidth( saveDialog.windowWidth() - 2 * style.WindowPadding.x - style.ItemInnerSpacing.x - ImGui::CalcTextSize( "Name" ).x );
        if ( settings.inputName )
        {
            UI::inputText( "Name", *settings.inputName );
            currentConfigName = *settings.inputName;
        }
        else
            UI::inputText( "Name", currentConfigName );
        ImGui::PopStyleVar();

        const float btnWidth = cModalButtonWidth * UI::scale();

        ImGui::PushStyleVar( ImGuiStyleVar_FramePadding, { style.FramePadding.x, cButtonPadding * UI::scale() } );
        bool valid = !currentConfigName.empty() && !hasProhibitedChars( currentConfigName );
        if ( UI::button( "Save", valid, Vector2f( btnWidth, 0 ) ) )
        {
            std::error_code ec;
            if ( settings.warnExisting && std::filesystem::is_regular_file( settings.configDirectory / asU8String( currentConfigName + ".json" ), ec ) )
            {
                ImGui::EnqueuePopup( existingPopupName.c_str() );
            }
            else
            {
                assert( settings.onSave );
                if ( settings.onSave && settings.onSave( currentConfigName ) )
                    ImGui::CloseCurrentPopup();
            }
        }
        ImGui::PopStyleVar();
        if ( !valid )
        {
            UI::setTooltipIfHovered( currentConfigName.empty() ?
                "Cannot save " + settings.configName + " with empty name" :
                "Please do not use any of these symbols: \? * / \\ \" < >" );
        }

        if ( overrideExistingModal() )
            ImGui::CloseCurrentPopup();

        ImGui::SameLine();

        ImGui::SetCursorPosX( saveDialog.windowWidth() - btnWidth - style.WindowPadding.x );
        ImGui::PushStyleVar( ImGuiStyleVar_FramePadding, { style.FramePadding.x, cButtonPadding * UI::scale() } );
        if ( UI::buttonCommonSize( "Cancel", Vector2f( btnWidth, 0 ), ImGuiKey_Escape ) )
            ImGui::CloseCurrentPopup();
        ImGui::PopStyleVar();

        saveDialog.endPopup();
    }
    else
    {
        if ( settings.triggerSave )
        {
            currentConfigName = replaceProhibitedChars( *settings.inputName );

            std::error_code ec;
            if ( settings.warnExisting && std::filesystem::is_regular_file( settings.configDirectory / asU8String( currentConfigName + ".json" ), ec ) )
            {
                ImGui::EnqueuePopup( existingPopupName.c_str() );
            }
            else
            {
                assert( settings.onSave );
                if ( settings.onSave )
                    settings.onSave( currentConfigName );
            }
        }
        overrideExistingModal();
    }
}

} // namespace UI

}

namespace MR::UI
{

// Definitions for the drag<>() instantiations declared extern template in MRUIStyle.h.
#define MR_X( E ) \
    template bool drag<E, float, float, float>( const char*, float&, float, const float&, const float&, UnitToStringParams<E>, ImGuiSliderFlags, const float&, const float& ); \
    template bool drag<E, int, int, int>( const char*, int&, int, const int&, const int&, UnitToStringParams<E>, ImGuiSliderFlags, const int&, const int& ); \
    template bool drag<E, int, float, int>( const char*, int&, float, const int&, const int&, UnitToStringParams<E>, ImGuiSliderFlags, const int&, const int& );
DETAIL_MR_UNIT_ENUMS( MR_X )
#undef MR_X

} // namespace MR::UI
