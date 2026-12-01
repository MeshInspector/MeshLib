# MeshLib Text Display Reference

This document catalogs every exported function, class, and template in MeshLib that is relevant to displaying or rendering text — including 3D geometry-based text, ImGui overlay labels, measurement annotations, font management, low-level `ImDrawList`-based drawing, the `MR::UI` widget library (buttons, checkboxes, sliders, combos, text inputs, separators, etc.), ImGui helper extensions, notifications, modals, progress bars, palette labels, internationalization, clipboard, and more.

---

## Table of Contents

1. [Core Data Type — `PositionedText`](#1-core-data-type--positionedtext)
2. [MRSymbolMesh — Text-to-3D-Mesh Conversion](#2-mrsymbolmesh--text-to-3d-mesh-conversion)
   - [Params structs](#21-parameter-structs)
   - [Free functions](#22-free-functions)
   - [`ObjectLabel` — scene object](#23-objectlabel--scene-object)
   - [`ChangeLabelAction` — undo/redo](#24-changelabelaction--undoredo)
3. [MRViewer — ImGui Overlay Labels](#3-mrviewer--imgui-overlay-labels)
   - [`ObjectImGuiLabel`](#31-objectimguilabel)
   - [`AncillaryLabel`](#32-ancillarylabel)
   - [`AncillaryImGuiLabel`](#33-ancillaryimguilabel)
   - [`UI::NonOverlappingLabelTask`](#34-uinonoverlappinglabeltask)
4. [MRViewer — Low-level `ImDrawList` Text (`ImGuiMeasurementIndicators`)](#4-mrviewer--low-level-imdrawlist-text-imguimeasurementindicators)
   - [Supporting types](#41-supporting-types)
   - [`Text` struct](#42-text-struct)
   - [Free drawing functions](#43-free-drawing-functions)
   - [Measurement tasks (distance, radius, angle, point)](#44-measurement-tasks)
5. [MRViewer — Object Name Tags (`RenderNameObject`)](#5-mrviewer--object-name-tags-rendernameobject)
6. [MRViewer — Render Implementations](#6-mrviewer--render-implementations)
7. [MRViewer — Font Management](#7-mrviewer--font-management)
   - [`RibbonFontManager`](#71-ribbonfontmanager)
   - [`RibbonFontHolder`](#72-ribbonfontholder)
   - [`FontAndSize`](#73-fontandsize)
8. [`MR::UI` Widget Library (`MRUIStyle.h`)](#8-mrui-widget-library-mruistyleh)
9. [ImGui Namespace Extensions (`ImGuiHelpers.h`)](#9-imgui-namespace-extensions-imguihelpersh)
10. [Notifications (`MRRibbonNotification.h`)](#10-notifications-mrribbonnotificationh)
11. [Modal Dialogs (`MRModalDialog.h`, `MRShowModal.h`)](#11-modal-dialogs-mrmodaldalogh-mrshowmodalh)
12. [Save Changes Popup (`MRUISaveChangesPopup.h`)](#12-save-changes-popup-mruisavechangespopuph)
13. [Progress Bar (`MRProgressBar.h`)](#13-progress-bar-mrprogressbarh)
14. [Splash Window (`MRSplashWindow.h`)](#14-splash-window-mrsplashwindowh)
15. [Palette Labels (`MRPalette.h`)](#15-palette-labels-mrpaletteh)
16. [Internationalization (`MRI18n.h`)](#16-internationalization-mri18nh)
17. [Clipboard (`MRClipboard.h`)](#17-clipboard-mrclipboardh)
18. [Viewport Text (`ImGuiMenu::draw_text`)](#18-viewport-text-imguimenudraw_text)
19. [Ribbon Button Drawer (`MRRibbonButtonDrawer.h`)](#19-ribbon-button-drawer-mrribbonbuttondrawerh)
20. [Feature Object Name Text (`MRRenderFeatureObjects.h`)](#20-feature-object-name-text-mrrenderfeatureobjectsh)
21. [UI Test Engine (`MRUITestEngine.h`)](#21-ui-test-engine-mruitestengineh)
22. [Quality Control (`MRUIQualityControl.h`)](#22-quality-control-mruiqualitycontrolh)

---

## 1. Core Data Type — `PositionedText`

**Header:** `MRMesh/MRPositionedText.h`
**Export:** none (plain struct, part of `MRMesh`)

```cpp
struct PositionedText
{
    PositionedText() = default;
    PositionedText( const std::string& text, const Vector3f& position );

    std::string text;
    Vector3f    position;

    bool operator==( const PositionedText& ) const = default;
};
```

Used everywhere a piece of text must carry a world-space attachment point. `MeshLabel` is a deprecated alias (marked `MR_BIND_IGNORE`).

---

## 2. MRSymbolMesh — Text-to-3D-Mesh Conversion

All symbols in this section live in `namespace MR` and are compiled into the `MRSymbolMesh` library.

### 2.1 Parameter Structs

**Header:** `MRSymbolMesh/MRSymbolMesh.h`

```cpp
enum AlignType { Left, Center, Right };

struct SymbolMeshParams
{
    std::string           text;
    int                   fontDetalization{ 5 };          // Bezier curve detail
    Vector2f              symbolsDistanceAdditionalOffset{ 0, 0 }; // extra spacing
    float                 symbolsThicknessOffsetModifier{ 0.0f };  // costly if non-zero
    AlignType             align{ AlignType::Left };
    std::filesystem::path pathToFontFile;                 // path to a .ttf file

    static constexpr float MaxGeneratedFontHeight = 5826.0f * 1e-3f;
};
```

---

**Header:** `MRSymbolMesh/MRAlignTextToMesh.h`

```cpp
struct TextMeshAlignParams : SymbolMeshParams
{
    MeshTriPoint  startPoint;                  // pivot attachment on target mesh
    Vector2f      pivotPoint{ 0, 0 };          // (0,0)=bottom-left … (1,1)=top-right
    Vector3f      direction;                   // text orientation, must be non-zero
    const Vector3f* textNormal{ nullptr };     // nullptr → use mesh normal at startPoint
    float         fontHeight{ 1.0f };          // meters
    float         surfaceOffset{ 1.0f };       // mesh offset
    float         textMaximumMovement{ 2.5f }; // max alignment shift, meters
    bool          fontBasedSizeCalc{ false };
};

struct BendTextAlongCurveParams
{
    SymbolMeshParams symbolMesh;
    float            pivotCurveTime{ 0 };      // curve parameter of the pivot
    Vector2f         pivotBoxPoint{ 0, 0 };
    float            fontHeight{ 1.0f };       // meters
    float            surfaceOffset{ 1.0f };
    bool             fontBasedSizeCalc{ false };
    bool             periodicCurve{ false };   // xr = x - floor(x) wrapping
    bool             stretch{ true };          // stretch text to fill curve
};
```

---

### 2.2 Free Functions

**Header:** `MRSymbolMesh/MRSymbolMesh.h`

```cpp
// Convert text into a flat set of 2D contours (glyph outlines).
MRSYMBOLMESH_API Expected<Contours2f>
    createSymbolContours( const SymbolMeshParams& params );

// Convert text into a Z-facing 3D mesh.
MRSYMBOLMESH_API Expected<Mesh>
    createSymbolsMesh( const SymbolMeshParams& params );
```

**Header:** `MRSymbolMesh/MRAlignTextToMesh.h`

```cpp
// Build a symbol mesh and snap it onto a mesh surface.
MRSYMBOLMESH_API Expected<Mesh>
    alignTextToMesh( const Mesh& mesh, const TextMeshAlignParams& params );

// Build a symbol mesh and bend it along a parametric curve f(t) → position.
// `curve` maps (x∈[0,1], pivotY) → 3D position.
MRSYMBOLMESH_API Expected<Mesh>
    bendTextAlongCurve( const CurveFunc& curve, const BendTextAlongCurveParams& params );

// Build a symbol mesh and bend it along an explicit polyline.
MRSYMBOLMESH_API Expected<Mesh>
    bendTextAlongCurve( const CurvePoints& curve, const BendTextAlongCurveParams& params );

// Build a symbol mesh and bend it along a geodesic path (start→path→end).
MRSYMBOLMESH_API Expected<Mesh>
    bendTextAlongSurfacePath( const Mesh& mesh,
                              const GeodesicPath& path,
                              const BendTextAlongCurveParams& params );

// Build a symbol mesh and bend it along a surface path.
MRSYMBOLMESH_API Expected<Mesh>
    bendTextAlongSurfacePath( const Mesh& mesh,
                              const SurfacePath& path,
                              const BendTextAlongCurveParams& params );
```

---

### 2.3 `ObjectLabel` — scene object

**Header:** `MRSymbolMesh/MRObjectLabel.h`
**Export:** `MRSYMBOLMESH_CLASS` / `MRSYMBOLMESH_API`

Inherits `VisualObject`. Holds a `PositionedText` and renders it in the 3D scene as a rasterized mesh label with an optional source point, leader line, and background.

```cpp
enum class LabelVisualizePropertyType
{
    SourcePoint,  // visibility of the anchor dot
    LeaderLine,   // visibility of the connector line
    Background,   // visibility of the text background quad
    Contour,      // visibility of the text glyph outlines
    _count,
};
template <> struct IsVisualizeMaskEnum<LabelVisualizePropertyType> : std::true_type {};

class ObjectLabel : public VisualObject
{
public:
    MRSYMBOLMESH_API ObjectLabel();

    MRSYMBOLMESH_API virtual void applyScale( float scaleFactor ) override;

    MRSYMBOLMESH_API virtual std::shared_ptr<Object> clone() const override;
    MRSYMBOLMESH_API virtual std::shared_ptr<Object> shallowClone() const override;

    // Font size in pixels on screen.
    MRSYMBOLMESH_API virtual void setFontHeight( float size );
    float getFontHeight() const;

    // Text content and 3D world position.
    MRSYMBOLMESH_API void setLabel( const PositionedText& label );
    const PositionedText& getLabel() const;

    // Path to a .ttf font file.
    MRSYMBOLMESH_API void setFontPath( const std::filesystem::path& pathToFont );
    const std::filesystem::path& getFontPath() const;

    // Pivot: (0,0)=bottom-left corner of text, (1,1)=top-right corner.
    // Values outside [0,1] are allowed.
    MRSYMBOLMESH_API void setPivotPoint( const Vector2f& pivotPoint );
    const Vector2f& getPivotPoint() const;
    const Vector2f& getPivotShift() const;  // = pivotPoint * text diagonal

    MRSYMBOLMESH_API virtual void setLeaderLineWidth( float width );
    float getLeaderLineWidth() const;

    MRSYMBOLMESH_API virtual void setSourcePointSize( float size );
    float getSourcePointSize() const;

    MRSYMBOLMESH_API virtual void setBackgroundPadding( float padding );
    float getBackgroundPadding() const;

    // Per-viewport colors.
    MRSYMBOLMESH_API virtual void setSourcePointColor( const Color& color, ViewportId id = {} );
    const Color& getSourcePointColor( ViewportId id = {} ) const;

    MRSYMBOLMESH_API virtual void setLeaderLineColor( const Color& color, ViewportId id = {} );
    const Color& getLeaderLineColor( ViewportId id = {} ) const;

    MRSYMBOLMESH_API void setContourColor( const Color& color, ViewportId id = {} );
    const Color& getContourColor( ViewportId id = {} ) const;

    MRSYMBOLMESH_API const ViewportProperty<Color>& getSourcePointColorsForAllViewports() const;
    MRSYMBOLMESH_API virtual void setSourcePointColorsForAllViewports( ViewportProperty<Color> val );

    MRSYMBOLMESH_API const ViewportProperty<Color>& getLeaderLineColorsForAllViewports() const;
    MRSYMBOLMESH_API virtual void setLeaderLineColorsForAllViewports( ViewportProperty<Color> val );

    MRSYMBOLMESH_API const ViewportProperty<Color>& getContourColorsForAllViewports() const;
    MRSYMBOLMESH_API virtual void setContourColorsForAllViewports( ViewportProperty<Color> val );

    MRSYMBOLMESH_API virtual Box3f getWorldBox( ViewportId = {} ) const override;

    [[nodiscard]] MRSYMBOLMESH_API virtual size_t heapBytes() const override;

    MRSYMBOLMESH_API AllVisualizeProperties getAllVisualizeProperties() const override;
    MRSYMBOLMESH_API const ViewportMask& getVisualizePropertyMask( AnyVisualizeMaskEnum type ) const override;

    // Builds the internal mesh from the current text/font settings.
    // Can be called in parallel for many ObjectLabels before rendering.
    MRSYMBOLMESH_API void buildMeshFromText() const;

    // Returns the internal mesh (only valid between buildMeshFromText() and the next render).
    const std::shared_ptr<Mesh>& labelRepresentingMesh() const;
};
```

---

### 2.4 `ChangeLabelAction` — undo/redo

**Header:** `MRSymbolMesh/MRChangeLabelAction.h`

Not exported (header-only); not `MRSYMBOLMESH_API`. Stores a snapshot of an `ObjectLabel`'s text and pivot point and swaps them on undo/redo.

```cpp
class ChangeLabelAction : public HistoryAction
{
public:
    ChangeLabelAction( const std::string& actionName,
                       std::shared_ptr<ObjectLabel> obj );

    virtual std::string name() const override;
    virtual void action( HistoryAction::Type ) override; // swaps label & pivotPoint
    [[nodiscard]] virtual size_t heapBytes() const override;
};
```

---

## 3. MRViewer — ImGui Overlay Labels

### 3.1 `ObjectImGuiLabel`

**Header:** `MRViewer/MRObjectImGuiLabel.h`
**Export:** `MRVIEWER_CLASS` / `MRVIEWER_API`

Renders a plain text string as an ImGui overlay in the scene — always on top of geometry, depth-sorted among other ImGui labels. Internally uses `RenderImGuiLabelObject` → `UI::NonOverlappingLabelTask`.

```cpp
class ObjectImGuiLabel : public VisualObject
{
public:
    MRVIEWER_API ObjectImGuiLabel();

    MRVIEWER_API std::shared_ptr<Object> clone() const override;
    MRVIEWER_API std::shared_ptr<Object> shallowClone() const override;

    MRVIEWER_API ObjectImGuiLabel( ProtectedStruct, const ObjectImGuiLabel& obj );

    [[nodiscard]] MRVIEWER_API const std::string& getLabel() const;
    MRVIEWER_API void setLabel( std::string value );
};
```

---

### 3.2 `AncillaryLabel`

**Header:** `MRViewer/MRAncillaryLabels.h`
**Guard:** `#ifndef MRMESH_NO_LABEL`
**Export:** `MRVIEWER_CLASS` / `MRVIEWER_API`

RAII helper that creates and owns a non-pickable `ObjectLabel` linked to a parent scene object. Intended for temporary annotations in plugins.

```cpp
struct AncillaryLabel
{
    std::shared_ptr<ObjectLabel> obj;

    AncillaryLabel() = default;
    AncillaryLabel( AncillaryLabel&& ) noexcept = default;

    explicit AncillaryLabel( Object& parent, const PositionedText& text,
                             bool depthTest = false );

    // Attach a new ObjectLabel as a non-pickable child of parent.
    MRVIEWER_API void make( Object& parent, const PositionedText& text,
                            bool depthTest = false );

    // Create an unparented ObjectLabel (caller manages lifetime).
    static MRVIEWER_API std::shared_ptr<ObjectLabel>
        makeDetached( const PositionedText& text, bool depthTest = false );

    MRVIEWER_API void reset();      // detach and stop owning
    ~AncillaryLabel() { reset(); }

    MRVIEWER_API void setText( const PositionedText& text );
    MRVIEWER_API void resetText();
    MRVIEWER_API void setDepthTest( bool depthTest );
    MRVIEWER_API void setPosition( const Vector3f& pos );
};
```

---

### 3.3 `AncillaryImGuiLabel`

**Header:** `MRViewer/MRAncillaryLabels.h`
**Guard:** `#ifndef MRMESH_NO_LABEL`
**Export:** `MRVIEWER_CLASS` / `MRVIEWER_API`

Draws an `ImGuiMeasurementIndicators`-based text bubble anchored to a world-space point. Subscribes to the pre-draw event automatically.

```cpp
class AncillaryImGuiLabel : public PreDrawListener
{
public:
    AncillaryImGuiLabel() = default;

    // Attach to parent; follows parent's worldXf.
    MRVIEWER_API void make( Object& parent, const PositionedText& text );
    MRVIEWER_API void make( std::shared_ptr<Object> parent, const PositionedText& text );

    // World-space label (no parent tracking).
    MRVIEWER_API void make( const PositionedText& text );

    MRVIEWER_API void reset();

    // Pivot: {0,0}=top-left, {0.5,0.5}=center (default), {1,1}=bottom-right.
    // {-0.7, 1.7} works well for labels beside a point.
    Vector2f getPivot() const;
    void     setPivot( Vector2f pivot );

    MRVIEWER_API void overrideParams( const ImGuiMeasurementIndicators::Params& params );
    MRVIEWER_API void resetOverrideParams();
};
```

---

### 3.4 `UI::NonOverlappingLabelTask`

**Header:** `MRViewer/MRUINonOverlappingLabels.h`
**Export:** `MRVIEWER_CLASS` / `MRVIEWER_API`

A `BasicUiRenderTask` that renders a text label at a world position while the layout system keeps labels from overlapping each other across frames.

```cpp
namespace MR::UI {

class NonOverlappingLabelTask : public BasicUiRenderTask
{
public:
    struct Params
    {
        // Mandatory:
        ViewportId  viewportId;
        Vector3f    worldPos;
        std::string id;    // unique per frame per viewport, not displayed
        std::string text;

        // Optional:
        std::shared_ptr<const ImGuiMeasurementIndicators::Params> indicatorParams;
    };

    MRVIEWER_API NonOverlappingLabelTask();
    MRVIEWER_API NonOverlappingLabelTask( Params params );

    MRVIEWER_API void earlyBackwardPass( const BackwardPassParams& params ) override;
    MRVIEWER_API void renderPass() override;
};

// Draws a single label above the viewport. `id` must be stable across frames.
MRVIEWER_API void nonOverlappingLabel();

} // namespace MR::UI
```

---

## 4. MRViewer — Low-level `ImDrawList` Text (`ImGuiMeasurementIndicators`)

**Header:** `MRViewer/MRImGuiMeasurementIndicators.h`
**Namespace:** `MR::ImGuiMeasurementIndicators`
**Export:** `MRVIEWER_API`

All drawing goes directly to an `ImDrawList` (defaulting to `ImGui::GetBackgroundDrawList()`). Provides styled text bubbles, distance arrows, and measurement indicators.

### 4.1 Supporting Types

```cpp
// Controls which rendering pass is drawn (outline, fill, or both).
enum class Element
{
    main    = 1 << 0,
    outline = 1 << 1,
    both    = main | outline,  // use by default
};
MR_MAKE_FLAG_OPERATORS( Element )

// Dotted-line pattern descriptor.
struct Stipple
{
    float patternLength = 16;  // pixels; auto-scaled by UI::scale()
    struct Segment { float a = 0; float b = 0; };
    std::span<const Segment> segments;
};

// Global drawing parameters.
struct Params
{
    ImDrawList* list = ImGui::GetBackgroundDrawList();
    Color colorMain, colorOutline;
    Color colorText, colorTextOutline;
    Color colorTextOutlineHovered, colorTextOutlineActive;

    float pointDiameter                  = 6;
    float width                          = 1.5f;
    float smallWidth                     = 0.75f;
    float outlineWidth                   = 1.5f;
    float textOutlineWidth               = 4.f;
    float textOutlineRounding            = 3.f;
    float clickableLabelLineWidth        = 1.f;
    float clickableLabelLineWidthSelected= 2.f;
    float clickableLabelOutlineWidth     = 1.f;
    float arrowLen                       = 12;
    float arrowHalfWidth                 = 4;
    float arrowTipBackwardOffset         = 2.5f;
    ImVec2 textToLineSpacingA            = { 0, 0 };
    ImVec2 textToLineSpacingB            = { 0, 0 };
    float textToLineSpacingRadius        = 8;
    float totalLenThreshold              = 48;
    float invertedOverhang               = 24;
    float leaderLineLen                  = 20;
    float notchHalfLen                   = 8;
    Stipple stippleDashed;

    MRVIEWER_API Params();  // initializes colors from the current color theme
};

// Optional per-element color override.
struct TextColor
{
    std::optional<ImU32> color;
    TextColor() {}
    TextColor( ImVec4 color );
    TextColor( ImU32  color );
};

// Optional per-element font override.
struct TextFont
{
    ImFont* font = nullptr;
    float   size = 0.f;
};

enum class TextIcon { diameter };

// Styling for a text bubble.
struct TextParams
{
    Color borderColor = Color::transparent();
    struct Line {
        ImVec2               point;
        LineCapDecoration    capDecoration{};
        LineBodyParams       body;
    };
    std::optional<Line> line;  // optional leader line from the bubble
    bool isHovered   = false;
    bool isActive    = false;
    bool isSelected  = false;
};

struct TextResult
{
    ImVec2 textCornerA, textCornerB; // tight rect around the text glyphs
    ImVec2 bgCornerA,   bgCornerB;   // padded background rect
};
```

---

### 4.2 `Text` struct

Represents a richly-formatted block of text with optional inline icons, color changes, and font switches. Can be constructed directly from a string.

```cpp
struct Text
{
    using ElemVar = std::variant<std::string, TextIcon, TextColor, TextFont>;

    struct Elem
    {
        ElemVar var;
        ImVec2  size  = { 0, -1 };  // minimum element size; Y<0 inherits line height
        ImVec2  align;              // [0,0]=top-left … [1,1]=bottom-right
        int     columnId = -1;      // align width across same-id elements
        mutable ImVec2 computedSize;
        mutable ImVec2 computedSizeWithPadding;
    };

    struct Line
    {
        std::vector<Elem> elems;
        ImVec2            size  = { -1, 0 };  // X<0 inherits text width
        ImVec2            align;
        mutable ImVec2    computedSize;
        mutable ImVec2    computedSizeWithPadding;
    };

    std::vector<Line> lines;
    ImVec2            size;          // layout box size (0 → pivot around a point)
    ImVec2            align;         // [0,0]=top-left … [1,1]=bottom-right
    FontAndSize       defaultFont;   // null → use current ImGui font

    mutable ImVec2 computedSize;
    mutable bool   dirty = false;

    // Constructors accepting plain strings.
    Text() {}
    Text( const std::string& text );
    Text( std::string_view text );
    Text( const char* text );

    [[nodiscard]] bool isEmpty() const;

    void addLine();

    // Add string, automatically splitting on newlines.
    MRVIEWER_API void addText( std::string_view text );

    // Low-level: append one Elem to the current line (no newline splitting).
    void addElem( Elem elem );

    // Convenience: wrap any ElemVar item.
    void add( auto&& elem );

    // Recompute `computedSize`; no-op if not dirty (unless force=true).
    MRVIEWER_API void update( bool force = false ) const;

    struct DrawResult { ImVec2 cornerA; ImVec2 cornerB; };

    // Render to `list` at `pos`. Calls update() automatically.
    MRVIEWER_API DrawResult draw( ImDrawList& list, ImVec2 pos,
                                  const TextColor& defaultTextColor = {} ) const;

    // Default font accessor (settable globally).
    [[nodiscard]] MRVIEWER_API static const FontFunc& getStaticDefaultFontFunc();
    MRVIEWER_API static void setStaticDefaultFontFunc( FontFunc func );
};
```

---

### 4.3 Free Drawing Functions

```cpp
// Draw a filled dot.
MRVIEWER_API void point( Element elem, const Params& params, ImVec2 point );

// Draw a floating text bubble.
// `push`  — direction to push the bubble away from center (normalized internally).
// `pivot` — {0,0}=top-left … {0.5,0.5}=center … {1,1}=bottom-right.
MRVIEWER_API std::optional<TextResult> text(
    Element elem, const Params& params, ImVec2 pos,
    const Text& text, const TextParams& textParams = {},
    ImVec2 push = {}, ImVec2 pivot = { 0.5f, 0.5f }
);

// Draw a filled arrowhead triangle.
MRVIEWER_API void arrowTriangle( Element elem, const Params& params,
                                  ImVec2 point, ImVec2 dir );

// Draw a line or arrow between two screen points, with optional cap decorations and text.
MRVIEWER_API std::optional<LineResult> line(
    Element elem, const Params& params,
    ImVec2 a, ImVec2 b, const LineParams& lineParams = {}
);

// Draw a dimensioned distance arrow, auto-choosing normal or inverted style.
MRVIEWER_API std::optional<DistanceResult> distance(
    Element elem, const Params& params,
    ImVec2 a, ImVec2 b, const Text& text, const DistanceParams& distanceParams = {}
);
```

---

### 4.4 Measurement Tasks

`BasicClickableRectUiRenderTask` is the base for tasks that render a labeled measurement and optionally respond to clicks.

**Header:** `MRViewer/MRRenderClickableRect.h`

```cpp
class BasicClickableRectUiRenderTask : public BasicUiRenderTask
{
public:
    virtual void onClick() = 0;
    MRVIEWER_API void earlyBackwardPass( const BackwardPassParams& ) override;

    ImVec2 clickableCornerA, clickableCornerB;
    bool enabled   = true;
    bool isHovered = false;
    bool isActive  = false;
};
```

**Header:** `MRViewer/MRRenderDimensions.h` — `namespace MR::RenderDimensions`

Each task renders a measurement label at a given 3D position. They write to an `ImDrawList` via `ImGuiMeasurementIndicators`.

```cpp
// Common fields available in every *Params struct:
struct CommonParams
{
    const VisualObject* objectToSelect = nullptr;  // clicked → selects this object
    std::string         objectName;                // optional name above measurement
};

// — Point coordinates label —
struct PointParams { CommonParams common; Vector3f point; ImVec2 align = {1,1};
                     std::optional<Vector3f> referencePoint; Vector3f referenceNormal;
                     std::optional<Tolerance> tolerance; bool capIsVisible = true; };
class PointTask : public BasicClickableRectUiRenderTask {
public:
    MRVIEWER_API PointTask( const UiRenderParams&, const AffineXf3f&,
                            Color, const PointParams& );
    MRVIEWER_API void renderPass() override;
    MRVIEWER_API void onClick() override;
};

// — Radius / diameter label —
struct RadiusParams { CommonParams common; Vector3f center; Vector3f radiusAsVector;
                      Vector3f normal; bool drawAsDiameter = false;
                      bool isSpherical = false; float visualLengthMultiplier = 2/3.f; };
class RadiusTask : public BasicClickableRectUiRenderTask {
public:
    MRVIEWER_API RadiusTask( const UiRenderParams&, const AffineXf3f&,
                             Color, const RadiusParams& );
    MRVIEWER_API void renderPass() override;
    MRVIEWER_API void onClick() override;
};

// — Angle label —
struct AngleParams { CommonParams common; Vector3f center; std::array<Vector3f,2> rays;
                     bool isConical = false; std::array<bool,2> shouldVisualizeRay{true,true}; };
class AngleTask : public BasicClickableRectUiRenderTask {
public:
    MRVIEWER_API AngleTask( const UiRenderParams&, const AffineXf3f&,
                            Color, const AngleParams& );
    MRVIEWER_API void renderPass() override;
    MRVIEWER_API void onClick() override;
};

// — Distance / length label —
struct LengthParams { CommonParams common; std::array<Vector3f,2> points;
                      bool drawAsNegative = false; std::optional<int> onlyOneAxis;
                      std::optional<float> referenceValue; std::optional<Tolerance> tolerance; };
class LengthTask : public BasicClickableRectUiRenderTask {
public:
    MRVIEWER_API LengthTask( const UiRenderParams&, const AffineXf3f&,
                             Color, const LengthParams& );
    MRVIEWER_API void renderPass() override;
    MRVIEWER_API void onClick() override;
};
```

**Header:** `MRViewer/MRRenderMeasurementObjects.h`

Thin wrappers that bind the tasks above to `VisualObject` subclasses (`PointMeasurementObject`, `DistanceMeasurementObject`, `RadiusMeasurementObject`, `AngleMeasurementObject`):

```cpp
class RenderPointObject    : public RenderDimensionObject {
    MRVIEWER_API RenderPointObject( const VisualObject& );
    MRVIEWER_API void renderUi( const UiRenderParams& ) override; };

class RenderDistanceObject : public RenderDimensionObject {
    MRVIEWER_API RenderDistanceObject( const VisualObject& );
    MRVIEWER_API void renderUi( const UiRenderParams& ) override; };

class RenderRadiusObject   : public RenderDimensionObject {
    MRVIEWER_API RenderRadiusObject( const VisualObject& );
    MRVIEWER_API void renderUi( const UiRenderParams& ) override; };

class RenderAngleObject    : public RenderDimensionObject {
    MRVIEWER_API RenderAngleObject( const VisualObject& );
    MRVIEWER_API void renderUi( const UiRenderParams& ) override; };
```

#### `prepareCurve` — template helper for custom curved annotations

```cpp
// Converts a parametric curve into a list of screen points for use with `line()`.
// `stateA`, `stateB` — any types representing the start/end of the curve.
// `stateToPoint`  : (const S&) → ImVec2
// `bisectState`   : (const S& a, const S& b, int depth) → S
// `onInsertPoint` : (ImVec2, const S&) → void  [optional]
// Returns: PreparedCurve{ .a, .b, .midPoints } — pass midPoints to LineParams.
template <typename A, typename B, typename F, typename G, typename H = std::nullptr_t>
[[nodiscard]] PreparedCurve prepareCurve(
    const CurveParams& curveParams,
    std::vector<ImVec2>& pointBuffer,  // reuse between calls; clear after line() draws
    const A& stateA, const B& stateB,
    F&& stateToPoint,
    G&& bisectState,
    H&& onInsertPoint = nullptr
);
```

`CurveParams` controls adaptive subdivision:
```cpp
struct CurveParams
{
    int   maxSubdivisionDepth   = 10;
    int   minSubdivisionDepth   = 1;
    float subdivisionStepPixels = 4;  // not auto-scaled
};
```

---

## 5. MRViewer — Object Name Tags (`RenderNameObject`)

**Header:** `MRViewer/MRRenderNameObject.h`
**Export:** `MRVIEWER_CLASS` / `MRVIEWER_API`

Mix-in `IRenderObject` that draws a clickable name tag attached to a model via a two-segment line. Subclasses override `getObjectNameText` / `getObjectNameExtraText` to customize displayed content.

```cpp
class RenderNameObject : public virtual IRenderObject
{
public:
    RenderNameObject( const VisualObject& object );

    MRVIEWER_API void renderUi( const UiRenderParams& params ) override;

    // Primary (clickable) name label.
    MRVIEWER_API virtual ImGuiMeasurementIndicators::Text
        getObjectNameText( const VisualObject& object, ViewportId viewportId ) const;

    // Secondary label below the name (not clickable; uses standardized background).
    // Prefer for colored text to avoid clashing with the object color.
    MRVIEWER_API virtual ImGuiMeasurementIndicators::Text
        getObjectNameExtraText( const VisualObject& object, ViewportId viewportId ) const;

    // Tag attachment configuration (all in model/world space unless noted):
    Vector3f nameUiPoint;                     // line attachment point
    bool     nameUiPointIsRelativeToBoundingBoxCenter = true;
    Vector3f nameUiLocalOffset;               // model-space push direction
    Vector2f nameUiScreenOffset;              // screen-space push (auto-scaled), Y=down
    std::optional<Vector3f> nameUiRotateToScreenPlaneAroundSphereCenter;
    bool nameUiRotateLocalOffset90Degrees = false;
};
```

---

## 6. MRViewer — Render Implementations

These classes implement `IRenderObject` for the label scene objects. They are not typically constructed directly — the object registers them via `setupRenderObject_()`.

| Class | Header | What it renders |
|---|---|---|
| `RenderLabelObject` | `MRViewer/MRRenderLabelObject.h` | `ObjectLabel` via OpenGL (mesh + source point + leader line + background). Not exported. |
| `RenderImGuiLabelObject` | `MRViewer/MRRenderImGuiLabelObject.h` | `ObjectImGuiLabel` via `UI::NonOverlappingLabelTask`. `MRVIEWER_API` ctor + `renderUi`. |

```cpp
// Low-level OpenGL renderer for ObjectLabel (not exported, internal use):
class RenderLabelObject : public virtual IRenderObject
{
public:
    RenderLabelObject( const VisualObject& visObj );
    ~RenderLabelObject();
    virtual bool render( const ModelRenderParams& params ) override;
    virtual void renderPicker( const ModelBaseRenderParams& params, unsigned geomId ) override;
    virtual size_t heapBytes() const override;
    virtual size_t glBytes() const override;
    virtual void forceBindAll() override;
};

// ImGui-based renderer for ObjectImGuiLabel:
class RenderImGuiLabelObject
    : public RenderObjectCombinator<RenderDefaultUiObject, RenderResetDirtyComponent>
{
public:
    MRVIEWER_API RenderImGuiLabelObject( const VisualObject& object );
    MRVIEWER_API void renderUi( const UiRenderParams& params ) override;
};
```

---

## 7. MRViewer — Font Management

### 7.1 `RibbonFontManager`

**Header:** `MRViewer/MRRibbonFontManager.h`
**Export:** `MRVIEWER_CLASS` / `MRVIEWER_API`

Loads and manages the set of ImGui fonts used throughout the ribbon UI. Provides static accessors so code outside `RibbonMenu` can obtain fonts without a dynamic cast.

```cpp
class RibbonFontManager
{
public:
    enum class FontType
    {
        Default, Small, Middle, SemiBold, Icons,
        Big, BigSemiBold, Headline, Monospace,
        Count
    };

    enum class FontFile
    {
        Regular, RegularSC,  // RegularSC = Regular + Simple Chinese glyphs
        SemiBold, Monospace, Icons,
        Count
    };

    using FontFilePaths = std::array<std::filesystem::path, size_t( FontFile::Count )>;

    MRVIEWER_API RibbonFontManager();

    // Load all fonts into ImGui atlas using the given character ranges.
    MRVIEWER_API void loadAllFonts( ImWchar* charRanges );

    // Instance accessors:
    MRVIEWER_API ImFont* getFontByType( FontType type ) const;
    MRVIEWER_API static float getFontSizeByType( FontType type );
    MRVIEWER_API std::filesystem::path getMenuFontPath() const;
    const FontFilePaths& getAllFontPaths() const;
    MRVIEWER_API void setNewFontPaths( const FontFilePaths& paths ); // triggers reload

    // Static accessors (avoid dynamic cast to RibbonMenu):
    MRVIEWER_API static ImFont*      getFontByTypeStatic( FontType type );
    MRVIEWER_API static FontAndSize  getFontAndSizeByTypeStatic( FontType type );
    MRVIEWER_API static void         initFontManagerInstance( RibbonFontManager* );
};
```

---

### 7.2 `RibbonFontHolder`

**Header:** `MRViewer/MRRibbonFontHolder.h`
**Export:** `MRVIEWER_CLASS` / `MRVIEWER_API`

RAII wrapper around `ImGui::PushFont` / `ImGui::PopFont` using `RibbonFontManager` font types.

```cpp
class RibbonFontHolder
{
public:
    // Push the requested font immediately.
    MRVIEWER_API RibbonFontHolder( const RibbonFontManager::FontType& fontType );
    // Push and scale.
    MRVIEWER_API RibbonFontHolder( const RibbonFontManager::FontType& fontType,
                                   float scale );
    // Conditionally push (pushOnCreate=false → must call pushFont() manually).
    MRVIEWER_API RibbonFontHolder( const RibbonFontManager::FontType& fontType,
                                   float scale, bool pushOnCreate );
    MRVIEWER_API ~RibbonFontHolder();

    MRVIEWER_API void pushFont();
    MRVIEWER_API void popFont();
    bool isPushed();
};
```

---

### 7.3 `FontAndSize`

**Header:** `MRViewer/MRViewerFwd.h`

```cpp
using FontAndSize = std::pair<ImFont*, float>;
```

Used as the return type of `RibbonFontManager::getFontAndSizeByTypeStatic()` and as the `defaultFont` field in `ImGuiMeasurementIndicators::Text`.

---

## 8. `MR::UI` Widget Library (`MRUIStyle.h`)

**Header:** `MRViewer/MRUIStyle.h`
**Namespace:** `MR::UI`
**Export:** `MRVIEWER_API`

The primary widget library for MRViewer. All functions draw ImGui-styled controls that display text labels, values, or icons.

### 8.1 Buttons

```cpp
// Gradient button with full customization.
MRVIEWER_API bool buttonEx( const char* label, const ImVec2& size = {},
                             const ButtonCustomizationParams& customParams = {} );

// Gradient button with enabled state + optional hotkey.
MRVIEWER_API bool button( const char* label, bool active,
                           const ImVec2& size = {}, ImGuiKey key = ImGuiKey_None );

// Always-active gradient button.
MRVIEWER_API bool button( const char* label, const ImVec2& size = {},
                           ImGuiKey key = ImGuiKey_None );

// Standard-size button (uniform width).
MRVIEWER_API bool buttonCommonSize( const char* label, const ImVec2& size = {},
                                     ImGuiKey key = ImGuiKey_None );

// Radio-style button: active when value == ownValue; sets value = ownValue on click.
template <typename T>
bool buttonUnique( const char* label, T& value, T ownValue,
                    const ImVec2& size = {}, ImGuiKey key = ImGuiKey_None );

// Icon + text button with customization.
MRVIEWER_API bool buttonIconEx( const std::string& name, const ImVec2& iconSize,
                                 const std::string& text, const ImVec2& buttonSize,
                                 const ButtonIconCustomizationParams& params = {} );

// Always-active icon button.
MRVIEWER_API bool buttonIcon( const std::string& name, const ImVec2& iconSize,
                               const std::string& text, const ImVec2& buttonSize );

// Flat-background icon button.
MRVIEWER_API bool buttonIconFlatBG( const std::string& name, const ImVec2& iconSize,
                                     const std::string& text, const ImVec2& buttonSize );

// Radio-style icon button.
template <typename T>
bool buttonUniqueIcon( const std::string& name, const ImVec2& iconSize,
                        const std::string& text, T& value, T ownValue,
                        const ImVec2& buttonSize );
```

**Supporting structs:** `ButtonCustomizationParams`, `ButtonIconCustomizationParams`

### 8.2 Checkboxes

```cpp
MRVIEWER_API bool toggle( const char* label, bool& value );
MRVIEWER_API bool checkbox( const char* label, bool& value );
MRVIEWER_API bool checkboxOrFixedValue( const char* label, bool& value,
                                         std::optional<bool> valueOverride );
MRVIEWER_API bool checkboxValid( const char* label, bool& value, bool valid );
MRVIEWER_API bool checkboxMixed( const char* label, bool& value, bool mixed );

// Template variants with getter/setter:
template <typename Getter, typename Setter>
bool checkbox( const char* label, Getter get, Setter set );

template <typename Getter, typename Setter>
bool checkboxValid( const char* label, Getter get, Setter set, bool valid );

// Bitflag checkbox:
template <typename T>
bool checkboxFlags( const char* label, T& target, T flags );

// Modifier-key-aware checkbox:
MRVIEWER_API bool checkboxOrModifier( const char* label, bool& value,
                                       int modifiers, ... );
```

**Supporting types:** `CheckboxOrModifierState`

### 8.3 Radio Buttons

```cpp
template <typename T>
bool radioButton( const char* label, T& value, T valButton );

template <typename T>
bool radioButtonOrFixedValue( const char* label, T& value, T valButton,
                               std::optional<T> valueOverride );

template <typename T>
bool radioButtonOrModifier( const char* label, T& value, T valButton,
                             int modifiers, ... );
```

**Supporting types:** `RadioButtonOrModifierState`

### 8.4 Text Input

```cpp
MRVIEWER_API bool inputText( const char* label, std::string& str,
                              ImGuiInputTextFlags flags = 0,
                              ImGuiInputTextCallback callback = nullptr,
                              void* user_data = nullptr );

MRVIEWER_API bool inputTextIntoArray( const char* label, char* array, size_t size,
                                       ImGuiInputTextFlags flags = 0,
                                       ImGuiInputTextCallback callback = nullptr,
                                       void* user_data = nullptr );

MRVIEWER_API bool inputTextMultiline( const char* label, std::string& str,
                                       const ImVec2& size = {},
                                       ImGuiInputTextFlags flags = 0,
                                       ImGuiInputTextCallback callback = nullptr,
                                       void* user_data = nullptr );

MRVIEWER_API bool inputTextIntoArrayMultiline( const char* label, char* buf,
                                                size_t buf_size, const ImVec2& size = {},
                                                ImGuiInputTextFlags flags = 0,
                                                ImGuiInputTextCallback callback = nullptr,
                                                void* user_data = nullptr );

// Multiline with horizontal scrollbar support:
MRVIEWER_API bool inputTextMultilineFullyScrollable( CachedTextSize& cache,
    const char* label, std::string& str, const ImVec2& size = {},
    ImGuiInputTextFlags flags = 0, ImGuiInputTextCallback callback = nullptr,
    void* user_data = nullptr );

MRVIEWER_API bool inputTextIntoArrayMultilineFullyScrollable( CachedTextSize& cache,
    const char* label, char* buf, size_t buf_size, const ImVec2& size = {},
    ImGuiInputTextFlags flags = 0, ImGuiInputTextCallback callback = nullptr,
    void* user_data = nullptr );

// Centered text input:
MRVIEWER_API bool inputTextCentered( const char* label, std::string& str, float width,
                                      ImGuiInputTextFlags flags = 0,
                                      ImGuiInputTextCallback callback = nullptr,
                                      void* user_data = nullptr );

// Read-only centered display:
MRVIEWER_API void inputTextCenteredReadOnly( const char* label, const std::string& str,
                                              float width, const Color& textColor = {},
                                              const Color& labelColor = {} );
```

**Supporting types:** `CachedTextSize`

### 8.5 Sliders, Drags, and Numeric Inputs (Unit-Aware Templates)

```cpp
// Unit-converting slider:
template <UnitEnum E>
bool slider( const char* label, auto& v, auto vMin, auto vMax,
             const UnitToStringParams<E>& unitParams = {}, ImGuiSliderFlags flags = 0 );

// Drag widget with +/- buttons:
template <UnitEnum E>
bool drag( const char* label, auto& v, auto vSpeed, auto vMin, auto vMax,
           const UnitToStringParams<E>& unitParams = {}, ImGuiSliderFlags flags = 0,
           auto step = {}, auto stepFast = {} );

// Click-to-edit input:
template <UnitEnum E>
bool input( const char* label, auto& v, auto vMin, auto vMax,
            const UnitToStringParams<E>& unitParams = {}, ImGuiInputTextFlags flags = 0 );

// Read-only value display:
template <UnitEnum E>
void readOnlyValue( const char* label, auto v, const Color& textColor = {},
                     const UnitToStringParams<E>& unitParams = {},
                     const Color& labelColor = {} );

// Symmetric/asymmetric +/- drag:
template <UnitEnum E>
bool dragPlusMinus( const char* label, auto& plus, auto& minus, auto speed, ... );

// Symmetric/asymmetric +/- input:
template <UnitEnum E>
bool inputPlusMinus( const char* label, auto& plus, auto& minus, ... );

// Generic +/- wrapper:
template <UnitEnum E>
bool plusMinusGeneric( const char* label, auto& plus, auto& minus,
                       const UnitToStringParams<E>& unitParams, auto&& func );
```

### 8.6 Combos

```cpp
MRVIEWER_API bool combo( const char* label, int& v,
                          const std::vector<std::string>& options,
                          bool showPreview = true,
                          const std::vector<std::string>& tooltips = {},
                          const std::string& defaultText = {} );

MRVIEWER_API bool beginCombo( const char* label, const std::string& text,
                               bool showPreview = true );
MRVIEWER_API void endCombo( bool showPreview = true );
```

### 8.7 Color Edit

```cpp
MRVIEWER_API bool colorEdit4( const char* label, Vector4f& color,
                               ImGuiColorEditFlags flags = 0 );
MRVIEWER_API bool colorEdit4( const char* label, Color& color,
                               ImGuiColorEditFlags flags = 0 );
```

### 8.8 Separators

```cpp
// Full-featured separator with icon, label, suffix, and frame color:
MRVIEWER_API void separator( const SeparatorParams& params );

// Simple separator with optional red/green issue count:
MRVIEWER_API void separator( const std::string& text, int issueCount = -1 );

// Colored separator:
MRVIEWER_API void separator( const std::string& text, const Color& color,
                              int issueCount = -1 );

// Separator with ImGuiImage icon:
MRVIEWER_API void separator( const ImGuiImage& icon, const std::string& text,
                              float iconSize );

// Separator with icon name:
MRVIEWER_API void separator( const std::string& iconName, const std::string& text,
                              float iconSize );
```

**Supporting types:** `SeparatorParams`

### 8.9 Text Display

```cpp
// Semi-transparent (alpha=0.5) text:
MRVIEWER_API void transparentText( const char* fmt, ... );
MRVIEWER_API void transparentTextWrapped( const char* fmt, ... );

// Styled text frame with notification indicator:
MRVIEWER_API void notificationFrame( NotificationType type, const std::string& str );

// Tooltip on hover:
MRVIEWER_API void setTooltipIfHovered( const std::string& text );
```

### 8.10 Text Alignment

```cpp
MRVIEWER_API void alignTextToFramePadding( float padding );
MRVIEWER_API void alignTextToControl( float controlHeight );
MRVIEWER_API void alignTextToRadioButton();
MRVIEWER_API void alignTextToCheckBox();
MRVIEWER_API void alignTextToButton();
```

### 8.11 Progress Bar

```cpp
MRVIEWER_API void progressBar( float fraction, const ImVec2& size = {} );
```

### 8.12 Tabs

```cpp
MRVIEWER_API bool beginTabBar( const char* str_id, ImGuiTabBarFlags flags = 0 );
MRVIEWER_API void endTabBar();
MRVIEWER_API bool beginTabItem( const char* label, bool* p_open = nullptr,
                                 ImGuiTabItemFlags flags = 0 );
MRVIEWER_API void endTabItem();
```

### 8.13 Plot Axes

```cpp
MRVIEWER_API void drawPoltHorizontalAxis( const PlotAxis& plotAxis );
MRVIEWER_API void drawPoltVerticalAxis( const PlotAxis& plotAxis );
```

`PlotAxis` struct contains `labelFormatParams`, `textDashIndicesStep`, and other axis configuration.

### 8.14 Hints

```cpp
// Mouse button icon + text hint:
MRVIEWER_API void mouseControlHint( int btn, const std::string& hint );

// Returns icon character + color for a notification type:
MRVIEWER_API std::pair<const char*, ImU32> notificationChar( NotificationType type );
```

### 8.15 Miscellaneous

```cpp
// Modal to save named custom configs:
MRVIEWER_API void saveCustomConfigModal( const CustomConfigModalSettings& settings );

// Background highlight:
MRVIEWER_API void highlightWindowArea( const ImVec2& min, const ImVec2& max );

// Current UI scale factor:
MRVIEWER_API float scale();
```

---

## 9. ImGui Namespace Extensions (`ImGuiHelpers.h`)

**Header:** `MRViewer/ImGuiHelpers.h`
**Namespace:** `ImGui`
**Export:** `MRVIEWER_API`

Extensions to the `ImGui` namespace providing validated widgets, link text, plugin windows, histograms, and more.

### 9.1 Validated Drag/Input

```cpp
MRVIEWER_API bool DragFloatValid( const char* label, float* value, float speed = 1.f,
                                   float min = 0.f, float max = 0.f,
                                   const char* format = "%.3f",
                                   ImGuiSliderFlags flags = 0 );
MRVIEWER_API bool DragFloatValidLineWidth( const char* label, float* value );
MRVIEWER_API MultiDragRes DragFloatValid2( const char* label, float v[2], ... );
MRVIEWER_API MultiDragRes DragFloatValid3( const char* label, float v[3], ... );
MRVIEWER_API bool DragIntValid( const char* label, int* value, float speed = 1.f,
                                 int min = 0, int max = 0, const char* format = "%d" );
MRVIEWER_API MultiDragRes DragIntValid3( const char* label, int v[3], ... );
MRVIEWER_API bool InputIntValid( const char* label, int* value, int min, int max,
                                  int step = 1, int step_fast = 100,
                                  ImGuiInputTextFlags flags = 0 );
MRVIEWER_API bool InputIntBitSet( const char* label, int* v, const BitSet& bs,
                                   int step = 1, int step_fast = 100,
                                   ImGuiInputTextFlags flags = 0 );
MRVIEWER_API bool DragInputInt( const char* label, int* value, float speed = 1.f,
                                 int min = 0, int max = 0, const char* format = "%d",
                                 ImGuiSliderFlags flags = 0 );
```

**Supporting types:** `MultiDragRes`

### 9.2 Combos/Lists

```cpp
MRVIEWER_API bool Combo( const char* label, int* idx,
                          const std::vector<std::string>& options );
MRVIEWER_API bool Combo( const char* label, int* idx,
                          const char* (*getter)(void*, int), int items_count );
MRVIEWER_API bool ListBox( const char* label, int* idx,
                            const std::vector<std::string>& options );
```

### 9.3 Text Input

```cpp
MRVIEWER_API bool InputText( const char* label, std::string& str,
                              ImGuiInputTextFlags flags = 0,
                              ImGuiInputTextCallback callback = nullptr,
                              void* user_data = nullptr );
```

### 9.4 Link

```cpp
// Clickable blue text link:
MRVIEWER_API bool Link( const char* label, const ImVec4& color = {} );
```

### 9.5 Windows

```cpp
MRVIEWER_API bool BeginStatePlugin( const char* label, bool* open, float width );
MRVIEWER_API bool BeginCustomStatePlugin( const char* label, bool* open,
                                           const CustomStatePluginWindowParameters& params );
MRVIEWER_API void EndCustomStatePlugin();
MRVIEWER_API bool BeginModalNoAnimation( const char* label, bool* open = nullptr,
                                          ImGuiWindowFlags flags = 0 );
MRVIEWER_API bool BeginSavedWindowPos( const char* name, bool* open,
                                        const SavedWindowPosParams& params );
MRVIEWER_API void LoadSavedWindowPos( const char* label, ... );
MRVIEWER_API void SaveWindowPosition( const char* label, ... );
MRVIEWER_API float GetDownPosition( float width );
MRVIEWER_API float GetTitleBarHeght();
```

**Supporting types:** `CustomStatePluginWindowParameters`, `SavedWindowPosParams`

### 9.6 Modal Helpers

```cpp
MRVIEWER_API void ModalBigTitle( const char* title );
MRVIEWER_API bool ModalExitButton();
```

### 9.7 Histogram

```cpp
MRVIEWER_API void PlotCustomHistogram( const char* str_id,
    float (*values_getter)(void*, int), const char* (*tooltip)(void*, int),
    void (*on_click)(void*, int), ... );
```

With grid lines and labels support via `HistogramGridLine`.

### 9.8 Widgets

```cpp
// Palette editor with labels:
MRVIEWER_API PaletteChanges Palette( const char* label, MR::Palette& palette,
    const std::string& presetName, float width, bool fixZero = false,
    float speed = 1.f, float min = 0.f, float max = 0.f );

// Plane widget with text controls:
MRVIEWER_API void Plane( PlaneWidget& planeWidget, ImGuiSliderFlags flags = 0 );

// Direction editor:
MRVIEWER_API void Direction( DirectionWidget& dirWidget, bool editDragging = false,
                              const std::string& historyName = {} );

// Y-flipped image (2 overloads):
MRVIEWER_API void Image( const ImGuiImage& image, const ImVec2& size,
                          const ImVec4& multColor = {} );

// Animated spinner:
MRVIEWER_API void Spinner( float radius );
```

**Supporting types:** `PaletteChanges`

---

## 10. Notifications (`MRRibbonNotification.h`)

**Header:** `MRViewer/MRRibbonNotification.h`
**Export:** `MRVIEWER_API`

Toast-style notifications displayed in the viewer.

```cpp
struct RibbonNotification
{
    std::string buttonName;  // optional action button text
    std::string header;      // notification title
    std::string text;        // notification body
    NotificationType type;   // Error, Warning, Info, etc.
    float lifeTimeSec;       // auto-dismiss duration
    // ...
};

class RibbonNotifier
{
public:
    MRVIEWER_API void pushNotification( const RibbonNotification& notification );
    MRVIEWER_API void draw( const Box2i& limitFramebuffer );
};
```

---

## 11. Modal Dialogs (`MRModalDialog.h`, `MRShowModal.h`)

**Header:** `MRViewer/MRModalDialog.h`, `MRViewer/MRShowModal.h`
**Export:** `MRVIEWER_API`

Configurable modal popup dialogs.

```cpp
struct ModalDialogSettings
{
    std::string headline;
    std::string text;
    bool closeButton;
    bool* dontShowAgain;
    // ...
};

class ModalDialog
{
public:
    MRVIEWER_API ModalDialog( std::string label, ModalDialogSettings settings );
    MRVIEWER_API bool beginPopup();
    MRVIEWER_API void endPopup();
    MRVIEWER_API static float windowWidth();
};

// Show a modal with a notification type:
MRVIEWER_API void showModal( const std::string& error, NotificationType type );

// Convenience: show an error modal:
inline void showError( const std::string& error ) { showModal( error, NotificationType::Error ); }
```

---

## 12. Save Changes Popup (`MRUISaveChangesPopup.h`)

**Header:** `MRViewer/MRUISaveChangesPopup.h`
**Export:** `MRVIEWER_API`

"Save changes before closing?" dialog with configurable labels and tooltips.

```cpp
struct SaveChangesPopupSettings
{
    std::string shortCloseText;
    std::string dontSaveText;
    std::string saveTooltip;
    std::string dontSaveTooltip;
    std::string cancelTooltip;
    std::string header;
    // ...
};

MRVIEWER_API void saveChangesPopup( const char* str_id,
                                     const SaveChangesPopupSettings& settings );
```

---

## 13. Progress Bar (`MRProgressBar.h`)

**Header:** `MRViewer/MRProgressBar.h`
**Namespace:** `MR::ProgressBar`
**Export:** `MRVIEWER_API`

Global progress bar for long-running operations. Displays a task name and progress fraction.

```cpp
namespace MR::ProgressBar {

// Start a named task with progress callback:
MRVIEWER_API void order( const std::string& name, std::function<bool()> task,
                          int taskCount = 1 );
MRVIEWER_API void orderWithMainThreadPostProcessing( const std::string& name,
    std::function<bool()> task, int taskCount = 1 );
MRVIEWER_API void orderWithManualFinish( const std::string& name,
    std::function<bool()> task, int taskCount = 1 );

// Advance to the next task:
MRVIEWER_API void nextTask();
MRVIEWER_API void nextTask( const std::string& s );

// Task name control:
MRVIEWER_API void forceSetTaskName( const std::string& taskName );
MRVIEWER_API void resetTaskName();
MRVIEWER_API const std::string& getLastOperationTitle();

// Progress value control:
MRVIEWER_API void setProgress( float p );
MRVIEWER_API bool callBackSetProgress( float p );
MRVIEWER_API bool simpleCallBackSetProgress( float p );

} // namespace MR::ProgressBar
```

---

## 14. Splash Window (`MRSplashWindow.h`)

**Header:** `MRViewer/MRSplashWindow.h`
**Export:** `MRVIEWER_API`

Startup splash screen displaying application name and version text.

```cpp
class SplashWindow
{
public:
    MRVIEWER_API SplashWindow( std::string name );
    MRVIEWER_API void start();
    MRVIEWER_API void stop();
};

class DefaultSplashWindow : public SplashWindow
{
public:
    MRVIEWER_API DefaultSplashWindow(); // shows version string
};
```

---

## 15. Palette Labels (`MRPalette.h`)

**Header:** `MRViewer/MRPalette.h`
**Export:** `MRVIEWER_API`

Color palette widget with text labels at value positions.

```cpp
class Palette
{
public:
    struct Label
    {
        float       value;
        std::string text;
        bool        isZero;
    };

    // Draw the palette with labels:
    MRVIEWER_API void draw( const std::string& windowName, const ImVec2& pose,
                             const ImVec2& size, bool onlyTopHalf );
    MRVIEWER_API void draw( ImDrawList* drawList, float scaling, const ImVec2& pos,
                             const ImVec2& size, const Color& labelBgColor,
                             bool onlyTopHalf ) const;
    MRVIEWER_API void draw( ImDrawList* drawList, float scaling, const ImVec2& pos,
                             const ImVec2& size, bool onlyTopHalf ) const;

    MRVIEWER_API void setCustomLabels( const std::vector<Label>& labels );
    MRVIEWER_API void setLabelsVisible( bool visible );
    MRVIEWER_API std::string getStringValue( float value ) const;
    MRVIEWER_API std::vector<Label> createUniformLabels() const;
};
```

---

## 16. Internationalization (`MRI18n.h`)

**Header:** `MRViewer/MRI18n.h`
**Namespace:** `MR::Locale`
**Export:** `MRVIEWER_API`

Translation functions for UI text. All displayed strings should pass through these for i18n support.

```cpp
namespace MR::Locale {

// Single-form translations:
MRVIEWER_API const char* translate( const char* msg, int domainId = 0 );
MRVIEWER_API const char* translate( const char* context, const char* msg,
                                     int domainId = 0 );

// Plural-form translations:
MRVIEWER_API const char* translate( const char* single, const char* plural,
                                     unsigned long n, int domainId = 0 );
MRVIEWER_API const char* translate( const char* context, const char* single,
                                     const char* plural, unsigned long n,
                                     int domainId = 0 );

} // namespace MR::Locale

// Convenience macros:
#define _tr(...)    MR::Locale::translate(__VA_ARGS__)
#define f_tr(...)   /* formatted translation wrapper */
```

---

## 17. Clipboard (`MRClipboard.h`)

**Header:** `MRViewer/MRClipboard.h`
**Export:** `MRVIEWER_API`

System clipboard text access.

```cpp
MRVIEWER_API Expected<std::string> GetClipboardText();
MRVIEWER_API Expected<void>        SetClipboardText( const std::string& text );
```

---

## 18. Viewport Text (`ImGuiMenu::draw_text`)

**Header:** `MRViewer/ImGuiMenu.h`
**Export:** `MRVIEWER_API`

Draws text at a 3D world position projected into a viewport.

```cpp
void ImGuiMenu::draw_text( const Viewport& viewport, const Vector3f& pos,
    const Vector3f& normal, const std::string& text, const Color& color,
    bool clipByViewport );
```

---

## 19. Ribbon Button Drawer (`MRRibbonButtonDrawer.h`)

**Header:** `MRViewer/MRRibbonButtonDrawer.h`
**Export:** `MRVIEWER_API`

Draws ribbon toolbar buttons with icons and text labels. `DrawButtonParams::SizeType` controls whether text is displayed.

```cpp
class RibbonButtonDrawer
{
public:
    MRVIEWER_API bool GradientCheckboxItem( const MenuItemInfo& item,
                                             bool* value ) const;
    MRVIEWER_API static bool CustomCollapsingHeader( const char* label,
        ImGuiTreeNodeFlags flags = 0, int issueCount = -1 );

    MRVIEWER_API void drawButtonItem( const MenuItemInfo& item,
                                       const DrawButtonParams& params ) const;
    MRVIEWER_API void drawCustomButtonItem( const MenuItemInfo& item,
        const CustomButtonParameters& customParam,
        const DrawButtonParams& params ) const;
    MRVIEWER_API void drawButtonIcon( const MenuItemInfo& item,
                                       const DrawButtonParams& params ) const;
    MRVIEWER_API bool drawTabArrowButton( const char* icon, const ImVec2& size,
                                           float iconSize );
};

// Controls text display mode:
enum class SizeType { Big, SmallText, Small };
// Big = icon + text below, SmallText = icon + text beside, Small = icon only.
```

---

## 20. Feature Object Name Text (`MRRenderFeatureObjects.h`)

**Header:** `MRViewer/MRRenderFeatureObjects.h`
**Export:** `MRVIEWER_API`

Feature objects override `getObjectNameText()` to display computed parameters as their name tag.

```cpp
// Point coordinates as name text:
class RenderPointFeatureObject : public RenderNameObject {
    MRVIEWER_API ImGuiMeasurementIndicators::Text
        getObjectNameText( const VisualObject&, ViewportId ) const override;
};

// Line parameters as name text:
class RenderLineFeatureObject : public RenderNameObject {
    MRVIEWER_API ImGuiMeasurementIndicators::Text
        getObjectNameText( const VisualObject&, ViewportId ) const override;
};

// Plane equation as name text:
class RenderPlaneFeatureObject : public RenderNameObject {
    MRVIEWER_API ImGuiMeasurementIndicators::Text
        getObjectNameText( const VisualObject&, ViewportId ) const override;
};
```

Feature objects with `renderUi()` that draw measurement text:
- `RenderCircleFeatureObject` — center, radius, normal
- `RenderSphereFeatureObject` — center, radius
- `RenderCylinderFeatureObject` — axis, radius, length
- `RenderConeFeatureObject` — apex, axis, angle

---

## 21. UI Test Engine (`MRUITestEngine.h`)

**Header:** `MRViewer/MRUITestEngine.h`
**Namespace:** `MR::UI::TestEngine`
**Export:** `MRVIEWER_API`

Programmatic UI interaction for automated testing. Simulates widget events by name.

```cpp
namespace MR::UI::TestEngine {

// Simulate a button click by name:
MRVIEWER_API void createButton( const std::string& name );

// Simulate a value change:
template <typename T>
void createValue( const std::string& name, T value, T min = {}, T max = {} );

// String variant:
MRVIEWER_API void createValue( const std::string& name,
                                const std::string& string_value, ... );

// Group entries in a tree:
MRVIEWER_API void pushTree( const std::string& name );
MRVIEWER_API void popTree();

} // namespace MR::UI::TestEngine
```

---

## 22. Quality Control (`MRUIQualityControl.h`)

**Header:** `MRViewer/MRUIQualityControl.h`
**Export:** `MRVIEWER_API`

Tolerance input for comparable/measurable objects.

```cpp
MRVIEWER_API bool inputTolerance( const char* label, const VisualObject& object,
                                   int index );
```
