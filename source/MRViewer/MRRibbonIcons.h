#pragma once
#include "MRMesh/MRFlagOperators.h"
#include "MRMesh/MRphmap.h"
#include "MRMesh/MRMeshTexture.h"
#include "MRViewerFwd.h"
#include <array>
#include <filesystem>

namespace MR
{

// this class holds icons for ribbon items
class MRVIEWER_CLASS RibbonIcons
{
public:
    enum class ColorType
    {
        Colored,
        White,
    };
    enum class IconType
    {
        RibbonItemIcon,   // have four sizes
        ObjectTypeIcon,   // have two sizes
        IndependentIcons, // have two sizes
        Logos,            // have two sizes, loaded lazily on first request
        Count,
    };
    // this should be called once on start of program (called in RibbonMenu::init);
    // if resource/icons*.zip exist (one archive per library, made by the build, entries like "icons/X1/name.png"), loads all icons from them,
    // otherwise loads all icon types from `resource/<type>` folders except Logos, which are loaded on first findByName request;
    // an icon is a .png image; a ribbon item icon may also be an .svg drawing made for the size of its folder: X0_5 - 16 pixels, X0_75 - 24, X1 - 32, X3 - 96
    MRVIEWER_API static void load();
    // this should be called once before program stops (called in RibbonMenu::shutdown)
    MRVIEWER_API static void free();
    // finds icon with best fitting size, if there is no returns nullptr:
    // a PNG from 100% to 105% of the width, else the SVG drawing of the nearest design size rasterized at the width on first request,
    // else the smallest PNG bigger than 95% of the width or the biggest one
    MRVIEWER_API static const ImGuiImage* findByName( const std::string& name, float width, 
                                                      ColorType colorType, IconType iconType );
private:
    RibbonIcons();
    ~RibbonIcons() = default;

    static RibbonIcons& instance_();

    struct Icons
    {
        std::unique_ptr<ImGuiImage> colored;
        std::unique_ptr<ImGuiImage> white;
    };

    enum class Sizes
    {
        X0_5,
        X0_75,
        X1,
        X3,
        Count,
    };

    using SizedIcons = std::array<Icons, size_t( Sizes::Count )>;

    // PNG images and SVG drawings of one icon by the size they are made for, and the rasters of the drawings by width in pixels,
    // which are kept until free(), so each new UI scale adds a few
    struct IconSet
    {
        SizedIcons png;
        std::array<std::vector<char>, size_t( Sizes::Count )> svg;
        HashMap<int, Icons> svgRasters;
    };

    static const char* sizeSubFolder_( Sizes sz );

    const ImGuiImage* findRequiredSize_( const SizedIcons& icons, float width, ColorType colorType, IconType iconType ) const;
    // rasterizes the SVG drawing of the icon fitting the width on first request; returns nullptr if the icon has no drawings or it failed
    const ImGuiImage* findSvg_( IconSet& icons, const std::string& name, int px, ColorType colorType, IconType iconType );

    void load_( IconType type );
    // loads all icon types from resource/icons*.zip (one archive per library, made by the build); returns false if there are no such files
    bool loadZips_();

    struct IconTypeData;
    // colored and white textures of one icon, each empty if the icon type does not have it
    struct Textures
    {
        MeshTexture colored, white;
    };
    static Textures makeTextures_( const IconTypeData& data, int sz, Image&& image );
    static Icons makeIcons_( Textures&& textures );

    struct IconTypeData
    {
        enum class AvailableColor
        {
            White = 1 << 0,
            Colored = 1 << 1,
        };
        MR_MAKE_FLAG_OPERATORS_IN_CLASS( AvailableColor )

        // folder of these icons in `<resources directory>/resource`
        std::string folder;
        // first - min size, second - max size
        std::pair<Sizes, Sizes> minMaxSizes;
        AvailableColor availableColor = AvailableColor::White;
        HashMap<std::string, IconSet> map;
        bool loaded = false;
    };

    std::array<IconTypeData, size_t( IconType::Count )> data_;
    bool zipTried_ = false;
};

}