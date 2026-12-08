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
    // otherwise loads all icon types from `resource/<type>` folders except Logos, which are loaded on first findByName request
    MRVIEWER_API static void load();
    // this should be called once before program stops (called in RibbonMenu::shutdown)
    MRVIEWER_API static void free();
    // finds icon with best fitting size, if there is no returns nullptr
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

    static const char* sizeSubFolder_( Sizes sz );

    const ImGuiImage* findRequiredSize_( const SizedIcons& icons, float width, ColorType colorType, IconType iconType ) const;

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
    static void addIcon_( IconTypeData& data, int sz, const std::string& name, Textures&& textures );

    struct IconTypeData
    {
        enum class AvailableColor
        {
            White = 1 << 0,
            Colored = 1 << 1,
        };
        MR_MAKE_FLAG_OPERATORS_IN_CLASS( AvailableColor )

        // folder of these icons in <resources directory>/resource
        const char* folder = nullptr;
        // first - min size, second - max size
        std::pair<Sizes, Sizes> minMaxSizes;
        AvailableColor availableColor = AvailableColor::White;
        HashMap<std::string, SizedIcons> map;
        bool loaded = false;
    };

    std::array<IconTypeData, size_t( IconType::Count )> data_;
    bool zipTried_ = false;
};

}