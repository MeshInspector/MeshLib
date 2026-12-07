#include "MRRibbonSchema.h"
#include "MRI18n.h"
#include "MRLambdaRibbonItem.h"
#include "MRImGui.h"
#include "MRLocale.h"
#include "MRRibbonMenu.h"
#include "MRShortcutManager.h"
#include "MRViewer.h"
#include "MRSceneCache.h"
#include "MRStatePlugin.h"
#include "MRUIStyle.h"
#include "MRMesh/MRSystemPath.h"
#include "MRMesh/MRStringConvert.h"
#include "MRMesh/MRSerializer.h"
#include "MRMesh/MRDirectory.h"
#include "MRMesh/MRString.h"
#include "MRMesh/MRTimer.h"
#include "MRPch/MRSpdlog.h"
#include "MRPch/MRJson.h"
#include "imgui_internal.h"
#include <algorithm>
#include <cassert>

namespace MR
{

void RibbonSchema::eliminateEmptyGroups()
{
    // eliminate empty groups
    for ( auto it = groupsMap.begin(); it != groupsMap.end(); )
    {
        if ( it->second.empty() )
        {
            spdlog::info( "Empty group {} eliminated", it->first );
            groupsPriority.erase( it->first );
            it = groupsMap.erase( it );
        }
        else
            ++it;
    }

    // eliminate references on not-existing groups
    for ( auto & [tabName, groups] : tabsMap )
    {
        std::erase_if( groups, [this, &tabName = tabName]( const std::string & groupName ) { return !groupsMap.contains( tabName + groupName ); } );
    }
}

void RibbonSchema::sortTabsByPriority()
{
    std::stable_sort( tabsOrder.begin(), tabsOrder.end(), [] ( const auto& a, const auto& b )
    {
        return a.priority < b.priority;
    } );
    for ( auto& [tabName, groups] : tabsMap )
    {
        auto priority = [this, &tabName = tabName] ( const std::string& group )
        {
            auto it = groupsPriority.find( tabName + group );
            return it == groupsPriority.end() ? 0 : it->second;
        };
        std::stable_sort( groups.begin(), groups.end(), [&] ( const std::string& a, const std::string& b ) { return priority( a ) < priority( b ); } );
    }
}

void RibbonSchema::updateCaptions()
{
    for ( const auto& [name, item] : items )
    {
        auto statePlugin = std::dynamic_pointer_cast< StateBasePlugin >( item.item );
        if ( !statePlugin )
            continue;
        statePlugin->setUIName( Locale::translate( item.getCaption().c_str(), item.localeDomainId ) );
    }
}

RibbonSchema& RibbonSchemaHolder::schema()
{
    static RibbonSchema schemaInst;
    return schemaInst;
}

bool RibbonSchemaHolder::addItem( const std::shared_ptr<RibbonMenuItem>& item, std::function<std::shared_ptr<RibbonMenuItem>()> factory )
{
    auto& staticMap = schema().items;
    if ( !item )
        return false;

    auto [it, inserted] = staticMap.insert( { item->name(), MenuItemInfo{ item, std::move( factory ) } } );
    if ( !inserted )
    {
        spdlog::warn( "Attempt to register again ribbon item {}", item->name() );
        return false;
    }

#ifndef NDEBUG
    spdlog::info( "Register ribbon item {}", item->name() );
#endif
    return true;
}

bool RibbonSchemaHolder::delItem( const std::shared_ptr<RibbonMenuItem>& item )
{
    auto& staticMap = schema().items;
    if ( !item )
        return false;

    const auto it = staticMap.find( item->name() );
    if ( it == staticMap.end() || it->second.item != item )
    {
        spdlog::warn( "Attempt to unregister missing ribbon item {}", item->name() );
        return false;
    }

    staticMap.erase( it );
#ifndef NDEBUG
    spdlog::info( "Unregister ribbon item {}, use count={}", item->name(), item.use_count() );
#endif
    return true;
}

namespace
{

// case-folded UTF-32 representation of a string, for case-insensitive search
struct FoldedSearchString
{
    std::u32string full;               // the whole string, for substring search
    std::vector<std::u32string> words; // split by spaces, for word-by-word fuzzy matching
};

// converts a UTF-8 string to case-folded UTF-32 codepoints (self-contained, identical on every platform)
std::u32string foldToUtf32( const std::string& str )
{
    auto res = utf8ToUtf32( str );
    for ( auto& cp : res )
        cp = caseFold( cp );
    return res;
}

FoldedSearchString foldForSearch( const std::string& str )
{
    FoldedSearchString res;
    res.full = foldToUtf32( str );
    // spaces are ASCII and unaffected by folding, so word boundaries are the same before or after
    auto words = split( str, " " );
    std::erase_if( words, [] ( const auto& word ) { return word.empty(); } );
    for ( const auto& word : words )
        res.words.push_back( foldToUtf32( word ) );
    return res;
}

// folds the translated form of a string (what the user sees on the screen) for search
FoldedSearchString foldField( const std::string& source, LocaleDomainId domainId )
{
    if ( source.empty() ) // do not translate empty strings: gettext returns the catalog header for them
        return {};
    return foldForSearch( Locale::translate( source, domainId ) );
}

} // anonymous namespace

std::vector<RibbonSchemaHolder::SearchResult> RibbonSchemaHolder::search( const std::string& searchStr, const SearchParams& params )
{
    std::vector<std::pair<SearchResult, SearchResultWeight>> rawResult;

    if ( searchStr.empty() )
        return {};
    const auto foldedSearch = foldForSearch( searchStr );
    if ( foldedSearch.full.empty() ) // e.g. invalid UTF-8 input, an empty needle would match everything
        return {};
    const auto& words = foldedSearch.words;
    auto calcWeight = [&words] ( const std::vector<std::u32string>& sourceWords )->Vector2f
    {
        if ( sourceWords.empty() )
            return { 1.0f, 1.f };

        const int sourceWordsSize = int( sourceWords.size() );
        //std::vector<int> errorArr( words.size() * sourceWordsSize, -1 );
        std::vector<bool> busyWord( sourceWordsSize, false );
        int sumError = 0;
        int searchCharCount = 0;
        int posWeight = sourceWordsSize;
        for ( int i = 0; i < words.size(); ++i )
        {
            searchCharCount += int( words[i].size() );
            int minError = int( words[i].size() );
            int minErrorIndex = -1;
            for ( int j = 0; j < sourceWordsSize; ++j )
            {
                if ( busyWord[j] )
                    continue;
                int cornersInsertions = 0;
                int error = calcDamerauLevenshteinDistance( words[i], sourceWords[j], true, &cornersInsertions ); // both strings are already case-folded
                if ( i == words.size() - 1 )
                    error -= cornersInsertions;
                if ( error < minError )
                {
                    minError = error;
                    minErrorIndex = j;
                }
            }
            if ( minErrorIndex != -1 )
            {
                busyWord[minErrorIndex] = true;
                posWeight += minErrorIndex;
            }
            sumError += minError;
        }
        return { std::clamp( float( sumError ) / searchCharCount, 0.0f, 1.0f ), float( posWeight ) / sourceWordsSize / words.size()};
    };

    const float maxWeight = 0.25f;
    bool exactMatch = false;
    const auto& needle = foldedSearch.full;
    // check item (calc difference from search item) and add item to raw results if difference less than threshold
    auto checkItem = [&] ( const MenuItemInfo& item, int t )
    {
        const auto caption = foldField( item.getCaption(), item.localeDomainId );
        const auto tooltip = foldField( item.tooltip, item.localeDomainId );
        std::pair<SearchResult, SearchResultWeight> itemRes;
        itemRes.first.tabIndex = t;
        itemRes.first.item = &item;
        if ( const auto pos = caption.full.find( needle ); pos != std::u32string::npos )
        {
            if ( !exactMatch )
            {
                rawResult.clear();
                exactMatch = true;
            }
            itemRes.second.captionWeight = 0.f;
            itemRes.second.captionOrderWeight = float( pos ) / caption.full.size();
            rawResult.push_back( itemRes );
            return;
        }
        else if ( exactMatch )
        {
            const auto tooltipPos = tooltip.full.find( needle );
            if ( tooltipPos == std::u32string::npos )
                return;
            itemRes.second.tooltipWeight = 0.f;
            itemRes.second.tooltipOrderWeight = float( tooltipPos ) / tooltip.full.size();
            rawResult.push_back( itemRes );
            return;
        }

        Vector2f weightEP = calcWeight( caption.words );
        itemRes.second.captionWeight = weightEP.x;
        itemRes.second.captionOrderWeight = weightEP.y;
        weightEP = calcWeight( tooltip.words );
        itemRes.second.tooltipWeight = weightEP.x;
        itemRes.second.tooltipOrderWeight = weightEP.y;
        if ( itemRes.second.captionWeight > maxWeight && itemRes.second.tooltipWeight > maxWeight )
            return;
        rawResult.push_back( itemRes );
    };
    const auto& schema = RibbonSchemaHolder::schema();
    auto lookUpMenuItemList = [&] ( const MenuItemsList& list, int t )
    {
        for ( int i = 0; i < list.size(); ++i )
        {
            auto item = schema.items.find( list[i] );
            if ( item == schema.items.end() || !item->second.item )
                continue;
            checkItem( item->second, t );
            if ( item->second.item->type() == RibbonItemType::ButtonWithDrop )
            {
                for ( const auto& dropRibItem : item->second.item->dropItems() )
                {
                    if ( !dropRibItem )
                        continue;
                    if ( std::dynamic_pointer_cast< LambdaRibbonItem >( dropRibItem ) )
                        continue;
                    auto dropItem = schema.items.find( dropRibItem->name() );
                    if ( dropItem == schema.items.end() || !dropItem->second.item )
                        continue;
                    checkItem( dropItem->second, t );
                }
            }
        }
    };
    for ( int t = 0; t < schema.tabsOrder.size(); ++t )
    {
        if ( schema.tabsOrder[t].experimental && !getViewerInstance().experimentalFeatures )
            continue;
        auto tabItem = schema.tabsMap.find( schema.tabsOrder[t].name );
        if ( tabItem == schema.tabsMap.end() )
            continue;
        for ( int g = 0; g < tabItem->second.size(); ++g )
        {
            auto groupItem = schema.groupsMap.find( schema.tabsOrder[t].name + tabItem->second[g] );
            if ( groupItem == schema.groupsMap.end() )
                continue;
            lookUpMenuItemList( groupItem->second, t );
        }
    }
    lookUpMenuItemList( schema.headerQuickAccessList, -1 );
    lookUpMenuItemList( schema.sceneButtonsList, -1 );

    // clear duplicated results
    std::sort( rawResult.begin(), rawResult.end(), [] ( const auto& a, const auto& b )
    {
        // tab order sorting has been added to stabilize results for similar queries (i.e. "c" / "cl" / "clo" / "clone", i6438 )
        const auto ptrA = intptr_t( a.first.item );
        const auto ptrB = intptr_t( b.first.item );
        const auto& tabIndexA = a.first.tabIndex;
        const auto& tabIndexB = b.first.tabIndex;
        return ptrA < ptrB || ( ptrA == ptrB && tabIndexA < tabIndexB );
    } );
    rawResult.erase(
        std::unique( rawResult.begin(), rawResult.end(),
            [] ( const auto& a, const auto& b )
    {
        return a.first.item == b.first.item;
    } ),
        rawResult.end() );

    std::sort( rawResult.begin(), rawResult.end(), [maxWeight, requirementsFunc = params.requirementsFunc] ( const auto& a, const auto& b )
    {
        const bool aCaptionWeightCorrect = a.second.captionWeight <= maxWeight;
        const bool bCaptionWeightCorrect = b.second.captionWeight <= maxWeight;

        // 1 sort priority
        // the corresponding caption takes precedence over the corresponding tooltip
        if ( aCaptionWeightCorrect != bCaptionWeightCorrect )
            return aCaptionWeightCorrect;

        if ( requirementsFunc )
        {
            const bool aAvailable = requirementsFunc( a.first.item->item ).empty();
            const bool bAvailable = requirementsFunc( b.first.item->item ).empty();

            // 2 sort priority
            // available tool takes precedence over unavailable
            if ( aAvailable != bAvailable )
                return aAvailable;
        }

        // 3 sort priority
        // if both have the correct caption weight, then compare by caption, otherwise compare by tooltip
        const auto& aWeight = aCaptionWeightCorrect ? a.second.captionWeight : a.second.tooltipWeight;
        const auto& bWeight = aCaptionWeightCorrect ? b.second.captionWeight : b.second.tooltipWeight;
        // 4 sort priority
        // if both have the same weight, then compare by order weight
        const auto& aOrderWeight = aCaptionWeightCorrect ? a.second.captionOrderWeight : a.second.tooltipOrderWeight;
        const auto& bOrderWeight = aCaptionWeightCorrect ? b.second.captionOrderWeight : b.second.tooltipOrderWeight;
        return std::tuple( aWeight, aOrderWeight ) < std::tuple( bWeight, bOrderWeight );
    } );

    // filter results with error threshold as 3x minimum caption error
    if ( !rawResult.empty() && rawResult[0].second.captionWeight < maxWeight / 3.f )
    {
        const float maxWeightNew = rawResult[0].second.captionWeight * 3.f;
        if ( rawResult.back().second.captionWeight > maxWeightNew )
        {
            auto tailIt = std::find_if( rawResult.begin(), rawResult.end(), [&] ( const auto& a )
            {
                return a.second.captionWeight > maxWeightNew && a.second.tooltipWeight > maxWeightNew;
            } );
            rawResult.erase( tailIt, rawResult.end() );
        }
    }

    std::vector<SearchResult> res( rawResult.size() );
    if ( params.weights )
        *params.weights = std::vector<SearchResultWeight>( rawResult.size() );
    if ( params.captionCount )
        *params.captionCount = -1;
    for ( int i = 0; i < rawResult.size(); ++i )
    {
        if ( !rawResult[i].first.item )
        {
            assert( false );
            continue;
        }
        res[i] = rawResult[i].first;
        if ( params.captionCount && rawResult[i].second.captionWeight > maxWeight &&
            ( i == 0 || ( i > 0 && rawResult[i-1].second.captionWeight <= maxWeight ) ) )
            *params.captionCount = i;
        if ( params.weights )
            ( *params.weights )[i] = rawResult[i].second;
    }

    return res;
}

MenuItemInfo * RibbonSchemaHolder::findItem( const std::string& name )
{
    auto& items = schema().items;
    const auto it = items.find( name );
    return it != items.end() ? &it->second : nullptr;
}

Expected<void> RibbonSchemaHolder::resetItem( const std::string& name )
{
    auto* info = findItem( name );
    if ( !info || !info->item )
        return unexpected( "not found" );
    // keep the old instance alive till the end of this function
    const auto old = info->item;
    const auto oldPlugin = std::dynamic_pointer_cast<StateBasePlugin>( old );
    if ( !oldPlugin || !info->factory )
        return unexpected( "only a tool with a dialog, registered by MR_REGISTER_RIBBON_ITEM, can be reset" );
    MenuItemsList oldDropNames;
    if ( old->type() == RibbonItemType::ButtonWithDrop )
    {
        for ( const auto& dropItem : old->dropItems() )
        {
            const auto* dropInfo = dropItem ? findItem( dropItem->name() ) : nullptr;
            if ( !dropInfo || dropInfo->item != dropItem )
                return unexpected( "the drop list of the tool cannot be restored" );
            oldDropNames.push_back( dropItem->name() );
        }
    }
    if ( old->isActive() )
    {
        old->action();
        if ( old->isActive() )
            return unexpected( "the tool refused to close" );
    }

    if ( auto* ctx = ImGui::GetCurrentContext() )
        if ( const auto* window = ImGui::FindWindowByName( oldPlugin->uiName().c_str() ) )
            for ( auto* w : ctx->Windows )
                if ( w->RootWindow == window )
                    w->StateStorage.Clear();

    info->item = info->factory();
    assert( info->item && info->item->name() == name );
    if ( !oldDropNames.empty() )
        info->item->setDropItemsFromItemList( oldDropNames );
    if ( auto plugin = std::dynamic_pointer_cast<StateBasePlugin>( info->item ) )
        plugin->setUIName( Locale::translate( info->getCaption().c_str(), info->localeDomainId ) );
    if ( auto loadListener = std::dynamic_pointer_cast<RibbonSchemaLoadListener>( info->item ) )
        loadListener->onRibbonSchemaLoad_();

    // drop lists of other items keep pointers on their items
    for ( auto& [_, other] : schema().items )
    {
        if ( !other.item || other.item->type() != RibbonItemType::ButtonWithDrop )
            continue;
        const auto& dropItems = other.item->dropItems();
        if ( std::find( dropItems.begin(), dropItems.end(), old ) == dropItems.end() )
            continue;
        MenuItemsList names;
        for ( const auto& dropItem : dropItems )
            if ( dropItem )
                names.push_back( dropItem->name() );
        other.item->setDropItemsFromItemList( names );
    }
    return {};
}

int RibbonSchemaHolder::findItemTab( const std::shared_ptr<RibbonMenuItem>& item )
{
    if ( !item )
        return -1;

    const auto& schema = RibbonSchemaHolder::schema();
    for ( int t = 0; t < schema.tabsOrder.size(); ++t )
    {
        if ( schema.tabsOrder[t].experimental && !getViewerInstance().experimentalFeatures )
            continue;
        auto gpIt = schema.tabsMap.find( schema.tabsOrder[t].name );
        if ( gpIt == schema.tabsMap.end() )
            continue;
        for ( const auto& gp : gpIt->second )
        {
            auto itmesIt = schema.groupsMap.find( schema.tabsOrder[t].name + gp );
            if ( itmesIt == schema.groupsMap.end() )
                continue;
            for ( const auto& itemName : itmesIt->second )
            {
                if ( item->name() == itemName )
                    return t;
            }
        }
    }
    return -1;
}

void RibbonSchemaLoader::loadSchema() const
{
    MR_TIMER;
    auto files = getStructureFiles_( ".items.json" );
    if ( files.empty() )
        spdlog::error( "No Ribbon Items files found" );
    for ( const auto& file : files )
    {
        spdlog::info( "Reading {}", utf8string( file ) );
        readItemsJson_( file );
    }

    files = getStructureFiles_( ".ui.json" );
    if ( files.empty() )
        spdlog::error( "No Ribbon UI files found" );
    sortFilesByOrder_( files );
    for ( const auto& file : files )
    {
        spdlog::info( "Reading {}", utf8string( file ) );
        readUIJson_( file );
    }
    spdlog::info( "Reading Ribbon Schema done" );

    RibbonSchemaHolder::schema().eliminateEmptyGroups();
    RibbonSchemaHolder::schema().sortTabsByPriority();
    RibbonSchemaHolder::schema().updateCaptions();

#ifndef MRVIEWER_NO_LOCALE
    [[maybe_unused]] static auto onLocaleChanged = Locale::onChanged( [] ( const std::string& )
    {
        recalcItemSizes();
        RibbonSchemaHolder::schema().updateCaptions();
    } );
#endif
}

void RibbonSchemaLoader::readMenuItemsList( const Json::Value& root, MenuItemsList& list )
{
    if ( !root.isArray() )
        return;

    list.clear();

    for ( int i = 0; i <int( root.size() ); ++i )
    {
        auto& item = root[i];
        auto& itemName = item["Name"];
        if ( !itemName.isString() )
        {
            spdlog::warn( "\"Name\" field is not valid or not present in \"Quick Access\" {}", i );
            assert( false );
            continue;
        }
        if ( !RibbonSchemaHolder::findItem( itemName.asString() ) )
        {
            spdlog::warn( "Ribbon item \"{}\" is not registered", itemName.asString() );
            // do not assert here because item may have been saved (in user config) before MI version update
            continue;
        }
        list.push_back( itemName.asString() );
    }
    recalcItemSizes();
}

float sCalcSize( ImFont* font, float fontSize, const char* begin, const char* end )
{
    float res = font->CalcTextSizeA( fontSize, FLT_MAX, -1.0f, begin, end ).x;
    // Round
    // FIXME: This has been here since Dec 2015 (7b0bf230) but down the line we want this out.
    // FIXME: Investigate using ceilf or e.g.
    // - https://git.musl-libc.org/cgit/musl/tree/src/math/ceilf.c
    // - https://embarkstudios.github.io/rust-gpu/api/src/libm/math/ceilf.rs.html
    return float( int( res + +0.99999f ) );
}

SplitCaptionInfo sAutoSplit( const std::string& str, float fontSize, float maxWidth, ImFont* font, float baseSize )
{
    if ( baseSize < maxWidth )
        return { { str.size(), baseSize } };

    if ( str.find( ' ' ) == std::string::npos )
        return { { str.size(), baseSize } };

    std::vector<std::string_view> substr;
    split( str, " ", [&] ( std::string_view s )
    {
        substr.emplace_back( s );
        return false;
    } );

    std::vector<float> substrWidth;
    for ( const auto& s : substr )
        substrWidth.push_back( sCalcSize( font, fontSize, &s.front(), &s.back() + 1 ) );

    constexpr const char cSpace[] = " ";
    const float spaceWidth = sCalcSize( font, fontSize, &cSpace[0], &cSpace[1] );
    size_t index1 = 0;
    size_t index2 = substr.size() - 1;

    std::vector<std::pair<std::string_view, float>> res;
    res.resize( 2 );
    res[0].first = substr[index1];
    res[0].second = substrWidth[index1++];
    res[1].first = substr[index2];
    res[1].second = substrWidth[index2--];
    while ( index1 <= index2 )
    {
        const float predict1 = res[0].second + spaceWidth + substrWidth[index1];
        const float predict2 = res[1].second + spaceWidth + substrWidth[index2];
        if ( predict1 < predict2 )
        {
            const char* start = &res[0].first.front();
            const char* stop = &substr[index1++].back() + 1;
            res[0].first = std::string_view( start, std::distance( start, stop ) );
            res[0].second = predict1;
        }
        else
        {
            const char* start = &substr[index2--].front();
            const char* stop = &res[1].first.back() + 1;
            res[1].first = std::string_view( start, std::distance( start, stop ) );
            res[1].second = predict2;
        }
    }

    SplitCaptionInfo results;
    [[maybe_unused]] size_t pos = 0;
    for ( const auto& [sv, width] : res )
    {
        results.emplace_back( sv.size(), width );
        pos += sv.size() + 1;
    }
    assert( pos == str.size() + 1 );
    return results;
}

void RibbonSchemaLoader::recalcItemSizes()
{
    auto menu = getViewerInstance().getMenuPlugin();
    if ( !menu )
        return;
    auto [font, fontSize] = RibbonFontManager::getFontAndSizeByTypeStatic( RibbonFontManager::FontType::Small );
    if ( !font )
        return;
    fontSize *= UI::scale();

    const float cMaxTextWidth =
        RibbonFontManager::getFontSizeByType( RibbonFontManager::FontType::Icons ) *
        4 * UI::scale();

    auto& schema = RibbonSchemaHolder::schema();
    for ( auto& [_, item] : schema.items )
    {
        if ( !item.item )
            continue;

        auto& sizes = item.captionSize;

        const auto caption = Locale::translate( item.getCaption().c_str(), item.localeDomainId );
        sizes.baseSize = sCalcSize( font, fontSize, caption.data(), caption.data() + caption.size() );
        sizes.splitInfo = sAutoSplit( caption, fontSize, cMaxTextWidth, font, sizes.baseSize );
    }
}

std::vector<std::filesystem::path> RibbonSchemaLoader::getStructureFiles_( const std::string& fileExtension ) const
{
    std::vector<std::filesystem::path> files;
    std::error_code ec;
    for ( auto entry : Directory{ SystemPath::getResourcesDirectory(), ec } )
    {
        auto filename = entry.path().filename().u8string();
        for ( auto& c : filename )
            c = ( char ) tolower( c );
        if ( filename.ends_with( asU8String( fileExtension ) ) )
            files.push_back( entry.path() );
    }
    return files;
}

void RibbonSchemaLoader::sortFilesByOrder_( std::vector<std::filesystem::path>& files ) const
{
    std::vector<std::pair<int, int>> order( files.size(), { INT_MAX,0 } );
    for ( int i = 0; i < files.size(); ++i )
    {
        order[i].second = i;
        const auto& file = files[i];
        auto fileJson = deserializeJsonValue( file );
        if ( !fileJson )
        {
            spdlog::error( "JSON ({}) deserialize error: {}", utf8string( file ), fileJson.error() );
            assert( false );
            continue;
        }
        if ( !fileJson.value()["Order"].isInt() )
            continue;
        order[i].first = fileJson.value()["Order"].asInt();
    }
    std::sort( order.begin(), order.end() );
    std::vector<std::filesystem::path> result( files.size() );
    for ( int i = 0; i < result.size(); ++i )
        result[i] = std::move( files[order[i].second] );
    files = std::move( result );
}

void RibbonSchemaLoader::readItemsJson_( const std::filesystem::path& path ) const
{
    auto itemsStructRes = deserializeJsonValue( path );
    if ( !itemsStructRes )
    {
        spdlog::warn( "Cannot parse Json file: {}", utf8string( path ) );
        assert( false );
        return;
    }
    // cannot use `path.stem()` because of two segment extensions (.items.json)
    const auto filename = utf8string( path.filename() );
    const auto stem = filename.substr( 0, filename.find( '.' ) );
    readItemsJson_( *itemsStructRes, stem );
}

namespace
{

/// reads the "Shortcut" object of an item in items.json:
/// { "Keys": "Primary+Shift+S", "Category": "Scene", "Tags": [ "base" ] },
/// where "Keys" can also be an array of several keys doing the same: [ "Primary+Shift+Z", "Ctrl+Y" ]
std::optional<MenuItemShortcut> readItemShortcut( const Json::Value& json, const std::string& itemName )
{
    auto fail = [&itemName] ( const std::string& what ) -> std::optional<MenuItemShortcut>
    {
        spdlog::warn( "\"Shortcut\" of item \"{}\": {}", itemName, what );
        assert( false );
        return {};
    };
    if ( !json.isObject() )
        return fail( "not an object" );

    MenuItemShortcut res;

    const auto& keys = json["Keys"];
    std::vector<std::string> keyStrings;
    if ( keys.isString() )
        keyStrings.push_back( keys.asString() );
    else if ( keys.isArray() )
    {
        for ( const auto& k : keys )
        {
            if ( !k.isString() )
                return fail( "non-string element in \"Keys\"" );
            keyStrings.push_back( k.asString() );
        }
    }
    if ( keyStrings.empty() )
        return fail( "\"Keys\" field is not valid or not present" );
    auto& shortcutKeys = res.shortcut.keys;
    for ( const auto& keyString : keyStrings )
    {
        const auto shortcutKey = ShortcutManager::parseShortcutKey( keyString );
        if ( !shortcutKey )
            return fail( fmt::format( "cannot parse keys \"{}\"", keyString ) );
        shortcutKeys.push_back( *shortcutKey );
    }

    const auto& category = json["Category"];
    if ( !category.isString() )
        return fail( "\"Category\" field is not valid or not present" );
    const auto categoryCode = ShortcutManager::parseCategory( category.asString() );
    if ( !categoryCode )
        return fail( fmt::format( "unknown category \"{}\"", category.asString() ) );
    res.shortcut.category = *categoryCode;

    const auto& tags = json["Tags"];
    if ( tags.isNull() )
        res.tags = { "base" };
    else
    {
        if ( !tags.isArray() )
            return fail( "\"Tags\" field is not an array" );
        for ( const auto& tag : tags )
        {
            if ( !tag.isString() )
                return fail( "non-string tag in \"Tags\"" );
            res.tags.push_back( tag.asString() );
        }
    }
    return res;
}

} // anonymous namespace

void RibbonSchemaLoader::readItemsJson_( const Json::Value& itemsStruct, const std::string& schemaName ) const
{
#ifndef MRVIEWER_NO_LOCALE
    const auto domainId = !schemaName.empty() ? Locale::addDomain( schemaName ) : LocaleDomainId{};
#else
    (void)schemaName;
    static const LocaleDomainId domainId{};
#endif

    auto items = itemsStruct["Items"];
    if ( !items.isArray() )
    {
        spdlog::warn( "\"Items\" field is not valid or not present" );
        assert( false );
        return;
    }
    auto itemsSize = int( items.size() );
    for ( int i = 0; i < itemsSize; ++i )
    {
        auto item = items[i];
        auto& itemName = item["Name"];
        auto * findIt = RibbonSchemaHolder::findItem( itemName.asString() );
        if ( !findIt )
        {
#ifndef __EMSCRIPTEN__
            spdlog::warn( "Ribbon item \"{}\" is not registered", itemName.asString() );
            assert( false );
#endif
            continue;
        }
        auto& menuItem = *findIt;

        menuItem.localeDomainId = domainId;

        auto& itemCaption = item["Caption"];
        if ( itemCaption.isString() )
            menuItem.caption = itemCaption.asString();

        auto& itemHelpLink = item["HelpLink"];
        if ( itemHelpLink.isString() )
            menuItem.helpLink = itemHelpLink.asString();

        auto itemIcon = item["Icon"];
        if ( !itemIcon.isString() )
        {
            spdlog::warn( "\"Icon\" field is not valid or not present in item: \"{}\"", itemName.asString() );
            assert( false );
        }
        else
            menuItem.icon = itemIcon.asString();

        auto itemTooltip = item["Tooltip"];
        if ( !itemTooltip.isString() )
        {
            spdlog::warn( "\"Tooltip\" field is not valid or not present in item: \"{}\"", itemName.asString() );
            assert( false );
        }
        else
            menuItem.tooltip = itemTooltip.asString();

        const auto& itemShortcut = item["Shortcut"];
        if ( !itemShortcut.isNull() )
            if ( auto shortcut = readItemShortcut( itemShortcut, itemName.asString() ) )
                menuItem.shortcut = std::move( shortcut );

        auto itemDropList = item["DropList"];
        if ( itemDropList.isArray() && menuItem.item )
        {
            MenuItemsList dropList;
            auto itemDropListSize = int( itemDropList.size() );
            for ( int j = 0; j < itemDropListSize; ++j )
            {
                auto dropItemName = itemDropList[j]["Name"];
                if ( !dropItemName.isString() )
                {
                    spdlog::warn( "\"Name\" field is not valid or not present in drop list of item: \"{}\"", itemName.asString() );
                    assert( false );
                    continue;
                }
                dropList.push_back( dropItemName.asString() );
            }
            if ( !dropList.empty() )
                menuItem.item->setDropItemsFromItemList( dropList );
        }

        if ( auto loadListener = std::dynamic_pointer_cast<RibbonSchemaLoadListener>( menuItem.item ) )
            loadListener->onRibbonSchemaLoad_();
    }
}

void RibbonSchemaLoader::readUIJson_( const std::filesystem::path& path ) const
{
    auto itemsStructRes = deserializeJsonValue( path );
    if ( !itemsStructRes )
    {
        spdlog::warn( "Cannot parse Json file: {}", utf8string( path ) );
        assert( false );
        return;
    }
    // cannot use `path.stem()` because of two segment extensions (.ui.json)
    const auto filename = utf8string( path.filename() );
    const auto stem = filename.substr( 0, filename.find( '.' ) );
#ifndef MRVIEWER_NO_LOCALE
    const auto domainId = Locale::findDomain( stem );
    readUIJson_( *itemsStructRes, domainId );
#else
    readUIJson_( *itemsStructRes );
#endif
}

void RibbonSchemaLoader::readUIJson_( const Json::Value& itemsStructure, LocaleDomainId domainId ) const
{
    auto tabs = itemsStructure["Tabs"];
    if ( !tabs.isArray() )
    {
        spdlog::warn( "\"Tabs\" field is not valid or not present" );
        assert( false );
        return;
    }
    auto tabsSize = int( tabs.size() );
    for ( int i = 0; i < tabsSize; ++i )
    {
        auto tab = tabs[i];
        auto tabName = tab["Name"];
        auto tabPriorityJSON = tab["Priority"];
        bool experementalTab = false;
        if ( tab["Experimental"].isBool() )
            experementalTab = tab["Experimental"].asBool();
        int tabPriority{ 0 };
        if ( tabPriorityJSON.isInt() )
            tabPriority = tabPriorityJSON.asInt();
        if ( !tabName.isString() )
        {
            spdlog::warn( "\"Name\" field is not valid or not present in \"Tabs\" {}", i );
            assert( false );
            continue;
        }
        auto groups = tab["Groups"];
        if ( !groups.isArray() )
        {
            spdlog::warn( "\"Groups\" field is not valid or not present in tab: \"{}\"", tabName.asString() );
            assert( false );
            continue;
        }
        auto groupsSize = int( groups.size() );
        if ( groupsSize == 0 )
        {
            spdlog::warn( "\"Groups\" array is empty in tab: \"{}\"", tabName.asString() );
            assert( false );
            continue;
        }
        std::vector<std::string> newGroupsVec;
        for ( int g = 0; g < groupsSize; ++g )
        {
            auto group = groups[g];
            auto groupName = group["Name"];
            if ( !groupName.isString() )
            {
                spdlog::warn( "\"Name\" field is not valid or not present in \"Groups\" {}, in tab: \"{}\"", g, tabName.asString() );
                assert( false );
                continue;
            }
            auto list = group["List"];
            if ( !list.isArray() )
            {
                spdlog::warn( "\"List\" field is not valid or not present in group: \"{}\", in tab: \"{}\"", groupName.asString(), tabName.asString() );
                assert( false );
                continue;
            }
            MenuItemsList items;
            readMenuItemsList( list, items );
            auto [it, inserted] = RibbonSchemaHolder::schema().groupsMap.insert( { tabName.asString() + groupName.asString(), MenuItemsList{} } );
            auto& groupsMapRef = it->second;
            const auto groupPriority = group["Priority"];
            if ( inserted || groupPriority.isInt() )
                RibbonSchemaHolder::schema().groupsPriority[it->first] = groupPriority.isInt() ? groupPriority.asInt() : 0;
            if ( inserted )
            {
                groupsMapRef = std::move( items );
                newGroupsVec.push_back( groupName.asString() );
            }
            else
            {
                // an item listed again in the same group takes its new position
                std::erase_if( groupsMapRef, [&] ( const std::string& name ) { return std::find( items.begin(), items.end(), name ) != items.end(); } );
                groupsMapRef.insert( groupsMapRef.end(), items.begin(), items.end() );
            }
        }
        if ( newGroupsVec.empty() )
            continue; // it can be ok for additional ui.json files
        auto& tabRef = RibbonSchemaHolder::schema().tabsMap[tabName.asString()];
        if ( tabRef.empty() )
        {
            RibbonSchemaHolder::schema().tabsOrder.push_back( { tabName.asString(), tabPriority, experementalTab, domainId } );
            tabRef = std::move( newGroupsVec );
        }
        else
        {
            auto it = std::find_if(
                RibbonSchemaHolder::schema().tabsOrder.begin(),
                RibbonSchemaHolder::schema().tabsOrder.end(),
                [&] ( const RibbonTab& tnp ) { return tnp.name == tabName.asString(); } );

            if ( it != RibbonSchemaHolder::schema().tabsOrder.end() && tabPriority != 0 )
                it->priority = tabPriority;

            tabRef.insert( tabRef.end(), newGroupsVec.begin(), newGroupsVec.end() );
        }
    }

    auto loadQuickAccess = [&] ( const std::string& key, MenuItemsList& oldList )
    {
        if ( itemsStructure.isMember( key ) )
        {
            MenuItemsList newDefaultList;
            readMenuItemsList( itemsStructure[key], newDefaultList );
            // move items of `newDefaultList` that are not preset in `oldList` to the end of `oldList`
            std::copy_if(
                std::make_move_iterator( newDefaultList.begin() ),
                std::make_move_iterator( newDefaultList.end() ),
                std::back_inserter( oldList ),
                [&] ( const auto& newDefItem )
            {
                return std::none_of(
                    oldList.begin(),
                    oldList.end(),
                    [&] ( const auto& oldDefItem )
                {
                    return newDefItem == oldDefItem;
                }
                );
            } );
        }
    };

    loadQuickAccess( "Quick Access", RibbonSchemaHolder::schema().defaultQuickAccessList );
    loadQuickAccess( "Header Quick Access", RibbonSchemaHolder::schema().headerQuickAccessList );
    loadQuickAccess( "Scene Buttons", RibbonSchemaHolder::schema().sceneButtonsList );
}

}
