#include "MRLocale.h"
#ifndef MRVIEWER_NO_LOCALE
#include "MRTranslationFormat.h"
#include "MRMesh/MRDirectory.h"
#include "MRMesh/MRFinally.h"
#include "MRMesh/MRId.h"
#include "MRMesh/MROnInit.h"
#include "MRMesh/MRString.h"
#include "MRMesh/MRStringConvert.h"
#include "MRMesh/MRSystemPath.h"
#include "MRMesh/MRTelemetry.h"
#include "MRPch/MRSpdlog.h"
#include "MRPch/MRWasm.h"

#pragma warning( push )
#pragma warning( disable: 4619 ) // #pragma warning: there is no warning number 'N'
#include <boost/locale/gnu_gettext.hpp>
#include <boost/locale/info.hpp>
#include <boost/locale/message.hpp>
#include <boost/locale/util.hpp>
#pragma warning( pop )
#include <boost/signals2/signal.hpp>
#include <fmt/ranges.h>

#ifdef _WIN32
#include <WinNls.h>
#endif

#ifdef __APPLE__
#include "MRLocaleMacos.h"
#endif

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <optional>
#include <string_view>

namespace MR
{

namespace
{

std::locale gLocale = {};
std::string gLocaleName = "en";
std::string gLocaleCanonicalName = "en.UTF-8";
boost::signals2::signal<void ( const std::string& )> gLocaleNameChanged = {};
std::vector<std::string> gLocaleDomains = {};
std::map<std::string, Locale::FormatStrings, std::less<>> gValidatedDomains = {};
std::vector<std::filesystem::path> gLocaleDirs = {};
std::vector<LocaleDomainId> gGenericDomains = {};

std::filesystem::path getLocaleDir()
{
    return SystemPath::getResourcesDirectory() / "locale";
}

std::unordered_map<std::string, std::string> gKnownLocales = {
#include "MRLocaleNames.inl"
};

std::map<const char*, LocaleDomainId> gDomainCache = {};

constexpr std::uint32_t cMoMagic = 0x950412de;

/// header of .mo file
struct MoHeader
{
    std::uint32_t magic = 0;
    std::uint32_t revision = 0;
    std::uint32_t numStrings = 0;
    std::uint32_t originalsOffset = 0;
    std::uint32_t translationsOffset = 0;
    std::uint32_t hashTableSize = 0;
    std::uint32_t hashTableOffset = 0;
};

/// location of a string in .mo file
struct MoString
{
    std::uint32_t length = 0;
    std::uint32_t offset = 0;
};

/// the key is [context EOT] original [NUL plural original], the value is one or several forms separated by NUL
struct MoEntry
{
    std::string_view key;
    std::string_view value;
};

/// returns the entries of .mo file, or nothing if it is not a valid one
std::optional<std::vector<MoEntry>> parseMoFile( std::string_view file )
{
    MoHeader header;
    if ( file.size() < sizeof( header ) )
        return {};
    std::memcpy( &header, file.data(), sizeof( header ) );
    if ( header.magic != cMoMagic )
        return {};
    const auto tableSize = std::uint64_t( header.numStrings ) * sizeof( MoString );
    if ( header.originalsOffset + tableSize > file.size() || header.translationsOffset + tableSize > file.size() )
        return {};
    auto getString = [&]( std::uint32_t tableOffset, std::uint32_t i ) -> std::optional<std::string_view>
    {
        MoString s;
        std::memcpy( &s, file.data() + tableOffset + i * sizeof( s ), sizeof( s ) );
        if ( std::uint64_t( s.offset ) + s.length >= file.size() )
            return {};
        return file.substr( s.offset, s.length );
    };
    std::vector<MoEntry> entries;
    entries.reserve( header.numStrings );
    for ( std::uint32_t i = 0; i < header.numStrings; ++i )
    {
        const auto key = getString( header.originalsOffset, i );
        const auto value = getString( header.translationsOffset, i );
        if ( !key || !value )
            return {};
        entries.push_back( { *key, *value } );
    }
    return entries;
}

/// returns the form of the translation that cannot replace its original in the calls with given kinds of format strings,
/// the plural original is empty if there is none
std::optional<std::string_view> findInvalidForm( std::string_view original, std::string_view plural, std::string_view translation,
    Locale::FormatStrings formats )
{
    const auto isSafe = [&]( std::string_view form )
    {
        if ( bool( formats & Locale::FormatStrings::Printf ) && !Locale::isPrintfSafeTranslation( original, form, plural ) )
            return false;
        if ( bool( formats & Locale::FormatStrings::Fmt ) && !Locale::isFmtSafeTranslation( original, form, plural ) )
            return false;
        return true;
    };
    for ( const auto form : split_view( translation, std::string_view( "\0", 1 ) ) )
    {
        if ( !isSafe( form ) )
            return form;
    }
    return {};
}

/// makes not findable in the contents of .mo file the translations that cannot replace their originals in the calls with given kinds of format strings
void disableUnsafeTranslations( std::vector<char>& file, const std::string& fileName, Locale::FormatStrings formats )
{
    const auto entries = parseMoFile( { file.data(), file.size() } );
    if ( !entries )
        return; // an invalid file is rejected by boost

    std::vector<std::string> mismatches;
    for ( const auto& entry : *entries )
    {
        auto original = entry.key;
        if ( const auto ctx = original.find( '\x04' ); ctx != std::string_view::npos )
            original.remove_prefix( ctx + 1 );
        std::string_view plural;
        if ( const auto pos = original.find( '\0' ); pos != std::string_view::npos )
        {
            plural = original.substr( pos + 1 );
            original = original.substr( 0, pos );
        }
        // the entry with empty original is the header of the catalog
        if ( original.empty() )
            continue;
        if ( const auto invalidForm = findInvalidForm( original, plural, entry.value, formats ) )
        {
            // the original can begin at the first character of the key, so it is formatted before the key is changed
            mismatches.push_back( fmt::format( "Original:     {}\nTranslation:  {}", original, *invalidForm ) );
            // no string to translate starts with this character, and the hash table of the file stays valid
            file[size_t( entry.key.data() - file.data() )] = '\x01';
        }
    }
    if ( !mismatches.empty() )
        spdlog::warn( "{}: {} translations mismatch their original's format placeholders and will be ignored.\n{}", fileName, mismatches.size(), fmt::join( mismatches, "\n" ) );
}

/// reads .mo file for boost, returns empty vector if there is no such file
std::vector<char> loadCatalog( const std::string& fileName, const std::string& )
{
    std::ifstream in( pathFromUtf8( fileName ), std::ifstream::binary | std::ifstream::ate );
    if ( !in )
        return {};
    const auto size = std::streamoff( in.tellg() );
    if ( size <= 0 )
        return {};
    std::vector<char> res( ( size_t( size ) ) );
    in.seekg( 0 );
    if ( !in.read( res.data(), size ) )
        return {};
    // <catalog path>/<locale name>/LC_MESSAGES/<domain name>.mo
    std::string_view domain( fileName );
    domain.remove_prefix( domain.find_last_of( "/\\" ) + 1 );
    if ( domain.ends_with( ".mo" ) )
        domain.remove_suffix( 3 );
    if ( const auto it = gValidatedDomains.find( domain ); it != gValidatedDomains.end() )
        disableUnsafeTranslations( res, fileName, it->second );
    return res;
}

/// makes the locale of given name with the added domains and catalog paths
std::locale generateLocale( const std::string& canonicalName )
{
    // message facet for narrow characters only, as boost::locale::generator makes it
    // (no wide-character facets is crucial for Wasm support as we don't use ICU or iconv)
    const auto infoLocale = boost::locale::util::create_info( std::locale::classic(), canonicalName );
    const auto& data = std::use_facet<boost::locale::info>( infoLocale );
    boost::locale::gnu_gettext::messages_info info;
    info.language = data.language();
    info.country = data.country();
    info.variant = data.variant();
    info.encoding = data.encoding();
    for ( const auto& domain : gLocaleDomains )
        info.domains.emplace_back( domain );
    for ( const auto& dir : gLocaleDirs )
        info.paths.push_back( utf8string( dir ) );
    // boost reads the files itself unless some of them are to be validated
    if ( !gValidatedDomains.empty() )
        info.callback = loadCatalog;
    return std::locale( std::locale::classic(), boost::locale::gnu_gettext::create_messages_facet<char>( info ) );
}

/// adds new domain and updates the active locale
void addLocaleDomain( const std::string& domainName, Locale::FormatStrings validateFormatStrings )
{
    if ( std::find( gLocaleDomains.begin(), gLocaleDomains.end(), domainName ) == gLocaleDomains.end() )
        gLocaleDomains.push_back( domainName );
    // the name can be followed by the encoding of the original strings: "domain/encoding"
    const auto fileName = domainName.substr( 0, domainName.find( '/' ) );
    if ( validateFormatStrings != Locale::FormatStrings::None )
        gValidatedDomains[fileName] |= validateFormatStrings;
    gLocale = generateLocale( gLocaleCanonicalName );
}

} // namespace

const std::locale& Locale::get()
{
    return gLocale;
}

const std::string& Locale::getName()
{
    return gLocaleName;
}

const std::locale& Locale::set( const std::string& localeName )
{
    gLocaleName = localeName;
    MR_FINALLY {
        gLocaleNameChanged( gLocaleName );
        TelemetrySignal( "Set Language " + gLocaleName );
    };

    gLocaleCanonicalName = localeName;
    // TODO: correct encoding processing
    if ( !gLocaleCanonicalName.ends_with( ".UTF-8" ) )
        gLocaleCanonicalName.append( ".UTF-8" );
    return ( gLocale = generateLocale( gLocaleCanonicalName ) );
}

boost::signals2::connection Locale::onChanged( const std::function<void ( const std::string& )>& cb )
{
    return gLocaleNameChanged.connect( cb );
}

std::vector<std::string> Locale::getAvailableLocales()
{
    std::vector<std::string> results;
    // always add English
    results.emplace_back( "en" );
    std::error_code ec;
    for ( const auto& dir : gLocaleDirs )
        for ( const auto& entry : Directory{ dir, ec } )
            if ( entry.is_directory( ec ) )
                results.emplace_back( utf8string( entry.path().filename() ) );
    std::sort( results.begin(), results.end() );
    results.erase( std::unique( results.begin(), results.end() ), results.end() );
    return results;
}

void Locale::addCatalogPath( const std::filesystem::path& path )
{
    if ( std::find( gLocaleDirs.begin(), gLocaleDirs.end(), path ) != gLocaleDirs.end() )
        return;
    gLocaleDirs.emplace_back( path );
    gLocale = generateLocale( gLocaleCanonicalName );
}

void Locale::removeCatalogPath( const std::filesystem::path& path )
{
    const auto it = std::find( gLocaleDirs.begin(), gLocaleDirs.end(), path );
    if ( it == gLocaleDirs.end() )
        return;
    gLocaleDirs.erase( it );
    gLocale = generateLocale( gLocaleCanonicalName );
}

LocaleDomainId Locale::addDomain( const char* domainName, bool generic, FormatStrings validateFormatStrings )
{
    const auto it = gDomainCache.find( domainName );
    if ( it != gDomainCache.end() && validateFormatStrings == FormatStrings::None )
        return it->second;

    addLocaleDomain( domainName, validateFormatStrings );
    if ( it != gDomainCache.end() )
        return it->second;

    const auto id = findDomain( std::string{ domainName } );
    if ( id )
    {
        gDomainCache[domainName] = id;
        if ( generic )
            gGenericDomains.emplace_back( id );
    }
    return id;
}

LocaleDomainId Locale::addDomain( const std::string& domainName, bool generic, FormatStrings validateFormatStrings )
{
    addLocaleDomain( domainName, validateFormatStrings );

    const auto id = findDomain( domainName );
    if ( id && generic )
        gGenericDomains.emplace_back( id );
    return id;
}

LocaleDomainId Locale::findDomain( const char* domainName )
{
    if ( auto it = gDomainCache.find( domainName ); it != gDomainCache.end() )
        return it->second;

    const auto id = findDomain( std::string{ domainName } );
    if ( id )
        gDomainCache[domainName] = id;
    return id;
}

LocaleDomainId Locale::findDomain( const std::string& domainName )
{
    using facet_type = boost::locale::message_format<char>;
    assert( std::has_facet<facet_type>( gLocale ) );
    const auto id = std::use_facet<facet_type>( gLocale ).domain( domainName );
    return id != 0 ? LocaleDomainId{ id } : LocaleDomainId{};
}

const std::vector<LocaleDomainId>& Locale::getGenericDomains()
{
    return gGenericDomains;
}

std::string Locale::getDisplayName( const std::string& localeName )
{
    const auto it = gKnownLocales.find( localeName );
    if ( it != gKnownLocales.end() )
        return it->second;
    return localeName;
}

void Locale::setDisplayName( const std::string& localeName, const std::string& displayName )
{
    gKnownLocales[localeName] = displayName;
}

std::vector<std::string> Locale::getSystemLocales()
{
    [[maybe_unused]] constexpr auto fromBcp47 = [] ( std::string langName )
    {
        std::replace( langName.begin(), langName.end(), '-', '_' );
        // see also: https://learn.microsoft.com/en-us/windows/win32/intl/locale-names
        return langName;
    };
    [[maybe_unused]] constexpr auto fromPosix = [] ( std::string langName )
    {
        // strip encoding
        if ( auto pos = langName.find( '.' ); pos != std::string::npos )
            langName = langName.substr( 0, pos );
        // strip variant
        if ( auto pos = langName.find( '@' ); pos != std::string::npos )
            langName = langName.substr( 0, pos );
        return langName;
    };

    std::vector<std::string> results;
    auto addLang = [&] ( const std::string& langName )
    {
        results.emplace_back( langName );
        // also add the language code alone (de_CH -> de)
        if ( auto pos = langName.find( '_' ); pos != std::string::npos )
            results.emplace_back( langName.substr( 0, pos ) );
    };
#if defined _WIN32
    ULONG numLangs, bufSize = 0;
    if ( TRUE == GetUserPreferredUILanguages( MUI_LANGUAGE_NAME, &numLangs, NULL, &bufSize ) )
    {
        std::wstring buf( bufSize, L'\0' );
        if ( TRUE == GetUserPreferredUILanguages( MUI_LANGUAGE_NAME, &numLangs, buf.data(), &bufSize ) )
        {
            [[maybe_unused]] ULONG actualNumLangs = 0;
            for ( auto ptr = buf.data(); ptr[0] != L'\0'; ptr += std::wcslen( ptr ) + 1 )
            {
                actualNumLangs++;
                const auto langName = wideToUtf8( ptr );
                addLang( fromBcp47( langName ) );
            }
            assert( actualNumLangs == numLangs );
        }
    }
#elif defined __APPLE__
    for ( auto langName : detail::getMacosLocales() )
        addLang( fromBcp47( langName ) );
#elif defined __EMSCRIPTEN__
    auto* langNames = (char*)EM_ASM_PTR( { return stringToNewUTF8( navigator.languages.join() ); } );
    for ( auto langName : split( langNames, "," ) )
        addLang( fromBcp47( langName ) );
    free( langNames );
#else
    constexpr auto getenv = [] ( const char* name ) -> char*
    {
        if ( auto* var = std::getenv( name ); var != nullptr && *var != '\0' )
            return var;
        return nullptr;
    };

    // https://www.gnu.org/software/gettext/manual/html_node/Locale-Environment-Variables.html
    // https://www.gnu.org/software/gettext/manual/html_node/The-LANGUAGE-variable.html
    std::string currentLocale = "C";
    if ( const auto* envLcAll = getenv( "LC_ALL" ) )
        currentLocale = fromPosix( envLcAll );
    else if ( const auto* envLcMessages = getenv( "LC_MESSAGES" ) )
        currentLocale = fromPosix( envLcMessages );
    else if ( const auto* envLang = getenv( "LANG" ) )
        currentLocale = fromPosix( envLang );
    if ( currentLocale != "C" )
    {
        addLang( currentLocale );

        if ( const auto* envLanguage = getenv( "LANGUAGE" ) )
            for ( auto langName : split( envLanguage, ":" ) )
                addLang( fromPosix( langName ) );
    }
#endif

    // remove duplicates
    std::set<std::string> langSet;
    auto it = std::remove_if( results.begin(), results.end(), [&] ( const std::string& langName )
    {
        auto [_, inserted] = langSet.insert( langName );
        return !inserted;
    } );
    results.erase( it, results.end() );

    return results;
}

MR_ON_INIT
{
    // set MeshLib domain by default
    Locale::addDomain( "MeshLib" );
    Locale::addCatalogPath( getLocaleDir() );
    // explicitly add MeshLib domain to generic domains
    gGenericDomains.emplace_back( 0 );
};

} // namespace MR
#endif
