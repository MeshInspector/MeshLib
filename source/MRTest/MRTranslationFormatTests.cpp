#include <MRMesh/MRFinally.h>
#include <MRMesh/MRUniqueTemporaryFolder.h>
#include <MRViewer/MRI18n.h>
#include <MRViewer/MRLocale.h>
#include <MRViewer/MRTranslationFormat.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <fstream>
#include <vector>

namespace MR
{

TEST( MRViewer, FormatSafeTranslationFmt )
{
    using Locale::isFmtSafeTranslation;
    EXPECT_TRUE( isFmtSafeTranslation( "Hello", "Hallo" ) );
    // the original is not a format string
    EXPECT_TRUE( isFmtSafeTranslation( "Done", "Fertig {}" ) );
    EXPECT_TRUE( isFmtSafeTranslation( "Set {a, b}", "Menge {a, b" ) );
    EXPECT_TRUE( isFmtSafeTranslation( "Loaded {} of {} files", "Geladen {} von {}" ) );
    // the fields may be reordered
    EXPECT_TRUE( isFmtSafeTranslation( "{0} of {1}", "{1} von {0}" ) );
    EXPECT_TRUE( isFmtSafeTranslation( "{} of {}", "{1} von {0}" ) );
    EXPECT_TRUE( isFmtSafeTranslation( "{name} is {}", "{} ist {name}" ) );
    EXPECT_TRUE( isFmtSafeTranslation( "Value {0:.2f} in {1}", "In {1} Wert {0:.2f}" ) );
    EXPECT_TRUE( isFmtSafeTranslation( "Value {:.2f}", "Wert {:.2f}" ) );
    EXPECT_TRUE( isFmtSafeTranslation( "Width {:>{}}", "Breite {:>{}}" ) );
    EXPECT_TRUE( isFmtSafeTranslation( "at {:%H:%M}", "um {:%H:%M}" ) );
    EXPECT_TRUE( isFmtSafeTranslation( "Set {{}} as {}", "Setze {{}} als {}" ) );
    // percent sign has no special meaning in fmt
    EXPECT_TRUE( isFmtSafeTranslation( "{}% of {}", "{} % sur {}" ) );

    EXPECT_FALSE( isFmtSafeTranslation( "Object {}", "Objekt {} {}" ) );
    // not all fields of the original
    EXPECT_FALSE( isFmtSafeTranslation( "{} holes", "ein Loch" ) );
    EXPECT_FALSE( isFmtSafeTranslation( "{} of {}", "{0} von {0}" ) );
    EXPECT_FALSE( isFmtSafeTranslation( "{0} of {1}", "{0} von {2}" ) );
    EXPECT_FALSE( isFmtSafeTranslation( "Done {{}}", "Fertig {}" ) );
    EXPECT_FALSE( isFmtSafeTranslation( "{name}", "{nom}" ) );
    // other format specs of the arguments
    EXPECT_FALSE( isFmtSafeTranslation( "Value {:.2f} in {}", "In {} Wert {:.2f}" ) );
    EXPECT_FALSE( isFmtSafeTranslation( "Value {:.2f}", "Wert {}" ) );
    EXPECT_FALSE( isFmtSafeTranslation( "Angle {:.1f}", "Winkel {:d}" ) );
    EXPECT_FALSE( isFmtSafeTranslation( "Width {:>{}}", "Breite {} {}" ) );
    // not a valid format string
    EXPECT_FALSE( isFmtSafeTranslation( "{} of {}", "{} von {1}" ) );
    EXPECT_FALSE( isFmtSafeTranslation( "{} files", "{ Dateien" ) );
    EXPECT_FALSE( isFmtSafeTranslation( "{} files", "{} Dateien }" ) );

    // plural forms, the singular original is a format string if the plural one is
    EXPECT_TRUE( isFmtSafeTranslation( "One file", "eine Datei", "{} files" ) );
    EXPECT_TRUE( isFmtSafeTranslation( "One file", "{} Dateien", "{} files" ) );
    EXPECT_TRUE( isFmtSafeTranslation( "{} file", "{} Datei", "{} files" ) );
    EXPECT_TRUE( isFmtSafeTranslation( "One file", "eine {Datei", "files" ) );
    EXPECT_FALSE( isFmtSafeTranslation( "One file", "eine {Datei", "{} files" ) );
    EXPECT_FALSE( isFmtSafeTranslation( "One file", "{} {} Dateien", "{} files" ) );
    EXPECT_FALSE( isFmtSafeTranslation( "One {file", "eine Datei", "{} files" ) );
}

TEST( MRViewer, FormatSafeTranslationPrintf )
{
    using Locale::isPrintfSafeTranslation;
    EXPECT_TRUE( isPrintfSafeTranslation( "%d holes", "%d Loecher" ) );
    EXPECT_TRUE( isPrintfSafeTranslation( "%s has %d points", "%s hat %d Punkte" ) );
    EXPECT_TRUE( isPrintfSafeTranslation( "%.2f mm, %-5lu", "%.2f Millimeter, %-5lu" ) );
    EXPECT_TRUE( isPrintfSafeTranslation( "%*d", "%*d" ) );
    EXPECT_TRUE( isPrintfSafeTranslation( "Progress %d%%", "Fortschritt %d %%" ) );
    // the original is not a format string: it has no percent sign or the sign is not doubled
    EXPECT_TRUE( isPrintfSafeTranslation( "Fully ready", "100% bereit" ) );
    EXPECT_TRUE( isPrintfSafeTranslation( "100% ready", "100% bereit" ) );
    EXPECT_TRUE( isPrintfSafeTranslation( "1% of tolerance", "1 % de la tolerance" ) );
    EXPECT_TRUE( isPrintfSafeTranslation( "50% smaller", "50 % de moins" ) );

    EXPECT_FALSE( isPrintfSafeTranslation( "%d holes", "%s Loecher" ) );
    EXPECT_FALSE( isPrintfSafeTranslation( "%s has %d points", "%d Punkte in %s" ) );
    EXPECT_FALSE( isPrintfSafeTranslation( "%d holes", "%d von %d" ) );
    EXPECT_FALSE( isPrintfSafeTranslation( "%d holes", "ein Loch" ) );
    EXPECT_FALSE( isPrintfSafeTranslation( "%d of %s", "%d" ) );
    EXPECT_FALSE( isPrintfSafeTranslation( "%.2f mm", "%.3f mm" ) );
    EXPECT_FALSE( isPrintfSafeTranslation( "%5d", "%-5d" ) );
    EXPECT_FALSE( isPrintfSafeTranslation( "%d", "%ld" ) );
    EXPECT_FALSE( isPrintfSafeTranslation( "%d", "%f" ) );
    EXPECT_FALSE( isPrintfSafeTranslation( "%5d", "%*d" ) );
    EXPECT_FALSE( isPrintfSafeTranslation( "%s of %s", "%2$s von %1$s" ) );
    // percent sign not doubled in the translation
    EXPECT_FALSE( isPrintfSafeTranslation( "Progress %d%%", "Fortschritt %d%" ) );
    EXPECT_FALSE( isPrintfSafeTranslation( "%d%% done", "%d% erledigt" ) );
    EXPECT_FALSE( isPrintfSafeTranslation( "100%% ready", "100% bereit" ) );

    // plural forms, the singular original is a format string if the plural one is
    EXPECT_TRUE( isPrintfSafeTranslation( "One file", "eine Datei", "%d files" ) );
    EXPECT_TRUE( isPrintfSafeTranslation( "One file", "%d Dateien", "%d files" ) );
    EXPECT_TRUE( isPrintfSafeTranslation( "%d file", "%d Datei", "%d files" ) );
    EXPECT_TRUE( isPrintfSafeTranslation( "One file", "eine Datei, 100% fertig", "files" ) );
    EXPECT_FALSE( isPrintfSafeTranslation( "One file", "eine Datei, 100% fertig", "%d files" ) );
    EXPECT_FALSE( isPrintfSafeTranslation( "One file", "%s Dateien", "%d files" ) );
    EXPECT_FALSE( isPrintfSafeTranslation( "100% file", "eine Datei", "%d files" ) );
}

#ifndef MRVIEWER_NO_LOCALE
/// makes the contents of .mo file with given entries, the first one must be the header with empty key
static std::string makeMoFile( const std::vector<std::pair<std::string, std::string>>& entries )
{
    const auto n = std::uint32_t( entries.size() );
    // hash table as msgfmt makes it; without it boost converts all strings, which Wasm build cannot do
    constexpr std::uint32_t cHashSize = 31;
    std::uint32_t hashTable[cHashSize] = {};
    for ( std::uint32_t i = 0; i < n; ++i )
    {
        std::uint32_t hash = 0;
        for ( const char* c = entries[i].first.c_str(); *c; ++c ) // plural original is not hashed
        {
            hash = ( hash << 4 ) + ( unsigned char )*c;
            if ( const auto high = hash & 0xf0000000 )
                hash ^= ( high >> 24 ) ^ high;
        }
        auto pos = hash % cHashSize;
        while ( hashTable[pos] != 0 )
            pos = ( pos + 1 + hash % ( cHashSize - 2 ) ) % cHashSize;
        hashTable[pos] = i + 1;
    }
    const auto hashOffset = 28 + 16 * n;
    const auto stringsOffset = hashOffset + std::uint32_t( sizeof( hashTable ) );
    // magic, revision, number of strings, offsets of two tables, size and offset of hash table
    const std::uint32_t header[7] = { 0x950412de, 0, n, 28, 28 + 8 * n, cHashSize, hashOffset };
    std::string res( ( const char* )header, sizeof( header ) ), strings;
    auto addTable = [&]( auto member )
    {
        for ( const auto& e : entries )
        {
            const std::string& str = e.*member;
            const std::uint32_t lengthAndOffset[2] = { std::uint32_t( str.size() ), stringsOffset + std::uint32_t( strings.size() ) };
            res.append( ( const char* )lengthAndOffset, sizeof( lengthAndOffset ) );
            strings.append( str );
            strings.push_back( '\0' );
        }
    };
    addTable( &std::pair<std::string, std::string>::first );
    addTable( &std::pair<std::string, std::string>::second );
    res.append( ( const char* )hashTable, sizeof( hashTable ) );
    res.append( strings );
    return res;
}

TEST( MRViewer, UnsafeTranslationsAreIgnored )
{
    using namespace std::string_literals;
    // two domains with the same catalog, only the second one is validated
    const std::string cDomains[2] = { "MRTranslationFormatTest", "MRTranslationFormatTestValidated" };
    UniqueTemporaryFolder folder;
    ASSERT_TRUE( bool( folder ) );
    const auto dir = folder / "xx" / "LC_MESSAGES";
    std::error_code ec;
    std::filesystem::create_directories( dir, ec );
    for ( const auto& name : cDomains )
    {
        std::string fileName = name;
        fileName.append( ".mo" ); // not operator +, which gives false warnings in GCC
        std::ofstream out( dir / fileName, std::ofstream::binary );
        out << makeMoFile( {
            { "", "Content-Type: text/plain; charset=UTF-8\nPlural-Forms: nplurals=2; plural=(n%100!=1);\n" },
            { "Object {}", "Objekt {}" },
            { "Loaded {} of {}", "Geladen {} von {} {}" },
            { "%d holes", "%s Loecher" },
            { "%d points", "%d Punkte" },
            // with context
            { "Menu\x04" "Open {}", "Oeffnen {}" },
            { "Menu\x04" "Close {}", "Schliessen {} {}" },
            // with plural forms
            { "One file\0{} files"s, "eine Datei\0{} Dateien"s },
            { "{} hole\0{} holes"s, "{} Loch\0{} Loecher {}"s },
            { "One point\0{} points"s, "{} {} Punkt\0{} Punkte"s },
            { "One folder\0{} folders"s, "ein {Ordner\0{} Ordner"s },
        } );
        ASSERT_TRUE( out.good() );
    }

    const auto prevLocale = Locale::getName();
    Locale::addCatalogPath( folder );
    // the domains stay added, but without the path they have no catalogs
    MR_FINALLY {
        Locale::removeCatalogPath( folder );
        Locale::set( prevLocale );
    };
    auto domain = Locale::addDomain( cDomains[0] );
    ASSERT_TRUE( domain.valid() );
    Locale::set( "xx" );

    // without the validation the catalog is used as it is
    EXPECT_EQ( Locale::translate( "Object {}", domain ), "Objekt {}" );
    EXPECT_EQ( Locale::translate( "Loaded {} of {}", domain ), "Geladen {} von {} {}" );
    EXPECT_EQ( Locale::translate( "%d holes", domain ), "%s Loecher" );

    domain = Locale::addDomain( cDomains[1], false, Locale::FormatStrings::Printf | Locale::FormatStrings::Fmt );
    ASSERT_TRUE( domain.valid() );
    EXPECT_EQ( Locale::translate( "Object {}", domain ), "Objekt {}" );
    EXPECT_EQ( Locale::translate( "%d points", domain ), "%d Punkte" );
    EXPECT_EQ( Locale::translate( "Menu", "Open {}", domain ), "Oeffnen {}" );
    EXPECT_EQ( Locale::translate( "One file", "{} files", 1, domain ), "eine Datei" );
    EXPECT_EQ( Locale::translate( "One file", "{} files", 5, domain ), "{} Dateien" );
    // these translations would throw from fmt::format and crash in printf
    EXPECT_EQ( Locale::translate( "Loaded {} of {}", domain ), "Loaded {} of {}" );
    EXPECT_EQ( Locale::translate( "%d holes", domain ), "%d holes" );
    EXPECT_EQ( Locale::translate( "Menu", "Close {}", domain ), "Close {}" );
    EXPECT_EQ( Locale::translate( "{} hole", "{} holes", 1, domain ), "{} hole" );
    EXPECT_EQ( Locale::translate( "{} hole", "{} holes", 5, domain ), "{} holes" );
    EXPECT_EQ( Locale::translate( "One point", "{} points", 1, domain ), "One point" );
    EXPECT_EQ( Locale::translate( "One folder", "{} folders", 1, domain ), "One folder" );
    // the first domain is not affected
    EXPECT_EQ( Locale::translate( "Loaded {} of {}", Locale::findDomain( cDomains[0] ) ), "Geladen {} von {} {}" );
}
#endif

} // namespace MR
