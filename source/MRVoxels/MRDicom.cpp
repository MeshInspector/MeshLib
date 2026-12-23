#include "MRDicom.h"
#ifndef MRVOXELS_NO_DICOM
#include "MRObjectVoxels.h"
#include "MRScanHelpers.h"
#include "MRVDBConversions.h"
#include "MRVoxels/MRVDBFloatGrid.h"
#include "MRVoxels/MRFloatGrid.h"
#include "MRVoxelsLoad.h"
#include "MRVoxelsSave.h"
#include "MRMesh/MRBox.h"
#include "MRMesh/MRDirectory.h"
#include "MRMesh/MRParallelFor.h"
#include "MRMesh/MRStringConvert.h"
#include "MRMesh/MRTelemetry.h"
#include "MRMesh/MRTimer.h"
#include "MRPch/MRSpdlog.h"

#pragma warning(push)
#pragma warning(disable: 4515)
#pragma warning(disable: 4127) //conditional expression is constant
#if _MSC_VER >= 1937 // Visual Studio 2022 version 17.7
#pragma warning(disable: 5267) //definition of implicit copy constructor is deprecated because it has a user-provided destructor
#endif
#include <gdcmAnonymizer.h>
#include <gdcmImageHelper.h>
#include <gdcmImageReader.h>
#include <gdcmImageWriter.h>
#include <gdcmTagKeywords.h>
#include <gdcmTrace.h>
#pragma warning(pop)

#include <variant>
#include <cstring>
#include <fstream>
#include <streambuf>

namespace MR
{

namespace
{

/// logs every multi-line GDCM diagnostic as one line of the given level instead of printing it in stderr
class GdcmLogBuf : public std::streambuf
{
public:
    explicit GdcmLogBuf( spdlog::level::level_enum level ) : level_( level ) {}

protected:
    virtual std::streamsize xsputn( const char* s, std::streamsize n ) override
    {
        append_( std::string_view( s, size_t( n ) ) );
        return n;
    }

    virtual int_type overflow( int_type c ) override
    {
        if ( !traits_type::eq_int_type( c, traits_type::eof() ) )
        {
            const char ch = traits_type::to_char_type( c );
            append_( std::string_view( &ch, 1 ) );
        }
        return traits_type::not_eof( c );
    }

private:
    void append_( std::string_view s )
    {
        // files are read in parallel, and GDCM passes a whole message ending with an empty line in one call
        thread_local std::string buf;
        buf += s;
        if ( !buf.ends_with( '\n' ) )
            return;

        // "Warning: In <full path>, line N, function F\n<text>\n\n" -> "Warning: In <file name>, line N, function F: <text>"
        std::string msg;
        for ( size_t pos = 0; pos < buf.size(); )
        {
            const auto end = buf.find( '\n', pos );
            auto line = buf.substr( pos, end - pos );
            pos = end + 1;
            if ( line.empty() )
                continue;
            if ( msg.empty() )
            {
                const auto in = line.find( "In " );
                const auto comma = in != std::string::npos ? line.find( ", line ", in ) : std::string::npos;
                const auto slash = comma != std::string::npos ? line.find_last_of( "/\\", comma ) : std::string::npos;
                if ( slash != std::string::npos && slash > in )
                    line.erase( in + 3, slash - in - 2 );
            }
            else
                msg += msg.ends_with( ':' ) ? " " : ": ";
            msg += line;
        }
        buf.clear();
        if ( !msg.empty() )
            spdlog::log( level_, "GDCM {}", msg );
    }

    spdlog::level::level_enum level_;
};

[[maybe_unused]] const bool sGdcmTraceRedirected = []
{
    // never destroyed, since GDCM keeps the pointers
    static auto* warningStream = new std::ostream( new GdcmLogBuf( spdlog::level::warn ) );
    static auto* errorStream = new std::ostream( new GdcmLogBuf( spdlog::level::err ) );
    gdcm::Trace::SetWarningStream( *warningStream );
    gdcm::Trace::SetErrorStream( *errorStream );
    return true;
}();

} // anonymous namespace

template <>
struct VoxelTraits<openvdb::FloatGrid::Accessor>
{
    using ValueType = float;
};

using VolumeMinMaxAccessor = VoxelsVolumeMinMax<openvdb::FloatGrid::Accessor>;

static const IOFilter cDicomFilter( "Dicom (.dcm)", "*.dcm" );

namespace VoxelsLoad
{

namespace
{

ScalarType convertToScalarType( const gdcm::PixelFormat& format )
{
    switch ( gdcm::PixelFormat::ScalarType( format ) )
    {
        case gdcm::PixelFormat::UINT8:
            return ScalarType::UInt8;
        case gdcm::PixelFormat::INT8:
            return ScalarType::Int8;
        case gdcm::PixelFormat::UINT16:
            return ScalarType::UInt16;
        case gdcm::PixelFormat::INT16:
            return ScalarType::Int16;
        case gdcm::PixelFormat::UINT32:
            return ScalarType::UInt32;
        case gdcm::PixelFormat::INT32:
            return ScalarType::Int32;
        case gdcm::PixelFormat::UINT64:
            return ScalarType::UInt64;
        case gdcm::PixelFormat::INT64:
            return ScalarType::Int64;
        default:
            return ScalarType::Unknown;
    }
}

template <typename T>
std::pair<gdcm::PixelFormat::ScalarType, gdcm::Tag> getGDCMTypeAndTag()
{
    // https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.7.6.24.html
    // https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.7.6.3.html
    // https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.7.6.25.html

    if constexpr ( std::floating_point<T> )
        static_assert( dependent_false<T>, "GDCM doesn't support floating point DICOMs" );
    else if constexpr ( std::same_as<T, uint16_t> )
        return { gdcm::PixelFormat::ScalarType::UINT16, gdcm::Tag( 0x7FE0, 0x0010 ) };
    else
        static_assert( dependent_false<T>, "Unsupported type T" );
}

// gdcm reads spacing and rescale of these SOP classes only from the functional groups and returns the defaults without them,
// while single-frame Enhanced CT slices exported by OnDemand3D have them in the top-level elements as classic CT
bool isEnhanced( const gdcm::File& file )
{
    gdcm::MediaStorage ms;
    ms.SetFromFile( file );
    using MS = gdcm::MediaStorage;
    return ms == MS::EnhancedCTImageStorage || ms == MS::EnhancedMRImageStorage || ms == MS::EnhancedPETImageStorage
        || ms == MS::LegacyConvertedEnhancedCTImageStorage || ms == MS::LegacyConvertedEnhancedMRImageStorage
        || ms == MS::LegacyConvertedEnhancedPETImageStorage;
}

struct DCMFileLoadResult
{
    bool success = false;
    float min = +std::numeric_limits<float>::max();
    float max = -std::numeric_limits<float>::max();
    std::string seriesDescription;
    AffineXf3f xf;
};

/// reads the given header from memory, then the file
class HeaderedFileBuf : public std::streambuf
{
public:
    HeaderedFileBuf( std::string header, std::unique_ptr<std::ifstream> file ) : header_( std::move( header ) ), file_( std::move( file ) )
    {
        setg( header_.data(), header_.data(), header_.data() + header_.size() );
    }

protected:
    // the get area holds the header, after it every read goes to the file
    virtual int_type underflow() override { return file_->rdbuf()->sgetc(); }
    virtual int_type uflow() override { return file_->rdbuf()->sbumpc(); }

    virtual std::streamsize xsgetn( char* s, std::streamsize n ) override
    {
        const auto fromHeader = std::min( n, std::streamsize( egptr() - gptr() ) );
        std::copy_n( gptr(), fromHeader, s );
        gbump( int( fromHeader ) );
        return fromHeader < n ? fromHeader + file_->rdbuf()->sgetn( s + fromHeader, n - fromHeader ) : fromHeader;
    }

    virtual pos_type seekoff( off_type off, std::ios_base::seekdir dir, std::ios_base::openmode which ) override
    {
        if ( dir == std::ios_base::cur && gptr() < egptr() )
            off += gptr() - eback();
        else if ( dir != std::ios_base::beg )
        {
            const off_type filePos = file_->rdbuf()->pubseekoff( 0, dir, which );
            if ( filePos < 0 )
                return pos_type( off_type( -1 ) );
            off += off_type( header_.size() ) + filePos;
        }
        return seekpos( off, which );
    }

    virtual pos_type seekpos( pos_type pos, std::ios_base::openmode which ) override
    {
        const auto inHeader = std::min( off_type( pos ), off_type( header_.size() ) );
        if ( inHeader < 0 || file_->rdbuf()->pubseekpos( off_type( pos ) - inHeader, which ) == pos_type( off_type( -1 ) ) )
            return pos_type( off_type( -1 ) );
        setg( header_.data(), header_.data() + inHeader, header_.data() + header_.size() );
        return pos;
    }

private:
    std::string header_;
    std::unique_ptr<std::ifstream> file_;
};

class HeaderedFileStream : public std::istream
{
public:
    HeaderedFileStream( std::string header, std::unique_ptr<std::ifstream> file ) : std::istream( nullptr ), buf_( std::move( header ), std::move( file ) )
    {
        rdbuf( &buf_ );
    }

private:
    HeaderedFileBuf buf_;
};

/// opens DICOM file for GDCM, returns null if the file is not DICOM;
/// we detect it by ourselves, since ImageReader::CanRead() reports false positives e.g. on some binary STL files with empty header;
/// a data set without preamble and meta header (written by some CBCT scanners) gets them prepended in memory,
/// since GDCM reads it by catching an exception, and exceptions are not caught in Wasm
std::unique_ptr<std::istream> openDicom( const std::filesystem::path& path )
{
    auto ifs = std::make_unique<std::ifstream>( path, std::ios::binary );
    std::array<char, 132> head{};
    ifs->read( head.data(), head.size() );
    if ( std::string_view( head.data() + 128, 4 ) == "DICM" )
    {
        ifs->seekg( 0 );
        return ifs;
    }
    // the data set starts with a group 0008 element having VR (explicit) or short nonzero length (implicit) as GDCM checks it
    const bool explicitVr = gdcm::VR::IsValid( &head[4] );
    const bool implicitVr = head[4] != 0 && head[4] != '\xff' && head[5] == 0 && head[6] == 0 && head[7] == 0;
    if ( head[0] != 0x08 || head[1] != 0x00 || !( explicitVr || implicitVr ) )
        return {};
    // and is followed by a later group 0008 element: an image has several, while other files hardly ever have these bytes there
    const size_t lenSize = explicitVr ? gdcm::VR::GetLength( gdcm::VR::GetVRTypeFromFile( &head[4] ) ) : 4;
    const size_t lenPos = explicitVr ? 4 + lenSize : 4;
    uint16_t element = 0;
    uint32_t len = 0;
    std::memcpy( &element, &head[2], 2 );
    std::memcpy( &len, &head[lenPos], lenSize );
    std::array<uint16_t, 2> next{};
    ifs->clear();
    if ( !ifs->seekg( std::streamoff( lenPos + lenSize ) + len ) || !ifs->read( reinterpret_cast<char*>( next.data() ), 4 )
        || next[0] != 0x0008 || next[1] <= element )
        return {};

    // Transfer Syntax UID with the terminating null as the padding to even length
    const std::string_view ts = explicitVr ? std::string_view( "1.2.840.10008.1.2.1", 20 ) : std::string_view( "1.2.840.10008.1.2", 18 );
    std::string header( 128, '\0' );
    header += "DICM";
    // meta header in Explicit VR Little Endian: group length and Transfer Syntax UID
    header.append( "\2\0\0\0UL\4\0", 8 );
    header += char( 8 + ts.size() );
    header.append( 3, '\0' );
    header.append( "\2\0\x10\0UI", 6 );
    header += char( ts.size() );
    header += '\0';
    header += ts;
    ifs->seekg( 0 );
    return std::make_unique<HeaderedFileStream>( std::move( header ), std::move( ifs ) );
}

template <typename T>
DCMFileLoadResult loadSingleFile( const std::filesystem::path& path, T& data, size_t offset )
{
    MR_TIMER;
    DCMFileLoadResult res;

    auto stream = openDicom( path );
    gdcm::ImageReader ir;
    if ( stream )
        ir.SetStream( *stream );

    if ( !ir.Read() )
    {
        spdlog::error( "Cannot read image from DICOM file {}", utf8string( path ) );
        return res;
    }

    const gdcm::DataSet& ds = ir.GetFile().GetDataSet();
    if( ds.FindDataElement( gdcm::Keywords::SeriesDescription::GetTag() ) )
    {
        const gdcm::DataElement& de = ds.GetDataElement( gdcm::Keywords::SeriesDescription::GetTag() );
        gdcm::Keywords::SeriesDescription desc;
        desc.SetFromDataElement( de );
        auto descVal = desc.GetValue();
        res.seriesDescription = descVal;
    }

    if( ds.FindDataElement( gdcm::Keywords::ImagePositionPatient::GetTag() ) )
    {
        gdcm::DataElement dePosition = ds.GetDataElement( gdcm::Keywords::ImagePositionPatient::GetTag() );
        gdcm::Keywords::ImagePositionPatient atPos;
        atPos.SetFromDataElement( dePosition );
        for (int i = 0; i < 3; ++i) {
            res.xf.b[i] = float( atPos.GetValue( i ) );
        }
    }

    if( ds.FindDataElement( gdcm::Keywords::ImageOrientationPatient::GetTag() ) )
    {
        gdcm::DataElement deOri = ds.GetDataElement( gdcm::Keywords::ImageOrientationPatient::GetTag() );
        gdcm::Keywords::ImageOrientationPatient atOri;
        atOri.SetFromDataElement( deOri );
        for (int i = 0; i < 3; ++i)
            res.xf.A.x[i] = float( atOri.GetValue( i ) );
        for (int i = 0; i < 3; ++i)
            res.xf.A.y[i] = float( atOri.GetValue( 3 + i ) );
    }

    res.xf.A.x = res.xf.A.x.normalized();
    res.xf.A.y = res.xf.A.y.normalized();
    res.xf.A.z = cross( res.xf.A.x, res.xf.A.y );
    res.xf.A = res.xf.A.transposed();

    const auto& gimage = ir.GetImage();
    const bool enhanced = isEnhanced( ir.GetFile() );
    auto dimsNum = gimage.GetNumberOfDimensions();
    const unsigned* dims = gimage.GetDimensions();
    bool needInvertZ = false;

    if ( data.dims.x == 0 || data.dims.y == 0 )
    {
        data.dims.x = dims[0];
        data.dims.y = dims[1];
    }
    if ( dimsNum == 3 )
    {
        data.dims.z = dims[2];
    }
    if ( data.voxelSize[0] == 0.0f )
    {
        const double* spacing = gimage.GetSpacing();
        if ( enhanced && spacing[0] == 1 && spacing[1] == 1 && ds.FindDataElement( gdcm::Keywords::PixelSpacing::GetTag() ) )
        {
            const gdcm::DataElement& de = ds.GetDataElement( gdcm::Keywords::PixelSpacing::GetTag() );
            gdcm::Keywords::PixelSpacing desc;
            desc.SetFromDataElement( de );
            // the spacing between rows (y) goes first
            data.voxelSize.x = float( desc.GetValue( 1 ) / 1000 );
            data.voxelSize.y = float( desc.GetValue( 0 ) / 1000 );
        }
        else
        {
            data.voxelSize.x = float( spacing[0] / 1000 );
            data.voxelSize.y = float( spacing[1] / 1000 );
        }
        if ( data.voxelSize.z == 0.0f )
        {
            if ( dimsNum == 3 )
            {
                float spacingZ = 0.0f;
                if ( ds.FindDataElement( gdcm::Keywords::SpacingBetweenSlices::GetTag() ) )
                {
                    const gdcm::DataElement& de = ds.GetDataElement( gdcm::Keywords::SpacingBetweenSlices::GetTag() );
                    gdcm::Keywords::SpacingBetweenSlices desc;
                    desc.SetFromDataElement( de );
                    spacingZ = float( desc.GetValue() );
                    // looks like if this tag is set image stored inverted by Z
                    // no other tags was found to determine orientation (compared with cases without this tag)
                    needInvertZ = spacingZ > 0.0f;
                }
                else
                {
                    spacingZ = float( spacing[2] );
                    needInvertZ = spacingZ < 0.0f;
                }
                data.voxelSize.z = std::abs( spacingZ ) * 1e-3f;
            }
            else
                data.voxelSize.z = data.voxelSize.x;
        }
    }
    else if ( data.dims.x != (int) dims[0] || data.dims.y != (int) dims[1] )
    {
        spdlog::error( "loadSingle: dimensions are inconsistent with other files, file: {}", utf8string( path ) );
        return res;
    }
    if ( gimage.GetPhotometricInterpretation() != gdcm::PhotometricInterpretation::MONOCHROME2 &&
         gimage.GetPhotometricInterpretation() != gdcm::PhotometricInterpretation::MONOCHROME1 )
    {
        spdlog::error( "loadSingle: unexpected PhotometricInterpretation, file: {}", utf8string( path ) );
        spdlog::error( "PhotometricInterpretation: {}", (int)gimage.GetPhotometricInterpretation() );
        return res;
    }

    auto pixelSize = gimage.GetPixelFormat().GetPixelSize();
    // https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_c.8.15.3.10.html
    auto rescaleTypeEl = ir.GetFile().GetDataSet().GetDataElement( gdcm::Keywords::RescaleType::GetTag() );
    if ( !rescaleTypeEl.IsEmpty() )
    {
        std::stringstream ss;
        rescaleTypeEl.GetValue().Print( ss );
        auto rescaleType = ss.str();
        if ( rescaleType != "HU" && rescaleType != "HU_MOD" )
            spdlog::warn( "DICOM is in unknown units: {}", rescaleType );
    }
    double slope = gimage.GetSlope();
    double intercept = gimage.GetIntercept();
    if ( enhanced && slope == 1 && intercept == 0 )
    {
        gdcm::Keywords::RescaleSlope slopeAt = { 1 };
        slopeAt.SetFromDataSet( ds );
        gdcm::Keywords::RescaleIntercept interceptAt = { 0 };
        interceptAt.SetFromDataSet( ds );
        if ( slopeAt.GetValue() != 0 ) // as gdcm, ignore zero slope
            slope = slopeAt.GetValue();
        intercept = interceptAt.GetValue();
    }
    auto scalarType = convertToScalarType( gimage.GetPixelFormat() );
    auto caster = [k = static_cast<float>( slope ),
                   b = static_cast<float>( intercept ),
                   scalarType] ( const char* c ) {
        return visitScalarType( [k, b] ( auto val ) -> float { return k * static_cast<float>( val ) + b; }, scalarType, c );
    };

    std::vector<char> cacheBuffer( gimage.GetBufferLength() );
    if ( !gimage.GetBuffer( cacheBuffer.data() ) )
    {
        spdlog::error( "loadSingle: cannot load data from file: {}", utf8string( path ) );
        return res;
    }

    constexpr bool isSimpleVolumeInput = std::convertible_to<T, SimpleVolume>;
    if constexpr ( isSimpleVolumeInput )
    {
        size_t fulSize = size_t( data.dims.x )*data.dims.y*data.dims.z;
        if ( data.data.size() != fulSize )
            data.data.resize( fulSize );
    }

    auto dimZ = dimsNum == 3 ? dims[2] : 1;
    auto dimXY = dims[0] * dims[1];
    auto dimXYZinv = dimZ * dimXY - dimXY;
    for ( unsigned z = 0; z < dimZ; ++z )
    {
        auto zOffset = z * dimXY;
        auto correctZOffset = needInvertZ ? ( dimXYZinv - zOffset ) : zOffset;

        float* sliceData;
        [[maybe_unused]] SimpleVolume sliceVolume;
        if constexpr ( isSimpleVolumeInput )
        {
            sliceData = data.data.data() + zOffset + offset;
        }
        else
        {
            size_t buffSize = size_t( data.dims.x )*data.dims.y;
            sliceVolume.dims = { (int)dims[0], (int)dims[1], 1 };
            sliceVolume.data.resize( buffSize );
            sliceVolume.voxelSize = data.voxelSize;
            sliceData = sliceVolume.data.data();
        }

        for ( size_t i = 0; i < dimXY; ++i )
        {
            auto f = caster( &cacheBuffer[( correctZOffset + i ) * pixelSize] );
            res.min = std::min( res.min, f );
            res.max = std::max( res.max, f );
            sliceData[i] = f;
        }

        if constexpr ( !isSimpleVolumeInput )
        {
            bool put = false;
            if constexpr ( std::convertible_to<decltype( data ), VdbVolume> )
            {
                if ( !data.data )
                {
                    data.data = simpleVolumeToDenseGrid( sliceVolume );
                    put = true;
                }
            }
            if ( !put )
                putSimpleVolumeInDenseGrid( data.data, Vector3i{ 0, 0, int( (zOffset + offset) / dimXY ) }, sliceVolume );
        }
    }
    res.success = true;

    return res;
}

template <typename T>
Expected<DicomVolumeT<T>> loadDicomFile( const std::filesystem::path& file, const ProgressCallback& cb )
{
    MR_TIMER;
    if ( !reportProgress( cb, 0.0f ) )
        return unexpectedOperationCanceled();

    auto dicomStatus = isDicomFile( file );
    if ( !dicomStatus )
        return unexpected( stringUnsupportedFileFormat() + " for DICOM: " + utf8string( file ) );

    T vol{};
    vol.voxelSize = Vector3f();
    vol.dims.z = 1;
    auto fileRes = loadSingleFile( file, vol, 0 );
    if ( !fileRes.success )
        return unexpected( "loadDicomFile: error load file: " + utf8string( file ) );
    vol.max = fileRes.max;
    vol.min = fileRes.min;

    if constexpr ( std::same_as<T, VdbVolume> )
        openvdb::tools::changeBackground( vol.data->tree(), vol.min );

    DicomVolumeT<T> res;
    res.vol = std::move( vol );
    res.name = utf8string( file.stem() );
    res.xf = fileRes.xf;

    TelemetrySignal( fmt::format( "Open DICOM file {}x{}x{}", res.vol.dims.x, res.vol.dims.y, res.vol.dims.z ) );

    return res;
}

struct LoadSlicesResult
{
    int numLoadedSlices;
    bool cancelCalled;
    std::vector<DCMFileLoadResult> slicesRes;
};

template <typename T>
LoadSlicesResult loadSlices( const std::vector<std::filesystem::path>& files, T& data, unsigned maxNumThreads, const BitSet& presentSlices, const ProgressCallback& cb = {} );

template <>
LoadSlicesResult loadSlices<VdbVolume>( const std::vector<std::filesystem::path>& files, VdbVolume& data,
                                        unsigned maxNumThreads, const BitSet& presentSlices, const ProgressCallback& cb )
{
    bool cancelCalled = false;
    std::vector<DCMFileLoadResult> slicesRes( files.size() - 1 );
    tbb::task_arena limitedArena( maxNumThreads );
    std::atomic<int> numLoadedSlices = 0;
    const auto dimXY = size_t( data.dims.x ) * size_t( data.dims.y );

    // do not call `touchLeaf` for all voxels, because it does not activate touched voxels as `denseFill` do
    // note that changing active state in parallel in general is not safe, so you should have valid state before parallel modification of the grid
    // note that first layer is already loaded
    data.data->denseFill( toVdbBox( Box3i( Vector3i( 0, 0, 1 ), data.dims - Vector3i::diagonal( 1 ) ) ), data.min, true );

    limitedArena.execute( [&]
    {
        tbb::enumerable_thread_specific<VolumeMinMaxAccessor> tls( VolumeMinMaxAccessor{
            { .data = data.data->getAccessor(), .dims = data.dims, .voxelSize = data.voxelSize },
            { data.min, data.max }
        } );

        cancelCalled = !ParallelFor( 0, int( slicesRes.size() ), tls, [&] ( int i, auto& vol )
        {
            slicesRes[i] = loadSingleFile( files[i + 1], vol, ( presentSlices.nthSetBit( i + 1 ) ) * dimXY );
            ++numLoadedSlices;
        }, subprogress( cb, 0.4f, 0.9f ), 1 );
    } );

    openvdb::tools::changeBackground( data.data->tree(), data.min );

    return { numLoadedSlices, cancelCalled, slicesRes };
}

template <>
LoadSlicesResult loadSlices<SimpleVolumeMinMax>( const std::vector<std::filesystem::path>& files, SimpleVolumeMinMax& data,
                                                 unsigned maxNumThreads, const BitSet& presentSlices, const ProgressCallback& cb )
{
    bool cancelCalled = false;
    std::vector<DCMFileLoadResult> slicesRes( files.size() - 1 );
    tbb::task_arena limitedArena( maxNumThreads );
    std::atomic<int> numLoadedSlices = 0;
    const auto dimXY = size_t( data.dims.x ) * size_t( data.dims.y );

    limitedArena.execute( [&]
    {
        cancelCalled = !ParallelFor( 0, int( slicesRes.size() ), [&] ( int i )
        {
            slicesRes[i] = loadSingleFile( files[i + 1], data, ( presentSlices.nthSetBit( i + 1 ) ) * dimXY );
            ++numLoadedSlices;
        }, subprogress( cb, 0.4f, 0.9f ), 1 );
    } );

    return { numLoadedSlices, cancelCalled, slicesRes };
}


class VolumeUpdater
{
public:
    explicit VolumeUpdater( SimpleVolume& vol ):
        a_( vol.data.data() ),
        ind_( vol.dims )
    {}

    explicit VolumeUpdater( VdbVolume& vol ):
        a_( vol.data->getAccessor() ),
        ind_( vol.dims )
    {}

    const float& getValue( const Vector3i& pos ) const
    {
        return std::visit( overloaded{
            [&] ( float* arr ) -> const float& { return arr[ind_.toVoxelId( pos )]; },
            [&] ( const openvdb::FloatGrid::Accessor& acc ) -> const float& { return acc.getValue( toVdb( pos ) ); }
        }, a_ );
    }
    const float& getValue( int x, int y, int z ) const
    {
        return getValue( { x, y, z } );
    }
    const float& getValue( VoxelId flatIndex ) const
    {
        return getValue( ind_.toPos( flatIndex ) );
    }

    void setValue( const Vector3i& pos, float val )
    {
        std::visit( overloaded{
            [&] ( float* arr ) { arr[ind_.toVoxelId( pos )] = val; },
            [&] ( openvdb::FloatGrid::Accessor& acc ) { acc.setValue( toVdb( pos ), val ); }
        }, a_ );
    }
    void setValue( int x, int y, int z, float val )
    {
        setValue( { x, y, z }, val );
    }
    void setValue( VoxelId flatIndex, float val )
    {
        setValue( ind_.toPos( flatIndex ), val );
    }

private:
    std::variant<float*, openvdb::FloatGrid::Accessor> a_;
    VolumeIndexer ind_;
};

struct SeriesInfo
{
    float sliceSize{ 0.0f };
    int numSlices{ 0 };
    BitSet missedSlices;
};

SeriesInfo sortDICOMFiles( std::vector<std::filesystem::path>& files, unsigned maxNumThreads )
{
    SeriesInfo res;

    if ( files.empty() )
        return res;

    std::vector<SliceInfo> zOrder( files.size() );

    tbb::task_arena limitedArena( maxNumThreads );
    limitedArena.execute( [&]
    {
        ParallelFor( files, [&] ( size_t i )
        {
            gdcm::ImageReader ir;
            auto stream = openDicom( files[i] );
            if ( stream )
                ir.SetStream( *stream );
            ir.ReadSelectedTags( {
                gdcm::Keywords::InstanceNumber::GetTag(),
                gdcm::Keywords::ImagePositionPatient::GetTag() } );
            const gdcm::DataSet& ds = ir.GetFile().GetDataSet();

            SliceInfo sl;
            sl.fileNum = (int)i;
            // not gdcm::ImageHelper::GetOriginValue, which reads Enhanced SOP classes only from the functional groups
            gdcm::Keywords::ImagePositionPatient origin = { { 0, 0, 0 } };
            origin.SetFromDataSet( ds );
            sl.z = origin.GetValue( 2 );
            sl.imagePos = { origin.GetValue( 0 ), origin.GetValue( 1 ), origin.GetValue( 2 ) };

            // if Instance Number is available then sort by it
            if( ds.FindDataElement( gdcm::Keywords::InstanceNumber::GetTag() ) )
            {
                const gdcm::DataElement& de = ds.GetDataElement( gdcm::Keywords::InstanceNumber::GetTag() );
                gdcm::Keywords::InstanceNumber at = {0}; // default value if empty
                at.SetFromDataElement( de );
                sl.instanceNum = at.GetValue();
            }
            zOrder[i] = sl;
        } );
    } );

    bool zPosPresent = std::any_of( zOrder.begin(), zOrder.end(), [] ( const SliceInfo& el )
    {
        return el.z != 0.0;
    } );
    if ( !zPosPresent )
    {
        putScanFileNameInZ( files, zOrder );
    }

    sortScansByOrder( files, zOrder );

    if ( zOrder.size() > 1 )
    {
        auto denom = std::max( 1.0f, float( zOrder[1].instanceNum - zOrder[0].instanceNum ) );
        res.sliceSize = float( ( zOrder[1].imagePos - zOrder[0].imagePos ).length() / denom / 1000.0 );
        res.numSlices = zOrder.back().instanceNum - zOrder.front().instanceNum + 1;

        bool needReverse = zOrder[1].imagePos.z < zOrder[0].imagePos.z;

        if ( res.numSlices != 0 )
        {
            res.missedSlices.resize( res.numSlices );

            auto startIN = zOrder[0].instanceNum;
            for ( int i = 1; i < zOrder.size(); ++i )
            {
                auto prevIN = zOrder[i - 1].instanceNum;
                auto diff = zOrder[i].instanceNum - prevIN;
                if ( diff == 1 )
                    continue;
                if ( diff == 0 )
                {
                    res.numSlices = 0;
                    res.missedSlices.clear();
                    break; // non-consistent instances
                }

                int startMissedIndex = ( prevIN - startIN + 1 );
                for ( int j = startMissedIndex; j + 1 < startMissedIndex + diff; ++j )
                    res.missedSlices.set( needReverse ? ( res.numSlices - 1 - j ) : j );
            }
        }

        // if slices go in descending z-order then reverse them
        if ( needReverse )
            std::reverse( files.begin(), files.end() );
    }
    return res;
}

template <typename T>
Expected<DicomVolumeT<T>> loadSingleDicomFolder( std::vector<std::filesystem::path>& files,
                                                 unsigned maxNumThreads, const ProgressCallback& cb )
{
    MR_TIMER;
    if ( !reportProgress( cb, 0.0f ) )
        return unexpectedOperationCanceled();

    if ( files.empty() )
        return unexpected( "loadSingleDicomFolder: there is no dcm file" );

    T data;
    data.voxelSize = Vector3f();
    data.dims = Vector3i::diagonal( 0 );

    if ( files.size() == 1 )
        return loadDicomFile<T>( files[0], subprogress( cb, 0.3f, 1.0f ) );
    auto seriesInfo = sortDICOMFiles( files, maxNumThreads );
    if ( seriesInfo.sliceSize != 0.0f )
        data.voxelSize.z = seriesInfo.sliceSize;

    if ( seriesInfo.numSlices == 0 )
        data.dims.z = ( int )files.size();
    else
        data.dims.z = seriesInfo.numSlices;

    auto firstRes = loadSingleFile( files.front(), data, 0 );
    if ( !firstRes.success )
        return unexpected( "loadSingleDicomFolder: error loading first file \"" + utf8string( files.front() ) + "\"" );
    data.min = firstRes.min;
    data.max = firstRes.max;

    if ( !reportProgress( cb, 0.4f ) )
        return unexpectedOperationCanceled();

    auto presentSlices = seriesInfo.missedSlices;
    presentSlices.resize( data.dims.z );
    presentSlices.flip();

    // other slices
    auto [numLoadedSlices, cancelCalled, slicesRes] = loadSlices( files, data, maxNumThreads, presentSlices, cb );
    if ( cancelCalled )
        return unexpectedOperationCanceled();

    if ( std::none_of( slicesRes.begin(), slicesRes.end(), [] ( const auto& sliceR ) { return sliceR.success; } ) )
        return unexpected( "loadSingleDicomFolder: no slice could be loaded" );

    // fill missed slices
    int missedSlicesNum = int( seriesInfo.missedSlices.count() );
    if ( missedSlicesNum != 0 )
    {
        const size_t dimXY = data.dims.x * data.dims.y;
        int passedSlices = 0;
        int prevPresentSlice = -1;
        for ( auto presentSlice : presentSlices )
        {
            int numMissed = int( presentSlice ) - prevPresentSlice - 1;
            if ( numMissed == 0 )
            {
                prevPresentSlice = int( presentSlice );
                continue;
            }


            auto sb = subprogress( cb,
                0.9f + 0.1f * float( passedSlices ) / float( missedSlicesNum ),
                0.9f + 0.1f * float( passedSlices + numMissed ) / float( missedSlicesNum ) );
            int firstMissed = prevPresentSlice + 1;
            float ratioDenom = 1.0f / float( numMissed + 1 );
            tbb::enumerable_thread_specific<VolumeUpdater> ts( std::ref( data ) );
            cancelCalled = !ParallelFor( firstMissed * dimXY, presentSlice * dimXY, [&] ( size_t i )
            {
                auto& volUpdater = ts.local();
                auto posZ = int( i / dimXY );
                auto zBotDiff = posZ - prevPresentSlice;
                auto botValue = volUpdater.getValue( VoxelId( i - dimXY * zBotDiff ) );
                auto topValue = volUpdater.getValue( VoxelId( i + dimXY * ( int( presentSlice ) - posZ ) ) );
                float ratio = float( zBotDiff ) * ratioDenom;
                volUpdater.setValue( VoxelId( i ), botValue * ( 1.0f - ratio ) + topValue * ratio );
            }, sb );
            if ( cancelCalled )
                break;
            prevPresentSlice = int( presentSlice );
            passedSlices += numMissed;
        }
    }

    if ( cancelCalled )
        return unexpectedOperationCanceled();

    for ( const auto& sliceRes : slicesRes )
    {
        if ( !sliceRes.success )
            return {};
        data.min = std::min( sliceRes.min, data.min );
        data.max = std::max( sliceRes.max, data.max );
    }

    DicomVolumeT<T> res;
    res.vol = std::move( data );
    if ( firstRes.seriesDescription.empty() )
         res.name = utf8string( files.front().parent_path().stem() );
    else
         res.name = firstRes.seriesDescription;
    res.xf = firstRes.xf;

    TelemetrySignal( fmt::format( "Open DICOM folder {}x{}x{}", res.vol.dims.x, res.vol.dims.y, res.vol.dims.z ) );

    return res;
}

using SeriesMap = std::unordered_map<std::string, std::vector<std::filesystem::path>>;

Expected<SeriesMap,std::string> extractDCMSeries( const std::filesystem::path& path,
    const ProgressCallback& cb )
{
    std::error_code ec;
    if ( !std::filesystem::is_directory( path, ec ) )
        return unexpected( "extractDCMSeries: path is not directory" );

    int filesNum = 0;
    std::vector<std::filesystem::path> files;
    for ( auto entry : Directory{ path, ec } )
    {
        if ( entry.is_regular_file( ec ) )
            ++filesNum;
    }

    std::unordered_map<std::string, std::vector<std::filesystem::path>> seriesMap;
    int fCounter = 0;
    for ( auto entry : Directory{ path, ec } )
    {
        ++fCounter;
        auto filePath = entry.path();
        std::string uid;
        if ( entry.is_regular_file( ec ) && isDicomFile( filePath, &uid ) )
            seriesMap[uid].push_back( filePath );
        if ( !reportProgress( cb, float( fCounter ) / float( filesNum ) ) )
            return unexpectedOperationCanceled();
    }

    if ( seriesMap.empty() )
        return unexpected( "No dcm series in folder: " + utf8string( path ) );

    return seriesMap;
}

template <typename T>
std::vector<Expected<DicomVolumeT<T>>> loadDicomsFolder( const std::filesystem::path& path,
                                                        unsigned maxNumThreads, const ProgressCallback& cb )
{
    auto seriesMap = extractDCMSeries( path, subprogress( cb, 0.0f, 0.3f ) );
    if ( !seriesMap.has_value() )
        return { unexpected( std::move( seriesMap.error() ) ) };

    int seriesCounter = 0;
    auto seriesNum = seriesMap->size();
    std::vector<Expected<DicomVolumeT<T>>> res;
    for ( auto& [uid, series] : *seriesMap )
    {
        res.push_back( loadSingleDicomFolder<T>( series, maxNumThreads,
            subprogress( cb,
                0.3f + 0.7f * float( seriesCounter ) / float( seriesNum ),
                0.3f + 0.7f * float( seriesCounter + 1 ) / float( seriesNum ) ) ) );

        ++seriesCounter;
        if ( !res.back().has_value() && res.back().error() == stringOperationCanceled() )
            return { unexpectedOperationCanceled() };
    }
    return res;
}

template <typename T>
Expected<DicomVolumeT<T>> loadDicomFolder( const std::filesystem::path& path, unsigned maxNumThreads /*= 4*/, const ProgressCallback& cb /*= {} */ )
{
    auto seriesMap = extractDCMSeries( path, subprogress( cb, 0.0f, 0.3f ) );
    if ( !seriesMap.has_value() )
        return unexpected( std::move( seriesMap.error() ) );

    return loadSingleDicomFolder<T>( seriesMap->begin()->second, maxNumThreads, subprogress( cb, 0.3f, 1.0f ) );
}

} // anonymous namespace

DicomStatus isDicomFile( const std::filesystem::path& path, std::string* seriesUid, Vector3i* outDims )
{
    auto stream = openDicom( path );
    if ( !stream )
        return DicomStatusEnum::Invalid;

    gdcm::ImageReader ir;
    ir.SetStream( *stream );
    if ( !ir.CanRead() )
        return DicomStatusEnum::Invalid;
    // we read these tags to be able to determine whether this file is dicom dir or image
    auto tags = {
        gdcm::Tag( 0x0002, 0x0002 ), // media storage
        gdcm::Tag( 0x0008, 0x0016 ), // media storage
        gdcm::Keywords::PhotometricInterpretation::GetTag(),
        gdcm::Keywords::ImagePositionPatient::GetTag(), // is for image origin in mm,
        gdcm::Keywords::SeriesInstanceUID::GetTag(),
        gdcm::Tag( 0x0028, 0x0010 ),gdcm::Tag( 0x0028, 0x0011 ),gdcm::Tag( 0x0028, 0x0008 )}; // is for dimensions
    if ( !ir.ReadSelectedTags( tags ) )
        return { DicomStatusEnum::Unsupported, "missing required tag" };
    gdcm::MediaStorage ms;
    ms.SetFromFile( ir.GetFile() );

    // skip unsupported media storage
    if ( ms == gdcm::MediaStorage::MediaStorageDirectoryStorage || ms == gdcm::MediaStorage::BasicTextSR )
    {
        spdlog::warn( "DICOM file {} has unsupported media storage {}", utf8string( path ), (int)ms );
        return { DicomStatusEnum::Unsupported, "unsupported media storage" };
    }

    if ( ms == gdcm::MediaStorage::SecondaryCaptureImageStorage )
    {
        spdlog::warn( "DICOM file {} has media storage type: SecondaryCaptureImageStorage, which may not be fully supported" );
    }

    // unfortunatly gdcm::ImageHelper::GetPhotometricInterpretationValue returns something even if no data in the file
    if ( !gdcm::ImageHelper::GetPointerFromElement( gdcm::Keywords::PhotometricInterpretation::GetTag(), ir.GetFile() ) )
    {
        spdlog::warn( "DICOM file {} does not have Photometric Interpretation", utf8string( path ) );
        return { DicomStatusEnum::Unsupported, "missing photometric interpretation" };
    }

    auto photometric = gdcm::ImageHelper::GetPhotometricInterpretationValue( ir.GetFile() );
    if ( photometric != gdcm::PhotometricInterpretation::MONOCHROME2 &&
         photometric != gdcm::PhotometricInterpretation::MONOCHROME1 )
    {
        spdlog::warn( "DICOM file {} has Photometric Interpretation other than Monochrome", utf8string( path ) );
        return { DicomStatusEnum::Unsupported, "unsupported photometric interpretation" };
    }

    auto dims = gdcm::ImageHelper::GetDimensionsValue( ir.GetFile() );
    if ( dims.size() != 3 )
    {
        spdlog::warn( "DICOM file {} has Dimensions Value other than 3", utf8string( path ) );
        return { DicomStatusEnum::Unsupported, "unsupported dimensionality" };
    }
    if ( outDims )
    {
        (*outDims)[0] = dims[0];
        (*outDims)[1] = dims[1];
        (*outDims)[2] = dims[2];
    }

    if ( seriesUid )
    {
        const auto& ds = ir.GetFile().GetDataSet();
        if ( ds.FindDataElement( gdcm::Keywords::SeriesInstanceUID::GetTag() ) )
        {
            const auto& de = ds.GetDataElement( gdcm::Keywords::SeriesInstanceUID::GetTag() );
            gdcm::Keywords::SeriesInstanceUID uid;
            uid.SetFromDataElement( de );
            auto uidVal = uid.GetValue();
            *seriesUid = uidVal;
        }
    }

    return DicomStatusEnum::Ok;
}

bool isDicomFolder( const std::filesystem::path& dirPath )
{
    std::error_code ec;
    for ( const auto& entry : Directory { dirPath, ec } )
    {
        if ( entry.is_regular_file( ec ) || entry.is_symlink( ec ) )
        {
            const auto& path = entry.path();
            const auto ext = toLower( utf8string( path.extension() ) );
            if ( VoxelsLoad::isDicomFile( path ) )
                return true;
        }
    }
    return false;
}

std::vector<std::filesystem::path> findDicomFoldersRecursively( const std::filesystem::path& path )
{
    std::vector<std::filesystem::path> res;
    std::error_code ec;
    for ( auto entry : DirectoryRecursive{ path, ec } )
    {
        if ( entry.is_directory() && isDicomFolder( entry.path() ) )
            res.push_back( entry.path() );
    }
    return res;
}

std::vector<Expected<DicomVolumeAsVdb>> loadDicomsFolderTreeAsVdb( const std::filesystem::path& path, unsigned maxNumThreads, const ProgressCallback& cb )
{
    MR_TIMER;
    std::vector<Expected<DicomVolumeAsVdb>> res;
    auto tryLoadDir = [&]( const std::filesystem::path& dir )
    {
        auto loadRes = loadDicomsFolderAsVdb( dir, maxNumThreads, cb );
        if ( loadRes.size() == 1 && !loadRes[0].has_value() && loadRes[0].error() == stringOperationCanceled() )
            return false;

        res.insert( res.end(), std::make_move_iterator( loadRes.begin() ), std::make_move_iterator( loadRes.end() ) );

        return true;
    };
    if ( !tryLoadDir( path ) )
        return { unexpectedOperationCanceled() };

    std::error_code ec;
    for ( auto entry : DirectoryRecursive{ path, ec } )
    {
        if ( entry.is_directory( ec ) && !tryLoadDir( entry ) )
            break;
    }
    return res;
}

Expected<std::shared_ptr<ObjectVoxels>> createObjectVoxels( const DicomVolumeAsVdb & dcm, const ProgressCallback & cb )
{
    MR_TIMER;
    std::shared_ptr<ObjectVoxels> obj = std::make_shared<ObjectVoxels>();
    obj->setName( dcm.name );
    obj->construct( dcm.vol );

    auto bins = obj->histogram().getBins();
    auto minMax = obj->histogram().getBinMinMax( bins.size() / 3 );
    auto isoRes = obj->setIsoValue( minMax.first, cb );
    if ( !isoRes )
        return unexpected( std::move( isoRes.error() ) );

    obj->select( true );
    auto xf = dcm.xf;
    xf.b /= 1000.f; // image position is in millimeters, convert it in meters as voxel size
    obj->setXf( xf );

    reportProgress( cb, 1.f );

    return obj;
}

Expected<LoadedObjects> makeObjectVoxelsFromDicomFolder( const std::filesystem::path& folder, const ProgressCallback& callback )
{
    MR_TIMER;
    LoadedObjects res;
    auto loaded = loadDicomsFolder<VdbVolume>( folder, 4, subprogress( callback, 0.0f, 0.7f ) );
    auto sc = subprogress( callback, 0.7f, 1.f );
    for ( size_t i = 0; i < loaded.size(); ++i )
    {
        if ( auto obj = loaded[i].and_then( [] ( const DicomVolumeAsVdb& vdb ) { return createObjectVoxels( vdb ); } ) )
            res.objs.push_back( std::move( *obj ) );
        else
            res.warnings += fmt::format( "Failed to load some voxel objects: {}\n", obj.error() );
    }
    res.lengthUnit = LengthUnit::meters;

    return res;
}

static Expected<LoadedObjects> makeObjectVoxelsFromDicomFile( const std::filesystem::path& file, const ProgressCallback& callback )
{
    return makeObjectFromVoxelsFile( file, callback ).transform( [] ( LoadedObjects&& res )
    {
        res.lengthUnit = LengthUnit::meters;
        return std::move( res );
    } );
}

Expected<DicomVolume> loadDicomFolder( const std::filesystem::path& path, unsigned maxNumThreads, const ProgressCallback& cb )
{
    return loadDicomFolder<SimpleVolumeMinMax>( path, maxNumThreads, cb );
}

Expected<DicomVolumeAsVdb> loadDicomFolderAsVdb( const std::filesystem::path& path, unsigned maxNumThreads, const ProgressCallback& cb )
{
    return loadDicomFolder<VdbVolume>( path, maxNumThreads, cb );
}

Expected<DicomVolume> loadDicomFile( const std::filesystem::path& file, const ProgressCallback& cb )
{
    return loadDicomFile<SimpleVolumeMinMax>( file, cb );
}

Expected<DicomVolumeAsVdb> loadDicomFileAsVdb( const std::filesystem::path& file, const ProgressCallback& cb )
{
    return loadDicomFile<VdbVolume>( file, cb );
}

std::vector<Expected<DicomVolume>>      loadDicomsFolder( const std::filesystem::path& path, unsigned maxNumThreads, const ProgressCallback& cb )
{
    return loadDicomsFolder<SimpleVolumeMinMax>( path, maxNumThreads, cb );
}

std::vector<Expected<DicomVolumeAsVdb>> loadDicomsFolderAsVdb( const std::filesystem::path& path, unsigned maxNumThreads, const ProgressCallback& cb )
{
    return loadDicomsFolder<VdbVolume>( path, maxNumThreads, cb );
}

MR_ON_INIT
{
    setVoxelsLoader(
        cDicomFilter,
        []( const std::filesystem::path& path, const ProgressCallback& cb )
        {
            return loadDicomFileAsVdb( path, cb ).transform(
                []( DicomVolumeAsVdb&& r )
                {
                    std::vector<VdbVolume> ret;
                    ret.push_back( std::move( r.vol ) ); // Not using `return std::vector{ std::move( r.vdbVolume ) }` because that would always copy `v`.
                    return ret;
                }
            );
        }
    );
    ObjectLoad::setObjectLoader( cDicomFilter, makeObjectVoxelsFromDicomFile );
};

} // namespace VoxelsLoad

namespace VoxelsSave
{

Expected<void> toDicom( const VdbVolume& vdbVolume, const std::filesystem::path& path, ProgressCallback cb )
{
    MinMaxf sourceScale{ vdbVolume.min, vdbVolume.max };
    auto simpleVolume = vdbVolumeToSimpleVolumeU16( vdbVolume, {}, { sourceScale }, subprogress( cb, 0.f, 0.5f ) );
    if ( simpleVolume )
        return toDicom( *simpleVolume, path, sourceScale, subprogress( cb, 0.5f, 1.f ) );
    else
        return unexpected( simpleVolume.error() );
}

template <typename T>
Expected<void> toDicom( const VoxelsVolume<Vector<T,VoxelId>>& volume, const std::filesystem::path& path, const std::optional<MinMaxf>& sourceScale, const ProgressCallback& cb )
{
    if ( !reportProgress( cb, 0.0f ) )
        return unexpectedOperationCanceled();

    auto [gdcmScalar, gdcmTag] = MR::VoxelsLoad::getGDCMTypeAndTag<T>();

    gdcm::ImageWriter iw;
    auto& image = iw.GetImage();
    image.SetNumberOfDimensions( 3 );
    image.SetDimension( 0, volume.dims.x );
    image.SetDimension( 1, volume.dims.y );
    image.SetDimension( 2, volume.dims.z );
    image.SetPixelFormat( gdcm::PixelFormat( gdcmScalar ) );
    image.SetPhotometricInterpretation( gdcm::PhotometricInterpretation::MONOCHROME2 );
    image.SetSpacing( 0, volume.voxelSize.x * 1000.f );
    image.SetSpacing( 1, volume.voxelSize.y * 1000.f );
    image.SetSpacing( 2, volume.voxelSize.z * 1000.f );
    if ( sourceScale )
    {
        const double invK = ( sourceScale->max - sourceScale->min ) / ( std::numeric_limits<T>::max() - std::numeric_limits<T>::min() );
        const double b = sourceScale->min + invK * std::numeric_limits<T>::min();
        image.SetSlope( invK );
        image.SetIntercept( b );

        gdcm::MediaStorage ms( gdcm::MediaStorage::EnhancedCTImageStorage );
        const char* msstr = ms.GetString();
        gdcm::DataElement de( gdcm::Keywords::MediaStorageSOPClassUID::GetTag() );  // MediaStorageSOPClassUID
        de.SetByteValue( msstr, static_cast<uint32_t>( strlen( msstr ) ) );
        de.SetVR( gdcm::VR::UI );
        iw.GetFile().GetHeader().Replace( de );

        // Also set the SOP Class UID in the DataSet (0008,0016)
        gdcm::DataElement sopde( gdcm::Keywords::SOPClassUID::GetTag() );
        sopde.SetByteValue( msstr, static_cast<uint32_t>( strlen( msstr ) ) );
        sopde.SetVR( gdcm::VR::UI );
        iw.GetFile().GetDataSet().Replace( sopde );
    }

    gdcm::DataElement data( gdcmTag );
    // copies full volume
    data.SetByteValue( reinterpret_cast<const char*>( volume.data.data() ), ( uint32_t )volume.data.size() * sizeof( T ) );
    if ( !reportProgress( cb, 0.5f ) )
        return unexpectedOperationCanceled();
    image.SetDataElement( data );

    iw.SetImage( image );

    gdcm::Anonymizer anon;
    anon.SetFile( iw.GetFile() );
    anon.Replace( gdcm::Keywords::PhotometricInterpretation::GetTag(), "MONOCHROME2" );

    std::ofstream fout( path, std::ios_base::binary );
    iw.SetStream( fout );
    if ( !fout || !iw.Write() )
        return unexpected( "Cannot write DICOM file" );

    return {};
}

template Expected<void> toDicom<uint16_t>( const SimpleVolumeU16& volume, const std::filesystem::path& path, const std::optional<MinMaxf>& sourceScale, const ProgressCallback& cb );

MR_ON_INIT
{
    setVoxelsSaver( cDicomFilter, toDicom );
    /* additionally register the general saver as an object saver for this format */
    ObjectSave::setObjectSaver( cDicomFilter, saveObjectVoxelsToFile );
};

} // namespace VoxelsSave

} // namespace MR
#endif
