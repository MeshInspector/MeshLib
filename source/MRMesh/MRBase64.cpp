#include "MRBase64.h"
#include "MRTimer.h"
#include <boost/archive/iterators/binary_from_base64.hpp>
#include <boost/archive/iterators/base64_from_binary.hpp>
#include <boost/archive/iterators/transform_width.hpp>
#include <boost/algorithm/string.hpp>
#include <algorithm>

namespace MR
{

std::string encode64( const std::uint8_t * data, size_t size ) 
{
    MR_TIMER;
    using namespace boost::archive::iterators;
    using It = base64_from_binary<transform_width<const std::uint8_t *, 6, 8>>;
    auto tmp = std::string( It( data ), It( data + size ) );
    tmp.append( ( 3 - size % 3 ) % 3, '=' );
    return tmp;
}

bool isBase64( const std::string &val )
{
    size_t size = val.size();
    while ( size > 0 && val.size() - size < 2 && val[size - 1] == '=' )
        --size;
    if ( size < val.size() ? val.size() % 4 != 0 : size % 4 == 1 )
        return false;
    return std::all_of( val.begin(), val.begin() + size, [] ( char c )
    {
        return ( c >= 'A' && c <= 'Z' ) || ( c >= 'a' && c <= 'z' ) || ( c >= '0' && c <= '9' ) || c == '+' || c == '/';
    } );
}

std::vector<std::uint8_t> decode64( const std::string &val )
{
    MR_TIMER;
    using namespace boost::archive::iterators;
    using It = transform_width<binary_from_base64<std::string::const_iterator>, 8, 6>;
    #pragma warning(push)
        #pragma warning(disable:4127)
        auto res = std::vector<std::uint8_t>( It( begin( val ) ), It( end( val ) ) );
    #pragma warning(pop)
    // remove padding zeros
    if ( !res.empty() && !val.empty() && val.back() == '=' )
        res.pop_back();
    if ( !res.empty() && val.size() >= 2 && val[val.size() - 2] == '=' )
        res.pop_back();
    return res;
}

} //namespace MR
