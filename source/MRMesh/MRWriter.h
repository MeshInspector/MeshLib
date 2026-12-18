#pragma once

namespace MR
{

/// the purpose of this struct is to invalidate object cache in its destructor
template<class T>
struct [[deprecated( "call invalidateCaches() directly, preferably before the changes" )]] Writer
{
    T & obj;
    Writer( T & o ) : obj( o ) { }
    ~Writer() { obj.invalidateCaches(); }
};

/// deprecated, call obj.invalidateCaches() directly
#define MR_WRITER( obj ) MR::Writer _writer( obj );

} //namespace MR
