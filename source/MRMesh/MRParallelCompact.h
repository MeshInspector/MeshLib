#pragma once

#include "MRBitSet.h"
#include "MRParallelFor.h"
#include "MRTimer.h"
#include "MRVector.h"
#include <algorithm>
#include <bit>
#include <cassert>
#include <span>
#include <utility>

namespace MR
{

/// moves all elements with set bits in \p keep into the first keep.count() positions in parallel, as a faster alternative of std::partition:
/// the elements with set bits located at or after keep.count() are moved in their order into the positions with not-set bits before keep.count(),
/// the elements with set bits located before keep.count() are not touched, so the relative order of all kept elements is not preserved;
/// the elements at or after keep.count() are left in valid but unspecified (moved-from or original) state
/// \param keep must have the same size as \p elems
/// \return keep.count(), the number of kept elements
template <typename T>
size_t parallelCompact( std::span<T> elems, const BitSet & keep )
{
    MR_TIMER;
    const size_t n = elems.size();
    assert( keep.size() == n );
    const size_t numKeep = keep.count();
    if ( numKeep == n )
        return numKeep;

    constexpr size_t B = BitSet::bits_per_block;
    const auto & blocks = keep.bits();
    // the bits of given block of keep (or of its complement) at positions in [from, to)
    auto block = [&]( size_t b, bool ones, size_t from, size_t to )
    {
        auto w = ones ? blocks[b] : ~blocks[b];
        const size_t b0 = b * B;
        if ( from > b0 )
            w &= ~BitSet::block_type{} << ( from - b0 );
        if ( to < b0 + B )
            w &= ( BitSet::block_type( 1 ) << ( to - b0 ) ) - 1;
        return w;
    };

    // holes are not kept elements before numKeep, movers are kept elements at or after it: the i-th mover goes to the i-th hole;
    // count them per chunk, a chunk consists of whole blocks
    constexpr size_t cChunk = size_t( 1 ) << 16;
    static_assert( cChunk % B == 0 );
    const size_t numChunks = ( n + cChunk - 1 ) / cChunk;
    // holes[c] and movers[c] are the numbers of holes and movers in all chunks before c
    Vector<size_t> holes( numChunks + 1, 0 ), movers( numChunks + 1, 0 );
    ParallelFor( size_t( 0 ), numChunks, [&]( size_t c )
    {
        const size_t beg = c * cChunk, end = std::min( n, beg + cChunk );
        // not-set bits in [beg, numKeep)
        if ( beg < numKeep )
        {
            const size_t len = std::min( end, numKeep ) - beg;
            holes[c + 1] = len - keep.countInRange( beg, len );
        }
        // set bits in [numKeep, end)
        if ( end > numKeep )
        {
            const size_t from = std::max( beg, numKeep );
            movers[c + 1] = keep.countInRange( from, end - from );
        }
    } );
    for ( size_t c = 0; c < numChunks; ++c )
    {
        holes[c + 1] += holes[c];
        movers[c + 1] += movers[c];
    }
    assert( holes.back() == movers.back() );

    // every chunk fills its holes, different chunks take different movers
    ParallelFor( size_t( 0 ), numChunks, [&]( size_t c )
    {
        if ( holes[c] == holes[c + 1] )
            return;
        // the chunk containing the mover for the first hole of this chunk
        const size_t t = size_t( std::upper_bound( movers.begin(), movers.end(), holes[c] ) - movers.begin() ) - 1;
        // the number of movers to skip in that chunk
        size_t skip = holes[c] - movers[t];
        size_t from = std::max( t * cChunk, numKeep ); // the first position of not yet skipped movers
        size_t mb = from / B; // the block of the current mover
        // skip whole blocks of movers
        for ( auto cnt = keep.countInRange( from, ( mb + 1 ) * B - from ); skip >= cnt; cnt = keep.countInRange( from, B ) )
        {
            skip -= cnt;
            from = ++mb * B;
        }
        auto mw = block( mb, true, from, n ); // not yet used movers in the block
        for ( ; skip > 0; --skip )
            mw &= mw - 1;

        const size_t beg = c * cChunk, end = std::min( { n, beg + cChunk, numKeep } );
        for ( size_t b = beg / B; b * B < end; ++b )
        {
            for ( auto w = block( b, false, b * B, end ); w; w &= w - 1 )
            {
                while ( !mw )
                {
                    ++mb;
                    mw = block( mb, true, mb * B, n );
                }
                elems[b * B + (size_t)std::countr_zero( w )] = std::move( elems[mb * B + (size_t)std::countr_zero( mw )] );
                mw &= mw - 1;
            }
        }
    } );
    return numKeep;
}

} //namespace MR
