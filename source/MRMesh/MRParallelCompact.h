#pragma once

#include "MRBitSet.h"
#include "MRParallelFor.h"
#include "MRTimer.h"
#include "MRVector.h"
#include <algorithm>
#include <bit>
#include <cassert>
#include <utility>

namespace MR
{

/// moves all elements with set bits in \p keep into the first keep.count() positions in parallel,
/// like std::remove_if but without preserving the order of kept elements:
/// the elements with set bits located at or after keep.count() are moved in their order into the positions with not-set bits before keep.count(),
/// the elements with set bits located before keep.count() are not touched;
/// the elements at or after keep.count() are left in valid but unspecified (moved-from or original) state
/// \param elems the array of keep.size() elements
/// \return keep.count(), the number of kept elements
template <typename T>
size_t parallelCompact( T * elems, const BitSet & keep )
{
    MR_TIMER;
    const size_t n = keep.size();
    assert( elems || n == 0 );

    constexpr size_t B = BitSet::bits_per_block;
    // a chunk consists of whole blocks
    constexpr size_t cChunk = size_t( 1 ) << 16;
    static_assert( cChunk % B == 0 );
    const size_t numChunks = ( n + cChunk - 1 ) / cChunk;
    // kept[c] is the number of set bits in all chunks before c
    Vector<size_t> kept( numChunks + 1, 0 );
    ParallelFor( size_t( 0 ), numChunks, [&]( size_t c )
    {
        kept[c + 1] = keep.countInRange( c * cChunk, cChunk );
    } );
    for ( size_t c = 0; c < numChunks; ++c )
        kept[c + 1] += kept[c];
    const size_t numKeep = kept.back();
    if ( numKeep == n )
        return numKeep;

    // holes are not-set bits before numKeep, movers are set bits at or after it: the i-th mover goes to the i-th hole;
    // the number of set bits before numKeep, so the i-th mover is (keptBefore + i)-th set bit
    const size_t lastChunk = numKeep / cChunk; // the chunk containing the position numKeep
    const size_t keptBefore = kept[lastChunk] + keep.countInRange( lastChunk * cChunk, numKeep - lastChunk * cChunk );
    if ( keptBefore == numKeep )
        return numKeep; // no holes

    const auto & blocks = keep.bits();
    // every chunk fills its holes, different chunks take different movers
    ParallelFor( size_t( 0 ), ( numKeep + cChunk - 1 ) / cChunk, [&]( size_t c )
    {
        const size_t beg = c * cChunk, end = std::min( beg + cChunk, numKeep );
        const size_t keptInChunk = ( c == lastChunk ? keptBefore : kept[c + 1] ) - kept[c]; // set bits in [beg, end)
        if ( keptInChunk == end - beg )
            return; // no holes in this chunk
        // the mover for the first hole of this chunk is r-th set bit, where (beg - kept[c]) is the number of holes before this chunk
        const size_t r = keptBefore + beg - kept[c];
        assert( r < numKeep );
        // the chunk containing that mover: kept[t] <= r < kept[t + 1]
        const size_t t = size_t( std::upper_bound( kept.begin(), kept.end(), r ) - kept.begin() ) - 1;
        // the number of set bits to skip from the beginning of that chunk
        size_t skip = r - kept[t];
        size_t mb = t * cChunk / B; // the block of the current mover
        // skip whole blocks
        for ( auto cnt = keep.countInRange( mb * B, B ); skip >= cnt; cnt = keep.countInRange( mb * B, B ) )
        {
            skip -= cnt;
            ++mb;
        }
        auto mw = blocks[mb]; // not yet used movers in the block, all bits after keep.size() are not-set
        for ( ; skip > 0; --skip )
            mw &= mw - 1;

        for ( size_t b = beg / B; b * B < end; ++b )
        {
            auto w = ~blocks[b]; // not yet filled holes in the block
            if ( end < b * B + B )
                w &= ( BitSet::block_type( 1 ) << ( end - b * B ) ) - 1;
            for ( ; w; w &= w - 1 )
            {
                while ( !mw )
                    mw = blocks[++mb];
                elems[b * B + (size_t)std::countr_zero( w )] = std::move( elems[mb * B + (size_t)std::countr_zero( mw )] );
                mw &= mw - 1;
            }
        }
    } );
    return numKeep;
}

} //namespace MR
