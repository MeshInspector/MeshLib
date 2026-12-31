#include "MRMeshTopology.h"
#include "MRMeshBuilderTypes.h"
#include "MRRingIterator.h"
#include "MRRegionBoundary.h"
#include "MREdgeIterator.h"
#include "MREdgePaths.h"
#include "MRBuffer.h"
#include "MRMapEdge.h"
#include "MRNoDefInit.h"
#include "MRTimer.h"
#include "MRBitSetParallelFor.h"
#include "MRParallelFor.h"
#include "MRProgressReadWrite.h"
#include "MRGridSettings.h"
#include "MRIOParsing.h"
#include "MRPartMappingAdapters.h"
#include "MRPrefetch.h"
#include <array>
#include <atomic>
#include <bit>
#include <initializer_list>
#include <istream>
#include <numeric>
#include <ostream>

namespace MR
{

void MeshTopology::vertResize( size_t newSize )
{
    if ( edgePerVertex_.size() >= newSize )
        return;
    edgePerVertex_.resize( newSize );
    if ( updateValids_ )
        validVerts_.resize( newSize );
}

void MeshTopology::vertResizeWithReserve( size_t newSize )
{
    if ( edgePerVertex_.size() >= newSize )
        return;
    edgePerVertex_.resize( newSize );
    if ( updateValids_ )
        validVerts_.resize( newSize );
}

void MeshTopology::faceResize( size_t newSize )
{
    if ( edgePerFace_.size() >= newSize )
        return;
    edgePerFace_.resize( newSize );
    if ( updateValids_ )
        validFaces_.resize( newSize );
}

void MeshTopology::faceResizeWithReserve( size_t newSize )
{
    if ( edgePerFace_.size() >= newSize )
        return;
    edgePerFace_.resize( newSize );
    if ( updateValids_ )
        validFaces_.resize( newSize );
}

EdgeId MeshTopology::makeEdge()
{
    assert( edges_.size() % 2 == 0 );
    EdgeId he0( int( edges_.size() ) );
    EdgeId he1( int( edges_.size() + 1 ) );

    HalfEdgeRecord d0;
    d0.next = d0.prev = he0;
    edges_.push_back( d0 );

    HalfEdgeRecord d1;
    d1.next = d1.prev = he1;
    edges_.push_back( d1 );

    return he0;
}

EdgeId MeshTopology::makeEdges( int num )
{
    assert( num >= 0 );
    assert( edges_.size() % 2 == 0 );
    const EdgeId first( int( edges_.size() ) );
    const auto newSize = edges_.size() + 2 * size_t( num );
    edges_.resizeNoInit( newSize, ReserveMode::Grow ); // not to reallocate on every call
    for ( auto e = first; e < edges_.endId(); ++e )
    {
        auto& r = edges_[e];
        r.next = r.prev = e;
        r.org = {};
        r.left = {};
    }
    return first;
}

bool MeshTopology::isLoneEdge( EdgeId a ) const
{
    assert( a.valid() );
    if ( a >= edges_.size() )
        return true;
    auto & adata = edges_[a];
    if ( adata.left.valid() || adata.org.valid() || adata.next != a || adata.prev != a )
        return false;

    auto b = a.sym();
    auto & bdata = edges_[b];
    if ( bdata.left.valid() || bdata.org.valid() || bdata.next != b || bdata.prev != b )
        return false;

    return true;
}

UndirectedEdgeId MeshTopology::lastNotLoneUndirectedEdge() const
{
    assert( edges_.size() % 2 == 0 );
    for ( UndirectedEdgeId i{ (int)undirectedEdgeSize() - 1 }; i.valid(); --i )
    {
        if ( !isLoneEdge( i ) )
            return i;
    }
    return {};
}

void MeshTopology::excludeLoneEdges( UndirectedEdgeBitSet & edges ) const
{
    MR_TIMER;
    for ( auto ue : edges )
        if ( isLoneEdge( ue ) )
            edges.reset( ue );
}

size_t MeshTopology::computeNotLoneUndirectedEdges() const
{
    MR_TIMER;

    return parallel_reduce( tbb::blocked_range( 0_ue, UndirectedEdgeId{ undirectedEdgeSize() } ), size_t(0),
    [&] ( const auto & range, size_t curr )
    {
        for ( UndirectedEdgeId ue = range.begin(); ue < range.end(); ++ue )
        {
            if ( !isLoneEdge( ue ) )
                ++curr;
        }
        return curr;
    },
    [] ( auto a, auto b ) { return a + b; } );
}

UndirectedEdgeBitSet MeshTopology::findNotLoneUndirectedEdges() const
{
    MR_TIMER;

    UndirectedEdgeBitSet res( undirectedEdgeSize() );
    BitSetParallelForAll( res, [&]( UndirectedEdgeId ue )
    {
        if ( !isLoneEdge( ue ) )
            res.set( ue );
    } );
    return res;
}

size_t MeshTopology::heapBytes() const
{
    return
        edges_.heapBytes() +
        edgePerVertex_.heapBytes() +
        validVerts_.heapBytes() +
        edgePerFace_.heapBytes() +
        validFaces_.heapBytes();
}

void MeshTopology::shrinkToFit()
{
    MR_TIMER;
    edges_.shrink_to_fit();
    edgePerVertex_.shrink_to_fit();
    validVerts_.shrink_to_fit();
    edgePerFace_.shrink_to_fit();
    validFaces_.shrink_to_fit();
}

void MeshTopology::clear()
{
    edges_.clear();
    edgePerVertex_.clear();
    validVerts_.clear();
    edgePerFace_.clear();
    validFaces_.clear();
    numValidVerts_ = 0;
    numValidFaces_ = 0;
    updateValids_ = true;
}

void MeshTopology::splice( EdgeId a, EdgeId b )
{
    assert( a.valid() && b.valid() );
    if ( a == b )
        return;

    auto & aData = edges_[a];
    auto & aNextData = edges_[next( a )];
    auto & bData = edges_[b];
    auto & bNextData = edges_[next( b )];

    bool wasSameOriginId = aData.org == bData.org;
    assert( wasSameOriginId || !aData.org.valid() || !bData.org.valid() );

    bool wasSameLeftId = aData.left == bData.left;
    assert( wasSameLeftId || !aData.left.valid() || !bData.left.valid() );

    if ( !wasSameOriginId )
    {
        if ( aData.org.valid() )
            setOrg_( b, aData.org );
        else if ( bData.org.valid() )
            setOrg_( a, bData.org );
    }

    if ( !wasSameLeftId )
    {
        if ( aData.left.valid() )
            setLeft_( b, aData.left );
        else if ( bData.left.valid() )
            setLeft_( a, bData.left );
    }

    std::swap( aData.next, bData.next );
    std::swap( aNextData.prev, bNextData.prev );

    if ( wasSameOriginId && bData.org.valid() )
    {
        setOrg_( b, VertId() );
        // no walk over the remaining ring: in parallel decimation, other threads can change its edges from other parts
        if ( auto & ev = edgePerVertex_[aData.org]; edges_[ev].org != aData.org )
            ev = a; // ev was in the detached ring
    }

    if ( wasSameLeftId && bData.left.valid() )
    {
        setLeft_( b, FaceId() );
        if ( auto & ef = edgePerFace_[aData.left]; edges_[ef].left != aData.left )
            ef = a; // ef was in the detached ring
    }
}

EdgeId MeshTopology::collapseEdge( const EdgeId e, const std::function<void( EdgeId del, EdgeId rem )> & onEdgeDel )
{
    auto delEdge = [&]( EdgeId del )
    {
        assert( del );
        if ( onEdgeDel )
            onEdgeDel( del, {} );
    };
    auto replaceEdge = [&]( EdgeId del, EdgeId rem )
    {
        assert( del && rem );
        if ( onEdgeDel )
            onEdgeDel( del, rem );
    };

    setLeft( e, FaceId() );
    setLeft( e.sym(), FaceId() );

    delEdge( e );

    if ( next( e ) == e )
    {
        setOrg( e, VertId() );
        const EdgeId b = prev( e.sym() );
        if ( b == e.sym() )
            setOrg( e.sym(), VertId() );
        else
            splice( b, e.sym() );

        assert( isLoneEdge( e ) );
        return EdgeId();
    }

    setOrg( e.sym(), VertId() );

    const EdgeId ePrev = prev( e );
    const EdgeId eNext = next( e );
    if ( ePrev != e )
        splice( ePrev, e );

    const EdgeId a = next( e.sym() );
    if ( a == e.sym() )
    {
        assert( isLoneEdge( e ) );
        return ePrev != e ? ePrev : EdgeId();
    }
    const EdgeId b = prev( e.sym() );

    splice( b, e.sym() );
    assert( isLoneEdge( e ) );

    assert( next( b ) == a );
    assert( next( ePrev ) == eNext );
    splice( b, ePrev );
    assert( next( b ) == eNext );
    assert( next( ePrev ) == a );

    if ( next( a.sym() ) == ePrev.sym() )
    {
        splice( ePrev, a );
        splice( prev( a.sym() ), a.sym() );
        assert( isLoneEdge( a ) );
        if ( !left( ePrev ) && !right( ePrev ) )
        {
            splice( prev( ePrev ), ePrev );
            splice( prev( ePrev.sym() ), ePrev.sym() );
            setOrg( ePrev, {} );
            setOrg( ePrev.sym(), {} );
            assert( isLoneEdge( ePrev ) );
            delEdge( a );
            delEdge( ePrev );
        }
        else
            replaceEdge( a, ePrev );
    }

    if ( next( eNext.sym() ) == b.sym() )
    {
        splice( eNext.sym(), b.sym() );
        splice( prev( b ), b );
        assert( isLoneEdge( b ) );
        if ( !left( eNext ) && !right( eNext ) )
        {
            splice( prev( eNext ), eNext );
            splice( prev( eNext.sym() ), eNext.sym() );
            setOrg( eNext, {} );
            setOrg( eNext.sym(), {} );
            assert( isLoneEdge( eNext ) );
            delEdge( b );
            delEdge( eNext );
        }
        else
            replaceEdge( b, eNext );
    }

    return ePrev != e ? ePrev : EdgeId();
}

bool MeshTopology::fromSameOriginRing( EdgeId a, EdgeId b ) const
{
    assert( a.valid() && b.valid() );
    EdgeId ia = a;
    EdgeId ib = b;
    // simultaneously rotate in two distinct directions to finish fast even if one of the rings is large
    for(;;)
    {
        if ( ia == ib ) return true;
        ia = next( ia );
        if ( ia == a )  return false;
        if ( ia == ib ) return true;
        ib = prev( ib );
        if ( ib == b )  return false;
    }
}

bool MeshTopology::fromSameLeftRing( EdgeId a, EdgeId b ) const
{
    assert( a.valid() && b.valid() );
    EdgeId ia = a;
    EdgeId ib = b;
    // simultaneously rotate in two distinct directions to finish fast even if one of the rings is large
    for(;;)
    {
        if ( ia == ib ) return true;
        ia = prev( ia.sym() );
        if ( ia == a )  return false;
        if ( ia == ib ) return true;
        ib = next( ib ).sym();
        if ( ib == b )  return false;
    }
}

int MeshTopology::getOrgDegree( EdgeId a ) const
{
    assert( a.valid() );
    int degree = 0;
    for( [[maybe_unused]] auto e : orgRing( *this, a ) )
        ++degree;
    return degree;
}

bool MeshTopology::isOrgInnerAndHasDegree( EdgeId a, int d ) const
{
    int counter = 0;
    for ( auto e : orgRing( *this, a ) )
    {
        if ( !left( e ) )
            return false;
        ++counter;
        if ( counter > d )
            return false;
    }
    if ( counter < d )
        return false;
    assert( counter == d );
    return true;
}

int MeshTopology::getLeftDegree( EdgeId a ) const
{
    assert( a.valid() );
    int degree = 0;
    for( [[maybe_unused]] auto e : leftRing( *this, a ) )
        ++degree;
    return degree;
}

bool MeshTopology::isLeftTri( EdgeId a ) const
{
    assert( a.valid() );
    EdgeId b = prev( a.sym() );
    // org(b) == dest(a)
    if ( a.sym() == b )
        return false;
    EdgeId c = prev( b.sym() );
    if ( a == c || b.sym() == c )
        return false;
    EdgeId d = prev( c.sym() );
    return a == d;
}

void MeshTopology::getLeftTriEdges( EdgeId e0, EdgeId & e1, EdgeId & e2 ) const
{
    e1 = prev( e0.sym() );
    e2 = prev( e1.sym() );
    assert( e0 == prev( e2.sym() ) );
}

Vector<ThreeVertIds> MeshTopology::getAllTriVerts() const
{
    MR_TIMER;
    assert( updateValids_ );
    Vector<ThreeVertIds> res;
    if ( numValidFaces_ == (int)edgePerFace_.size() ) // no invalid faces: the triangle of face f goes to position f
    {
        res.vec = std::move( getTriangulation().vec );
        return res;
    }
    res.resizeNoInit( numValidFaces_ );
    size_t i = 0;
    for ( auto e : edgePerFace_ )
        if ( e ) // a face is valid if and only if it has an edge
            getLeftTriVerts( e, res[i++] );
    assert( i == res.size() );

    return res;
}

Triangulation MeshTopology::getTriangulation() const
{
    MR_TIMER;
    Triangulation res;
    res.resizeNoInit( faceSize() );
    ParallelFor( res, [&]( FaceId f )
    {
        // a face is valid if and only if it has an edge
        if ( auto e = edgePerFace_[f] )
            getLeftTriVerts( e, res[f] );
        else
            res[f] = {};
    } );

    return res;
}

bool MeshTopology::isLeftQuad( EdgeId a ) const
{
    assert( a.valid() );
    EdgeId b = prev( a.sym() );
    // org(b) == dest(a)
    if ( a.sym() == b )
        return false;
    EdgeId c = prev( b.sym() );
    if ( a == c || b.sym() == c )
        return false;
    EdgeId d = prev( c.sym() );
    if ( a == d || c.sym() == d )
        return false;
    EdgeId e = prev( d.sym() );
    return a == e;
}

EdgeId MeshTopology::bdEdgeSameLeft( EdgeId e, const FaceBitSet * region ) const
{
    for ( auto ei : leftRing( *this, e ) )
        if ( isBdEdge( ei, region ) )
            return ei;
    return {};
}

EdgeId MeshTopology::bdEdgeSameOrigin( EdgeId e, const FaceBitSet * region ) const
{
    for ( auto ei : orgRing( *this, e ) )
        if ( isBdEdge( ei, region ) )
            return ei;
    return {};
}

void MeshTopology::setOrg_( EdgeId a, VertId v )
{
    assert( a.valid() );
    for ( EdgeId i : orgRing( *this, a ) )
    {
        edges_[i].org = v;
    }
}

void MeshTopology::setOrg( EdgeId a, VertId v )
{
    auto oldV = org( a );
    if ( v == oldV )
        return;
    setOrg_( a, v );
    if ( oldV.valid() )
    {
        assert( edgePerVertex_[oldV].valid() );
        edgePerVertex_[oldV] = EdgeId();
        if ( updateValids_ )
        {
            validVerts_.reset( oldV );
            --numValidVerts_;
        }
    }
    if ( v.valid() )
    {
        assert( !edgePerVertex_[v].valid() );
        edgePerVertex_[v] = a;
        if ( updateValids_ )
        {
            validVerts_.set( v );
            ++numValidVerts_;
        }
    }
}

void MeshTopology::setLeft_( EdgeId a, FaceId f )
{
    assert( a.valid() );
    for ( EdgeId i : leftRing( *this, a ) )
    {
        edges_[i].left = f;
    }
}

void MeshTopology::setLeft( EdgeId a, FaceId f )
{
    auto oldF = left( a );
    if ( f == oldF )
        return;
    setLeft_( a, f );
    if ( oldF.valid() )
    {
        assert( edgePerFace_[oldF].valid() );
        edgePerFace_[oldF] = EdgeId();
        if ( updateValids_ )
        {
            validFaces_.reset( oldF );
            --numValidFaces_;
        }
    }
    if ( f.valid() )
    {
        assert( !edgePerFace_[f].valid() );
        edgePerFace_[f] = a;
        if ( updateValids_ )
        {
            validFaces_.set( f );
            ++numValidFaces_;
        }
    }
}

void MeshTopology::fillOrg_()
{
    MR_TIMER;
    ParallelFor( edgePerVertex_, [&]( VertId v )
    {
        if ( auto e0 = edgePerVertex_[v] )
            setOrg_( e0, v );
    } );
}

void MeshTopology::fillLeft_()
{
    MR_TIMER;
    ParallelFor( edgePerFace_, [&]( FaceId f )
    {
        if ( auto e0 = edgePerFace_[f] )
            setLeft_( e0, f );
    } );
}

bool MeshTopology::isInnerOrBdVertex( VertId v, const FaceBitSet * region ) const
{
    for ( auto e : orgRing( *this, v ) )
        if ( contains( region, left( e ) ) )
            return true;
    return false;
}

EdgeId MeshTopology::nextLeftBd( EdgeId e, const FaceBitSet * region, Turn turn ) const
{
    assert( isLeftBdEdge( e, region ) );

    for ( e = ( turn == Turn::Leftmost ) ? prev( e.sym() ) : next( e.sym() );
          !isLeftBdEdge( e, region );
          e = ( turn == Turn::Leftmost ) ? prev( e ) : next( e ) )
    {
        assert( !isLeftBdEdge( e.sym(), region ) );
    }
    return e;
}

EdgeId MeshTopology::prevLeftBd( EdgeId e, const FaceBitSet * region, Turn turn ) const
{
    assert( isLeftBdEdge( e, region ) );

    for ( e = ( turn == Turn::Leftmost ) ? next( e ) : prev( e );
          !isLeftBdEdge( e.sym(), region );
          e = ( turn == Turn::Leftmost ) ? next( e ) : prev( e ) )
    {
        assert( !isLeftBdEdge( e, region ) );
    }
    return e.sym();
}

EdgeId MeshTopology::findEdge( VertId o, VertId d ) const
{
    assert( o.valid() && d.valid() );
    EdgeId e0 = edgeWithOrg( o );
    if ( !e0.valid() )
        return {};

    for ( EdgeId e = e0;; )
    {
        if ( dest( e ) == d )
            return e;
        e = next( e );
        if ( e == e0 )
            return {};
    }
}

bool MeshTopology::isClosed( const FaceBitSet * region ) const
{
    MR_TIMER;
    std::atomic_bool res{ true };
    ParallelFor( 0_ue, UndirectedEdgeId( undirectedEdgeSize() ), [&] ( UndirectedEdgeId ue )
    {
        if ( !res.load( std::memory_order_relaxed ) )
            return;
        EdgeId e( ue );
        if ( isLoneEdge( e ) )
            return;
        const auto l = left( e );
        const auto r = right( e );
        if ( l && r )
            return; // no neighboring holes
        if ( region && !contains( *region, l ) && !contains( *region, r ) )
            return; // both left and right are not in the region
        res.store( false, std::memory_order_relaxed );
    } );
    return res.load( std::memory_order_relaxed );
}

std::vector<EdgeId> MeshTopology::findHoleRepresentiveEdges( const FaceBitSet * region ) const
{
    MR_TIMER;

    EdgeBitSet representativeEdges;
    const auto num = findNumHoles( &representativeEdges );

    std::vector<EdgeId> res;
    if ( num <= 0 )
        return res;

    res.reserve( num );
    for ( EdgeId e : representativeEdges )
        if ( !region || contains( *region, right( e ) ) )
            res.push_back( e );
    assert( region || res.size() == num );
    return res;
}

int MeshTopology::findNumHoles( EdgeBitSet * holeRepresentativeEdges ) const
{
    MR_TIMER;

    if ( holeRepresentativeEdges )
    {
        holeRepresentativeEdges->clear();
        holeRepresentativeEdges->resize( edgeSize(), false );
    }

    auto bdEdges = findLeftBdEdges();
    std::atomic<int> res;

    const int endBlock = int( bdEdges.size() + bdEdges.bits_per_block - 1 ) / bdEdges.bits_per_block;
    tbb::parallel_for( tbb::blocked_range<int>( 0, endBlock ),
        [&]( const tbb::blocked_range<int> & range )
        {
            int myHoles = 0; // with smallest edge in my range
            const EdgeId eBeg{ range.begin() * BitSet::bits_per_block };
            const EdgeId eEnd{ range.end() < endBlock ? range.end() * bdEdges.bits_per_block : bdEdges.size() };
            for ( auto e = eBeg; e < eEnd; ++e )
            {
                if ( !bdEdges.test( e ) )
                    continue;
                assert( !left( e ) );
                EdgeId smallestHoleEdge = e;
                for ( EdgeId ei : leftRing0( *this, e ) )
                {
                    if ( ei > e )
                    {
                        if ( ei < eEnd )
                        {
                            // skip this hole when its edge is encountered again,
                            // we can safely change only bits of our part
                            assert( bdEdges.test( ei ) );
                            bdEdges.reset( ei );
                            assert( !bdEdges.test( ei ) );
                        }
                    }
                    else if ( ei < smallestHoleEdge )
                        smallestHoleEdge = ei;
                }
                assert( smallestHoleEdge < eEnd );
                if ( smallestHoleEdge >= eBeg )
                {
                    ++myHoles;
                    if ( holeRepresentativeEdges )
                        holeRepresentativeEdges->set( smallestHoleEdge );
                }
            }
            res.fetch_add( myHoles, std::memory_order_relaxed );
        } );

    return res;
}

EdgeLoop MeshTopology::getLeftRing( EdgeId e ) const
{
    EdgeLoop res;
    for ( auto edge : leftRing( *this, e ) )
        res.push_back( edge );
    return res;
}

std::vector<EdgeLoop> MeshTopology::getLeftRings( const std::vector<EdgeId> & es ) const
{
    MR_TIMER;
    std::vector<EdgeLoop> res;
    EdgeBitSet inRes;
    for ( auto e : es )
    {
        if ( inRes.test( e ) )
            continue;
        EdgeLoop loop;
        for ( auto edge : leftRing( *this, e ) )
        {
            loop.push_back( edge );
            inRes.autoResizeSet( edge );
        }
        res.push_back( std::move( loop ) );
    }
    return res;
}

EdgeBitSet MeshTopology::findBoundaryEdges() const
{
    MR_TIMER;
    EdgeBitSet res( edges_.size() );
    BitSetParallelForAll( res, [&]( EdgeId e )
    {
        if ( !left( e ) && !isLoneEdge( e ) )
            res.set( e );
    } );
    return res;
}

bool MeshTopology::isBdEdge( EdgeId e, const FaceBitSet * region ) const
{
    if ( !region )
    {
        assert( !isLoneEdge( e ) );
        return !left( e ) || !right( e );
    }
    return isLeftInRegion( e, region ) != isLeftInRegion( e.sym(), region );
}

EdgeBitSet MeshTopology::findLeftBdEdges( const FaceBitSet * region, const EdgeBitSet * test ) const
{
    MR_TIMER;
    EdgeBitSet res( edges_.size() );
    BitSetParallelForAll( res, [&]( EdgeId e )
    {
        if ( test && !test->test( e ) )
            return;
        if ( !region && !left( e ) && !isLoneEdge( e ) )
            res.set( e );
        if ( isLeftInRegion( e.sym(), region ) && !isLeftInRegion( e, region ) ) // shall skip lone edges
            res.set( e );
    } );
    return res;
}

FaceBitSet MeshTopology::findBoundaryFaces( const FaceBitSet * region ) const
{
    MR_TIMER;
    const auto & fs = getFaceIds( region );
    FaceBitSet res( fs.size() );
    BitSetParallelFor( fs, [&]( FaceId f )
    {
        for ( EdgeId e : leftRing( *this, f ) )
        {
            if ( !right( e ) )
            {
                res.set( f );
                break;
            }
        }
    } );
    return res;
}

FaceBitSet MeshTopology::findBdFaces( const FaceBitSet * region ) const
{
    MR_TIMER;
    const auto & fs = getFaceIds( region );
    FaceBitSet res( fs.size() );
    BitSetParallelFor( fs, [&]( FaceId f )
    {
        if ( isBdFace( f, region ) )
            res.set( f );
    } );
    return res;
}

VertBitSet MeshTopology::findBoundaryVerts( const VertBitSet * region ) const
{
    MR_TIMER;
    const auto & vs = getVertIds( region );
    VertBitSet res( vs.size() );
    BitSetParallelFor( vs, [&]( VertId v )
    {
        for ( EdgeId e : orgRing( *this, v ) )
        {
            if ( !left( e ) )
            {
                res.set( v );
                break;
            }
        }
    } );
    return res;
}

VertBitSet MeshTopology::findBdVerts( const FaceBitSet * region, const VertBitSet * test ) const
{
    MR_TIMER;
    VertBitSet res( vertSize() );
    BitSetParallelFor( getVertIds( test ), [&]( VertId v )
    {
        if ( isBdVertex( v, region ) )
            res.set( v );
    } );
    return res;
}

VertBitSet MeshTopology::getPathVertices( const EdgePath & path ) const
{
    VertBitSet res;
    for ( auto e : path )
    {
        res.autoResizeSet( org( e ) );
        res.autoResizeSet( dest( e ) );
    }
    return res;
}

FaceBitSet MeshTopology::getPathLeftFaces( const EdgePath & path ) const
{
    FaceBitSet res;
    for ( auto e : path )
    {
        if ( auto l = left( e ) )
            res.autoResizeSet( l );
    }
    return res;
}

FaceBitSet MeshTopology::getPathRightFaces( const EdgePath & path ) const
{
    FaceBitSet res;
    for ( auto e : path )
    {
        if ( auto r = right( e ) )
            res.autoResizeSet( r );
    }
    return res;
}

VertId MeshTopology::lastValidVert() const
{
    assert( updateValids_ );
    if ( numValidVerts_ <= 0 )
        return {};
    return validVerts_.find_last();
}

EdgeId MeshTopology::sharedEdge( FaceId l, FaceId r ) const
{
    assert( l && r && l != r );
    for ( auto e : leftRing( *this, l ) )
        if ( right( e ) == r )
            return e;
    return {};
}

EdgeId MeshTopology::sharedVertInOrg( EdgeId a, EdgeId b ) const
{
    assert ( a && b );
    if ( a == b || a == b.sym() )
        return a;
    const auto ao = org( a );
    const auto bo = org( b );
    assert( ao && bo );
    if ( ao == bo )
        return a;
    const auto ad = dest( a );
    if ( ad == bo )
        return a.sym();
    const auto bd = dest( b );
    if ( ao == bd )
        return a;
    if ( ad == bd )
        return a.sym();
    return {}; // no shared vertex found
}

EdgeId MeshTopology::sharedVertInOrg( FaceId l, FaceId r ) const
{
    assert( l && r && l != r );
    VertId vid[3];
    getLeftTriVerts( edgePerFace_[l], vid );
    for ( auto v : vid )
        for ( auto e : orgRing( *this, v ) )
            if ( left( e ) == r )
                return e;
    return {};
}

FaceId MeshTopology::sharedFace( EdgeId a, EdgeId b ) const
{
    assert( a && b );
    const auto al = left( a );
    const auto bl = left( b );
    if ( al && al == bl )
        return al;
    const auto ar = right( a );
    if ( ar && ar == bl )
        return ar;
    const auto br = right( b );
    if ( al && al == br )
        return al;
    if ( ar && ar == br )
        return ar;
    return {};
}

FaceId MeshTopology::lastValidFace() const
{
    assert( updateValids_ );
    if ( numValidFaces_ <= 0 )
        return {};
    return validFaces_.find_last();
}

void MeshTopology::deleteFace( FaceId f, const UndirectedEdgeBitSet * keepEdges )
{
    EdgeId e = edgeWithLeft( f );
    assert( e.valid() );
    if ( !e.valid() )
        return;

    // delete the face itself
    setLeft( e, FaceId{} );

    // delete not shared vertices and edges
    const int d = getLeftDegree( e );
    for ( int i = 0; i < d; ++i )
    {
        EdgeId e1 = e;
        e = prev( e.sym() );
        if ( !right( e1 ) && !( keepEdges && keepEdges->test( e1 ) ) )
        {
            // delete e1 since it has no right face as well (and not in keepEdges);
            // also delete any end-vertex of e1 if e1 was the last edge from it,
            // otherwise the vertex passes to its next edge, as in deleteFaces_
            for ( auto x : { e1, e1.sym() } )
            {
                if ( prev( x ) == x )
                    setOrg( x, VertId{} );
                else
                {
                    if ( auto v = org( x ); v && edgePerVertex_[v] == x )
                        edgePerVertex_[v] = next( x );
                    splice( prev( x ), x );
                }
            }

            assert( isLoneEdge( e1 ) );
        }
    }
}

void MeshTopology::deleteFacesKeepEdges( const FaceBitSet & fs )
{
    BitSetParallelFor( fs, [&]( FaceId f )
    {
        assert( edgePerFace_[f].valid() );
        setLeft_( edgePerFace_[f], FaceId{} );
        edgePerFace_[f] = EdgeId{};
    } );
    if ( updateValids_ )
    {
        assert( fs.is_subset_of( validFaces_ ) );
        validFaces_ -= fs;
        numValidFaces_ -= int( fs.count() );
    }
}

auto MeshTopology::deleteFaces_( const FaceBitSet & fs, const UndirectedEdgeBitSet * keepEdges, bool keepFaceless ) -> VacantElements
{
    MR_TIMER;
    VacantElements vacant;

    UndirectedEdgeBitSet oldLoneEdge( undirectedEdgeSize() );
    vacant.edges.resize( undirectedEdgeSize() );
    BitSetParallelForAll( vacant.edges, [&]( UndirectedEdgeId ue )
    {
        if ( isLoneEdge( ue ) )
        {
            oldLoneEdge.set( ue );
            vacant.edges.set( ue );
            return;
        }
        if ( keepEdges && keepEdges->test( ue ) )
            return;
        const auto l = left( ue ), r = right( ue );
        if ( l && !fs.test( l ) )
            return; // left face exists and will not be deleted
        if ( r && !fs.test( r ) )
            return; // right face exists and will not be deleted
        if ( keepFaceless && !l && !r )
            return;
        vacant.edges.set( ue );
    } );

    assert( updateValids_ );

    const auto fsValid = fs & validFaces_;
    const auto numDeletedFaces = fsValid.count();
    // if few faces are deleted, then only the elements around them change, and they are visited (in one thread) instead of
    // passing over all vertices and edges (in parallel); the result is the same;
    // in one thread this way is faster up to 1/16 of the faces at least, but with all threads the parallel passes
    // were faster from about 1/32 on some meshes and machines, and 1/64 was faster on all measured ones
    const bool few = numDeletedFaces * 64 < size_t( numValidFaces_ );

    vacant.verts.resize( vertSize(), true );
    vacant.verts -= validVerts_;

    // given the first not-deleted edge in orgRing( v ) or invalid id if there is none, updates the vertex and returns true if it is deleted
    auto updateVert = [&]( VertId v, EdgeId kept )
    {
        if ( kept )
        {
            if ( vacant.edges.test( edgePerVertex_[v] ) )
                edgePerVertex_[v] = kept;
            return false;
        }
        validVerts_.reset( v );
        vacant.verts.set( v );
        edgePerVertex_[v] = EdgeId();
        return true;
    };

    // updates the record of an edge that remains, assuming that the records of vacant edges are not changed yet
    auto updateEdge = [&]( EdgeId e )
    {
        assert( !vacant.edges.test( e ) );
        assert( !oldLoneEdge.test( e ) );
        HalfEdgeRecord he = edges_[e];
        while ( vacant.edges.test( he.next ) )
            he.next = next( he.next );
        while ( vacant.edges.test( he.prev ) )
            he.prev = prev( he.prev );
        assert( !vacant.verts.test( he.org ) ); // all edges around deleted vertices must be made lone
        if ( vacant.faces.test( he.left ) )
            he.left = FaceId{};
        edges_[e] = he;
    };

    auto makeLone = [&]( UndirectedEdgeId ue )
    {
        for ( EdgeId e : { EdgeId( ue ), EdgeId( ue ).sym() } )
        {
            HalfEdgeRecord he;
            he.next = he.prev = e;
            edges_[e] = he;
        }
    };

    auto newLone = vacant.edges; // the edges that become lone in this call
    newLone -= oldLoneEdge;
    EdgeBitSet changed; // the remaining half-edges with possibly changed records, only if few faces are deleted
    if ( few )
    {
        changed.resize( edgeSize() );
        // marks the remaining edges in the ring of e0 and returns the first of them
        auto markRing = [&]( EdgeId e0 )
        {
            EdgeId kept;
            EdgeId x = e0;
            do
            {
                if ( !vacant.edges.test( x ) )
                {
                    if ( !kept )
                        kept = x;
                    changed.set( x );
                }
                x = edges_[x].next;
            } while ( x != e0 );
            return kept;
        };

        // the rings around the ends of new lone edges, also of the ends without vertex
        VertBitSet visited( vertSize() );
        int numDeletedVerts = 0;
        for ( auto ue : newLone )
        {
            for ( EdgeId e : { EdgeId( ue ), EdgeId( ue ).sym() } )
            {
                const VertId v = edges_[e].org;
                if ( !v || !validVerts_.test( v ) )
                {
                    markRing( e );
                    continue;
                }
                if ( visited.test_set( v ) )
                    continue;
                if ( updateVert( v, markRing( edgePerVertex_[v] ) ) )
                    ++numDeletedVerts;
            }
        }
        numValidVerts_ -= numDeletedVerts;

        // the rings of deleted faces
        for ( auto f : fsValid )
            for ( auto e : leftRing( *this, f ) )
                if ( !vacant.edges.test( e ) )
                    changed.set( e );
    }
    else
    {
        BitSetParallelFor( validVerts_, [&]( VertId v )
        {
            EdgeId kept;
            for ( auto e : orgRing( *this, v ) )
                if ( !vacant.edges.test( e ) )
                {
                    kept = e;
                    break;
                }
            updateVert( v, kept );
        } );
        numValidVerts_ = (int)validVerts_.count();
    }

    BitSetParallelFor( fsValid, [&]( FaceId f )
    {
        edgePerFace_[f] = EdgeId();
    } );
    validFaces_ -= fsValid;
    numValidFaces_ -= int( numDeletedFaces );
    vacant.faces.resize( faceSize(), true );
    vacant.faces -= validFaces_;

    if ( few )
    {
        // new lone edges keep their records till the next loop
        for ( auto e : changed )
            updateEdge( e );
        for ( auto ue : newLone )
            makeLone( ue );
        return vacant;
    }

    // pass 1: update edges that will remain
    ParallelFor( edges_, [&]( EdgeId e )
    {
        if ( !vacant.edges.test( e ) )
            updateEdge( e );
    } );

    // pass 2: make new lone edges
    BitSetParallelFor( newLone, makeLone );

    return vacant;
}

auto MeshTopology::deleteFacesFindVacant( const FaceBitSet & fs, const UndirectedEdgeBitSet * keepEdges ) -> VacantElements
{
    return deleteFaces_( fs, keepEdges, false );
}

void MeshTopology::deleteFaces( const FaceBitSet & fs, const UndirectedEdgeBitSet * keepEdges )
{
    assert( updateValids_ );
    // deleting faces one by one gives the same result; with 1 to 24 threads it was faster than the parallel deletion up to 1/20 of the faces
    // at least, and the parallel deletion is limited by memory (only 1.1 times faster with 24 threads than with 8),
    // so the limit 1/128 leaves a margin for machines with many more threads
    const auto maxSerialFaces = std::max( size_t( 64 ), faceSize() / 128 );
    if ( fs.countBitsAndBlocks( maxSerialFaces ).bits > maxSerialFaces )
        deleteFaces_( fs, keepEdges, true );
    else
        for ( auto f : fs )
            if ( edgeWithLeft( f ) ) // skip the faces deleted already
                deleteFace( f, keepEdges );
}

template<typename FM, typename VM, typename WEM>
void MeshTopology::translateNoFlip_( HalfEdgeRecord & r, const FM & fmap, const VM & vmap, const WEM & emap ) const
{
    for ( auto n = r.next; ; n = next( n ) )
    {
        if ( (  r.next = mapEdge( emap, n ) ) )
            break;
    }

    for ( auto p = r.prev; ; p = prev( p ) )
    {
        if ( ( r.prev = mapEdge( emap, p ) ) )
            break;
    }

    if ( r.org.valid() )
        r.org = getAt( vmap, r.org );

    if ( r.left.valid() )
        r.left = getAt( fmap, r.left );
}

template<typename FM, typename VM, typename WEM>
void MeshTopology::translate_( HalfEdgeRecord & r, HalfEdgeRecord & rsym,
    const FM & fmap, const VM & vmap, const WEM & emap, bool flipOrientation ) const
{
    translateNoFlip_( r, fmap, vmap, emap );
    translateNoFlip_( rsym, fmap, vmap, emap );

    if ( flipOrientation )
    {
        std::swap( r.prev, r.next );
        std::swap( rsym.prev, rsym.next );
        std::swap( r.left, rsym.left );
    }
}

void MeshTopology::flipEdge( EdgeId e )
{
    assert( isLeftTri( e ) );
    assert( isLeftTri( e.sym() ) );

    FaceId l = left( e );
    FaceId r = right( e );
    setLeft_( e, FaceId{} );
    setLeft_( e.sym(), FaceId{} );

    EdgeId a = next( e.sym() ).sym();
    EdgeId b = next( e ).sym();
    assert( !fromSameOriginRing( a, b ) ); //otherwise loop edge will appear
    splice( prev( e ), e );
    splice( prev( e.sym() ), e.sym() );
    splice( a, e );
    splice( b, e.sym() );

    assert( isLeftTri( e ) );
    assert( isLeftTri( e.sym() ) );

    setLeft_( e, l );
    setLeft_( e.sym(), r );

    if ( l.valid() )
        edgePerFace_[l] = e;
    if ( r.valid() )
        edgePerFace_[r] = e.sym();
}

static inline void setNewToOld( FaceHashMap * new2Old, std::initializer_list<FaceId> newFaces, FaceId fromFace )
{
    if ( !new2Old )
        return;
    if ( auto it = new2Old->find( fromFace ); it != new2Old->end() )
    {
        // fromFace is already new, find its origin
        fromFace = it->second;
        // now fromFace is original face that must not be found among new ones (not a key in new2Old)
        assert( new2Old->find( fromFace ) == new2Old->end() );
    }
    for ( auto newFace: newFaces )
        (*new2Old)[newFace] = fromFace;
}

EdgeId MeshTopology::splitEdge( EdgeId e, FaceBitSet * region, FaceHashMap * new2Old )
{
    FaceId l = left( e );
    if ( l.valid() )
        setLeft_( e, FaceId{} );
    FaceId r = right( e );
    if ( r.valid() )
        setLeft_( e.sym(), FaceId{} );

    // disconnect edge e from its origin
    const EdgeId ePrev = prev( e );
    const EdgeId eNext = next( e );
    VertId v0;
    if ( ePrev != e )
    {
        splice( ePrev, e );
    }
    else
    {
        v0 = org( e );
        setOrg( e, {} );
    }

    // e now becomes the second part of split edge, add first part to it
    EdgeId e0 = makeEdge();
    assert( !org(e) );
    splice( e, e0.sym() );
    if ( ePrev != e )
        splice( ePrev, e0 );
    else
        setOrg( e0, v0 );

    // subdivide left and right faces
    if ( l.valid() && eNext != e )
    {
        EdgeId el = makeEdge();
        splice( e, el );
        splice( eNext.sym(), el.sym() );
        auto newFace = addFaceId();
        setLeft( el, newFace );
        assert( isLeftTri( e0 ) );
        assert( left( e0 ) == newFace );
        if ( region && region->test( l ) )
            region->autoResizeSet( newFace );
        setNewToOld( new2Old, {newFace}, l );
    }
    if ( r.valid() && ePrev != e )
    {
        EdgeId er = makeEdge();
        splice( e0.sym(), er );
        splice( prev( ePrev.sym() ), er.sym() );
        auto newFace = addFaceId();
        setLeft( er.sym(), newFace );
        assert( isLeftTri( e0.sym() ) );
        assert( left( e0.sym() ) == newFace );
        if ( region && region->test( r ) )
            region->autoResizeSet( newFace );
        setNewToOld( new2Old, {newFace}, r );
    }

    setLeft_( e, l );
    setLeft_( e.sym(), r );

    if ( l.valid() )
        edgePerFace_[l] = e;
    if ( r.valid() )
        edgePerFace_[r] = e.sym();

    // allocate id from new vertex
    VertId newv = addVertId();
    setOrg( e, newv );
    return e0;
}

VertId MeshTopology::splitFace( FaceId f, FaceBitSet * region, FaceHashMap * new2Old )
{
    assert( !region || region->test( f ) );

    EdgeId e[3];
    e[0] = edgeWithLeft( f );
    assert( isLeftTri( e[0] ) );
    e[1] = prev( e[0].sym() );
    e[2] = prev( e[1].sym() );

    setLeft_( e[0], FaceId{} );

    EdgeId n[3];
    for ( int i = 0; i < 3; ++i )
    {
        n[i] = makeEdge();
        splice( e[i], n[i] );
    }

    // connect new edges in new vertex
    splice( n[0].sym(), n[1].sym() );
    splice( n[1].sym(), n[2].sym() );
    VertId newv = addVertId();
    setOrg( n[0].sym(), newv );

    for ( int i = 0; i < 3; ++i )
    {
        assert( isLeftTri( e[i] ) );
    }

    setLeft_( e[0], f );
    const auto f1 = addFaceId();
    setLeft( e[1], f1 );
    const auto f2 = addFaceId();
    setLeft( e[2], f2 );

    if ( region )
    {
        region->autoResizeSet( f1 );
        region->autoResizeSet( f2 );
    }

    setNewToOld( new2Old, { f1, f2 }, f );

    return newv;
}

void MeshTopology::flipOrientation( const UndirectedEdgeBitSet * fullComponents )
{
    MR_TIMER;

    ParallelFor( edgePerFace_, [&]( FaceId f )
    {
        auto e = edgePerFace_[f];
        if ( e && contains( fullComponents, e.undirected() ) )
            edgePerFace_[f] = e.sym();
    } );

    ParallelFor( 0_ue, UndirectedEdgeId( undirectedEdgeSize() ), [&]( UndirectedEdgeId ue )
    {
        if ( fullComponents && !fullComponents->test( ue ) )
            return;
        EdgeId i = ue;
        auto & r0 = edges_[i];
        std::swap( r0.next, r0.prev );

        auto & r1 = edges_[i + 1];
        std::swap( r1.next, r1.prev );

        std::swap( r0.left, r1.left );
    } );
}

void MeshTopology::addPart( const MeshTopology & from,
    FaceMap * outFmap, VertMap * outVmap, WholeEdgeMap * outEmap, bool rearrangeTriangles )
{
    addPart( from, Src2TgtMaps( outFmap, outVmap, outEmap ), rearrangeTriangles );
}

void MeshTopology::addPart( const MeshTopology & from, const PartMapping & map, bool rearrangeTriangles )
{
    MR_TIMER;

    if ( !rearrangeTriangles )
    {
        // addPartByMask is better optimized, but does not support triangles' rearrangement

        // historically addPartByMask uses hash-maps by default, and addPart uses dense maps by default;
        // keep this behavior
        auto map1 = map;

        FaceMapOrHashMap fmap;
        if ( !map1.src2tgtFaces )
        {
            fmap = FaceMapOrHashMap::createMap();
            map1.src2tgtFaces = &fmap;
        }

        WholeEdgeMapOrHashMap emap;
        if ( !map1.src2tgtEdges )
        {
            emap = WholeEdgeMapOrHashMap::createMap();
            map1.src2tgtEdges = &emap;
        }

        VertMapOrHashMap vmap;
        if ( !map1.src2tgtVerts )
        {
            vmap = VertMapOrHashMap::createMap();
            map1.src2tgtVerts = &vmap;
        }

        return addPartByMask( from, nullptr, map1 );
    }

    assert( from.updateValids_ );

    // maps: to index -> from index
    if ( map.tgt2srcEdges )
        map.tgt2srcEdges->resizeReserve( undirectedEdgeSize(), from.undirectedEdgeSize() );
    if ( map.tgt2srcVerts )
        map.tgt2srcVerts->resizeReserve( vertSize(), from.numValidVerts() );
    if ( map.tgt2srcFaces )
        map.tgt2srcFaces->resizeReserve( faceSize(), from.numValidFaces() );

    // (f/e/v)maps: from index -> to index;
    // use hash map only if requested by the user, otherwise dense map

    auto emap = map.src2tgtEdges ? std::move( *map.src2tgtEdges ) : WholeEdgeMapOrHashMap::createMap();
    const auto ueSize = from.undirectedEdgeSize();
    emap.resizeReserve( ueSize, ueSize );
    EdgeId firstNewEdge = edges_.endId();
    for ( UndirectedEdgeId i{ 0 }; i < ueSize; ++i )
    {
        if ( from.isLoneEdge( i ) )
            continue;
        setAt( emap, i, edges_.endId() );
        if ( map.tgt2srcEdges )
            map.tgt2srcEdges->pushBack( UndirectedEdgeId{ undirectedEdgeSize() }, EdgeId{ i } );
        edges_.push_back( from.edges_[ EdgeId( i ) ] );
        edges_.push_back( from.edges_[ EdgeId( i ).sym() ] );
    }

    auto vmap = map.src2tgtVerts ? std::move( *map.src2tgtVerts ) : VertMapOrHashMap::createMap();
    const auto vSize = from.vertSize();
    vmap.resizeReserve( vSize, from.numValidVerts() );
    for ( VertId i{ 0 }; i < vSize; ++i )
    {
        auto efrom = from.edgePerVertex_[i];
        if ( !efrom.valid() )
            continue;
        auto nv = addVertId();
        setAt( vmap, i, nv );
        if ( map.tgt2srcVerts )
            map.tgt2srcVerts->pushBack( nv, i );
        edgePerVertex_[nv] = mapEdge( emap, efrom );
        if ( updateValids_ )
        {
            validVerts_.set( nv );
            ++numValidVerts_;
        }
    }

    auto fmap = map.src2tgtFaces ? std::move( *map.src2tgtFaces ) : FaceMapOrHashMap::createMap();
    const auto fSize = from.faceSize();
    fmap.resizeReserve( fSize, from.numValidFaces() );
    FaceId firstNewFace( (int)edgePerFace_.size() );

    if ( rearrangeTriangles )
    {
        FaceMap invMap;
        invMap.reserve( from.numValidFaces_ );
        for ( auto i : from.validFaces_ )
            invMap.push_back( i );

        // returns true if a-face has smaller vertex ids than b-face
        auto isFromFaceLess = [&]( FaceId af, FaceId bf )
        {
            auto a = from.edgeWithLeft( af );
            auto b = from.edgeWithLeft( bf );
            for ( int i = 0; i < 3; ++i ) // triangular faces are most interesting
            {
                auto av = from.org( a );
                auto bv = from.org( b );
                if ( av != bv )
                    return av < bv;
                a = from.next( a.sym() );
                b = from.next( b.sym() );
            }
            return false;
        };

        tbb::parallel_sort( begin( invMap ), end( invMap ), isFromFaceLess );
        for ( auto i : invMap )
        {
            auto nf = addFaceId();
            setAt( fmap, i, nf );
            if ( map.tgt2srcFaces )
                map.tgt2srcFaces->pushBack( nf, i );
        }
    }
    else
    {
        for ( auto i : from.validFaces_ )
        {
            auto nf = addFaceId();
            setAt( fmap, i, nf );
            if ( map.tgt2srcFaces )
                map.tgt2srcFaces->pushBack( nf, i );
        }
    }

    for ( FaceId i{ 0 }; i < fSize; ++i )
    {
        auto efrom = from.edgePerFace_[i];
        if ( !efrom.valid() )
            continue;
        auto nf = getAt( fmap, i );
        edgePerFace_[nf] = mapEdge( emap, efrom );
    }
    if ( updateValids_ )
    {
        validFaces_.set( firstNewFace, from.numValidFaces_, true );
        numValidFaces_ += from.numValidFaces_;
    }

    // translate edge records
    ParallelFor( firstNewEdge.undirected(), edges_.endId().undirected(), [&] ( UndirectedEdgeId ue )
    {
        EdgeId e{ ue };
        from.translate_( edges_[e], edges_[e.sym()], fmap, vmap, emap, false );
    } );

#ifndef NDEBUG
    if ( map.tgt2srcEdges )
        if ( auto m = map.tgt2srcEdges->getMap() )
            assert( m->size() == undirectedEdgeSize() );
    if ( map.tgt2srcVerts )
        if ( auto m = map.tgt2srcVerts->getMap() )
            assert( m->size() == vertSize() );
    if ( map.tgt2srcFaces )
        if ( auto m = map.tgt2srcFaces->getMap() )
            assert( m->size() == faceSize() );
#endif

    if ( map.src2tgtFaces )
        *map.src2tgtFaces = std::move( fmap );
    if ( map.src2tgtVerts )
        *map.src2tgtVerts = std::move( vmap );
    if ( map.src2tgtEdges )
        *map.src2tgtEdges = std::move( emap );
}

bool operator ==( const MeshTopology & a, const MeshTopology & b )
{
    MR_TIMER;
    // make fast comparisons first
    if ( a.updateValids_ && b.updateValids_ )
    {
        if ( a.numValidVerts_ != b.numValidVerts_
            || a.numValidFaces_ != b.numValidFaces_
            || a.validVerts_ != b.validVerts_
            || a.validFaces_ != b.validFaces_ )
            return false;

        /* uncommenting this breaks MeshDiff unit test
        for ( auto v : a.validVerts_ )
            if ( a.edgePerVertex_[v] != b.edgePerVertex_[v] )
                return false;

        for ( auto f : a.validFaces_ )
            if ( a.edgePerFace_[f] != b.edgePerFace_[f] )
                return false;
        */
    }

    return a.edges_ == b.edges_;
}

void MeshTopology::resizeBeforeParallelAdd( size_t edgeSize, size_t vertSize, size_t faceSize )
{
    MR_TIMER;

    updateValids_ = false;

    edges_.resizeNoInit( edgeSize );

    edgePerVertex_.resize( vertSize );
    validVerts_.resize( vertSize );

    edgePerFace_.resize( faceSize );
    validFaces_.resize( faceSize );
}

void MeshTopology::addPackedPart( const MeshTopology & from, EdgeId toEdgeId, const FaceMap & fmap, const VertMap & vmap, int shiftFaceId )
{
    MR_TIMER;

    assert( toEdgeId.valid() );
    assert( (int)toEdgeId + from.edges_.size() <= edges_.size() );
    // in all maps: from index -> to index
    auto emap = [toEdgeId]( EdgeId e ) { return toEdgeId + (int)e; };

    VertId lastFromValidVertId = from.lastValidVert();
    assert( (int)vmap.size() > lastFromValidVertId );
    for ( VertId i{ 0 }; i <= lastFromValidVertId; ++i )
    {
        auto efrom = from.edgePerVertex_[i];
        if ( !efrom.valid() )
            continue;
        auto & ev = edgePerVertex_[vmap[i]];
        assert( !ev.valid() );
        ev = emap( efrom );
    }

    FaceId lastFromValidFaceId = from.lastValidFace();
    assert( (int)fmap.size() > lastFromValidFaceId );
    for ( FaceId i{ 0 }; i <= lastFromValidFaceId; ++i )
    {
        auto efrom = from.edgePerFace_[i];
        if ( !efrom.valid() )
            continue;
        auto & ev = edgePerFace_[fmap[i] + shiftFaceId];
        assert( !ev.valid() );
        ev = emap( efrom );
    }

    // translate edge records
    for ( EdgeId i{ 0 }; i < from.edgeSize(); ++i )
    {
        assert ( !from.isLoneEdge( i ) );

        const HalfEdgeRecord & fromEdge = from.edges_[i];
        HalfEdgeRecord & to = edges_[emap( i )];
        to.next = emap( fromEdge.next );
        to.prev = emap( fromEdge.prev );
        to.org = fromEdge.org.valid() ? vmap[fromEdge.org] : VertId{};
        to.left = fromEdge.left.valid() ? fmap[fromEdge.left] + shiftFaceId : FaceId{};
    }
}

void MeshTopology::stopUpdatingValids()
{
    assert( updateValids_ );
    updateValids_ = false;
}

void MeshTopology::resumeUpdatingValids()
{
    assert( !updateValids_ );
    // the valid sets kept their sizes since the stop
    numValidVerts_ += int( edgePerVertex_.size() - validVerts_.size() );
    validVerts_.resize( edgePerVertex_.size(), true );
    numValidFaces_ += int( edgePerFace_.size() - validFaces_.size() );
    validFaces_.resize( edgePerFace_.size(), true );
    updateValids_ = true;
#ifndef NDEBUG
    BitSetParallelForAll( validVerts_, [&] ( VertId v ) { assert( validVerts_.test( v ) == edgePerVertex_[v].valid() ); } );
    BitSetParallelForAll( validFaces_, [&] ( FaceId f ) { assert( validFaces_.test( f ) == edgePerFace_[f].valid() ); } );
    assert( numValidVerts_ == (int)validVerts_.count() );
    assert( numValidFaces_ == (int)validFaces_.count() );
#endif
}

void MeshTopology::preferEdges( const UndirectedEdgeBitSet & stableEdges )
{
    MR_TIMER;

    ParallelFor( edgePerFace_, [&] ( FaceId f )
    {
        for ( EdgeId e : leftRing( *this, f ) )
        {
            if ( stableEdges.test( e.undirected() ) )
            {
                edgePerFace_[f] = e;
                break;
            }
        }
    } );

    ParallelFor( edgePerVertex_, [&] ( VertId v )
    {
        for ( EdgeId e : orgRing( *this, v ) )
        {
            if ( stableEdges.test( e.undirected() ) )
            {
                edgePerVertex_[v] = e;
                break;
            }
        }
    } );
}

bool MeshTopology::buildGridMesh( const GridSettings & settings, ProgressCallback cb )
{
    MR_TIMER;

    stopUpdatingValids();

    // we use resizeNoInit because expect vertices/faces/edges to be tightly packed (no deleted elements within valid range)
    // note: some vertices might be valid but have no edge
    edgePerVertex_.resizeNoInit( settings.vertIds.tsize );
    edgePerFace_.resizeNoInit( settings.faceIds.tsize );
    edges_.resizeNoInit( 2 * settings.uedgeIds.tsize );

    auto getVertId = [&]( Vector2i v ) -> VertId
    {
        if ( v.x < 0 || v.x > settings.dim.x || v.y < 0 || v.y > settings.dim.y )
            return VertId();
        return settings.vertIds.b[ v.x + v.y * ( settings.dim.x + 1 ) ];
    };
    auto getFaceId = [&]( Vector2i v, GridSettings::TriType triType ) -> FaceId
    {
        if ( v.x < 0 || v.x >= settings.dim.x || v.y < 0 || v.y >= settings.dim.y )
            return FaceId();
        return settings.faceIds.b[ 2 * ( v.x + v.y * settings.dim.x ) + (int)triType ];
    };
    auto getEdgeId = [&]( Vector2i v, GridSettings::EdgeType edgeType ) -> EdgeId
    {
        if ( v.x < 0 || v.x > settings.dim.x || v.y < 0 || v.y > settings.dim.y )
            return EdgeId();
        auto ue = settings.uedgeIds.b[ 4 * ( v.x + v.y * ( settings.dim.x + 1 ) ) + (int)edgeType ];
        return ue ? EdgeId( ue ) : EdgeId();
    };

    struct EdgeFace
    {
        EdgeId e;
        FaceId f; //to the left of e
    };
    tbb::enumerable_thread_specific<std::vector<EdgeFace>> edgeRingPerThread;
    auto result = ParallelFor( 0, settings.dim.y + 1, edgeRingPerThread, [&]( int y, std::vector<EdgeFace> & edgeRing )
    {
        Vector2i pos;
        pos.y = y;
        for ( pos.x = 0; pos.x <= settings.dim.x; ++pos.x )
        {
            if ( auto da = getEdgeId( pos, GridSettings::EdgeType::DiagonalA ) )
            {
                if ( const auto fl = getFaceId( pos, GridSettings::TriType::Lower ) )
                    edgePerFace_[fl] = da.sym();
                if ( const auto fu = getFaceId( pos, GridSettings::TriType::Upper ) )
                    edgePerFace_[fu] = da;
            }
            else if ( auto db = getEdgeId( pos, GridSettings::EdgeType::DiagonalB ) )
            {
                if ( const auto fl = getFaceId( pos, GridSettings::TriType::Lower ) )
                    edgePerFace_[fl] = db;
                if ( const auto fu = getFaceId( pos, GridSettings::TriType::Upper ) )
                    edgePerFace_[fu] = db.sym();
            }
            const auto v = getVertId( pos );
            if ( !v )
                continue;
            edgeRing.clear();

            // edge (+1, 0)
            if ( auto e = getEdgeId( pos, GridSettings::EdgeType::Horizontal ) )
                edgeRing.push_back( { e, getFaceId( pos, GridSettings::TriType::Lower ) } );

            // edge (+1, +1)
            if ( auto e = getEdgeId( pos, GridSettings::EdgeType::DiagonalA ) )
                edgeRing.push_back( { e, getFaceId( pos, GridSettings::TriType::Upper ) } );

            // edge (0, +1)
            if ( auto e = getEdgeId( pos, GridSettings::EdgeType::Vertical ) )
            {
                if ( getEdgeId( pos - Vector2i(1, 0), GridSettings::EdgeType::DiagonalA ) )
                    edgeRing.push_back( { e, getFaceId( pos - Vector2i(1, 0), GridSettings::TriType::Lower ) } );
                else if ( getEdgeId( pos - Vector2i(1, 0), GridSettings::EdgeType::DiagonalB ) )
                    edgeRing.push_back( { e, getFaceId( pos - Vector2i(1, 0), GridSettings::TriType::Upper ) } );
                else
                    edgeRing.push_back( { e, FaceId{} } );
            }

            // edge (-1, +1)
            if ( auto e = getEdgeId( pos - Vector2i(1, 0), GridSettings::EdgeType::DiagonalB ) )
                edgeRing.push_back( { e, getFaceId( pos - Vector2i(1, 0), GridSettings::TriType::Lower ) } );

            // edge (-1, 0)
            if ( auto e = getEdgeId( pos - Vector2i(1, 0), GridSettings::EdgeType::Horizontal ) )
                edgeRing.push_back( { e.sym(), getFaceId( pos - Vector2i(1, 1), GridSettings::TriType::Upper ) } );

            // edge (-1, -1)
            if ( auto e = getEdgeId( pos - Vector2i(1, 1), GridSettings::EdgeType::DiagonalA ) )
                edgeRing.push_back( { e.sym(), getFaceId( pos - Vector2i(1, 1), GridSettings::TriType::Lower ) } );

            // edge (0, -1)
            if ( auto e = getEdgeId( pos - Vector2i(0, 1), GridSettings::EdgeType::Vertical ) )
            {
                if ( getEdgeId( pos - Vector2i(0, 1), GridSettings::EdgeType::DiagonalA ) )
                    edgeRing.push_back( { e.sym(), getFaceId( pos - Vector2i(0, 1), GridSettings::TriType::Upper ) } );
                else if ( getEdgeId( pos - Vector2i(0, 1), GridSettings::EdgeType::DiagonalB ) )
                    edgeRing.push_back( { e.sym(), getFaceId( pos - Vector2i(0, 1), GridSettings::TriType::Lower ) } );
                else
                    edgeRing.push_back( { e.sym(), FaceId{} } );
            }

            // edge (+1, -1)
            if ( auto e = getEdgeId( pos - Vector2i(0, 1), GridSettings::EdgeType::DiagonalB ) )
                edgeRing.push_back( { e.sym(), getFaceId( pos - Vector2i(0, 1), GridSettings::TriType::Upper ) } );

            if ( edgeRing.empty() )
            {
                // grid has valid vertex with no connections
                // init edgePerVertex_[v] with invalid edge to override garbage from resizeNoInit
                // (this is only possible case of unpacked vertices here)
                edgePerVertex_[v] = {};
                continue;
            }
            edgePerVertex_[v] = edgeRing[0].e;
            for ( int i = 0; i < edgeRing.size(); ++i )
            {
                HalfEdgeRecord he( noInit );
                he.next = i + 1 < edgeRing.size() ? edgeRing[i + 1].e : edgeRing[0].e;
                he.prev = i > 0 ? edgeRing[i - 1].e : edgeRing.back().e;
                he.org = v;
                he.left = edgeRing[i].f;
                edges_[edgeRing[i].e] = he;
            }
        }
    }, subprogress( cb, 0.0f, 0.5f ) );

    if ( !result )
        return result;

    return computeValidsFromEdges( subprogress( cb, 0.5f, 1.0f ) );
}

bool MeshTopology::buildFromManifoldTriangles( const Triangulation & t, const MeshBuilder::BuildSettings & settings, bool * nonManifoldVertsOnly )
{
    MR_TIMER;
    if ( nonManifoldVertsOnly )
        *nonManifoldVertsOnly = false;
    // corner c = 3 * face + k is at vertex t[face][k]; its half-edge goes to the next vertex of the face
    const size_t numCorners = 3 * t.size();
    if ( t.empty() || numCorners >= size_t( INT_MAX ) / 2 || settings.shiftFaceId < 0 || t.size() + settings.shiftFaceId >= size_t( INT_MAX ) )
        return false;
    const ThreeVertIds * tv = t.data();
    auto prevCorner = [] ( int c ) { return c - c % 3 + ( c + 2 ) % 3; };
    // such triangles are not added, as in MeshBuilder
    auto badFace = [&]( size_t f )
    {
        const auto & vs = tv[f];
        return !vs[0].valid() || !vs[1].valid() || !vs[2].valid() || vs[0] == vs[1] || vs[1] == vs[2] || vs[0] == vs[2];
    };
    auto skipFace = [&]( size_t f )
    {
        return ( settings.region && !settings.region->test( FaceId( f ) ) ) || badFace( f );
    };

    struct MaxSkip { int maxVert = -1, numSkipped = 0; };
    const auto ms = parallel_reduce( tbb::blocked_range( size_t( 0 ), t.size() ), MaxSkip{},
        [&] ( const auto & range, MaxSkip curr )
        {
            for ( size_t f = range.begin(); f < range.end(); ++f )
            {
                if ( settings.region && !settings.region->test( FaceId( f ) ) )
                    continue;
                if ( badFace( f ) )
                {
                    ++curr.numSkipped;
                    continue;
                }
                const auto & vs = tv[f];
                curr.maxVert = std::max( { curr.maxVert, int( vs[0] ), int( vs[1] ), int( vs[2] ) } );
            }
            return curr;
        },
        [] ( MaxSkip a, MaxSkip b ) { return MaxSkip{ std::max( a.maxVert, b.maxVert ), a.numSkipped + b.numSkipped }; } );
    if ( ms.maxVert < 0 )
        return false;
    const size_t numVerts = size_t( ms.maxVert ) + 1;

    // twin[c]: the corner whose half-edge goes back along c's edge, -1 on boundary, c itself in a skipped triangle;
    // around each vertex: either one closed fan of triangles, or one or two open fans joined through the holes in the order of their first corners
    // (the order of three or more open fans around a vertex is arbitrary, and MeshBuilder does not create them),
    // nextFanStart[last corner of a fan] = first corner of the next fan
    Buffer<int> twin( numCorners );

    // the corners of each vertex as a linked list in no particular order: lastCorner[v], then nextCorner[c]; all plus 1, 0 is the end
    Vector<std::atomic<int>, VertId> lastCorner( numVerts );
    Buffer<int> nextCorner( numCorners );
    ParallelFor( size_t( 0 ), t.size(), [&]( size_t f )
    {
        const int c0 = int( 3 * f );
        const bool skip = skipFace( f );
        for ( int k = 0; k < 3; ++k )
        {
            if ( skip )
                twin[c0 + k] = c0 + k;
            else
                nextCorner[c0 + k] = lastCorner[tv[f][k]].exchange( c0 + k + 1, std::memory_order_relaxed );
        }
    } );

    // the lists are not needed after the corners of a vertex are collected, so their memory is reused
    auto & vertMinCorner = lastCorner; // plus 1, 0 if none
    auto & nextFanStart = nextCorner;
    struct VertCorner
    {
        int c = -1;
        VertId next, prev; // the other vertices of the triangle
    };
    std::atomic<bool> edgesOk{ true }, vertsOk{ true };
    auto processVert = [&]( VertId v, Vector<VertCorner> & vc )
    {
        const int d = int( vc.size() );
        if ( d == 0 )
            return;
        const bool many = d > 16;
        if ( many )
            std::sort( vc.begin(), vc.end(), []( const VertCorner & a, const VertCorner & b ) { return a.next < b.next; } );
        // index of the only corner at v with given next vertex, -1 if none, -2 if several
        auto findNext = [&]( VertId n )
        {
            int i = -1;
            if ( many )
            {
                auto it = std::lower_bound( vc.begin(), vc.end(), n, []( const VertCorner & a, VertId b ) { return a.next < b; } );
                if ( it == vc.end() || it->next != n )
                    return -1;
                i = int( it - vc.begin() );
                return i + 1 < d && vc[i + 1].next == n ? -2 : i;
            }
            for ( int j = 0; j < d; ++j )
                if ( vc[j].next == n )
                {
                    if ( i >= 0 )
                        return -2;
                    i = j;
                }
            return i;
        };
        int minCorner = INT_MAX;
        for ( int i = 0; i < d; ++i )
        {
            minCorner = std::min( minCorner, vc[i].c );
            const int j = findNext( vc[i].prev );
            if ( j == -2 || ( !settings.allowNonManifoldEdge && findNext( vc[i].next ) == -2 ) )
            {
                edgesOk.store( false, std::memory_order_relaxed ); // three or more triangles share an edge, or two have it in the same direction
                return;
            }
            twin[prevCorner( vc[i].c )] = j >= 0 ? vc[j].c : -1;
        }
        vertMinCorner[v].store( minCorner + 1, std::memory_order_relaxed );
        // a corner starts an open fan if no corner at v has its next vertex as previous
        auto isStart = [&]( int i )
        {
            for ( int j = 0; j < d; ++j )
                if ( vc[j].prev == vc[i].next )
                    return false;
            return true;
        };
        auto walk = [&]( int i ) // returns the index of the last corner of the fan from i and the number of its corners
        {
            int count = 1;
            for ( ;; )
            {
                const int j = findNext( vc[i].prev );
                if ( j < 0 || count > d )
                    return std::pair{ i, count };
                i = j;
                ++count;
            }
        };
        int count = 0, prevLast = -1, firstStartIdx = -1, numFans = 0;
        if ( many )
        {
            // many corners: find the starts by sorting the previous vertices
            Vector<VertId> prevs( d );
            for ( int j = 0; j < d; ++j )
                prevs[j] = vc[j].prev;
            std::sort( prevs.begin(), prevs.end() );
            Vector<int> starts;
            for ( int i = 0; i < d; ++i )
                if ( !std::binary_search( prevs.begin(), prevs.end(), vc[i].next ) )
                    starts.push_back( i );
            std::sort( starts.begin(), starts.end(), [&]( int a, int b ) { return vc[a].c < vc[b].c; } );
            for ( int i : starts )
            {
                auto [last, n] = walk( i );
                count += n;
                ++numFans;
                if ( prevLast >= 0 )
                    nextFanStart[vc[prevLast].c] = vc[i].c;
                else
                    firstStartIdx = i;
                prevLast = last;
            }
        }
        else
        {
            // few corners: visit the starts in the order of their corners
            int lastStartCorner = -1;
            for ( ;; )
            {
                int next = -1;
                for ( int i = 0; i < d; ++i )
                    if ( vc[i].c > lastStartCorner && ( next < 0 || vc[i].c < vc[next].c ) && isStart( i ) )
                        next = i;
                if ( next < 0 )
                    break;
                lastStartCorner = vc[next].c;
                auto [last, n] = walk( next );
                count += n;
                ++numFans;
                if ( prevLast >= 0 )
                    nextFanStart[vc[prevLast].c] = vc[next].c;
                else
                    firstStartIdx = next;
                prevLast = last;
            }
        }
        if ( prevLast >= 0 )
        {
            nextFanStart[vc[prevLast].c] = vc[firstStartIdx].c;
            if ( count != d || numFans > 2 )
                vertsOk.store( false, std::memory_order_relaxed ); // a closed fan besides open ones, or more than two open fans
            return;
        }
        // one closed fan must contain all corners
        int i = 0;
        do
        {
            ++count;
            i = findNext( vc[i].prev );
        } while ( i > 0 && count <= d );
        if ( i != 0 || count != d )
            vertsOk.store( false, std::memory_order_relaxed ); // several closed fans
    };

    // the lists of several vertices are walked together with prefetching, because each step can wait for memory
    constexpr size_t vertsInGroup = 16;
    tbb::enumerable_thread_specific<std::array<Vector<VertCorner>, vertsInGroup>> threadCorners;
    ParallelFor( size_t( 0 ), ( numVerts + vertsInGroup - 1 ) / vertsInGroup, threadCorners, [&]( size_t g, auto & corners )
    {
        const size_t firstVert = g * vertsInGroup;
        const size_t n = std::min( vertsInGroup, numVerts - firstVert );
        int next[vertsInGroup]; // plus 1, 0 is the end
        auto setNext = [&]( size_t i, int c1 )
        {
            next[i] = c1;
            if ( c1 == 0 )
                return;
            MR_PREFETCH( &nextCorner[c1 - 1] );
            MR_PREFETCH( tv + ( c1 - 1 ) / 3 );
        };
        for ( size_t i = 0; i < n; ++i )
        {
            corners[i].clear();
            setNext( i, lastCorner[VertId( firstVert + i )].load( std::memory_order_relaxed ) );
        }
        for ( bool more = true; more; )
        {
            more = false;
            for ( size_t i = 0; i < n; ++i )
            {
                if ( next[i] == 0 )
                    continue;
                const int c = next[i] - 1;
                const auto & vs = tv[c / 3];
                corners[i].push_back( { c, vs[( c + 1 ) % 3], vs[( c + 2 ) % 3] } );
                setNext( i, nextCorner[c] );
                more = true;
            }
        }
        for ( size_t i = 0; i < n; ++i )
            processVert( VertId( firstVert + i ), corners[i] );
    } );
    if ( !edgesOk || !vertsOk )
    {
        if ( nonManifoldVertsOnly )
            *nonManifoldVertsOnly = edgesOk;
        return false;
    }

    // an edge belongs to the corner with the smaller id; edge ids follow faces, then corners
    auto owns = [&]( int c ) { return twin[c] < 0 || c < twin[c]; };
    constexpr size_t facesInBlock = 4096;
    const size_t numBlocks = ( t.size() + facesInBlock - 1 ) / facesInBlock;
    Buffer<int> blockFirstEdge( numBlocks + 1 );
    ParallelFor( size_t( 0 ), numBlocks, [&]( size_t b )
    {
        int n = 0;
        for ( int c = int( 3 * b * facesInBlock ), cEnd = int( 3 * std::min( t.size(), ( b + 1 ) * facesInBlock ) ); c < cEnd; ++c )
            n += owns( c );
        blockFirstEdge[b + 1] = n;
    } );
    blockFirstEdge[0] = 0;
    for ( size_t b = 0; b < numBlocks; ++b )
        blockFirstEdge[b + 1] += blockFirstEdge[b];
    const int numUndirected = blockFirstEdge[numBlocks];
    Buffer<int> faceFirstEdge( t.size() );
    ParallelFor( size_t( 0 ), numBlocks, [&]( size_t b )
    {
        int ue = blockFirstEdge[b];
        for ( size_t f = b * facesInBlock, fEnd = std::min( t.size(), f + facesInBlock ); f < fEnd; ++f )
        {
            faceFirstEdge[f] = ue;
            const int c0 = int( 3 * f );
            ue += owns( c0 ) + owns( c0 + 1 ) + owns( c0 + 2 );
        }
    } );
    // the edge of an owned corner; the other corner of the edge has its sym
    auto ownedEdge = [&]( int c )
    {
        int ue = faceFirstEdge[c / 3];
        for ( int i = c - c % 3; i < c; ++i )
            ue += owns( i );
        return EdgeId( 2 * ue );
    };
    auto edgeOf = [&]( int c ) { return owns( c ) ? ownedEdge( c ) : ownedEdge( twin[c] ).sym(); };

    updateValids_ = false;
    edges_.resizeNoInit( 2 * size_t( numUndirected ) );
    const int shift = settings.shiftFaceId;
    edgePerFace_.resizeNoInit( t.size() + shift );
    std::fill( edgePerFace_.data(), edgePerFace_.data() + shift, EdgeId() );
    ParallelFor( size_t( 0 ), t.size(), [&]( size_t tf )
    {
        const FaceId f( int( tf ) + shift );
        const int c0 = int( 3 * tf );
        if ( twin[c0] == c0 )
        {
            edgePerFace_[f] = EdgeId(); // skipped triangle
            return;
        }
        const EdgeId fe[3] = { edgeOf( c0 ), edgeOf( c0 + 1 ), edgeOf( c0 + 2 ) };
        edgePerFace_[f] = fe[0];
        for ( int k = 0; k < 3; ++k )
        {
            const EdgeId e = fe[k];
            const VertId v = tv[tf][k];
            edges_[e].org = v;
            edges_[e].left = f;
            // next counter-clockwise around v is the half-edge to the previous vertex of the face
            const int pk = ( k + 2 ) % 3;
            const EdgeId h = fe[pk].sym();
            edges_[e].next = h;
            edges_[h].prev = e;
            if ( twin[c0 + pk] < 0 )
            {
                // h is on the boundary: no left face, followed by the first half-edge of the next fan around v
                edges_[h].org = v;
                edges_[h].left = FaceId();
                const EdgeId s = ownedEdge( nextFanStart[c0 + k] );
                edges_[h].next = s;
                edges_[s].prev = h;
            }
        }
    } );

    edgePerVertex_.resizeNoInit( numVerts );
    ParallelFor( edgePerVertex_, [&]( VertId v )
    {
        const int c = vertMinCorner[v].load( std::memory_order_relaxed ) - 1;
        edgePerVertex_[v] = c >= 0 ? edgeOf( c ) : EdgeId();
    } );
    if ( settings.skippedFaceCount )
        *settings.skippedFaceCount = ms.numSkipped;
    if ( settings.region )
    {
        // on output: the triangles not added
        FaceBitSet notAdded( t.size() );
        BitSetParallelForAll( notAdded, [&]( FaceId f )
        {
            if ( settings.region->test( f ) && badFace( f ) )
                notAdded.set( f );
        } );
        *settings.region = std::move( notAdded );
    }
    return computeValidsFromEdges();
}

bool MeshTopology::computeValidsFromEdges( ProgressCallback cb )
{
    MR_TIMER;
    assert( !updateValids_ );

    validVerts_.clear();
    validVerts_.resize( edgePerVertex_.size() );
    auto result = BitSetParallelForAll( validVerts_, [&]( VertId v )
    {
        if ( edgePerVertex_[v].valid() )
            validVerts_.set( v );
    }, subprogress( cb, 0.0f, 0.3f ) );

    if ( !result )
        return result;

    numValidVerts_ = parallel_reduce( tbb::blocked_range( 0_v, VertId{ vertSize() } ), 0,
    [&] ( const auto & range, int curr )
    {
        for ( VertId v = range.begin(); v < range.end(); ++v )
            if ( validVerts_.test( v ) )
                ++curr;
        return curr;
    },
    [] ( auto a, auto b ) { return a + b; } );

    validFaces_.clear();
    validFaces_.resize( edgePerFace_.size() );
    result = BitSetParallelForAll( validFaces_, [&]( FaceId f )
    {
        if ( edgePerFace_[f].valid() )
            validFaces_.set( f );
    }, subprogress( cb, 0.6f, 0.9f ) );

    if ( !result )
        return result;

    numValidFaces_ = parallel_reduce( tbb::blocked_range( 0_f, FaceId{ faceSize() } ), 0,
    [&] ( const auto & range, int curr )
    {
        for ( FaceId f = range.begin(); f < range.end(); ++f )
            if ( validFaces_.test( f ) )
                ++curr;
        return curr;
    },
    [] ( auto a, auto b ) { return a + b; } );

    updateValids_ = true;

    if ( cb && !cb( 1.0f ) )
    {
        return false;
    }

    return true;
}

void MeshTopology::computeAllFromEdges_()
{
    MR_TIMER;

    VertId maxValidVert;
    FaceId maxValidFace;
    for( const auto & he : edges_ )
    {
        maxValidVert = std::max( maxValidVert, he.org );
        maxValidFace = std::max( maxValidFace, he.left );
    }

    edgePerVertex_.clear();
    edgePerVertex_.resize( maxValidVert + 1 );
    validVerts_.clear();
    validVerts_.resize( maxValidVert + 1 );
    numValidVerts_ = 0;

    edgePerFace_.clear();
    edgePerFace_.resize( maxValidFace + 1 );
    validFaces_.clear();
    validFaces_.resize( maxValidFace + 1 );
    numValidFaces_ = 0;

    for ( EdgeId e{0}; e < edges_.size(); ++e )
    {
        const auto & he = edges_[e];
        if ( he.org.valid() )
        {
            if ( !validVerts_.test_set( he.org ) )
            {
                edgePerVertex_[he.org] = e;
                ++numValidVerts_;
            }
        }
        if ( he.left.valid() )
        {
            if ( !validFaces_.test_set( he.left ) )
            {
                edgePerFace_[he.left] = e;
                ++numValidFaces_;
            }
        }
    }
}

namespace
{

/// assigns to every set bit of \p from in increasing order the next new id: first the set bits of \p vacant in increasing order, then the ids from \p end on;
/// calls set( fromId, newId ) for all of them in parallel threads if \p parallel, otherwise in increasing order of fromId;
/// resets the used bits of \p vacant (all of them if not enough) and returns the last assigned id: invalid if none and \p vacant is given, otherwise end - 1
template <typename I, typename F>
I assignNewIds( const TypedBitSet<I> & from, TypedBitSet<I> * vacant, I end, bool parallel, F && set )
{
    static constexpr size_t chunkBlocks = 1024;
    // a set of one chunk has nothing to split between threads, and the parallel passes cost more than this loop
    if ( !parallel || from.size() <= chunkBlocks * BitSet::bits_per_block )
    {
        I last = vacant ? I{} : end - 1;
        for ( auto fromId : from )
        {
            if ( vacant )
            {
                last = vacant->find_next( last );
                if ( !last )
                {
                    vacant->reset();
                    vacant = nullptr;
                    last = end;
                }
            }
            else
                ++last;
            set( fromId, last );
        }
        if ( vacant )
            vacant->reset( I( 0 ), last + 1 );
        return last;
    }

    // the rank of a set bit is found from the numbers of set bits in all preceding chunks of blocks
    auto chunkStarts = [] ( const auto & blocks )
    {
        std::vector<size_t> starts( ( blocks.size() + chunkBlocks - 1 ) / chunkBlocks + 1, 0 );
        ParallelFor( size_t( 0 ), starts.size() - 1, [&] ( size_t c )
        {
            const auto b = c * chunkBlocks;
            starts[c + 1] = countSetBits( blocks.data() + b, std::min( chunkBlocks, blocks.size() - b ) );
        } );
        std::partial_sum( starts.begin(), starts.end(), starts.begin() );
        return starts;
    };
    // calls f( id, rank ) for every set bit
    auto forEachRanked = [&] ( const auto & blocks, const std::vector<size_t> & starts, auto && f )
    {
        ParallelFor( size_t( 0 ), starts.size() - 1, [&] ( size_t c )
        {
            auto rank = starts[c];
            for ( size_t b = c * chunkBlocks, bEnd = std::min( b + chunkBlocks, blocks.size() ); b < bEnd; ++b )
                for ( auto w = blocks[b]; w; w &= w - 1 )
                    f( I( int( b * BitSet::bits_per_block ) + std::countr_zero( w ) ), rank++ );
        } );
    };

    std::vector<I> vacantIds;
    if ( vacant )
    {
        const auto starts = chunkStarts( vacant->bits() );
        vacantIds.resize( starts.back() );
        forEachRanked( vacant->bits(), starts, [&] ( I id, size_t rank ) { vacantIds[rank] = id; } );
    }
    const auto starts = chunkStarts( from.bits() );
    const auto num = starts.back();
    forEachRanked( from.bits(), starts, [&] ( I fromId, size_t rank )
    {
        set( fromId, rank < vacantIds.size() ? vacantIds[rank] : I( int( end ) + int( rank - vacantIds.size() ) ) );
    } );

    if ( !vacant )
        return I( int( end ) + int( num ) - 1 );
    if ( num == 0 )
        return {};
    if ( num <= vacantIds.size() )
    {
        vacant->reset( I( 0 ), vacantIds[num - 1] + 1 );
        return vacantIds[num - 1];
    }
    vacant->reset();
    return I( int( end ) + int( num - vacantIds.size() ) - 1 );
}

} // anonymous namespace

void MeshTopology::addPartByMask( const MeshTopology & from, const FaceBitSet * fromFaces, const PartMapping & map, VacantElements * vacant )
{
    addPartByMask( from, fromFaces, false, {}, {}, map, vacant );
}

bool MeshTopology::addPartByMask( const MeshTopology & from, const FaceBitSet * fromFaces0, bool flipOrientation,
    const std::vector<EdgePath> & thisContours,
    const std::vector<EdgePath> & fromContours,
    const PartMapping & map,
    VacantElements * vacant
    )
{
    MR_TIMER;
    const auto szContours = thisContours.size();
    if ( szContours != fromContours.size() )
        return false;

    const auto & fromFaces = from.getFaceIds( fromFaces0 );
    const auto fcount = fromFaces.count();

    // maps: from index -> to index;
    // use dense map only if requested by the user, otherwise hash map
    auto fmap = map.src2tgtFaces ? std::move( *map.src2tgtFaces ) : FaceMapOrHashMap::createHashMap();
    fmap.resizeReserve( from.faceSize(), fcount );

    auto emap = map.src2tgtEdges ? std::move( *map.src2tgtEdges ) : WholeEdgeMapOrHashMap::createHashMap();
    emap.resizeReserve( from.undirectedEdgeSize(), std::min( 2 * fcount, from.undirectedEdgeSize() ) ); // if whole connected component is copied then ecount=3/2*fcount; if unconnected triangles are copied then ecount=3*fcount

    auto vmap = map.src2tgtVerts ? std::move( *map.src2tgtVerts ) : VertMapOrHashMap::createHashMap();
    vmap.resizeReserve( from.vertSize(), std::min( fcount, from.vertSize() ) ); // if whole connected component is copied then vcount=1/2*fcount; if unconnected triangles are copied then vcount=3*fcount

    // gives the mappings taken from the caller back, whether filled or not
    auto returnMaps = [&]()
    {
        if ( map.src2tgtFaces )
            *map.src2tgtFaces = std::move( fmap );
        if ( map.src2tgtVerts )
            *map.src2tgtVerts = std::move( vmap );
        if ( map.src2tgtEdges )
            *map.src2tgtEdges = std::move( emap );
    };
    auto fail = [&]()
    {
        returnMaps();
        return false;
    };

    // maps: to index -> from index
    if ( map.tgt2srcEdges )
        map.tgt2srcEdges->resizeReserve( undirectedEdgeSize(), std::min( 2 * fcount, from.undirectedEdgeSize() ) );
    if ( map.tgt2srcVerts )
        map.tgt2srcVerts->resizeReserve( vertSize(), std::min( fcount, from.vertSize() ) );
    if ( map.tgt2srcFaces )
        map.tgt2srcFaces->resizeReserve( faceSize(), fcount );

    VertBitSet fromMappedVerts( from.vertSize() );
    // remembers the image of a from-vertex, or returns false if the contours prescribe two different images for it
    auto setVmap = [&] ( VertId key, VertId val )
    {
        if ( !fromMappedVerts.test_set( key ) )
        {
            assert( !getAt( vmap, key ) );
            setAt( vmap, key, val );
            return true;
        }
        return getAt( vmap, key ) == val;
    };

    UndirectedEdgeBitSet fromMappedEdges( from.undirectedEdgeSize() ); //one of fromContours' edge
    HashMap<VertId, int> orgVisits; // how many stitched edges start in a target vertex; allocates only on first insert
    bool multiVisit = false;
    // verify the contours while recording their mappings: nothing in this topology is modified
    // before all the checks pass, so a rejected call leaves it as it was
    for ( int i = 0; i < szContours; ++i )
    {
        const auto & thisContour = thisContours[i];
        const auto & fromContour = fromContours[i];
        const auto sz = thisContour.size();
        if ( sz != fromContour.size() )
            return fail();
        if ( thisContour.empty() )
            continue;
        // either both contours are closed or both are open
        if ( ( from.org( fromContour.front() ) == from.dest( fromContour.back() ) ) !=
             ( org( thisContour.front() ) == dest( thisContour.back() ) ) )
            return fail();
        for ( int j = 0; j < sz; ++j )
        {
            auto e = fromContour[j];
            auto e1 = thisContour[j];
            if ( !e || !e1 || !from.hasEdge( e ) || !hasEdge( e1 ) )
                return fail();
            if ( left( e1 ) )
                return fail(); // the side of this edge to be stitched is occupied
            if ( flipOrientation ? from.isLeftInRegion( e, fromFaces0 ) : from.isLeftInRegion( e.sym(), fromFaces0 ) )
                return fail(); // the side of from edge to be stitched is occupied
            if ( getAt( emap, e.undirected() ) )
                return fail(); // from edge is stitched twice
            if ( !setVmap( from.org( e ), org( e1 ) ) || !setVmap( from.dest( e ), dest( e1 ) ) )
                return fail();
            setAt( emap, e.undirected(), e.even() ? e1 : e1.sym() );
            fromMappedEdges.set( e.undirected() );
            if ( ++orgVisits[org( e1 )] == 2 )
                multiVisit = true;
        }
    }

    // a stitched edge takes its next/prev from its from-edge, so that neighbour must be stitched or copied here as well
    auto addedFrom = [&]( EdgeId e )
    {
        return fromMappedEdges.test( e.undirected() ) ||
            ( fromFaces0 ? from.isInnerOrBdEdge( e, fromFaces0 ) : !from.isLoneEdge( e ) );
    };
    for ( const auto & fromContour : fromContours )
        for ( EdgeId e : fromContour )
            if ( !addedFrom( flipOrientation ? from.prev( e ) : from.next( e ) ) ||
                 !addedFrom( flipOrientation ? from.next( e.sym() ) : from.prev( e.sym() ) ) )
                return fail();

    // a target vertex the contours visit more than once can be left with several disjoint edge rings
    // by the stitching (e.g. filling a pinched hole loop with a patch pinched at the same vertex closes
    // each lobe into its own pillow); simulate the future ring at every such vertex and reject the call
    // unless all its stitched edges fall in one cycle
    if ( multiVisit )
    {
        HashMap<VertId, std::vector<std::pair<EdgeId, EdgeId>>> ports; // vertex -> its stitched ( this-edge, from-edge ) pairs
        for ( int i = 0; i < szContours; ++i )
            for ( int j = 0; j < int( thisContours[i].size() ); ++j )
                if ( const EdgeId e1 = thisContours[i][j]; orgVisits[org( e1 )] > 1 )
                    ports[org( e1 )].push_back( { e1, fromContours[i][j] } );

        auto fromNbr = [&]( EdgeId p ) { return flipOrientation ? from.prev( p ) : from.next( p ); };
        auto fromCopied = [&]( EdgeId p )
        {
            return fromFaces0 ? from.isInnerOrBdEdge( p, fromFaces0 ) : !from.isLoneEdge( p );
        };
        for ( const auto & vertPorts : ports )
        {
            const auto & vports = vertPorts.second; // clang < 16 cannot capture a structured binding in a lambda
            // the same target edge stitched to two different from-edges would get its ring records
            // written twice (equal from-edges were rejected above via emap)
            bool repeatedFromOrg = false;
            for ( int a = 0; a + 1 < int( vports.size() ); ++a )
                for ( int b = a + 1; b < int( vports.size() ); ++b )
                {
                    if ( vports[a].first == vports[b].first )
                        return fail();
                    if ( from.org( vports[a].second ) == from.org( vports[b].second ) )
                        repeatedFromOrg = true;
                }
            // every corner is filled by its own from-vertex: each patch fan is a linear splice into
            // its own gap of the single present ring, so the result is a single ring for sure
            if ( !repeatedFromOrg )
                continue;
            auto pairedFrom = [&]( EdgeId e1 ) -> EdgeId
            {
                for ( const auto & [te, fe] : vports )
                    if ( te == e1 )
                        return fe;
                return {};
            };
            // the future ring successor of a stitched this-edge, jumping over the patch back to the
            // next stitched this-edge of the same target vertex; invalid if the simulation cannot proceed
            auto nextStitched = [&]( EdgeId fromEdge ) -> EdgeId
            {
                EdgeId x = fromNbr( fromEdge );
                for ( auto guard = from.edgeSize(); guard > 0; --guard )
                {
                    if ( auto m = mapEdge( emap, x ) )
                    {
                        // in the target: walk the present ring to the next redirected edge
                        for ( auto g1 = edgeSize(); g1 > 0; --g1 )
                        {
                            if ( pairedFrom( m ) )
                                return m;
                            m = next( m );
                        }
                        return {};
                    }
                    if ( !fromCopied( x ) )
                        return {}; // a ring gap closed by the near-stitch fix-ups below: leave such inputs to them as before
                    x = fromNbr( x );
                }
                return {};
            };
            int reached = 0;
            EdgeId cur = vports.front().first;
            bool unsupported = false;
            do
            {
                ++reached;
                cur = nextStitched( pairedFrom( cur ) );
                if ( !cur || reached > int( vports.size() ) )
                {
                    unsupported = true; // cannot be simulated: keep the old behavior for such inputs
                    break;
                }
            } while ( cur != vports.front().first );
            if ( !unsupported && reached < int( vports.size() ) )
                return fail(); // the vertex would be split into more than one edge ring
        }
    }

    // fill all maps
    VertBitSet fromCopiedVerts; // except for moved vertices
    UndirectedEdgeBitSet fromCopiedEdges; // except for moved edges
    {
        tbb::task_group taskGroup;
        taskGroup.run( [&] ()
        {
            // copy vertices
            if ( fromFaces0 )
                fromCopiedVerts = getIncidentVerts( from, *fromFaces0 ) - fromMappedVerts;
            else
                fromCopiedVerts = from.getValidVerts() - fromMappedVerts;

            // the maps given by the caller as hash maps or the inverse maps are filled in order
            const bool parallel = vmap.getMap() && !map.tgt2srcVerts;
            auto * vacantVerts = vacant ? &vacant->verts : nullptr;
            // the vacant vertices that get used become valid: the bits of unused ones are flipped twice
            if ( updateValids_ && vacantVerts )
                validVerts_ ^= *vacantVerts;
            const auto lastNewVert = assignNewIds( fromCopiedVerts, vacantVerts, edgePerVertex_.endId(), parallel, [&] ( VertId fromV, VertId v )
            {
                assert( !getAt( vmap, fromV ) );
                setAt( vmap, fromV, v );
                if ( map.tgt2srcVerts )
                    map.tgt2srcVerts->pushBack( v, fromV );
            } );
            if ( updateValids_ )
            {
                if ( vacantVerts )
                    validVerts_ ^= *vacantVerts;
                numValidVerts_ += int( fromCopiedVerts.count() );
            }

            if ( edgePerVertex_.size() < lastNewVert + 1 )
            {
                if ( updateValids_ )
                    validVerts_.autoResizeSet( edgePerVertex_.endId(), lastNewVert + 1 - edgePerVertex_.size(), true );
                edgePerVertex_.resizeNoInit( lastNewVert + 1, ReserveMode::Grow ); // not to reallocate on every addPart
            }
        } );

        taskGroup.run( [&] ()
        {
            // copy faces
            const bool parallel = fmap.getMap() && !map.tgt2srcFaces;
            auto * vacantFaces = vacant ? &vacant->faces : nullptr;
            if ( updateValids_ && vacantFaces )
                validFaces_ ^= *vacantFaces;
            const auto lastNewFace = assignNewIds( fromFaces, vacantFaces, edgePerFace_.endId(), parallel, [&] ( FaceId fromF, FaceId f )
            {
                setAt( fmap, fromF, f );
                if ( map.tgt2srcFaces )
                    map.tgt2srcFaces->pushBack( f, fromF );
            } );
            if ( updateValids_ )
            {
                if ( vacantFaces )
                    validFaces_ ^= *vacantFaces;
                numValidFaces_ += int( fromFaces.count() );
            }

            if ( edgePerFace_.size() < lastNewFace + 1 )
            {
                if ( updateValids_ )
                    validFaces_.autoResizeSet( edgePerFace_.endId(), lastNewFace + 1 - edgePerFace_.size(), true );
                edgePerFace_.resizeNoInit( lastNewFace + 1, ReserveMode::Grow );
            }
        } );

        // copy edges
        if ( fromFaces0 )
            fromCopiedEdges = getIncidentEdges( from, *fromFaces0 ) - fromMappedEdges;
        else
            fromCopiedEdges = from.findNotLoneUndirectedEdges() - fromMappedEdges;

        const auto endEdge = UndirectedEdgeId( edges_.endId() );
        const auto lastNewEdge = assignNewIds( fromCopiedEdges, vacant ? &vacant->edges : nullptr, endEdge,
            emap.getMap() && !map.tgt2srcEdges, [&] ( UndirectedEdgeId fromUe, UndirectedEdgeId ue )
        {
            assert( !getAt( emap, fromUe ) );
            assert( ue >= endEdge || isLoneEdge( ue ) );
            setAt( emap, fromUe, EdgeId( ue ) );
            if ( map.tgt2srcEdges )
                map.tgt2srcEdges->pushBack( ue, EdgeId{ fromUe } );
        } );
        if ( edges_.size() < 2 * ( lastNewEdge + 1 ) )
            edges_.resizeNoInit( 2 * ( lastNewEdge + 1 ), ReserveMode::Grow );
        taskGroup.wait();
    }

    // in case of open contours, some nearby edges have to be updated
    std::vector<EdgePair> prevNextEdges;
    for ( int i = 0; i < szContours; ++i )
    {
        const auto & thisContour = thisContours[i];
        const auto & fromContour = fromContours[i];
        const auto sz = thisContour.size();
        for ( int j = 0; j < sz; ++j )
        {
            auto e = fromContour[j];
            auto e1 = thisContour[j];

            EdgeId eNx = e.sym();
            for ( ;;) // loop is needed in case of some ring part is not in fromPart, so find next edge in fromPart
            {
                eNx = flipOrientation ? from.prev( eNx ) : from.next( eNx );
                auto cf = flipOrientation ? from.right( eNx ) : from.left( eNx );
                if ( getAt( fmap, cf ) || eNx == e.sym() )
                    break;
            }
            if ( !fromMappedEdges.test( eNx.undirected() ) )
            {
                auto e1Nx = prev( e1.sym() );
                prevNextEdges.emplace_back( e1Nx, mapEdge( emap, eNx ) );
            }

            EdgeId ePr = e;
            for ( ;;) // loop is needed in case of some ring part is not in fromPart, so find prev edge in fromPart
            {
                ePr = flipOrientation ? from.next( ePr ) : from.prev( ePr );
                auto cf = flipOrientation ? from.left( ePr ) : from.right( ePr );
                if ( getAt( fmap, cf ) || ePr == e )
                    break;
            }
            if ( !fromMappedEdges.test( ePr.undirected() ) )
            {
                auto e1Pr = next( e1 );
                prevNextEdges.emplace_back( mapEdge( emap, ePr ), e1Pr );
            }
        }
    }

    // update records of stitched edges
    for ( int i = 0; i < szContours; ++i )
    {
        const auto & thisContour = thisContours[i];
        const auto & fromContour = fromContours[i];
        const auto sz = thisContour.size();
        assert( sz == fromContour.size() );
        for ( int j = 0; j < sz; ++j )
        {
            auto e = fromContour[j];
            auto e1 = thisContour[j];

            {
                assert ( fromMappedEdges.test( e.undirected() ) );
                assert( !left( e1 ) );
                HalfEdgeRecord & toHe = edges_[e1];
                const HalfEdgeRecord & fromHe = from.edges_[e];
                toHe.next = mapEdge( emap, flipOrientation ? fromHe.prev : fromHe.next );
                assert( toHe.next );
                if ( auto left = flipOrientation ? from.edges_[e.sym()].left : fromHe.left )
                    toHe.left = getAt( fmap, left );
            }
            {
                HalfEdgeRecord & toHe = edges_[e1.sym()];
                const HalfEdgeRecord & fromHe = from.edges_[e.sym()];
                toHe.prev = mapEdge( emap, flipOrientation ? fromHe.next : fromHe.prev );
                assert( toHe.prev );
            }
        }
    }

    // translate edge records
    BitSetParallelFor( fromCopiedEdges, [&]( UndirectedEdgeId fromUe )
    {
        auto e0 = from.edges_[EdgeId{ fromUe }];
        auto e1 = from.edges_[EdgeId{ fromUe }.sym()];
        from.translate_( e0, e1, fmap, vmap, emap, flipOrientation );

        const UndirectedEdgeId nue = getAt( emap, fromUe );
        const EdgeId ne{ nue };
        edges_[ne] = e0;
        edges_[ne.sym()] = e1;
    } );

    // translate vertex records
    BitSetParallelFor( fromCopiedVerts, [&]( VertId v )
    {
        for ( auto fromE : orgRing( from, v ) )
            if ( auto e = mapEdge( emap, fromE ) )
            {
                edgePerVertex_[getAt( vmap, v )] = e;
                return;
            }
        assert( !"at least one edge of vertex must be copied" );
    } );

    // translate face records
    BitSetParallelFor( fromFaces, [&]( FaceId f )
    {
        for ( auto fromE : leftRing( from, f ) )
            if ( auto e = mapEdge( emap, fromE ) )
            {
                edgePerFace_[getAt( fmap, f )] = flipOrientation ? e.sym() : e;
                return;
            }
        assert( !"at least one edge of face must be copied" );
    } );

    // update near stitch edges
    for ( const auto& [ePr, eNx] : prevNextEdges )
    {
        assert( org( ePr ) == org( eNx ) );
        assert( !left( ePr ) );
        assert( !right( eNx ) );

        edges_[ePr].next = eNx;
        edges_[eNx].prev = ePr;
    }

#ifndef NDEBUG
    if ( map.tgt2srcEdges )
        if ( auto m = map.tgt2srcEdges->getMap() )
            assert( m->size() == undirectedEdgeSize() );
    if ( map.tgt2srcVerts )
        if ( auto m = map.tgt2srcVerts->getMap() )
            assert( m->size() == vertSize() );
    if ( map.tgt2srcFaces )
        if ( auto m = map.tgt2srcFaces->getMap() )
            assert( m->size() == faceSize() );
#endif

    returnMaps();
    return true;
}

void MeshTopology::rotateTriangles()
{
    MR_TIMER;

    ParallelFor( edgePerFace_, [&] ( FaceId f )
    {
        EdgeId emin = edgePerFace_[f];
        if ( !emin.valid() )
            return;
        VertId vmin = org( emin );
        for ( EdgeId e : leftRing0( *this, emin ) )
        {
            VertId v = org( e );
            if ( v < vmin )
            {
                vmin = v;
                emin = e;
            }
        }
        edgePerFace_[f] = emin;
    } );
}

void MeshTopology::pack( FaceMap * outFmap, VertMap * outVmap, WholeEdgeMap * outEmap, bool rearrangeTriangles )
{
    MR_TIMER;

    if ( rearrangeTriangles )
        rotateTriangles();
    MeshTopology packed;
    packed.vertReserve( numValidVerts() );
    packed.faceReserve( numValidFaces() );
    packed.edgeReserve( 2 * computeNotLoneUndirectedEdges() );
    packed.addPart( *this, outFmap, outVmap, outEmap, rearrangeTriangles );
    *this = std::move( packed );
}

inline EdgeId getAt( const Buffer<UndirectedEdgeId, UndirectedEdgeId> & bmap, EdgeId key )
{
    EdgeId res;
    if ( key )
    {
        res = bmap[ key.undirected() ];
        if ( key.odd() )
            res = res.sym();
    }
    return res;
}

void MeshTopology::pack( const PackMapping & map )
{
    MR_TIMER;

    Vector<EdgeId, EdgeId> newNext;
    newNext.resizeNoInit( 2 * map.e.tsize );
    ParallelFor( 0_ue, UndirectedEdgeId( edges_.size() / 2 ), [&]( UndirectedEdgeId oldUe )
    {
        UndirectedEdgeId newUe = map.e.b[oldUe];
        if ( !newUe )
            return;
        EdgeId newE0 = newUe;
        EdgeId oldE0 = oldUe;
        newNext[newE0] = getAt( map.e.b, edges_[oldE0].next );

        EdgeId newE1 = newE0.sym();
        EdgeId oldE1 = oldE0.sym();
        newNext[newE1] = getAt( map.e.b, edges_[oldE1].next );
    } );

    if ( edges_.size() != newNext.size() )
    {
        assert( edges_.size() > newNext.size() );
        edges_ = {}; // free memory
        edges_.resizeNoInit( newNext.size() );
    }
    ParallelFor( newNext, [&]( EdgeId e )
    {
        const auto ne = newNext[e];
        edges_[e].next = ne;
        edges_[e].org = VertId{};
        edges_[e].left = FaceId{};
        edges_[ne].prev = e;
    } );
    newNext = {}; // free memory

    Vector<EdgeId, FaceId> newEdgePerFace;
    newEdgePerFace.resizeNoInit( map.f.tsize );
    ParallelFor( edgePerFace_, [&]( FaceId oldf )
    {
        auto newf = map.f.b[oldf];
        if ( !newf )
            return;
        newEdgePerFace[newf] = getAt( map.e.b, edgePerFace_[oldf] );
        // calling setLeft_() here is slower, then fillLeft_() below
    } );
    edgePerFace_ = std::move( newEdgePerFace );
    assert( edgePerFace_.size() == numValidFaces_ );
    fillLeft_();
    validFaces_.clear();
    validFaces_.resize( edgePerFace_.size(), true );

    Vector<EdgeId, VertId> newEdgePerVertex;
    newEdgePerVertex.resizeNoInit( map.v.tsize );
    ParallelFor( edgePerVertex_, [&]( VertId oldv )
    {
        auto newv = map.v.b[oldv];
        if ( !newv )
            return;
        newEdgePerVertex[newv] = getAt( map.e.b, edgePerVertex_[oldv] );
        // calling setOrg_() here is slower, then fillOrg_() below
    } );
    edgePerVertex_ = std::move( newEdgePerVertex );
    assert( edgePerVertex_.size() == numValidVerts_ );
    fillOrg_();
    validVerts_.clear();
    validVerts_.resize( edgePerVertex_.size(), true );

    updateValids_ = true;
}

/// reorders elements given \ref map: old -> new, a getter \ref get and a setter \ref put
template<typename T, typename G, typename P>
static void shuffle( const BMap<Id<T>, Id<T>> & map, G && get, P && put )
{
    MR_TIMER;

    TaggedBitSet<T> replacedByNew( map.tsize );
    for ( Id<T> i{0}; i < map.b.size(); ++i )
    {
        if ( replacedByNew.test( i ) )
            continue;
        auto j = map.b[i];
        if ( !j || i == j )
            continue;
        if ( j < i )
        {
            // value at #j has been copied already
            put( j, get( i ) );
            continue;
        }
        auto storedVal = get( j );
        put( j, get( i ) );
        replacedByNew.set( j );
        for ( j = map.b[j]; j > i; j = map.b[j] )
        {
            assert ( !replacedByNew.test( j ) );
            auto tmp = get( j );
            put( j, storedVal );
            replacedByNew.set( j );
            storedVal = tmp;
        }
        if ( j )
            put( j, storedVal );
    }
}

void MeshTopology::packMinMem( const PackMapping & map )
{
    MR_TIMER;
    assert( map.f.tsize == numValidFaces_ );
    assert( map.v.tsize == numValidVerts_ );
    assert( map.e.tsize <= edgeSize() );

    Timer m( "shuffle" );
    tbb::task_group group;

    group.run( [&] ()
    {
        shuffle( map.f,
            [&]( FaceId f ) { return edgePerFace_[f]; },
            [&]( FaceId f, EdgeId val ) { edgePerFace_[f] = val; } );
        edgePerFace_.resize( numValidFaces_ );
    } );

    group.run( [&] ()
    {
        shuffle( map.v,
            [&]( VertId v ) { return edgePerVertex_[v]; },
            [&]( VertId v, EdgeId val ) { edgePerVertex_[v] = val; } );
        edgePerVertex_.resize( numValidVerts_ );
    } );

    group.run( [&] ()
    {
        validFaces_.clear();
        validFaces_.resize( numValidFaces_, true );
    } );

    group.run( [&] ()
    {
        validVerts_.clear();
        validVerts_.resize( numValidVerts_, true );
    } );

    shuffle( map.e,
        [&]( UndirectedEdgeId ue ) { return std::make_pair( edges_[ EdgeId{ue} ], edges_[ EdgeId{ue}.sym() ] ); },
        [&]( UndirectedEdgeId ue, const auto & val ) { edges_[ EdgeId{ue} ] = val.first; edges_[ EdgeId{ue}.sym() ] = val.second; } );
    edges_.resize( 2 * map.e.tsize );

    group.wait();

    m.restart( "translate" );
    ParallelFor( 0_ue, UndirectedEdgeId( map.e.tsize ), [&] ( UndirectedEdgeId ue )
    {
        auto translateHalfEdge = [&]( HalfEdgeRecord & he )
        {
            he.next = getAt( map.e.b, he.next );
            he.prev = getAt( map.e.b, he.prev );
            he.org = getAt( map.v.b, he.org );
            he.left = getAt( map.f.b, he.left );
        };
        translateHalfEdge( edges_[ EdgeId{ue} ] );
        translateHalfEdge( edges_[ EdgeId{ue}.sym() ] );
    } );

    ParallelFor( 0_f, FaceId( map.f.tsize ), [&] ( FaceId f )
    {
        edgePerFace_[f] = getAt( map.e.b, edgePerFace_[f] );
    } );

    ParallelFor( 0_v, VertId( map.v.tsize ), [&] ( VertId v )
    {
        edgePerVertex_[v] = getAt( map.e.b, edgePerVertex_[v] );
    } );

    updateValids_ = true;
}

void MeshTopology::write( std::ostream & s ) const
{
    // write edges
    auto numEdges = (std::uint32_t)edges_.size();
    s.write( (const char*)&numEdges, 4 );
    s.write( (const char*)edges_.data(), edges_.size() * sizeof(HalfEdgeRecord) );

    // write verts
    auto numVerts = (std::uint32_t)edgePerVertex_.size();
    s.write( (const char*)&numVerts, 4 );
    s.write( (const char*)edgePerVertex_.data(), edgePerVertex_.size() * sizeof(EdgeId) );

    // write faces
    auto numFaces = (std::uint32_t)edgePerFace_.size();
    s.write( (const char*)&numFaces, 4 );
    s.write( (const char*)edgePerFace_.data(), edgePerFace_.size() * sizeof(EdgeId) );
}

Expected<void> MeshTopology::read( std::istream & s, ProgressCallback callback )
{
    updateValids_ = false;

    // read edges
    std::uint32_t numEdges;
    s.read( (char*)&numEdges, 4 );
    if ( !s )
        return unexpected( std::string( "Stream reading error" ) );

    const auto streamSize = getStreamSize( s );
    if ( size_t( streamSize ) < numEdges * sizeof( HalfEdgeRecord ) )
        return unexpected( std::string( "Stream reading error: stream is too short" ) ); // stream is too short

    edges_.resize( numEdges );
    if ( !readByBlocks( s, ( char* )edges_.data(), edges_.size() * sizeof( HalfEdgeRecord ),
        callback ? [callback] ( float v )
    {
        return callback( v / 3.f );
    } : callback ) )
        return unexpectedOperationCanceled();

    // read verts
    std::uint32_t numVerts;
    s.read( (char*)&numVerts, 4 );
    if ( !s )
        return unexpected( std::string( "Stream reading error" ) );
    edgePerVertex_.resize( numVerts );
    if ( !readByBlocks( s, (char*)edgePerVertex_.data(), edgePerVertex_.size() * sizeof( EdgeId ),
        callback ? [callback] ( float v )
    {
        return callback( ( 1.f + v ) / 3.f );
    } : callback ) )
        return unexpectedOperationCanceled();

    // read faces
    std::uint32_t numFaces;
    s.read( (char*)&numFaces, 4 );
    if ( !s )
        return unexpected( std::string( "Stream reading error" ) );
    edgePerFace_.resize( numFaces );
    if ( !readByBlocks( s, (char*)edgePerFace_.data(), edgePerFace_.size() * sizeof( EdgeId ),
        callback ? [callback] ( float v )
    {
        return callback( ( 2.f + v ) / 3.f );
    } : callback ) )
        return unexpectedOperationCanceled();

    computeValidsFromEdges();

    if ( !s.good() )
        return unexpected( std::string( "Stream reading error" ) );
    if ( !checkValidity() )
        return unexpected( std::string( "Data is invalid" ) );
    return {};
}


bool MeshTopology::checkValidity( ProgressCallback cb, bool allVerts ) const
{
    MR_TIMER;

    #define CHECK(x) { assert(x); if (!(x)) return false; }
    CHECK( updateValids_ );
    const auto vSize = edgePerVertex_.size();
    CHECK( vSize == validVerts_.size() )
    const auto fSize = edgePerFace_.size();
    CHECK( fSize == validFaces_.size() )

    std::atomic<bool> failed{ false };
    const auto parCheck = [&]( bool b )
    {
        if ( !b )
            failed.store( true, std::memory_order_relaxed );
        return b;
    };

    auto result = ParallelFor( edges_, [&] (const EdgeId& e)
    {
        if ( failed.load( std::memory_order_relaxed ) )
            return;
        const auto& edge = edges_[e];
        parCheck( edge.next < edges_.size() && edges_[edge.next].prev == e );
        parCheck( edge.prev < edges_.size() && edges_[edge.prev].next == e );
        auto v = edge.org;
        if ( allVerts && !isLoneEdge( e ) )
            parCheck( v.valid() );
        if ( v )
        {
            parCheck( validVerts_.test( v ) );
            // check that vertex v is manifold - there is only one ring of edges around it
            parCheck( v < edgePerVertex_.size() && edgePerVertex_[v] && fromSameOriginRing( edgePerVertex_[v], e ) );
        }
        if ( auto f = edge.left )
        {
            parCheck( validFaces_.test( f ) );
            // check that face f is manifold - there is only one ring of edges around it
            parCheck( f < edgePerFace_.size() && edgePerFace_[f] && fromSameLeftRing( edgePerFace_[f], e ) );
        }
    }, subprogress( cb, 0.0f, 0.3f ) );

    if ( !result )
        return false;
    CHECK( !failed );

    std::atomic<int> realValidVerts{ 0 };

    result = ParallelFor( edgePerVertex_, [&] (const VertId& v)
    {
        int myValidVerts = 0;

        if ( failed.load( std::memory_order_relaxed ) )
            return;
        if ( edgePerVertex_[v].valid() )
        {
            ++myValidVerts;
            parCheck( validVerts_.test( v ) );
            if ( parCheck( edgePerVertex_[v] < edges_.size() && edges_[edgePerVertex_[v]].org == v ) )
                for ( EdgeId e : orgRing( *this, v ) )
                    parCheck( org(e) == v );
        }
        else
        {
            parCheck( !validVerts_.test( v ) );
        }
        realValidVerts.fetch_add( myValidVerts, std::memory_order_relaxed );
    }, subprogress( cb, 0.3f, 0.6f ) );

    if ( !result )
        return false;

    CHECK( !failed );
    CHECK( numValidVerts_ == realValidVerts );

    std::atomic<int> realValidFaces{ 0 };

    result = ParallelFor( edgePerFace_, [&] (const FaceId& f)
    {
        int myValidFaces = 0;

        if ( failed.load( std::memory_order_relaxed ) )
            return;
        if ( edgePerFace_[f].valid() )
        {
            ++myValidFaces;
            parCheck( validFaces_.test( f ) );
            if ( parCheck( edgePerFace_[f] < edges_.size() && edges_[edgePerFace_[f]].left == f ) )
                for ( EdgeId e : leftRing( *this, f ) )
                    parCheck( left(e) == f );
        }
        else
        {
            parCheck( !validFaces_.test( f ) );
        }
        realValidFaces.fetch_add( myValidFaces, std::memory_order_relaxed );
    }, subprogress( cb, 0.6f, 1.0f ) );

    if ( !result )
        return false;

    CHECK( !failed );
    CHECK( numValidFaces_ == realValidFaces );

    return true;
}

} //namespace MR
