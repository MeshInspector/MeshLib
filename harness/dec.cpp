// decimateMesh timing on one mesh, several setting variants, alternating reps:
//   dec <mesh> <target verts> <reps> <variant>...    variant = parts:mode:pack[:packOpt]  mode p=PackedMesh a=AABBTree
// prints variant,min s,avg s,load+prep,verts after,faces after,hash, and per run the time when the top progress first reached 0.2 / 0.92
#include <MRMesh/MRMeshDecimate.h>
#include <MRMesh/MRMeshLoad.h>
#include <MRMesh/MRMesh.h>
#include <MRMesh/MRMeshProject.h>
#include <MRMesh/MRParallelFor.h>
#include <MRMesh/MRBitSetParallelFor.h>
#include <cmath>
#include <MRMesh/MRSystem.h>
#include <MRMesh/MRTimer.h>
#include <MRMesh/MRBitSet.h>
#include <MRMesh/MRBuffer.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <climits>
#include <optional>
#include <atomic>
#include <cstring>
#include <cfloat>
#include <string>
#include <vector>
#include <tbb/global_control.h>
#include <tbb/task_arena.h>
#include <MRMesh/MRMakeSphereMesh.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
static double cpuSec() { FILETIME a,b,k,u; GetProcessTimes( GetCurrentProcess(), &a, &b, &k, &u ); auto f=[](FILETIME t){ return ( (unsigned long long)t.dwHighDateTime << 32 | t.dwLowDateTime ) * 1e-7; }; return f(k)+f(u); }
#else
#include <sys/resource.h>
static double cpuSec() { rusage u{}; getrusage( RUSAGE_SELF, &u ); return u.ru_utime.tv_sec + u.ru_stime.tv_sec + 1e-6 * ( u.ru_utime.tv_usec + u.ru_stime.tv_usec ); }
#endif
using namespace MR;
using clk = std::chrono::steady_clock;

// with perf record --control=fifo:<DEC_PERF_CTL>,<DEC_PERF_ACK> -D -1: profiles only the decimation
static void perfControl( const char * cmd )
{
    const char * ctl = std::getenv( "DEC_PERF_CTL" );
    const char * ack = std::getenv( "DEC_PERF_ACK" );
    if ( !ctl || !ack )
        return;
    if ( FILE * f = std::fopen( ctl, "w" ) )
    {
        std::fputs( cmd, f );
        std::fclose( f );
    }
    if ( FILE * f = std::fopen( ack, "r" ) )
    {
        char buf[16];
        (void)std::fgets( buf, sizeof( buf ), f );
        std::fclose( f );
    }
}

// DEC_AFFINITY = hex mask of the logical processors to run on (the P-cores of a hybrid CPU); also opts out of power throttling,
// which moves a long single-threaded run of a service's child process to the E-cores
static void pinProcess()
{
#ifdef _WIN32
    const char * a = std::getenv( "DEC_AFFINITY" );
    if ( !a || !*a )
        return;
    const auto mask = (DWORD_PTR)std::strtoull( a, nullptr, 16 );
    const BOOL okA = SetProcessAffinityMask( GetCurrentProcess(), mask );
    PROCESS_POWER_THROTTLING_STATE st{};
    st.Version = PROCESS_POWER_THROTTLING_CURRENT_VERSION;
    st.ControlMask = PROCESS_POWER_THROTTLING_EXECUTION_SPEED;
    st.StateMask = 0;
    const BOOL okT = SetProcessInformation( GetCurrentProcess(), ProcessPowerThrottling, &st, sizeof( st ) );
    const BOOL okP = SetPriorityClass( GetCurrentProcess(), ABOVE_NORMAL_PRIORITY_CLASS );
    printf( "# affinity %llx %d, no throttling %d, priority %d\n", (unsigned long long)mask, (int)okA, (int)okT, (int)okP );
#endif
}

static uint64_t hashMesh( const Mesh & m )
{
    uint64_t h = 1469598103934665603ull;
    auto add = [&]( const void * p, size_t n )
    {
        auto b = (const unsigned char *)p;
        for ( size_t i = 0; i < n; ++i ) { h ^= b[i]; h *= 1099511628211ull; }
    };
    for ( auto v : m.topology.getValidVerts() )
        add( &m.points[v], sizeof( Vector3f ) );
    for ( auto f : m.topology.getValidFaces() )
    {
        auto vs = m.topology.getTriVerts( f );
        add( &vs, sizeof( vs ) );
    }
    return h;
}

struct Var { std::string name; int parts = 32; bool aabb = false; bool pack = true; bool packOpt = false; bool between = true; bool opt = true; float err = 0; double meanD = 0, rmsD = 0, maxD = 0; long long flips = 0, asp20 = 0, asp100 = 0; double best = 1e30, sum = 0; uint64_t hash = 0; int nv = 0, nf = 0; };

int main( int argc, char ** argv )
{
    setvbuf( stdout, nullptr, _IONBF, 0 );
    pinProcess();
    if ( argc < 5 )
        return 2;
    const int target = atoi( argv[2] );
    const int reps = atoi( argv[3] );
    std::vector<Var> vars;
    for ( int i = 4; i < argc; ++i )
    {
        Var v; v.name = argv[i];
        char mode = 'p'; int pack = 1, po = 0, bw = 1, op = 1;
        sscanf( argv[i], "%d:%c:%d:%d:%d:%d", &v.parts, &mode, &pack, &po, &bw, &op ); v.between = bw != 0; v.opt = op != 0;
        v.aabb = mode == 'a'; v.pack = pack != 0; v.packOpt = po != 0;
        vars.push_back( v );
    }
#ifdef __EMSCRIPTEN__
    const bool noStats = true; // the environment of node is not visible to getenv(), and the stats need much memory
#else
    const bool noStats = std::getenv( "DEC_NOSTATS" ) != nullptr;
#endif
    std::optional<tbb::global_control> gc;
    if ( auto t = std::getenv( "DEC_THREADS" ) ) gc.emplace( tbb::global_control::max_allowed_parallelism, atoi( t ) );
    printf( "# tbb max concurrency %d\n", tbb::this_task_arena::max_concurrency() );
    if ( std::getenv( "DEC_TIMING" ) ) setupLoggerByDefault();
    auto t0 = clk::now();
    // sphere:<million verts> = a generated noisy sphere in cache-friendly order, for machines without the scan
    Expected<Mesh> res;
    if ( !strncmp( argv[1], "sphere:", 7 ) )
    {
        const int nv = int( atof( argv[1] + 7 ) * 1e6 );
        Mesh sm = makeSphere( { .radius = 1.0f, .numMeshVertices = nv } );
        uint32_t seed = 777;
        auto rnd = [&] { seed = seed * 1664525u + 1013904223u; return float( seed >> 8 ) / float( 1 << 24 ) - 0.5f; };
        const float a = 0.2f / std::sqrt( (float)nv );
        for ( auto & p : sm.points )
            p *= 1 + a * rnd() + 0.02f * std::sin( 15 * p.x ) * std::cos( 11 * p.y );
        sm.packOptimally();
        res = std::move( sm );
    }
    else
        res = MeshLoad::fromAnySupportedFormat( argv[1] );
    if ( !res )
    {
        fprintf( stderr, "cannot load: %s\n", res.error().c_str() );
        return 1;
    }
    Mesh mesh = std::move( *res );
    printf( "# loaded %d verts %d faces in %.1f s\n", mesh.topology.numValidVerts(), mesh.topology.numValidFaces(),
        std::chrono::duration<double>( clk::now() - t0 ).count() );

    for ( int r = 0; r < reps; ++r )
        for ( auto & v : vars )
        {
            Mesh m = mesh;
            auto s0 = clk::now(); const double c0 = cpuSec();
            if ( v.packOpt )
                m.packOptimally();
            if ( std::getenv( "DEC_INVAL" ) )
            {
                auto i0 = clk::now();
                m.invalidateCaches();
                printf( "# invalidateCaches %.3f s\n", std::chrono::duration<double>( clk::now() - i0 ).count() );
            }
            const double tPackOpt = std::chrono::duration<double>( clk::now() - s0 ).count();
            const int numVertsBefore = m.topology.numValidVerts();
            DecimateSettings ds;
            ds.strategy = DecimateStrategy::MinimizeError;
            ds.maxError = std::numeric_limits<float>::max();
            ds.maxDeletedVertices = numVertsBefore - target;
            if ( auto e = std::getenv( "DEC_MAXERR" ) )
            {
                ds.maxError = (float)atof( e );
                ds.maxDeletedVertices = INT_MAX;
            }
            ds.packMesh = v.pack;
            ds.optimizeVertexPos = v.opt;
            ds.subdivideParts = v.parts;
            ds.decimateBetweenParts = v.between;
#ifdef HAS_PARTS_MODE
            if ( v.aabb )
                ds.partsMode = DecimatePartsMode::AABBTree;
#endif
            double t02 = -1, t092 = -1;
            ds.progressCallback = [&]( float p )
            {
                const double t = std::chrono::duration<double>( clk::now() - s0 ).count();
                if ( p >= 0.2f && t02 < 0 ) t02 = t;
                if ( p >= 0.92f && t092 < 0 ) t092 = t;
                return true;
            };
            perfControl( "enable\n" );
            auto dr = decimateMesh( m, ds );
            perfControl( "disable\n" );
            const double sec = std::chrono::duration<double>( clk::now() - s0 ).count() - tPackOpt;
            v.best = std::min( v.best, sec );
            v.sum += sec;
            if ( r == 0 )
            {
                v.hash = hashMesh( m );
                v.nv = m.topology.numValidVerts();
                v.nf = m.topology.numValidFaces();
                v.err = dr.errorIntroduced;
            }
            if ( r == 0 && !noStats )
            {
                const int N = 2000000; const int step = mesh.topology.vertSize() / N;
                std::vector<double> d( N, 0 );
                ParallelFor( 0, N, [&]( int i ) { VertId u( i * step ); if ( mesh.topology.hasVert( u ) ) d[i] = std::sqrt( findProjection( mesh.points[u], m ).distSq ); } );
                for ( double x : d ) { v.meanD += x; v.rmsD += x * x; v.maxD = std::max( v.maxD, x ); }
                v.meanD /= N; v.rmsD = std::sqrt( v.rmsD / N );
                std::atomic<long long> fl{ 0 }, a20{ 0 }, a100{ 0 };
                BitSetParallelFor( m.topology.getValidFaces(), [&]( FaceId f )
                {
                    const auto a = m.triangleAspectRatio( f );
                    if ( a > 20 ) ++a20;
                    if ( a > 100 ) ++a100;
                    const auto pr = findProjection( m.triCenter( f ), mesh );
                    if ( dot( m.normal( f ), mesh.normal( pr.proj.face ) ) < 0 ) ++fl;
                } );
                v.flips = fl; v.asp20 = a20; v.asp100 = a100;
            }
            printf( "# rep %d %s: %.2f s cpu %.1f s (packOpt %.2f, prep->0.2 at %.2f, between-parts from %.2f) deleted verts %d\n",
                r, v.name.c_str(), sec, cpuSec() - c0, tPackOpt, t02, t092, dr.vertsDeleted );
        }
    if ( std::getenv( "DEC_TIMING" ) ) printTimingTree( 0.05 );
    for ( auto & v : vars )
        printf( "%s,%.2f,%.2f,%d,%d,err %g mean %.3g rms %.3g max %.3g flips %lld asp>20 %lld asp>100 %lld,%016llx\n", v.name.c_str(), v.best, v.sum / reps, v.nv, v.nf, v.err, v.meanD, v.rmsD, v.maxD, v.flips, v.asp20, v.asp100, (unsigned long long)v.hash );
}
