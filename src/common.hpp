#pragma once
#include <stdint.h>
#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#else
#include <sys/resource.h>
#endif

static uint32_t fmix32(uint32_t x) {        /* MurmurHash3 finalizer */
    x ^= x >> 16;  x *= 0x85EBCA6Bu;
    x ^= x >> 13;  x *= 0xC2B2AE35u;
    x ^= x >> 16;  return x;
}
/* k-th character (k = 1, 2, ...) of the sequence with stream id sid */
static char seq_char(uint32_t sid, uint32_t k) {
    return "ACGT"[fmix32(sid ^ (k * 0x9E3779B9u)) >> 30];
}

struct Scores { int match, mismatch, gap; };
struct Config {
    std::string mode;
    int n, m, id, tile, block;
    Scores scores;
    uint32_t seed;
};

inline int number(const char* s, int minimum) {
    char* end;
    errno = 0;
    long x = std::strtol(s, &end, 10);
    if (errno || s == end || *end || x < minimum || x > INT_MAX)
        throw std::invalid_argument("invalid integer argument");
    return int(x);
}
inline Config parse(int argc, char** argv) {
    if (argc < 4 || argc > 7)
        throw std::invalid_argument("usage: program MODE N M [ID=5 [T=64 [B=256]]]");
    static constexpr Scores table[] = {
        {2,-3,-4}, {3,-3,-5}, {2,-2,-4}, {3,-4,-5},
        {2,-4,-3}, {3,-3,-6}, {2,-3,-5}, {3,-4,-6}
    };
    int id = argc >= 5 ? number(argv[4],0) : 5;
    Config c{argv[1],number(argv[2],1),number(argv[3],1),id,
             argc >= 6 ? number(argv[5],1) : 64,
             argc >= 7 ? number(argv[6],1) : 256,
             table[id%8],1000u*uint32_t(id)+17u};
    if (int64_t(c.n)+c.m >= INT_MAX || std::min(c.n,c.m) > INT_MAX/c.scores.match)
        throw std::invalid_argument("input exceeds 32-bit index or score range");
    return c;
}

inline std::vector<char> generate(uint32_t stream, int count, int offset=0) {
    std::vector<char> s(count+1);
    for (int k=1; k<=count; ++k) s[k]=seq_char(stream,offset+k);
    return s;
}

#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif
HD inline int larger(int a, int b) {return a>b ? a:b;}
HD inline int cell(int nw, int up, int left, char a, char b, Scores s) {
    return larger(0,larger(nw+(a==b ? s.match:s.mismatch),larger(up,left)+s.gap));
}

// An empty partial result loses even against a zero-valued interior cell.
struct Result {
    int best=-1, i=INT_MAX, j=INT_MAX;
    uint32_t sum=0;
    HD void consider(int v, int row, int col) {
        if (v>best || (v==best && (row<i || (row==i && col<j)))) {
            best=v; i=row; j=col;
        }
    }
    HD void add(int v,int row,int col) {
        sum+=uint32_t(v);
        consider(v,row,col);
    }
    HD void merge(const Result& other) {
        sum+=other.sum;
        consider(other.best,other.i,other.j);
    }
};
inline unsigned long long peak_kib() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS stats{};
    if (GetProcessMemoryInfo(GetCurrentProcess(), &stats, sizeof(stats)))
        return stats.PeakWorkingSetSize/1024;
    return 0;
#else
    rusage stats{};
    getrusage(RUSAGE_SELF,&stats);
    return stats.ru_maxrss;
#endif
}
inline void emit(Result r, double seconds, unsigned long long peak,
                 unsigned long long device_bytes=0) {
    std::printf("best=%d i=%d j=%d checksum=%u time=%.9f\n",r.best,r.i,r.j,
                unsigned(r.sum),seconds);
    if (std::getenv("SW_METRICS"))
        std::fprintf(stderr,"peak_kib=%llu device_bytes=%llu\n",peak,device_bytes);
}
