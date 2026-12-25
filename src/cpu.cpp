#include "cpu.hpp"

static Result diagonals(const char* a, const char* b, int n, int m, Scores s,
                        int* storage) {
    Result total;
    #pragma omp parallel
    {
        Result local;
        int* older=storage;
        int* prev=older+n+1;
        int* curr=prev+n+1;
        for (int d=2; d<=n+m; ++d) {
            int lo=std::max(1,d-m), hi=std::min(n,d-1);
            #pragma omp for schedule(static)
            for (int i=lo; i<=hi; ++i) {
                int j=d-i;
                // The j=0 boundary was never written in this buffer.
                int v=cell(j==1 ? 0:older[i-1],prev[i-1],j==1 ? 0:prev[i],a[i],b[j],s);
                curr[i]=v;
                local.add(v,i,j);
            }
            // Pointers are private. The omp for barrier published all cells.
            std::swap(older,prev);
            std::swap(prev,curr);
        }
        #pragma omp critical
        total.merge(local);
    }
    return total;
}

int main(int argc, char** argv) try {
    Config c=parse(argc,argv);
    const int n=c.n, m=c.m;
    auto a=generate(2*c.seed,n), b=generate(2*c.seed+1,m);
    Result r;
    double start;
    std::vector<int> u, v, corners;
    if (c.mode=="seq") {
        u.resize(m+1); v.resize(m+1);
        int* p=u.data(); int* q=v.data();
        start=omp_get_wtime();
        r=rows(a.data(),b.data(),n,m,0,0,c.scores,p,q);
    } else if (c.mode=="diag") {
        u.resize(3ull*(n+1));
        start=omp_get_wtime();
        r=diagonals(a.data(),b.data(),n,m,c.scores,u.data());
    } else if (c.mode=="tiled") {
        u.resize(m+1); v.resize(n+1); corners.resize(1+(n-1)/c.tile);
        start=omp_get_wtime();
        r=tiles(a.data(),b.data(),n,m,0,0,c.tile,c.scores,
                u.data(),v.data(),corners.data());
    } else throw std::invalid_argument("expected seq, diag or tiled");
    double seconds=omp_get_wtime()-start;
    emit(r,seconds,peak_kib());
} catch (const std::exception& e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
