#include <cuda_runtime.h>
#include "common.hpp"

#define CUDA(call) do { cudaError_t err=(call); if (err!=cudaSuccess) \
    throw std::runtime_error(std::string(#call)+" failed: "+cudaGetErrorString(err)); \
} while (0)

// One persistent slot per block index. Launches are ordered in one stream,
// so no two thread blocks ever update a slot at the same time.
__device__ Result warp_reduce(Result r) {
    for (int step=16; step; step>>=1) {
        Result s;
        s.best=__shfl_down_sync(0xffffffff,r.best,step);
        s.i=__shfl_down_sync(0xffffffff,r.i,step);
        s.j=__shfl_down_sync(0xffffffff,r.j,step);
        s.sum=__shfl_down_sync(0xffffffff,r.sum,step);
        r.merge(s);
    }
    return r;
}

__device__ void accumulate(Result local,Result* slots) {
    __shared__ int score[8], row[8], col[8];
    __shared__ uint32_t sum[8];
    int x=threadIdx.x, warp=x/32, lane=x%32;
    local=warp_reduce(local);
    if (lane==0) {
        score[warp]=local.best; row[warp]=local.i;
        col[warp]=local.j; sum[warp]=local.sum;
    }
    __syncthreads();
    if (warp==0) {
        Result r;
        if (lane<int(blockDim.x)/32) {
            r.best=score[lane]; r.i=row[lane]; r.j=col[lane]; r.sum=sum[lane];
        }
        r=warp_reduce(r);
        if (lane==0) slots[blockIdx.x].merge(r);
    }
}

__global__ void clear_slots(Result* slots,int count) {
    int x=blockIdx.x*blockDim.x+threadIdx.x;
    if (x<count) slots[x]=Result{};
}
__global__ void finish(Result* slots,int count,Result* answer) {
    Result r;
    for (int x=threadIdx.x; x<count; x+=blockDim.x) r.merge(slots[x]);
    if (threadIdx.x==0) *answer=Result{};
    __syncthreads();
    accumulate(r,answer);
}

__global__ void diagonal(const char* a,const char* b,int d,int lo,int hi,Scores s,
                         const int* older,const int* prev,int* curr,Result* slots) {
    int i=lo+blockIdx.x*blockDim.x+threadIdx.x;
    Result r;
    if (i<=hi) {
        int j=d-i;
        int v=cell(j==1 ? 0:older[i-1],prev[i-1],j==1 ? 0:prev[i],a[i],b[j],s);
        curr[i]=v;
        r.add(v,i,j);
    }
    accumulate(r,slots);
}

// One thread owns one local row. Shared memory contains only borders and
// rotating diagonals. The optimized path reuses west and NW in registers.
template<bool Fast>
__global__ void tile_wave(const char* a,const char* b,int n,int m,Scores s,
                          int t,int d,int first,int* top,int* west,int* corners,
                          Result* slots) {
    int r=first+blockIdx.x;
    int x=r*t, y=(d-r)*t;
    int h=min(t,n-x), w=min(t,m-y);
    int i=threadIdx.x+1, stride=t+1;
    extern __shared__ int shared[];
    int* north=shared;
    int* left=north+stride;
    int* prev=left+stride;
    int* curr=prev+stride;
    int* older=curr+stride;
    char* cached_b=reinterpret_cast<char*>(older);
    if (i<=w) {
        north[i]=top[y+i];
        if (Fast) cached_b[i]=b[y+i];
    }
    if (i<=h) left[i]=west[x+i];
    if (i==1) {
        north[0]=left[0]=corners[r];
        corners[r]=top[y+w];
    }
    __syncthreads();
    Result local;
    int last=(Fast && i<=h) ? left[i]:0;
    int nw_reg=(Fast && i<=h) ? left[i-1]:0;
    char ai=i<=h ? a[x+i]:0;
    for (int k=2; k<=h+w; ++k) {
        int j=k-i;
        if (i<=h && j>=1 && j<=w) {
            int up=i==1 ? north[j]:prev[i-1];
            int nw=Fast ? nw_reg : (i==1 ? north[j-1] : (j==1 ? left[i-1]:older[i-1]));
            int l=Fast ? last : (j==1 ? left[i]:prev[i]);
            int v=cell(nw,up,l,ai,Fast ? cached_b[j]:b[y+j],s);
            curr[i]=v;
            if (Fast) {
                nw_reg=up;
                last=v;
                if (i==h) north[j]=v;
            } else {
                if (i==h) top[y+j]=v;
                if (j==w) west[x+i]=v;
            }
            local.add(v,x+i,y+j);
        }
        __syncthreads();
        int* reusable=Fast ? prev:older;
        older=prev;
        prev=curr;
        curr=reusable;
    }
    if (Fast) {
        // Coalesce border writes across lanes after the last barrier.
        if (i<=h) west[x+i]=last;
        if (i<=w) top[y+i]=north[i];
    }
    accumulate(local,slots);
}

static size_t allocated=0;
template<class T> static T* device(size_t n) {
    T* p=nullptr;
    CUDA(cudaMalloc(&p,n*sizeof(T)));
    allocated+=n*sizeof(T);
    return p;
}

int main(int argc,char** argv) try {
    Config c=parse(argc,argv);
    const int n=c.n, m=c.m, t=c.tile;
    bool naive=c.mode=="naive", fast=c.mode=="optimized";
    if (!naive && !fast && c.mode!="tiled")
        throw std::invalid_argument("expected naive, tiled or optimized");
    if (!naive && t>256) throw std::invalid_argument("GPU tile must be in [1,256]");
    int nr=1+(n-1)/t, nc=1+(m-1)/t;
    int count=naive ? 1+(std::min(n,m)-1)/256 : std::min(nr,nc);
    auto a=generate(2*c.seed,n), b=generate(2*c.seed+1,m);
    char* da=device<char>(n+1);
    char* db=device<char>(m+1);
    CUDA(cudaMemcpy(da,a.data(),a.size(),cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(db,b.data(),b.size(),cudaMemcpyHostToDevice));
    size_t words=naive ? 3ull*(n+1) : size_t(n)+m+2+nr;
    int* data=device<int>(words);
    CUDA(cudaMemset(data,0,words*sizeof(int)));
    Result* slots=device<Result>(count);
    Result* answer=device<Result>(1);
    cudaEvent_t begin,end;
    CUDA(cudaEventCreate(&begin));
    CUDA(cudaEventCreate(&end));
    clear_slots<<<1+(count-1)/256,256>>>(slots,count);
    CUDA(cudaGetLastError());
    CUDA(cudaEventRecord(begin));
    if (naive) {
        int* older=data;
        int* prev=older+n+1;
        int* curr=prev+n+1;
        for (int d=2; d<=n+m; ++d) {
            int lo=std::max(1,d-m), hi=std::min(n,d-1);
            diagonal<<<1+(hi-lo)/256,256>>>(da,db,d,lo,hi,c.scores,older,prev,curr,slots);
            std::swap(older,prev);
            std::swap(prev,curr);
        }
    } else {
        int* top=data;
        int* west=top+m+1;
        int* corners=west+n+1;
        int threads=(t+31)/32*32;
        int bytes=(t+1)*(fast ? 4*sizeof(int)+sizeof(char):5*sizeof(int));
        for (int d=0; d<nr+nc-1; ++d) {
            int first=std::max(0,d-nc+1), last=std::min(d,nr-1);
            int blocks=last-first+1;
            if (fast)
                tile_wave<true><<<blocks,threads,bytes>>>(da,db,n,m,c.scores,t,d,first,
                                                         top,west,corners,slots);
            else
                tile_wave<false><<<blocks,threads,bytes>>>(da,db,n,m,c.scores,t,d,first,
                                                          top,west,corners,slots);
        }
    }
    CUDA(cudaGetLastError());
    finish<<<1,256>>>(slots,count,answer);
    CUDA(cudaGetLastError());
    CUDA(cudaEventRecord(end));
    CUDA(cudaEventSynchronize(end));
    float ms=0;
    CUDA(cudaEventElapsedTime(&ms,begin,end));
    Result result;
    CUDA(cudaMemcpy(&result,answer,sizeof(result),cudaMemcpyDeviceToHost));
    emit(result,ms/1000.0,peak_kib(),allocated);
    CUDA(cudaEventDestroy(begin)); CUDA(cudaEventDestroy(end));
    CUDA(cudaFree(da)); CUDA(cudaFree(db)); CUDA(cudaFree(data));
    CUDA(cudaFree(slots)); CUDA(cudaFree(answer));
} catch (const std::exception& e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
