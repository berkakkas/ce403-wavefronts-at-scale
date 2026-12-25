#include "cpu.hpp"
#include <mpi.h>

// Five independent round-trip batches per size, after unrecorded warmups.
static void pingpong(int rank,int size) {
    if (size!=2) throw std::invalid_argument("pingpong requires two ranks");
    std::vector<char> buffer(1<<24,'p');
    if (!rank) std::puts("bytes,trial,round_trips,elapsed_s,one_way_s");
    for (int bytes=1; bytes<=1<<24; bytes*=2) {
        int count=std::clamp((1<<22)/bytes,5,2000);
        auto exchange=[&]() {
            if (rank==0) {
                MPI_Send(buffer.data(),bytes,MPI_BYTE,1,1,MPI_COMM_WORLD);
                MPI_Recv(buffer.data(),bytes,MPI_BYTE,1,2,MPI_COMM_WORLD,MPI_STATUS_IGNORE);
            } else {
                MPI_Recv(buffer.data(),bytes,MPI_BYTE,0,1,MPI_COMM_WORLD,MPI_STATUS_IGNORE);
                MPI_Send(buffer.data(),bytes,MPI_BYTE,0,2,MPI_COMM_WORLD);
            }
        };
        for (int z=0; z<4; ++z) exchange();
        for (int trial=1; trial<=5; ++trial) {
            MPI_Barrier(MPI_COMM_WORLD);
            double start=MPI_Wtime();
            for (int z=0; z<count; ++z) exchange();
            double elapsed=MPI_Wtime()-start;
            if (!rank) std::printf("%d,%d,%d,%.12g,%.12g\n",bytes,trial,count,elapsed,elapsed/(2*count));
        }
    }
}

static void align(const Config& c, int rank, int size) {
    const bool hybrid=c.mode=="hybrid";
    if (!hybrid && c.mode!="mpi") throw std::invalid_argument("expected mpi, hybrid or pingpong");
    const int w=c.m/size+(rank<c.m%size);
    const int col0=rank*(c.m/size)+std::min(rank,c.m%size);
    const int height=std::min(c.block,c.n);
    auto a=generate(2*c.seed,c.n), b=generate(2*c.seed+1,w,col0);
    std::vector<int> top(w+1), scratch(hybrid ? 0:w+1), edge(height+1);
    std::vector<int> corner(1+(height-1)/c.tile);
    int* prev=top.data(); int* curr=scratch.data();
    Result local, global;

    MPI_Barrier(MPI_COMM_WORLD);
    const double start=MPI_Wtime();
    // Ranks beyond M have no columns but still participate in collectives.
    for (int off=0; w && off<c.n; ) {
        int h=std::min(height,c.n-off);
        if (rank)
            MPI_Recv(edge.data(),h+1,MPI_INT,rank-1,0,MPI_COMM_WORLD,MPI_STATUS_IGNORE);
        else
            std::fill_n(edge.data(),h+1,0);
        if (hybrid) {
            const int old_right=top[w];
            local.merge(tiles(a.data()+off,b.data(),h,w,off,col0,c.tile,c.scores,
                              top.data(),edge.data(),corner.data()));
            edge[0]=old_right;
        } else {
            local.merge(rows(a.data()+off,b.data(),h,w,off,col0,c.scores,prev,curr,edge.data()));
        }
        if (rank+1<std::min(size,c.m))
            MPI_Send(edge.data(),h+1,MPI_INT,rank+1,0,MPI_COMM_WORLD);
        off+=h;
    }
    MPI_Reduce(&local.sum,&global.sum,1,MPI_UINT32_T,MPI_SUM,0,MPI_COMM_WORLD);
    MPI_Allreduce(&local.best,&global.best,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
    uint64_t pos=UINT64_MAX, first=0;
    if (local.best==global.best) pos=uint64_t(local.i-1)*c.m+(local.j-1);
    MPI_Reduce(&pos,&first,1,MPI_UINT64_T,MPI_MIN,0,MPI_COMM_WORLD);
    global.i=int(first/c.m)+1;
    global.j=int(first%c.m)+1;
    double elapsed=MPI_Wtime()-start, seconds=0;
    MPI_Reduce(&elapsed,&seconds,1,MPI_DOUBLE,MPI_MAX,0,MPI_COMM_WORLD);
    auto peak=peak_kib();
    unsigned long long max_peak=0;
    MPI_Reduce(&peak,&max_peak,1,MPI_UNSIGNED_LONG_LONG,MPI_MAX,0,MPI_COMM_WORLD);
    if (!rank) emit(global,seconds,max_peak);
}

int main(int argc, char** argv) {
    int provided, rank, size;
    MPI_Init_thread(&argc,&argv,MPI_THREAD_FUNNELED,&provided);
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    MPI_Comm_size(MPI_COMM_WORLD,&size);
    try {
        if (provided<MPI_THREAD_FUNNELED) throw std::runtime_error("MPI_THREAD_FUNNELED needed");
        if (argc==2 && std::string(argv[1])=="pingpong") pingpong(rank,size);
        else align(parse(argc,argv),rank,size);
    } catch (const std::exception& e) {
        if (!rank) std::fprintf(stderr,"%s\n",e.what());
        MPI_Abort(MPI_COMM_WORLD,1);
        return 1;
    }
    MPI_Finalize();
}
