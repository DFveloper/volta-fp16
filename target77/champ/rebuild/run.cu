#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>

#include <cutlass/cutlass.h>
#include <cutlass/gemm/device/gemm.h>
#include <cutlass/epilogue/thread/linear_combination.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

#define CHECK(x) do { \
    auto rc = (x); \
    if (int(rc) != 0) { \
        fprintf(stderr, "%s: error=%d line=%d\n", \
                #x, int(rc), __LINE__); \
        exit(1); \
    } \
} while(0)

#include "monitor.h"
#ifdef PTX_LAYOUT
#include "native.cuh"
#endif
using H = cutlass::half_t;

using Gemm = cutlass::gemm::device::Gemm<
    H, cutlass::layout::RowMajor,
    H, cutlass::layout::ColumnMajor,
    float, cutlass::layout::RowMajor,
    float,
    cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm70,

    cutlass::gemm::GemmShape<TM,TN,TK>,
    cutlass::gemm::GemmShape<WM,WN,TK>,
    cutlass::gemm::GemmShape<8,8,4>,

    cutlass::epilogue::thread::LinearCombination<
        float,4,float,float
#if VAR == 9 || VAR == 12 || VAR == 18 || VAR == 26
        ,cutlass::epilogue::thread::ScaleType::Nothing
#endif
    >,

    cutlass::gemm::threadblock::
        GemmIdentityThreadblockSwizzle<SW>,

    2,
    8,
    8,
    (SERIAL != 0)
>;

template<class T>
T* alloc(size_t n) {
    T* p = nullptr;
    CHECK(cudaMalloc(&p, n*sizeof(T)));
    return p;
}

template<class F>
double measure(F fn, int reps,const char *name,int round) {
    cudaEvent_t a,b;

    CHECK(cudaEventCreate(&a));
    CHECK(cudaEventCreate(&b));

    for(int i=0; i<(reps>=256?128:48); ++i)
        fn();

    CHECK(cudaDeviceSynchronize());
    boundary(name,round);
    measuring=true;
    std::thread monitor(sample,name,round);
    CHECK(cudaEventRecord(a));

    for(int i=0; i<reps; ++i)
        fn();

    CHECK(cudaEventRecord(b));
    CHECK(cudaEventSynchronize(b));

    boundary(name,round);
    measuring=false; monitor.join();
    float ms = 0;

    CHECK(cudaEventElapsedTime(&ms,a,b));
    CHECK(cudaEventDestroy(a));
    CHECK(cudaEventDestroy(b));

    return double(ms)*1000.0/reps;
}

static uint32_t hash4(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

int main(int argc,char** argv) {
    if(argc != 7)
        return 1;

    int m = atoi(argv[1]);
    int n = atoi(argv[2]);
    int k = atoi(argv[3]);

    std::string input = argv[4];

    int reps = atoi(argv[5]);
    int rounds = atoi(argv[6]);

    if(m <= 0 || m>4096 || n != 4096 || k != 4096 ||
       m%TM || n%TN || k%TK ||
       reps <= 0 || rounds <= 0)
        return 1;

    if(input != "uniform" &&
       input != "seed" && input != "scaled" &&
       input != "e2m1")
        return 1;

    size_t na = size_t(m)*k;
    size_t nb = size_t(n)*k;
    size_t nc = size_t(m)*n;

    std::vector<half> ha(na),hb(nb);

    std::mt19937 rng(input=="seed"?2026:19);
    std::uniform_real_distribution<float> dist(-1,1);

    auto init = [&](std::vector<half>& v,
                    unsigned seed) {

        if(input == "e2m1") {
            const float lut[] = {
                0,.5f,1,1.5f,2,3,4,6
            };

            for(size_t i=0; i<v.size()/64; ++i) {
                for(int sub=0; sub<4; ++sub) {
                    for(int j=0; j<8; ++j) {

                        uint32_t x = hash4(
                            uint32_t(i*64+sub*16+j)
                            + seed*13
                        );

                        unsigned a = x&15;
                        unsigned b = (x>>8)&15;

                        float va = lut[a&7]/128.f;
                        float vb = lut[b&7]/128.f;

                        if(a&8) va = -va;
                        if(b&8) vb = -vb;

                        v[i*64+sub*16+j] =
                            __float2half_rn(va);

                        v[i*64+sub*16+j+8] =
                            __float2half_rn(vb);
                    }
                }
            }
        } else {
            float s = input == "scaled"
                    ? 1.f/128.f : 1.f;

            for(auto& x : v)
                x = __float2half_rn(dist(rng)*s);
        }
    };

    init(ha,123);
    init(hb,456);

    H* a = alloc<H>(na);
    H* b = alloc<H>(nb);

    float* c   = alloc<float>(nc);
    float* ref = alloc<float>(nc);

    CHECK(cudaMemcpy(a,ha.data(),na*2,
                     cudaMemcpyHostToDevice));

    CHECK(cudaMemcpy(b,hb.data(),nb*2,
                     cudaMemcpyHostToDevice));

    CHECK(cudaMemset(c,0,nc*4));
    CHECK(cudaMemset(ref,0,nc*4));

    float alpha = 1.f;
    float beta = 0.f;

    cublasHandle_t handle;
    CHECK(cublasCreate(&handle));

    auto blas = [&]() {
        CHECK(cublasGemmEx(
            handle,
            CUBLAS_OP_T,
            CUBLAS_OP_N,
            n,m,k,
            &alpha,
            b,CUDA_R_16F,k,
            a,CUDA_R_16F,k,
            &beta,
            ref,CUDA_R_32F,n,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP
        ));
    };

    CHECK(nvmlInit());
    CHECK(nvmlDeviceGetHandleByUUID(getenv("CUDA_VISIBLE_DEVICES"),&dev));
    Gemm op;

    int main_rows=m,main_cols=n;
#if VAR >= 13
    using Tail=cutlass::gemm::device::Gemm<
        H,cutlass::layout::RowMajor,H,cutlass::layout::ColumnMajor,float,cutlass::layout::RowMajor,
        float,cutlass::arch::OpClassTensorOp,cutlass::arch::Sm70,
        cutlass::gemm::GemmShape<(VAR==24?256:128),(VAR==24?64:128),((VAR==27 || VAR>=30)?64:32)>,
        cutlass::gemm::GemmShape<(VAR>=14?64:32),(VAR==13?64:32),((VAR==27 || VAR>=30)?64:32)>,
        cutlass::gemm::GemmShape<8,8,4>,
        cutlass::epilogue::thread::LinearCombination<float,4,float,float,(VAR==26?cutlass::epilogue::thread::ScaleType::Nothing:cutlass::epilogue::thread::ScaleType::Default)>,
        cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<8>,2,8,8,false>;
    Tail tail;
    if(m==4096 || (m==2048 && VAR!=24)){
#if VAR == 28 || VAR == 29
        main_cols=3840;
        Tail::Arguments t({m,n-main_cols,k},{a,k},{b+main_cols*k,k},
            {c+main_cols,n},{c+main_cols,n},{alpha,beta},1);
#else
        main_rows=m/640*640;
        Tail::Arguments t({m-main_rows,n,k},{a+main_rows*k,k},{b,k},
            {c+main_rows*n,n},{c+main_rows*n,n},{alpha,beta},1);
#endif
        CHECK(Tail::can_implement(t));
        CHECK(tail.initialize(t));
        using TKern=Tail::GemmKernel;
        int tb;
        if(sizeof(TKern::SharedStorage)>49152) CHECK(cudaFuncSetAttribute(cutlass::Kernel<TKern>,cudaFuncAttributeMaxDynamicSharedMemorySize,sizeof(TKern::SharedStorage)));
        CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&tb,cutlass::Kernel<TKern>,TKern::kThreadCount,sizeof(TKern::SharedStorage)));
        fprintf(stderr,"tail CTAs/SM %d threads %d shared %zu\n",tb,TKern::kThreadCount,sizeof(TKern::SharedStorage));
    }
#endif
    typename Gemm::Arguments args(
        {main_rows,main_cols,k},
        {a,k},
        {b,k},
        {c,n},
        {c,n},
        {alpha,beta},
        1
    );

    CHECK(Gemm::can_implement(args));

    size_t ws = Gemm::get_workspace_size(args);
    void* workspace = nullptr;

    if(ws)
        CHECK(cudaMalloc(&workspace,ws));

    CHECK(op.initialize(args,workspace));

#ifdef PTX_LAYOUT
    auto ap=(uint4*)a,bp=(uint4*)b;
    if(PTX_LAYOUT){
        ap=alloc<uint4>(na/8); bp=alloc<uint4>(nb/8);
        auto pa=[&](){pack<<<na/2048,256>>>((uint4*)a,ap,m,PTX_LAYOUT);};
        auto pb=[&](){pack<<<nb/2048,256>>>((uint4*)b,bp,n,PTX_LAYOUT);};
        double ta=measure(pa,128,"packA",0);
        double tb=measure(pb,128,"packB",0);
        fprintf(stderr,"packA_us=%.6f packB_us=%.6f\n",ta,tb);
    }
    auto custom=[&](){native<PTX_LAYOUT><<<dim3(m/128,n/128),128>>>(ap,bp,c,m);};
    int blocks;
    CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,native<PTX_LAYOUT>,128,0));
    fprintf(stderr,"blocks=%d threads=128 dynamic=0\n",blocks);
#else
    auto custom = [&]() {
        CHECK(op());
#if VAR >= 13
        if((main_rows<m || main_cols<n)) CHECK(tail());
#endif
    };

    int blocks;
    using Kernel=Gemm::GemmKernel;
    if(sizeof(Kernel::SharedStorage)>49152) CHECK(cudaFuncSetAttribute(cutlass::Kernel<Kernel>,cudaFuncAttributeMaxDynamicSharedMemorySize,sizeof(Kernel::SharedStorage)));
    CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,cutlass::Kernel<Kernel>,Kernel::kThreadCount,sizeof(Kernel::SharedStorage)));
    fprintf(stderr,"blocks=%d threads=%d dynamic=%zu\n",blocks,Kernel::kThreadCount,sizeof(Kernel::SharedStorage));

#endif
    blas();
    custom();

    CHECK(cudaDeviceSynchronize());

    std::vector<float> x(nc),y(nc);

    CHECK(cudaMemcpy(x.data(),ref,nc*4,
                     cudaMemcpyDeviceToHost));

    CHECK(cudaMemcpy(y.data(),c,nc*4,
                     cudaMemcpyDeviceToHost));

    double dot=0,yy=0;
    double err = 0;
    double norm = 0;
    double maxabs = 0;

    for(size_t i=0; i<nc; ++i) {
        if(!std::isfinite(x[i]) ||
           !std::isfinite(y[i]))
            return 2;

        double d = double(x[i])-double(y[i]);

        dot+=double(x[i])*y[i]; yy+=double(y[i])*y[i];
        err += d*d;
        norm += double(x[i])*double(x[i]);
        maxabs = std::max(maxabs,std::abs(d));
    }

    double l2 = sqrt(err/(norm > 0 ? norm : 1));

    fprintf(stderr,
        "relative_L2=%.9g max_abs=%.9g\n",
        l2,maxabs
    );

    double ce=0,cn=0;
    for(int i=0;i<128;i++){
        int row=hash4(i+13)%m,col=hash4(i+432)%n;
        double sum=0;
        for(int j=0;j<k;j++) sum+=double(__half2float(ha[row*k+j]))*__half2float(hb[col*k+j]);
        double d=sum-y[row*n+col];
        ce+=d*d; cn+=sum*sum;
    }
    fprintf(stderr,"finite=1 cosine=%.12g exact=%d cpuL2=%.9g\n",dot/sqrt(norm*yy),!memcmp(x.data(),y.data(),nc*4),sqrt(ce/cn));
#if VAR >= 13
    if(l2<=1e-4 && ce<=1e-8*cn && getenv("PARTS") && (main_rows<m || main_cols<n)){
        double first=measure([&](){ CHECK(op()); },256,"main",0);
        double last=measure([&](){ CHECK(tail()); },1024,"tail",0);
        fprintf(stderr,"main_us=%.6f tail_us=%.6f\n",first,last);
    }
#endif
    if(getenv("CHECK_ONLY")) rounds=0;
    if(!(l2 <= 1e-4 && ce<=1e-8*cn))
        return 2;

    // Alternating timing order

    for(int r=0; r<rounds; ++r) {
        double tc,tb;

        if(r%2) {
            tc = measure(custom,reps,"custom",r);
            tb = measure(blas,reps,"blas",r);
        } else {
            tb = measure(blas,reps,"blas",r);
            tc = measure(custom,reps,"custom",r);
        }

        double f = 2.0*m*n*k/1e6;

        printf(
            "%d,%d,%d,%d,%d,%d,%d,"
            "%d,%d,%d,%s,%d,%s,"
            "%.6f,%.6f,%.6f,%.6f,"
            "%.9g,%.9g\n",

            TM,TN,TK,WM,WN,SW,SERIAL,
            m,n,k,input.c_str(),r,

            r%2 ? "custom_first" : "blas_first",

            tc,tb,f/tc,f/tb,l2,maxabs
        );

        fflush(stdout);
    }

    CHECK(cublasDestroy(handle));

    if(workspace)
        CHECK(cudaFree(workspace));

#ifdef PTX_LAYOUT
    if(PTX_LAYOUT){CHECK(cudaFree(ap));CHECK(cudaFree(bp));}
#endif
    CHECK(cudaFree(a));
    CHECK(cudaFree(b));
    CHECK(cudaFree(c));
    CHECK(cudaFree(ref));

    return 0;
}
