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
double measure(F fn, int reps) {
    cudaEvent_t a,b;

    CHECK(cudaEventCreate(&a));
    CHECK(cudaEventCreate(&b));

    for(int i=0; i<5; ++i)
        fn();

    CHECK(cudaEventRecord(a));

    for(int i=0; i<reps; ++i)
        fn();

    CHECK(cudaEventRecord(b));
    CHECK(cudaEventSynchronize(b));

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

    if(m <= 0 || n <= 0 || k <= 0 ||
       m%TM || n%TN || k%TK ||
       reps <= 0 || rounds <= 0)
        return 1;

    if(input != "uniform" &&
       input != "scaled" &&
       input != "e2m1")
        return 1;

    size_t na = size_t(m)*k;
    size_t nb = size_t(n)*k;
    size_t nc = size_t(m)*n;

    std::vector<half> ha(na),hb(nb);

    std::mt19937 rng(19);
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

    Gemm op;

    typename Gemm::Arguments args(
        {m,n,k},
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

    auto custom = [&]() {
        CHECK(op());
    };

    // Correctness validation

    blas();
    custom();

    CHECK(cudaDeviceSynchronize());

    std::vector<float> x(nc),y(nc);

    CHECK(cudaMemcpy(x.data(),ref,nc*4,
                     cudaMemcpyDeviceToHost));

    CHECK(cudaMemcpy(y.data(),c,nc*4,
                     cudaMemcpyDeviceToHost));

    double err = 0;
    double norm = 0;
    double maxabs = 0;

    for(size_t i=0; i<nc; ++i) {
        if(!std::isfinite(x[i]) ||
           !std::isfinite(y[i]))
            return 2;

        double d = double(x[i])-double(y[i]);

        err += d*d;
        norm += double(x[i])*double(x[i]);
        maxabs = std::max(maxabs,std::abs(d));
    }

    double l2 = sqrt(err/(norm > 0 ? norm : 1));

    fprintf(stderr,
        "relative_L2=%.9g max_abs=%.9g\n",
        l2,maxabs
    );

    if(!(l2 <= 1e-4))
        return 2;

    // Alternating timing order

    for(int r=0; r<rounds; ++r) {
        double tc,tb;

        if(r%2) {
            tc = measure(custom,reps);
            tb = measure(blas,reps);
        } else {
            tb = measure(blas,reps);
            tc = measure(custom,reps);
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

    CHECK(cudaFree(a));
    CHECK(cudaFree(b));
    CHECK(cudaFree(c));
    CHECK(cudaFree(ref));

    return 0;
}
