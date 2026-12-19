#include <cstdint>

#ifdef HOST_SCALAR_EPILOGUE

#ifdef FAST_EPILOGUE_DISPATCH

#ifdef SHORT_TILE_DISPATCH

#ifdef LONG_K_DISPATCH
#include "gemm_gap.cuh"
#else
#include "gemm_shape_dispatch.cuh"
#endif

#else
#include "gemm_epilogue_dispatch.cuh"
#endif

#else
#include "gemm_epilogue.cuh"
#endif

#else
#include "gemm_swizzle8.cuh"
#endif

#include <cublas_v2.h>
#include <vector>
#include <random>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <algorithm>
#include <string>
#include <functional>

#define CHECK(x) do { \
    auto e = (x); \
    if (int(e) != 0) { \
        fprintf(stderr, "%s failed: %d, line %d\n", \
                #x, int(e), __LINE__); \
        exit(1); \
    } \
} while(0)

template<class T>
T* alloc(size_t count) {
    T* p;
    CHECK(cudaMalloc(&p,count*sizeof(T)));
    return p;
}

template<class F>
double measure(F fn, int repeats) {
    cudaEvent_t a,b;
    CHECK(cudaEventCreate(&a));
    CHECK(cudaEventCreate(&b));

    for(int i=0;i<5;++i) fn();

    CHECK(cudaEventRecord(a));
    for(int i=0;i<repeats;++i) fn();
    CHECK(cudaEventRecord(b));
    CHECK(cudaEventSynchronize(b));

    float ms;
    CHECK(cudaEventElapsedTime(&ms,a,b));

    CHECK(cudaEventDestroy(a));
    CHECK(cudaEventDestroy(b));

    return double(ms)*1000/repeats;
}

void test(int m,int n,int k,int repeats) {
    printf("\nM=%d N=%d K=%d\n",m,n,k);


    const char* ep = std::getenv("TEST_PAD");
    const char* eo = std::getenv("TEST_OFFSET");

    int pad = ep ? std::atoi(ep) : 0;
    int off = eo ? std::atoi(eo) : 0;

    if (pad < 0 || off < 0)
        exit(1);

    int lda = k + pad;
    int ldb = k + 2*pad;
    int ldc = n + 3*pad;

    printf(
        "lda=%d ldb=%d ldc=%d offset=%d\n",
        lda,ldb,ldc,off
    );

    size_t na=size_t(m)*lda;
    size_t nb=size_t(n)*ldb;
    size_t nc=size_t(m)*ldc;


    std::mt19937 rng(19);
    std::uniform_real_distribution<float> dist(-1,1);

    std::vector<half> ha(na),hb(nb);


    const char* input_env = std::getenv("TEST_INPUT");

    std::string input =
        input_env ? input_env : "uniform";

    auto hash4 = [](uint32_t x) {
        x ^= x >> 16;
        x *= 0x7feb352du;
        x ^= x >> 15;
        x *= 0x846ca68bu;
        x ^= x >> 16;
        return x;
    };

    auto init_e2m1 = [&](auto& dst, unsigned seed) {

        const float lut[8] = {
            0,0.5f,1,1.5f,2,3,4,6
        };

        if (dst.size()%64 || k%64 ||
            pad || off)
            exit(1);

        for (size_t i=0;i<dst.size()/64;++i) {
            for (int sub=0;sub<4;++sub) {
                for (int j=0;j<8;++j) {

                    uint32_t x = hash4(
                        uint32_t(i*64+sub*16+j)
                        + seed*13
                    );

                    unsigned a=x&15;
                    unsigned b=(x>>8)&15;

                    float va=lut[a&7]/128.0f;
                    float vb=lut[b&7]/128.0f;

                    if(a&8) va=-va;
                    if(b&8) vb=-vb;

                    dst[i*64+sub*16+j] =
                        __float2half_rn(va);

                    dst[i*64+sub*16+j+8] =
                        __float2half_rn(vb);
                }
            }
        }
    };

    if (input=="e2m1") {
        init_e2m1(ha,123);
        init_e2m1(hb,456);
    } else {
        if(input!="uniform" && input!="scaled")
            exit(1);

        float scale =
            input=="scaled" ? 1.0f/128.0f : 1.0f;

        for(auto& v:ha)
            v=__float2half_rn(dist(rng)*scale);

        for(auto& v:hb)
            v=__float2half_rn(dist(rng)*scale);
    }

    printf("input=%s\n",input.c_str());



    half* a_storage=alloc<half>(na+off);
    half* b_storage=alloc<half>(nb+off);

    float* c_storage=alloc<float>(nc+off);
    float* ref_storage=alloc<float>(nc+off);

    half* a=a_storage+off;
    half* b=b_storage+off;

    float* c=c_storage+off;
    float* ref=ref_storage+off;


    CHECK(cudaMemcpy(a,ha.data(),na*2,
                     cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(b,hb.data(),nb*2,
                     cudaMemcpyHostToDevice));

    CHECK(cudaMemset(c,0,nc*4));
    CHECK(cudaMemset(ref,0,nc*4));

    cublasHandle_t h;
    CHECK(cublasCreate(&h));
    if (std::getenv("TEST_TENSOR_MATH"))
        CHECK(cublasSetMathMode(
            h,CUBLAS_TENSOR_OP_MATH
        ));

    printf("tensor_math=%d\n",
        std::getenv("TEST_TENSOR_MATH") != nullptr);



    const char* ea = std::getenv("TEST_ALPHA");
    const char* eb = std::getenv("TEST_BETA");

    float alpha = ea ? std::strtof(ea, nullptr) : 1.0f;
    float beta  = eb ? std::strtof(eb, nullptr) : 0.0f;


    auto blas=[&] {
        CHECK(cublasGemmEx(
            h,CUBLAS_OP_T,CUBLAS_OP_N,
            n,m,k,
            &alpha,
            b,CUDA_R_16F,ldb,
            a,CUDA_R_16F,lda,
            &beta,
            ref,CUDA_R_32F,ldc,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP
        ));
    };

    auto args=volta_fp16::arguments(
        a,b,c,m,n,k,lda,ldb,ldc,alpha,beta
    );

    bool tc=volta_fp16::tensor_path(args);


#ifdef LONG_K_DISPATCH
    using namespace volta_fp16;

    void* workspace = nullptr;

    size_t bytes = split_workspace_size(
        a,b,c,m,n,k,lda,ldb,ldc,alpha,beta
    );

    if (std::getenv("SPLIT_DISABLE"))
        bytes = 0;

    int slices = bytes ? split_slices(m,n,k) : 1;

    if (bytes)
        CHECK(cudaMalloc(&workspace,bytes));

    bool reuse = bytes &&
        std::getenv("SPLIT_REUSE");

    GemmSplit split_op;

    if (reuse) {

        auto sa = split_arguments(
            a,b,c,m,n,k,lda,ldb,ldc,
            alpha,beta,slices
        );

        CHECK(GemmSplit::can_implement(sa));
        CHECK(split_op.initialize(sa,workspace));
    }


    const char* env_mode = std::getenv("WMMA_MODE");

    int mode = 0;

    if (env_mode) {
        std::string value(env_mode);

        if (value == "32") mode = 32;
        else if (value == "64") mode = 64;
        else if (value == "scalar") mode = -1;
        else if (value != "old") {
            fprintf(stderr,"Invalid WMMA_MODE\n");
            exit(1);
        }
    }

    // Preserve alpha-zero and aligned dispatch.
    if (alpha == 0.0f ||
        aligned_vector_io(
            a,b,c,n,k,lda,ldb,ldc))
        mode = 0;


    const char* gap_env = std::getenv("GAP_MODE");

    std::string gap_mode =
        gap_env ? gap_env : "";

    const char* split_env = std::getenv("GAP_SPLIT");

    int gap_slices =
        split_env ? std::atoi(split_env) : 1;


    if (
        m <= 0 || n <= 0 || k <= 0 ||
        m % 256 || n % 256 || k % 32 ||
        pad || off ||
        gap_slices != 1 ||
        !std::getenv("SPLIT_DISABLE") ||
        (!gap_mode.empty() && gap_mode!="a256")
    ) {
        fprintf(stderr,
            "Native experiment requires full tiles "
            "and disabled Split-K\n");
        exit(1);
    }

    void* gap_workspace = nullptr;
    size_t gap_bytes = 0;

    std::function<void()> gap_run;

    auto prepare_gap = [&](auto op) {

        using G = decltype(op);

        typename G::Arguments ga(
            {m,n,k},
            {reinterpret_cast<const half_t*>(a),lda},
            {reinterpret_cast<const half_t*>(b),ldb},
            {c,ldc},
            {c,ldc},
            {alpha,beta},
            gap_slices
        );

        CHECK(G::can_implement(ga));

        gap_bytes = G::get_workspace_size(ga);

        if (gap_bytes)
            CHECK(cudaMalloc(
                &gap_workspace,gap_bytes
            ));

        CHECK(op.initialize(ga,gap_workspace));

        gap_run = [op]() mutable {
            CHECK(op());
        };
    };

    if (!gap_mode.empty()) {

        // Parallel CUTLASS divides the full K tiles
        // among partitions, so reject empty slices.
        if (gap_slices < 1 ||
            (gap_slices > 1 &&
             gap_slices > k/32) ||
            alpha == 0.0f) {
            fprintf(stderr,"Invalid GAP configuration\n");
            exit(1);
        }

        if ((gap_mode == "a128" ||
             gap_mode == "a256") &&
            !aligned_vector_io(
                a,b,c,n,k,lda,ldb,ldc)) {
            fprintf(stderr,"Alignment required\n");
            exit(1);
        }

        if      (gap_mode=="s64")  prepare_gap(GapS64{});
        else if (gap_mode=="s128") prepare_gap(GapS128{});
        else if (gap_mode=="p64")  prepare_gap(GapP64{});
        else if (gap_mode=="p128") prepare_gap(GapP128{});
        else if (gap_mode=="a128") prepare_gap(GapA128{});
        else if (gap_mode=="a256") prepare_gap(GapA256{});
        else {
            fprintf(stderr,"Invalid GAP_MODE\n");
            exit(1);
        }

        printf("GAP mode=%s slices=%d workspace=%zu\n",
            gap_mode.c_str(),gap_slices,gap_bytes);
    }

    auto ours=[&] {

        if (gap_run) {
            gap_run();
            return;
        }

        if (mode == 32) {

            CHECK(launch_wmma_v2<32>(
                a,b,c,m,n,k,lda,ldb,ldc,
                alpha,beta
            ));

            return;
        }

        if (mode == 64) {

            CHECK(launch_wmma_v2<64>(
                a,b,c,m,n,k,lda,ldb,ldc,
                alpha,beta
            ));

            return;
        }

        if (mode == -1) {

            dim3 block(16,16);
            dim3 grid((n+15LL)/16,(m+15LL)/16);

            scalar_gemm<<<grid,block>>>(
                a,b,c,m,n,k,lda,ldb,ldc,
                alpha,beta
            );

            CHECK(cudaGetLastError());
            return;
        }

        if (reuse) {
            CHECK(split_op());
            return;
        }

        CHECK(volta_fp16::launch(
            a,b,c,m,n,k,lda,ldb,ldc,alpha,beta,
            nullptr,workspace,bytes
        ));
    };

#else
    auto ours=[&] {
        CHECK(volta_fp16::launch(
            a,b,c,m,n,k,lda,ldb,ldc,alpha,beta
        ));
    };
#endif



    const char* path = tc ? "HMMA-128" : "scalar";

    if (alpha == 0.0f) {
        path = beta == 1.0f ? "no-op" :
               beta == 0.0f ? "zero-C" : "scale-C";
    }

#ifdef SHORT_TILE_DISPATCH
    else if (volta_fp16::prefer_short_tile(m,n,k)) {

        using namespace volta_fp16;

        if (alpha == 1.0f && beta == 0.0f) {

            auto sa = short_arguments<GemmCopySmall>(
                a,b,c,m,n,k,lda,ldb,ldc,alpha,beta
            );

            if (GemmCopySmall::can_implement(sa)
                == Status::kSuccess)
                path = "HMMA-64-copy";

        } else {

            auto sa = short_arguments<GemmSmall>(
                a,b,c,m,n,k,lda,ldb,ldc,alpha,beta
            );

            if (GemmSmall::can_implement(sa)
                == Status::kSuccess)
                path = "HMMA-64-general";
        }
    }
#endif


#ifdef LONG_K_DISPATCH
    if (bytes) {
        path = reuse ? "HMMA-64-split-reuse"
                     : "HMMA-64-split";

        printf("splitK=%d workspace=%zu\n",
               slices,bytes);
    }
#endif

    if (alpha != 0.0f && !bytes) {

        bool unaligned =
            !volta_fp16::aligned_vector_io(
                a,b,c,n,k,lda,ldb,ldc
            );

        if (unaligned ||
            std::string(path) == "scalar") {

            path = volta_fp16::prefer_wmma_unaligned(
                m,n,k
            ) ? "WMMA-unaligned" : "scalar";
        }
    }


    if (mode == 32) path = "WMMA-v2-32";
    if (mode == 64) path = "WMMA-v2-64";
    if (mode == -1) path = "scalar-forced";


    if (gap_run)
        path=gap_mode.c_str();

    printf("path=%s\n",path);





    double t1, t2;

    if (std::getenv("CUSTOM_FIRST")) {
        printf("order=custom,cublas\n");
        t2=measure(ours,repeats);
        t1=measure(blas,repeats);
    } else {
        printf("order=cublas,custom\n");
        t1=measure(blas,repeats);
        t2=measure(ours,repeats);
    }

    double flops=2.0*m*n*k;

    printf("cuBLAS  %.3f us %.3f TFLOPS\n",
           t1,flops/t1/1e6);

    printf("FP16    %.3f us %.3f TFLOPS\n",
           t2,flops/t2/1e6);

    printf("ratio   %.3f%%\n",100*t1/t2);


    if (ea || eb) {
        std::vector<float> initial(nc);

        for (size_t i = 0; i < nc; ++i) {
            initial[i] =
                float(int(i % 31) - 15) / 16.0f;
        }

        CHECK(cudaMemcpy(
            c, initial.data(), nc * sizeof(float),
            cudaMemcpyHostToDevice
        ));

        CHECK(cudaMemcpy(
            ref, initial.data(), nc * sizeof(float),
            cudaMemcpyHostToDevice
        ));

        blas();
        ours();

        CHECK(cudaDeviceSynchronize());

        printf("validation alpha=%g beta=%g\n",
               alpha, beta);
    }

    std::vector<float> x(nc),y(nc);

    CHECK(cudaMemcpy(x.data(),ref,nc*4,
                     cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(y.data(),c,nc*4,
                     cudaMemcpyDeviceToHost));

    double err=0,norm=0,dot=0,ny=0,maxerr=0;


    for(size_t i=0;i<nc;++i) {

        if (i % ldc >= size_t(n)) {


            float expected = (ea || eb)
                ? float(int(i % 31)-15)/16.0f
                : 0.0f;

            if (x[i] != expected ||
                y[i] != expected) {

                fprintf(stderr,
                    "OUTPUT PADDING CORRUPTED\n");
                exit(3);
            }

            continue;
        }

        double u=x[i],v=y[i];


        err+=(u-v)*(u-v);
        norm+=u*u;
        ny+=v*v;
        dot+=u*v;

        maxerr=std::max(maxerr,std::abs(u-v));
    }

    
double l2 = norm > 0
    ? std::sqrt(err/norm)
    : std::sqrt(err);

double cosine = (norm > 0 && ny > 0)
    ? dot/std::sqrt(norm*ny)
    : ((norm == 0 && ny == 0) ? 1.0 : 0.0);


    printf("relative L2 %.9g\n",l2);
    printf("cosine %.12f\n",cosine);
    printf("max error %.9g\n",maxerr);

    if(!(l2<=1e-4)) {
        fprintf(stderr,"VALIDATION FAILED\n");
        exit(2);
    }

    CHECK(cublasDestroy(h));


#ifdef LONG_K_DISPATCH
    if (workspace)
        CHECK(cudaFree(workspace));
#endif

    if (gap_workspace)
        CHECK(cudaFree(gap_workspace));

    CHECK(cudaFree(a_storage));
    CHECK(cudaFree(b_storage));
    CHECK(cudaFree(c_storage));
    CHECK(cudaFree(ref_storage));
}

int main(int argc,char** argv) {
    if(argc==4 || argc==5) {
        test(
            atoi(argv[1]),
            atoi(argv[2]),
            atoi(argv[3]),
            argc==5?atoi(argv[4]):40
        );
        return 0;
    }

    test(2048,4096,4096,40);
    test(1024,4096,4096,40);
    test(512,4096,4096,40);
    test(128,1536,6144,40);

    // M/N boundary and K residue.
    test(259,388,72,10);

    // Non-aligned fallback.
    test(67,71,39,10);
}
