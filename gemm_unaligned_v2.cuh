#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <cstdint>
#include <cutlass/gemm/device/gemm.h>

namespace volta_fp16 {

using namespace cutlass;

struct Swizzle :
    gemm::threadblock::GemmIdentityThreadblockSwizzle<1> {

    CUTLASS_HOST_DEVICE
    static int get_log_tile(gemm::GemmCoord t) {
        return t.m() >= 3 ? 2 : (t.m() >= 2 ? 1 : 0);
    }

    CUTLASS_HOST_DEVICE
    static dim3 get_grid_shape(gemm::GemmCoord t) {
        int w = 1 << get_log_tile(t);

        return dim3(
            t.n() * w,
            (t.m() + w - 1) / w,
            t.k()
        );
    }

    CUTLASS_DEVICE
    static gemm::GemmCoord get_tile_offset(int l) {
        int w = 1 << l;

        return {
            int(blockIdx.y) * w +
                (int(blockIdx.x) & (w - 1)),
            int(blockIdx.x) >> l,
            int(blockIdx.z)
        };
    }

    CUTLASS_DEVICE
    static gemm::GemmCoord get_tile_offset(
        gemm::GemmCoord t
    ) {
        return get_tile_offset(get_log_tile(t));
    }
};


struct HostLinearCombination :
    epilogue::thread::LinearCombination<
        float, 4, float, float
    > {

    using Base =
        epilogue::thread::LinearCombination<
            float, 4, float, float
        >;

    struct Params {
        float alpha;
        float beta;

        CUTLASS_HOST_DEVICE
        Params(float a = 1.0f, float b = 0.0f)
            : alpha(a), beta(b) {}
    };

    CUTLASS_HOST_DEVICE
    HostLinearCombination(
        Params const& p,
        int group_idx = 0
    ) : Base(Base::Params(p.alpha, p.beta),
             group_idx) {}
};

static_assert(
    sizeof(HostLinearCombination::Params) == 8
);


struct CopyLinearCombination :
    epilogue::thread::LinearCombination<
        float, 4, float, float,
        epilogue::thread::ScaleType::Nothing
    > {

    using Base =
        epilogue::thread::LinearCombination<
            float, 4, float, float,
            epilogue::thread::ScaleType::Nothing
        >;

    using Params = HostLinearCombination::Params;

    CUTLASS_HOST_DEVICE
    CopyLinearCombination(
        Params const& p,
        int group_idx = 0
    ) : Base(
        Base::Params(p.alpha, p.beta),
        group_idx
    ) {}
};

using Gemm = gemm::device::Gemm<
    half_t,
    layout::RowMajor,
    half_t,
    layout::ColumnMajor,
    float,
    layout::RowMajor,
    float,
    arch::OpClassTensorOp,
    arch::Sm70,
    gemm::GemmShape<128,128,32>,
    gemm::GemmShape<64,64,32>,
    gemm::GemmShape<8,8,4>,
    HostLinearCombination,
    gemm::threadblock::GemmIdentityThreadblockSwizzle<8>,
    2,
    8,
    8,
    false,
    arch::OpMultiplyAdd
>;

using GemmCopy = gemm::device::Gemm<
    half_t,
    layout::RowMajor,
    half_t,
    layout::ColumnMajor,
    float,
    layout::RowMajor,
    float,
    arch::OpClassTensorOp,
    arch::Sm70,
    gemm::GemmShape<128,128,32>,
    gemm::GemmShape<64,64,32>,
    gemm::GemmShape<8,8,4>,
    CopyLinearCombination,
    gemm::threadblock::GemmIdentityThreadblockSwizzle<8>,
    2,
    8,
    8,
    false,
    arch::OpMultiplyAdd
>;

using GemmSmall = gemm::device::Gemm<
    half_t,
    layout::RowMajor,
    half_t,
    layout::ColumnMajor,
    float,
    layout::RowMajor,
    float,
    arch::OpClassTensorOp,
    arch::Sm70,
    gemm::GemmShape<64,64,32>,
    gemm::GemmShape<32,32,32>,
    gemm::GemmShape<8,8,4>,
    HostLinearCombination,
    gemm::threadblock::GemmIdentityThreadblockSwizzle<1>,
    2,
    8,
    8,
    false,
    arch::OpMultiplyAdd
>;

using GemmCopySmall = gemm::device::Gemm<
    half_t,
    layout::RowMajor,
    half_t,
    layout::ColumnMajor,
    float,
    layout::RowMajor,
    float,
    arch::OpClassTensorOp,
    arch::Sm70,
    gemm::GemmShape<64,64,32>,
    gemm::GemmShape<32,32,32>,
    gemm::GemmShape<8,8,4>,
    CopyLinearCombination,
    gemm::threadblock::GemmIdentityThreadblockSwizzle<1>,
    2,
    8,
    8,
    false,
    arch::OpMultiplyAdd
>;

using GemmSplit = gemm::device::Gemm<
    half_t,
    layout::RowMajor,
    half_t,
    layout::ColumnMajor,
    float,
    layout::RowMajor,
    float,
    arch::OpClassTensorOp,
    arch::Sm70,
    gemm::GemmShape<64,64,32>,
    gemm::GemmShape<32,32,32>,
    gemm::GemmShape<8,8,4>,
    HostLinearCombination,
    gemm::threadblock::GemmIdentityThreadblockSwizzle<8>,
    2,
    8,
    8,
    true,
    arch::OpMultiplyAdd
>;

// Correctness fallback for non-vector-aligned shapes.
// Independent of cuBLAS.
static __global__ void scalar_gemm(
    const half* a,
    const half* b,
    float* c,
    int m, int n, int k,
    int lda, int ldb, int ldc,
    float alpha, float beta
) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row >= m || col >= n) return;

    float acc = 0.0f;

    for (int i = 0; i < k; ++i) {
        acc = fmaf(
            __half2float(a[size_t(row)*lda+i]),
            __half2float(b[size_t(col)*ldb+i]),
            acc
        );
    }

    float* dst = c + size_t(row)*ldc + col;

    *dst = beta == 0.0f
        ? alpha * acc
        : fmaf(alpha, acc, beta * *dst);
}


// ==========================================
// Arbitrarily strided FP16 tensor-core GEMM.
// ==========================================

static __global__ __launch_bounds__(128)
void wmma_unaligned(
    const half* __restrict__ a,
    const half* __restrict__ b,
    float* __restrict__ c,
    int m, int n, int k,
    int lda, int ldb, int ldc,
    float alpha, float beta
) {
    namespace w = nvcuda::wmma;

    constexpr int BM = 32;
    constexpr int BN = 32;
    constexpr int BK = 32;

    __shared__ __align__(32) half sa[BM][BK];
    __shared__ __align__(32) half sb[BN][BK];
    __shared__ __align__(32) float sc[4][256];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int wm = (warp >> 1) * 16;
    const int wn = (warp & 1) * 16;

    const int bm = blockIdx.y * BM;
    const int bn = blockIdx.x * BN;

    w::fragment<
        w::matrix_a,16,16,16,
        half,w::row_major
    > fa;

    w::fragment<
        w::matrix_b,16,16,16,
        half,w::col_major
    > fb;

    w::fragment<
        w::accumulator,16,16,16,float
    > acc;

    w::fill_fragment(acc,0.0f);

    for (int64_t kb = 0; kb < k; kb += BK) {

        #pragma unroll
        for (int i = tid; i < BM*BK; i += 128) {

            int r = i / BK;
            int q = i % BK;

            int row = bm + r;
            int col = bn + r;
            int64_t kk = kb + q;

            half va = __float2half_rn(0.0f);
            half vb = __float2half_rn(0.0f);

            if (row < m && kk < k)
                va = a[size_t(row)*lda + kk];

            if (col < n && kk < k)
                vb = b[size_t(col)*ldb + kk];

            sa[r][q] = va;
            sb[r][q] = vb;
        }

        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {

            w::load_matrix_sync(
                fa,&sa[wm][kk],BK
            );

            w::load_matrix_sync(
                fb,&sb[wn][kk],BK
            );

            w::mma_sync(acc,fa,fb,acc);
        }

        __syncthreads();
    }

    w::store_matrix_sync(
        &sc[warp][0],
        acc,16,w::mem_row_major
    );

    __syncwarp();

    #pragma unroll
    for (int i = lane; i < 256; i += 32) {

        int row = bm + wm + i / 16;
        int col = bn + wn + i % 16;

        if (row < m && col < n) {

            float* dst = c + size_t(row)*ldc + col;
            float v = sc[warp][i];

            *dst = beta == 0.0f
                ? alpha * v
                : fmaf(alpha,v,beta * *dst);
        }
    }
}


template<int T>
static __global__ __launch_bounds__(128)
void wmma_unaligned_v2(
    const half* __restrict__ a,
    const half* __restrict__ b,
    float* __restrict__ c,
    int m, int n, int k,
    int lda, int ldb, int ldc,
    float alpha, float beta
) {
    namespace w = nvcuda::wmma;

    static_assert(T == 32 || T == 64);

    constexpr int BK = 32;
    constexpr int W = T / 2;
    constexpr int F = W / 16;
    constexpr int LOADS = T / 4;

    __shared__ __align__(32) half sa[T][BK];
    __shared__ __align__(32) half sb[T][BK];
    __shared__ __align__(32) float sc[4][256];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int wm = (warp >> 1) * W;
    const int wn = (warp & 1) * W;

    const int bm = blockIdx.y * T;
    const int bn = blockIdx.x * T;

    // Precompute row offsets and predicates.
    size_t ao[LOADS];
    size_t bo[LOADS];

    bool av[LOADS];
    bool bv[LOADS];

    #pragma unroll
    for (int i = 0; i < LOADS; ++i) {

        int r = warp + i * 4;

        av[i] = bm + r < m;
        bv[i] = bn + r < n;

        ao[i] = size_t(bm+r)*lda + lane;
        bo[i] = size_t(bn+r)*ldb + lane;
    }

    w::fragment<
        w::matrix_a,16,16,16,
        half,w::row_major
    > fa[F];

    w::fragment<
        w::matrix_b,16,16,16,
        half,w::col_major
    > fb[F];

    w::fragment<
        w::accumulator,16,16,16,float
    > acc[F][F];

    #pragma unroll
    for (int i = 0; i < F; ++i) {
        #pragma unroll
        for (int j = 0; j < F; ++j)
            w::fill_fragment(acc[i][j],0.0f);
    }

    for (int64_t kb = 0; kb < k; kb += BK) {

        const bool valid_k = kb + lane < k;

        // Fixed trip count: independent of threadIdx.
        #pragma unroll
        for (int i = 0; i < LOADS; ++i) {

            constexpr unsigned short zero = 0;

            int r = warp + i * 4;

            half va = __ushort_as_half(zero);
            half vb = __ushort_as_half(zero);

            if (av[i] && valid_k)
                va = a[ao[i] + kb];

            if (bv[i] && valid_k)
                vb = b[bo[i] + kb];

            sa[r][lane] = va;
            sb[r][lane] = vb;
        }

        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {

            #pragma unroll
            for (int i = 0; i < F; ++i)
                w::load_matrix_sync(
                    fa[i], &sa[wm+i*16][kk], BK
                );

            #pragma unroll
            for (int j = 0; j < F; ++j)
                w::load_matrix_sync(
                    fb[j], &sb[wn+j*16][kk], BK
                );

            #pragma unroll
            for (int i = 0; i < F; ++i) {

                #pragma unroll
                for (int j = 0; j < F; ++j)
                    w::mma_sync(
                        acc[i][j],
                        fa[i],fb[j],
                        acc[i][j]
                    );
            }
        }

        __syncthreads();
    }

    // Reuse a single 16x16 output scratch tile per warp.
    #pragma unroll
    for (int i = 0; i < F; ++i) {

        #pragma unroll
        for (int j = 0; j < F; ++j) {

            w::store_matrix_sync(
                &sc[warp][0],
                acc[i][j],
                16,w::mem_row_major
            );

            __syncwarp();

            #pragma unroll
            for (int q = 0; q < 8; ++q) {

                int idx = lane + q * 32;

                int row = bm+wm+i*16+idx/16;
                int col = bn+wn+j*16+idx%16;

                if (row < m && col < n) {

                    float* dst =
                        c+size_t(row)*ldc+col;

                    float v = sc[warp][idx];

                    *dst = beta == 0.0f
                        ? alpha*v
                        : fmaf(alpha,v,beta * *dst);
                }
            }

            // Finish all scratch reads before reuse.
            __syncwarp();
        }
    }
}

template<int T>
inline cudaError_t launch_wmma_v2(
    const half* a,
    const half* b,
    float* c,
    int m, int n, int k,
    int lda, int ldb, int ldc,
    float alpha, float beta,
    cudaStream_t stream = nullptr
) {
    dim3 grid(
        (n+T-1LL)/T,
        (m+T-1LL)/T
    );

    wmma_unaligned_v2<T><<<grid,128,0,stream>>>(
        a,b,c,m,n,k,lda,ldb,ldc,
        alpha,beta
    );

    return cudaGetLastError();
}

inline bool aligned_vector_io(
    const half* a,
    const half* b,
    const float* c,
    int n, int k,
    int lda, int ldb, int ldc
) {
    auto addr =
        reinterpret_cast<std::uintptr_t>(a) |
        reinterpret_cast<std::uintptr_t>(b) |
        reinterpret_cast<std::uintptr_t>(c);

    return (addr & 15u) == 0 &&
           k % 8 == 0 &&
           n % 4 == 0 &&
           lda % 8 == 0 &&
           ldb % 8 == 0 &&
           ldc % 4 == 0;
}

inline bool prefer_wmma_unaligned(
    int m, int n, int k
) {
    return k >= 16 && int64_t(m)*n >= 256;
}

inline cudaError_t launch_unaligned(
    const half* a,
    const half* b,
    float* c,
    int m, int n, int k,
    int lda, int ldb, int ldc,
    float alpha, float beta,
    cudaStream_t stream
) {
    if (prefer_wmma_unaligned(m,n,k)) {

        dim3 grid(
            (n+31LL)/32,
            (m+31LL)/32
        );

        wmma_unaligned<<<grid,128,0,stream>>>(
            a,b,c,m,n,k,lda,ldb,ldc,
            alpha,beta
        );

    } else {

        dim3 block(16,16);
        dim3 grid(
            (n+15LL)/16,
            (m+15LL)/16
        );

        scalar_gemm<<<grid,block,0,stream>>>(
            a,b,c,m,n,k,lda,ldb,ldc,
            alpha,beta
        );
    }

    return cudaGetLastError();
}

inline Gemm::Arguments arguments(
    const half* a,
    const half* b,
    float* c,
    int m, int n, int k,
    int lda, int ldb, int ldc,
    float alpha, float beta
) {
    return Gemm::Arguments(
        {m,n,k},
        {reinterpret_cast<const half_t*>(a),lda},
        {reinterpret_cast<const half_t*>(b),ldb},
        {c,ldc},
        {c,ldc},
        {alpha,beta}
    );
}

inline bool tensor_path(
    const Gemm::Arguments& args
) {
    return Gemm::can_implement(args)
        == Status::kSuccess;
}


static __global__ void scale_c(
    float* c,
    int m, int n, int ldc,
    float beta
) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < m && col < n) {
        c[size_t(row)*ldc+col] *= beta;
    }
}


inline bool prefer_short_tile(int m, int n, int k) {
    long long tiles_large =
        ((m + 127LL) / 128) *
        ((n + 127LL) / 128);

    return tiles_large <= 40 &&
           (k <= 1024 || tiles_large <= 12);
}

template<class G>
inline typename G::Arguments short_arguments(
    const half* a,
    const half* b,
    float* c,
    int m, int n, int k,
    int lda, int ldb, int ldc,
    float alpha, float beta
) {
    return typename G::Arguments(
        {m,n,k},
        {reinterpret_cast<const half_t*>(a),lda},
        {reinterpret_cast<const half_t*>(b),ldb},
        {c,ldc},
        {c,ldc},
        {alpha,beta}
    );
}

template<class G>
inline cudaError_t run_short(
    typename G::Arguments const& args,
    cudaStream_t stream
) {
    G op;
    auto status = op(args,nullptr,stream);

    return status == Status::kSuccess
        ? cudaSuccess
        : cudaErrorLaunchFailure;
}


inline int split_slices(int m, int n, int k) {
    if (m <= 0 || n <= 0 || k < 2048 ||
        k % 32 != 0)
        return 1;

    long long tiles =
        ((m + 63LL) / 64) *
        ((n + 63LL) / 64);

    if (tiles > 128)
        return 1;

    int slices = tiles > 80
        ? 2
        : int((288 + tiles - 1) / tiles);

    if (slices > 6)
        slices = 6;

    // Keep at least 1024 K elements per slice.
    if (slices > k / 1024)
        slices = k / 1024;

    return slices > 1 ? slices : 1;
}

inline GemmSplit::Arguments split_arguments(
    const half* a,
    const half* b,
    float* c,
    int m, int n, int k,
    int lda, int ldb, int ldc,
    float alpha, float beta,
    int slices
) {
    return GemmSplit::Arguments(
        {m,n,k},
        {reinterpret_cast<const half_t*>(a),lda},
        {reinterpret_cast<const half_t*>(b),ldb},
        {c,ldc},
        {c,ldc},
        {alpha,beta},
        slices
    );
}

inline size_t split_workspace_size(
    const half* a,
    const half* b,
    float* c,
    int m, int n, int k,
    int lda, int ldb, int ldc,
    float alpha, float beta
) {
    int slices = split_slices(m,n,k);

    if (alpha == 0.0f || slices <= 1)
        return 0;

    if (!aligned_vector_io(
            a,b,c,n,k,lda,ldb,ldc))
        return 0;


    auto args = split_arguments(
        a,b,c,m,n,k,lda,ldb,ldc,
        alpha,beta,slices
    );

    if (GemmSplit::can_implement(args)
        != Status::kSuccess)
        return 0;

    return GemmSplit::get_workspace_size(args);
}

inline cudaError_t launch(
    const half* a,
    const half* b,
    float* c,
    int m, int n, int k,
    int lda, int ldb, int ldc,
    float alpha = 1.0f,
    float beta = 0.0f,
    cudaStream_t stream = nullptr,
    void* workspace = nullptr,
    size_t workspace_bytes = 0
) {
    if (m <= 0 || n <= 0 || k <= 0 ||
        lda < k || ldb < k || ldc < n ||
        !a || !b || !c) {
        return cudaErrorInvalidValue;
    }


    if (alpha == 0.0f) {

        // D = C: nothing to launch.
        if (beta == 1.0f)
            return cudaSuccess;

        // D = 0: do not read previous C.
        if (beta == 0.0f) {
            return cudaMemset2DAsync(
                c,
                size_t(ldc)*sizeof(float),
                0,
                size_t(n)*sizeof(float),
                m,
                stream
            );
        }

        // D = beta * C.
        dim3 block(32,8);
        dim3 grid((n+31)/32,(m+7)/8);

        scale_c<<<grid,block,0,stream>>>(
            c,m,n,ldc,beta
        );

        return cudaGetLastError();
    }




    if (!aligned_vector_io(
            a,b,c,n,k,lda,ldb,ldc)) {

        return launch_unaligned(
            a,b,c,m,n,k,lda,ldb,ldc,
            alpha,beta,stream
        );
    }

    if (workspace && workspace_bytes) {

        int slices = split_slices(m,n,k);

        if (slices > 1) {

            auto args = split_arguments(
                a,b,c,m,n,k,lda,ldb,ldc,
                alpha,beta,slices
            );

            if (GemmSplit::can_implement(args)
                == Status::kSuccess &&
                workspace_bytes >=
                    GemmSplit::get_workspace_size(args)) {

                GemmSplit op;

                auto status = op(
                    args,workspace,stream
                );

                return status == Status::kSuccess
                    ? cudaSuccess
                    : cudaErrorLaunchFailure;
            }
        }
    }

    if (prefer_short_tile(m,n,k)) {

        if (alpha == 1.0f && beta == 0.0f) {

            auto args = short_arguments<GemmCopySmall>(
                a,b,c,m,n,k,lda,ldb,ldc,alpha,beta
            );

            if (GemmCopySmall::can_implement(args)
                == Status::kSuccess) {

                return run_short<GemmCopySmall>(
                    args,stream
                );
            }

        } else {

            auto args = short_arguments<GemmSmall>(
                a,b,c,m,n,k,lda,ldb,ldc,alpha,beta
            );

            if (GemmSmall::can_implement(args)
                == Status::kSuccess) {

                return run_short<GemmSmall>(
                    args,stream
                );
            }
        }

        // Fall through to the existing large or
        // scalar path if the small tile is unsuitable.
    }

    if (alpha == 1.0f && beta == 0.0f) {

        GemmCopy::Arguments copy_args(
            {m,n,k},
            {reinterpret_cast<const half_t*>(a),lda},
            {reinterpret_cast<const half_t*>(b),ldb},
            {c,ldc},
            {c,ldc},
            {alpha,beta}
        );

        if (GemmCopy::can_implement(copy_args)
            == Status::kSuccess) {

            GemmCopy op;

            auto status = op(
                copy_args,nullptr,stream
            );

            return status == Status::kSuccess
                ? cudaSuccess
                : cudaErrorLaunchFailure;
        }
    }

    auto args = arguments(
        a,b,c,m,n,k,lda,ldb,ldc,alpha,beta
    );

    if (tensor_path(args)) {
        Gemm op;

        auto status = op(args,nullptr,stream);

        return status == Status::kSuccess
            ? cudaSuccess
            : cudaErrorLaunchFailure;
    }


    return launch_unaligned(
        a,b,c,m,n,k,lda,ldb,ldc,
        alpha,beta,stream
    );
}

}
