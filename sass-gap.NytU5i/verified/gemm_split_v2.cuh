#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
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

    dim3 block(16,16);
    dim3 grid(
        (n+15)/16,
        (m+15)/16
    );

    scalar_gemm<<<grid,block,0,stream>>>(
        a,b,c,m,n,k,lda,ldb,ldc,alpha,beta
    );

    return cudaGetLastError();
}

}
