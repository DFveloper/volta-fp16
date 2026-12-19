#pragma once

#include "gemm_unaligned_v2.cuh"
#include <cutlass/gemm/device/gemm_splitk_parallel.h>

namespace volta_fp16 {

template<int Count>
using GapOutput =
    epilogue::thread::LinearCombination<
        float,Count,float,float
    >;

template<
    int BM,int BN,
    int WM,int WN,
    int Alignment,int OutAlignment
>
using GapSerial = gemm::device::Gemm<
    half_t,layout::RowMajor,
    half_t,layout::ColumnMajor,
    float,layout::RowMajor,
    float,
    arch::OpClassTensorOp,
    arch::Sm70,
    gemm::GemmShape<BM,BN,32>,
    gemm::GemmShape<WM,WN,32>,
    gemm::GemmShape<8,8,4>,
    GapOutput<OutAlignment>,
    gemm::threadblock::GemmIdentityThreadblockSwizzle<8>,
    2,
    Alignment,
    Alignment,
    true,
    arch::OpMultiplyAdd
>;

template<int BM,int BN,int WM,int WN>
using GapParallel = gemm::device::GemmSplitKParallel<
    half_t,layout::RowMajor,
    half_t,layout::ColumnMajor,
    float,layout::RowMajor,
    float,
    arch::OpClassTensorOp,
    arch::Sm70,
    gemm::GemmShape<BM,BN,32>,
    gemm::GemmShape<WM,WN,32>,
    gemm::GemmShape<8,8,4>,
    GapOutput<1>,
    epilogue::thread::Convert<float,1,float>,
    reduction::thread::ReduceAdd<float,float,1>,
    gemm::threadblock::GemmSplitKHorizontalThreadblockSwizzle,
    2,
    1,
    1,
    arch::OpMultiplyAdd
>;

using GapS64  = GapSerial<64,64,32,32,1,1>;
using GapS128 = GapSerial<64,128,32,64,1,1>;

using GapP64  = GapParallel<64,64,32,32>;
using GapP128 = GapParallel<64,128,32,64>;

using GapA128 = GapSerial<64,128,32,64,8,4>;
using GapA256 = GapSerial<128,256,64,64,8,4>;

}
