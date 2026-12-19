
#pragma once
#include "r2p128.cuh"

__device__ __forceinline__
void fp16_r2p_load2(
    uint4* d,
    const void* const* ptr,
    unsigned mask
) {
    asm volatile(
    "{\n"
    ".reg .pred p<2>;\n"
    ".reg .b32 t<2>;\n"
    ".reg .b32 v<8>;\n"
    "mov.b32 v0, %0;\n"
    "mov.b32 v1, %1;\n"
    "mov.b32 v2, %2;\n"
    "mov.b32 v3, %3;\n"
    "mov.b32 v4, %4;\n"
    "mov.b32 v5, %5;\n"
    "mov.b32 v6, %6;\n"
    "mov.b32 v7, %7;\n"
    "and.b32 t0, %10, 1;\n"
    "and.b32 t1, %10, 2;\n"
    "setp.ne.b32 p0, t0, 0;\n"
    "setp.ne.b32 p1, t1, 0;\n"
    "@p0 ld.global.v4.b32 {v0,v1,v2,v3}, [%8];\n"
    "@p1 ld.global.v4.b32 {v4,v5,v6,v7}, [%9];\n"
    "mov.b32 %0, v0;\n"
    "mov.b32 %1, v1;\n"
    "mov.b32 %2, v2;\n"
    "mov.b32 %3, v3;\n"
    "mov.b32 %4, v4;\n"
    "mov.b32 %5, v5;\n"
    "mov.b32 %6, v6;\n"
    "mov.b32 %7, v7;\n"
    "}\n"
    :     "+r"(d[0].x),
    "+r"(d[0].y),
    "+r"(d[0].z),
    "+r"(d[0].w),
    "+r"(d[1].x),
    "+r"(d[1].y),
    "+r"(d[1].z),
    "+r"(d[1].w)
    : "l"(ptr[0]), "l"(ptr[1]), "r"(mask)
    : "memory"
    );
}
