# V100 SM70 FP16 GEMM 실험

## 주요 결과

150 W에서 4096³ FP16 입력, FP32 누산 및 전체 FP32 출력의 최고 5라운드 중앙값은 후보 14의 E2M1 62.487 TFLOP/s (2.199488 ms)다. 같은 실행의 cuBLAS는 57.236T였다. 65T와 그 이상의 목표는 미달했다. 후보 11이 일반적인 단일 커널 권장값이고 14는 두 번의 launch가 가능한 경우의 대안이다. 입력값을 검사해 경로를 고르지 않는다.

|4096³|CUTLASS base|전용 로더 1|L1 우회 11|11과 교차한 cuBLAS|마지막 행 분리 14|14와 교차한 cuBLAS|
|---|---:|---:|---:|---:|---:|---:|
|E2M1|60.938|61.713|62.220|57.441|62.487|57.236|
|Uniform|48.113|48.116|48.811|44.951|48.678|44.808|
|Scaled|48.555|48.729|49.388|45.502|49.207|45.009|
|Uniform seed 2026|47.839|47.993|48.655|44.869|48.178|44.355|

14의 E2M1 라운드 범위는 61.747~62.986T, CV 0.696%다. 11은 930 MHz, 66.903 T/GHz, 14는 885 MHz, 70.607 T/GHz였다. 14와 교차한 cuBLAS는 840 MHz, 68.138 T/GHz다. 14는 클럭당 처리량이 11보다 약 5.5% 높았지만 SM 클럭이 약 4.8% 낮아 처리량 차이는 0.43%였다. 11의 Uniform과 E2M1은 67.140과 66.903 T/GHz로 가까웠고 클럭은 727과 930 MHz였다. 전력 제한과 입력 분포의 상관이 뚜렷하지만 switching activity 자체를 측정하지는 못했다.

77.8T에는 이론 효율 100%에서도 949.71 MHz가 필요하다. 14의 중앙 클럭에서 상한은 72.499T, 11의 E2M1 중앙 클럭에서도 76.186T다. 14의 관측 효율을 그대로 유지하면 약 1102 MHz가 필요하다. 이는 실측에서 계산한 조건부 상한과 필요 클럭이다. 다른 커널이나 다른 순간까지 포함한 150 W의 절대 한계는 확인되지 않았다.

Tesla V100-SXM2-16GB, GPU-3eefa6e2-21d9-ff3b-d17f-2ba8626e8c92, CUDA 0000:04:00.0, NVML 00000000:04:00.0. 150 W 유지. CUDA 12.4.131, CUTLASS 3.5.1. 실행 파일마다 UUID로 GPU를 제한한 셸에서 guard로 PCI, 전력 한도, 기존 compute process를 검사했다. 측정 중 NVML로 다른 compute PID가 나타나면 중단한다. 클럭이나 학습 작업은 변경하지 않았다.

## 재현

압축을 새 디렉터리에 풀고 실행한다. 결과 파일은 같은 이름으로 갱신된다. 기본 후보는 11이다. 시스템에 nvcc, CUDA Runtime, cuBLAS, NVML 개발 헤더와 라이브러리, Python 3이 필요하다. vendor에 사용한 CUTLASS 헤더와 라이선스를 포함했다.

```bash
./build.sh 11 1 base
./correctness.sh 11
./benchmark.sh 11
./profile.sh 11
./micro.sh
python3 loops.py
python3 report.py
python3 tables.py
```

모든 후보는 ./build.sh base {1..15} p0 p1 p2 로 빌드한다. ./trial.sh late 1 9 10 11 12 base 는 짧은 무작위 탐색이다. ./benchmark.sh 11 1 base 는 각 조건에서 세 후보의 순서를 섞는다. 이번 연구의 장기 측정은 개발 단계별로 순차 수행했고 각 커널과 cuBLAS의 실행 순서를 라운드마다 교차했다. 비교에는 같은 실행에서 얻은 cuBLAS 값을 사용했다.

run.cu에 원래 tile_bench 입력 생성기, cuBLAS, CPU 검증, 측정 루프가 있다. A[M,4096], B의 물리 배열 [4096,4096] 모두 행 단위 연속 FP16이다. B는 수학적으로 column major다. C는 row major FP32, alpha=1, beta=0이다. 비정렬, 잔여 타일, 다른 N/K, 임의 stride, 다른 alpha/beta에 이 overlay를 적용하면 안 된다. 기준은 cublasGemmEx의 T,N 순서, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP이다. 후보 11은 별도 패킹 없이 직접 입력을 읽는다.

## 측정과 검증

final에는 M 4096/2048/1024/512 각각 256/384/640/1152회씩 5라운드를 저장했다. 각 측정 직전 해당 구현으로 128회 warmup하고 동기화했다. CUDA Event 시간은 한 라운드의 반복 평균이다. 표의 최소/최대는 라운드 간 값이며 단일 launch의 최고 속도는 측정하지 않았다. 분자는 2MNK다. 탐색은 128회씩 3라운드다. 초기 탐색에는 warmup 20회, 이후에는 48회를 사용했다. Uniform과 scaled는 mt19937(19), seed는 2026, E2M1은 원본 hash4와 123/456을 썼다.

전체 출력을 타이밍 전에 비교했다. NaN/Inf, relative L2, max abs, cosine, memcmp와 별도 CPU FP64 dot 128개의 relative L2를 검사했다. 허용 L2는 1e-4다. .check와 .memcheck, .sync는 추가 검증 로그다. 타이밍 중 출력 복사는 없다.

summary.csv와 summary.json은 구현별 통계, tables.md는 성능 비교표, loops.csv는 역분기 구간 분석, micro.csv는 마이크로벤치 기록이다. 원시 CSV 열 순서는 TM,TN,TK,WM,WN,swizzle,serial,M,N,K,input,round,order,custom_us,blas_us,custom_T,blas_T,L2,max_abs다. .tel의 표본 행은 구현,라운드,SM MHz,메모리 MHz,mW,GPU 사용률,섭씨,전력 제한 누적 ns,상태 코드,프로세스 수,단조 시각 us,SW power cap 플래그 순서다. 초기 파일에는 마지막 플래그가 없다. cap 행은 경계 카운터다. test 단계의 별도 nvidia-smi 카운터는 us다. 드라이버가 10^19 ns 수준의 값, 역행, 고정값을 반환해 누적 시간 차이는 신뢰할 수 없다. cap 비율은 플래그 표본 비율로만 해석해야 한다. NVML 센서 갱신 주기와 측정 구간이 달라 일부 전환 효과가 남을 수 있다.

SM 클럭 표본 중앙값 f GHz에 대해 상한은 81.92f TFLOP/s, FLOP/SM/cycle은 12.5 TFLOP/s / f 로 계산했다. TF/W는 중앙 처리량을 해당 구간 전력 중앙값으로 나눈 값이다. peak와 util은 산술 추정치다. Nsight Compute 2024.1.1은 실제 조회와 프로파일 모두 ERR_NVGPUCTRPERM으로 차단됐다. offline.txt는 GV100 지원 항목 목록이다. achieved occupancy, bank conflict, cache hit, scoreboard, tensor active, DRAM 등의 하드웨어 카운터에 대한 새 측정값은 없다. .profile에 오류를 남겼고 권한 설정은 변경하지 않았다.

## 커널과 병목

base는 serial split-K를 끈 V3 타일이다. 1은 overlay/cutlass/gemm/threadblock/full.h로 ThreadMap의 시작점과 델타만 사용하고 한 단계에 K를 32씩 이동한다. 마지막 prefetch만 마스킹한다. 11은 128비트 ld.global.cg를 사용한다. SASS는 LDG.E.128.STRONG.GPU다. 224개에서 215개로 레지스터가 감소했고 spill은 0이다. 동적 공유 메모리 49152 B, 정적 0 B, 256 threads, SM당 1 CTA로 이론 occupancy 12.5%다. 11은 기존 이중 버퍼와 FP32 벡터 epilogue를 유지한다.

match는 BLOCKS_PER_SM=8, MMA_REUSE=32, ACC_CHAINS=2, BENCH_THREADS=256, OUTER_UNROLL=2다. BREV_PRMT 77.802T를 재현했다. 원본 바이너리 재실행은 77.831T였고 match_2와 historic_2의 루프 SASS SHA256이 일치했다. grid는 4 chains, unroll 4로 처음 복구를 시도한 변형이다. ilp는 6 blocks/SM으로 BREV_PRMT 77.348T와 FP16_PREEXPANDED 77.807T를 얻었다. 모두 A=0x3C003C00, fragment 반복, 축약 출력 방식이다.

warp당 262144 FLOP 기준 match_2는 HMMA 512/총 538, 후보 11은 512/614, base는 512/638이다. match_2의 입력 LDG 요청량은 256 B, match_4는 1024 B다. 11은 LDG 6x128 bit/thread로 3072 B, 공유 메모리 STS 12x64 bit로 3072 B, LDS 32x128 bit로 16384 B, BAR 1개가 필요하다. 마지막 C 쓰기는 행렬 전체 64 MiB다. 이는 정적 요청량이며 캐시를 통과한 DRAM 실측량과 다르다. STEP0~3은 각각 128개다. HMMA당 .reuse 수는 match_2 1.744, 11은 1.734이다. 같은 목적 레지스터 재등장 간격 중앙값은 8 및 71 명령이다. 인코딩 상위 64비트의 41번 비트부터 4비트인 stall 필드 평균은 1.984 및 1.818이다. 정적 간격과 제어 필드는 동적 stall이나 register bank conflict를 직접 측정하지 않는다. loops.py는 HMMA가 가장 많은 역분기 구간을 추출하고 INT는 정수 및 주소, 비트 연산 opcode 계열로 분류한다.

기존 68.210T는 fp8-backport/scale_ablation.5DP7Np/noscale_m4096_r1.log에 있다. history에서 확인할 수 있다. scale code 4를 고정하고 변환에서 fold_scale 결과를 곱하지 않는 실험이다. old68 루프에는 스케일 전용 byte LDG가 없고 32비트 LDG 8개가 있다. 별도 constant 실험의 같은 r1은 60.439T다. FP4의 BREV, PRMT, mask를 이식하지 않았다. addr-overlay의 주소 계산 단순화와 fused-store-overlay의 분리 저장 시점을 native 경로에서 시험했다. 이전 기록의 센서와 이번 측정 조건이 일치한다고 가정하지 않았다.

## 후속 실험과 실패 사례

- 2는 A/B의 STS를 warp K 단계 4와 6으로 당겼다. 1과 동일하게 612개 명령과 12개 STS가 남았고 중앙값은 62.56에서 62.47T로 변했다. 3/4/5/6은 각각 128x128, 256x128, swizzle 1, 64x256이다. 6은 유효 연산당 LDG가 6에서 10개로 늘었다.
- 7은 accumulator를 float2로 직접 출력했다. 루프가 같아도 57.95T로 떨어졌다. 8의 B prefetch 지연은 61.65T였다. 9는 ScaleType::Nothing이다. 10은 K trip count를 고정하고 두 번씩 펼쳤다. 12는 9와 10을 조합했다. 10은 HMMA 비율이 86.41%까지 올랐지만 중앙값 59.38T, 12는 59.21T였다. 명령 밀도만으로 승자를 결정할 수 없다.
- p0/p1/p2는 native.cuh의 독립 mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 구현이다. p0는 원본 배열, p1은 gemm_tiled의 [K/8,row,8] 물리 배치, p2는 [K/32,row,32]다. p1은 36.46T에 A 133.31 us, B 162.18 us, p2는 45.10T에 A 77.46 us, B 77.24 us가 추가된다. 반복 weight의 B 비용만 재사용할 수 있다. 이 수치는 별도 측정이며 E2E 주장이 아니다. p0는 41.32T로 레지스터 252개, warp당 LDS 40개, BAR 2개다. 공유 메모리 단일 버퍼로 인한 동기화와 낮은 중첩이 의심된다.
- 13/14/15는 M 4096에서 앞 3840행을 11로 처리하고 마지막 256행을 128x128 CTA로 처리한다. M 2048에서는 1920+128행이다. 두 커널은 같은 스트림에서 실행되고 두 호출을 합쳐 측정한다. 작은 M에서는 기존 경로를 쓴다. warp는 각각 32x64, 64x32, 32x32다. 기존 마지막 32 CTA를 64 CTA로 분산했다. 14의 뒷부분은 135 registers/thread, 32768 B shared, 256 threads, 1 CTA/SM이다. 15는 뒷부분 occupancy가 25%로 올랐지만 탐색에서 61.77T였다. ./build.sh 14 후 ./hybrid.sh 14 로 재현한다.

정확한 수치와 개별 변형은 tables.md를 참조한다. 동적 카운터가 없어 L1 우회, 전력 소모, 메모리 이동, 스케줄링의 독립적인 손실량은 확정할 수 없다. GPU 동작점이 바뀌는 실험에서 1% 미만의 차이는 특히 주의해서 해석해야 한다.

## 최종 검증

장기 측정의 44개 구성(1과 11 각각 16개, 14는 8개, base 4개) 모두 cuBLAS와 bit-exact, relative L2와 max abs는 0, cosine은 1이었다. NaN/Inf는 없고 128개 CPU FP64 표본의 최대 relative L2는 2.496001e-6이다. 1, 11, 14의 4096³ Uniform memcheck, 11의 M=512 추가 seed synccheck는 오류 0건이다. racecheck는 수행하지 않았다. 독립 빌드에서 11과 14의 cuobjdump SASS가 각각 일치했다. rebuild.log를 참조한다.
