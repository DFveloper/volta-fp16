# Volta SM70 GEMM - 가장 약한 크기와 마지막 타일

V100-SXM2-16GB, 150 W, UUID GPU-3eefa6e2-21d9-ff3b-d17f-2ba8626e8c92. 매 실행 전 guard로 CUDA/NVML PCI 주소 04:00.0과 전력 한도 및 compute process를 검사했다. 기존 연구 파일은 수정하지 않았다. 모든 결과는 N=K=4096, A FP16 row major, B FP16 column major, C FP32 row major, alpha 1, beta 0이다. 기준은 cublasGemmEx, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP이다.

## 진단

기존 14의 E2M1 재측정은 M=512/1024/2048/4096에서 cuBLAS 대비 각각 +5.13/+5.61/+4.55/+9.12%였다. M=2048의 주 커널은 1920행에 240개 CTA를 쓴다. 나머지 128행은 별도 커널이 처리한다. 전체 GEMM과 별개로 M=128 GEMM도 동등한 입력, 출력 조건으로 벤치마크했다. 단독 실행은 앞선 커널의 가열과 캐시 상태를 재현하지 않으므로 전체 시간의 일부로 더하지 않는다.

Nsight Systems에서 실제 cuBLAS 실행의 mangled name과 grid를 확인하고 CUPTI 모듈 로드 콜백으로 그 심볼을 포함한 cubin을 추출했다. cuobjdump -sass -fun 으로 해당 함수만 골랐다. kernels.csv, tailkernels.csv, trace.sqlite, tailtrace.sqlite에 근거가 있다. cuBLAS 라이브러리의 실행 바이너리는 배포본에서 제외했다. SASS는 분석용이며 자체 구현은 CUTLASS 소스로 빌드한다.

M=2048에서 cuBLAS는 128x128 CTA와 128 threads, 236 registers/thread, 32 KiB shared를 쓴다. 주 커널 14와 cuBLAS는 512 HMMA당 32 LDS, BAR 1, 누산 의존 간격 중앙값 64로 같았다. 문제는 마지막 행의 grid와 warp 구성이다. M=128의 cuBLAS는 64x64 CTA, 16x8x2 grid, 128 threads, 96 registers/thread, 16 KiB shared다. 원래 마지막 커널은 8x4x1 grid, 256 threads, 135 registers/thread, 32 KiB shared다. 32개 CTA만으로는 80 SM을 동시에 채울 수 없다. 이 차이는 HMMA 명령 밀도만으로 보이지 않는다.

## 실험 번호

- 11은 단일 128x256 커널, 14는 기존 혼합 커널이다. 33은 마지막 warp를 64x64로 바꾸고 cuBLAS의 LDG.E.128.SYS를 적용했다. 34는 이 경로가 처리하는 행을 128에서 768로 늘렸다. 35는 33에서 .cg를 유지한 대조군, 36은 글로벌 로드 시점을 한 단계 늦춘 실험이다. 36의 최종 SASS에서 LDG 위치는 33과 똑같아 의도한 변화가 나타나지 않았다.
- 37과 38은 M=128에서 각각 14, 33의 마지막 행 루프를 단독 측정한다. 39는 64x64 CTA, 32x32 warp, 128 threads, 16 KiB shared, 96 registers, grid 16x8x1을 사용한다. 40은 같은 배치에서 .cg를 쓴다. 43은 39의 serial split-K 2 대조군이다. K 일부를 생략하지 않으며 두 구간의 FP32 부분합을 결합한다. 39와 43은 M=128 전용으로 평가했다.
- 41은 39를 14의 마지막 단계에 적용한다. 42는 64x128 CTA로 64개 블록을 사용한다. 2048행용 변형을 4096행 대체 경로로 사용하지 않는다. 4096행은 기존 14를 유지한다.
- loops.csv는 역분기 루프의 명령 수, schedule.csv는 각 명령 앞의 HMMA 수 범위, deps.csv는 정적 누산 레지스터 의존 간격이다. blas는 M=2048, smallblas는 M=128이다. 39와 smallblas는 128 HMMA, 16 LDS, 8 STS, 4 LDG, 1 BAR, HMMA당 reuse 1.688로 일치했다. 정수 계열 명령은 33개와 41개다. 이 수치는 동적 stall이나 실제 캐시 적중률 측정값이 아니다.

## 결론 및 검증

M=128 E2M1에서 기존 37은 23.658T, 39는 30.655T였다. 39는 모든 라운드에서 같은 실행의 cuBLAS보다 빨랐다. .cg 대조군 40도 30.184T로 cuBLAS보다 빨라 주된 차이는 타일 구성에 있었다. Uniform의 39는 비트 단위로 일치하지 않지만 상대 L2 1.427e-6으로 허용 오차 1e-4를 충족했다. 43은 E2M1과 Uniform 모두 비트 단위로 일치했다. 최초 split-K 구현은 두 번째 구간의 K 시작 오프셋 누락으로 탈락했고 rejected에 보관했다. 수정 후 다시 빌드하고 검증했다.

M=2048에 39를 통합한 41은 E2M1 59.029T로 같은 묶음의 14 (59.941T)보다 느렸다. SM 클럭 877 대 930 MHz, TF/GHz 67.31 대 64.45였다. Uniform도 46.668 대 47.578T로 하락했다. 42는 E2M1 60.084 대 59.848T로 차이가 CV보다 작았다. 전체 2048행은 기존 14 유지가 합리적이다. 이 결과를 4096³에 일반화하지 않는다. SASS와 PTX는 일대일 대응하지 않으며, 두 2048행 변형과 128행 39가 각각 cuBLAS를 넘어 별도의 전체 PTX 재구현은 진행하지 않았다.

## 재현

이전 결과가 덮어써지므로 새 디렉터리에서 실행한다. CUDA 12.4, NVML, cuBLAS, Nsight Systems, CUPTI 및 Python 3이 필요하다. 사용한 CUTLASS 헤더는 vendor에 포함했다.

```bash
./build.sh 11 14 33 34 35 36 37 38 39 40 41 42 43
mkdir -p final
./trace.sh
./tail.sh
bash capture_tail.sh
./small.sh 39 40
./split.sh
./bench.sh final/run e2m1 384 5 14 33 34 11 35 36
./bench.sh final/run uniform 384 5 33 14
./bench.sh final/retest e2m1 384 5 33 14
./bench.sh final/mixed e2m1 384 5 41 14
./bench.sh final/mixed uniform 384 5 14 41
./bench.sh final/check e2m1 384 5 42 14
./validate.sh
./analyze.sh
python3 verify.py
```

final의 128행은 2048회, 2048행은 384회씩 각각 5라운드이며 매 구간 128회 예열했다. CUDA Event 측정 순서는 구현별로 교차했다. TFLOPS는 2MNK 기준 라운드 중앙값이다. baseline은 256회 3라운드, trial은 192회 3라운드다. summary.csv 및 summary.json의 M 필드로 크기를 구분한다. .tel은 구현,라운드,SM MHz,메모리 MHz,mW,사용률,온도,제한 누적 ns,상태,프로세스 수,단조 시각 us,제한 플래그다. 누적값의 비정상적인 역행 때문에 누적 시간은 해석하지 않았다. verified.log는 정확도와 루프 대조 결과다. Nsight Systems의 launch 추적은 동적 stall 측정이 아니다.
