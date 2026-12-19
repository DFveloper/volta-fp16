# SM70 CUTLASS 최고 후보 개선 실험

기존 11과 14를 기준으로 4096³ FP16 입력과 FP32 누산 및 출력을 측정했다. 14는 M 방향 3840행을 128x256x32 CTA, 64x64x32 warp로 처리한 다음 256행을 128x128x32 CTA, 64x32x32 warp로 처리한다. 27은 마지막 256행에만 K 타일 64를 적용한다. 둘 다 K 전체를 처리하고 모든 출력을 쓴다. A는 row major, B는 column major, C는 row major다. alpha=1, beta=0, N=K=4096, 완전한 타일만 지원한다. 패킹과 split-K는 없다. 기존 연구 디렉터리의 원본은 그대로 두었다.

## 재현

CUDA 12.4.131, NVML, cuBLAS, CUTLASS 3.5.1 헤더를 쓴다. vendor에 CUTLASS를 포함했다. 새 디렉터리에 압축을 풀어 실행한다. 동일한 이름의 결과는 갱신된다.

```bash
./build.sh 11 14 27
./explore.sh 14 27
./benchmark.sh e2m1 14 11 27
./pair.sh e2m1 14 27
./pair.sh uniform 14 27
./benchmark.sh uniform 14 27
./validate.sh
./analyze.sh
```

전체 탐색 후보는 14, 17, 18, 19, 21~32다. build.sh와 explore.sh에 번호를 공백으로 구분해 전달한다. 이번 측정은 GPU-3eefa6e2-21d9-ff3b-d17f-2ba8626e8c92를 사용했다. guard는 CUDA와 NVML의 PCI 주소 04:00.0, 150W 제한과 compute process를 확인한다. 설정 변경은 없다.

## 데이터 해석

- pre는 원래 실행 파일의 재측정이다. scan은 48회 예열 후 128회씩 3라운드다. PARTS=1로 주 커널과 마지막 행 커널을 각각 따로 측정한 값이 .tel의 main_us와 tail_us에 있다. 두 구간에서 SM 클럭이 다르고 독립 반복이므로 합산해 전체 성능을 계산하지 않는다.
- final은 128회 예열 후 256회씩 5라운드다. pair는 첫 후보를 무작위로 정한 다음 2라운드씩 4회 후보 실행 순서를 바꿔 총 8라운드다. 각 프로세스 안에서는 cuBLAS와 custom 측정 순서를 매 라운드 교차한다. CUDA Event 전체 구간에 두 커널 실행이 모두 들어간다. cuBLAS는 cublasGemmEx의 CUBLAS_COMPUTE_32F와 CUBLAS_GEMM_DEFAULT_TENSOR_OP다.
- results.md, summary.csv, summary.json은 라운드별 TFLOPS 중앙값, 변동, 센서, 정확도 통계다. 원시 .csv 열은 TM,TN,TK,WM,WN,swizzle,serial,M,N,K,input,round,order,custom_us,blas_us,custom_T,blas_T,L2,max_abs다. 타일 열은 첫 커널을 표시한다. .tel의 센서 행은 구현,라운드,SM MHz,메모리 MHz,mW,사용률,온도,전력 제한 누적 ns,상태,프로세스 수,단조 시각 us,SW power cap 플래그다. 누적 제한 카운터는 기존처럼 비정상적으로 커서 해석에서 제외했다.
- loops.csv는 HMMA가 가장 많은 역분기 구간을 추출한다. schedule.csv는 각 LDG, STS, BAR 앞에 나온 HMMA 개수 범위를 보여 준다. deps.csv의 RAW 간격은 누산 입력 레지스터를 마지막으로 쓴 HMMA와의 정적 HMMA 인덱스 차이다. 실제 stall 시간은 측정하지 못했다.

## 변경과 실패

- 주 커널은 이미 HMMA 누산 RAW 간격 중앙값 64, HMMA당 .reuse 1.7344, 512 HMMA당 LDS 32개와 BAR 1개였다. 이전 PTX 경로에서 해결한 짧은 의존 간격 문제가 없었다.
- 16은 공유 메모리 쓰기 iterator가 이미 1번 stage에 있다는 점을 잘못 반영해 L2 0.5075로 탈락했다. rejected에 남겼고 성능표에서 제외했다. 21은 기준점에서 -stage로 수정해 비트 일치를 회복했다. 마지막 행 정수 명령은 37개에서 28개로 줄었지만 전체 중앙값 개선은 없었다.
- 17은 STS를 앞당겨 주 루프의 STS 위치가 HMMA 396~474개 뒤에서 181~344개 뒤로 바뀌었다. 마지막 행 커널 독립 시간은 184.46 us에서 211.07 us로 증가했다. 18은 주 커널의 alpha/beta 처리를 생략했다. 19는 swizzle 4다. 22는 K 반복 횟수 고정과 마스크 단순화, 23은 21과 22의 결합이다. 24의 마지막 CTA는 256x64로 LDG가 4개에서 5개로 늘었다.
- 25는 완전한 타일에 대한 FP32 store predicate를 제거했다. 두 커널 합계 96개 STG 중 조건부 명령이 92개에서 0개로 줄었다. 26은 추가로 양쪽 epilogue의 ScaleType::Nothing을 사용했다. 첫 빌드의 중복 헤더 오류는 상대 include를 쓰는 thread map 헤더를 overlay에 함께 두어 해결했다.
- 27의 마지막 행 루프는 512 HMMA 기준 680명령에서 640명령, BAR 2개에서 1개로 줄었다. LDG 8, LDS 48, STS 16은 유지됐다. 레지스터는 135개에서 151개, 공유 메모리는 32에서 64 KiB로 늘었다. 27의 초기 로그에 나온 tail CTAs/SM 0은 48 KiB 초과 동적 공유 메모리 허용 설정 전에 occupancy를 조회한 오류다. 조회 시점을 수정했고 SASS를 다시 비교했다.
- 28과 29는 N 방향으로 주 커널과 나머지를 분리했다. 28은 주 CTA 축도 뒤집었다. 30은 21과 27의 결합이다. 31은 두 커널 모두 K 타일 64를 적용했고 32는 여기에 21을 결합했다. 31은 주 루프 1024 HMMA 기준 1228명령에서 1188명령으로 줄었지만 공유 메모리 96 KiB와 레지스터 238개가 필요했고 58.51T로 떨어졌다.

## 검증과 적용 범위

27의 4096³ Uniform, Scaled, E2M1, 추가 seed와 M 512/1024/2048 Uniform을 검증했다. 4096³ memcheck와 synccheck에서 오류가 없었다. Nsight Compute는 ERR_NVGPUCTRPERM으로 차단됐다. 실제 Tensor active와 bank conflict는 관측하지 못했다. 하드웨어 설정을 바꾸지 않았다.

후보 27은 이 작업 디렉터리에 이미 구현됐다. candidate27.patch는 이전 target77의 복사본에만 적용할 수 있는 최소 변경이다. 원본 디렉터리에서 dry-run을 통과했고 별도 복사본에 이 변경만 남겨 재빌드한 결과 후보 27의 SASS와 일치했다. clean.log와 rebuild.log를 참조한다. 실험 코드에 다시 패치를 적용할 필요는 없다.

```bash
# 이전 target77 복사본에서만 사용
patch -p1 < candidate27.patch
./build.sh 27
./correctness.sh 27
```

## 판정

첫 5라운드 E2M1 중앙값은 14가 62.199T, 27이 62.604T였다. 실행 순서를 교차한 8라운드에서 14와 27은 E2M1 61.706/61.719T, Uniform 48.191/48.289T였다. 두 입력 모두 27은 8회 중 4회 앞섰다. 중앙값 비율 차이는 각각 +0.020%, +0.205%이고 대응 라운드별 변화율의 중앙값은 -0.004%, +0.106%다. 안정적인 우위가 확인되지 않아 14의 교체를 권장하지 않는다. 비교는 python3 compare.py로 재생성할 수 있다. 27개 유효 측정 구성, 총 111개 라운드의 타이밍 전 정확도 검사를 모두 통과했다.
