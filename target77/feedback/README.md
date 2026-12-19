# SM70 GEMM 피드백 실험

V100-SXM2-16GB 150 W, UUID GPU-3eefa6e2-21d9-ff3b-d17f-2ba8626e8c92. 이 디렉터리의 코드는 4096³ Native FP16 입력, FP32 누산, FP32 전체 출력 실험이다. 성능은 CUDA Event로 측정하고 2MNK를 사용했다. guard에서 CUDA와 NVML의 PCI 주소 04:00.0과 전력 한도, 유휴 여부를 검사했다. 기존 GPU 설정과 다른 GPU의 작업은 유지했다.

## 재현

빌드에는 CUDA 12.4, NVML, cuBLAS가 필요하다. CUTLASS 3.5.1 헤더를 포함했다. 압축을 새 디렉터리에 풀어 실행한다. 같은 이름의 실험 파일은 갱신된다.

```bash
./build.sh p0 p1 p2 3 6 11 c3 c6 w32 w64 d10 d11 d12 d20 d30 d40 d41 d42 d50 d60 d61 d62 d70 d71 d72 d80 d81 d82 d90 d92
./trial.sh pre 3 6 11 p0 p1 p2
./trial.sh first c3 c6 d10 d11 d12
./trial.sh second d20 d30 d40
./runstep.sh d41 d42 d50 w32 w64 d60 d61 d62 d70 d71 d72 d80 d81 d82 d90 d92
./benchmark.sh e2m1 3 c3 6 11 p0
./benchmark.sh e2m1 d80 d81 d82 p1 p2
./benchmark.sh uniform p0 d80
./benchmark.sh e2m1 d90 d92
./benchmark.sh uniform d90
./correctness.sh d90
./correctness.sh d80
./analyze.sh
```

탐색은 128회씩 3라운드, final은 128회 warmup 후 256회씩 5라운드다. 각 라운드에서 cuBLAS와 custom 순서를 교차했다. 단계별 변경은 개발 순서로 측정했고 trial.sh 및 benchmark.sh는 호출마다 후보를 섞는다. pre의 원본 실행 파일은 이전 연구에서 가져왔다. results.md에 중앙값, 변동계수, 패킹 시간이 있다. summary.csv와 summary.json은 구현별 센서, 정확도, 시간 통계를 포함한다. 원시 CSV의 열은 TM,TN,TK,WM,WN,swizzle,serial,M,N,K,input,round,order,custom_us,blas_us,custom_T,blas_T,L2,max_abs다. .tel 파일에서 센서 행은 구현,라운드,SM MHz,메모리 MHz,mW,GPU 사용률,섭씨,누적 제한 ns,상태 코드,프로세스 수,단조 시각 us,SW power cap 플래그다. 이전과 같이 누적 카운터가 비정상적이어서 시간 차이는 해석하지 않았다.

## SASS 분석과 수정

loops.py는 역방향 분기 중 HMMA가 가장 많은 루프를 꺼낸다. schedule.csv의 범위는 각 LDG/STS/BAR 앞의 HMMA 개수다. deps.csv는 현 HMMA의 누산 입력 레지스터를 직전에 쓴 HMMA를 찾고 둘 사이 HMMA 인덱스 차이를 센다. 이 정적 근사는 루프 경계와 비 HMMA 명령의 레지스터 재사용을 추적하지 않는다. loops.csv의 동일 목적 레지스터 반복 간격과는 구분해야 한다. archive-cuBLAS.loop.sass는 기존 연구의 combined_cuBLAS.loop.sass다. 현재 cuBLAS 실행의 커널 식별을 보장하지 않으므로 스케줄 참고용으로만 사용했다. cuBLAS 시간은 이번에 직접 측정했다.

- p0는 일반 layout, p1은 [K/8,row,8], p2는 [K/32,row,32]로 저장한다. dXY의 X는 아래 수정 단계, Y는 해당 입력 layout이다. 원래 PTX는 512 HMMA, 40 LDS, 2 BAR였고 전역 로드와 공유 메모리 저장이 첫 HMMA 앞에 몰렸다. 보관된 cuBLAS 루프는 512 HMMA, 32 LDS, 1 BAR였다.
- d10은 공유 메모리를 16 KiB에서 32 KiB로 늘려 배리어를 1개로 줄였다. LDG 직후 STS가 남아 중앙값은 41.15T였다. d20은 레지스터에 먼저 읽고 나중에 저장하도록 분리했다. LDG는 HMMA 193~242개 뒤, STS는 492~498개 뒤에 나타났다. 탐색 50.70T를 얻었다.
- d30은 8x2 조각 순회를 4x4로 바꿨다. LDS가 40에서 32로 줄어도 49.98T로 떨어졌다. d40은 공유 메모리 주소 계산에 행의 3번 비트를 XOR해 51.55T였다. bank conflict 감소 여부는 카운터로 확인하지 못했다.
- d50은 predicated ld.global.cg를 사용한다. d60은 A/B 저장을 K 그룹 2와 3으로 옮겨 LDG가 HMMA 0~98개, STS가 229~350개 뒤에 배치됐다. d20~d40은 끝에서 마지막 타일을 한번 더 읽고 사용하지 않는다. d50 이후에는 최종 prefetch가 마스킹된다.
- d70은 같은 누산기에서 K 절반 두 개를 바로 실행하던 순서를 바꿨다. 절반마다 열 방향을 번갈아 순회한다. d60 대비 누산 RAW 간격 중앙값이 4에서 64로 늘고 4 이하 표본 256개가 사라졌다. HMMA당 .reuse는 1.496에서 1.725로 늘었다. d80은 16행 간격에서 변하지 않는 XOR를 밖으로 옮겼다. 정수 계열 명령은 79에서 51, 레지스터는 252에서 237로 줄었다. spill은 0이다. d90은 CTA 순서를 N 방향 8개씩 묶었으며 주 루프 명령 개수와 LDG/STS 위치는 유지됐다.
- CUTLASS 3은 128x128, 6은 64x256이다. c3/c6은 각각 같은 타일에 .cg를 적용했다. LDG.E.128.STRONG.GPU가 8개와 10개 생겼다. c3의 5라운드 중앙값은 cuBLAS보다 1.68% 높았다. c6은 개선이 미미했다. w32와 w64는 c6의 warp를 32x64와 64x32로 줄였다. 512 HMMA로 환산한 LDS가 32에서 48로 늘었고 탐색은 50.30T와 49.62T였다. 기존 후보 11은 CTA를 128x256으로 확장해 512 HMMA당 LDG/STS가 10/20에서 6/12가 된다. 이 경로가 이번 비교의 가장 빠른 일반 입력 구현이다.

## 채택 판단

4096³에서 입력을 직접 받는 PTX 구현은 d90으로 개선됐다. E2M1에서 p0의 41.320T에서 54.615T까지 올랐지만 같은 실행의 cuBLAS 57.107T에는 못 미쳤다. 전체 연구의 기존 승자는 유지한다. 커널 6에서 단순히 warp를 줄이는 시도는 폐기했고 재사용을 늘린 기존 11을 권장한다.

d92의 56.677T와 cuBLAS의 56.652T는 변동 범위 내의 동률이다. d92에서 활성값 A는 77.424 us, 가중치 B는 77.304 us에 패킹했다. 고정 가중치도 최초 B 패킹이 필요하다. 해당 숫자는 따로 측정했고 실제 E2E 성능은 측정하지 않았다. 프리패킹을 요구하는 d81/d82/d92는 일반 입력 기록에서 제외한다.

재빌드 결과는 repro.log, 정확도 검사는 .check, .tel, .memcheck와 .sync에 있다. d80, d81, d82의 독립 빌드에서 SASS가 일치했다. Nsight Compute는 ERR_NVGPUCTRPERM으로 차단됐다. 권한은 변경하지 않았다. .reuse와 누산 간격은 정적 결과이며 실제 stall 또는 bank conflict 수치로 해석하지 않는다. 단계마다 온도와 실측 클럭 차이가 있어 성능 차이 전부를 단일 명령에 귀속할 수 없다.
