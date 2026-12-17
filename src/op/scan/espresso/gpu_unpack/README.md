# Espresso GPU 풀기 (`src/op/scan/espresso/gpu_unpack/`)

SmartSSD 카드(FPGA)가 걸러 내고 디코드한 출력(Espresso 슬라이스 형식)을 **GPU에서** cuDF 열 버퍼로 푸는 코드다. 카드 출력이 GPU 메모리에 직접 내려앉는 경로(GPU 직접 DMA, cpu-smartssd-olap 단계 (c))에서 호스트 런타임의 Stage 4(CPU 풀기)를 대신한다. 이 폴더는 단계 (b)다.

## 파일

| 파일 | 내용 |
|---|---|
| `gpu_unpack.hpp` | 공개 API: `unpacker`, 출력 열 `column_output`, 변환 종류 `output_kind`, 오류 `error_code`, 결과 `unpack_results` |
| `gpu_unpack.cu` | 커널과 호스트 쪽 구현 |
| `gpu_unpack_device.cuh` | 커널이 함께 쓰는 장치 함수: 작업 공간 레코드, 오류 기록, 바이트·비트 읽기, 블록 스캔, FPGA 레인 배치, Snappy, RLE/비트팩 혼합 커서, DELTA_BINARY_PACKED 커서, 문자열 길이 묶음 |
| `../../../../test/cpp/scan/espresso_gpu_unpack/` | 카드 없는 동등성 시험(아래) |

빌드: `cmake/sirius-espresso.cmake`가 `gpu_unpack.cu`를 `sirius_objects`에 넣는다. `ESPRESSO_SOURCE_DIR`의 런타임 트리에 `host-runtime/scan-runtime/gpu_unpack_directory.hpp`(런타임 브랜치 `v59d-sirius-unpack-api` 이후)가 없으면 구성 단계에서 멈춘다. 아직 Sirius 스캔 경로(`espresso_decoder.cpp`)에서 부르지 않는다(통합은 단계 (c)·(d)).

## 입력과 출력

- 입력 1, 디렉터리(호스트 메모리): `espresso::slice_rt::gpu_unpack::GpuLogicalRowGroup`(런타임 공개 헤더 `gpu_unpack_directory.hpp`). 논리 행 그룹 하나의 열마다, 미니 행 그룹마다 카드 출력 청크 하나가 GPU 메모리 어디에 있는지(수신 버퍼 장치 주소, 청크 위치·길이, 벡터·보조·디렉터리 구역의 내려앉은 위치, 생존 비트맵 위치, 원본 페이지용 청크 정보). 필드마다 런타임 내부 출처는 그 헤더와 cpu-smartssd-olap `host-runtime/README.md` "GPU 풀기 디렉터리" 절에 있다.
- 입력 2, 카드 출력 바이트(GPU 메모리): Espresso 출력 형식 그대로. 꼬리의 구역 위치는 읽지 않고 디렉터리 값을 쓴다(GPU 메모리의 꼬리는 아무도 고쳐 쓰지 않기 때문).
- 입력 3, 출력 버퍼(GPU 메모리, Sirius가 cuDF 열로 잡은 것): 열마다 `column_output`. 고정폭은 값 버퍼, 문자열은 INT32 오프셋과 글자 버퍼, 널이 있을 수 있으면 cuDF null 마스크. `row_base`로 한 분할의 여러 행 그룹을 한 열에 이어 쓸 수 있다.
- 입력 4, 작업 공간(GPU 메모리): `unpacker::workspace_bytes(row_group)` 바이트. 디렉터리 사본, 청크·페이지 상태, 사전 작업 공간(Snappy 사전 풀기 상한 = 사전 구역 × 64/3, 세 칸).
- 출력: 값, null 마스크, 문자열 오프셋·글자, 그리고 작은 결과 블록(첫 오류, 열마다 null 수와 글자 끝 위치)을 GPU 메모리에.

## 호출 순서와 호스트 동기

1. `unpacker u(row_group, outputs, workspace, bytes)`: 디렉터리와 출력 검사(호스트), 작업 공간 배치.
2. `u.enqueue_decode(stream)`: 검사, 고정폭 열 완성, null 마스크, 문자열 오프셋. **호스트 대기 없음.**
3. 문자열 열이 있으면 결과 블록(`device_results()`, `results_bytes()` 바이트)을 한 번 읽는다(장치→호스트 복사 한 번과 대기 한 번). 글자 버퍼 크기는 카드 출력을 풀어 봐야 알 수 있어서다. cuDF Parquet 리더도 같은 이유로 문자열 크기를 읽고 기다린다. 여러 행 그룹을 한 번에 읽어도 된다(오프셋은 앞 행 그룹 끝에서 이어진다, `continue_offsets`).
4. 글자 버퍼를 잡고 `u.enqueue_string_characters(outputs, stream)`.
5. 출력을 쓰기 전에 결과 블록을 꼭 읽는다. 오류가 있으면 출력은 무효다(조용한 대체 없음).

## 커널 순서 (한 논리 행 그룹)

| 순서 | 커널 | 격자 | 하는 일 | CPU 대응 (`host-runtime/scan-runtime/`) |
|---|---|---|---|---|
| 1 | `upload_kernel` | 1 | 디렉터리 표를 커널 인자로 작업 공간에 올림(호스트 버퍼 수명 걱정 없음) | — |
| 2 | `plan_kernel` | 청크마다 블록 | 꼬리 표식, 페이지 수, 구역 순서, 모든 페이지 배치 검사, 페이지별 첫 행 | `open_output_chunk`, `check_page_layout`, `check_slice_pages` (decode/chunk_contract.cpp) |
| 3 | `dictionary_kernel` | 청크마다 워프 | 사전 구역: 하드웨어 배치, 원본 PLAIN 사전 페이지, Snappy 압축 사전 | `ensure_parsed_chunk_dict` (decode/fpga_output_dictionary.cpp) |
| 4 | `finalize_kernel` | 1 | 열마다 조각 순서대로 행 시작, 행 수 = 행 그룹 생존 행 수 확인 | `append_unpacked_column` 순서 |
| 5 | `fixed_pages_kernel` | 페이지마다 | 고정폭 카드 페이지 | `fast_unpack_fixed_chunk_impl` (decode/fpga_fixed_unpack.cpp) |
| 6 | `raw_pages_kernel(0)` | 페이지마다 | 고정폭 원본 페이지 | `decode_lazy_raw_fixed_page_direct` (decode/raw_page_decoders.cpp) |
| 7 | `string_pages_kernel(0)`, `raw_pages_kernel(1)` | 페이지마다 | 문자열 길이, null 마스크 | `fast_unpack_string_chunk_impl`, `decode_lazy_raw_string_page_direct` |
| 8 | `string_bases_kernel` | 열마다 | 페이지별 글자 시작, 열의 글자 끝 | (CPU는 이어 붙이며 셈) |
| 9 | `string_offsets_kernel` | 페이지마다 | 길이 → 끝 오프셋 | `prefix_sum_u32_avx512` |
| 10 | `string_pages_kernel(1)`, `raw_pages_kernel(2)` | 페이지마다 | 글자 복사 | 같은 함수의 복사 부분 |

## 인코딩별 GPU 구현

| 출력 인코딩 | 열 종류 | GPU 방식 |
|---|---|---|
| `ENC_EMPTY` | 모두 | 건너뜀(생존 행 0) |
| `ENC_FIXED_PLAIN` | INT32/INT64/BOOLEAN; 사전 청크면 전폭 코드(사전 페이지 증명 필요); 문자열 사전 청크의 64비트 코드 | 행마다 레인 위치 계산(스칼라, AVX2 256, AVX-512 512 배치 모두), 사전이면 범위 검사 후 조회 |
| `ENC_DICT_BP` | 고정폭, 문자열 | 레인에서 코드, 모든 코드 범위 검사, 사전 조회(문자열은 길이 → 오프셋 → 글자 복사) |
| `ENC_DELTA_FOR` | 고정폭 | 단일 폭: 페이지 기준값 + 레인 값. 256행 미니블록: 미니블록 표(폭, 위치 연속성 검사) 후 미니블록 기준값 + 레인 값. 32비트 열은 2^32로 감김 |
| `ENC_STR_STREAM` | 문자열 | 32비트 길이 또는 길이 묶음(`FLAG_PACKED_STR_LENGTHS`), 길이 합 = 벡터 바이트 검사, 페이지 바이트 한 번 복사 |
| `ENC_SNAPPY_STR` | 문자열(NULL 없음) | 길이 묶음, 길이 합 = Snappy 선언 길이 검사, 워프 하나가 글자 버퍼에 바로 Snappy 풀기 |
| `ENC_RAW_BYPASS` | 모두 | 블록 하나가 페이지 하나: Snappy면 공유 메모리(72 KiB)로 풀기, 정의 수준(RLE/비트팩, 폭 1), 값: PLAIN(INT32/INT64/BOOLEAN 비트/BYTE_ARRAY 길이+바이트), RLE(BOOLEAN), RLE_DICTIONARY·PLAIN_DICTIONARY(코드 폭 바이트 + RLE/비트팩), DELTA_BINARY_PACKED, DELTA_LENGTH_BYTE_ARRAY. 256행 타일마다 필요한 값만 커서로 만들어 생존 행만 씀. NULL 없는 사전 페이지가 일부만 살면 마지막 생존 행까지만 코드를 풀고 살아남은 코드만 검사(CPU와 같음) |

- 사전 구역: 하드웨어 배치(`[개수][오프셋 개수+1][바이트]`, 오프셋 감소·범위 밖 검사), 원본 PLAIN 사전 페이지(4바이트 길이 + 바이트, 끝이 정확히 맞아야 함), `CHUNK_FLAG_DICT_SNAPPY`면 먼저 Snappy 풀기.
- Snappy 해석은 Google snappy `RawUncompress`(런타임이 duckdb_snappy로 링크)와 같은 규칙: 선언 길이(최대 5바이트, 다섯째 바이트 < 16), 태그가 입력 밖이면 실패, 복사 오프셋 0 또는 출력 앞이면 실패, 선언 길이 초과·미달이면 실패, 선언 길이 0이면 나머지를 보지 않고 성공.
- 출력 변환: `int32`, `int64`, `int32_to_int16`, `int32_to_int8`, `int64_to_int32`, `boolean_to_bool8` = Sirius 호스트 스테이징(`espresso_columns.cpp`)의 static_cast와 같다. 문자열은 cuDF INT32 오프셋.

## CPU와 같게 지키는 것과 다른 것

- 같은 것: 행 순서, 값, NULL 행의 값 0과 빈 문자열, null 마스크 비트, 문자열 바이트. 입력 검사(꼬리·구역·페이지 배치, 유효 비트맵 개수, 사전 코드 범위, 미니블록 폭·위치, 길이 합, Snappy, 원본 페이지 생존 비트맵 개수, 정의 수준, 값 스트림의 경계)는 CPU 검사 위치를 따라 같은 입력에서 거절한다. 어느 CPU 검사에 해당하는지는 `error_code` 주석과 코드 주석에 적었다.
- GPU 경로의 한계(명시적 오류로 멈춤, 조용한 CPU 대체 없음):
  - `raw_page_header_unavailable`: 단일 DATA_PAGE V1 인코딩이 아닌 청크의 원본 페이지(CPU는 OffsetIndex로 파일에서 헤더를 읽는다). TPC-H standard-snappy는 모든 청크가 단일 V1 인코딩이다(cpu-smartssd-olap `datasets/README.md`).
  - `raw_page_too_large`: Snappy로 풀면 72 KiB(`unpack_options::raw_page_staging_bytes`)를 넘는 원본 페이지. 데이터셋 페이지 상한은 풀린 크기 64 KiB다(같은 README).
  - `raw_page_too_many_rows`: 행 65,536개를 넘는 원본 페이지(카드 페이지 상한은 8,192행).
  - `string_length_groups_over_limit`: 길이 묶음 256개(65,536 값)를 넘는 페이지.
  - `string_offsets_overflow`: 한 열의 글자가 2^31−1을 넘음(cuDF INT32 오프셋; CPU는 2^32까지).
  - 디렉터리 `flags`가 0이 아닌 행 그룹(호스트가 미룬 문자열 조건, 조인 키 패스가 이미 푼 열): 생성자가 거절한다.
  - 사전 코드 보존(preserve_string_dict, preserve_numeric_dict)은 없다. Sirius는 두 값 모두 false로 세션을 연다.
  - 엄격 검사 모드(`ESPRESSO_SLICE_STRICT_VERIFY=1`의 청크 전체 검사)는 하지 않는다. 운영 기본값은 꺼짐이다.
- 성능 최적화 반영: 원본 우회(`ENC_RAW_BYPASS`) 문자열 페이지는 1차 패스(`raw_pages_kernel(1)`)에서 비사전(`PLAIN`/`DELTA_LENGTH_BYTE_ARRAY`) 페이지의 생존 글자를 작업 공간 캐시(`raw_page_cache`)에 연속 압축하고 사전 Snappy 페이지의 압축 해제 본문을 보관해, 2차 패스(`raw_pages_kernel(2)`)에서 Snappy 재해제와 순차 길이 재탐색 없이 256스레드 32비트 정렬 블록 복사로 끝낸다. `ENC_STR_STREAM` 블록 복사와 행별 문자열 복사도 32비트 정렬 복사 헬퍼(`copy_bytes_block`, `copy_bytes_unaligned`)를 사용한다.
- 알려진 남은 직렬 부분: Snappy 스트림·사전 Snappy 태그는 워프 하나가 차례로 읽는다; 원본 PLAIN 사전 해석은 레인 하나가 항목을 차례로 걷는다; null 마스크는 워프 단위 병합(`__match_any_sync`/`__reduce_or_sync`) 뒤 원자 연산으로 쓴다.

## 시험 (카드 없음, GPU 사용)

- 코드: `test/cpp/scan/espresso_gpu_unpack/`(`test_vectors.{hpp,cpp}`: 시험 벡터와 CPU 정답, `test_gpu_unpack_equivalence.cu`: GPU 실행과 바이트 비교).
- 정답: cpu-smartssd-olap 런타임 라이브러리(v59d 릴리스, Sirius+Espresso 팔이 쓰는 파일)의 `FpgaChunkUnpackerForTest` = 운영 Stage 4 진입점 `unpack_output_chunk_pages`.
- 실행과 결과: cpu-smartssd-olap `motivational_studies/cpu-scan-breakdown/experimental_results/20261216T160011Z-espresso-gpu-unpack-tests-CWjUh06/`(README, `run_gpu_unpack_tests.sbatch`, 로그).
