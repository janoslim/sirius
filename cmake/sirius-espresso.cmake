# =============================================================================
# Espresso (SmartSSD Parquet decoding) for the Sirius Parquet scan.
#
# Builds src/op/scan/espresso and the TableFilterSet lowering module of Espresso's
# DuckDB extension into the Sirius library, and links Espresso's prebuilt host
# runtime. Both come from the cpu-smartssd-olap repository:
#
#   ESPRESSO_SOURCE_DIR       a source tree holding host-runtime/scan-runtime/ (the runtime's
#                             public header and the headers it includes),
#                             host-runtime/duckdb-common/ (the filter lowering) and the format
#                             model headers under fpga-offloading/five-stage-page-core/
#   ESPRESSO_RUNTIME_LIBRARY  libslice_host_runtime.so built from the commit whose
#                             host-runtime/scan-runtime/ headers are in ESPRESSO_SOURCE_DIR
#                             (the runtime's mango release build makes it)
#   ESPRESSO_XRT_LIBRARY_DIR  where the runtime finds libxrt_coreutil.so.2 when linking
#
# Why the header commit must be the library's: RowGroupScanStats, RowGroupScanResult and the
# session API cross the library boundary by value, so a header from another commit can change
# their layout silently. duckdb-common/ may come from another commit (it was split out of the
# DuckDB extension in commit ac1c3baf, after which the runtime branches never touched it) as long
# as it compiles against those headers; the build folder records where each file came from.
#
# Pass them through the Makefile, for example:
#   pixi run make SIRIUS_CMAKE_FLAGS="<defaults> -DESPRESSO_SOURCE_DIR=... -DESPRESSO_RUNTIME_LIBRARY=..."
# A missing input stops the configure step. Whether a scan uses Espresso is decided at run time
# (SIRIUS_ESPRESSO, see src/op/scan/espresso/espresso_scan.hpp); unset, Sirius runs as official.
# =============================================================================

set(ESPRESSO_SOURCE_DIR
    ""
    CACHE PATH "cpu-smartssd-olap sources of the Espresso commit")
set(ESPRESSO_RUNTIME_LIBRARY
    ""
    CACHE FILEPATH "libslice_host_runtime.so built from ESPRESSO_SOURCE_DIR")
set(ESPRESSO_XRT_LIBRARY_DIR
    "/opt/xilinx/xrt/lib"
    CACHE PATH "Directory of libxrt_coreutil.so.2, which the runtime links")

set(_espresso_runtime_dir "${ESPRESSO_SOURCE_DIR}/host-runtime/scan-runtime")
set(_espresso_lowering_dir "${ESPRESSO_SOURCE_DIR}/host-runtime/duckdb-common")
set(_espresso_model_dir "${ESPRESSO_SOURCE_DIR}/fpga-offloading/five-stage-page-core")
if(NOT EXISTS "${_espresso_runtime_dir}/slice_host_runtime.hpp"
   OR NOT EXISTS "${_espresso_lowering_dir}/table_filter_lowering.cpp")
  message(
    FATAL_ERROR
      "ESPRESSO_SOURCE_DIR='${ESPRESSO_SOURCE_DIR}' holds no Espresso host runtime and filter lowering"
  )
endif()
if(NOT EXISTS "${ESPRESSO_RUNTIME_LIBRARY}")
  message(
    FATAL_ERROR
      "ESPRESSO_RUNTIME_LIBRARY='${ESPRESSO_RUNTIME_LIBRARY}' is not a built libslice_host_runtime.so"
  )
endif()

# Headers: the runtime's public header, the format-model headers it includes, the
# string matcher and the shared filter lowering.
set(_espresso_include_dirs
    "${_espresso_runtime_dir}" "${_espresso_lowering_dir}"
    "${_espresso_model_dir}/slice-architecture/verilator-slice/model"
    "${_espresso_model_dir}/model")

# The GPU unpacker (src/op/scan/espresso/gpu_unpack/) reads the directory the runtime publishes in
# gpu_unpack_directory.hpp (runtime branch v59d-sirius-unpack-api and later).
if(NOT EXISTS "${_espresso_runtime_dir}/gpu_unpack_directory.hpp")
  message(
    FATAL_ERROR
      "ESPRESSO_SOURCE_DIR='${ESPRESSO_SOURCE_DIR}' has no gpu_unpack_directory.hpp (runtime branch v59d-sirius-unpack-api)"
  )
endif()

target_sources(
  sirius_objects
  PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/op/scan/espresso/gpu_unpack/gpu_unpack.cu"
          "${CMAKE_CURRENT_SOURCE_DIR}/src/op/scan/espresso/espresso_admission.cpp"
          "${CMAKE_CURRENT_SOURCE_DIR}/src/op/scan/espresso/espresso_columns.cpp"
          "${CMAKE_CURRENT_SOURCE_DIR}/src/op/scan/espresso/espresso_decoder.cpp"
          "${CMAKE_CURRENT_SOURCE_DIR}/src/op/scan/espresso/espresso_gpu_receive.cpp"
          "${CMAKE_CURRENT_SOURCE_DIR}/src/op/scan/espresso/espresso_prefetcher.cpp"
          "${CMAKE_CURRENT_SOURCE_DIR}/src/op/scan/espresso/espresso_qpu_telemetry.cpp"
          "${CMAKE_CURRENT_SOURCE_DIR}/src/op/scan/espresso/espresso_scan.cpp"
          "${CMAKE_CURRENT_SOURCE_DIR}/src/op/scan/espresso/espresso_timeline.cpp"
          "${_espresso_lowering_dir}/table_filter_lowering.cpp")
target_include_directories(sirius_objects PRIVATE ${_espresso_include_dirs})
# Tests link sirius_core and include the runtime header for its card-free test hooks.
target_include_directories(sirius_core
                           PUBLIC "$<BUILD_INTERFACE:${_espresso_include_dirs}>")

# The runtime is a prebuilt shared library. libsirius finds it next to itself
# ($ORIGIN, sirius-targets.cmake), so it is installed into the same directory.
target_link_libraries(sirius_shared PRIVATE "${ESPRESSO_RUNTIME_LIBRARY}")
target_link_libraries(sirius_core
                      PUBLIC "$<BUILD_INTERFACE:${ESPRESSO_RUNTIME_LIBRARY}>")
# The linker checks the runtime's own dependencies (XRT) when it links libsirius and executables.
target_link_options(sirius_shared PRIVATE
                    "LINKER:-rpath-link,${ESPRESSO_XRT_LIBRARY_DIR}")
target_link_options(sirius_core INTERFACE
                    "LINKER:-rpath-link,${ESPRESSO_XRT_LIBRARY_DIR}")
install(
  FILES "${ESPRESSO_RUNTIME_LIBRARY}"
  DESTINATION "${CMAKE_INSTALL_LIBDIR}"
  COMPONENT sirius_library)
