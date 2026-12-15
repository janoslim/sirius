# =============================================================================
# Espresso (SmartSSD Parquet decoding) for the Sirius Parquet scan.
#
# Builds src/op/scan/espresso and the TableFilterSet lowering module of Espresso's
# DuckDB extension into the Sirius library, and links Espresso's prebuilt host
# runtime. Both come from one commit of the cpu-smartssd-olap repository:
#
#   ESPRESSO_SOURCE_DIR       a checkout (or `git archive`) holding host-runtime/ and
#                             fpga-offloading/five-stage-page-core/ of that commit
#   ESPRESSO_RUNTIME_LIBRARY  libslice_host_runtime.so built from the same commit
#                             (host-runtime/scripts/offline_check_d703.sh builds it)
#   ESPRESSO_XRT_LIBRARY_DIR  where the runtime finds libxrt_coreutil.so.2 when linking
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

target_sources(
  sirius_objects
  PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/op/scan/espresso/espresso_columns.cpp"
          "${CMAKE_CURRENT_SOURCE_DIR}/src/op/scan/espresso/espresso_decoder.cpp"
          "${CMAKE_CURRENT_SOURCE_DIR}/src/op/scan/espresso/espresso_scan.cpp"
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
