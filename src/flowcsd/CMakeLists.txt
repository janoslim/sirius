# Espresso v1222: Parquet scans on the SmartSSD cards of mango (ESPRESSO_V1222_RUNTIME=1).
#
# The card runtime, gpu-driven-xrt (the GPU starts the FPGA and its DMA engine) and Tutti (the GPU drives the SSDs) are
# compiled into Sirius from their own trees, so there is one copy of each. A missing tree stops the configure step.
set(FLOWCSD_ESPRESSO_V1222_DIR
    "/home/chaemin/gpu-smartssd-olap/espresso/runtime_v1222"
    CACHE PATH "Espresso v1222 card runtime tree (include/, src/)")
set(FLOWCSD_GPU_DRIVEN_XRT_DIR
    "/home/chaemin/gpu-smartssd-olap/xrt-smartssd-platform/gpu-driven-xrt"
    CACHE PATH "gpu-driven-xrt library tree (include/, src/)")
set(FLOWCSD_TUTTI_DIR
    "/home/chaemin/src/tutti"
    CACHE PATH "Tutti source tree with its built libnvm.so")
set(FLOWCSD_XRT_DIR
    "/opt/xilinx/xrt"
    CACHE PATH "XRT install (include/, lib/)")

set(FLOWCSD_TUTTI_NVME_DIR "${FLOWCSD_TUTTI_DIR}/csrc/device_manager/nvme/libnvm")
# cmake/sirius-targets.cmake puts this directory and the one of XRT on the run path of libsirius.so.
set(FLOWCSD_TUTTI_LIBNVM_DIR
    "${FLOWCSD_TUTTI_DIR}/build/csrc/device_manager/nvme/libnvm"
    CACHE PATH "Directory of libnvm.so")

# Linked in cmake/sirius-targets.cmake. gpu-driven-xrt reads the card image's UUID, so executables that link Sirius
# statically must name libuuid, although libxrt_coreutil needs it too.
find_library(FLOWCSD_XRT_COREUTIL xrt_coreutil PATHS "${FLOWCSD_XRT_DIR}/lib"
             NO_DEFAULT_PATH REQUIRED)
find_library(FLOWCSD_TUTTI_NVM nvm PATHS "${FLOWCSD_TUTTI_LIBNVM_DIR}"
             NO_DEFAULT_PATH REQUIRED)
find_library(FLOWCSD_UUID uuid PATHS "${cudf_DIR}/../.." NO_DEFAULT_PATH REQUIRED)

# All sources of the runtime, so that a file added there needs no change here.
file(GLOB _espresso_runtime_sources CONFIGURE_DEPENDS
     "${FLOWCSD_ESPRESSO_V1222_DIR}/src/*.cu"
     "${FLOWCSD_ESPRESSO_V1222_DIR}/src/*.cpp")
if(NOT _espresso_runtime_sources)
  message(FATAL_ERROR "No Espresso runtime sources in ${FLOWCSD_ESPRESSO_V1222_DIR}/src")
endif()

target_sources(sirius_objects PRIVATE scan_condition_translator.cpp)

# These sources see the headers of the runtime, XRT and Tutti; the rest of Sirius does not.
set(_espresso_card_sources
    espresso_join_filters.cpp
    espresso_scan_request.cpp
    espresso_scan_service.cpp
    espresso_settings.cpp
    espresso_stage_log.cu
    ${_espresso_runtime_sources}
    "${FLOWCSD_GPU_DRIVEN_XRT_DIR}/src/gpu_driven_xrt.cu"
    "${FLOWCSD_GPU_DRIVEN_XRT_DIR}/src/xdma_c2h.cu"
    "${FLOWCSD_TUTTI_DIR}/csrc/data_paths/local_nvme/io/nvme_queue_group.cu"
    "${FLOWCSD_TUTTI_DIR}/csrc/data_paths/local_nvme/io/device_target.cu")
target_sources(sirius_objects PRIVATE ${_espresso_card_sources})
set(_espresso_include_directories
    "${FLOWCSD_ESPRESSO_V1222_DIR}/include"
    "${FLOWCSD_GPU_DRIVEN_XRT_DIR}/include"
    "${FLOWCSD_XRT_DIR}/include"
    "${FLOWCSD_TUTTI_DIR}"
    "${FLOWCSD_TUTTI_DIR}/csrc/include"
    "${FLOWCSD_TUTTI_NVME_DIR}/include"
    ${CUDAToolkit_INCLUDE_DIRS})
# --expt-relaxed-constexpr: device code calls constexpr helpers of plain C++ headers that the FPGA kernels share.
set_source_files_properties(
  ${_espresso_card_sources} TARGET_DIRECTORY sirius_objects
  PROPERTIES INCLUDE_DIRECTORIES "${_espresso_include_directories}"
             COMPILE_DEFINITIONS "TUTTI_USE_CUDA=1"
             COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>")
