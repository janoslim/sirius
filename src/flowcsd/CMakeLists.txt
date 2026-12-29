target_sources(sirius_objects PRIVATE flowcsd_config.cpp flowcsd_stats.cpp csd_fpga_runtime.cpp
                                      espresso_settings.cpp scan_condition_translator.cpp)

# Key Idea 1: the SmartSSD FPGA runtime uses the XRT native C++ API (mango: /opt/xilinx/xrt). Only that source sees
# the XRT headers; sirius-targets.cmake links libxrt_coreutil and adds its directory to the library run path.
set(FLOWCSD_XRT_DIR "/opt/xilinx/xrt" CACHE PATH "XRT install used by the SmartSSD CSD runtime")
find_library(FLOWCSD_XRT_COREUTIL xrt_coreutil PATHS "${FLOWCSD_XRT_DIR}/lib" NO_DEFAULT_PATH REQUIRED)
set_source_files_properties(csd_fpga_runtime.cpp TARGET_DIRECTORY sirius_objects
                            PROPERTIES INCLUDE_DIRECTORIES "${FLOWCSD_XRT_DIR}/include")

# Key Idea 3 (FLOWCSD_CSD_KI3=1): the GPU runtime (csd_gpu_runtime.cu) builds on the gpu-driven-xrt library of
# gpu-smartssd-olap (GPU start of FPGA compute units through BAR0, XDMA C2H chains through BAR2) and on snvme's user
# API from Tutti (GPU memory pinned for the card's DMA engine). Both are compiled into Sirius from their own trees, so
# there is one copy of each; a missing tree stops the configure step.
set(FLOWCSD_GPU_DRIVEN_XRT_DIR "/home/chaemin/gpu-smartssd-olap/xrt-smartssd-platform/gpu-driven-xrt"
    CACHE PATH "gpu-driven-xrt library tree (include/, src/) used by the Key Idea 3 GPU runtime")
set(FLOWCSD_TUTTI_DIR "/home/chaemin/src/tutti"
    CACHE PATH "Tutti source tree used by the Key Idea 3 GPU NVMe runtime")
set(FLOWCSD_TUTTI_INCLUDE_DIR "${FLOWCSD_TUTTI_DIR}/csrc/include"
    CACHE PATH "Tutti include directory holding uapi/tutti_snvme.h")
set(FLOWCSD_TUTTI_LIBNVM_DIR "${FLOWCSD_TUTTI_DIR}/build/csrc/device_manager/nvme/libnvm"
    CACHE PATH "Directory holding current-ABI libnvm.so for Key Idea 3")
find_library(FLOWCSD_TUTTI_NVM nvm PATHS "${FLOWCSD_TUTTI_LIBNVM_DIR}" NO_DEFAULT_PATH REQUIRED)
# Espresso v1222 (ESPRESSO_V1222_RUNTIME=1): the card runtime is compiled into Sirius from its own tree, all of its
# src/ directory, so a source added there needs no change here.
set(FLOWCSD_ESPRESSO_V1222_DIR "/home/chaemin/gpu-smartssd-olap/espresso/runtime_v1222"
    CACHE PATH "Espresso v1222 card runtime tree (include/, src/)")
set(FLOWCSD_ESPRESSO_V1222_INCLUDE_DIR "${FLOWCSD_ESPRESSO_V1222_DIR}/include"
    CACHE PATH "Espresso v1222 card runtime headers")
file(GLOB _espresso_v1222_sources CONFIGURE_DEPENDS "${FLOWCSD_ESPRESSO_V1222_DIR}/src/*.cu"
     "${FLOWCSD_ESPRESSO_V1222_DIR}/src/*.cpp")
if(NOT _espresso_v1222_sources)
  message(FATAL_ERROR "Espresso v1222 runtime: no sources in ${FLOWCSD_ESPRESSO_V1222_DIR}/src")
endif()
# gpu-driven-xrt reads the card image's UUID. libxrt_coreutil needs the same library, but executables that link Sirius
# statically must name it. Linked in cmake/sirius-targets.cmake.
find_library(FLOWCSD_UUID uuid PATHS "${cudf_DIR}/../.." NO_DEFAULT_PATH REQUIRED)
foreach(_required "${FLOWCSD_GPU_DRIVEN_XRT_DIR}/include/gpu_driven_xrt.h"
                  "${FLOWCSD_GPU_DRIVEN_XRT_DIR}/src/gpu_driven_xrt.cu"
                  "${FLOWCSD_GPU_DRIVEN_XRT_DIR}/src/xdma_c2h.cu"
                  "${FLOWCSD_TUTTI_INCLUDE_DIR}/uapi/tutti_snvme.h"
                  "${FLOWCSD_TUTTI_DIR}/csrc/data_paths/local_nvme/io/nvme_queue_group.cu"
                  "${FLOWCSD_TUTTI_DIR}/csrc/data_paths/local_nvme/io/device_target.cu"
                  "${FLOWCSD_TUTTI_DIR}/csrc/resolvers/local_file/resolver.h"
                  "${FLOWCSD_TUTTI_DIR}/csrc/device_manager/nvme/libnvm/include/nvm_ctrl.h"
                  "${FLOWCSD_ESPRESSO_V1222_INCLUDE_DIR}/espresso_v1222/sirius_scan_session.hpp")
  if(NOT EXISTS "${_required}")
    message(FATAL_ERROR "Key Idea 3 GPU runtime: ${_required} is missing")
  endif()
endforeach()
set(_flowcsd_gpu_sources
    csd_gpu_nvme.cu
    csd_gpu_runtime.cu
    espresso_v1222_bridge.cu
    espresso_scan_service.cpp
    ${_espresso_v1222_sources}
    "${FLOWCSD_GPU_DRIVEN_XRT_DIR}/src/gpu_driven_xrt.cu"
    "${FLOWCSD_GPU_DRIVEN_XRT_DIR}/src/xdma_c2h.cu"
    "${FLOWCSD_TUTTI_DIR}/csrc/data_paths/local_nvme/io/nvme_queue_group.cu"
    "${FLOWCSD_TUTTI_DIR}/csrc/data_paths/local_nvme/io/device_target.cu")
target_sources(sirius_objects PRIVATE ${_flowcsd_gpu_sources})
# --expt-relaxed-constexpr: the library's device code calls constexpr helpers of plain C++ headers that its HLS
# kernels share (gpu-driven-xrt Makefile, same flag).
set_source_files_properties(
  ${_flowcsd_gpu_sources} TARGET_DIRECTORY sirius_objects
  PROPERTIES INCLUDE_DIRECTORIES
             "${FLOWCSD_XRT_DIR}/include;${FLOWCSD_GPU_DRIVEN_XRT_DIR}/include;${FLOWCSD_TUTTI_DIR};${FLOWCSD_TUTTI_INCLUDE_DIR};${FLOWCSD_TUTTI_DIR}/csrc/device_manager/nvme/libnvm/include;${FLOWCSD_ESPRESSO_V1222_INCLUDE_DIR};${CUDAToolkit_INCLUDE_DIRS}"
             COMPILE_DEFINITIONS "TUTTI_USE_CUDA=1"
             COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>")
# The library calls the CUDA driver API (cuStreamBatchMemOp, cuStreamWaitValue32): sirius-targets.cmake links
# CUDA::cuda_driver.
