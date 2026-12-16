/*
 * Copyright 2026, Sirius Contributors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*
 * Card check mode of the Espresso scan: GPU direct landing check (cpu-smartssd-olap v59d-sirius-runtime step (c),
 * user decision 2026-12-17 "(가) Sirius+Espresso 실행 파일 안 확인 모드").
 *
 * Purpose:
 *   With SIRIUS_ESPRESSO_GPU_LANDING_CHECK=<new directory> set, the first Espresso scan, before any card opens, borrows
 *   one GPU receive buffer per listed card from Sirius's memory resource, lends it to the host runtime
 *   (`set_gpu_receive_buffer`), and installs the runtime's landing check (`set_gpu_landing_check`). From then on the
 *   runtime lands every host-landed wave of those cards a second time, by the same XDMA placements, straight into the
 *   GPU buffer; the check copies the GPU bytes back and compares them with the host copy, byte for byte. Queries run
 *   and answer as usual (the host copy is what the scan uses).
 *   The buffers are never given back: the runtime closes the cards' leases (and the guard releases the GPU mapping)
 *   at process exit, after which the process's GPU context goes; returning them to the memory resource earlier could
 *   hand mapped memory to another allocation.
 *
 * Inputs (environment, all required together, explicit failure on anything else):
 *   SIRIUS_ESPRESSO_GPU_LANDING_CHECK  absolute path of a directory that does not exist yet (created here)
 *   SIRIUS_ESPRESSO_GPU_LANDING_CARDS  comma-separated card indexes 0..7 (e.g. "0")
 *   SIRIUS_ESPRESSO_GPU_LANDING_BYTES  bytes of each card's buffer, whole 64 KiB GPU pages
 * Outputs (in that directory):
 *   buffers.txt        card, device address, bytes, GPU PCI address of each lent buffer
 *   landing-check.csv  one line per checked wave: card, wave_seq, bytes, placements, mismatched_bytes,
 *                      first_mismatch_offset (-1 when equal), written and flushed before the wave is used
 */

#pragma once

#include <cuda/stream_ref>
#include <rmm/resource_ref.hpp>

namespace sirius::op::scan::espresso_scan {

/// Set up the card check mode once per process when SIRIUS_ESPRESSO_GPU_LANDING_CHECK is set (no-op otherwise). Call
/// before the first scan session: it throws when a card is already open or an input is invalid.
void prepare_gpu_landing_check(::cuda::stream_ref stream, rmm::device_async_resource_ref mr);

}  // namespace sirius::op::scan::espresso_scan
