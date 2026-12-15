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

#pragma once

// Espresso on Sirius's Parquet scans: the switch, the install-time checks and the install.
//
// With SIRIUS_ESPRESSO=1 (also on/true), prepare_scan_source hands every new Parquet ingestible
// to install_decoder. A scan that Espresso can read (plain Parquet files on the SmartSSD mounts,
// file columns only, a schema that matches Sirius's column for column) gets the Espresso decoder
// (espresso_decoder.hpp) in place of the cuDF reader, and its splits stop asking the scan
// manager's read-ahead for column bytes the cards read themselves. Every other scan keeps the cuDF
// reader, with its reason on stderr. Unset, empty, 0, off or false leave Sirius exactly as
// official Sirius: nothing is parsed, installed or printed. Any other value throws.
//
// Environment read here: SIRIUS_ESPRESSO, SIRIUS_ESPRESSO_UNPACK_THREADS (threads that unpack one
// split's row groups, 1..64, default 4) and, at extension load, ESPRESSO_SLICE_EAGER_INIT. The
// Espresso runtime reads its own ESPRESSO_SLICE_* variables (image, polling mode, telemetry).

#include <string>
#include <string_view>

namespace sirius::op::scan {
class parquet_gpu_ingestible;
}

namespace sirius::op::scan::espresso_scan {

/// SIRIUS_ESPRESSO: true for 1/on/true, false when unset, empty or 0/off/false; throws otherwise.
[[nodiscard]] bool enabled();

/// Whether @p path lies under the SmartSSD mounts Espresso reads (`/mnt/dpu-olap/lake8/d`). The
/// path is compared as written, as the DuckDB extension does: a symlink elsewhere does not count.
[[nodiscard]] bool on_smartssd_mount(std::string_view path);

/**
 * @brief Install the Espresso decoder on a new Parquet scan when Espresso is enabled and can read it.
 *
 * @return Empty when the decoder was installed; otherwise why the scan keeps the cuDF reader
 *         ("SIRIUS_ESPRESSO is off" when disabled, which also leaves stderr untouched). Footer and
 *         filter errors throw: they are Espresso failures, not reasons to keep the cuDF reader.
 */
std::string install_decoder(parquet_gpu_ingestible& ingestible);

/// At extension load: open the SmartSSD cards now when Espresso and ESPRESSO_SLICE_EAGER_INIT are
/// on, so card start-up stays outside query timers (as the DuckDB extension does).
void on_extension_load();

}  // namespace sirius::op::scan::espresso_scan
