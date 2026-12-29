/*
 * Copyright 2025, Sirius Contributors.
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

#include "op/sirius_physical_concat.hpp"

#include "data/data_batch_utils.hpp"
#include "flowcsd/espresso_v1222_bridge.hpp"
#include "flowcsd/flowcsd_stats.hpp"
#include "memory/managed_hash_join_memory.hpp"
#include "op/merge/gpu_merge_impl.hpp"
#include "op/sirius_physical_hash_join.hpp"
#include "pipeline/sirius_pipeline.hpp"
#include "telemetry/nvtx.hpp"

#include <rmm/resource_ref.hpp>

namespace sirius {
namespace op {

namespace {

/// Device bytes charged to a managed build's fold task without history: the fold's output goes to
/// managed memory, and cudf::concatenate's device views and offsets of the inputs' columns stay far
/// below this.
constexpr std::size_t MANAGED_BUILD_FOLD_DEVICE_BYTES = 1ULL << 20;  // 1 MiB

}  // namespace

sirius_physical_concat::sirius_physical_concat(duckdb::vector<sirius::logical_type> types,
                                               std::size_t estimated_cardinality,
                                               sirius_physical_operator* downstream_join,
                                               bool is_build,
                                               uint64_t concat_batch_bytes)
  : sirius_physical_partition_consumer_operator(
      SiriusPhysicalOperatorType::CONCAT, std::move(types), estimated_cardinality)
{
  _is_build           = is_build;
  _concat_batch_bytes = concat_batch_bytes;
  // `downstream_join` (the HJ/NLJ this CONCAT feeds — not the tree parent) picks
  // `_concat_all` and is stashed for the legacy converter's destination lookup.
  _downstream_join = downstream_join;
  if (downstream_join->type == SiriusPhysicalOperatorType::HASH_JOIN) {
    auto hash_join = dynamic_cast<sirius_physical_hash_join*>(downstream_join);
    if (hash_join->join_type == duckdb::JoinType::LEFT ||
        hash_join->join_type == duckdb::JoinType::ANTI ||
        hash_join->join_type == duckdb::JoinType::SEMI) {
      // if the join type is left or anti, then we need to concat all the batches into one batch for
      // the build side
      _concat_all = is_build;
    } else if (hash_join->is_right_family()) {
      // if the join type is right or right anti, then we need to concat all the batches into one
      // batch for the probe side
      _concat_all = !is_build;
    } else if (hash_join->join_type == duckdb::JoinType::INNER ||
               hash_join->join_type == duckdb::JoinType::MARK) {
      _concat_all = false;
    } else if (hash_join->join_type == duckdb::JoinType::OUTER) {
      _concat_all = true;
    } else {
      throw std::runtime_error("sirius_physical_concat: unsupported join type: " +
                               duckdb::JoinTypeToString(hash_join->join_type));
    }
  } else if (downstream_join->type == SiriusPhysicalOperatorType::NESTED_LOOP_JOIN) {
    _concat_all = false;
  } else {
    throw std::runtime_error("sirius_physical_concat: downstream_join is not a hash/nlj: " +
                             SiriusPhysicalOperatorToString(downstream_join->type));
  }
}

std::optional<std::vector<uint64_t>> sirius_physical_concat::plan_pull_for_partition(
  ::cucascade::shared_data_repository& repo,
  std::size_t partition_idx,
  bool pipeline_finished) const
{
  auto batch_ids = repo.get_batch_ids(partition_idx);
  if (batch_ids.empty()) { return std::nullopt; }

  if (_concat_all) {
    // A concat-all group is the whole partition, so it can only form once the source is done.
    if (!pipeline_finished) { return std::nullopt; }
    return batch_ids;
  }

  if (repo.num_partitions() == 1 && passthrough_probe_microbatch()) {
    return std::vector<uint64_t>{batch_ids.front()};
  }

  std::vector<uint64_t> group;
  std::size_t total_batch_size = 0;
  for (auto const batch_id : batch_ids) {
    auto batch_idle = repo.get_data_batch_by_id(batch_id, partition_idx);
    auto batch_ro   = batch_idle->to_read_only();
    total_batch_size += batch_ro.get_data()->get_size_in_bytes();
    if (total_batch_size > _concat_batch_bytes) {
      // The accumulated group is complete; the overflowing batch seeds the next group.
      if (!group.empty()) { return group; }
      // The first batch alone exceeds the threshold. Release it as a single-batch group unless
      // it is the only batch and more data may still arrive.
      if (pipeline_finished || batch_ids.size() > 1) { return std::vector<uint64_t>{batch_id}; }
      return std::nullopt;
    }
    group.push_back(batch_id);
  }

  // The whole partition fits under the threshold: keep accumulating until the source is done.
  if (!pipeline_finished) { return std::nullopt; }
  return group;
}

std::optional<task_creation_hint> sirius_physical_concat::get_next_task_hint()
{
  std::lock_guard<std::mutex> lg(lock);

  if (ports.size() != 1) {
    throw std::runtime_error("sirius_physical_concat: there should be only one port");
  }

  auto const port_ptr          = ports.begin()->second;
  bool const pipeline_finished = is_source_pipeline_finished();

  // If the source pipeline is done, we're ready to process whatever data remains
  if (pipeline_finished) {
    if (port_ptr->repo->total_size() > 0) {
      return task_creation_hint{TaskCreationHint::READY, this};
    }
    return std::nullopt;
  }

  if (_concat_all) {
    // if we need to concat all then we need to wait for the pipeline to be finished
    return task_creation_hint{TaskCreationHint::WAITING_FOR_INPUT_DATA,
                              &(port_ptr->src_pipeline->get_operators()[0].get())};
  }

  // Source pipeline still running — fire early only if some partition already holds a group
  // that get_next_task_input_data would release.
  for (std::size_t i = 0; i < port_ptr->repo->num_partitions(); i++) {
    if (plan_pull_for_partition(*port_ptr->repo, i, /*pipeline_finished=*/false)) {
      return task_creation_hint{TaskCreationHint::READY, this};
    }
  }

  // Not enough data yet — wait for more from the source pipeline
  return task_creation_hint{TaskCreationHint::WAITING_FOR_INPUT_DATA,
                            &(port_ptr->src_pipeline->get_operators()[0].get())};
}

std::unique_ptr<operator_data> sirius_physical_concat::get_next_task_input_data()
{
  std::lock_guard<std::mutex> lg(lock);

  // assert that there is only one port
  if (ports.size() != 1) {
    throw std::runtime_error("sirius_physical_concat: there should be only one port");
  }

  auto const port_ptr          = ports.begin()->second;
  bool const pipeline_finished = is_source_pipeline_finished();

  // Pull from the first partition where the group-forming policy releases a group.
  for (std::size_t i = 0; i < port_ptr->repo->num_partitions(); i++) {
    auto plan = plan_pull_for_partition(*port_ptr->repo, i, pipeline_finished);
    if (!plan) { continue; }
    std::vector<std::shared_ptr<::cucascade::data_batch>> input_batch;
    input_batch.reserve(plan->size());
    for (auto const batch_id : *plan) {
      input_batch.push_back(port_ptr->repo->pop_data_batch_by_id(batch_id, i));
    }
    // Run on the partition's GPU so the join above finds its input already there.
    auto const placement = this->placement();
    return std::make_unique<partitioned_operator_data>(std::move(input_batch), i, *placement);
  }
  return nullptr;
}

std::unique_ptr<operator_data> sirius_physical_concat::execute(const operator_data& input_data,
                                                               ::cuda::stream_ref stream)
{
  nvtx_scoped_range nvtx_range{"sirius_physical_concat::execute"};
  auto partitioned_input_data = dynamic_cast<const partitioned_operator_data*>(&input_data);
  if (partitioned_input_data == nullptr) {
    throw std::runtime_error(
      "sirius_physical_concat: input_data is not a partitioned_operator_data");
  }
  const auto& input_batches = partitioned_input_data->get_read_only_batches();
  // CONCAT coalesces one partition at a time, so its input is always indexed; unindexed data
  // would silently collapse every partition into slot 0.
  auto const partition_idx_opt = partitioned_input_data->get_partition_idx();
  if (!partition_idx_opt.has_value()) {
    throw std::runtime_error("sirius_physical_concat: input_data carries no partition index");
  }
  auto partition_idx   = *partition_idx_opt;
  auto const placement = this->placement();
  if (input_batches.empty()) {
    return std::make_unique<partitioned_operator_data>(
      std::vector<std::shared_ptr<cucascade::data_batch>>{}, partition_idx, *placement);
  }

  cucascade::memory::memory_space* space = input_batches[0].get_memory_space();
  if (space == nullptr) { throw std::runtime_error("sirius_physical_concat: space is nullptr"); }

  std::vector<std::shared_ptr<cucascade::data_batch>> output_batches;
  output_batches.reserve(1);
  if (builds_managed_hash_state()) {
    // Setting (라): the folded build table of a managed join is always in managed memory, so none
    // of the join's hash-table state is in the GPU memory space.
    output_batches.push_back(
      fold_build_into_managed_memory(input_batches, *partitioned_input_data, *space, stream));
  } else if (input_batches.size() == 1) {
    // Forward the owned input batch (idle at park); no read lock carried.
    output_batches.push_back(partitioned_input_data->get_data_batches()[0]);
  } else {
    auto merged_batch = gpu_merge_impl::concat(input_batches, stream, *space, batch_telemetry());
    output_batches.push_back(std::move(merged_batch));
  }
  return std::make_unique<partitioned_operator_data>(output_batches, partition_idx, *placement);
}

void sirius_physical_concat::sink(const operator_data& output_data, ::cuda::stream_ref stream)
{
  nvtx_scoped_range nvtx_range{"sirius_physical_concat::sink"};
  auto partitioned_output_data = dynamic_cast<const partitioned_operator_data*>(&output_data);
  auto const partition_idx_opt = partitioned_output_data->get_partition_idx();
  if (!partition_idx_opt.has_value()) {
    throw std::runtime_error("sirius_physical_concat: output_data carries no partition index");
  }
  auto partition_idx = *partition_idx_opt;
  for (auto& batch : partitioned_output_data->get_data_batches()) {
    for (auto& next_port_info : next_port_after_sink) {
      auto partition_consumer_op =
        dynamic_cast<sirius_physical_partition_consumer_operator*>(next_port_info.next_operator);
      if (partition_consumer_op) {
        partition_consumer_op->push_data_batch_partitioned(
          next_port_info.next_operator_port_name, batch, partition_idx);
      } else {
        throw std::runtime_error(
          "sirius_physical_concat::sink(): Next operator is not a partition consumer operator: " +
          SiriusPhysicalOperatorToString(next_port_info.next_operator->type));
      }
    }
  }
}

std::string sirius_physical_concat::get_name() const { return "CONCAT"; }

bool sirius_physical_concat::is_source() const { return true; }

bool sirius_physical_concat::is_sink() const { return true; }

bool sirius_physical_concat::is_build_concat() const { return _is_build; }
MemoryBarrierType sirius_physical_concat::input_barrier_for(
  sirius_physical_operator const& producer) const
{
  using T = SiriusPhysicalOperatorType;
  if (producer.type == T::PARTITION || producer.type == T::UNGROUPED_AGGREGATE ||
      producer.type == T::TOP_N || producer.type == T::SORT_PARTITION) {
    return MemoryBarrierType::PARTIAL;
  }
  return sirius_physical_operator::input_barrier_for(producer);
}

void sirius_physical_concat::set_concat_all(bool concat_all)
{
  std::lock_guard<std::mutex> lg(lock);
  _concat_all = concat_all;
}

std::size_t sirius_physical_concat::no_history_peak_memory_estimate(
  const op::input_stats& stats) const
{
  // A managed build's fold allocates its output in managed memory; the GPU memory space holds only
  // cudf::concatenate's column views and offsets. A positive estimate keeps the task from falling
  // back to twice its input bytes (gpu_pipeline_task::get_estimated_reservation_size_info).
  if (builds_managed_hash_state()) { return MANAGED_BUILD_FOLD_DEVICE_BYTES; }
  if (stats.num_batches <= 1) { return 0; }
  return stats.bytes;
}

bool sirius_physical_concat::builds_managed_hash_state() const
{
  auto const* join = dynamic_cast<sirius_physical_hash_join const*>(_downstream_join);
  return _is_build && join != nullptr && join->keeps_hash_state_in_managed_memory();
}

bool sirius_physical_concat::passthrough_probe_microbatch() const noexcept
{
  if (_is_build || _concat_all || !flowcsd::espresso_v1222_enabled()) {
    return false;
  }
  return dynamic_cast<sirius_physical_hash_join const*>(_downstream_join) != nullptr;
}

std::shared_ptr<cucascade::data_batch> sirius_physical_concat::fold_build_into_managed_memory(
  std::vector<cucascade::read_only_data_batch> const& batches,
  partitioned_operator_data const& input,
  cucascade::memory::memory_space& space,
  ::cuda::stream_ref stream) const
{
  auto* pool = memory::managed_hash_state();
  if (batches.size() > 1) {
    return gpu_merge_impl::concat(batches,
                                  stream,
                                  space,
                                  batch_telemetry(),
                                  pool->resource_ref(memory::managed_memory_kind::placement));
  }
  // A lone batch already in managed memory is the PARTITION's host-resident copy; with
  // host_resident placement that is where the folded build table belongs, so it is forwarded as is.
  if (memory::is_managed_hash_state(batches[0].get_data()) &&
      pool->placement() == managed_hash_join_placement::host_resident) {
    return input.get_data_batches()[0];
  }
  // Otherwise the lone batch is copied once into the placement memory: from device memory (a build
  // small enough to stay there on arrival) or, under migrate_on_access, from the PARTITION's
  // host-resident copy.
  auto managed = memory::copy_to_managed_hash_state(
    get_cudf_table_view(batches[0]), memory::managed_memory_kind::placement, stream);
  auto const bytes   = managed->alloc_size();
  auto managed_batch = make_data_batch(std::move(managed), space, stream, batch_telemetry());
  flowcsd::add_bytes(flowcsd::byte_counter::managed_build_copy, bytes);
  return managed_batch;
}

}  // namespace op
}  // namespace sirius
