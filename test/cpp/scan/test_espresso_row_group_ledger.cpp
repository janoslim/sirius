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

/**
 * Unit tests for espresso_row_group_ledger (pure CPU, no GPU or files).
 *
 * Purpose: verify split share accounting, early borrowing across splits, out-of-memory task retry
 *          resubmission, and error guards on duplicate or out-of-range completions.
 */

#include <catch.hpp>
#include <op/scan/espresso_row_group_ledger.hpp>

#include <stdexcept>
#include <vector>

namespace {

using namespace sirius::op::scan;

}  // namespace

TEST_CASE("Espresso row-group ledger: early borrowing preserves total due invariant across splits",
          "[scan][espresso_v1222]")
{
  espresso_row_group_ledger ledger;
  split_share_state split_a{.is_submitted = true, .row_groups_to_take = 2};
  split_share_state split_b{.is_submitted = true, .row_groups_to_take = 3};

  ledger.record_submitted({{"d0/a.parquet", {0, 1}}, {"d1/b.parquet", {0, 1, 2}}}, {2, 3});
  CHECK(ledger.row_groups_left() == 5);

  // Task A takes 4 row groups (its 2 + 2 borrowed early) to fill a batch.
  ledger.deduct_early_taken(split_a);
  ledger.finish(split_a, {0, 1, 2, 3});
  CHECK(split_a.row_groups_to_take == 0);
  CHECK(ledger.row_groups_taken_early() == 2);
  CHECK(ledger.row_groups_left() == 1);

  // Task B sees 2 of its 3 row groups already taken early, so only 1 remains due.
  ledger.deduct_early_taken(split_b);
  CHECK(split_b.row_groups_to_take == 1);
  CHECK(ledger.row_groups_taken_early() == 0);

  ledger.finish(split_b, {4});
  CHECK(split_b.row_groups_to_take == 0);
  CHECK(ledger.row_groups_left() == 0);
}

TEST_CASE("Espresso row-group ledger: failed task retry reclaims taken row groups cleanly",
          "[scan][espresso_v1222]")
{
  espresso_row_group_ledger ledger;
  split_share_state split_a{.is_submitted = true, .row_groups_to_take = 2};
  split_share_state split_b{.is_submitted = true, .row_groups_to_take = 2};

  ledger.record_submitted({{"d0/a.parquet", {0, 1}}, {"d1/b.parquet", {0, 1}}}, {2, 2});

  // Task A takes 3 row groups (borrowing 1 early), then fails with OOM.
  ledger.finish(split_a, {0, 1, 2});
  CHECK(split_a.taken.size() == 3);
  CHECK(ledger.row_groups_left() == 1);
  CHECK(ledger.row_groups_taken_early() == 1);

  // Task B runs meanwhile and consumes the 1 borrowed share + finishes row group 3.
  ledger.deduct_early_taken(split_b);
  CHECK(split_b.row_groups_to_take == 1);
  ledger.finish(split_b, {3});
  CHECK(ledger.row_groups_left() == 0);

  // Task A retries: re-submits its 3 lost row groups to the cards and reclaims its share.
  ledger.record_submitted(split_a.taken, {1, 1, 1});
  ledger.reclaim_failed_attempt(split_a, {1, 1, 1});
  CHECK(split_a.taken.empty());
  CHECK(split_a.row_groups_to_take == 3);
  CHECK(ledger.row_groups_left() == 3);

  ledger.finish(split_a, {4, 5, 6});
  CHECK(split_a.row_groups_to_take == 0);
  CHECK(ledger.row_groups_left() == 0);
}

TEST_CASE("Espresso row-group ledger: rejects duplicate, empty, or mismatched completions",
          "[scan][espresso_v1222]")
{
  espresso_row_group_ledger ledger;
  split_share_state share{.is_submitted = true, .row_groups_to_take = 2};
  ledger.record_submitted({{"d0/a.parquet", {0, 1}}}, {2});

  CHECK_THROWS_AS(ledger.finish(share, {}), std::runtime_error);
  CHECK_THROWS_AS(ledger.finish(share, {0, 1, 2}), std::runtime_error);

  ledger.finish(share, {0});
  CHECK_THROWS_AS(ledger.finish(share, {0}), std::runtime_error);

  // Re-submission that the cards refuse to read must throw.
  CHECK_THROWS_AS(ledger.reclaim_failed_attempt(share, {0}), std::runtime_error);

  ledger.reset();
  CHECK(ledger.row_groups_left() == 0);
  CHECK(ledger.row_groups_taken_early() == 0);
}

TEST_CASE("Espresso row-group ledger: progressive submission feeds cards without over-queuing",
          "[scan][espresso_v1222]")
{
  constexpr std::size_t LOW_WATERMARK = 64;
  espresso_row_group_ledger ledger;

  // Nothing queued yet and unsubmitted splits wait -> must submit.
  CHECK(ledger.should_submit_more(false, true, LOW_WATERMARK));
  CHECK_FALSE(ledger.should_submit_more(true, false, LOW_WATERMARK));

  // Once >= LOW_WATERMARK row groups are queued and the current task's split is already submitted,
  // tasks skip submission and drain BAR1 slots immediately via take().
  ledger.record_submitted({{"d0/a.parquet", std::vector<std::uint32_t>(80, 0)}}, {80});
  CHECK_FALSE(ledger.should_submit_more(true, true, LOW_WATERMARK));
  // If the current task's own split is not submitted yet, it must still be submitted.
  CHECK(ledger.should_submit_more(false, true, LOW_WATERMARK));

  // After draining below the watermark (80 - 20 = 60 < 64), the next turn tops the cards back up.
  split_share_state share{.is_submitted = true, .row_groups_to_take = 80};
  std::vector<std::size_t> twenty_finished(20);
  for (std::size_t i = 0; i < twenty_finished.size(); ++i) {
    twenty_finished[i] = i;
  }
  ledger.finish(share, twenty_finished);
  CHECK(ledger.row_groups_left() == 60);
  CHECK(ledger.should_submit_more(true, true, LOW_WATERMARK));
}

TEST_CASE("Espresso row-group ledger: close_flow preserves early-borrowed count for late splits and OOM retry",
          "[scan][espresso_v1222]")
{
  SECTION("Scenario 1: task A drains the flow early, close_flow runs, then task B and late split C run")
  {
    espresso_row_group_ledger ledger;
    split_share_state split_a{.is_submitted = true, .row_groups_to_take = 2};
    split_share_state split_b{.is_submitted = true, .row_groups_to_take = 2};
    split_share_state split_c{.is_submitted = false, .row_groups_to_take = 0};

    ledger.record_submitted({{"d0/a.parquet", {0, 1}}, {"d1/b.parquet", {0, 1}}}, {2, 2});
    // Task A takes all 4 row groups (borrowing 2 from split B), reaching row_groups_left() == 0.
    ledger.deduct_early_taken(split_a);
    ledger.finish(split_a, {0, 1, 2, 3});
    CHECK(ledger.row_groups_left() == 0);
    ledger.close_flow();

    // Task B arrives after close_flow(): its 2 borrowed row groups must still be deducted to 0.
    ledger.deduct_early_taken(split_b);
    CHECK(split_b.row_groups_to_take == 0);
    CHECK(ledger.row_groups_taken_early() == 0);

    // Late split C arrives afterwards in a new flow and completes its 2 row groups cleanly.
    ledger.record_submitted({{"d2/c.parquet", {0, 1}}}, {2});
    split_c.is_submitted       = true;
    split_c.row_groups_to_take = 2;
    ledger.deduct_early_taken(split_c);
    CHECK(split_c.row_groups_to_take == 2);
    ledger.finish(split_c, {0, 1});
    CHECK(ledger.row_groups_left() == 0);
  }

  SECTION("Scenario 2: task A drains the flow and closes it, then hits OOM in post-scan concat and retries")
  {
    espresso_row_group_ledger ledger;
    split_share_state split_a{.is_submitted = true, .row_groups_to_take = 2};
    split_share_state split_b{.is_submitted = true, .row_groups_to_take = 2};

    ledger.record_submitted({{"d0/a.parquet", {0, 1}}, {"d1/b.parquet", {0, 1}}}, {2, 2});
    ledger.deduct_early_taken(split_a);
    ledger.finish(split_a, {0, 1, 2, 3});
    ledger.close_flow();

    // Task A fails with OOM during post-take concatenation; meanwhile task B runs its turn.
    // Because task A took all 4 row groups, task B must see 0 due (not 2 missing row groups!).
    ledger.deduct_early_taken(split_b);
    CHECK(split_b.row_groups_to_take == 0);

    // Task A now retries (`submit_again`), re-submitting all 4 lost row groups into a fresh flow.
    ledger.record_submitted(split_a.taken, {1, 1, 1, 1});
    ledger.reclaim_failed_attempt(split_a, {1, 1, 1, 1});
    CHECK(split_a.row_groups_to_take == 4);
    CHECK(ledger.row_groups_left() == 4);

    ledger.deduct_early_taken(split_a);
    ledger.finish(split_a, {0, 1, 2, 3});
    CHECK(split_a.row_groups_to_take == 0);
    CHECK(ledger.row_groups_left() == 0);
    CHECK(ledger.row_groups_taken_early() == 0);
  }
}
