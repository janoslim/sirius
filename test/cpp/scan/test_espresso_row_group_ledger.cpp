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

TEST_CASE("Espresso row-group ledger: two-stage submission sends starter batch then all remaining once",
          "[scan][espresso_v1222]")
{
  espresso_row_group_ledger ledger;

  // Stage 1: before any submission, first worker gets INITIAL_BATCH (~32 files).
  CHECK(ledger.next_submission_mode(false, true, false) == submission_mode::INITIAL_BATCH);
  CHECK(ledger.next_submission_mode(true, false, false) == submission_mode::NONE);

  ledger.record_submitted({{"d0/starter.parquet", std::vector<std::uint32_t>(32, 0)}}, {32});
  CHECK(ledger.submissions_count() == 1);

  // During the starter worker's own turn (`starter_batch_submitted_this_turn == true`), while any
  // starter row groups remain on the cards, it skips the 2nd submission so it returns its first
  // batch immediately without holding the lock for 800+ file footers.
  CHECK(ledger.next_submission_mode(true, true, true) == submission_mode::NONE);

  // Stage 2: as soon as the next worker enters (`starter_batch_submitted_this_turn == false`), it
  // submits ALL_REMAINING files in one batched open — without waiting for cards to drain low!
  CHECK(ledger.next_submission_mode(true, true, false) == submission_mode::ALL_REMAINING);
  CHECK(ledger.next_submission_mode(false, true, false) == submission_mode::ALL_REMAINING);

  // Also, if a selective scan's first worker drains all 32 starter row groups by itself before
  // filling a batch, it immediately transitions to ALL_REMAINING on its next iteration.
  split_share_state starter_share{.is_submitted = true, .row_groups_to_take = 32};
  std::vector<std::size_t> all_starter(32);
  for (std::size_t i = 0; i < all_starter.size(); ++i) {
    all_starter[i] = i;
  }
  ledger.finish(starter_share, all_starter);
  CHECK(ledger.row_groups_left() == 0);
  CHECK(ledger.next_submission_mode(true, true, true) == submission_mode::ALL_REMAINING);

  // After the 2nd submission opens all remaining files (`has_unsubmitted_splits == false`), no
  // further submissions ever occur (total submissions == 2).
  ledger.record_submitted({{"d1/rest.parquet", std::vector<std::uint32_t>(200, 0)}}, {200});
  CHECK(ledger.submissions_count() == 2);
  CHECK(ledger.next_submission_mode(true, false, false) == submission_mode::NONE);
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

TEST_CASE("Espresso row-group ledger: handed-on row groups are all taken and no task gets a pile",
          "[scan][espresso_v1222]")
{
  constexpr std::size_t MAX_HANDED_ON_PER_WAITING_TASK = 2;

  SECTION("100 row groups in 10 splits: every task takes at most its share plus the bound")
  {
    constexpr std::size_t SPLITS            = 10;
    constexpr std::size_t ROW_GROUPS_OF_ONE = 10;
    constexpr std::size_t ROW_GROUPS_A_TAKE = 2;  // what the cards return at once
    espresso_row_group_ledger ledger;
    std::vector<split_share_state> splits(
      SPLITS, {.is_submitted = true, .row_groups_to_take = ROW_GROUPS_OF_ONE});
    std::vector<ledger_file_slice> files;
    std::vector<std::uint32_t> counts;
    for (std::size_t s = 0; s < SPLITS; ++s) {
      std::vector<std::uint32_t> row_groups(ROW_GROUPS_OF_ONE);
      for (std::uint32_t r = 0; r < ROW_GROUPS_OF_ONE; ++r) {
        row_groups[r] = r;
      }
      files.push_back({"d" + std::to_string(s % 8) + "/f" + std::to_string(s) + ".parquet", row_groups});
      counts.push_back(ROW_GROUPS_OF_ONE);
    }
    ledger.record_submitted(files, counts);
    REQUIRE(ledger.row_groups_left() == SPLITS * ROW_GROUPS_OF_ONE);

    // Each task as espresso_split_reader::take_share runs it: claim, take once, hand on what the
    // bound allows, then take what is left of its share.
    std::size_t next_row_group = 0;
    auto const take_once       = [&](split_share_state& share) {
      std::size_t const count = std::min(ROW_GROUPS_A_TAKE, share.row_groups_to_take);
      std::vector<std::size_t> taken(count);
      for (auto& index : taken) {
        index = next_row_group++;
      }
      ledger.finish(share, taken);
      return count;
    };
    std::size_t most_taken_by_one = 0;
    for (std::size_t s = 0; s < SPLITS; ++s) {
      std::size_t const waiting = SPLITS - 1 - s;
      ledger.claim_deferred(splits[s], waiting);
      std::size_t taken = take_once(splits[s]);
      ledger.defer_remaining_share(splits[s], waiting, MAX_HANDED_ON_PER_WAITING_TASK);
      CHECK(ledger.deferred_row_groups() <= waiting * MAX_HANDED_ON_PER_WAITING_TASK);
      while (splits[s].row_groups_to_take > 0) {
        taken += take_once(splits[s]);
      }
      most_taken_by_one = std::max(most_taken_by_one, taken);
    }

    CHECK(next_row_group == SPLITS * ROW_GROUPS_OF_ONE);  // none lost, none twice
    CHECK(ledger.row_groups_left() == 0);
    CHECK(ledger.deferred_row_groups() == 0);
    CHECK(ledger.row_groups_taken_early() == 0);
    // Without the bound the last task took 82 of the 100.
    CHECK(most_taken_by_one <= ROW_GROUPS_OF_ONE + MAX_HANDED_ON_PER_WAITING_TASK);
  }

  SECTION("a task that handed row groups on and runs again reads only its own ones again")
  {
    espresso_row_group_ledger ledger;
    std::vector<split_share_state> splits(3, {.is_submitted = true, .row_groups_to_take = 4});
    ledger.record_submitted(
      {{"d0/a.parquet", {0, 1, 2, 3}}, {"d1/b.parquet", {0, 1, 2, 3}}, {"d2/c.parquet", {0, 1, 2, 3}}},
      {4, 4, 4});

    // Task 0 takes 2 row groups and hands its other 2 on to tasks 1 and 2.
    ledger.claim_deferred(splits[0], 2);
    ledger.finish(splits[0], {0, 1});
    ledger.defer_remaining_share(splits[0], 2, MAX_HANDED_ON_PER_WAITING_TASK);
    CHECK(splits[0].row_groups_to_take == 0);
    CHECK(splits[0].taken.size() == 2);
    CHECK(ledger.deferred_row_groups() == 2);

    ledger.claim_deferred(splits[1], 1);
    CHECK(splits[1].row_groups_to_take == 5);
    ledger.finish(splits[1], {2, 3, 4, 5, 6});

    ledger.claim_deferred(splits[2], 0);
    CHECK(splits[2].row_groups_to_take == 5);
    ledger.finish(splits[2], {7, 8, 9, 10, 11});
    CHECK(ledger.row_groups_left() == 0);
    ledger.close_flow();

    // Task 0 fails after the scan and runs again: only its 2 row groups are read once more.
    ledger.record_submitted(splits[0].taken, {1, 1});
    ledger.reclaim_failed_attempt(splits[0], {1, 1});
    CHECK(splits[0].row_groups_to_take == 2);
    ledger.claim_deferred(splits[0], 0);
    ledger.finish(splits[0], {0, 1});
    CHECK(ledger.row_groups_left() == 0);
    CHECK(ledger.deferred_row_groups() == 0);
    CHECK(ledger.row_groups_taken_early() == 0);
  }

  SECTION("the last task claims what was handed on, however it entered")
  {
    espresso_row_group_ledger ledger;
    split_share_state first{.is_submitted = true, .row_groups_to_take = 4};
    split_share_state last{.is_submitted = true, .row_groups_to_take = 4};
    ledger.record_submitted({{"d0/a.parquet", {0, 1, 2, 3}}, {"d1/b.parquet", {0, 1, 2, 3}}}, {4, 4});

    ledger.claim_deferred(first, 1);
    ledger.finish(first, {0, 1});
    ledger.defer_remaining_share(first, 1, MAX_HANDED_ON_PER_WAITING_TASK);
    CHECK(ledger.deferred_row_groups() == 2);

    // The reader claims for every task, also for one that does not submit all splits itself.
    ledger.claim_deferred(last, 0);
    CHECK(last.row_groups_to_take == 6);
    ledger.finish(last, {2, 3, 4, 5, 6, 7});
    CHECK(ledger.row_groups_left() == 0);
    CHECK(ledger.deferred_row_groups() == 0);
  }
}
