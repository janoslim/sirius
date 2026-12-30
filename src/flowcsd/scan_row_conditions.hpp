/**
 * Row conditions of one table scan, in the terms a scan device understands: column names, ranges
 * of stored integers and LIKE patterns.
 *
 * Purpose: plain data shared by scan_condition_translator (which fills it) and the Espresso bridge
 *          (which carries it to the card service), so neither has to know the other.
 * Meaning: all conditions of a scan are joined with AND, and a NULL passes none of them.
 */
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace sirius::flowcsd {

/// Hardware string byte-length limits in ScanPassBeat0 (scan_request_if.sv:263-264).
constexpr std::uint32_t TEXT_MAX_LEAST_BYTES = (1u << 20) - 1u;
constexpr std::uint32_t TEXT_MAX_MOST_BYTES  = (1u << 24) - 1u;

/// Rows whose stored integer lies in [low, high], both ends included; low > high selects nothing.
/// Stored integer: DATE = days since 1970-01-01, TIMESTAMP = microseconds, DECIMAL = unscaled
/// value.
struct number_range_condition {
  std::string column;
  std::int64_t low  = 0;
  std::int64_t high = 0;
};

/// Rows whose string matches any of the patterns; `negate` inverts that (NULL still does not pass).
/// `%` is any text, `_` is one byte, a backslash makes the next byte literal, and a pattern without
/// wildcards means equality. `fold_case` ignores the case of A-Z; all other bytes must be equal.
struct string_match_condition {
  std::string column;
  std::vector<std::string> like_patterns;
  bool negate                       = false;
  bool fold_case                    = false;
  std::uint32_t least_bytes         = 0u;
  std::optional<std::uint32_t> most_bytes{};

  bool operator==(string_match_condition const&) const = default;
};

struct scan_row_conditions {
  std::vector<number_range_condition> number_ranges;
  std::vector<string_match_condition> string_matches;
  std::vector<std::string> not_null_columns;
};

}  // namespace sirius::flowcsd
