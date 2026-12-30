/**
 * Implementation of translate_scan_filter: one small function per condition shape and type family.
 *
 * Number bounds reuse op::exact_stored_range, which already handles strict bounds, decimal scales,
 * date casts and 64-bit overflow for the native scan.
 */
#include "flowcsd/scan_condition_translator.hpp"

#include "op/scan/scan_filter_analysis.hpp"

#include <duckdb/common/types/value.hpp>
#include <duckdb/planner/expression/bound_between_expression.hpp>
#include <duckdb/planner/expression/bound_comparison_expression.hpp>
#include <duckdb/planner/expression/bound_conjunction_expression.hpp>
#include <duckdb/planner/expression/bound_constant_expression.hpp>
#include <duckdb/planner/expression/bound_function_expression.hpp>
#include <duckdb/planner/expression/bound_operator_expression.hpp>
#include <duckdb/planner/expression/bound_reference_expression.hpp>
#include <duckdb/planner/filter/expression_filter.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <string_view>
#include <utility>

namespace sirius::flowcsd {

namespace {

using duckdb::BoundComparisonExpression;
using duckdb::BoundFunctionExpression;
using duckdb::Expression;
using duckdb::ExpressionClass;
using duckdb::ExpressionType;

/// More spellings than this would leave little of the device's pattern memory for anything else.
constexpr std::size_t MAX_ILIKE_SPELLINGS = 16;

bool is_column(Expression const& expression)
{
  return expression.GetExpressionClass() == ExpressionClass::BOUND_REF;
}

using expression_list = duckdb::vector<duckdb::unique_ptr<Expression>>;

/// The parts of the AND or OR @p type, or null when @p expression is something else.
expression_list const* parts_of(Expression const& expression, ExpressionType type)
{
  if (expression.GetExpressionClass() != ExpressionClass::BOUND_CONJUNCTION ||
      expression.GetExpressionType() != type) {
    return nullptr;
  }
  return &expression.Cast<duckdb::BoundConjunctionExpression>().GetChildren();
}

/// The operands of the operator @p type, or null when @p expression is something else.
expression_list const* operands_of(Expression const& expression, ExpressionType type)
{
  if (expression.GetExpressionClass() != ExpressionClass::BOUND_OPERATOR ||
      expression.GetExpressionType() != type) {
    return nullptr;
  }
  return &expression.Cast<duckdb::BoundOperatorExpression>().GetChildren();
}

bool is_not_null_test(Expression const& expression)
{
  auto const* operands = operands_of(expression, ExpressionType::OPERATOR_IS_NOT_NULL);
  return operands != nullptr && operands->size() == 1 && is_column(*operands->front());
}

// ── Numbers, dates, timestamps, decimals ─────────────────────────────────────

/// True for types whose stored 32- or 64-bit integer, read as signed, orders like the SQL values.
/// UINTEGER and UBIGINT do not: their upper half would look negative.
bool stored_as_ordered_signed_integer(sirius::logical_type const& type)
{
  switch (type.id()) {
    case sirius::type_id::TINYINT:
    case sirius::type_id::SMALLINT:
    case sirius::type_id::INTEGER:
    case sirius::type_id::BIGINT:
    case sirius::type_id::UTINYINT:
    case sirius::type_id::USMALLINT:
    case sirius::type_id::DATE: return true;
    case sirius::type_id::DECIMAL:
      return type.decimal_precision() <= sirius::logical_type::decimal_max_precision_int64;
    default: return false;
  }
}

/// A TIMESTAMP column and a TIMESTAMP constant are both microsecond counts, so the comparison is a
/// BIGINT comparison of those counts.
std::optional<sirius::decode_range> timestamp_range(Expression const& conjunct)
{
  if (!BoundComparisonExpression::IsComparison(conjunct)) { return std::nullopt; }
  auto comparison     = conjunct.GetExpressionType();
  auto const constant = duckdb::ExpressionFilter::TryGetColumnConstantComparison(
    conjunct.Cast<BoundFunctionExpression>(), comparison);
  if (!constant || constant->GetValue().IsNull() ||
      constant->GetValue().type().id() != duckdb::LogicalTypeId::TIMESTAMP) {
    return std::nullopt;
  }
  auto const microseconds         = duckdb::TimestampValue::Get(constant->GetValue()).value;
  auto const comparison_of_counts = BoundComparisonExpression::Create(
    comparison,
    duckdb::make_uniq<duckdb::BoundReferenceExpression>(duckdb::LogicalType::BIGINT, 0ULL),
    duckdb::make_uniq<duckdb::BoundConstantExpression>(duckdb::Value::BIGINT(microseconds)));
  return op::exact_stored_range(*comparison_of_counts,
                                sirius::logical_type::make(sirius::type_id::BIGINT));
}

std::optional<sirius::decode_range> number_range(Expression const& conjunct,
                                                 sirius::logical_type const& type)
{
  if (type.id() == sirius::type_id::TIMESTAMP) { return timestamp_range(conjunct); }
  if (!stored_as_ordered_signed_integer(type)) { return std::nullopt; }
  return op::exact_stored_range(conjunct, type);
}

/// Add @p range, or narrow the range the column already has: one range costs the device one pass.
void add_number_range(std::vector<number_range_condition>& conditions,
                      std::string const& column,
                      sirius::decode_range range)
{
  auto const existing = std::ranges::find(conditions, column, &number_range_condition::column);
  if (existing == conditions.end()) {
    conditions.push_back({column, range.lo, range.hi});
    return;
  }
  existing->low  = std::max(existing->low, range.lo);
  existing->high = std::min(existing->high, range.hi);
}

// ── Strings ──────────────────────────────────────────────────────────────────

std::optional<std::string> string_constant(Expression const& expression)
{
  if (expression.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) { return std::nullopt; }
  auto const& value = expression.Cast<duckdb::BoundConstantExpression>().GetValue();
  if (value.IsNull() || value.type().id() != duckdb::LogicalTypeId::VARCHAR) {
    return std::nullopt;
  }
  return duckdb::StringValue::Get(value);
}

/// @p text as a device pattern in which nothing is a wildcard.
std::string literal_pattern(std::string_view text)
{
  std::string pattern;
  for (char const byte : text) {
    if (byte == '\\' || byte == '%' || byte == '_') { pattern += '\\'; }
    pattern += byte;
  }
  return pattern;
}

/// The SQL pattern in the device's notation, where a backslash makes the next byte a letter. In SQL
/// it is an ordinary letter, and only an ESCAPE clause names an escape character. nullopt when the
/// pattern ends with that character, which DuckDB reports as an error.
std::optional<std::string> device_pattern(std::string_view sql_pattern, std::optional<char> escape)
{
  std::string pattern;
  for (std::size_t index = 0; index < sql_pattern.size(); ++index) {
    if (sql_pattern[index] == escape) {
      if (++index == sql_pattern.size()) { return std::nullopt; }
      pattern += literal_pattern(sql_pattern.substr(index, 1));
    } else if (sql_pattern[index] == '\\') {
      pattern += "\\\\";
    } else {
      pattern += sql_pattern[index];
    }
  }
  return pattern;
}

/// SQL's `_` is one character, the device's `_` is one byte. Both accept the same strings only when
/// the wildcards between two letters include a `%` and at most one `_`: then they just must not
/// stand for nothing.
bool wildcards_mean_the_same_in_bytes(std::string_view pattern)
{
  std::size_t any_text           = 0;
  std::size_t one_character      = 0;
  auto const same_since_a_letter = [&] {
    return one_character == 0 || (one_character == 1 && any_text > 0);
  };
  for (std::size_t index = 0; index < pattern.size(); ++index) {
    if (pattern[index] == '%') {
      ++any_text;
    } else if (pattern[index] == '_') {
      ++one_character;
    } else {
      if (!same_since_a_letter()) { return false; }
      any_text = one_character = 0;
      if (pattern[index] == '\\') { ++index; }
    }
  }
  return same_since_a_letter();
}

/// All patterns that a device folding only A-Z needs to agree with DuckDB's ILIKE, which also folds
/// U+0130 to `i` and U+212A to `k`. nullopt for non-ASCII patterns and for too many spellings.
std::optional<std::vector<std::string>> ilike_spellings(std::string_view pattern)
{
  std::vector<std::string> spellings{""};
  for (char const byte : pattern) {
    if (static_cast<unsigned char>(byte) >= 0x80) { return std::nullopt; }
    std::string_view other_letter;
    if (byte == 'i' || byte == 'I') { other_letter = "\u0130"; }
    if (byte == 'k' || byte == 'K') { other_letter = "\u212A"; }
    auto const count = spellings.size();
    if (!other_letter.empty() && 2 * count > MAX_ILIKE_SPELLINGS) { return std::nullopt; }
    for (std::size_t index = 0; index < count; ++index) {
      if (!other_letter.empty()) {
        spellings.push_back(spellings[index] + std::string(other_letter));
      }
      spellings[index] += byte;
    }
  }
  return spellings;
}

/// The text of `column <wanted> 'text'`, or nullopt when @p conjunct is something else.
std::optional<std::string> text_compared_by(Expression const& conjunct, ExpressionType wanted)
{
  if (!BoundComparisonExpression::IsComparison(conjunct)) { return std::nullopt; }
  auto comparison     = conjunct.GetExpressionType();
  auto const constant = duckdb::ExpressionFilter::TryGetColumnConstantComparison(
    conjunct.Cast<BoundFunctionExpression>(), comparison);
  if (!constant || comparison != wanted) { return std::nullopt; }
  return string_constant(*constant);
}

/// `column = constant` and `column <> constant`.
std::optional<string_match_condition> equality_match(Expression const& conjunct)
{
  if (auto const text = text_compared_by(conjunct, ExpressionType::COMPARE_EQUAL)) {
    return string_match_condition{.like_patterns = {literal_pattern(*text)}};
  }
  if (auto const text = text_compared_by(conjunct, ExpressionType::COMPARE_NOTEQUAL)) {
    return string_match_condition{.like_patterns = {literal_pattern(*text)}, .negate = true};
  }
  return std::nullopt;
}

/// `column >= 'forest' AND column < 'foresu'`, which DuckDB makes of LIKE 'forest%': the bounds
/// differ by one in the last letter, so exactly the strings that begin with the lower bound lie
/// between.
std::optional<string_match_condition> prefix_range_match(Expression const& lower,
                                                         Expression const& upper)
{
  auto const prefix = text_compared_by(lower, ExpressionType::COMPARE_GREATERTHANOREQUALTO);
  auto const limit  = text_compared_by(upper, ExpressionType::COMPARE_LESSTHAN);
  if (!prefix || !limit || prefix->empty()) { return std::nullopt; }
  auto next = *prefix;
  // Adding one to a byte of a multi-byte letter need not give a valid string; ASCII letters only.
  if (static_cast<unsigned char>(next.back()) >= 0x7F) { return std::nullopt; }
  ++next.back();
  if (next != *limit) { return std::nullopt; }
  return string_match_condition{.like_patterns = {literal_pattern(*prefix) + "%"}};
}

/// `column IN (constants)` and `column NOT IN (constants)`.
std::optional<string_match_condition> in_list_match(Expression const& conjunct)
{
  bool const negate = conjunct.GetExpressionType() == ExpressionType::COMPARE_NOT_IN;
  auto const* operands =
    operands_of(conjunct, negate ? ExpressionType::COMPARE_NOT_IN : ExpressionType::COMPARE_IN);
  if (operands == nullptr || operands->size() < 2 || !is_column(*operands->front())) {
    return std::nullopt;
  }
  string_match_condition match{.negate = negate};
  for (std::size_t index = 1; index < operands->size(); ++index) {
    auto const text = string_constant(*(*operands)[index]);
    if (!text) { return std::nullopt; }
    match.like_patterns.push_back(literal_pattern(*text));
  }
  return match;
}

/// DuckDB's names for the LIKE operators.
struct like_operator {
  std::string_view name;
  bool negate;
  bool fold_case;
  bool has_escape;
};
constexpr std::array LIKE_OPERATORS{
  like_operator{"~~", false, false, false},
  like_operator{"!~~", true, false, false},
  like_operator{"~~*", false, true, false},
  like_operator{"!~~*", true, true, false},
  like_operator{"like_escape", false, false, true},
  like_operator{"not_like_escape", true, false, true},
};

/// `column LIKE pattern` with NOT, ILIKE and ESCAPE; @p arguments are those of the operator.
std::optional<string_match_condition> like_match(like_operator const& like,
                                                 expression_list const& arguments)
{
  auto const sql_pattern = string_constant(*arguments[1]);
  auto const escape      = like.has_escape ? string_constant(*arguments[2]) : std::string{};
  if (!sql_pattern || !escape || escape->size() > 1) { return std::nullopt; }

  auto const pattern =
    device_pattern(*sql_pattern, escape->empty() ? std::nullopt : std::optional(escape->front()));
  if (!pattern || !wildcards_mean_the_same_in_bytes(*pattern)) { return std::nullopt; }

  auto patterns = like.fold_case ? ilike_spellings(*pattern) : std::vector{*pattern};
  if (!patterns) { return std::nullopt; }
  return string_match_condition{
    .like_patterns = std::move(*patterns), .negate = like.negate, .fold_case = like.fold_case};
}

/// The LIKE operators and the prefix, suffix and contains calls that DuckDB makes of them.
std::optional<string_match_condition> function_match(Expression const& conjunct)
{
  if (conjunct.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) { return std::nullopt; }
  auto const& function  = conjunct.Cast<BoundFunctionExpression>();
  auto const& arguments = function.GetChildren();
  if (arguments.size() < 2 || !is_column(*arguments[0])) { return std::nullopt; }

  auto const name = function.Function().GetName().GetIdentifierName();
  auto const like = std::ranges::find(LIKE_OPERATORS, name, &like_operator::name);
  if (like != LIKE_OPERATORS.end()) { return like_match(*like, arguments); }

  auto const text = string_constant(*arguments[1]);
  if (!text) { return std::nullopt; }
  auto const literal     = literal_pattern(*text);
  auto const one_pattern = [](std::string pattern) {
    return string_match_condition{.like_patterns = {std::move(pattern)}};
  };
  if (name == "prefix" || name == "starts_with") { return one_pattern(literal + "%"); }
  if (name == "suffix" || name == "ends_with") { return one_pattern("%" + literal); }
  if (name == "contains") { return one_pattern("%" + literal + "%"); }
  return std::nullopt;
}

std::optional<string_match_condition> string_match(Expression const& conjunct);

/// `a OR b`, when every part lists strings that the column may match.
std::optional<string_match_condition> any_part_match(Expression const& conjunct)
{
  auto const* parts = parts_of(conjunct, ExpressionType::CONJUNCTION_OR);
  if (parts == nullptr) { return std::nullopt; }
  string_match_condition match;
  for (auto const& part : *parts) {
    auto const accepted = string_match(*part);
    if (!accepted || accepted->negate || accepted->fold_case) { return std::nullopt; }
    match.like_patterns.insert(
      match.like_patterns.end(), accepted->like_patterns.begin(), accepted->like_patterns.end());
  }
  return match;
}

struct string_byte_length_bound {
  string_match_condition device_condition;
  bool keep_residual_on_gpu = false;
};

/// Translate `LENGTH(col) <op> constant` (UTF-8 characters, 1..4 bytes each -> sound byte superset
/// `[lo, 4 * hi]` + GPU residual) and `STRLEN(col) <op> constant` (exact UTF-8 byte count).
std::optional<string_byte_length_bound> string_length_bound(Expression const& conjunct)
{
  if (!BoundComparisonExpression::IsComparison(conjunct)) { return std::nullopt; }
  auto const& cmp     = conjunct.Cast<BoundFunctionExpression>();
  auto comparison     = cmp.GetExpressionType();
  auto const* subject = &BoundComparisonExpression::Left(cmp);
  auto const* value   = &BoundComparisonExpression::Right(cmp);
  if (subject->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
    std::swap(subject, value);
    comparison = duckdb::FlipComparisonExpression(comparison);
  }
  if (value->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT ||
      subject->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) {
    return std::nullopt;
  }

  auto const& fn = subject->Cast<BoundFunctionExpression>();
  if (fn.GetChildren().size() != 1 || !is_column(*fn.GetChildren().front()) ||
      fn.GetReturnType().id() != duckdb::LogicalTypeId::BIGINT) {
    return std::nullopt;
  }
  auto const name         = fn.Function().GetName().GetIdentifierName();
  bool const counts_bytes = (name == "strlen");
  bool const counts_chars =
    (name == "length" || name == "char_length" || name == "character_length");
  if (!counts_bytes && !counts_chars) { return std::nullopt; }

  auto const as_bigint_comparison = BoundComparisonExpression::Create(
    comparison,
    duckdb::make_uniq<duckdb::BoundReferenceExpression>(duckdb::LogicalType::BIGINT, 0ULL),
    value->Copy());
  auto const range =
    op::exact_stored_range(*as_bigint_comparison, sirius::logical_type::make(sirius::type_id::BIGINT));
  if (!range) { return std::nullopt; }

  // Negative or empty length ranges match no string; `[1, 0]` rejects every string on the card.
  if (range->lo > range->hi || range->hi < 0) {
    return string_byte_length_bound{
      .device_condition     = {.like_patterns = {"%"}, .least_bytes = 1u, .most_bytes = 0u},
      .keep_residual_on_gpu = false};
  }

  constexpr auto kInt64Max               = std::numeric_limits<std::int64_t>::max();
  std::uint64_t const low_units          = static_cast<std::uint64_t>(std::max<std::int64_t>(0, range->lo));
  bool const lower_clamped               = low_units > TEXT_MAX_LEAST_BYTES;
  std::uint32_t const least_bytes        = lower_clamped ? TEXT_MAX_LEAST_BYTES
                                                         : static_cast<std::uint32_t>(low_units);
  std::uint64_t const max_bytes_per_unit = counts_bytes ? 1ULL : 4ULL;
  bool const has_upper                   = range->hi < kInt64Max;
  bool const upper_fits =
    has_upper && static_cast<std::uint64_t>(range->hi) <= (TEXT_MAX_MOST_BYTES / max_bytes_per_unit);
  bool const upper_clamped = has_upper && !upper_fits;
  std::optional<std::uint32_t> const most_bytes =
    upper_fits ? std::optional<std::uint32_t>(
                   static_cast<std::uint32_t>(static_cast<std::uint64_t>(range->hi) * max_bytes_per_unit))
               : std::nullopt;

  // `[0, unbounded)` filters no non-NULL string; avoid spending a card pass on a no-op bound.
  if (least_bytes == 0u && !most_bytes.has_value()) { return std::nullopt; }

  return string_byte_length_bound{
    .device_condition     = {.like_patterns = {"%"}, .least_bytes = least_bytes, .most_bytes = most_bytes},
    .keep_residual_on_gpu = counts_chars || lower_clamped || upper_clamped};
}

bool is_pure_byte_length_pass(string_match_condition const& match, std::string const& column)
{
  return match.column == column && !match.negate && !match.fold_case &&
         match.like_patterns.size() == 1 && match.like_patterns.front() == "%";
}

/// Any of the string shapes above, or NOT around one. NOT leaves NULL as NULL, which passes
/// neither.
std::optional<string_match_condition> string_match(Expression const& conjunct)
{
  if (auto const* negated = operands_of(conjunct, ExpressionType::OPERATOR_NOT)) {
    auto match = string_match(*negated->front());
    if (match) { match->negate = !match->negate; }
    return match;
  }
  if (auto match = equality_match(conjunct)) { return match; }
  if (auto match = in_list_match(conjunct)) { return match; }
  if (auto match = any_part_match(conjunct)) { return match; }
  return function_match(conjunct);
}

// ── One column ───────────────────────────────────────────────────────────────

/// Sorts the conjuncts of one column's filter into the two parts of a translated_scan_filter.
class column_filter_translator {
 public:
  column_filter_translator(duckdb::ProjectionIndex column_index,
                           std::string const& column_name,
                           sirius::logical_type const& column_type,
                           device_accepts_fn const& device_accepts,
                           translated_scan_filter& result)
    : _index(column_index),
      _name(column_name),
      _type(column_type),
      _device_accepts(device_accepts),
      _result(result)
  {
  }

  void translate(Expression const& conjunct)
  {
    if (duckdb::ExpressionFilter::IsRootOptionalExpression(conjunct)) {
      translate_hint(duckdb::ExpressionFilter::GetOptionalFilterChild(conjunct));
    } else if (auto const* parts = parts_of(conjunct, ExpressionType::CONJUNCTION_AND)) {
      translate_parts(*parts);
    } else if (conjunct.GetExpressionType() == ExpressionType::COMPARE_BETWEEN) {
      translate_between(conjunct.Cast<BoundFunctionExpression>());
    } else if (is_not_null_test(conjunct)) {
      _result.for_device.not_null_columns.push_back(_name);
    } else if (auto const range = number_range(conjunct, _type)) {
      add_number_range(_result.for_device.number_ranges, _name, *range);
    } else if (_type.is_varchar() && translate_string_length(conjunct)) {
      return;
    } else if (!(_type.is_varchar() && send(string_match(conjunct)))) {
      keep(conjunct);
    }
  }

 private:
  /// An untranslatable hint is not kept either: the condition behind it is elsewhere in the plan.
  void translate_hint(duckdb::optional_ptr<Expression const> hint)
  {
    if (!hint) { return; }
    bool const outside = std::exchange(_inside_hint, true);
    translate(*hint);
    _inside_hint = outside;
  }

  void translate_parts(expression_list const& parts)
  {
    for (std::size_t index = 0; index < parts.size(); ++index) {
      bool const has_next = _type.is_varchar() && index + 1 < parts.size();
      if (has_next && send(prefix_range_match(*parts[index], *parts[index + 1]))) {
        ++index;  // the match covers both bounds
        continue;
      }
      translate(*parts[index]);
    }
  }

  void translate_between(BoundFunctionExpression const& between)
  {
    using Between    = duckdb::BoundBetweenExpression;
    auto const lower = BoundComparisonExpression::Create(Between::LowerComparisonType(between),
                                                         Between::Input(between).Copy(),
                                                         Between::LowerBound(between).Copy());
    auto const upper = BoundComparisonExpression::Create(Between::UpperComparisonType(between),
                                                         Between::Input(between).Copy(),
                                                         Between::UpperBound(between).Copy());
    translate(*lower);
    translate(*upper);
  }

  /// Push a sound byte-length bound to the device and keep the GPU residual when required.
  bool translate_string_length(Expression const& conjunct)
  {
    auto bound = string_length_bound(conjunct);
    if (!bound) { return false; }
    bound->device_condition.column = _name;
    if (!_device_accepts(bound->device_condition)) { return false; }

    auto& sent          = _result.for_device.string_matches;
    auto const existing = std::ranges::find_if(
      sent, [&](auto const& item) { return is_pure_byte_length_pass(item, _name); });
    if (existing == sent.end()) {
      sent.push_back(std::move(bound->device_condition));
    } else {
      existing->least_bytes = std::max(existing->least_bytes, bound->device_condition.least_bytes);
      if (bound->device_condition.most_bytes) {
        existing->most_bytes =
          existing->most_bytes
            ? std::min(*existing->most_bytes, *bound->device_condition.most_bytes)
            : bound->device_condition.most_bytes;
      }
    }
    if (bound->keep_residual_on_gpu) { keep(conjunct); }
    return true;
  }

  /// Give @p match to the device; false when there is none or the device refuses it.
  bool send(std::optional<string_match_condition> match)
  {
    if (!match) { return false; }
    match->column = _name;
    if (!_device_accepts(*match)) { return false; }
    // A repeated condition would cost the device another pass.
    auto& sent = _result.for_device.string_matches;
    if (std::ranges::find(sent, *match) == sent.end()) { sent.push_back(std::move(*match)); }
    return true;
  }

  void keep(Expression const& conjunct)
  {
    if (_inside_hint) { return; }
    _result.kept.PushFilter(_index, duckdb::make_uniq<duckdb::ExpressionFilter>(conjunct.Copy()));
  }

  duckdb::ProjectionIndex _index;
  std::string const& _name;
  sirius::logical_type const& _type;
  device_accepts_fn const& _device_accepts;
  translated_scan_filter& _result;
  bool _inside_hint = false;
};

}  // namespace

translated_scan_filter translate_scan_filter(duckdb::TableFilterSet const& filters,
                                             duckdb::vector<duckdb::ColumnIndex> const& column_ids,
                                             duckdb::vector<std::string> const& names,
                                             duckdb::vector<sirius::logical_type> const& types,
                                             device_accepts_fn const& device_accepts)
{
  translated_scan_filter result;
  for (auto const& entry : filters) {
    auto const& filter =
      duckdb::ExpressionFilter::GetExpressionFilter(entry.Filter(), "scan condition translation");
    auto const& column_id = column_ids.at(entry.GetIndex().GetIndex());
    // Row ids and file names are in no file, so no device can test them.
    if (column_id.IsVirtualColumn()) {
      result.kept.PushFilter(entry.GetIndex(), filter.Copy());
      continue;
    }
    auto const table_column = column_id.GetPrimaryIndex();
    column_filter_translator translator(
      entry.GetIndex(), names.at(table_column), types.at(table_column), device_accepts, result);
    translator.translate(*filter.expr);
  }
  // Conditions over several columns: the device tests one column at a time.
  for (auto const& entry : filters.GetMultiColumnFilters()) {
    auto const& filter =
      duckdb::ExpressionFilter::GetExpressionFilter(*entry, "scan condition translation");
    if (!duckdb::ExpressionFilter::IsOptionalFilter(filter)) {
      result.kept.PushMultiColumnFilter(filter.Copy());
    }
  }
  return result;
}

}  // namespace sirius::flowcsd
