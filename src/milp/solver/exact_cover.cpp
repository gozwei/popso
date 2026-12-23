#include "milp/solver/exact_cover.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <numeric>

#include "milp/core/work.hpp"
#include "milp/solver/solver.hpp"

namespace milp {

namespace {

constexpr uint64_t kLargestSum = static_cast<uint64_t>(INT64_MAX);  // 2^63 - 1
// Units outside 2^-kMaxExponent .. 2^kMaxExponent are refused: every sum is then far from a double's limits.
constexpr int kMaxExponent = 500;
// Word operations (a popcount of an AND) to a unit of work (~1 ns, core/work.hpp): eil33-2 does 4.0 a ns on an M4.
constexpr long long kWordsPerWork = 4;

std::atomic<long long> g_looked{0}, g_tried{0}, g_optimal{0}, g_infeasible{0}, g_capped{0}, g_stopped{0}, g_refused{0};

// c = value * 2^exponent with an odd value, for a normal c > 0.
struct OddTimesPower {
  uint64_t value = 0;
  int exponent = 0;
};
OddTimesPower odd_times_power(double c) {
  int e = 0;
  const uint64_t digits = static_cast<uint64_t>(std::ldexp(std::frexp(c, &e), 53));  // exact: 53 bits
  const int zeros = std::countr_zero(digits);
  return {digits >> zeros, e - 53 + zeros};
}

}  // namespace

ExactCoverCounts exact_cover_counts() {
  return {g_looked.load(), g_tried.load(), g_optimal.load(), g_infeasible.load(),
          g_capped.load(), g_stopped.load(), g_refused.load()};
}

void exact_cover_count(const ExactCoverCounts& more) {
  g_looked += more.looked, g_tried += more.tried, g_optimal += more.optimal, g_infeasible += more.infeasible;
  g_capped += more.capped, g_stopped += more.stopped, g_refused += more.refused;
}

int exact_cover_mode() {
  const char* v = std::getenv("MILP_EXACT_COVER");
  return !v || !*v ? 1 : std::clamp(std::atoi(v), 0, 1);
}

int exact_cover_break() {
  const char* v = std::getenv("MILP_DEBUG_EXACT_COVER");
  return !v || !*v ? 0 : std::atoi(v);
}

long long exact_cover_debug_states() {
  const char* v = std::getenv("MILP_DEBUG_EXACT_COVER_STATES");
  return !v || !*v ? 0 : std::max(0LL, std::atoll(v));
}

const char* exact_cover_costs(const std::vector<double>& c, Index rows, std::vector<uint64_t>* cost, int* exponent) {
  int low = INT_MAX, high = INT_MIN;  // every cost is a multiple of 2^low and below 2^high
  for (const double v : c) {
    if (v == 0.0) continue;
    if (!std::isfinite(v) || v < 0.0) return "a cost that is negative or not finite";
    if (!std::isnormal(v)) return "a subnormal cost";
    const OddTimesPower p = odd_times_power(v);
    low = std::min(low, p.exponent);
    high = std::max(high, p.exponent + static_cast<int>(std::bit_width(p.value)));
  }
  if (low == INT_MAX) low = high = 0;  // all zero
  if (low < -kMaxExponent || high > kMaxExponent) return "costs too small or too large";
  if (high - low > 63) return "costs without a common unit in 64 bits";
  uint64_t largest = 0;
  cost->assign(c.size(), 0);
  for (size_t j = 0; j < c.size(); ++j) {
    if (c[j] == 0.0) continue;
    const OddTimesPower p = odd_times_power(c[j]);
    const uint64_t units = p.value << (p.exponent - low);
    if (std::ldexp(static_cast<double>(units), low) != c[j]) return "a cost that is not exact in the common unit";
    (*cost)[j] = units;
    largest = std::max(largest, units);
  }
  // A cover has at most one column per row.
  if (largest > kLargestSum / static_cast<uint64_t>(std::max<Index>(rows, 1))) return "costs whose sum may pass 64 bits";
  *exponent = low;
  return nullptr;
}

double exact_cover_lower(uint64_t total, int exponent) {
  double d = static_cast<double>(total);
  if (static_cast<uint64_t>(d) > total) d = std::nextafter(d, 0.0);
  return std::ldexp(d, exponent);
}

bool exact_cover_read(const Model& model, bool guard, ExactCoverInstance* out, const char** reason, long long* looked,
                      int broken) {
  long long seen = 0;
  auto no = [&](const char* why) {
    *reason = why;
    *looked = seen;
    return false;
  };
  const Index n = model.num_cols(), m = model.num_rows();
  if (m < 1 || n < 1) return no("no rows or no columns");
  if (m > ExactCoverInstance::kMaxRows) return no("too many rows");
  if (guard && n > kExactCoverMaxCols) return no("too many columns");
  if (model.sense != ObjSense::Minimize) return no("not a minimization");
  if (model.obj_offset != 0.0) return no("an objective constant");
  if (!model.objectives.empty() || model.has_quadratic() || model.has_quadratic_rows() || !model.sos.empty() ||
      !model.indicators.empty()) {
    return no("not a linear model with one objective");
  }
  for (Index i = 0; i < m; ++i) {
    ++seen;
    if (!(model.row_lb[i] == 1.0 && model.row_ub[i] == 1.0)) return no("a row that is not an equation with side 1");
  }
  Index wide = 0;  // columns in three rows or more
  for (Index j = 0; j < n; ++j) {
    ++seen;
    if (is_semi_type(model.col_type[j]) || !is_integral_type(model.col_type[j])) return no("a column that is not integer");
    if (!(model.col_lb[j] == 0.0 && model.col_ub[j] == 1.0)) return no("a column whose bounds are not 0 and 1");
    if (!std::isfinite(model.obj[j]) || model.obj[j] < 0.0) return no("a cost that is negative or not finite");
    const Index k = model.A.end(j) - model.A.begin(j);
    if (k < 1) return no("a column without a row");
    if (k > m) return no("two entries of a column in one row");
    wide += k >= 3;
  }
  if (guard && 2 * static_cast<long long>(wide) < n) return no("fewer than half of the columns in three rows or more");
  ExactCoverInstance in;
  in.rows = m;
  in.cover.assign(static_cast<size_t>(n), 0);
  for (Index j = 0; j < n; ++j) {
    for (Index k = model.A.begin(j); k < model.A.end(j); ++k) {
      ++seen;
      const Index i = model.A.index[k];
      if (i < 0 || i >= m) return no("an entry outside the rows");
      if (!(model.A.value[k] == 1.0)) return no("an entry that is not 1");
      const uint64_t bit = uint64_t{1} << i;
      if (in.cover[j] & bit) return no("two entries of a column in one row");
      in.cover[j] |= bit;
    }
  }
  seen += n;
  const char* why = nullptr;
  if (broken == 2) {
    std::vector<double> rounded = model.obj;
    for (double& v : rounded) v = std::round(1000.0 * v) / 1000.0;
    why = exact_cover_costs(rounded, m, &in.cost, &in.exponent);
  } else {
    why = exact_cover_costs(model.obj, m, &in.cost, &in.exponent);
  }
  if (why) return no(why);
  *out = std::move(in);
  *reason = "";
  *looked = seen;
  return true;
}

ExactCoverPoint exact_cover_point(const Model& model, const std::vector<Index>& columns, uint64_t total, int exponent,
                                  int broken) {
  ExactCoverPoint p;
  auto no = [&](const char* why) {
    p.reason = why;
    return p;
  };
  const Index n = model.num_cols(), m = model.num_rows();
  p.x.assign(static_cast<size_t>(n), 0.0);
  std::vector<int> covered(static_cast<size_t>(m), 0);
  uint64_t sum = 0;
  for (const Index j : columns) {
    if (j < 0 || j >= n || p.x[j] != 0.0) return no("a column that is not one of the model's, or twice");
    if (!(model.col_lb[j] <= 1.0 && model.col_ub[j] >= 1.0)) return no("a column that cannot be 1");
    p.x[j] = 1.0;
    for (Index k = model.A.begin(j); k < model.A.end(j); ++k) {
      if (!(model.A.value[k] == 1.0)) return no("an entry that is not 1");
      ++covered[model.A.index[k]];
    }
    const double units = std::ldexp(model.obj[j], -exponent);
    if (broken == 2) continue;
    if (!(units >= 0.0 && units < 0x1p63) || units != std::floor(units)) return no("a cost that is no multiple of the unit");
    sum += static_cast<uint64_t>(units);
  }
  for (Index i = 0; i < m; ++i) {
    if (covered[i] != 1 || !(model.row_lb[i] == 1.0 && model.row_ub[i] == 1.0)) return no("a row that is not covered once");
  }
  if (broken != 2 && sum != total) return no("another cost");
  p.objective = model.objective_value(p.x);
  p.lower = exact_cover_lower(total, exponent);
  return p;
}

std::vector<Index> exact_cover_columns(const ExactCoverInstance& in, const std::vector<double>& x) {
  constexpr double kTol = 1e-6;
  std::vector<Index> columns;
  if (x.size() != in.cover.size()) return columns;
  uint64_t covered = 0;
  for (Index j = 0; j < in.cols(); ++j) {
    if (std::abs(x[j]) <= kTol) continue;
    if (!(std::abs(x[j] - 1.0) <= kTol) || (covered & in.cover[j])) return {};  // a NaN as well
    covered |= in.cover[j];
    columns.push_back(j);
  }
  if (covered != (uint64_t{1} << in.rows) - 1) columns.clear();
  return columns;
}

namespace {

class Enumeration {
 public:
  Enumeration(const ExactCoverInstance& in, const ExactCoverOptions& options)
      : in_(in), opt_(options), rows_(static_cast<size_t>(in.rows)), cols_(in.cover.size()), words_((cols_ + 63) / 64) {}

  ExactCoverResult run() {
    if (!opt_.start.empty()) {
      r_.has_cover = true;
      r_.cost = opt_.start_cost;
      r_.columns = opt_.start;
    }
    const long long bytes = needed();
    if (bytes > opt_.limits.bytes) return finish(ExactCoverEnd::Memory);
    r_.bytes = bytes;
    if (asked()) return finish(ExactCoverEnd::Stopped);
    ExactCoverEnd end = set_up();
    if (end == ExactCoverEnd::Complete) end = search();
    if (opt_.broken == 4 && (end == ExactCoverEnd::States || end == ExactCoverEnd::Words)) end = ExactCoverEnd::Complete;
    if (end == ExactCoverEnd::Complete && has_witness_ && !r_.lost && witness_better()) r_.lost = "the enumeration's end";
    return finish(end);
  }

 private:
  struct State {
    uint64_t left = 0;     // rows not covered yet
    uint64_t paid = 0;     // the chosen columns' costs
    size_t row = 0;        // the row whose columns are the children
    size_t word = 0;       // the word of the children being looked at, and its columns still to come
    uint64_t bits = 0;
    size_t chosen = 0;     // the column that made the child of this state
    bool witness = false;  // every column chosen so far is one of the witness's
    bool seen = false;     // the witness's column for `row` has had its turn
  };

  long long needed() const {
    const long long table = static_cast<long long>(words_) * 8;
    return table * static_cast<long long>(cols_ + 2 * rows_ + 1) +  // meets nothing, covers a row, live per depth
           static_cast<long long>(cols_) * static_cast<long long>(2 * sizeof(uint64_t) + sizeof(Index)) +
           static_cast<long long>(rows_ + 1) * static_cast<long long>(sizeof(State));
  }

  bool asked() const { return opt_.stop && opt_.stop(); }

  void charge() {
    work::add((r_.words - charged_words_) / kWordsPerWork + (r_.states - charged_states_));
    charged_words_ = r_.words;
    charged_states_ = r_.states;
  }

  ExactCoverResult finish(ExactCoverEnd end) {
    charge();
    r_.end = end;
    std::sort(r_.columns.begin(), r_.columns.end());
    return std::move(r_);
  }

  // The columns in the order of their costs, and the tables over them.
  ExactCoverEnd set_up() {
    order_.resize(cols_);
    std::iota(order_.begin(), order_.end(), Index{0});
    if (opt_.broken != 3) {
      std::sort(order_.begin(), order_.end(), [&](Index a, Index b) {
        return in_.cost[a] != in_.cost[b] ? in_.cost[a] < in_.cost[b] : a < b;
      });
    }
    cover_.resize(cols_);
    cost_.resize(cols_);
    in_row_.assign(rows_ * words_, 0);
    for (size_t p = 0; p < cols_; ++p) {
      cover_[p] = in_.cover[order_[p]];
      cost_[p] = in_.cost[order_[p]];
      for (uint64_t c = cover_[p]; c; c &= c - 1) {
        in_row_[static_cast<size_t>(std::countr_zero(c)) * words_ + p / 64] |= uint64_t{1} << (p % 64);
      }
    }
    cheapest_ = *std::min_element(cost_.begin(), cost_.end());
    live_.assign((rows_ + 1) * words_, 0);
    for (size_t p = 0; p < cols_; ++p) live_[p / 64] |= uint64_t{1} << (p % 64);  // none past the last column
    disjoint_.resize(cols_ * words_);
    for (size_t p = 0; p < cols_; ++p) {
      if (p % 64 == 0) {
        charge();
        if (r_.words > opt_.limits.words) return ExactCoverEnd::Words;
        if (asked()) return ExactCoverEnd::Stopped;
      }
      uint64_t* d = &disjoint_[p * words_];
      std::copy_n(live_.data(), words_, d);
      for (uint64_t c = cover_[p]; c; c &= c - 1) {
        const uint64_t* r = &in_row_[static_cast<size_t>(std::countr_zero(c)) * words_];
        for (size_t w = 0; w < words_; ++w) d[w] &= ~r[w];
        r_.words += static_cast<long long>(words_);
      }
    }
    state_.assign(rows_ + 1, State{});
    if (!opt_.witness.empty()) {
      uint64_t covered = 0;
      witness_of_.assign(rows_, cols_);
      for (size_t p = 0; p < cols_; ++p) {
        if (!std::binary_search(opt_.witness.begin(), opt_.witness.end(), order_[p])) continue;
        covered |= cover_[p];
        witness_cost_ += cost_[p];
        for (uint64_t c = cover_[p]; c; c &= c - 1) witness_of_[static_cast<size_t>(std::countr_zero(c))] = p;
      }
      has_witness_ = covered == all_rows();
    }
    return ExactCoverEnd::Complete;
  }

  uint64_t all_rows() const { return (uint64_t{1} << rows_) - 1; }
  bool witness_better() const { return !r_.has_cover || witness_cost_ < r_.cost; }
  void lose(const char* step) {
    if (!r_.lost && witness_better()) r_.lost = step;
  }

  // Picks the row of the state at this depth. False: some row has no column left.
  bool open(size_t depth) {
    State& s = state_[depth];
    const uint64_t* live = &live_[depth * words_];
    int fewest = INT_MAX;
    for (uint64_t left = s.left; left; left &= left - 1) {
      const size_t i = static_cast<size_t>(std::countr_zero(left));
      const uint64_t* in_row = &in_row_[i * words_];
      int count = 0;
      for (size_t w = 0; w < words_; ++w) count += std::popcount(live[w] & in_row[w]);
      r_.words += static_cast<long long>(words_);
      if (count < fewest) {
        fewest = count;
        s.row = i;
        if (count == 0) break;
      }
    }
    if (fewest == 0) {
      if (s.witness) lose("a row taken to have no column");
      return false;
    }
    s.word = 0;
    s.bits = live[0] & in_row_[s.row * words_];
    s.seen = false;
    if (s.witness) {
      const size_t p = witness_of_[s.row];
      if (!(live[p / 64] >> (p % 64) & 1)) lose("a column taken to meet a chosen one");
    }
    return true;
  }

  ExactCoverEnd search() {
    state_[0].left = all_rows();
    state_[0].witness = has_witness_;
    r_.states = 1;
    if (!open(0)) return ExactCoverEnd::Complete;
    long long poll = ExactCoverOptions::kPoll;
    for (size_t depth = 0;;) {
      State& s = state_[depth];
      const uint64_t* live = &live_[depth * words_];
      while (s.bits == 0 && s.word + 1 < words_) {
        ++s.word;
        s.bits = live[s.word] & in_row_[s.row * words_ + s.word];
      }
      size_t p = cols_;
      if (s.bits != 0) {
        p = s.word * 64 + static_cast<size_t>(std::countr_zero(s.bits));
        s.bits &= s.bits - 1;
        uint64_t least = s.paid + cost_[p];
        if (opt_.broken == 1) least += cheapest_;
        if (r_.has_cover && least >= r_.cost) p = cols_;  // and so is every later column of the loop
      }
      if (p == cols_) {
        if (s.witness && !s.seen) lose("the bound");
        if (depth == 0) return ExactCoverEnd::Complete;
        --depth;
        continue;
      }
      s.chosen = p;
      const bool of_witness = s.witness && witness_of_[s.row] == p;
      s.seen |= of_witness;
      if (r_.states >= opt_.limits.states) return ExactCoverEnd::States;
      if (r_.words >= opt_.limits.words) return ExactCoverEnd::Words;
      ++r_.states;
      const uint64_t left = s.left & ~cover_[p];
      if (left == 0) {
        std::vector<Index> columns;
        for (size_t d = 0; d <= depth; ++d) columns.push_back(order_[state_[d].chosen]);
        std::sort(columns.begin(), columns.end());
        const uint64_t cost = s.paid + cost_[p];
        if (opt_.accept && !opt_.accept(columns, cost)) return ExactCoverEnd::Refused;
        r_.has_cover = true;
        r_.cost = cost;
        r_.columns = std::move(columns);
        charge();
        if (asked()) return ExactCoverEnd::Stopped;
        continue;
      }
      State& child = state_[depth + 1];
      child.left = left;
      child.paid = s.paid + cost_[p];
      child.witness = of_witness;
      const uint64_t* disjoint = &disjoint_[p * words_];
      uint64_t* next = &live_[(depth + 1) * words_];
      for (size_t w = 0; w < words_; ++w) next[w] = live[w] & disjoint[w];
      r_.words += static_cast<long long>(words_);
      if (open(depth + 1)) ++depth;
      if (--poll <= 0) {
        poll = ExactCoverOptions::kPoll;
        charge();
        if (asked()) return ExactCoverEnd::Stopped;
      }
    }
  }

  const ExactCoverInstance& in_;
  const ExactCoverOptions& opt_;
  const size_t rows_, cols_, words_;
  ExactCoverResult r_;
  long long charged_words_ = 0, charged_states_ = 0;
  std::vector<Index> order_;       // position: column
  std::vector<uint64_t> cover_, cost_;  // by position
  uint64_t cheapest_ = 0;
  std::vector<uint64_t> in_row_;    // per row, the positions of its columns
  std::vector<uint64_t> disjoint_;  // per position, those of the columns that share no row with it
  std::vector<uint64_t> live_;      // per depth, the columns disjoint from the chosen ones
  std::vector<State> state_;        // per depth
  bool has_witness_ = false;
  uint64_t witness_cost_ = 0;
  std::vector<size_t> witness_of_;  // per row, the position of the witness's column
};

}  // namespace

ExactCoverResult exact_cover_search(const ExactCoverInstance& in, const ExactCoverOptions& options) {
  return Enumeration(in, options).run();
}

const char* exact_cover_keep(SolveResult& r, const ExactCoverPoint& known) {
  if (known.x.empty() || (r.has_solution && r.objective <= known.objective)) return nullptr;
  const bool refuted = r.status == Status::Infeasible || r.status == Status::InfeasibleOrUnbounded ||
                       r.status == Status::Unbounded ||
                       r.bound > known.objective + 1e-6 * std::max(1.0, std::abs(known.objective));
  r.has_solution = true;
  r.objective = known.objective;
  r.x = known.x;
  if (refuted) {
    r.status = Status::NumericalError;
    r.bound = -kInf;
    return "refutes the ordinary solve's verdict, which is not kept";
  }
  r.bound = std::min(r.bound, known.objective);
  return "is better than the ordinary solve's point and is returned";
}

}  // namespace milp
