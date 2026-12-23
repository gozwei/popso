#include "milp/solver/assign_enum.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "milp/core/interrupt.hpp"
#include "milp/core/memory.hpp"
#include "milp/core/work.hpp"
#include "milp/solver/recogniser_log.hpp"

namespace milp {

namespace {

constexpr uint64_t kLargestSum = (uint64_t{1} << 53) - 1;

std::atomic<long long> g_looked{0}, g_tried{0}, g_proven{0}, g_capped{0}, g_stopped{0}, g_refused{0};

// The numbers of columns, rows and entries of the model of size n.
constexpr Index model_cols(Index n) { return n * n + n * n * (n - 1) * (n - 1) / 2; }
constexpr Index model_rows(Index n) { return 2 * n + 2 * n * n * (n - 1); }
constexpr Index model_entries(Index n) { return 2 * n * n + 2 * n * n * n * (n - 1); }

// An equation "the sum of products is a base column", as it is read entry by entry.
struct Link {
  Index owner = -1;    // the base column's cell
  double sign = 0.0;   // its entry: 1 or -1, the products' entries are the opposite
  Index products = 0;  // read so far
  Index first = -1;    // the other cell of the first of them
  bool one_a = true, one_b = true;  // the other cells read so far have one a, one b
};

std::vector<double> read_point(const char* file) {
  std::vector<double> x;
  if (std::FILE* fp = std::fopen(file, "r")) {
    double v;
    while (std::fscanf(fp, "%lf", &v) == 1) x.push_back(v);
    std::fclose(fp);
  }
  return x;
}

}  // namespace

int assign_enum_mode() {
  const char* v = std::getenv("MILP_ASSIGN_ENUM");
  return !v || !*v ? 1 : std::clamp(std::atoi(v), 0, 1);
}

int assign_enum_break() {
  const char* v = std::getenv("MILP_DEBUG_ASSIGN_ENUM");
  return !v || !*v ? 0 : std::atoi(v);
}

long long assign_enum_debug_states() {
  const char* v = std::getenv("MILP_DEBUG_ASSIGN_ENUM_STATES");
  return !v || !*v ? 0 : std::max(0LL, std::atoll(v));
}

AssignEnumCounts assign_enum_counts() {
  return {g_looked.load(), g_tried.load(), g_proven.load(), g_capped.load(), g_stopped.load(), g_refused.load()};
}

long long AssignInstance::bytes() const {
  return static_cast<long long>((cells() + cells() * cells()) * (sizeof(Index) + sizeof(uint64_t)));
}

bool assign_enum_read(const Model& model, AssignInstance* out, const char** reason, long long* looked, int broken) {
  long long seen = 0;
  auto no = [&](const char* why) {
    *reason = why;
    *looked = seen;
    return false;
  };
  const Index cols = model.num_cols(), rows = model.num_rows();
  Index n = AssignInstance::kMinSize;
  while (n < AssignInstance::kMaxSize && model_cols(n) < cols) ++n;
  if (cols != model_cols(n) || rows != model_rows(n) || model.A.nnz() != model_entries(n)) {
    return no("not the numbers of columns, rows and entries of a fully linked assignment of 3 to 10");
  }
  if (model.sense != ObjSense::Minimize) return no("not a minimization");
  if (model.obj_offset != 0.0) return no("an objective constant");
  if (!model.objectives.empty() || model.has_quadratic() || model.has_quadratic_rows() || model.has_logical()) {
    return no("not a linear model with one objective");
  }

  // The sides. unit[i]: the number of row i among the equations with side 1, -1 for side 0.
  std::vector<Index> unit(static_cast<size_t>(rows), -1);
  Index units = 0;
  for (Index i = 0; i < rows; ++i) {
    ++seen;
    if (!(model.row_lb[i] == model.row_ub[i])) return no("a row that is not an equation");
    if (model.row_lb[i] == 1.0) {
      unit[i] = units++;
    } else if (!(model.row_lb[i] == 0.0)) {
      return no("a side that is not 0 or 1");
    }
  }
  if (units != 2 * n) return no("another number of equations with side 1");

  // The columns, and the base columns' entries. A base column has 2n entries, a product four, and n >= 3.
  struct Base {
    Index col = 0, row1 = -1, row2 = -1;  // its equations with side 1, by their numbers
  };
  std::vector<Base> bases;
  bases.reserve(static_cast<size_t>(n * n));
  std::vector<Link> links(static_cast<size_t>(rows));
  for (Index j = 0; j < cols; ++j) {
    ++seen;
    if (is_semi_type(model.col_type[j]) || !is_integral_type(model.col_type[j])) return no("a column that is not integer");
    if (!(model.col_lb[j] == 0.0 && model.col_ub[j] == 1.0)) return no("a column whose bounds are not 0 and 1");
    const double c = model.obj[j];
    if (!(c >= 0.0 && c <= static_cast<double>(kLargestSum))) return no("a cost that is negative or too large");
    if (c != std::floor(c) && broken != 3) return no("a cost that is not an integer");
    const Index entries = model.A.end(j) - model.A.begin(j);
    if (entries == 4) continue;
    if (entries != 2 * n) return no("a column with another number of entries");
    if (bases.size() == static_cast<size_t>(n * n)) return no("another number of base columns");
    Base x;
    x.col = j;
    for (Index k = model.A.begin(j); k < model.A.end(j); ++k) {
      ++seen;
      const Index i = model.A.index[k];
      const double v = model.A.value[k];
      if (i < 0 || i >= rows) return no("an entry outside the rows");
      if (unit[i] >= 0) {
        if (!(v == 1.0)) return no("an entry that is not 1 in an equation with side 1");
        if (x.row2 >= 0 || x.row1 == unit[i]) return no("a base column that is not in two equations with side 1");
        (x.row1 < 0 ? x.row1 : x.row2) = unit[i];
      } else {
        if (!(v == 1.0 || v == -1.0)) return no("an entry that is not 1 or -1");
        if (links[i].owner >= 0) return no("two base columns in an equation with side 0");
        links[i].owner = static_cast<Index>(bases.size());  // its cell below
        links[i].sign = v;
      }
    }
    if (x.row2 < 0) return no("a base column that is not in two equations with side 1");
    bases.push_back(x);
  }
  if (bases.size() != static_cast<size_t>(n * n)) return no("another number of base columns");
  // Each base column is the only one of its 2n - 2 equations with side 0, so each of the n^2 (2n - 2) has one.

  // The two classes: the first equation and those that share no base column with it, and the others. A base column in two
  // equations of one class is refused, and so are two that share both equations: the n^2 of them are then all (a, b).
  std::array<uint32_t, 2 * AssignInstance::kMaxSize> meets{};
  for (const Base& x : bases) {
    if (meets[x.row1] >> x.row2 & 1) return no("two base columns in the same two equations");
    meets[x.row1] |= uint32_t{1} << x.row2;
    meets[x.row2] |= uint32_t{1} << x.row1;
  }
  std::array<Index, 2 * AssignInstance::kMaxSize> place{};  // in its class: a, or n + b
  Index size_a = 0, size_b = 0;
  for (Index r = 0; r < 2 * n; ++r) place[r] = meets[0] >> r & 1 ? n + size_b++ : size_a++;
  if (size_a != n) return no("equations with side 1 that are not two classes of n");
  AssignInstance in;
  in.n = n;
  const Index cells = n * n;
  in.base.assign(in.cells(), -1);
  std::vector<Index> cell(bases.size());
  for (size_t k = 0; k < bases.size(); ++k) {
    const Index p = place[bases[k].row1], q = place[bases[k].row2];
    if ((p < n) == (q < n)) return no("a base column in two equations of one class");
    cell[k] = std::min(p, q) * n + std::max(p, q) - n;
    in.base[cell[k]] = bases[k].col;
  }
  for (Link& l : links) {
    if (l.owner >= 0) l.owner = cell[l.owner];
  }

  // The products: each with two base columns that can be chosen together, twice with each, and no two with the same ones.
  // There are as many as such pairs, so each pair has its product.
  in.product.assign(in.cells() * in.cells(), -1);
  for (Index j = 0; j < cols; ++j) {
    const Index first = model.A.begin(j);
    if (model.A.end(j) - first != 4) continue;
    std::array<Index, 4> row{}, owner{};
    for (size_t t = 0; t < 4; ++t) {
      ++seen;
      const Index i = model.A.index[first + static_cast<Index>(t)];
      if (i < 0 || i >= rows) return no("an entry outside the rows");
      if (unit[i] >= 0) return no("a product in an equation with side 1");
      if (!(model.A.value[first + static_cast<Index>(t)] == -links[i].sign)) return no("a product's entry that is not 1 or -1");
      for (size_t s = 0; s < t; ++s) {
        if (row[s] == i) return no("two entries of a column in one row");
      }
      row[t] = i;
      owner[t] = links[i].owner;
    }
    const Index x = owner[0];
    Index z = x;
    for (const Index o : owner) z = o != x ? o : z;
    if (std::count(owner.begin(), owner.end(), x) != 2 || std::count(owner.begin(), owner.end(), z) != 2) {
      return no("a product without two base columns, two equations of each");
    }
    if (x / n == z / n || x % n == z % n) return no("a product of two base columns that exclude each other");
    if (in.product[x * cells + z] >= 0) return no("two products of the same base columns");
    in.product[x * cells + z] = in.product[z * cells + x] = j;
    for (size_t t = 0; t < 4; ++t) {
      Link& l = links[row[t]];
      const Index other = owner[t] == x ? z : x;
      if (l.products++ == 0) l.first = other;
      l.one_a &= other / n == l.first / n;
      l.one_b &= other % n == l.first % n;
    }
  }

  // The equations with side 0: n - 1 different base columns that can be chosen together with x and have one a are all
  // that the equation of this a has for x, and the same for b. Each of the 2n - 2 equations without x has to come once.
  std::vector<uint32_t> found(in.cells(), 0);
  for (Index i = 0; i < rows; ++i) {
    if (unit[i] >= 0) continue;
    ++seen;
    const Link& l = links[i];
    if (l.products != n - 1) return no("an equation with another number of products");
    if (broken == 2) continue;
    if (!l.one_a && !l.one_b) return no("an equation whose products are not those of one equation with side 1");
    const uint32_t bit = uint32_t{1} << (l.one_a ? l.first / n : n + l.first % n);
    if (found[l.owner] & bit) return no("two equations for the same base column and equation with side 1");
    found[l.owner] |= bit;
  }

  // The costs. A permutation has n base columns and n (n - 1) / 2 products.
  const uint64_t base_terms = static_cast<uint64_t>(n), product_terms = static_cast<uint64_t>(n * (n - 1) / 2);
  auto cost = [&](Index j) { return static_cast<uint64_t>(broken == 3 ? std::round(model.obj[j]) : model.obj[j]); };
  uint64_t base_most = 0, product_most = 0;
  in.base_cost.assign(in.cells(), 0);
  in.product_cost.assign(in.cells() * in.cells(), 0);
  for (size_t p = 0; p < in.cells(); ++p) {
    base_most = std::max(base_most, in.base_cost[p] = cost(in.base[p]));
    for (size_t q = p * in.cells(); q < (p + 1) * in.cells(); ++q) {
      if (in.product[q] >= 0) product_most = std::max(product_most, in.product_cost[q] = cost(in.product[q]));
    }
  }
  seen += cols;
  if (base_most > kLargestSum / base_terms || product_most > (kLargestSum - base_terms * base_most) / product_terms) {
    return no("costs whose sum may pass 2^53 - 1");
  }
  *out = std::move(in);
  *reason = "";
  *looked = seen;
  return true;
}

std::vector<double> assign_enum_point(const AssignInstance& in, const std::vector<Index>& choice) {
  const size_t cells = in.cells(), n = static_cast<size_t>(in.n);
  std::vector<double> x(static_cast<size_t>(model_cols(in.n)), 0.0);
  for (size_t a = 0; a < n; ++a) {
    const size_t p = a * n + static_cast<size_t>(choice[a]);
    x[in.base[p]] = 1.0;
    for (size_t e = 0; e < a; ++e) x[in.product[p * cells + e * n + static_cast<size_t>(choice[e])]] = 1.0;
  }
  return x;
}

std::vector<Index> assign_enum_choice(const AssignInstance& in, const std::vector<double>& x) {
  constexpr double kTol = 1e-6;
  const size_t n = static_cast<size_t>(in.n);
  if (x.size() != static_cast<size_t>(model_cols(in.n))) return {};
  std::vector<Index> choice(n, -1);
  uint32_t used = 0;
  for (size_t p = 0; p < in.cells(); ++p) {
    if (!(std::abs(x[in.base[p]] - 1.0) <= kTol)) continue;
    if (choice[p / n] >= 0 || (used >> (p % n) & 1)) return {};
    choice[p / n] = static_cast<Index>(p % n);
    used |= uint32_t{1} << (p % n);
  }
  if (used != (uint32_t{1} << n) - 1) return {};
  const std::vector<double> point = assign_enum_point(in, choice);
  for (size_t j = 0; j < x.size(); ++j) {
    if (!(std::abs(x[j] - point[j]) <= kTol)) return {};  // a NaN as well
  }
  return choice;
}

namespace {

class Enumeration {
 public:
  Enumeration(const AssignInstance& in, const AssignEnumOptions& options)
      : opt_(options), n_(static_cast<size_t>(in.n)), cells_(in.cells()), base_(in.base_cost), product_(in.product_cost) {
    take_out_least(in);
  }

  AssignEnumResult run() {
    r_.states = 1;
    r_.end = asked() ? AssignEnumEnd::Stopped : search();
    if (opt_.broken == 4 && r_.end == AssignEnumEnd::States && r_.has_point) r_.end = AssignEnumEnd::Complete;
    if (r_.end == AssignEnumEnd::Complete) lose("end");
    charge();
    return std::move(r_);
  }

 private:
  // The least cost of the base columns of each a, and of the products of each two a, is paid by every permutation. From
  // here on paid_[0] is the sum of these, and the tables hold what is left of the costs.
  void take_out_least(const AssignInstance& in) {
    for (size_t a = 0; a < n_; ++a) {
      const auto row = base_.begin() + static_cast<std::ptrdiff_t>(a * n_);
      const uint64_t least = *std::min_element(row, row + static_cast<std::ptrdiff_t>(n_));
      for (size_t b = 0; b < n_; ++b) row[static_cast<std::ptrdiff_t>(b)] -= least;
      paid_[0] += least;
      for (size_t e = 0; e < a; ++e) {
        uint64_t pair = UINT64_MAX;
        for_products(in, a, e, [&](uint64_t& c) { pair = std::min(pair, c); });
        for_products(in, a, e, [&](uint64_t& c) { c -= pair; });
        paid_[0] += pair;
      }
    }
    work::add(static_cast<long long>(cells_ * cells_));
    if (opt_.witness.size() == n_) {
      has_witness_ = true;
      witness_cost_ = paid_[0];
      for (size_t a = 0; a < n_; ++a) witness_cost_ += added(a, static_cast<size_t>(opt_.witness[a]), opt_.witness);
    }
  }
  // The products of a and an earlier e. Their costs are read at the later a's cell only (added()).
  template <class F>
  void for_products(const AssignInstance& in, size_t a, size_t e, F f) {
    for (size_t b = 0; b < n_; ++b) {
      for (size_t d = 0; d < n_; ++d) {
        const size_t k = (a * n_ + b) * cells_ + e * n_ + d;
        if (in.product[k] >= 0) f(product_[k]);
      }
    }
  }

  // What the choice of b for a adds to a partial permutation of the earlier ones.
  uint64_t added(size_t a, size_t b, const std::vector<Index>& choice) const {
    const size_t p = a * n_ + b;
    const uint64_t* c = &product_[p * cells_];
    uint64_t sum = base_[p];
    for (size_t e = 0; e < a; ++e) sum += c[e * n_ + static_cast<size_t>(choice[e])];
    return sum;
  }

  bool asked() const { return opt_.stop && opt_.stop(); }

  // A partial permutation is about four units of work (~1 ns, core/work.hpp) and an addition a third.
  void charge() {
    const long long w = 4 * r_.states + r_.additions / 3;
    work::add(w - charged_);
    charged_ = w;
  }

  void lose(const char* step) {
    if (has_witness_ && !r_.lost && (!r_.has_point || witness_cost_ < r_.cost)) r_.lost = step;
  }

  AssignEnumEnd search() {
    const uint32_t all = (uint32_t{1} << n_) - 1;
    std::array<uint32_t, AssignInstance::kMaxSize> open{};  // per a, the b still to be tried
    std::vector<Index> choice(n_, 0);
    const uint64_t raised = opt_.broken == 1 ? 1 : 0;
    uint32_t used = 0;
    size_t follows = 0;  // the first choices that are the witness's
    long long poll = AssignEnumOptions::kPoll;
    open[0] = all;
    for (size_t a = 0;;) {
      if (open[a] == 0) {
        if (a == 0) return AssignEnumEnd::Complete;
        --a;
        used ^= uint32_t{1} << choice[a];
        follows = std::min(follows, a);
        continue;
      }
      const size_t b = static_cast<size_t>(std::countr_zero(open[a]));
      open[a] &= open[a] - 1;
      if (r_.states >= opt_.states) return AssignEnumEnd::States;
      ++r_.states;
      r_.additions += static_cast<long long>(a);
      if (--poll <= 0) {
        poll = AssignEnumOptions::kPoll;
        charge();
        if (asked()) return AssignEnumEnd::Stopped;
      }
      const bool on_witness = has_witness_ && follows == a && static_cast<size_t>(opt_.witness[a]) == b;
      const uint64_t paid = paid_[a] + added(a, b, choice);
      if (r_.has_point && paid + raised >= r_.cost) {
        if (on_witness) lose("bound");
        continue;
      }
      choice[a] = static_cast<Index>(b);
      if (a + 1 == n_) {
        if (opt_.accept && !opt_.accept(choice, paid)) return AssignEnumEnd::Refused;
        r_.has_point = true;
        r_.cost = paid;
        r_.choice = choice;
        charge();
        if (asked()) return AssignEnumEnd::Stopped;
        continue;
      }
      if (on_witness) follows = a + 1;
      used |= uint32_t{1} << b;
      ++a;
      paid_[a] = paid;
      open[a] = all & ~used;
    }
  }

  const AssignEnumOptions& opt_;
  const size_t n_, cells_;
  std::vector<uint64_t> base_, product_;  // AssignInstance's costs less the least of their groups
  std::array<uint64_t, AssignInstance::kMaxSize> paid_{};  // per a, the cost of the choices before it
  AssignEnumResult r_;
  long long charged_ = 0;
  bool has_witness_ = false;
  uint64_t witness_cost_ = 0;
};

}  // namespace

AssignEnumResult assign_enum_search(const AssignInstance& in, const AssignEnumOptions& options) {
  return Enumeration(in, options).run();
}

AssignEnumAttempt assign_enum_solve(const Model& model, const SolverParams& params, const std::vector<double>& start,
                                    const Timer& timer, const Logger& log,
                                    const std::function<void(const std::vector<double>&, double)>& found,
                                    AssignEnumRecord* record) {
  const int mode = assign_enum_mode(), broken = assign_enum_break();
  const long long work_start = work::now();
  AssignEnumAttempt out;
  out.work_limit = params.work_limit;
  record->attempts = record->early_rejects = 1;
  // What the attempt has no answer for goes to the ordinary solve, by name.
  const char* reason = !start.empty()                ? "a start is given"
                       : std::getenv("MILP_CUTOFF") ? "MILP_CUTOFF is set"
                       : params.presolve && (std::getenv("MILP_PRESOLVE_ONLY") || std::getenv("MILP_PRESOLVE_DUMP") ||
                                             std::getenv("MILP_PRESOLVE_CHECK")) ? "a tool of the presolve is asked for"
                       : params.duals >= 2    ? "duals are asked for"
                       : params.node_limit >= 0 ? "a node limit, which partial permutations have no count in"
                                                : "";
  if (*reason) {
    log.log(recogniser_level("MILP_ASSIGN_ENUM", false), "Assignment enumeration (MILP_ASSIGN_ENUM=%d): not tried: %s\n",
            mode, reason);
    return out;
  }
  ++g_looked;
  const Timer reading;
  AssignInstance in;
  long long looked = 0;
  bool eligible = assign_enum_read(model, &in, &reason, &looked, broken);
  work::add(looked);
  record->scan_s = reading.elapsed();
  record->work = work::now() - work_start;
  if (eligible) {
    record->early_rejects = 0, record->recognized = 1;
    // The tables again for the enumeration, and a point with its rows' sums. The memory limit as the search reads it:
    // deterministic mode by what the solve holds, not by what is resident.
    record->peak_scratch_bytes = 2 * in.bytes() + static_cast<long long>(sizeof(double)) * (model.num_cols() + model.num_rows());
    const long long limit = static_cast<long long>(params.mem_limit_mb) * (1LL << 20) / 20 * 19;
    if (record->peak_scratch_bytes > limit - (params.deterministic ? 0 : resident_bytes())) {
      eligible = false;
      reason = "not enough memory";
      record->budget_exhausted = record->fallbacks = 1;
    }
  }
  log.log(recogniser_level("MILP_ASSIGN_ENUM", record->recognized > 0),
          "Assignment enumeration (MILP_ASSIGN_ENUM=%d): %s%s; %lld rows, columns and entries looked at in %.1f us\n",
          mode, eligible ? "a fully linked assignment of " : "not tried: ",
          eligible ? std::to_string(in.n).c_str() : reason, looked, 1e6 * record->scan_s);
  if (!eligible) return out;

  const Timer searching;
  ++g_tried;
  AssignEnumOptions options;
  options.broken = broken;
  if (const long long n = assign_enum_debug_states(); n > 0) options.states = n;
  // A known point of the model as read: without presolve MILP_DEBUG_SOL's is one too.
  const char* debug_point = std::getenv("MILP_DEBUG_SOL_ORIG");
  if (!debug_point && !params.presolve) debug_point = std::getenv("MILP_DEBUG_SOL");
  if (debug_point) {
    const std::vector<double> x = read_point(debug_point);
    options.witness = assign_enum_choice(in, x);
    if (options.witness.empty() && x.size() == static_cast<size_t>(model.num_cols()) && model.violation(x).max() <= 1e-6) {
      log.log(0, "DEBUG-SOL: the debug point is cut off by the assignment enumeration's reading of the model\n");
    }
  }
  // The limits of the solve, in the search's order.
  Status stopped = Status::Unknown;
  const double work_limit = params.deterministic && params.work_limit >= 0.0 ? params.work_limit : kInf;
  options.stop = [&] {
    stopped = interrupted()                          ? Status::Interrupted
              : timer.elapsed() >= params.time_limit ? Status::TimeLimit
              : static_cast<double>(work::now() - work_start) >= work_limit ? Status::IterationLimit
                                                                            : Status::Unknown;
    return stopped != Status::Unknown;
  };
  const char* refused = "";
  std::vector<double> best;  // the best permutation's point and its cost
  double objective = kInf;
  options.accept = [&](const std::vector<Index>& choice, uint64_t cost) {
    std::vector<double> x = assign_enum_point(in, choice);
    work::add(2LL * model.num_cols() + model.num_rows() + model.A.nnz());
    const double value = model.objective_value(x);
    if (broken != 2 && model.violation(x).max() != 0.0) refused = ": a permutation that misses the model's rows";
    if (broken != 3 && value != static_cast<double>(cost)) refused = ": a permutation of another cost";
    if (*refused) return false;
    best = std::move(x);
    objective = value;
    found(best, objective);
    return true;
  };
  const AssignEnumResult s = assign_enum_search(in, options);
  if (s.lost) log.log(0, "DEBUG-SOL: the debug point is cut off by the assignment enumeration's %s\n", s.lost);
  const char* end = "";
  switch (s.end) {
    case AssignEnumEnd::Complete: ++g_proven, end = "every permutation enumerated, the best is optimal"; break;
    case AssignEnumEnd::States: ++g_capped, end = "the cap on partial permutations, the ordinary solve goes on"; break;
    case AssignEnumEnd::Stopped: ++g_stopped, end = to_string(stopped); break;
    case AssignEnumEnd::Refused: ++g_refused, end = "nothing is concluded, the ordinary solve goes on"; break;
  }
  char value[40] = "none";
  if (s.has_point) std::snprintf(value, sizeof value, "%.17g", objective);
  record->action_s = searching.elapsed();
  record->work = work::now() - work_start;
  record->accepted = s.end == AssignEnumEnd::Complete;
  record->constructed = s.has_point;
  record->budget_exhausted = s.end == AssignEnumEnd::States;
  record->fallbacks = s.end == AssignEnumEnd::States || s.end == AssignEnumEnd::Refused;
  log.log(1, "Assignment enumeration: %s%s; best %s, %lld partial permutations, %lld additions, %.3g s\n", end, refused,
          value, s.states, s.additions, record->action_s);
  if (record->fallbacks) {
    // Nothing is proven. The best point holds the model, as a start of the caller's would have to.
    if (is_finite(work_limit)) out.work_limit = std::max(0.0, work_limit - static_cast<double>(record->work));
    out.point = std::move(best);
    return out;
  }
  SolveResult r;
  r.status = s.end == AssignEnumEnd::Complete ? Status::Optimal : stopped;
  if (s.has_point) {
    r.has_solution = true;
    r.objective = objective;
    if (s.end == AssignEnumEnd::Complete) r.bound = r.stats.root_bound = objective;
    r.x = std::move(best);
  }
  r.stats.time = timer.elapsed();
  out.answer = std::move(r);
  return out;
}

}  // namespace milp
