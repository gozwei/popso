#include "milp/solver/argmin_weights.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <utility>

#include "milp/core/interrupt.hpp"
#include "milp/core/memory.hpp"
#include "milp/core/sparse.hpp"
#include "milp/core/work.hpp"
#include "milp/lp/simplex.hpp"
#include "milp/solver/recogniser_log.hpp"

namespace milp {

namespace {

std::atomic<long long> g_looked{0}, g_tried{0}, g_complete{0}, g_capped{0}, g_stopped{0};

constexpr size_t kMaxWeights = ArgminInstance::kMaxWeights;
constexpr double kUnit = 0x1p-53;  // of rounding

std::vector<double> read_point(const char* file) {
  std::vector<double> x;
  if (std::FILE* fp = std::fopen(file, "r")) {
    double v;
    while (std::fscanf(fp, "%lf", &v) == 1) x.push_back(v);
    std::fclose(fp);
  }
  return x;
}

// Whether a - b <= u, for doubles as they are.
bool difference_within(double a, double b, double u) {
  const double d = a - b, bb = a - d;
  const double lost = (a - (d + bb)) + (bb - b);  // a - b is d + lost
  return d < u || (d == u && lost <= 0.0);
}

// Weights with what rounding or an LP's tolerance put outside taken back.
void clean(std::vector<double>& w) {
  double sum = 0.0;
  for (double& v : w) sum += v = v > 0.0 ? v : 0.0;
  if (sum > 0.0) {
    for (double& v : w) v = std::min(1.0, v / sum);
  }
}

}  // namespace

int argmin_weights_mode() {
  const char* v = std::getenv("MILP_ARGMIN_WEIGHTS");
  return !v || !*v ? 2 : std::clamp(std::atoi(v), 0, 2);  // 2 by default since T-0993
}

int argmin_weights_break() {
  const char* v = std::getenv("MILP_DEBUG_ARGMIN_WEIGHTS");
  return !v || !*v ? 0 : std::atoi(v);
}

long long argmin_weights_debug_regions() {
  const char* v = std::getenv("MILP_DEBUG_ARGMIN_WEIGHTS_REGIONS");
  return !v || !*v ? 0 : std::max(0LL, std::atoll(v));
}

ArgminCounts argmin_weights_counts() {
  return {g_looked.load(), g_tried.load(), g_complete.load(), g_capped.load(), g_stopped.load()};
}

int64_t ArgminInstance::total() const { return std::accumulate(gain.begin(), gain.end(), int64_t{0}); }

long long ArgminInstance::bytes() const {
  return static_cast<long long>((value.size() + size.size() + gap.size()) * sizeof(double) + gain.size() * sizeof(int64_t) +
                                (first.size() + marked.size() + w.size() + z.size() + p.size() + m.size()) * sizeof(Index));
}

bool ArgminInstance::measure() {
  const size_t n = static_cast<size_t>(days());
  size.assign(n, 0.0);
  double largest = 0.0, least = kInf;
  for (size_t t = 0; t < n; ++t) {
    for (size_t i = 0; i < k(); ++i) size[t] = std::max(size[t], std::abs(value[t * k() + i]));
    largest = std::max(largest, size[t]);
    least = std::min(least, gap[t]);
  }
  tolerance = std::min(kArgminTol, 1e-3 * least);
  return 4.0 * argmin_weights_margin(largest, largest, least) <= tolerance;
}

std::vector<int64_t> argmin_weights_units(const std::vector<double>& gain, int* exponent) {
  double sum = 0.0;
  for (const double g : gain) sum += g;
  std::vector<int64_t> units(gain.size(), 0);
  *exponent = 0;
  if (!(sum > 0.0)) return units;
  // The sum is below 2^(ilogb + 1), so the units add up to less than 2^61, and one more for each that is rounded up.
  *exponent = std::ilogb(sum) + 1 - 61;
  for (size_t g = 0; g < gain.size(); ++g) units[g] = static_cast<int64_t>(std::ceil(std::ldexp(gain[g], -*exponent)));
  return units;
}

bool argmin_weights_read(const Model& model, ArgminInstance* out, const char** reason, long long* looked) {
  long long seen = 0;
  auto no = [&](const char* why) {
    *reason = why;
    *looked = seen;
    return false;
  };
  // With T days: 2 T + G + k columns, 4 T + G + 1 rows; per day 9 entries beside its equation, which has 1 to k + 1.
  const long long cols = model.num_cols(), rows = model.num_rows(), nnz = model.A.nnz();
  long long days = -1, groups = -1, weights = -1;
  auto fits = [&](long long k) {
    groups = 2 * cols - rows + 1 - 2 * k;
    days = (cols - groups - k) / 2;
    weights = k;
    return groups >= 1 && cols - groups - k >= 0 && (cols - groups - k) % 2 == 0 && days >= 2 * groups &&
           nnz >= 10 * days + k && nnz <= (10 + k) * days + k;
  };
  bool any = false;
  for (long long k = ArgminInstance::kMinWeights; k <= ArgminInstance::kMaxWeights && !any; ++k) any = fits(k);
  if (!any) return no("not the numbers of columns, rows and entries of groups of values over 2 to 8 weights");
  if (model.obj_offset != 0.0) return no("an objective constant");
  if (!model.objectives.empty() || model.has_quadratic() || model.has_quadratic_rows() || model.has_logical()) {
    return no("not a linear model with one objective");
  }
  const Index n = model.num_cols(), m = model.num_rows();
  std::vector<Index> day_of(static_cast<size_t>(n), -1);  // of a z, then of a P as well
  std::vector<Index> z;
  for (Index j = 0; j < n; ++j) {
    ++seen;
    if (!is_integral_type(model.col_type[j])) continue;
    if (static_cast<long long>(z.size()) >= cols / 2) return no("another number of integer columns");
    day_of[j] = static_cast<Index>(z.size());
    z.push_back(j);
  }
  any = false;
  for (long long k = ArgminInstance::kMinWeights; k <= ArgminInstance::kMaxWeights && !any; ++k) {
    any = fits(k) && days == static_cast<long long>(z.size());
  }
  if (!any) return no("another number of integer columns");
  const size_t T = static_cast<size_t>(days), G = static_cast<size_t>(groups), K = static_cast<size_t>(weights);

  // The columns' own data. A continuous column has no cost; the bounds of the P and M are compared with their values below.
  const double sense = model.sense == ObjSense::Minimize ? -1.0 : 1.0;
  long long costs = 0;
  for (Index j = 0; j < n; ++j) {
    ++seen;
    const double c = model.obj[j];
    if (day_of[j] < 0) {
      if (c != 0.0) return no("a continuous column with a cost");
      continue;
    }
    if (!(model.col_lb[j] == 0.0 && model.col_ub[j] == 1.0)) return no("an integer column whose bounds are not 0 and 1");
    if (c == 0.0) continue;
    if (!is_finite(c) || !(sense * c > 0.0)) return no("a cost that does not reward its day");
    ++costs;
  }
  if (costs == 0) return no("no costs");

  const SparseMatrix byrow = model.A.transpose();
  seen += nnz;
  auto length = [&](Index j) { return model.A.end(j) - model.A.begin(j); };
  // The two rows of each binary: they name its P and M, and which of smallest and largest it is.
  struct Day {
    Index p = -1, m = -1;
    double on = 0.0, off = 0.0;  // u and e
    bool ordered = false, defined = false, covered = false;
  };
  std::vector<Day> day(T);
  std::vector<Index> cover, rest;  // rows of integer columns only, and without any
  double sign = 0.0;
  for (Index i = 0; i < m; ++i) {
    ++seen;
    const Index begin = byrow.begin(i), end = byrow.end(i);
    if (end == begin) return no("an empty row");
    Index integers = 0;
    for (Index e = begin; e < end; ++e) {
      ++seen;
      if (e > begin && byrow.index[e] == byrow.index[e - 1]) return no("two entries of a column in one row");
      if (byrow.value[e] == 0.0) return no("an entry of 0");
      integers += day_of[byrow.index[e]] >= 0;
    }
    if (integers == 0 || integers == end - begin) {
      (integers == 0 ? rest : cover).push_back(i);
      continue;
    }
    if (integers != 1 || end - begin != 3) return no("a row of integer and continuous columns that is not one of a day's two");
    const double lb = model.row_lb[i], ub = model.row_ub[i];
    if (is_finite(lb) == is_finite(ub)) return no("a day's row with no side or with two");
    // Written as a z + plus - minus >= a.
    const double turn = is_finite(lb) ? 1.0 : -1.0;
    double a = 0.0;
    Index zc = -1, plus = -1, minus = -1;
    for (Index e = begin; e < end; ++e) {
      const Index j = byrow.index[e];
      const double v = turn * byrow.value[e];
      if (day_of[j] >= 0) {
        zc = j, a = v;
      } else if (v == 1.0 && plus < 0) {
        plus = j;
      } else if (v == -1.0 && minus < 0) {
        minus = j;
      } else {
        return no("a day's row that is not on the difference of two columns");
      }
    }
    if ((turn > 0.0 ? lb : -ub) != a || !is_finite(a)) return no("a day's row whose side is not the entry of its binary");
    // P has four entries, M three for each of two or more days.
    const bool p_first = length(plus) == 4;
    const Index p = p_first ? plus : minus, mc = p_first ? minus : plus;
    if (length(p) != 4 || length(mc) < 6) return no("a day's row without a value and a smallest value");
    const double s = (a > 0.0) == p_first ? 1.0 : -1.0;
    if (sign == 0.0) sign = s;
    if (s != sign) return no("smallest and largest values in one model");
    Day& d = day[static_cast<size_t>(day_of[zc])];
    if (d.p >= 0 && (d.p != p || d.m != mc)) return no("a binary of two values");
    double& side = a > 0.0 ? d.off : d.on;
    if (side != 0.0) return no("two rows of one kind for a day");
    d.p = p, d.m = mc;
    side = std::abs(a);
  }
  std::vector<Index> group_of(static_cast<size_t>(n), -1);  // of an M
  for (size_t t = 0; t < T; ++t) {
    ++seen;
    const Day& d = day[t];
    if (d.on == 0.0 || d.off == 0.0) return no("a binary without its two rows");
    if (day_of[d.p] >= 0) return no("a value of two binaries");
    day_of[d.p] = static_cast<Index>(t);
    group_of[d.m] = 0;
  }
  // From here on the kinds of the columns are known: z and P by day_of, M by group_of, and the weights are the others.
  std::vector<Index> smallest, w, weight_of(static_cast<size_t>(n), -1);
  for (Index j = 0; j < n; ++j) {
    ++seen;
    if (group_of[j] >= 0 && day_of[j] >= 0) return no("a column that is a value and a smallest one");
    if (group_of[j] >= 0) {
      group_of[j] = static_cast<Index>(smallest.size());
      smallest.push_back(j);
    } else if (day_of[j] < 0) {
      if (w.size() == K) return no("more weights than the model's numbers allow");
      if (!(model.col_lb[j] == 0.0 && model.col_ub[j] >= 1.0)) return no("a weight whose bounds cut the simplex");
      weight_of[j] = static_cast<Index>(w.size());
      w.push_back(j);
    }
  }
  if (smallest.size() != G || w.size() != K) return no("another number of groups or weights");

  ArgminInstance in;
  in.weights = static_cast<Index>(K);
  in.sign = sign;
  std::vector<double> value(T * K, 0.0);
  bool simplex = false;
  for (const Index i : rest) {
    ++seen;
    const Index begin = byrow.begin(i), end = byrow.end(i);
    const double lb = model.row_lb[i], ub = model.row_ub[i];
    if (lb != ub) {  // M <= P
      if (is_finite(lb) == is_finite(ub) || (is_finite(lb) ? lb : ub) != 0.0) return no("an inequality that is not between two columns");
      if (end - begin != 2) return no("an inequality that is not between two columns");
      const double turn = is_finite(lb) ? sign : -sign;
      const Index a = byrow.index[begin], b = byrow.index[begin + 1];
      const bool p_first = day_of[a] >= 0;
      const Index p = p_first ? a : b, mc = p_first ? b : a;
      if (day_of[p] < 0 || group_of[mc] < 0) return no("an inequality that is not between a value and a smallest one");
      Day& d = day[static_cast<size_t>(day_of[p])];
      const double vp = turn * byrow.value[p_first ? begin : begin + 1], vm = turn * byrow.value[p_first ? begin + 1 : begin];
      if (d.p != p || d.m != mc || !(vp > 0.0) || vm != -vp) return no("a value held against the wrong smallest one");
      if (d.ordered) return no("two rows of one kind for a day");
      d.ordered = true;
      continue;
    }
    Index p = -1;
    double pv = 0.0;
    for (Index e = begin; e < end; ++e) {
      const Index j = byrow.index[e];
      if (group_of[j] >= 0) return no("an equation with a smallest value");
      if (day_of[j] < 0) continue;
      if (p >= 0) return no("an equation of two values");
      p = j, pv = byrow.value[e];
    }
    if (p < 0) {
      if (simplex) return no("two equations of the weights");
      if (!(std::abs(lb) == 1.0) || end - begin != static_cast<Index>(K)) return no("an equation of the weights that is not their sum");
      for (Index e = begin; e < end; ++e) {
        if (byrow.value[e] != lb) return no("an equation of the weights that is not their sum");
      }
      simplex = true;
      continue;
    }
    if (lb != 0.0) return no("a value with a constant");
    if (end - begin > 1 && std::abs(pv) != 1.0) return no("a value whose own entry is not 1");
    Day& d = day[static_cast<size_t>(day_of[p])];
    if (d.defined) return no("a value with two equations");
    d.defined = true;
    for (Index e = begin; e < end; ++e) {
      ++seen;
      const Index i2 = weight_of[byrow.index[e]];
      if (i2 < 0) continue;
      if (!is_finite(byrow.value[e])) return no("an entry that is not finite");
      value[static_cast<size_t>(day_of[p]) * K + static_cast<size_t>(i2)] = -pv * sign * byrow.value[e];
    }
  }
  if (!simplex) return no("no equation of the weights");

  // The groups, their days in the order of the binaries.
  std::vector<Index> count(G, 0);
  for (const Day& d : day) {
    if (!d.ordered) return no("a smallest value that is not held below all of its group's");
    if (!d.defined) return no("a value without an equation");
    ++count[static_cast<size_t>(group_of[d.m])];
  }
  std::vector<char> has_cover(G, 0);
  for (const Index i : cover) {
    const Index begin = byrow.begin(i), end = byrow.end(i);
    const double lb = model.row_lb[i], ub = model.row_ub[i];
    const double one = is_finite(lb) ? 1.0 : -1.0;
    if (!((lb == 1.0 && ub == kInf) || (ub == -1.0 && lb == -kInf))) return no("a row of binaries that is not a covering row");
    const Index g = group_of[day[static_cast<size_t>(day_of[byrow.index[begin]])].m];
    if (has_cover[static_cast<size_t>(g)]) return no("two covering rows of one group");
    has_cover[static_cast<size_t>(g)] = 1;
    if (end - begin != count[static_cast<size_t>(g)]) return no("a covering row that is not over one group");
    for (Index e = begin; e < end; ++e) {
      ++seen;
      Day& d = day[static_cast<size_t>(day_of[byrow.index[e]])];
      if (byrow.value[e] != one || group_of[d.m] != g) return no("a covering row that is not over one group");
      d.covered = true;
    }
  }
  in.first.assign(G + 1, 0);
  for (size_t g = 0; g < G; ++g) {
    if (!has_cover[g]) return no("a group without a covering row");
    if (count[g] < 2) return no("a group of one day");
    in.first[g + 1] = in.first[g] + count[g];
  }
  std::vector<Index> next(in.first.begin(), in.first.end() - 1);
  in.value.resize(T * K), in.gap.resize(T), in.z.resize(T), in.p.resize(T);
  in.marked.assign(G, -1);
  std::vector<double> gain(G, 0.0), most(T, 0.0);  // most: u
  for (size_t t = 0; t < T; ++t) {
    const size_t g = static_cast<size_t>(group_of[day[t].m]);
    const size_t at = static_cast<size_t>(next[g]++);
    for (size_t i = 0; i < K; ++i) in.value[at * K + i] = value[t * K + i];
    in.gap[at] = day[t].off, most[at] = day[t].on;
    in.z[at] = z[t], in.p[at] = day[t].p;
    const double c = model.obj[z[t]];
    if (c == 0.0) continue;
    if (in.marked[g] >= 0) return no("two costs in a group");
    in.marked[g] = static_cast<Index>(at);
    gain[g] = sense * c;
  }
  in.gain = argmin_weights_units(gain, &in.exponent);
  in.w = std::move(w), in.m = std::move(smallest);
  if (!in.measure()) return no("a gap too small for the size of the values");
  // Values over the simplex lie between their least and largest entry, the smallest one likewise over the group; and P - M is
  // largest at a corner. So these bounds and constants cut off nothing.
  for (size_t g = 0; g < G; ++g) {
    const size_t begin = static_cast<size_t>(in.first[g]), end = static_cast<size_t>(in.first[g + 1]);
    std::array<double, kMaxWeights> low;
    low.fill(kInf);
    double least = kInf, largest = -kInf;
    auto holds = [&](Index col, double lo, double hi) {
      return sign > 0.0 ? model.col_lb[col] <= lo && model.col_ub[col] >= hi : model.col_lb[col] <= -hi && model.col_ub[col] >= -lo;
    };
    for (size_t t = begin; t < end; ++t) {
      double lo = kInf, hi = -kInf;
      for (size_t i = 0; i < K; ++i) {
        const double v = in.value[t * K + i];
        lo = std::min(lo, v), hi = std::max(hi, v), low[i] = std::min(low[i], v);
      }
      if (!holds(in.p[t], lo, hi)) return no("a value whose bounds can cut");
      least = std::min(least, lo), largest = std::max(largest, hi);
    }
    if (!holds(in.m[g], least, largest)) return no("a smallest value whose bounds can cut");
    for (size_t t = begin; t < end; ++t) {
      for (size_t i = 0; i < K; ++i) {
        ++seen;
        if (!difference_within(in.value[t * K + i], low[i], most[t])) return no("a constant that can cut a day that is not chosen");
      }
    }
  }
  *out = std::move(in);
  *reason = "";
  *looked = seen;
  return true;
}

namespace {

// sum_i R_ti v_i
inline double value_at(const ArgminInstance& in, size_t t, const double* v) {
  const size_t k = in.k();
  const double* r = &in.value[t * k];
  double sum = 0.0;
  for (size_t i = 0; i < k; ++i) sum += r[i] * v[i];
  return sum;
}

}  // namespace

int64_t argmin_weights_value(const ArgminInstance& in, const std::vector<double>& w, std::vector<Index>* failed, size_t most) {
  failed->clear();
  int64_t sum = 0;
  std::vector<double> value;
  for (size_t g = 0; g < static_cast<size_t>(in.groups()); ++g) {
    const size_t begin = static_cast<size_t>(in.first[g]), end = static_cast<size_t>(in.first[g + 1]);
    value.resize(end - begin);
    double low = kInf;
    for (size_t t = begin; t < end; ++t) low = std::min(low, value[t - begin] = value_at(in, t, w.data()));
    bool fails = false;
    for (size_t t = begin; t < end; ++t) {
      const double d = value[t - begin] - low;
      fails |= d > in.tolerance && d < in.gap[t] - in.tolerance;
    }
    if (fails && failed->size() < most) failed->push_back(static_cast<Index>(g));
    if (in.marked[g] >= 0 && value[static_cast<size_t>(in.marked[g]) - begin] - low <= in.tolerance) sum += in.gain[g];
  }
  work::add(static_cast<long long>(in.days()) * (in.weights + 2));
  return sum;
}

std::vector<double> argmin_weights_point(const ArgminInstance& in, const std::vector<double>& w, Index cols) {
  std::vector<double> x(static_cast<size_t>(cols), 0.0);
  auto set = [&](Index j, double v) { x[static_cast<size_t>(j)] = v == 0.0 ? 0.0 : v; };  // no -0
  for (size_t i = 0; i < in.k(); ++i) set(in.w[i], w[i]);
  for (size_t g = 0; g < static_cast<size_t>(in.groups()); ++g) {
    const size_t begin = static_cast<size_t>(in.first[g]), end = static_cast<size_t>(in.first[g + 1]);
    double low = kInf;
    for (size_t t = begin; t < end; ++t) low = std::min(low, value_at(in, t, w.data()));
    set(in.m[g], in.sign * low);
    for (size_t t = begin; t < end; ++t) {
      const double v = value_at(in, t, w.data());
      set(in.p[t], in.sign * v);
      if (v - low <= in.tolerance) x[static_cast<size_t>(in.z[t])] = 1.0;
    }
  }
  return x;
}

namespace {

// An LP is tried where a region is this many cuts old without having lost a group, beside every region that it could close.
constexpr int kPatience = 4;
constexpr double kTauTol = 1e-9;  // of the LP, whose rows have a largest entry of 1

class RegionSearch {
 public:
  RegionSearch(const ArgminInstance& in, const ArgminOptions& options)
      : in_(in), opt_(options), k_(in.k()), groups_(static_cast<size_t>(in.groups())), words_((groups_ + 63) / 64),
        work_start_(work::now()), is_hard_(groups_, 0) {
    if (opt_.witness.size() == k_) {
      std::vector<Index> failed;
      witness_value_ = argmin_weights_value(in_, opt_.witness, &failed);
      has_witness_ = failed.empty();
    }
  }

  ArgminResult run() {
    Region root;
    root.v.assign(k_ * k_, 0.0);
    for (size_t i = 0; i < k_; ++i) root.v[i * k_ + i] = 1.0;
    root.on.assign(words_, 0);
    for (size_t g = 0; g < groups_; ++g) {
      if (in_.marked[g] >= 0) root.on[g / 64] |= uint64_t{1} << (g % 64);
    }
    root.bound = in_.total();
    add(std::move(root), 0);
    note_loss();
    while (!open_.empty() && open_.front().bound > best_) {
      if (opt_.stop && opt_.stop()) {
        r_.end = ArgminEnd::Stopped;
        break;
      }
      if (r_.regions >= opt_.regions || work::now() - work_start_ >= opt_.work || bytes() > opt_.bytes) {
        r_.end = ArgminEnd::Cap;
        break;
      }
      ++r_.regions;
      std::pop_heap(open_.begin(), open_.end(), Later{});
      Region region = std::move(open_.back());
      open_.pop_back();
      if (holds_witness(region)) --holders_;
      look_into(region);
      note_loss();
    }
    r_.bound = std::max(best_, tiny_bound_);
    if (r_.end != ArgminEnd::Complete) {
      if (!open_.empty()) r_.bound = std::max(r_.bound, open_.front().bound);
    } else if (tiny_bound_ > best_) {
      r_.end = ArgminEnd::Cap;
    }
    if (opt_.broken == 4 && r_.end == ArgminEnd::Cap) {
      r_.end = ArgminEnd::Complete;
      r_.bound = best_;
      step_ = "cap";
      if (has_witness_ && best_ < witness_value_ && !r_.lost) r_.lost = step_;
    }
    r_.hard = static_cast<long long>(hard_.size());
    return std::move(r_);
  }

 private:
  struct Region {
    int64_t bound = 0;
    long long id = 0;
    int since = 0;         // cuts since a group was lost or an LP solved
    bool apart = false;    // the groups of `on` are proven not to hold all at once
    bool watched = false;  // the witness lies in it
    std::vector<double> v;      // corner c, weight i at c k + i
    std::vector<uint64_t> on;   // the groups whose marked day can be the smallest
  };
  struct Later {  // the highest bound first; of equal ones the one made last, which is the smallest region more often
    bool operator()(const Region& a, const Region& b) const { return a.bound != b.bound ? a.bound < b.bound : a.id < b.id; }
  };

  long long bytes() const {
    return static_cast<long long>(open_.size() * (sizeof(Region) + k_ * k_ * sizeof(double) + words_ * sizeof(uint64_t) + 32));
  }
  size_t begin(size_t g) const { return static_cast<size_t>(in_.first[g]); }
  size_t end(size_t g) const { return static_cast<size_t>(in_.first[g + 1]); }
  double margin(size_t t, size_t s, double e) const { return argmin_weights_margin(in_.size[t], in_.size[s], e); }
  template <class Visit>
  void each(const std::vector<uint64_t>& on, Visit visit) const {
    for (size_t word = 0; word < words_; ++word) {
      for (uint64_t bits = on[word]; bits; bits &= bits - 1) visit(word * 64 + static_cast<size_t>(std::countr_zero(bits)));
    }
  }

  // Whether the marked day of g can be the smallest somewhere in the region. fresh: the corner that is not one of the region
  // it was cut from, where g was possible.
  bool possible(size_t g, const std::vector<double>& v, size_t fresh) const {
    const size_t m = static_cast<size_t>(in_.marked[g]);
    std::array<double, kMaxWeights> at;
    for (size_t c = 0; c < k_; ++c) at[c] = value_at(in_, m, &v[c * k_]);
    long long looked = 0;
    bool can = true;
    for (size_t t = begin(g); t < end(g) && can; ++t) {
      if (t == m) continue;
      ++looked;
      const double e = in_.gap[t], safe = margin(t, m, e), below_by = opt_.broken == 1 ? 0.0 : safe;
      const double d = value_at(in_, t, &v[fresh * k_]) - at[fresh];
      const bool below = d < -below_by, between = d > safe && d < e - safe;
      if (!below && !between) continue;
      bool all = true;
      if (!(between && opt_.broken == 5)) {
        for (size_t c = 0; c < k_ && all; ++c) {
          if (c == fresh) continue;
          ++looked;
          const double dc = value_at(in_, t, &v[c * k_]) - at[c];
          all = below ? dc < -below_by : dc > safe && dc < e - safe;
        }
      }
      can = !all;
    }
    work::add((looked + static_cast<long long>(k_)) * static_cast<long long>(k_));
    return can;
  }

  // The values of all days of g at all corners, by day, into at_; low_: the smallest at each corner; returns the day that is
  // smallest at the centre, counted from the group's first.
  size_t corners_of(size_t g, const std::vector<double>& v) {
    const size_t days = end(g) - begin(g);
    at_.resize(days * k_);
    low_.fill(kInf);
    size_t center = 0;
    double least = kInf;
    for (size_t t = 0; t < days; ++t) {
      double sum = 0.0;
      for (size_t c = 0; c < k_; ++c) {
        const double p = at_[t * k_ + c] = value_at(in_, begin(g) + t, &v[c * k_]);
        low_[c] = std::min(low_[c], p);
        sum += p;
      }
      if (sum < least) least = sum, center = t;
    }
    work::add(static_cast<long long>(days * k_ * (k_ + 1)));
    return center;
  }
  double largest(size_t g) const {
    return *std::max_element(in_.size.begin() + static_cast<std::ptrdiff_t>(begin(g)),
                             in_.size.begin() + static_cast<std::ptrdiff_t>(end(g)));
  }

  // Whether some day of g is never the smallest in the region and never its gap above that. Only for groups that made a point
  // fail: most never do.
  bool dead(size_t g, const std::vector<double>& v) {
    const size_t s = corners_of(g, v), days = end(g) - begin(g);
    const double size = largest(g);
    for (size_t t = 0; t < days; ++t) {
      const double e = in_.gap[begin(g) + t], safe = argmin_weights_margin(size, size, e);
      bool all = t != s;
      for (size_t c = 0; c < k_ && all; ++c) {
        const double p = at_[t * k_ + c];
        all = p - at_[s * k_ + c] > safe && p - low_[c] < e - safe;
      }
      if (all) return true;
    }
    return false;
  }
  bool dead(const std::vector<double>& v) {
    if (!opt_.dead) return false;
    for (const size_t g : hard_) {
      if (dead(g, v)) {
        ++r_.dead;
        return true;
      }
    }
    return false;
  }

  // A region made: its groups and its bound, and into the open ones if it can still hold something better.
  void add(Region&& region, size_t fresh) {
    region.id = ++made_;
    if (has_witness_) region.watched = contains(region.v, opt_.witness);
    int64_t sum = 0;
    bool lost = false;
    std::vector<uint64_t> on = region.on;
    each(region.on, [&](size_t g) {
      if (possible(g, region.v, fresh)) {
        sum += in_.gain[g];
      } else {
        on[g / 64] &= ~(uint64_t{1} << (g % 64));
        lost = true;
      }
    });
    region.on = std::move(on);
    if (lost) region.since = 0, region.apart = false;
    set_bound(region, sum, "test for impossible groups");
    if (region.bound > best_ && dead(region.v)) set_bound(region, -1, "test for dead regions");
    keep(std::move(region));
  }
  void set_bound(Region& region, int64_t bound, const char* step) {
    if (bound >= region.bound) return;
    if (holds_witness(region) && bound < witness_value_) step_ = step;
    region.bound = bound;
  }
  void keep(Region&& region) {
    if (opt_.look) opt_.look(region.v, region.bound);
    if (region.bound <= best_) return;
    if (holds_witness(region)) ++holders_;
    open_.push_back(std::move(region));
    std::push_heap(open_.begin(), open_.end(), Later{});
    r_.peak_bytes = std::max(r_.peak_bytes, bytes());
  }

  void look_into(Region& region) {
    center(region);
    if (region.bound <= best_) return;
    int64_t sum = 0, least = INT64_MAX;
    each(region.on, [&](size_t g) {
      sum += in_.gain[g];
      least = std::min(least, in_.gain[g]);
    });
    if (least == INT64_MAX) least = sum + 1;  // no group left: it is about any solution at all
    if (opt_.lp && !region.apart && (sum - least <= best_ || region.since >= kPatience)) {
      const int64_t before = region.bound;
      probe(region, sum);
      region.since = 0;
      if (opt_.look && region.bound < before) opt_.look(region.v, region.bound);
      if (region.bound <= best_) return;
    }
    cut(region);
  }

  // The centre, where it is better than the best point: the groups first, which most centres fail.
  void center(const Region& region) {
    std::vector<double> w(k_, 0.0);
    for (size_t c = 0; c < k_; ++c) {
      for (size_t i = 0; i < k_; ++i) w[i] += region.v[c * k_ + i] / static_cast<double>(k_);
    }
    int64_t left = 0;
    each(region.on, [&](size_t g) { left += in_.gain[g]; });
    long long looked = 0;
    each(region.on, [&](size_t g) {
      if (left <= best_) return;
      const double p = value_at(in_, static_cast<size_t>(in_.marked[g]), w.data());
      for (size_t t = begin(g); t < end(g); ++t) {
        ++looked;
        if (value_at(in_, t, w.data()) < p - in_.tolerance) {
          left -= in_.gain[g];
          break;
        }
      }
    });
    work::add(looked * static_cast<long long>(k_));
    if (left <= best_) return;
    clean(w);
    std::vector<Index> failed;
    const int64_t value = argmin_weights_value(in_, w, &failed, 1);
    if (failed.empty() && value > best_) offer(w, value);
  }

  bool offer(const std::vector<double>& w, int64_t value) {
    if (opt_.accept && !opt_.accept(w, value)) {
      ++r_.refused;
      return false;
    }
    best_ = value;
    r_.has_point = true;
    r_.value = value;
    r_.w = w;
    return true;
  }

  // Two regions in place of one: the longest edge cut in the middle.
  void cut(Region& region) {
    size_t a = 0, b = 1;
    double longest = -1.0;
    for (size_t c = 0; c < k_; ++c) {
      for (size_t d = c + 1; d < k_; ++d) {
        double square = 0.0;
        for (size_t i = 0; i < k_; ++i) {
          const double e = region.v[c * k_ + i] - region.v[d * k_ + i];
          square += e * e;
        }
        if (square > longest) longest = square, a = c, b = d;
      }
    }
    work::add(static_cast<long long>(k_ * k_ * k_));
    std::array<double, kMaxWeights> middle;
    bool exact = longest > 0x1p-80;
    for (size_t i = 0; i < k_; ++i) {
      const double x = region.v[a * k_ + i], y = region.v[b * k_ + i];
      const double sum = x + y, yy = sum - x;
      exact = exact && (x - (sum - yy)) + (y - yy) == 0.0;
      middle[i] = 0.5 * sum;
    }
    if (!exact) {
      ++r_.tiny;
      tiny_bound_ = std::max(tiny_bound_, region.bound);
      if (holds_witness(region)) ++holders_;  // it stays open
      return;
    }
    ++region.since;
    Region other = region;
    for (size_t i = 0; i < k_; ++i) region.v[a * k_ + i] = other.v[b * k_ + i] = middle[i];
    add(std::move(region), a);
    add(std::move(other), b);
  }

  // The rows of the LP. Over the corners c of the region and their shares l_c >= 0, sum 1: every solution in it with all groups
  // of `on` at their marked day has sum_c g_c l_c >= 0. group: the one whose marked day a row is about, -1 for a row that holds
  // for every solution.
  struct Row {
    std::array<double, kMaxWeights> g;
    double safe;   // the rounding error of each g
    double scale;  // 1 / the largest |g|
    int group;
  };
  // d = values_t - values_s at the corners, d + shift >= 0 or -d >= 0.
  void push_row(size_t t, size_t s, size_t first_day, double turn, double shift, int group) {
    Row row;
    row.group = group;
    row.safe = margin(first_day + t, first_day + s, std::abs(shift));
    double low = kInf, high = 0.0;
    row.g.fill(0.0);
    for (size_t c = 0; c < k_; ++c) {
      const double d = at_[t * k_ + c] - at_[s * k_ + c];
      const double g = row.g[c] = shift != 0.0 ? d + shift : turn * d;
      low = std::min(low, g), high = std::max(high, std::abs(g));
    }
    if (low >= row.safe || high <= row.safe) return;  // it holds everywhere, or it is all rounding
    row.scale = 1.0 / high;
    rows_.push_back(row);
  }
  // The rows of a day t against the day s that is the smallest one.
  void push_day(size_t t, size_t s, size_t first_day, int group) {
    const double e = in_.gap[first_day + t], safe = margin(first_day + t, first_day + s, e);
    double low = kInf, high = -kInf;
    for (size_t c = 0; c < k_; ++c) {
      const double d = at_[t * k_ + c] - at_[s * k_ + c];
      low = std::min(low, d), high = std::max(high, d);
    }
    if (low > safe) {
      push_row(t, s, first_day, 1.0, -e, group);
      return;
    }
    push_row(t, s, first_day, 1.0, 0.0, group);
    if (high < e - safe) push_row(t, s, first_day, -1.0, 0.0, group);
  }
  void make_rows(const Region& region) {
    rows_.clear();
    each(region.on, [&](size_t g) {
      corners_of(g, region.v);
      const size_t m = static_cast<size_t>(in_.marked[g]) - begin(g);
      for (size_t t = 0; t < end(g) - begin(g); ++t) {
        if (t != m) push_day(t, m, begin(g), static_cast<int>(g));
      }
    });
    for (const size_t g : hard_) {
      if (region.on[g / 64] >> (g % 64) & 1) continue;
      // The days that some other day is not below everywhere. One of them is the smallest one; if they are within their gaps of
      // each other at all corners, they all are.
      const size_t s = corners_of(g, region.v), days = end(g) - begin(g);
      std::vector<char> can(days, 1);
      std::array<double, kMaxWeights> high;
      high.fill(-kInf);
      double least = kInf;
      for (size_t t = 0; t < days; ++t) {
        const double safe = margin(begin(g) + t, begin(g) + s, 0.0);
        bool above = t != s;
        for (size_t c = 0; c < k_ && above; ++c) above = at_[t * k_ + c] - at_[s * k_ + c] > safe;
        can[t] = !above;
        if (above) continue;
        least = std::min(least, in_.gap[begin(g) + t]);
        for (size_t c = 0; c < k_; ++c) high[c] = std::max(high[c], at_[t * k_ + c]);
      }
      const double size = largest(g), safe = argmin_weights_margin(size, size, least);
      bool settled = std::count(can.begin(), can.end(), 1) == 1;
      if (!settled) {
        settled = true;
        for (size_t c = 0; c < k_; ++c) settled = settled && high[c] - low_[c] < least - safe;
      }
      if (!settled) continue;
      for (size_t t = 0; t < days; ++t) {
        if (t != s) push_day(t, s, begin(g), -1);
      }
    }
  }

  enum class Lp { None, Point, Unknown };  // proven that there is no point; a point, by the LP's word; neither

  // Whether y (one per row of `active`, for its scaled form) proves that the rows have no point in the region: then a
  // combination of them with weights >= 0 is negative at every corner. *least: the least gain of the groups in it, or -1.
  bool proves(const std::vector<size_t>& active, const std::vector<double>& y, int64_t* least) const {
    double top = 0.0;
    for (size_t a = 0; a < active.size(); ++a) top = std::max(top, y[a]);
    if (!(top > 0.0) || !is_finite(top)) return false;
    std::array<double, kMaxWeights> sum{}, size{};
    double error = 0.0;
    int64_t gain = INT64_MAX;
    size_t used = 0;
    for (size_t a = 0; a < active.size(); ++a) {
      if (!(y[a] > 1e-12 * top)) continue;
      ++used;
      const Row& row = rows_[active[a]];
      const double times = y[a] * row.scale;  // any number >= 0 would do
      for (size_t c = 0; c < k_; ++c) sum[c] += times * row.g[c], size[c] += times * std::abs(row.g[c]);
      error += times * row.safe;
      if (row.group >= 0) gain = std::min(gain, in_.gain[static_cast<size_t>(row.group)]);
    }
    for (size_t c = 0; c < k_; ++c) {
      if (!(sum[c] + 2.0 * (error + static_cast<double>(used + 4) * kUnit * size[c]) < 0.0)) return false;
    }
    *least = gain == INT64_MAX ? -1 : gain;
    return true;
  }

  // The shares that put the rows' scaled values as far above 0 as they go together. Rows that have to be 0 are then left out of
  // that, and the others pushed up again: a day that need not tie is best kept away from the smallest value, for its gap.
  Lp solve_rows(std::vector<double>& share, int64_t* least) {
    share.assign(k_, 1.0 / static_cast<double>(k_));
    if (rows_.empty()) return Lp::Point;
    auto value = [&](size_t j, const std::vector<double>& l) {
      double sum = 0.0;
      for (size_t c = 0; c < k_; ++c) sum += rows_[j].g[c] * l[c];
      return sum * rows_[j].scale;
    };
    std::vector<size_t> active, order(rows_.size());
    std::iota(order.begin(), order.end(), size_t{0});
    std::vector<double> worth(rows_.size());
    for (size_t j = 0; j < rows_.size(); ++j) worth[j] = value(j, share);
    auto worse = [&](size_t a, size_t b) { return worth[a] != worth[b] ? worth[a] < worth[b] : a < b; };
    std::vector<char> in_lp(rows_.size(), 0), tight(rows_.size(), 0);
    auto take = [&](size_t most) {
      most = std::min(most, order.size());
      std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(most), order.end(), worse);
      return most;
    };
    for (size_t a = 0, most = take(3 * k_); a < most; ++a) active.push_back(order[a]), in_lp[order[a]] = 1;
    LpOptions options;
    options.perturb = false;
    options.tol.primal_feas = 1e-9;
    options.tol.dual_feas = 1e-9;
    options.iteration_limit = 10000;
    const Index tau = static_cast<Index>(k_);
    for (size_t phase = 0; phase <= k_; ++phase) {
      std::vector<Index> major, minor;
      std::vector<double> entry;
      auto put = [&](size_t row, Index col, double v) {
        if (v != 0.0) major.push_back(col), minor.push_back(static_cast<Index>(row)), entry.push_back(v);
      };
      for (size_t c = 0; c < k_; ++c) put(0, static_cast<Index>(c), 1.0);
      for (size_t a = 0; a < active.size(); ++a) {
        const Row& row = rows_[active[a]];
        for (size_t c = 0; c < k_; ++c) put(a + 1, static_cast<Index>(c), row.g[c] * row.scale);
        if (!tight[active[a]]) put(a + 1, tau, -1.0);
      }
      std::vector<double> cost(k_ + 1, 0.0), lb(k_ + 1, 0.0), ub(k_ + 1, 1.0);
      cost[k_] = -1.0, lb[k_] = -2.0;
      std::vector<double> row_lb(active.size() + 1, 0.0), row_ub(active.size() + 1, kInf);
      row_lb[0] = row_ub[0] = 1.0;
      DualSimplex lp;
      lp.load(SparseMatrix::from_triplets(tau + 1, static_cast<Index>(active.size() + 1), major, minor, entry), cost, lb, ub,
              row_lb, row_ub);
      std::vector<double> x, y;
      bool converged = false;
      for (int round = 0; round < 100 && !converged; ++round) {
        ++r_.lp_solves;
        if (lp.solve(options) != LpStatus::Optimal || !lp.row_duals(y)) break;
        x = lp.col_values();
        y.erase(y.begin());
        if (phase == 0 && x[k_] < 0.0 && proves(active, y, least)) return Lp::None;
        std::vector<double> l(x.begin(), x.end() - 1);
        for (size_t j = 0; j < rows_.size(); ++j) worth[j] = in_lp[j] ? kInf : value(j, l) - (tight[j] ? 0.0 : x[k_]);
        work::add(static_cast<long long>(rows_.size() * k_));
        std::vector<Index> start{0}, index;
        std::vector<double> coef;
        for (size_t a = 0, most = take(k_); a < most && worth[order[a]] < -1e-10; ++a) {
          const Row& row = rows_[order[a]];
          active.push_back(order[a]), in_lp[order[a]] = 1;
          for (size_t c = 0; c < k_; ++c) {
            if (row.g[c] != 0.0) index.push_back(static_cast<Index>(c)), coef.push_back(row.g[c] * row.scale);
          }
          index.push_back(tau), coef.push_back(-1.0);
          start.push_back(static_cast<Index>(index.size()));
        }
        const Index added = static_cast<Index>(start.size()) - 1;
        converged = added == 0;
        if (!converged) {
          const std::vector<double> zero(static_cast<size_t>(added), 0.0), none(static_cast<size_t>(added), kInf);
          lp.add_rows(added, start, index, coef, zero, none);
        }
      }
      if (!converged) return phase == 0 ? Lp::Unknown : Lp::Point;
      if (phase == 0 && opt_.broken == 3 && x[k_] <= kTauTol) {
        *least = INT64_MAX;
        for (const size_t j : active) {
          if (rows_[j].group >= 0) *least = std::min(*least, in_.gain[static_cast<size_t>(rows_[j].group)]);
        }
        if (*least == INT64_MAX) *least = -1;
        return Lp::None;
      }
      if (phase == 0 && x[k_] < -kTauTol) {
        ++r_.unproven;
        return Lp::Unknown;
      }
      share.assign(x.begin(), x.end() - 1);
      if (x[k_] > kTauTol) break;
      bool more = false;
      for (size_t a = 0; a < active.size(); ++a) {
        if (tight[active[a]] || !(y[a] > 1e-9)) continue;
        tight[active[a]] = 1;
        more = true;
      }
      if (!more) break;
    }
    return Lp::Point;
  }

  // The LP of a region whose groups gain `sum` together.
  void probe(Region& region, int64_t sum) {
    ++r_.lps;
    std::vector<Index> failed;
    std::vector<double> share, w(k_);
    for (int attempt = 0; attempt < 4; ++attempt) {
      make_rows(region);
      int64_t least = 0;
      const Lp end = solve_rows(share, &least);
      if (end == Lp::Unknown) return;
      if (end == Lp::None) {
        ++r_.closed;
        region.apart = true;
        set_bound(region, least < 0 ? -1 : sum - least, "LP");
        return;
      }
      clean(share);
      std::fill(w.begin(), w.end(), 0.0);
      for (size_t c = 0; c < k_; ++c) {
        for (size_t i = 0; i < k_; ++i) w[i] += share[c] * region.v[c * k_ + i];
      }
      clean(w);
      const int64_t value = argmin_weights_value(in_, w, &failed);
      if (failed.empty()) {
        if (value > best_) offer(w, value);
        return;
      }
      ++r_.failed;
      if (opt_.broken == 2) {
        set_bound(region, best_, "gaps of a point");
        return;
      }
      bool fresh = false;
      for (const Index g : failed) {
        if (is_hard_[static_cast<size_t>(g)]) continue;
        is_hard_[static_cast<size_t>(g)] = 1;
        hard_.push_back(static_cast<size_t>(g));
        fresh = true;
      }
      if (!fresh) return;
      if (dead(region.v)) {
        set_bound(region, -1, "test for dead regions");
        return;
      }
    }
  }

  // The witness. Where the last open region that holds it goes, or loses the bound that it needs, step_ says which step it was.
  bool holds_witness(const Region& region) const { return region.watched && region.bound >= witness_value_; }
  void note_loss() {
    if (has_witness_ && holders_ == 0 && best_ < witness_value_ && !r_.lost) r_.lost = step_;
  }
  // Whether w lies in the region, up to rounding: its shares of the corners are not negative.
  bool contains(const std::vector<double>& v, const std::vector<double>& w) const {
    std::vector<double> a(k_ * (k_ + 1));
    for (size_t i = 0; i < k_; ++i) {
      for (size_t c = 0; c < k_; ++c) a[i * (k_ + 1) + c] = v[c * k_ + i];
      a[i * (k_ + 1) + k_] = w[i];
    }
    auto at = [&](size_t i, size_t c) -> double& { return a[i * (k_ + 1) + c]; };
    for (size_t c = 0; c < k_; ++c) {
      size_t pivot = c;
      for (size_t i = c + 1; i < k_; ++i) pivot = std::abs(at(i, c)) > std::abs(at(pivot, c)) ? i : pivot;
      if (at(pivot, c) == 0.0) return true;
      for (size_t j = 0; j <= k_; ++j) std::swap(at(c, j), at(pivot, j));
      for (size_t i = 0; i < k_; ++i) {
        const double f = i == c ? 0.0 : at(i, c) / at(c, c);
        for (size_t j = c; j <= k_ && f != 0.0; ++j) at(i, j) -= f * at(c, j);
      }
    }
    for (size_t c = 0; c < k_; ++c) {
      if (at(c, k_) / at(c, c) < -1e-9) return false;
    }
    return true;
  }

  const ArgminInstance& in_;
  const ArgminOptions& opt_;
  const size_t k_, groups_, words_;
  const long long work_start_;
  std::vector<Region> open_;  // a heap
  long long made_ = 0;
  int64_t best_ = -1, tiny_bound_ = -1;
  std::vector<char> is_hard_;
  std::vector<size_t> hard_;  // the groups that made a point of an LP fail
  std::vector<double> at_;    // corners_of
  std::array<double, kMaxWeights> low_{};
  std::vector<Row> rows_;
  ArgminResult r_;
  bool has_witness_ = false;
  int64_t witness_value_ = 0;
  long long holders_ = 0;  // open regions that hold it, with a bound of its value
  const char* step_ = "start";
};

}  // namespace

ArgminResult argmin_weights_search(const ArgminInstance& in, const ArgminOptions& options) {
  return RegionSearch(in, options).run();
}

ArgminAttempt argmin_weights_solve(const Model& model, const SolverParams& params, const std::vector<double>& start,
                                   const Timer& timer, const Logger& log,
                                   const std::function<void(const std::vector<double>&, double)>& found,
                                   ArgminRecord* record) {
  const int mode = argmin_weights_mode(), broken = argmin_weights_break();
  const long long work_start = work::now();
  ArgminAttempt out;
  out.work_limit = params.work_limit;
  record->attempts = record->early_rejects = 1;
  // What the attempt has no answer for goes to the ordinary solve, by name.
  const char* reason = !start.empty()                ? "a start is given"
                       : std::getenv("MILP_CUTOFF") ? "MILP_CUTOFF is set"
                       : params.presolve && (std::getenv("MILP_PRESOLVE_ONLY") || std::getenv("MILP_PRESOLVE_DUMP") ||
                                             std::getenv("MILP_PRESOLVE_CHECK")) ? "a tool of the presolve is asked for"
                       : params.duals >= 2      ? "duals are asked for"
                       : params.node_limit >= 0 ? "a node limit, which regions of the weights have no count in"
                                                : "";
  if (*reason) {
    log.log(recogniser_level("MILP_ARGMIN_WEIGHTS", false), "Weight search (MILP_ARGMIN_WEIGHTS=%d): not tried: %s\n", mode,
            reason);
    return out;
  }
  ++g_looked;
  const Timer reading;
  ArgminInstance in;
  ArgminOptions options;
  long long looked = 0;
  bool eligible = argmin_weights_read(model, &in, &reason, &looked);
  work::add(looked);
  record->scan_s = reading.elapsed();
  record->work = work::now() - work_start;
  // The model as read twice by rows, the instance and a point with its rows' sums, beside the open regions.
  const long long fixed = 64 * 1024 + in.bytes() + 24LL * model.A.nnz() + 16LL * (model.num_cols() + model.num_rows());
  if (eligible) {
    record->early_rejects = 0, record->recognized = 1;
    // The memory limit as the search reads it: deterministic mode by what the solve holds, not by what is resident.
    const long long limit = static_cast<long long>(params.mem_limit_mb) * (1LL << 20) / 20 * 19;
    const long long room = limit - (params.deterministic ? 0 : resident_bytes()) - fixed;
    options.bytes = std::min(options.bytes, room);
    if (options.bytes <= 0) {
      eligible = false;
      reason = "not enough memory";
      record->budget_exhausted = record->fallbacks = 1;
    }
  }
  char shape[128] = "";
  if (eligible) {
    std::snprintf(shape, sizeof shape, "%d groups of %d values over %d weights, the %s counts, %d groups with a cost", in.groups(),
                  in.days(), in.weights, in.sign > 0.0 ? "smallest" : "largest",
                  static_cast<int>(std::count_if(in.marked.begin(), in.marked.end(), [](Index m) { return m >= 0; })));
  }
  log.log(recogniser_level("MILP_ARGMIN_WEIGHTS", record->recognized > 0),
          "Weight search (MILP_ARGMIN_WEIGHTS=%d): %s%s; %lld rows, columns and entries looked at in %.1f us\n", mode,
          eligible ? "" : "not tried: ", eligible ? shape : reason, looked, 1e6 * record->scan_s);
  if (!eligible) return out;

  const Timer searching;
  ++g_tried;
  options.broken = broken;
  if (const long long r = argmin_weights_debug_regions(); r > 0) options.regions = r;
  // A known point of the model as read: without presolve MILP_DEBUG_SOL's is one too.
  const char* debug_point = std::getenv("MILP_DEBUG_SOL_ORIG");
  if (!debug_point && !params.presolve) debug_point = std::getenv("MILP_DEBUG_SOL");
  if (debug_point) {
    const std::vector<double> x = read_point(debug_point);
    if (x.size() == static_cast<size_t>(model.num_cols()) && model.violation(x).max() <= 1e-9) {
      for (const Index j : in.w) options.witness.push_back(x[static_cast<size_t>(j)]);
      clean(options.witness);
      std::vector<Index> failed;
      const double value = std::ldexp(static_cast<double>(argmin_weights_value(in, options.witness, &failed)), in.exponent);
      const double told = std::abs(model.objective_value(x));
      if (!failed.empty() || value < told - 1e-9 * std::max(1.0, told)) {
        log.log(0, "DEBUG-SOL: the debug point is cut off by the weight search's reading of the model\n");
      }
    } else {
      log.log(1, "Weight search: the debug point misses the model by more than 1e-9, it is not followed\n");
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
  const double sense = model.sense == ObjSense::Minimize ? -1.0 : 1.0;
  std::vector<double> best;  // the best point and its objective
  double objective = kInf;
  options.accept = [&](const std::vector<double>& w, int64_t value) {
    std::vector<double> x = argmin_weights_point(in, w, model.num_cols());
    work::add(2LL * model.num_cols() + model.num_rows() + model.A.nnz() + static_cast<long long>(in.days()) * in.weights);
    const double told = model.objective_value(x), meant = sense * std::ldexp(static_cast<double>(value), in.exponent);
    if (!(model.violation(x).max() <= kArgminTol) || !(std::abs(told - meant) <= 1e-12 * std::max(1.0, std::abs(meant)))) return false;
    best = std::move(x);
    objective = told;
    found(best, objective);
    return true;
  };
  const ArgminResult s = argmin_weights_search(in, options);
  if (s.lost) log.log(0, "DEBUG-SOL: the debug point is cut off by the weight search's %s\n", s.lost);
  const bool complete = s.end == ArgminEnd::Complete, capped = s.end == ArgminEnd::Cap;
  // The units are rounded up, so a sum of them is at least the gains' (as far as doubles tell sums apart).
  double bound = std::ldexp(static_cast<double>(std::max<int64_t>(s.bound, 0)), in.exponent);
  if (static_cast<double>(s.bound) < 0x1p62 && static_cast<int64_t>(std::ldexp(bound, -in.exponent)) < s.bound) {
    bound = std::nextafter(bound, kInf);
  }
  bound = complete && s.has_point ? objective : sense * bound;
  ++(complete ? g_complete : capped ? g_capped : g_stopped);
  char value[40] = "none";
  if (s.has_point) std::snprintf(value, sizeof value, "%.17g", objective);
  const bool answers = mode >= 2 && complete && s.has_point;
  const char* end = s.end == ArgminEnd::Stopped ? to_string(stopped)
                    : capped                    ? "a cap, the ordinary solve goes on"
                    : !s.has_point ? "no region left and no point, the ordinary solve goes on"
                    : answers      ? "no region left, the best point is optimal"
                                   : "no region left, the ordinary solve goes on from the best point";
  record->action_s = searching.elapsed();
  record->work = work::now() - work_start;
  record->peak_scratch_bytes = fixed + s.peak_bytes;
  record->accepted = answers;
  record->constructed = s.has_point;
  record->budget_exhausted = capped;
  record->fallbacks = !answers && s.end != ArgminEnd::Stopped;
  log.log(1, "Weight search: %s; best %s, bound %.17g; %lld regions, %lld dead, %lld LPs in %lld of them (%lld without a point, "
             "%lld unproven, %lld points failed a gap), %lld points refused, %.3g s\n", end, value, bound, s.regions, s.dead,
          s.lp_solves, s.lps, s.closed, s.unproven, s.failed, s.refused, record->action_s);
  // Without a point nothing is said at the end of the search: see the header.
  if (mode >= 2 && !(complete && !s.has_point)) out.bound = bound;
  if (record->fallbacks) {
    if (is_finite(work_limit)) out.work_limit = std::max(0.0, work_limit - static_cast<double>(record->work));
    out.point = std::move(best);
    return out;
  }
  SolveResult r;
  r.status = complete ? Status::Optimal : stopped;
  if (s.has_point) {
    r.has_solution = true;
    r.objective = objective;
    r.x = std::move(best);
  }
  if (out.bound) {
    r.bound = r.stats.root_bound = *out.bound;
  } else if (model.sense == ObjSense::Maximize) {
    r.bound = r.stats.root_bound = kInf;
  }
  r.stats.time = timer.elapsed();
  out.answer = std::move(r);
  return out;
}

bool argmin_weights_tighten(const Model& model, const SolverParams& params, double bound, SolveResult& r) {
  const double sense = model.sense == ObjSense::Minimize ? 1.0 : -1.0;
  if (r.status == Status::Infeasible || r.status == Status::Unbounded || r.status == Status::InfeasibleOrUnbounded) return false;
  double b = sense * bound;
  if (r.has_solution) b = std::min(b, sense * r.objective);
  if (!(b > sense * r.bound)) return false;
  r.bound = sense * b;
  const bool limit = r.status == Status::TimeLimit || r.status == Status::NodeLimit || r.status == Status::IterationLimit ||
                     r.status == Status::MemoryLimit;
  const double open = sense * r.objective - b;
  if (limit && r.has_solution && open <= std::max(params.mip_abs_gap, params.mip_rel_gap * std::abs(r.objective))) {
    r.status = Status::Optimal;
  }
  return true;
}

}  // namespace milp
