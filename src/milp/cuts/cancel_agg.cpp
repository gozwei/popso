#include "milp/cuts/cancel_agg.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <numeric>
#include <unordered_map>
#include <utility>

namespace milp {

namespace {

// num / den in lowest terms, den > 0; den = 0: no value (too large to be kept exactly).
struct Ratio {
  int64_t num = 0, den = 0;
  bool ok() const { return den != 0; }
};

constexpr int64_t kMaxPart = int64_t{1} << 31;  // of a numerator or denominator: products of two fit in 63 bits

Ratio make_ratio(int64_t num, int64_t den) {
  const int64_t g = std::gcd(num, den);
  if (g == 0) return {};
  num /= g, den /= g;
  if (den < 0) num = -num, den = -den;
  if (den >= kMaxPart || std::abs(num) >= kMaxPart) return {};
  return {num, den};
}
Ratio operator*(const Ratio& a, const Ratio& b) {
  if (!a.ok() || !b.ok()) return {};
  // Crosswise first, so that the products only overflow kMaxPart when the result does.
  const int64_t g1 = std::max<int64_t>(1, std::gcd(a.num, b.den)), g2 = std::max<int64_t>(1, std::gcd(b.num, a.den));
  return make_ratio((a.num / g1) * (b.num / g2), (a.den / g2) * (b.den / g1));
}
Ratio inverse(const Ratio& a) { return a.num == 0 ? Ratio{} : make_ratio(a.den, a.num); }
bool operator==(const Ratio& a, const Ratio& b) { return a.num == b.num && a.den == b.den; }

// a * s == b * t but for the rounding of a and b themselves (23.99 is no double: half a unit in the last place each).
bool equal_products(double a, double s, double b, double t) {
  const double p = a * s, q = b * t;
  const double diff = (p - q) + (std::fma(a, s, -p) - std::fma(b, t, -q));
  return std::abs(diff) <= std::ldexp(std::abs(p), -52);
}

// a / b as a rational with parts up to 2^20 (continued fraction): the one that the two numbers stand for. Two such
// rationals differ by 2^-40 at least, so there is at most one. No value otherwise.
Ratio small_ratio(double a, double b) {
  if (a == b) return {1, 1};
  if (a == -b) return {-1, 1};
  constexpr double kMax = 1048576.0;
  double r = std::abs(a / b);
  if (!(r > 1.0 / kMax) || !(r < kMax)) return {};
  double p0 = 0.0, q0 = 1.0, p1 = 1.0, q1 = 0.0;
  for (int k = 0; k < 40; ++k) {
    const double f = std::floor(r);
    const double p2 = f * p1 + p0, q2 = f * q1 + q0;
    if (p2 > kMax || q2 > kMax) return {};
    p0 = p1, q0 = q1, p1 = p2, q1 = q2;
    if (equal_products(std::abs(a), q1, std::abs(b), p1)) {
      const int64_t num = static_cast<int64_t>(p1), den = static_cast<int64_t>(q1);
      return make_ratio((a > 0) == (b > 0) ? num : -num, den);
    }
    if (r - f <= 1e-12) return {};
    r = 1.0 / (r - f);
  }
  return {};
}

// The exact sum of products as an expansion (Shewchuk): the parts do not overlap, so the sum is 0 only if all are.
class Expansion {
 public:
  void clear() { parts_.clear(); }
  void add_product(double a, double b) {
    const double q = a * b;
    add(std::fma(a, b, -q));
    add(q);
  }
  bool zero() const { return parts_.empty(); }
  double value() const {
    double s = 0.0;
    for (double v : parts_) s += v;  // ascending magnitudes
    return s;
  }

 private:
  void add(double v) {
    size_t w = 0;
    for (double e : parts_) {
      const double s = v + e, z = s - v, err = (v - (s - z)) + (e - z);
      if (err != 0.0) parts_[w++] = err;
      v = s;
    }
    parts_.resize(w);
    if (v != 0.0) parts_.push_back(v);
  }
  std::vector<double> parts_;
};

constexpr double kMaxSpread = 1e6;    // largest over least multiplier of a sum
constexpr double kResidue = 1e-9;     // a sum this small against its largest term is a cancellation, exact or not
constexpr size_t kMaxSamePattern = 8;  // nodes compared for one pattern of continuous columns

class Detector {
 public:
  Detector(const MipProblem& p, Index max_nnz) : p_(p), max_nnz_(max_nnz), n_(p.num_cols()), m_(p.num_rows()) {}
  CancelAggRows run();

 private:
  // A row of a node: ratio * (its continuous part) = the continuous part of the node's first row.
  struct Side {
    Index row;
    Ratio ratio;
    bool has_int;
  };
  struct VarBound {
    Index row = -1, y = -1;
    double constant = 0.0, coef = 0.0;
  };
  bool cont(Index j) const { return !p_.is_int[j] && p_.col_lb[j] < p_.col_ub[j]; }
  void collect_nodes();
  void join();
  void sum_component(const Index* nodes, size_t count, int sign);
  Index find(Index a, Ratio* f);

  const MipProblem& p_;
  const Index max_nnz_, n_, m_;
  SparseMatrix R_;
  CancelAggRows out_;
  std::vector<VarBound> vub_;  // x <= constant + coef y, the first row of each column
  std::vector<std::vector<Side>> sides_;  // per node
  std::vector<Index> node_of_lead_;       // per row: the node it is the first row of, or -1
  // Union-find: the multiplier of node v is up_[v] times that of parent_[v].
  std::vector<Index> parent_, size_;
  std::vector<Ratio> up_;
  // sum_component's scratch.
  std::vector<double> acc_, big_, mult_;
  std::vector<char> seen_;
  std::vector<Index> touched_;
  std::vector<double> red_;
};

void Detector::collect_nodes() {
  vub_.resize(n_);
  node_of_lead_.assign(m_, -1);
  std::unordered_map<uint64_t, std::vector<Index>> by_pattern;
  std::vector<Index> lead_row;
  std::vector<std::pair<Index, double>> part, other;
  auto part_of = [&](Index i, std::vector<std::pair<Index, double>>& v) {
    v.clear();
    for (Index k = R_.begin(i); k < R_.end(i); ++k) {
      if (cont(R_.index[k]) && R_.value[k] != 0.0) v.emplace_back(R_.index[k], R_.value[k]);
    }
    out_.work += R_.end(i) - R_.begin(i);
  };
  for (Index i = 0; i < m_; ++i) {
    const bool has_ub = is_finite(p_.row_ub[i]), has_lb = is_finite(p_.row_lb[i]);
    if (!has_ub && !has_lb) continue;
    part_of(i, part);
    if (part.empty()) continue;
    const Index len = R_.end(i) - R_.begin(i);
    if (len == 2 && part.size() == 1) {
      const Index k = R_.begin(i), kx = R_.index[k] == part[0].first ? k : k + 1, ky = kx == k ? k + 1 : k;
      const Index x = R_.index[kx], y = R_.index[ky];
      const double a = R_.value[kx], c = R_.value[ky];
      if (p_.is_int[y] && c != 0.0) {
        // a x + c y <= ub with a > 0, or >= lb with a < 0: x <= side / a - (c / a) y.
        const double side = a > 0 ? p_.row_ub[i] : p_.row_lb[i];
        if (is_finite(side) && vub_[x].row < 0) vub_[x] = {i, y, side / a, -c / a};
        continue;
      }
    }
    bool has_int = false;
    for (Index k = R_.begin(i); k < R_.end(i) && !has_int; ++k) {
      has_int = p_.is_int[R_.index[k]] && p_.col_lb[R_.index[k]] < p_.col_ub[R_.index[k]];
    }
    uint64_t h = 1469598103934665603ull;
    for (const auto& [j, v] : part) h = (h ^ static_cast<uint64_t>(j)) * 1099511628211ull;
    std::vector<Index>& same = by_pattern[h];
    bool placed = false;
    for (size_t s = 0; s < same.size() && s < kMaxSamePattern && !placed; ++s) {
      const Index v = same[s];
      part_of(lead_row[v], other);
      if (other.size() != part.size()) continue;
      const Ratio r = small_ratio(other[0].second, part[0].second);
      if (!r.ok()) continue;
      const double num = static_cast<double>(r.num), den = static_cast<double>(r.den);
      placed = true;
      for (size_t k = 0; k < part.size() && placed; ++k) {
        placed = other[k].first == part[k].first && equal_products(other[k].second, den, part[k].second, num);
      }
      if (placed) sides_[v].push_back({i, r, has_int});
    }
    if (placed) continue;
    const Index v = static_cast<Index>(sides_.size());
    same.push_back(v);
    lead_row.push_back(i);
    node_of_lead_[i] = v;
    sides_.push_back({Side{i, {1, 1}, has_int}});
  }
}

// The root of a, and in *f the multiplier of a over the root's. Paths are shortened as they are walked (a ratio too
// large to keep has no value, and the sums that need it are given up).
Index Detector::find(Index a, Ratio* f) {
  Index r = a;
  Ratio g{1, 1};
  while (parent_[r] != r) g = g * up_[r], r = parent_[r], ++out_.work;
  *f = g;
  while (g.ok() && parent_[a] != a && parent_[a] != r) {
    const Index next = parent_[a];
    const Ratio u = up_[a];
    parent_[a] = r, up_[a] = g;
    g = g * inverse(u);  // without a value the rest of the path stays as it is
    a = next;
  }
  return r;
}

void Detector::join() {
  const Index v = static_cast<Index>(sides_.size());
  parent_.resize(v), size_.assign(v, 1), up_.assign(v, {1, 1});
  std::iota(parent_.begin(), parent_.end(), 0);
  for (Index j = 0; j < n_; ++j) {
    if (!cont(j)) continue;
    Index node[2] = {-1, -1};
    double val[2] = {0.0, 0.0};
    int count = 0;
    for (Index k = p_.A.begin(j); k < p_.A.end(j) && count < 3; ++k) {
      const Index w = node_of_lead_[p_.A.index[k]];
      if (w < 0 || p_.A.value[k] == 0.0) continue;
      if (count < 2) node[count] = w, val[count] = p_.A.value[k];
      ++count;
    }
    out_.work += p_.A.end(j) - p_.A.begin(j);
    if (count != 2) continue;
    // mult_0 val_0 + mult_1 val_1 = 0: mult_1 = r mult_0.
    const Ratio q = small_ratio(val[0], val[1]);
    if (!q.ok()) {
      ++out_.inexact;
      continue;
    }
    const Ratio r{-q.num, q.den};
    Ratio f0, f1;
    const Index r0 = find(node[0], &f0), r1 = find(node[1], &f1);
    if (r0 == r1) {
      if (f0.ok() && f1.ok() && f1 == r * f0) ++out_.joined;
      else ++out_.clashes;
      continue;
    }
    // mult_root1 = g mult_root0 with f1 g = r f0.
    const Ratio g = r * f0 * inverse(f1);
    if (!g.ok() || g.num == 0) {
      ++out_.inexact;
      continue;
    }
    if (size_[r0] >= size_[r1]) parent_[r1] = r0, up_[r1] = g, size_[r0] += size_[r1];
    else parent_[r0] = r1, up_[r0] = inverse(g), size_[r1] += size_[r0];
    ++out_.joined;
  }
}

void Detector::sum_component(const Index* nodes, size_t count, int sign) {
  // The multipliers over the root's, then all of them times the least common multiple of their denominators.
  std::vector<std::pair<const Side*, Ratio>> use;
  use.reserve(count);
  int64_t lcm = 1;
  for (size_t t = 0; t < count; ++t) {
    Ratio f;
    find(nodes[t], &f);
    if (!f.ok() || f.num == 0) {
      ++out_.bad_mult;
      return;
    }
    if (sign < 0) f.num = -f.num;
    // A row of the node with the side that the multiplier's sign needs; one with integer columns first.
    const Side* best = nullptr;
    for (const Side& s : sides_[nodes[t]]) {
      const bool upper = (f.num > 0) == (s.ratio.num > 0);
      if (!is_finite(upper ? p_.row_ub[s.row] : p_.row_lb[s.row])) continue;
      if (!best || (s.has_int && !best->has_int)) best = &s;
    }
    if (!best) {
      ++out_.no_side;
      return;
    }
    const Ratio w = f * best->ratio;
    if (!w.ok()) {
      ++out_.bad_mult;
      return;
    }
    const int64_t l = lcm / std::gcd(lcm, w.den);
    if (l > kMaxPart || l * w.den > kMaxPart) {
      ++out_.bad_mult;
      return;
    }
    lcm = l * w.den;
    use.emplace_back(best, w);
  }
  // Integers below 2^53 (else given up), brought to a largest one in [1, 2) by a power of two: exact.
  double wmin = kInf, wmax = 0.0;
  for (auto& [s, w] : use) {
    const double num = std::abs(static_cast<double>(w.num)) * static_cast<double>(lcm / w.den);
    wmin = std::min(wmin, num), wmax = std::max(wmax, num);
  }
  if (!(wmax < 9007199254740992.0) || wmax > kMaxSpread * wmin) {
    ++out_.bad_mult;
    return;
  }
  const double unit = std::ldexp(1.0, -std::ilogb(wmax));

  CancelAggRow row;
  row.rows.reserve(count);
  Expansion rhs;
  for (const auto& [s, w] : use) {
    const double mult = static_cast<double>(w.num) * static_cast<double>(lcm / w.den) * unit;
    row.rows.push_back({s->row, mult});
    rhs.add_product(mult, mult > 0 ? p_.row_ub[s->row] : p_.row_lb[s->row]);
    mult_[s->row] = mult;
    for (Index k = R_.begin(s->row); k < R_.end(s->row); ++k) {
      const Index j = R_.index[k];
      const double v = mult * R_.value[k];
      if (!seen_[j]) seen_[j] = 1, touched_.push_back(j);
      acc_[j] += v;
      big_[j] = std::max(big_[j], std::abs(v));
    }
    out_.work += R_.end(s->row) - R_.begin(s->row);
  }
  std::sort(row.rows.begin(), row.rows.end(),
            [](const CancelAggRow::Term& a, const CancelAggRow::Term& b) { return a.row < b.row; });
  std::sort(touched_.begin(), touched_.end());
  // The columns left. A sum small against its terms is computed exactly: 0, or a residue of the model's data, which
  // moves to the right side at the column's bound.
  bool bounded = true;
  for (Index j : touched_) {
    double v = acc_[j];
    if (std::abs(v) <= kResidue * big_[j]) {
      Expansion e;
      for (Index k = p_.A.begin(j); k < p_.A.end(j); ++k) {
        const double w = mult_[p_.A.index[k]];
        if (w != 0.0) e.add_product(w, p_.A.value[k]);
      }
      out_.work += p_.A.end(j) - p_.A.begin(j);
      row.cancelled += big_[j] > 0.0 && cont(j);
      if (e.zero()) continue;
      v = e.value();
      const double b = v > 0 ? p_.col_lb[j] : p_.col_ub[j];
      if (!is_finite(b)) {
        bounded = false;
        break;
      }
      rhs.add_product(-v, b);
      row.shift -= v * b;
      continue;
    }
    row.idx.push_back(j), row.val.push_back(v), row.scale.push_back(big_[j]);
  }
  row.rhs = rhs.value();

  // The reduced row, and whether it can be violated within the bounds at all.
  double red_rhs = row.rhs;
  std::vector<Index> red;
  auto add_red = [&](Index j, double v) {
    red.push_back(j);
    red_[j] += v;
  };
  for (size_t k = 0; k < row.idx.size() && bounded; ++k) {
    const Index j = row.idx[k];
    const double v = row.val[k];
    if (p_.is_int[j]) {
      add_red(j, v);
      continue;
    }
    const VarBound& vb = vub_[j];
    const double b = v > 0 ? p_.col_lb[j] : p_.col_ub[j];
    if (v < 0 && vb.row >= 0) {
      row.subst.push_back({j, vb.y, v, vb.constant, vb.coef});
      red_rhs -= v * vb.constant;
      add_red(vb.y, v * vb.coef);
    } else if (is_finite(b)) {
      row.subst.push_back({j, -1, v, b, 0.0});
      red_rhs -= v * b;
    } else {
      bounded = false;
    }
  }
  std::sort(red.begin(), red.end());
  double max_act = 0.0;
  Index ints = 0;
  for (Index j : red) {
    const double v = red_[j];
    if (v == 0.0) continue;  // a second entry of the column, or nothing left of it
    ints += p_.col_lb[j] < p_.col_ub[j];
    row.red_idx.push_back(j), row.red_val.push_back(v);
    max_act += v * (v > 0 ? p_.col_ub[j] : p_.col_lb[j]);
    red_[j] = 0.0;
  }
  row.red_rhs = red_rhs;
  for (Index j : touched_) acc_[j] = big_[j] = 0.0, seen_[j] = 0;
  touched_.clear();
  for (const CancelAggRow::Term& t : row.rows) mult_[t.row] = 0.0;

  if (!bounded) ++out_.no_bound;
  else if (row.cancelled == 0 || ints < 2) ++out_.too_few;
  else if (static_cast<Index>(row.idx.size()) > max_nnz_) ++out_.too_long;
  else if (!(max_act > red_rhs + 1e-6 * std::max(1.0, std::abs(red_rhs)))) ++out_.redundant;
  else out_.rows.push_back(std::move(row));
}

CancelAggRows Detector::run() {
  // Two rows and a continuous column at least; nothing else is read for a pure integer problem.
  bool any = false;
  for (Index j = 0; j < n_ && !any; ++j) any = cont(j);
  if (!any || m_ < 2) return std::move(out_);
  R_ = p_.A.transpose();
  out_.work += static_cast<long long>(p_.A.index.size());
  collect_nodes();
  if (sides_.size() < 2) return std::move(out_);
  join();
  if (out_.joined == 0) return std::move(out_);
  // The sets, each in the order of its nodes, themselves in the order of their first node.
  const Index v = static_cast<Index>(sides_.size());
  std::vector<Index> start(v + 1, 0), root(v), nodes(v);
  for (Index a = 0; a < v; ++a) {
    Ratio f;
    root[a] = find(a, &f);
    ++start[root[a] + 1];
  }
  for (Index a = 0; a < v; ++a) start[a + 1] += start[a];
  std::vector<Index> fill(start.begin(), start.end() - 1);
  for (Index a = 0; a < v; ++a) nodes[fill[root[a]]++] = a;
  acc_.assign(n_, 0.0), big_.assign(n_, 0.0), red_.assign(n_, 0.0), seen_.assign(n_, 0), mult_.assign(m_, 0.0);
  for (Index a = 0; a < v; ++a) {
    const Index r = root[a];
    if (nodes[start[r]] != a) continue;
    const size_t count = static_cast<size_t>(start[r + 1] - start[r]);
    if (count < 2) continue;
    ++out_.components;
    for (int sign : {1, -1}) sum_component(nodes.data() + start[r], count, sign);
  }
  return std::move(out_);
}

std::atomic<int> g_cancel_agg_override{-1};
std::atomic<long long> g_calls{0}, g_fired{0}, g_components{0}, g_sources{0}, g_rows{0}, g_cancelled{0}, g_cuts{0},
    g_kept{0}, g_detect_work{0}, g_sepa_work{0}, g_stopped{0};

}  // namespace

CancelAggRows detect_cancel_agg(const MipProblem& p, Index max_nnz) { return Detector(p, max_nnz).run(); }

bool cancel_agg_enabled() {
  static const bool env = [] {
    const char* v = std::getenv("MILP_CANCEL_AGG");
    return !v || !*v || std::atoi(v) != 0;  // on by default since T-0993
  }();
  const int o = g_cancel_agg_override.load(std::memory_order_relaxed);
  return o < 0 ? env : o != 0;
}
void set_cancel_agg(int mode) { g_cancel_agg_override.store(mode, std::memory_order_relaxed); }

CancelAggCounts cancel_agg_counts() {
  const auto get = [](const std::atomic<long long>& a) { return a.load(std::memory_order_relaxed); };
  CancelAggCounts c;
  c.calls = get(g_calls), c.fired = get(g_fired), c.components = get(g_components), c.sources = get(g_sources);
  c.rows = get(g_rows), c.cancelled = get(g_cancelled), c.cuts = get(g_cuts), c.kept = get(g_kept);
  c.detect_work = get(g_detect_work), c.sepa_work = get(g_sepa_work), c.stopped = get(g_stopped);
  return c;
}
void add_cancel_agg_counts(const CancelAggCounts& c) {
  const auto add = [](std::atomic<long long>& a, long long v) {
    if (v != 0) a.fetch_add(v, std::memory_order_relaxed);
  };
  add(g_calls, c.calls), add(g_fired, c.fired), add(g_components, c.components), add(g_sources, c.sources);
  add(g_rows, c.rows), add(g_cancelled, c.cancelled), add(g_cuts, c.cuts), add(g_kept, c.kept);
  add(g_detect_work, c.detect_work), add(g_sepa_work, c.sepa_work), add(g_stopped, c.stopped);
}

}  // namespace milp
