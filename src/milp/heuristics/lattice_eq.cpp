#include "milp/heuristics/lattice_eq.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <numeric>
#include <random>
#include <utility>

#include "milp/core/interrupt.hpp"
#include "milp/core/timer.hpp"
#include "milp/core/work.hpp"
#include "milp/lp/simplex.hpp"

namespace milp {

namespace {

constexpr double kMaxCoef = 1048576.0;      // 2^20
constexpr double kMaxSide = 1099511627776.0;  // 2^40: sides and finite column bounds
constexpr double kMaxValue = 2.0 * kMaxSide;  // a point's values (beyond kMaxSide only without an upper bound)
constexpr double kRowWeight = 1000.0;       // W: the rows' weight in the reduced matrix
constexpr double kMaxEntry = 1125899906842624.0;  // 2^50: entries beyond are not trusted to be exact
constexpr double kDelta = 0.99;             // Lovasz' condition
constexpr int kAnnealCycles = 8;
// An annealing's work per entry of the kernel basis (vectors x columns): a small lattice is searched in milliseconds
// (subsetsum_small_1, 12 columns, infeasible in 109 nodes: 3 s of annealing with LatticeEqLimits::anneal_work alone).
// From about 160 x 160 on that limit binds.
constexpr long long kAnnealPerCell = 20000;

std::atomic<int> g_mode_override{-1};
std::atomic<long long> g_steps{0}, g_found{0};

bool integral(double v, double most) { return std::abs(v) <= most && v == std::floor(v); }

// side = b - A lb. False where a product or a sum leaves the range in which the doubles are exact.
bool shifted_sides(const MipProblem& p, std::vector<double>& side) {
  side = p.row_lb;
  for (Index j = 0; j < p.num_cols(); ++j) {
    if (p.col_lb[j] == 0.0) continue;
    for (Index e = p.A.begin(j); e < p.A.end(j); ++e) {
      const double t = p.A.value[e] * p.col_lb[j];
      double& s = side[p.A.index[e]];
      s -= t;
      if (!(std::abs(t) <= kMaxEntry) || !(std::abs(s) <= kMaxEntry)) return false;
    }
  }
  return true;
}

// Whether x is a point of p, which has the form (scan_lattice_eq): integers within the bounds that hold every equation,
// summed in 64-bit integers. The costs play no part: whoever takes the point computes its objective. (Not
// integer_point_holds, which refuses a fractional cost and values beyond 2^22.)
bool point_holds(const MipProblem& p, const std::vector<double>& x) {
  constexpr long long kMaxSum = 1LL << 62;  // and a product is at most 2^41 2^20: no sum overflows before it is refused
  std::vector<long long> act(static_cast<size_t>(p.num_rows()), 0);
  for (Index j = 0; j < p.num_cols(); ++j) {
    if (!integral(x[j], kMaxValue) || x[j] < p.col_lb[j] || x[j] > p.col_ub[j]) return false;
    const long long v = static_cast<long long>(x[j]);
    if (v == 0) continue;
    for (Index e = p.A.begin(j); e < p.A.end(j); ++e) {
      long long& s = act[p.A.index[e]];
      s += v * static_cast<long long>(p.A.value[e]);
      if (s > kMaxSum || s < -kMaxSum) return false;
    }
  }
  for (Index i = 0; i < p.num_rows(); ++i) {
    if (act[i] != static_cast<long long>(p.row_lb[i])) return false;
  }
  return true;
}

// The step's budget: its work so far (added to the thread's count as it is done), its limits.
class Budget {
 public:
  Budget(const LatticeEqLimits& lim, const Timer& timer) : lim_(lim), timer_(timer) {}
  void add(long long w) {
    work::add(w);
    done_ += w;
  }
  void add_counted(long long w) { done_ += w; }  // work the LP has put on the thread's count itself
  long long left() const { return std::max(0LL, lim_.work_limit - done_); }
  double seconds_left() const { return lim_.time_limit - timer_.elapsed(); }
  long long done() const { return done_; }
  // Whether to stop; the clock is looked at every 2^20 units.
  bool over() {
    if (stopped_) return true;
    if (done_ >= lim_.work_limit || work::stop_reached()) return stopped_ = true;
    if (done_ >= next_) {
      next_ = done_ + (1LL << 20);
      if (interrupted() || !(seconds_left() > 0.0)) stopped_ = true;
    }
    return stopped_;
  }

 private:
  const LatticeEqLimits& lim_;
  const Timer& timer_;
  long long done_ = 0, next_ = 0;
  bool stopped_ = false;
};

double dot(const double* a, const double* b, Index n) {
  double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
  Index i = 0;
  for (; i + 4 <= n; i += 4) {
    s0 += a[i] * b[i];
    s1 += a[i + 1] * b[i + 1];
    s2 += a[i + 2] * b[i + 2];
    s3 += a[i + 3] * b[i + 3];
  }
  for (; i < n; ++i) s0 += a[i] * b[i];
  return (s0 + s1) + (s2 + s3);
}

void axpy(double h, const double* a, double* b, Index n) {
  for (Index i = 0; i < n; ++i) b[i] += h * a[i];
}

double unit(std::mt19937_64& rng) { return static_cast<double>(rng() >> 11) * 0x1p-53; }

// The columns an attempt works on: z = x - lb of the kept columns, 0 <= z <= u, with A z = b.
struct Chosen {
  std::vector<Index> col;         // p's columns
  std::vector<double> upper;      // u (may be infinite)
  std::vector<double> target;     // the LP's z
  std::vector<double> a;          // k x m, by column
  std::vector<double> side;       // b - A lb
};

// Step 1. False: no LP point, or more columns than allowed.
bool choose_columns(const MipProblem& p, const std::vector<double>& side, double cap, Index max_kept, std::mt19937_64& rng,
                    Budget& budget, LatticeEqStats& st, Chosen& out) {
  const Index n = p.num_cols(), m = p.num_rows();
  // Per column its part up to c_j with the weight, then (another column, the same entries) the part beyond.
  SparseMatrix A;
  A.num_minor = m;
  std::vector<double> cost, ub;
  std::vector<Index> of;
  A.index.reserve(2 * p.A.index.size());
  A.value.reserve(2 * p.A.value.size());
  auto put = [&](Index j, double c, double u) {
    A.index.insert(A.index.end(), p.A.index.begin() + p.A.begin(j), p.A.index.begin() + p.A.end(j));
    A.value.insert(A.value.end(), p.A.value.begin() + p.A.begin(j), p.A.value.begin() + p.A.end(j));
    A.start.push_back(static_cast<Index>(A.index.size()));
    cost.push_back(c), ub.push_back(u), of.push_back(j);
  };
  for (Index j = 0; j < n; ++j) {
    const double range = p.col_ub[j] - p.col_lb[j], w = 1.0 + 0.2 * unit(rng);
    if (!(range > 0.0)) continue;
    const double c = std::min(cap, 0.5 * range);
    put(j, -w, c);
    put(j, 0.0, range - c);
  }
  A.num_major = static_cast<Index>(of.size());
  budget.add(static_cast<long long>(A.index.size()) + A.num_major);
  DualSimplex lp;
  lp.set_seed(static_cast<unsigned>(rng() & 0x7fffffff));
  lp.load(A, cost, std::vector<double>(of.size(), 0.0), ub, side, side);
  LpOptions opt;
  opt.time_limit = budget.seconds_left();
  opt.iteration_limit = 100000;
  opt.checkpoint_every = 50;
  const long long work0 = lp.work();
  opt.checkpoint = [&, left = budget.left()](long long) { return lp.work() - work0 < left; };
  const LpStatus status = lp.solve(opt);
  budget.add_counted(lp.work() - work0);
  st.lp_iterations += lp.iterations();
  if (status != LpStatus::Optimal) return false;
  const std::vector<double> v = lp.col_values();
  std::vector<double> z(static_cast<size_t>(n), 0.0);
  for (size_t q = 0; q < of.size(); ++q) z[of[q]] += v[q];
  out = {};
  for (Index j = 0; j < n; ++j) {
    if (z[j] <= 1e-7) continue;
    out.col.push_back(j);
    out.upper.push_back(p.col_ub[j] - p.col_lb[j]);
    out.target.push_back(z[j]);
  }
  const Index k = static_cast<Index>(out.col.size());
  st.kept = k;
  if (k == 0 || k > max_kept) return false;
  out.side = side;
  out.a.assign(static_cast<size_t>(k) * m, 0.0);
  for (Index q = 0; q < k; ++q) {
    for (Index e = p.A.begin(out.col[q]); e < p.A.end(out.col[q]); ++e) {
      out.a[static_cast<size_t>(q) * m + p.A.index[e]] += p.A.value[e];
    }
  }
  return true;
}

// Rows (I | W A): the reduced basis and its orthogonalisation. Entries are integers in doubles.
class Reduction {
 public:
  Reduction(const Chosen& c, Index m) : k_(static_cast<Index>(c.col.size())), m_(m), d_(k_ + m) {
    const size_t cells = static_cast<size_t>(k_) * d_;
    b_.assign(cells, 0.0), q_.assign(cells, 0.0);
    mu_.assign(static_cast<size_t>(k_) * k_, 0.0), r_.assign(static_cast<size_t>(k_), 0.0);
    // Short columns first: fewer swaps than in the model's order.
    std::vector<double> len(static_cast<size_t>(k_));
    for (Index j = 0; j < k_; ++j) len[j] = dot(&c.a[static_cast<size_t>(j) * m], &c.a[static_cast<size_t>(j) * m], m);
    std::vector<Index> ord(static_cast<size_t>(k_));
    std::iota(ord.begin(), ord.end(), Index{0});
    std::stable_sort(ord.begin(), ord.end(), [&](Index x, Index y) { return len[x] < len[y]; });
    for (Index i = 0; i < k_; ++i) {
      own_row(i)[ord[i]] = 1.0;
      for (Index l = 0; l < m; ++l) own_row(i)[k_ + l] = kRowWeight * c.a[static_cast<size_t>(ord[i]) * m + l];
    }
  }

  // LLL (delta 0.99), a row sunk in one go through all the places where Lovasz' condition fails. False: stopped.
  bool run(Budget& budget, long long* swaps) {
    if (!orthogonalise(0, budget)) return false;
    for (Index k = 1; k < k_;) {
      if (!size_reduce(k, budget)) return false;
      // The row is size-reduced against all rows before it, so its squared length beyond rows 0 .. i - 1 follows from mu
      // and the lengths for every i.
      const double* mu = &mu_[static_cast<size_t>(k) * k_];
      Index i = k;
      double beyond = r_[k];
      while (i > 0) {
        const double with = beyond + mu[i - 1] * mu[i - 1] * r_[i - 1];
        if (with >= kDelta * r_[i - 1]) break;
        beyond = with;
        --i;
      }
      if (i == k) {
        ++k;
        continue;
      }
      *swaps += k - i;
      std::rotate(b_.begin() + cell(i), b_.begin() + cell(k), b_.begin() + cell(k + 1));
      budget.add(static_cast<long long>(k - i) * d_ / 4);
      if (!orthogonalise(i, budget)) return false;
      k = i + 1;
    }
    return true;
  }

  // The rows with no part in A: the first of them, in a reduced basis with a large W.
  Index kernel() const {
    Index i = 0;
    for (; i < k_; ++i) {
      const double* a = row(i) + k_;
      if (std::any_of(a, a + m_, [](double v) { return v != 0.0; })) break;
    }
    return i;
  }

  Index size() const { return k_; }
  const double* row(Index i) const { return b_.data() + cell(i); }
  const double* ortho(Index i) const { return q_.data() + cell(i); }
  double length2(Index i) const { return r_[i]; }

 private:
  double* own_row(Index i) { return b_.data() + cell(i); }
  std::ptrdiff_t cell(Index i) const { return static_cast<std::ptrdiff_t>(i) * d_; }

  // Row k against the rows before it, twice (modified Gram-Schmidt). False: stopped, or numbers beyond the doubles'.
  bool orthogonalise(Index k, Budget& budget) {
    double *q = q_.data() + cell(k), *mu = &mu_[static_cast<size_t>(k) * k_];
    std::copy(row(k), row(k) + d_, q);
    std::fill(mu, mu + k_, 0.0);
    for (int pass = 0; pass < 2; ++pass) {
      for (Index j = 0; j < k; ++j) {
        if (!(r_[j] > 1e-9)) continue;
        const double h = dot(q, ortho(j), d_) / r_[j];
        if (h == 0.0) continue;
        mu[j] += h;
        axpy(-h, ortho(j), q, d_);
      }
    }
    r_[k] = dot(q, q, d_);
    budget.add(static_cast<long long>(k + 1) * d_);
    return std::isfinite(r_[k]) && !budget.over();
  }

  bool size_reduce(Index k, Budget& budget) {
    for (int pass = 0; pass < 20; ++pass) {
      if (!orthogonalise(k, budget)) return false;
      double *b = own_row(k), *mu = &mu_[static_cast<size_t>(k) * k_];
      bool changed = false;
      for (Index j = k - 1; j >= 0; --j) {
        const double h = std::nearbyint(mu[j]);
        if (std::abs(mu[j]) <= 0.501 || h == 0.0) continue;
        changed = true;
        axpy(-h, row(j), b, d_);
        axpy(-h, &mu_[static_cast<size_t>(j) * k_], mu, j);
        mu[j] -= h;
        budget.add((d_ + j) / 4);
      }
      if (!changed) return true;
      if (std::any_of(b, b + d_, [](double v) { return !(std::abs(v) <= kMaxEntry); })) return false;
    }
    return true;
  }

  Index k_, m_, d_;
  std::vector<double> b_, q_, mu_, r_;
};

// Step 2's point: z = sum_i q_i row(K + i) with A z = side, q integer. The rows from K on span the lattice A Z^k; solved
// by Gauss-Jordan with partial pivoting. False: no integer solution found.
bool particular_point(const Reduction& red, Index K, Index m, const std::vector<double>& side, Budget& budget,
                      std::vector<double>& z) {
  const Index R = red.size() - K, k = red.size();
  const size_t width = static_cast<size_t>(R) + 1;
  std::vector<double> M(static_cast<size_t>(m) * width);
  for (Index i = 0; i < m; ++i) {
    for (Index j = 0; j < R; ++j) M[i * width + j] = red.row(K + j)[k + i] / kRowWeight;
    M[i * width + R] = side[i];
  }
  std::vector<Index> pivot;
  Index rank = 0;
  for (Index c = 0; c < R && rank < m; ++c) {
    Index best = rank;
    for (Index i = rank; i < m; ++i) {
      if (std::abs(M[i * width + c]) > std::abs(M[best * width + c])) best = i;
    }
    if (std::abs(M[best * width + c]) < 1e-9) continue;
    std::swap_ranges(M.begin() + static_cast<std::ptrdiff_t>(best * width),
                     M.begin() + static_cast<std::ptrdiff_t>((best + 1) * width),
                     M.begin() + static_cast<std::ptrdiff_t>(rank * width));
    for (Index i = 0; i < m; ++i) {
      if (i == rank || M[i * width + c] == 0.0) continue;
      const double h = M[i * width + c] / M[rank * width + c];
      for (Index j = c; j <= R; ++j) M[i * width + j] -= h * M[rank * width + j];
    }
    pivot.push_back(c);
    ++rank;
  }
  budget.add(static_cast<long long>(rank) * m * (R + 1) / 2);
  z.assign(static_cast<size_t>(k), 0.0);
  for (Index i = 0; i < m; ++i) {
    if (i >= rank) {
      if (std::abs(M[i * width + R]) > 1e-6) return false;
      continue;
    }
    const double v = M[i * width + R] / M[i * width + pivot[i]], h = std::nearbyint(v);
    if (!(std::abs(v - h) <= 1e-6)) return false;
    axpy(h, red.row(K + pivot[i]), z.data(), k);
  }
  return std::all_of(z.begin(), z.end(), [](double v) { return std::abs(v) <= kMaxEntry; });
}

double miss2(double z, double u) {
  const double d = z < 0.0 ? z : z > u ? z - u : 0.0;
  return d * d;
}

double total_miss(const std::vector<double>& z, const std::vector<double>& u) {
  double s = 0.0;
  for (size_t j = 0; j < z.size(); ++j) s += miss2(z[j], u[j]);
  return s;
}

// Step 4: z moved by +- one kernel vector at a time, the temperature falling from 3 to 0.06 in each cycle. True once
// every column is within its bounds. *best: the least total seen.
bool anneal(const Reduction& red, Index K, const std::vector<double>& u, long long work_limit, std::mt19937_64& rng,
            Budget& budget, std::vector<double>& z, double* best, long long* moves) {
  const Index k = red.size();
  std::vector<Index> start(1, 0), at;
  std::vector<double> val;
  for (Index i = 0; i < K; ++i) {
    for (Index j = 0; j < k; ++j) {
      if (red.row(i)[j] != 0.0) at.push_back(j), val.push_back(red.row(i)[j]);
    }
    start.push_back(static_cast<Index>(at.size()));
  }
  double E = total_miss(z, u);
  *best = std::min(*best, E);
  long long used = 0;
  while (E > 0.0 && used < work_limit && !budget.over()) {
    const double at_cycle = std::fmod(static_cast<double>(used) / static_cast<double>(work_limit) * kAnnealCycles, 1.0);
    const double T = 3.0 * std::pow(0.02, at_cycle);
    long long batch = 0;
    for (int q = 0; q < 1000 && E > 0.0; ++q) {
      const std::uint64_t draw = rng();
      const Index i = static_cast<Index>((draw >> 1) % static_cast<std::uint64_t>(K));
      const double s = draw & 1 ? 1.0 : -1.0;
      double dE = 0.0;
      for (Index e = start[i]; e < start[i + 1]; ++e) {
        const double v = z[at[e]], c = u[at[e]];
        dE += miss2(v + s * val[e], c) - miss2(v, c);
      }
      batch += 8 + 2 * (start[i + 1] - start[i]);
      ++*moves;
      if (dE > 0.0 && unit(rng) >= std::exp(-dE / T)) continue;
      for (Index e = start[i]; e < start[i + 1]; ++e) z[at[e]] += s * val[e];
      E += dE;
      *best = std::min(*best, E);
    }
    used += batch;
    budget.add(batch);
  }
  return E <= 0.0;
}

}  // namespace

int lattice_eq_mode() {
  static const int mode = [] {
    const char* v = std::getenv("MILP_LATTICE_EQ");
    return !v || !*v ? 1 : std::atoi(v);  // on by default since T-1092
  }();
  const int o = g_mode_override.load(std::memory_order_relaxed);
  return o >= 0 ? o : mode;
}

void set_lattice_eq_mode(int mode) { g_mode_override.store(mode, std::memory_order_relaxed); }

LatticeEqScan scan_lattice_eq(const MipProblem& p) {
  Timer timer;
  LatticeEqScan s;
  s.rows = p.num_rows(), s.cols = p.num_cols();
  s.reason = [&]() -> const char* {
    const Index n = s.cols, m = s.rows;
    if (m < 1 || m > kLatticeEqMaxRows) return "the number of rows";
    if (n <= m || n > kLatticeEqMaxCols) return "the number of columns";
    if (!p.implications.empty() || p.nonlinear() || p.quadratic()) return "more than linear rows";
    for (Index i = 0; i < m; ++i) {
      if (p.row_lb[i] != p.row_ub[i]) return "a row that is not an equation";
      if (!integral(p.row_lb[i], kMaxSide)) return "a side that is not an integer";
    }
    std::vector<double> size(static_cast<size_t>(m), 0.0);
    std::vector<char> uneven(static_cast<size_t>(m), 0);
    for (Index j = 0; j < n; ++j) {
      if (!p.is_int[j]) return "a continuous column";
      if (!std::isfinite(p.col_lb[j])) return "a column without a finite lower bound";
      if (!integral(p.col_lb[j], kMaxSide) || (std::isfinite(p.col_ub[j]) && !integral(p.col_ub[j], kMaxSide))) {
        return "a column bound that is not an integer up to 2^40";
      }
      for (Index e = p.A.begin(j); e < p.A.end(j); ++e) {
        const double a = std::abs(p.A.value[e]);
        const Index i = p.A.index[e];
        if (!integral(a, kMaxCoef)) return "a coefficient that is not an integer";
        if (a == 0.0) continue;
        s.max_coef = std::max(s.max_coef, a);
        if (size[i] == 0.0) size[i] = a;
        else if (size[i] != a) uneven[i] = 1;
      }
    }
    s.uneven = static_cast<Index>(std::count(uneven.begin(), uneven.end(), 1));
    if (s.uneven == 0) return "rows with equal coefficients only";
    std::vector<double> side;
    return shifted_sides(p, side) ? nullptr : "lower bounds too large for exact sums";
  }();
  s.recognised = s.reason == nullptr;
  s.seconds = timer.elapsed();
  return s;
}

void log_lattice_eq(const Logger& log, const LatticeEqScan& s) {
  if (s.recognised) {
    log.log(1, "Lattice equations (MILP_LATTICE_EQ=%d): %d equations of %d integer columns, %d with unequal coefficients, "
               "the largest %.0f; %.3g ms\n",
            lattice_eq_mode(), s.rows, s.cols, s.uneven, s.max_coef, 1e3 * s.seconds);
  } else {
    log.log(2, "Lattice equations (MILP_LATTICE_EQ=%d): not a system of integer equality knapsacks (%s); %.3g ms\n",
            lattice_eq_mode(), s.reason, 1e3 * s.seconds);
  }
}

bool lattice_eq_step(const MipProblem& p, const LatticeEqLimits& limits, std::vector<double>& sol, LatticeEqStats* stats) {
  Timer timer;
  LatticeEqStats own;
  LatticeEqStats& st = stats ? *stats : own;
  st = {};
  Budget budget(limits, timer);
  std::mt19937_64 rng(0x9E3779B97F4A7C15ull ^ limits.seed);
  const Index n = p.num_cols(), m = p.num_rows();
  std::vector<double> side;
  const bool exact = shifted_sides(p, side);  // true where the scan recognised p
  budget.add(n + static_cast<long long>(p.A.index.size()));
  constexpr double kCaps[] = {3.0, 5.0, 8.0};
  bool found = false;
  for (int a = 0; exact && !found && a < limits.attempts && !budget.over(); ++a) {
    ++st.attempts;
    Chosen c;
    if (!choose_columns(p, side, kCaps[a % 3], limits.max_kept, rng, budget, st, c)) continue;
    Reduction red(c, m);
    if (!red.run(budget, &st.swaps)) continue;
    ++st.lattices;
    const Index K = st.kernel = red.kernel();
    std::vector<double> z;
    if (!particular_point(red, K, m, c.side, budget, z)) {
      ++st.no_integer;
      continue;
    }
    // Step 3. The kernel rows and their orthogonal parts are 0 in the rows' places.
    const Index k = red.size();
    std::vector<double> t(static_cast<size_t>(k));
    for (Index j = 0; j < k; ++j) t[j] = z[j] - c.target[j];
    for (Index i = K - 1; i >= 0; --i) {
      const double h = std::nearbyint(dot(t.data(), red.ortho(i), k) / red.length2(i));
      if (h == 0.0) continue;
      axpy(-h, red.row(i), t.data(), k);
      axpy(-h, red.row(i), z.data(), k);
    }
    budget.add(static_cast<long long>(K) * k);
    double best = total_miss(z, c.upper);
    bool inside = best <= 0.0;
    const long long anneal_work = std::min(limits.anneal_work, kAnnealPerCell * K * k);
    if (!inside && K > 0) inside = anneal(red, K, c.upper, anneal_work, rng, budget, z, &best, &st.moves);
    if (st.miss < 0.0 || best < st.miss) st.miss = best;
    if (!inside) continue;
    std::vector<double> x(p.col_lb);
    for (Index j = 0; j < k; ++j) x[c.col[j]] += z[j];
    budget.add(n + static_cast<long long>(p.A.index.size()));
    if (!point_holds(p, x)) {
      ++st.refused;
      continue;
    }
    sol = std::move(x);
    found = true;
  }
  st.exhausted = !found && budget.over();
  st.work = budget.done();
  ++g_steps, g_found += found;
  return found;
}

LatticeEqCounts lattice_eq_counts() { return {g_steps.load(), g_found.load()}; }

}  // namespace milp
