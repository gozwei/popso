#include "milp/lp/crossover.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>

#include "milp/core/interrupt.hpp"
#include "milp/core/timer.hpp"
#include "milp/core/work.hpp"
#include "milp/lp/lu.hpp"

namespace milp {

namespace {

// The stop flag, an interrupt of the solve or the thread's deadline (core/interrupt.hpp).
bool stop_requested(const std::atomic<bool>* stop) {
  return (stop && stop->load(std::memory_order_relaxed)) || interrupted_or_expired();
}

// Read at every crossover (not once per process), so that tests can set them.
int env_int(const char* name) {
  const char* v = std::getenv(name);
  return v ? std::atoi(v) : 0;
}

// How a variable became nonbasic (MILP_XO_TRACE's account of the dual infeasibilities left for the clean-up).
enum Origin : signed char {
  kFromStart,         // nonbasic in the starting basis (the ranking)
  kFromReplaced,      // a dependent column replaced by a logical in a factorization
  kFromDualPush1,     // left the basis in the first dual push
  kFromPushTarget,    // a superbasic moved to its bound by the primal push
  kFromPushLeave,     // a basic variable that blocked a primal push step and left the basis
  kFromDualPush2,     // left the basis in the second dual push
  kNumOrigins
};
const char* const kOriginName[kNumOrigins] = {"start", "replaced", "dual push 1", "push target", "push leave",
                                              "dual push 2"};

// Thrown by Crossover::factorize when the LU factorization stopped at an interrupt, the deadline or its storage bound,
// and by Crossover::poll at the caller's word or the work stop.
struct CrossoverAborted {};

class Crossover {
 public:
  Crossover(const SparseMatrix& A, const std::vector<double>& cost, const std::vector<double>& col_lb,
            const std::vector<double>& col_ub, const std::vector<double>& row_lb, const std::vector<double>& row_ub)
      : A_(A), n_(A.num_major), m_(A.num_minor) {
    const Index N = n_ + m_;
    lo_.resize(static_cast<size_t>(N));
    hi_.resize(static_cast<size_t>(N));
    cost_.assign(static_cast<size_t>(N), 0.0);
    for (Index j = 0; j < n_; ++j) lo_[j] = col_lb[j], hi_[j] = col_ub[j], cost_[j] = cost[j];
    for (Index i = 0; i < m_; ++i) lo_[n_ + i] = -row_ub[i], hi_[n_ + i] = -row_lb[i];
    At_ = A.transpose();
    carry_y_ = env_int("MILP_XO_CARRY_Y") != 0;
    pivcheck_ = env_int("MILP_XO_PIVCHECK") != 0;
    drop_ = env_int("MILP_XO_DROP") != 0;
    trace_ = env_int("MILP_XO_TRACE") != 0;
  }

  Basis run(const std::vector<double>& x, const std::vector<double>& y, CrossoverStats* st,
            const std::atomic<bool>* stop);

  bool count_work = false;               // crossover()'s arguments
  const std::function<bool()>* go_on = nullptr;
  const Basis* start_basis = nullptr;
  long long lu_storage_limit = 0;
  long long lu_storage_peak = 0;  // of its factorizations (CrossoverStats)
  bool lu_over_storage() const { return lu_.over_storage(); }

 private:
  const std::atomic<bool>* stop_ = nullptr;  // run()'s flag, for the LU factorizations
  // The work of one solve with the basis factors whose result has c nonzeros: the entries of the factors and updates,
  // or fewer where the result is short (as the simplex counts its solves, without a look at the entries passed).
  void count_solve(Index c) const {
    if (!count_work) return;
    const long long f = static_cast<long long>(lu_.factor_nnz()) + lu_.eta_nnz();
    work::add(std::min(f, 4 * (f / std::max<Index>(1, m_) + 1) * c) + c);
  }
  void count(long long w) const {
    if (count_work) work::add(w);
  }
  // Every 64 pushes: true ends the push (stop flag, interrupt, deadline).
  bool poll(const std::atomic<bool>* stop) const {
    if ((count_work && work::stop_reached()) || (go_on != nullptr && *go_on && !(*go_on)())) throw CrossoverAborted{};
    return stop_requested(stop);
  }
  void column(Index k, HVector& v) const {
    v.clear();
    if (k < n_) {
      for (Index p = A_.begin(k); p < A_.end(k); ++p) {
        v.dense[A_.index[p]] = A_.value[p];
        v.nz[v.count++] = A_.index[p];
      }
    } else {
      v.dense[k - n_] = 1.0;
      v.nz[v.count++] = k - n_;
    }
  }
  // Factorizes basic_; dependent columns are replaced by logicals (the old variable goes to its
  // nearest bound). Returns the number replaced.
  Index factorize();
  void compute_basic_values();
  double ptol(Index k, double bound) const { return 1e-9 * (1.0 + std::abs(bound)); }
  // A basic variable this close to a bound may leave the basis there in the dual push.
  double btol(Index k, double bound) const { return 1e-7 * (1.0 + std::abs(bound)); }
  void make_nonbasic(Index k);  // status from the value (snapped to a bound if close)
  // The duals of basic_ itself (B^T y = c_B), and a variable's reduced cost with duals y.
  void basis_duals(std::vector<double>& y) const {
    y.resize(static_cast<size_t>(m_));
    for (Index p = 0; p < m_; ++p) y[p] = cost_[basic_[p]];
    lu_.btran(y);
    count_solve(m_);
  }
  double reduced_cost(Index k, const std::vector<double>& y) const {
    if (k >= n_) return -y[k - n_];
    double s = cost_[k];
    for (Index p = A_.begin(k); p < A_.end(k); ++p) s -= A_.value[p] * y[A_.index[p]];
    return s;
  }
  // Dual push: basic variables with a nonzero reduced cost (w.r.t. the duals y, on the first call the
  // interior point's) leave the basis at their bound, or get a zero reduced cost by a dual step; y
  // takes the dual steps. Returns the pivots.
  long long dual_push(std::vector<double>& y, const std::atomic<bool>* stop, Index* candidates);
  void set_origin(Index k, Origin o) {
    if (!origin_.empty()) origin_[k] = o;
  }
  // The phase in which a basic variable entered the basis (kFromPushTarget: the primal push).
  void set_entered(Index k, Origin o) {
    if (!entered_.empty()) entered_[k] = o;
  }
  // MILP_XO_TRACE: the dual infeasibilities of the final basis (w.r.t. its own duals) by origin and
  // size, and the basic reduced costs w.r.t. the dual push's duals y.
  void trace_duals(const std::vector<double>& y) const;
  // MILP_XO_TRACE: basic variables with a reduced cost w.r.t. y above the dual push's tolerance (candidates
  // of the dual push, at a bound with the wrong sign, between their bounds), at a point of the run.
  void trace_basics(const char* when, const std::vector<double>& y) const;

  // MILP_XO_CARRY_Y=1 (off): the second dual push continues from the duals the first one reached
  // instead of starting again from the interior point's (which dropped the first pass's dual steps).
  bool carry_y_ = false;
  // MILP_XO_PIVCHECK=1 (off): the dual push refuses a pivot below 1e-7 of its column's largest entry (the
  // row's ratio test only sees the row; such a pivot makes the basis nearly singular and spoils the duals
  // of every later step).
  bool pivcheck_ = false;
  // MILP_XO_DROP=1 (off): before the ranking, a variable whose reduced cost points away from a bound
  // nearer than |d| moves to that bound (the primal half of a drop to complementarity: the interior
  // point's near-active variables otherwise stay basic or superbasic with nonzero reduced costs).
  bool drop_ = false;
  bool trace_ = false;  // MILP_XO_TRACE=1: XOTRACE lines on stderr (diagnostics only)
  Origin phase_ = kFromStart;  // the phase running (for set_origin in the dual push)
  std::vector<Origin> origin_;  // per variable, with trace_ only
  std::vector<Origin> entered_;  // per variable, with trace_ only

  const SparseMatrix& A_;
  SparseMatrix At_;
  Index n_, m_;
  std::vector<double> lo_, hi_, cost_;
  std::vector<double> v_;
  std::vector<double> wlo_, whi_;  // working bounds of the push (shifted for infeasible basics)
  std::vector<VarStatus> status_;
  std::vector<Index> basic_;
  LuFactor lu_;
  HVector col_;
};

Index Crossover::factorize() {
  std::vector<Index> start(static_cast<size_t>(m_) + 1, 0), index;
  std::vector<double> value;
  for (Index p = 0; p < m_; ++p) {
    column(basic_[p], col_);
    for (Index k = 0; k < col_.count; ++k) {
      index.push_back(col_.nz[k]);
      value.push_back(col_.dense[col_.nz[k]]);
    }
    start[p + 1] = static_cast<Index>(index.size());
  }
  col_.clear();
  std::vector<std::pair<Index, Index>> replaced;
  lu_.interruptible = true;
  lu_.stop = stop_;
  lu_.storage_limit = lu_storage_limit;
  lu_.factorize(m_, start, index, value, &replaced);
  lu_storage_peak = std::max(lu_storage_peak, lu_.storage_peak());
  if (lu_.aborted()) throw CrossoverAborted{};
  count(DualSimplex::factor_charge(4LL * static_cast<long long>(index.size()) + 8LL * lu_.factor_nnz(), lu_));
  for (auto [p, row] : replaced) {
    const Index old = basic_[p];
    basic_[p] = n_ + row;
    status_[n_ + row] = VarStatus::Basic;
    set_entered(n_ + row, kFromReplaced);
    make_nonbasic(old);
    set_origin(old, kFromReplaced);
  }
  if (trace_ && !replaced.empty()) std::fprintf(stderr, "XOTRACE factorize: %zu replaced\n", replaced.size());
  return static_cast<Index>(replaced.size());
}

void Crossover::make_nonbasic(Index k) {
  const double l = lo_[k], u = hi_[k];
  double& v = v_[k];
  if (is_finite(l) && v <= l + ptol(k, l)) v = l, status_[k] = VarStatus::AtLower;
  else if (is_finite(u) && v >= u - ptol(k, u)) v = u, status_[k] = VarStatus::AtUpper;
  else if (!is_finite(l) && !is_finite(u) && std::abs(v) <= 1e-9) v = 0.0, status_[k] = VarStatus::AtZero;
  else status_[k] = VarStatus::AtZero;  // superbasic: the caller pushes it (value kept)
}

void Crossover::compute_basic_values() {
  // B v_B = -N v_N.
  std::vector<double> rhs(static_cast<size_t>(m_), 0.0);
  for (Index k = 0; k < n_ + m_; ++k) {
    if (status_[k] == VarStatus::Basic || v_[k] == 0.0) continue;
    if (k < n_) {
      for (Index p = A_.begin(k); p < A_.end(k); ++p) rhs[A_.index[p]] -= A_.value[p] * v_[k];
    } else {
      rhs[k - n_] -= v_[k];
    }
  }
  lu_.ftran(rhs);
  for (Index p = 0; p < m_; ++p) v_[basic_[p]] = rhs[p];
  count_solve(m_);
  count(A_.nnz());
}

Basis Crossover::run(const std::vector<double>& x, const std::vector<double>& y_in, CrossoverStats* st,
                     const std::atomic<bool>* stop) {
  stop_ = stop;
  const Index N = n_ + m_;
  Timer timer;
  // No duals given (a primal point only): rank by the costs, no dual push.
  const bool have_y = !y_in.empty();
  const std::vector<double> y_zero(have_y ? 0 : static_cast<size_t>(m_), 0.0);
  const std::vector<double>& y = have_y ? y_in : y_zero;
  if (trace_) origin_.assign(static_cast<size_t>(N), kFromStart), entered_.assign(static_cast<size_t>(N), kFromStart);
  col_.resize(m_);
  v_.assign(static_cast<size_t>(N), 0.0);
  std::vector<double> d(static_cast<size_t>(N), 0.0);
  for (Index j = 0; j < n_; ++j) {
    v_[j] = std::clamp(x[j], lo_[j], hi_[j]);
    double s = cost_[j];
    for (Index p = A_.begin(j); p < A_.end(j); ++p) {
      v_[n_ + A_.index[p]] -= A_.value[p] * v_[j];
      s -= A_.value[p] * y[A_.index[p]];
    }
    d[j] = s;
  }
  for (Index i = 0; i < m_; ++i) d[n_ + i] = -y[i];
  if (drop_ && have_y) {
    double cmax = 0.0;
    for (Index j = 0; j < n_; ++j) cmax = std::max(cmax, std::abs(cost_[j]));
    const double dtol = 1e-9 * (1.0 + cmax);
    auto drop = [&](Index k) {
      if (std::abs(d[k]) <= dtol) return 0;
      const double b = d[k] > 0.0 ? lo_[k] : hi_[k];
      if (!is_finite(b) || v_[k] == b || std::abs(v_[k] - b) > std::abs(d[k])) return 0;
      v_[k] = b;
      return 1;
    };
    Index dropped_x = 0, dropped_s = 0;
    for (Index j = 0; j < n_; ++j) dropped_x += drop(j);
    if (dropped_x > 0) {
      for (Index i = 0; i < m_; ++i) v_[n_ + i] = 0.0;
      for (Index j = 0; j < n_; ++j) {
        for (Index p = A_.begin(j); p < A_.end(j); ++p) v_[n_ + A_.index[p]] -= A_.value[p] * v_[j];
      }
    }
    for (Index i = 0; i < m_; ++i) dropped_s += drop(n_ + i);
    if (trace_) std::fprintf(stderr, "XOTRACE drop: %d structurals, %d logicals to their bound\n", dropped_x, dropped_s);
  }

  // Rank: distance to the nearest bound over |reduced cost| (free variables first).
  std::vector<double> score(static_cast<size_t>(N));
  for (Index k = 0; k < N; ++k) {
    const double l = lo_[k], u = hi_[k];
    double dist = 1e30;
    if (is_finite(l)) dist = std::min(dist, v_[k] - l);
    if (is_finite(u)) dist = std::min(dist, u - v_[k]);
    dist = std::max(dist, 0.0);
    if (l == u) dist = -1.0;  // fixed: never basic by choice
    score[k] = dist / std::max(std::abs(d[k]), 1e-12);
    if (dist < 0.0) score[k] = -1.0;
  }
  std::vector<Index> order(static_cast<size_t>(N));
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](Index a, Index b) { return score[a] > score[b]; });
  const bool from_start = start_basis != nullptr && !have_y && start_basis->status.size() == static_cast<size_t>(N);
  if (from_start) {
    std::stable_partition(order.begin(), order.end(),
                          [&](Index k) { return start_basis->status[k] == VarStatus::Basic; });
  }
  count(2LL * A_.nnz() + 20LL * N);  // the reduced costs, the ranking and its sort

  status_.assign(static_cast<size_t>(N), VarStatus::AtLower);
  basic_.assign(order.begin(), order.begin() + m_);
  for (Index p = 0; p < m_; ++p) status_[basic_[p]] = VarStatus::Basic;
  for (Index k = 0; k < N; ++k) {
    if (status_[k] != VarStatus::Basic) make_nonbasic(k);
  }
  Index replaced = 0;
  // A strict pivot tolerance keeps the starting basis well conditioned: nearly dependent columns
  // are replaced by logicals (an ill-conditioned basis would turn the interior point's small
  // residuals into large basic infeasibilities).
  lu_.pivot_tolerance = 1e-7;
  for (int round = 0; round < 5; ++round) {
    const Index r = factorize();
    replaced += r;
    if (r == 0) break;
  }
  lu_.pivot_tolerance = LuFactor().pivot_tolerance;
  compute_basic_values();
  if (trace_) {
    std::fprintf(stderr, "XOTRACE start basis: %d replaced, %.2fs\n", replaced, timer.elapsed());
    trace_basics("in the start basis", y);
  }

  // Dual push first: it exchanges basic variables at a bound with a nonzero reduced cost for
  // nonbasic ones without changing the primal point; the primal push after it keeps the reduced
  // costs (its entering variables have zero reduced costs), so the result is close to optimal.
  std::vector<double> ydp = y;  // the dual push's duals
  if (have_y) {
    Index cand = 0;
    phase_ = kFromDualPush1;
    const long long dp = dual_push(ydp, stop, &cand);
    if (st) st->dual_pivots = dp, st->dual_candidates = cand;
    factorize();
    compute_basic_values();
    if (trace_) {
      std::fprintf(stderr, "XOTRACE dual push 1: %d candidates, %lld pivots, done at %.2fs\n", cand, dp, timer.elapsed());
      trace_basics("after dual push 1", ydp);
    }
  }
  const double t_push = timer.elapsed();
  // Primal push of the superbasics.
  std::vector<Index> super;
  for (Index k = 0; k < N; ++k) {
    if (status_[k] == VarStatus::AtZero && !(v_[k] == 0.0 && !is_finite(lo_[k]) && !is_finite(hi_[k]))) super.push_back(k);
  }
  if (st) st->superbasics = static_cast<Index>(super.size()), st->replaced = replaced;
  // From a start basis: its own duals, which every pivot moves. Pushed towards where its reduced cost points, a
  // superbasic that enters takes that cost to the variable that leaves for the bound where it belongs (a primal simplex
  // pivot); pushed by the cost alone, near an optimal basis, it would leave a dual infeasibility at every second push.
  HVector rho;
  double push_dtol = 1e-9;
  if (from_start && !super.empty()) {
    double cmax = 0.0;
    for (Index j = 0; j < n_; ++j) cmax = std::max(cmax, std::abs(cost_[j]));
    push_dtol *= 1.0 + cmax;
    basis_duals(ydp);
    rho.resize(m_);
  }
  long long pushes = 0, pivots = 0;
  double dens = -1.0;
  // Working bounds: a basic variable that is infeasible (the interior point's residuals) gets its
  // violated bound shifted to its value, so it can leave the basis there without changing the
  // primal point (snapping it would push the error into the other basic variables at every such
  // pivot). The shifts are removed once at the end.
  wlo_ = lo_;
  whi_ = hi_;
  auto shift_basics = [&] {
    for (Index p = 0; p < m_; ++p) {
      const Index b = basic_[p];
      wlo_[b] = std::min(wlo_[b], v_[b]);
      whi_[b] = std::max(whi_[b], v_[b]);
    }
  };
  shift_basics();
  for (Index q : super) {
    if ((pushes & 63) == 0 && poll(stop)) break;
    if (status_[q] != VarStatus::AtZero) continue;
    const double l = lo_[q], u = hi_[q];
    const double dq = from_start ? reduced_cost(q, ydp) : d[q];
    double target = 0.0;
    if (is_finite(l) && is_finite(u)) {
      if (dq > push_dtol) target = l;
      else if (dq < -push_dtol) target = u;
      else target = (v_[q] - l <= u - v_[q]) ? l : u;
    } else if (is_finite(l)) {
      target = l;
    } else if (is_finite(u)) {
      target = u;
    } else {
      target = 0.0;
    }
    // Towards an infinite side as well: at an optimal point a row stops it at once (a bound of the presolved LP that the
    // row implied), and the other way would leave the optimum.
    if (from_start && std::abs(dq) > push_dtol) target = dq > 0.0 ? l : u;
    double dist = std::abs(target - v_[q]);
    double dir = target >= v_[q] ? 1.0 : -1.0;
    ++pushes;
    column(q, col_);
    lu_.ftran(col_, dens);
    count_solve(col_.count);
    dens = 0.9 * (dens < 0 ? 0.0 : dens) + 0.1 * static_cast<double>(col_.count) / std::max<Index>(1, m_);
    // Basic variable at position p changes by rate * t, rate = -dir * alpha_p. Pivots below
    // piv_tol (relative to the column's largest entry) are not used.
    double amax = 0.0;
    for (Index e = 0; e < col_.count; ++e) amax = std::max(amax, std::abs(col_.dense[col_.nz[e]]));
    const double piv_tol = std::max(1e-9, 1e-7 * amax);
    const auto longest_step = [&](double direction) {
      double most = kInf;
      for (Index e = 0; e < col_.count; ++e) {
        const Index p = col_.nz[e];
        const double a = col_.dense[p];
        if (std::abs(a) <= piv_tol) continue;
        const Index b = basic_[p];
        const double rate = -direction * a;
        if (rate < 0.0 && is_finite(wlo_[b])) most = std::min(most, std::max(0.0, v_[b] - wlo_[b] + ptol(b, lo_[b])) / -rate);
        else if (rate > 0.0 && is_finite(whi_[b])) most = std::min(most, std::max(0.0, whi_[b] - v_[b] + ptol(b, hi_[b])) / rate);
      }
      return most;
    };
    double tmax = longest_step(dir);
    if (!is_finite(target) && !is_finite(tmax)) {  // nothing stops it: a reduced cost of rounding, no ray
      target = is_finite(l) ? l : is_finite(u) ? u : 0.0;
      dist = std::abs(target - v_[q]);
      dir = target >= v_[q] ? 1.0 : -1.0;
      tmax = longest_step(dir);
    }
    if (tmax >= dist) {
      for (Index e = 0; e < col_.count; ++e) {
        const Index p = col_.nz[e];
        v_[basic_[p]] -= dir * dist * col_.dense[p];
      }
      v_[q] = target;
      status_[q] = !is_finite(l) && !is_finite(u) ? VarStatus::AtZero : target == l ? VarStatus::AtLower : VarStatus::AtUpper;
      set_origin(q, kFromPushTarget);
      continue;
    }
    // Harris pass 2: the largest pivot among the blocking candidates.
    Index r = -1;
    double best = 0.0, t = 0.0;
    bool to_lower = true;
    for (Index e = 0; e < col_.count; ++e) {
      const Index p = col_.nz[e];
      const double a = col_.dense[p];
      if (std::abs(a) <= piv_tol) continue;
      const Index b = basic_[p];
      const double rate = -dir * a;
      double ratio = 0.0;
      bool lower = true;
      if (rate < 0.0 && is_finite(wlo_[b])) ratio = std::max(0.0, v_[b] - wlo_[b]) / -rate, lower = true;
      else if (rate > 0.0 && is_finite(whi_[b])) ratio = std::max(0.0, whi_[b] - v_[b]) / rate, lower = false;
      else continue;
      if (ratio <= tmax && std::abs(a) > best) best = std::abs(a), r = p, t = ratio, to_lower = lower;
    }
    if (r < 0) continue;  // cannot happen (tmax finite); keep the superbasic
    const Index leave = basic_[r];
    for (Index e = 0; e < col_.count; ++e) {
      const Index p = col_.nz[e];
      v_[basic_[p]] -= dir * t * col_.dense[p];
    }
    v_[q] += dir * t;
    v_[leave] = to_lower ? wlo_[leave] : whi_[leave];
    status_[leave] = to_lower ? VarStatus::AtLower : VarStatus::AtUpper;
    set_origin(leave, kFromPushLeave);
    if (from_start && dq != 0.0) {
      // The duals of the basis with q in place of `leave`: d_q becomes 0 by a step along row r of B^-1.
      rho.clear();
      rho.dense[r] = 1.0;
      rho.nz[rho.count++] = r;
      lu_.btran(rho);
      count_solve(rho.count);
      const double step = dq / col_.dense[r];
      for (Index e = 0; e < rho.count; ++e) ydp[rho.nz[e]] += step * rho.dense[rho.nz[e]];
    }
    lu_.update(r, col_);
    basic_[r] = q;
    status_[q] = VarStatus::Basic;
    set_entered(q, kFromPushTarget);
    ++pivots;
    if (lu_.num_updates() >= 1000 || lu_.wants_refactor()) {
      factorize();
      compute_basic_values();
      shift_basics();
      if (from_start) basis_duals(ydp);
    }
  }
  col_.clear();
  // Remove the shifts: nonbasic variables go to their true bounds.
  for (Index k = 0; k < N; ++k) {
    if (status_[k] == VarStatus::AtLower && v_[k] != lo_[k]) v_[k] = lo_[k];
    else if (status_[k] == VarStatus::AtUpper && v_[k] != hi_[k]) v_[k] = hi_[k];
  }
  if (st) st->pushes = pushes, st->pivots = pivots;
  if (lu_.num_updates() > 0) factorize();
  compute_basic_values();
  if (trace_) {
    std::fprintf(stderr, "XOTRACE primal push: %zu superbasics, %lld pushes, %lld pivots, %.2fs (done at %.2fs)\n",
                 super.size(), pushes, pivots, timer.elapsed() - t_push, timer.elapsed());
    trace_basics("after the primal push (dual push 1's duals)", ydp);
    trace_basics("after the primal push (the interior point's duals)", y);
  }
  if (!from_start) {
    // Second dual push: variables that the primal push moved to a bound while basic. Without
    // MILP_XO_CARRY_Y from the interior point's duals again.
    Index cand = 0;
    if (!carry_y_) ydp = y;
    phase_ = kFromDualPush2;
    const long long dp = dual_push(ydp, stop, &cand);
    if (st) st->dual_pivots += dp, st->dual_candidates += cand;
    factorize();
    compute_basic_values();
    if (trace_) {
      std::fprintf(stderr, "XOTRACE dual push 2: %d candidates, %lld pivots, done at %.2fs\n", cand, dp, timer.elapsed());
      trace_basics("after dual push 2", ydp);
    }
  }
  {
    double worst = 0.0;
    Index cnt = 0;
    for (Index p = 0; p < m_; ++p) {
      const Index b = basic_[p];
      const double viol = std::max(lo_[b] - v_[b], v_[b] - hi_[b]);
      if (viol > 1e-9 * (1.0 + std::abs(v_[b]))) ++cnt;
      worst = std::max(worst, viol);
    }
    if (st) st->primal_infeasibilities = cnt, st->max_primal_infeasibility = worst;
    if (trace_) std::fprintf(stderr, "XOTRACE end: %d primal infeasible basics, max %.3g\n", cnt, worst);
  }
  if (trace_ && have_y) trace_duals(ydp);

  Basis basis;
  basis.status = status_;
  return basis;
}

long long Crossover::dual_push(std::vector<double>& y, const std::atomic<bool>* stop, Index* candidates) {
  const Index N = n_ + m_;
  // Reduced costs with the duals y: d = c - [A I]^T y.
  std::vector<double> d(static_cast<size_t>(N));
  double cmax = 0.0;
  for (Index j = 0; j < n_; ++j) {
    double s = cost_[j];
    for (Index p = A_.begin(j); p < A_.end(j); ++p) s -= A_.value[p] * y[A_.index[p]];
    d[j] = s;
    cmax = std::max(cmax, std::abs(cost_[j]));
  }
  for (Index i = 0; i < m_; ++i) d[n_ + i] = -y[i];
  const double dtol = 1e-9 * (1.0 + cmax);
  // Candidates: basic variables at a bound with a reduced cost pointing away from it (they belong
  // there as nonbasics), largest first.
  std::vector<std::pair<double, Index>> cand;
  for (Index p = 0; p < m_; ++p) {
    const Index j = basic_[p];
    if (std::abs(d[j]) <= dtol) continue;
    const bool at_lo = is_finite(lo_[j]) && v_[j] <= lo_[j] + btol(j, lo_[j]);
    const bool at_hi = is_finite(hi_[j]) && v_[j] >= hi_[j] - btol(j, hi_[j]);
    if ((at_lo && d[j] > 0.0) || (at_hi && d[j] < 0.0)) cand.emplace_back(-std::abs(d[j]), j);
  }
  std::sort(cand.begin(), cand.end());
  count(A_.nnz() + 2LL * N);
  *candidates = static_cast<Index>(cand.size());
  long long tr_visited = 0, tr_noblock = 0, tr_rho = 0, tr_touched = 0, tr_bcnt = 0, tr_small = 0, tr_incons = 0;
  long long tr_refused = 0;  // pivots refused by MILP_XO_PIVCHECK
  long long tr_touched_basic = 0;
  long long tr_first_bad = -1;
  double tr_bmax = 0.0, tr_rmin = 1.0;
  double tr_t[3] = {0.0, 0.0, 0.0};  // seconds in the btran, the row sweep, the rest (ratio test, pivot)
  if (trace_) {
    long long h[5] = {};  // |d| / (1 + cmax): < 1e-7, < 1e-5, < 1e-3, < 1e-1, larger
    for (const auto& c : cand) {
      const double r = -c.first / (1.0 + cmax);
      ++h[r < 1e-7 ? 0 : r < 1e-5 ? 1 : r < 1e-3 ? 2 : r < 1e-1 ? 3 : 4];
    }
    std::fprintf(stderr, "XOTRACE dual push candidates %zu (cmax %.3g): |d|/(1+cmax) <1e-7 %lld, <1e-5 %lld, <1e-3 %lld, "
                 "<1e-1 %lld, larger %lld\n", cand.size(), cmax, h[0], h[1], h[2], h[3], h[4]);
  }
  if (cand.empty()) return 0;
  std::vector<Index> pos_of(static_cast<size_t>(N), -1);
  for (Index p = 0; p < m_; ++p) pos_of[basic_[p]] = p;
  HVector rho;
  rho.resize(m_);
  std::vector<double> alpha(static_cast<size_t>(N), 0.0);
  std::vector<Index> touched;
  std::vector<char> mark(static_cast<size_t>(N), 0);
  long long pivots = 0, done = 0;
  for (const auto& c : cand) {
    if ((++done & 63) == 0 && poll(stop)) break;
    const Index j = c.second;
    const Index p = pos_of[j];
    if (p < 0 || basic_[p] != j || std::abs(d[j]) <= dtol) continue;
    const bool at_lo = is_finite(lo_[j]) && v_[j] <= lo_[j] + btol(j, lo_[j]);
    const bool at_hi = is_finite(hi_[j]) && v_[j] >= hi_[j] - btol(j, hi_[j]);
    if (!((at_lo && d[j] > 0.0) || (at_hi && d[j] < 0.0))) continue;
    // rho = row p of B^-1; alpha_k = rho^T a_k for the nonbasic k.
    rho.clear();
    rho.dense[p] = 1.0;
    rho.nz[rho.count++] = p;
    Timer tr_timer;
    lu_.btran(rho);
    count_solve(rho.count);
    if (trace_) tr_t[0] += tr_timer.elapsed(), tr_timer.reset();
    touched.clear();
    long long row_entries = 0;
    for (Index e = 0; e < rho.count; ++e) {
      const Index i = rho.nz[e];
      const double r = rho.dense[i];
      if (r == 0.0) continue;
      row_entries += At_.end(i) - At_.begin(i);
      for (Index t = At_.begin(i); t < At_.end(i); ++t) {
        const Index k = At_.index[t];
        if (!mark[k]) mark[k] = 1, touched.push_back(k);
        alpha[k] += r * At_.value[t];
      }
      const Index k = n_ + i;
      if (!mark[k]) mark[k] = 1, touched.push_back(k);
      alpha[k] += r;
    }
    count(2 * row_entries);
    if (trace_) tr_t[1] += tr_timer.elapsed(), tr_timer.reset();
    // Move d_j to zero: d_k(tau) = d_k - tau * s * alpha_k, s = sign(d_j), tau in [0, |d_j|].
    const double s = d[j] > 0.0 ? 1.0 : -1.0;
    double amax = 0.0;
    for (Index k : touched) {
      if (status_[k] != VarStatus::Basic) amax = std::max(amax, std::abs(alpha[k]));
      else if (trace_) ++tr_touched_basic;
    }
    if (trace_) {
      // rho^T a_k for the basic k other than j is zero in exact arithmetic (and alpha_j is 1).
      for (Index k : touched) {
        if (status_[k] != VarStatus::Basic) continue;
        const double e = std::abs(alpha[k] - (k == j ? 1.0 : 0.0));
        tr_bmax = std::max(tr_bmax, e);
        tr_bcnt += e > 1e-9;
        if (e > 1e-6 && tr_first_bad < 0) {
          tr_first_bad = tr_visited;
          double rmax = 0.0;
          for (Index t = 0; t < rho.count; ++t) rmax = std::max(rmax, std::abs(rho.dense[rho.nz[t]]));
          std::fprintf(stderr, "XOTRACE first bad row: visit %lld, %lld pivots, %d updates, |rho| max %.3g\n", tr_visited,
                       pivots, lu_.num_updates(), rmax);
        }
      }
    }
    const double piv_tol = std::max(1e-9, 1e-7 * amax);
    double tmax = std::abs(d[j]);
    for (Index k : touched) {
      if (status_[k] == VarStatus::Basic || lo_[k] == hi_[k] || std::abs(alpha[k]) <= piv_tol) continue;
      const double rate = -s * alpha[k];
      if (status_[k] == VarStatus::AtLower && rate < 0.0) tmax = std::min(tmax, std::max(0.0, d[k] + dtol) / -rate);
      else if (status_[k] == VarStatus::AtUpper && rate > 0.0) tmax = std::min(tmax, std::max(0.0, -d[k] + dtol) / rate);
      else if (status_[k] == VarStatus::AtZero) tmax = std::min(tmax, dtol / std::abs(rate));
    }
    Index q = -1;
    double tau = std::abs(d[j]);
    bool have_col = false, partial = false;
    if (tmax < std::abs(d[j])) {
      // Harris pass 2: the largest |alpha| among the blocking candidates. With MILP_XO_PIVCHECK a pivot
      // small against its column (B^-1 a_q, whose largest entry the row does not see) is refused and
      // the next best taken, at most three times; with none left the step stops at the first block
      // without a pivot (j keeps the rest of its reduced cost).
      double first_tau = -1.0;
      for (int attempt = 0;; ++attempt) {
        double best = 0.0;
        q = -1;
        for (Index k : touched) {
          if (mark[k] == 2 || status_[k] == VarStatus::Basic || lo_[k] == hi_[k] || std::abs(alpha[k]) <= piv_tol) continue;
          const double rate = -s * alpha[k];
          double ratio = 0.0;
          if (status_[k] == VarStatus::AtLower && rate < 0.0) ratio = std::max(0.0, d[k]) / -rate;
          else if (status_[k] == VarStatus::AtUpper && rate > 0.0) ratio = std::max(0.0, -d[k]) / rate;
          else if (status_[k] == VarStatus::AtZero) ratio = 0.0;
          else continue;
          if (ratio <= tmax && std::abs(alpha[k]) > best) best = std::abs(alpha[k]), q = k, tau = ratio;
        }
        if (q >= 0 && first_tau < 0.0) first_tau = tau;
        if (q < 0 || !pivcheck_) break;
        column(q, col_);
        lu_.ftran(col_);
        count_solve(col_.count);
        double cmx = 0.0;
        for (Index e = 0; e < col_.count; ++e) cmx = std::max(cmx, std::abs(col_.dense[col_.nz[e]]));
        if (std::abs(col_.dense[p]) >= 1e-7 * cmx) {
          have_col = true;
          break;
        }
        col_.clear();
        mark[q] = 2;
        ++tr_refused;
        if (attempt == 2) {
          q = -1;
          break;
        }
      }
      if (q < 0 && first_tau >= 0.0) tau = first_tau, partial = true;
    }
    // Dual step.
    for (Index k : touched) {
      if (status_[k] != VarStatus::Basic) d[k] -= tau * s * alpha[k];
    }
    d[j] -= tau * s;
    for (Index e = 0; e < rho.count; ++e) y[rho.nz[e]] += tau * s * rho.dense[rho.nz[e]];
    if (q < 0) {
      if (!partial) d[j] = 0.0;
    } else {
      // q enters at its bound value, j leaves at its bound (primal values unchanged up to the
      // snapping of j).
      if (!have_col) {
        column(q, col_);
        lu_.ftran(col_);
        count_solve(col_.count);
      }
      if (trace_) {
        double cmx = 0.0;
        for (Index e = 0; e < col_.count; ++e) cmx = std::max(cmx, std::abs(col_.dense[col_.nz[e]]));
        const double a = col_.dense[p];
        tr_small += std::abs(a) > 1e-9 && std::abs(a) < 1e-7 * cmx;
        tr_incons += std::abs(a - alpha[q]) > 1e-6 * (1.0 + std::abs(a));
        tr_rmin = std::min(tr_rmin, std::abs(a) / std::max(cmx, 1e-300));
      }
      if (std::abs(col_.dense[p]) > 1e-9) {
        lu_.update(p, col_);
        basic_[p] = q;
        pos_of[q] = p;
        pos_of[j] = -1;
        status_[q] = VarStatus::Basic;
        v_[j] = at_lo ? lo_[j] : hi_[j];
        status_[j] = at_lo ? VarStatus::AtLower : VarStatus::AtUpper;
        set_origin(j, phase_);
        set_entered(q, phase_);
        d[q] = 0.0;
        ++pivots;
        if (lu_.num_updates() >= 1000 || lu_.wants_refactor()) {
          factorize();
          for (Index t = 0; t < N; ++t) pos_of[t] = -1;
          for (Index t = 0; t < m_; ++t) pos_of[basic_[t]] = t;
        }
      }
      col_.clear();
    }
    if (trace_) {
      ++tr_visited, tr_noblock += q < 0, tr_rho += rho.count, tr_touched += static_cast<long long>(touched.size());
      tr_t[2] += tr_timer.elapsed();
    }
    for (Index k : touched) alpha[k] = 0.0, mark[k] = 0;
  }
  if (trace_)
    std::fprintf(stderr, "XOTRACE dual push loop: %lld visited, %lld without a block, mean rho nz %.0f, mean touched %.0f "
                 "(basic %.0f); "
                 "basic columns with |rho^T a_k - e_jk| > 1e-9: %lld, max %.3g (first > 1e-6 at visit %lld); pivots "
                 "below 1e-7 of the column %lld, min ratio %.3g, row/column alpha differ %lld, refused %lld; "
                 "seconds: btran %.2f, row sweep %.2f, ratio test and pivot %.2f\n",
                 tr_visited, tr_noblock, tr_visited ? double(tr_rho) / double(tr_visited) : 0.0,
                 tr_visited ? double(tr_touched) / double(tr_visited) : 0.0,
                 tr_visited ? double(tr_touched_basic) / double(tr_visited) : 0.0, tr_bcnt, tr_bmax, tr_first_bad, tr_small,
                 tr_rmin, tr_incons, tr_refused, tr_t[0], tr_t[1], tr_t[2]);
  return pivots;
}

void Crossover::trace_basics(const char* when, const std::vector<double>& y) const {
  double cmax = 0.0;
  for (Index j = 0; j < n_; ++j) cmax = std::max(cmax, std::abs(cost_[j]));
  const double dtol = 1e-9 * (1.0 + cmax);
  Index cnt[3] = {0, 0, 0};
  double mx[3] = {0.0, 0.0, 0.0};
  // Between their bounds: by the phase they entered the basis in, and by the distance to the bound the
  // reduced cost points away from (the bound complementarity puts them at; infinite: none).
  long long by_entry[3][kNumOrigins] = {};
  long long dist_h[6] = {};  // < 1e-6, < 1e-4, < 1e-2, < 1, larger, no such bound
  for (Index p = 0; p < m_; ++p) {
    const Index k = basic_[p];
    double dk = cost_[k];
    if (k < n_) {
      for (Index t = A_.begin(k); t < A_.end(k); ++t) dk -= A_.value[t] * y[A_.index[t]];
    } else {
      dk = -y[k - n_];
    }
    if (std::abs(dk) <= dtol) continue;
    const bool at_lo = is_finite(lo_[k]) && v_[k] <= lo_[k] + btol(k, lo_[k]);
    const bool at_hi = is_finite(hi_[k]) && v_[k] >= hi_[k] - btol(k, hi_[k]);
    const int c = (at_lo && dk > 0.0) || (at_hi && dk < 0.0) ? 0 : at_lo || at_hi ? 1 : 2;
    ++cnt[c];
    mx[c] = std::max(mx[c], std::abs(dk));
    if (!entered_.empty()) ++by_entry[c][entered_[k]];
    if (c == 2) {
      const double bound = dk > 0.0 ? lo_[k] : hi_[k];
      const double dist = is_finite(bound) ? std::abs(v_[k] - bound) : -1.0;
      ++dist_h[dist < 0.0 ? 5 : dist < 1e-6 ? 0 : dist < 1e-4 ? 1 : dist < 1e-2 ? 2 : dist < 1.0 ? 3 : 4];
    }
  }
  std::fprintf(stderr, "XOTRACE basics with |d| > %.3g %s: %d candidates (max %.3g), %d at a bound with the wrong sign "
               "(max %.3g), %d between (max %.3g)\n", dtol, when, cnt[0], mx[0], cnt[1], mx[1], cnt[2], mx[2]);
  if (entered_.empty()) return;
  static const char* const kEntry[kNumOrigins] = {"start", "replacing", "dual push 1", "primal push", "-", "dual push 2"};
  for (int c = 0; c < 3; ++c) {
    if (cnt[c] == 0) continue;
    std::fprintf(stderr, "XOTRACE   %s, entered in:", c == 0 ? "candidates" : c == 1 ? "wrong sign" : "between");
    for (int o = 0; o < kNumOrigins; ++o) {
      if (by_entry[c][o]) std::fprintf(stderr, " %s %lld;", kEntry[o], by_entry[c][o]);
    }
    std::fprintf(stderr, "\n");
  }
  if (cnt[2])
    std::fprintf(stderr, "XOTRACE   between, distance to the bound: <1e-6 %lld, <1e-4 %lld, <1e-2 %lld, <1 %lld, larger %lld, "
                 "none %lld\n", dist_h[0], dist_h[1], dist_h[2], dist_h[3], dist_h[4], dist_h[5]);
}

void Crossover::trace_duals(const std::vector<double>& y) const {
  const Index N = n_ + m_;
  double cmax = 0.0;
  for (Index j = 0; j < n_; ++j) cmax = std::max(cmax, std::abs(cost_[j]));
  const double dtol = 1e-9 * (1.0 + cmax);
  // The basis's own duals: B^T yb = c_B (lu_ holds a fresh factorization of basic_).
  std::vector<double> yb(static_cast<size_t>(m_));
  for (Index p = 0; p < m_; ++p) yb[p] = cost_[basic_[p]];
  lu_.btran(yb);
  auto reduced = [&](const std::vector<double>& yy, Index k) {
    if (k >= n_) return -yy[k - n_];
    double s = cost_[k];
    for (Index p = A_.begin(k); p < A_.end(k); ++p) s -= A_.value[p] * yy[A_.index[p]];
    return s;
  };
  double ydiff = 0.0;
  for (Index i = 0; i < m_; ++i) ydiff = std::max(ydiff, std::abs(yb[i] - y[i]));
  // Basic variables with a reduced cost w.r.t. y above the dual push's tolerance: they make yb differ
  // from y. At a bound (the dual push's candidates it did not finish) or between their bounds.
  Index b_bound = 0, b_inner = 0;
  double b_bound_max = 0.0, b_inner_max = 0.0;
  for (Index p = 0; p < m_; ++p) {
    const Index k = basic_[p];
    const double dk = std::abs(reduced(y, k));
    if (dk <= dtol) continue;
    const bool at = (is_finite(lo_[k]) && v_[k] <= lo_[k] + btol(k, lo_[k])) ||
                    (is_finite(hi_[k]) && v_[k] >= hi_[k] - btol(k, hi_[k]));
    if (at) ++b_bound, b_bound_max = std::max(b_bound_max, dk);
    else ++b_inner, b_inner_max = std::max(b_inner_max, dk);
  }
  // Nonbasic dual infeasibilities (unscaled) w.r.t. yb (what the clean-up starts from) and w.r.t. y.
  constexpr int kB = 6;  // infeasibility above 1e-9, 1e-7, 1e-5, 1e-3, 1e-1, 10
  long long hist_b[kB] = {}, hist_y[kB] = {};
  long long org_b[kNumOrigins] = {}, org_y[kNumOrigins] = {};
  double org_max[kNumOrigins] = {};
  auto infeasibility = [&](Index k, double dk) {
    if (status_[k] == VarStatus::AtLower) return -dk;
    if (status_[k] == VarStatus::AtUpper) return dk;
    return std::abs(dk);
  };
  auto bucket = [](double v) {
    int b = -1;
    for (double t = 1e-9; b + 1 < kB && v > t; t *= 100.0) ++b;
    return b;
  };
  for (Index k = 0; k < N; ++k) {
    if (status_[k] == VarStatus::Basic || lo_[k] == hi_[k]) continue;
    const double fb = infeasibility(k, reduced(yb, k)), fy = infeasibility(k, reduced(y, k));
    const int bb = bucket(fb), by = bucket(fy);
    if (bb >= 0) ++hist_b[bb];
    if (by >= 0) ++hist_y[by];
    const int o = origin_[k];
    if (fb > 1e-7) ++org_b[o], org_max[o] = std::max(org_max[o], fb);
    if (fy > 1e-7) ++org_y[o];
  }
  std::fprintf(stderr,
               "XOTRACE duals: max |yb - y| %.3g; basics with |d(y)| > %.3g: %d at a bound (max %.3g), %d between "
               "(max %.3g)\n",
               ydiff, dtol, b_bound, b_bound_max, b_inner, b_inner_max);
  for (int w = 0; w < 2; ++w) {
    const long long* h = w == 0 ? hist_b : hist_y;
    std::fprintf(stderr, "XOTRACE dual infeasible nonbasics w.r.t. %s: >1e-9 %lld, >1e-7 %lld, >1e-5 %lld, >1e-3 %lld, >1e-1 %lld, >10 %lld\n",
                 w == 0 ? "the basis's duals" : "the push's duals", h[0], h[1], h[2], h[3], h[4], h[5]);
  }
  std::fprintf(stderr, "XOTRACE above 1e-7 by origin (basis's duals / push's duals, max):");
  for (int o = 0; o < kNumOrigins; ++o) std::fprintf(stderr, " %s %lld/%lld %.3g;", kOriginName[o], org_b[o], org_y[o], org_max[o]);
  std::fprintf(stderr, "\n");
}

}  // namespace

Basis crossover(const SparseMatrix& A, const std::vector<double>& cost, const std::vector<double>& col_lb,
                const std::vector<double>& col_ub, const std::vector<double>& row_lb, const std::vector<double>& row_ub,
                const std::vector<double>& x, const std::vector<double>& y, CrossoverStats* stats,
                const std::atomic<bool>* stop, bool count_work, const std::function<bool()>& go_on,
                long long lu_storage_limit, const Basis* start) {
  Timer t;
  Crossover c(A, cost, col_lb, col_ub, row_lb, row_ub);
  c.count_work = count_work;
  c.go_on = &go_on;
  c.start_basis = start;
  c.lu_storage_limit = lu_storage_limit;
  Basis b;
  try {
    b = c.run(x, y, stats, stop);
  } catch (const CrossoverAborted&) {
    b = Basis{};  // stopped inside a factorization or by poll: no usable basis (the caller sees why)
  }
  if (stats) {
    stats->time = t.elapsed();
    stats->lu_over_storage = c.lu_over_storage();
    stats->lu_storage_peak = c.lu_storage_peak;
  }
  return b;
}

LpStatus barrier_solve(DualSimplex& lp, const SparseMatrix& A, const std::vector<double>& cost,
                       const std::vector<double>& col_lb, const std::vector<double>& col_ub,
                       const std::vector<double>& row_lb, const std::vector<double>& row_ub,
                       const BarrierOptions& opt, BarrierStats* stats) {
  Timer timer;
  BarrierStats local;
  BarrierStats& s = stats ? *stats : local;
  s = BarrierStats{};
  const long long w0 = work::now();
  // Once the caller has said stop, every later poll says it too, without asking again.
  bool halted = false;
  std::function<bool()> go_on;
  if (opt.go_on) {
    go_on = [&opt, &halted] {
      if (!halted && !opt.go_on()) halted = true;
      return !halted;
    };
  }
  IpmOptions io = opt.ipm;
  io.log = opt.log;
  io.stop = opt.stop;
  io.time_limit = std::min(io.time_limit, opt.time_limit);
  if (opt.count_work) io.count_work = true;
  if (go_on) io.go_on = go_on;
  s.ipm = ipm_solve(A, cost, col_lb, col_ub, row_lb, row_ub, io);
  if (s.ipm.augmented && (s.ipm.status == IpmStatus::NumericalError || s.ipm.status == IpmStatus::IterationLimit) &&
      (opt.count_work || timer.elapsed() < 0.5 * io.time_limit)) {
    // The augmented system is less robust than the normal equations: retry with those.
    if (opt.log) opt.log->log(1, "Barrier: retrying with the normal equations\n");
    io.kkt = 1;
    io.time_limit -= timer.elapsed();
    s.ipm = ipm_solve(A, cost, col_lb, col_ub, row_lb, row_ub, io);
  }
  const long long w_ipm = work::now();
  s.ipm_work = w_ipm - w0;
  if (s.ipm.status != IpmStatus::Optimal) {
    s.total_time = timer.elapsed();
    switch (s.ipm.status) {
      case IpmStatus::PrimalInfeasible: return LpStatus::Infeasible;
      case IpmStatus::DualInfeasible: return LpStatus::Unbounded;
      case IpmStatus::TimeLimit: return LpStatus::TimeLimit;
      case IpmStatus::IterationLimit: return LpStatus::IterationLimit;
      default: return LpStatus::NumericalError;
    }
  }
  // The time limit as this thread's deadline for the crossover too (the barrier's own scope has ended): its LU
  // factorizations poll it. highschool1-aigio on the server: at the 300 s limit the crossover was inside one
  // factorization of the 49800-row basis, which saw neither the limit nor the stop flag (killed at 360 s).
  DeadlineScope crossover_deadline(opt.time_limit - timer.elapsed());
  const Basis b = crossover(A, cost, col_lb, col_ub, row_lb, row_ub, s.ipm.x, s.ipm.y, &s.crossover, opt.stop, opt.count_work,
                            go_on, opt.lu_storage_limit);
  const long long w_crossover = work::now();
  s.crossover_work = w_crossover - w_ipm;
  if ((opt.stop && opt.stop->load()) || interrupted_or_expired() || b.empty() ||
      (is_finite(opt.time_limit) && timer.elapsed() >= opt.time_limit)) {
    s.total_time = timer.elapsed();
    return LpStatus::TimeLimit;
  }
  lp.set_basis(b);
  s.used = true;
  LpOptions lo;
  lo.perturb = true;  // the dual loop may still have work on degenerate problems
  lo.primal_first = true;
  lo.stop = opt.stop;
  lo.time_limit = std::max(0.0, opt.time_limit - timer.elapsed());
  if (go_on) {
    lo.checkpoint = [&go_on](long long) { return go_on(); };
    lo.checkpoint_every = 1;
  }
  const long long it0 = lp.iterations();
  const LpStatus st = lp.solve(lo);
  s.cleanup_iterations = lp.iterations() - it0;
  s.cleanup_work = work::now() - w_crossover;
  s.total_time = timer.elapsed();
  if (opt.log) {
    const CrossoverStats& c = s.crossover;
    opt.log->log(1, "Crossover: primal push %d superbasics (%lld pivots), dual push %d candidates (%lld pivots), %d "
                 "replaced, %.2fs; simplex cleanup %s, %lld iterations; %.2fs in total\n", c.superbasics, c.pivots,
                 c.dual_candidates, c.dual_pivots, c.replaced, c.time, to_string(st), s.cleanup_iterations,
                 s.total_time);
  }
  return st;
}

}  // namespace milp
