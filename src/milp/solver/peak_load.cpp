#include "milp/solver/peak_load.hpp"

#include <algorithm>
#include <array>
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

using Limits = PeakLoadLimits;

// No sum below leaves 64 bits: q_i <= kMaxRows kMaxWeight, a_i <= kMaxDemand, and the same for M and K(C).
static_assert(static_cast<double>(Limits::kMaxRows) * Limits::kMaxWeight * Limits::kMaxDemand * Limits::kMaxJobs <=
              4611686018427387904.0);  // 2^62

constexpr long long kPollSteps = 4096;  // steps between two looks at the solve's limits

std::atomic<int> g_mode_override{-1}, g_break_override{-1};

int env_int(const char* name) {
  const char* v = std::getenv(name);
  return v ? std::atoi(v) : 0;
}

// The form of the model, on the stack.
struct Form {
  static constexpr Index kRows = Limits::kMaxJobs + Limits::kMaxRows;
  std::array<int16_t, kRows> role;  // per row: the job i as i, the resource row t as -1 - t
  std::array<double, Limits::kMaxJobs> demand;
  std::array<Index, Limits::kMaxJobs> count;  // placements
  Index jobs = 0, rows = 0, height = -1, placements = 0, entries = 0;
};

const char* read_form(const MipProblem& p, const Limits& lim, Form& f, long long& work) {
  if (!p.implications.empty() || p.nonlinear() || p.quadratic()) return "more than linear rows";
  if (p.display_sense < 0.0) return "a maximization";
  if (p.offset != 0.0) return "an objective offset";
  const Index n = p.num_cols(), m = p.num_rows();
  if (m < 3 || m > Form::kRows || n < 3 || n > lim.max_cols || p.A.nnz() > lim.max_nnz) return "the size";
  for (Index i = 0; i < m; ++i) {
    ++work;
    const double lb = p.row_lb[i], ub = p.row_ub[i];
    if (lb == 1.0 && ub == 1.0) {
      if (f.jobs == Limits::kMaxJobs) return "the number of jobs";
      f.role[i] = static_cast<int16_t>(f.jobs++);
    } else if (lb == -kInf && ub == 0.0) {
      if (f.rows == Limits::kMaxRows) return "the number of resource rows";
      f.role[i] = static_cast<int16_t>(-1 - f.rows++);
    } else {
      return "a row's sides";
    }
  }
  if (f.jobs < 2) return "the number of jobs";
  if (f.rows < 2) return "the number of resource rows";
  std::fill_n(f.demand.begin(), f.jobs, 0.0);
  std::fill_n(f.count.begin(), f.jobs, 0);
  for (Index j = 0; j < n; ++j) {
    ++work;
    const double lb = p.col_lb[j], ub = p.col_ub[j];
    if (lb == 0.0 && ub == 0.0) continue;  // adds nothing to any row or to the objective
    const bool height = p.cost[j] != 0.0;
    if (height) {
      if (f.height >= 0) return "a second costed column";
      if (p.cost[j] != 1.0) return "the height's cost";
      if (ub != kInf) return "a height with an upper bound";
      if (p.A.end(j) - p.A.begin(j) != f.rows) return "a height that is not in every resource row";
      f.height = j;
    } else if (!p.is_int[j] || lb != 0.0 || ub != 1.0) {
      return "a placement that is not binary";
    }
    Index job = -1, last = -1;
    double demand = 0.0;
    for (Index k = p.A.begin(j); k < p.A.end(j); ++k) {
      ++work;
      const Index i = p.A.index[k];
      const double a = p.A.value[k];
      if (i <= last) return "a column with a row twice or out of order";
      last = i;
      if (height) {
        if (f.role[i] >= 0) return "a height in a job's row";
        if (a != -1.0) return "the height's coefficient";
      } else if (f.role[i] >= 0) {
        if (job >= 0) return "a placement of two jobs";
        if (a != 1.0) return "a job row's coefficient";
        job = f.role[i];
      } else {
        if (demand == 0.0) {
          if (!(a >= 1.0 && a <= static_cast<double>(Limits::kMaxDemand)) || a != std::floor(a)) return "a demand";
          demand = a;
        } else if (a != demand) {
          return "a placement with two demands";
        }
        ++f.entries;
      }
    }
    if (height) continue;
    if (job < 0) return "a placement without a job";
    if (demand == 0.0) return "a placement without a resource row";
    if (f.demand[job] == 0.0) f.demand[job] = demand;
    else if (f.demand[job] != demand) return "a job with two demands";
    ++f.count[job], ++f.placements;
  }
  if (f.height < 0) return "no height";
  for (Index i = 0; i < f.jobs; ++i) {
    if (f.count[i] == 0) return "a job without a placement";
  }
  return nullptr;
}

const char* weights_fault(const PeakLoadInstance& in, const std::vector<long long>& weights, long long* sum) {
  if (static_cast<Index>(weights.size()) != in.rows) return "the number of weights";
  *sum = 0;
  for (const long long w : weights) {
    if (w < 0 || w > Limits::kMaxWeight) return "a weight out of range";
    *sum += w;
  }
  return *sum > 0 ? nullptr : "weights without a sum";
}

// q_i: the least weight that a placement of job i covers.
std::vector<long long> least_weights(const PeakLoadInstance& in, const std::vector<long long>& weights, int broken) {
  std::vector<long long> q(static_cast<size_t>(in.jobs()));
  for (Index i = 0; i < in.jobs(); ++i) {
    for (Index j = in.job_start[i]; j < in.job_start[i + 1]; ++j) {
      long long s = 0;
      for (Index k = in.support_start[j]; k < in.support_start[j + 1]; ++k) s += weights[in.support[k]];
      if (j == in.job_start[i] || s < q[i]) q[i] = s;
      if (broken == 2) break;
    }
  }
  return q;
}

// most[c]: the largest sum of floor(w_i / divisor) over jobs whose demands sum to c at most. Returns the steps.
long long knapsack(const PeakLoadInstance& in, int divisor, std::vector<long long>& most) {
  std::fill(most.begin(), most.end(), 0);
  const long long cap = static_cast<long long>(most.size()) - 1;
  long long steps = cap + 1;
  for (const long long w : in.demand) {
    const long long a = w / divisor;
    if (a == 0 || w > cap) continue;
    for (long long c = cap; c >= w; --c) most[c] = std::max(most[c], most[c - w] + a);
    steps += cap - w + 1;
  }
  return steps;
}

struct Interval {
  Index first, last, placement;
};

// The placements of each job by their first rows (job i: out[start[i]] .. out[start[i + 1]]), each an interval and the last
// rows in order too; else what does not fit.
const char* intervals(const PeakLoadInstance& in, std::vector<Interval>& out, std::vector<Index>& start) {
  out.reserve(in.column.size());
  start.assign(1, 0);
  for (Index i = 0; i < in.jobs(); ++i) {
    for (Index j = in.job_start[i]; j < in.job_start[i + 1]; ++j) {
      const Index first = in.support[in.support_start[j]], last = in.support[in.support_start[j + 1] - 1];
      if (last - first + 1 != in.support_start[j + 1] - in.support_start[j]) return "a placement with a gap in its rows";
      out.push_back({first, last, j});
    }
    const auto begin = out.begin() + start.back();
    std::sort(begin, out.end(), [](const Interval& a, const Interval& b) {
      return a.first != b.first ? a.first < b.first : a.last != b.last ? a.last < b.last : a.placement > b.placement;
    });
    // Of equal columns the last: presolve fixes the others at 0 (as in pack_repair.cpp).
    out.erase(std::unique(begin, out.end(), [](const Interval& a, const Interval& b) {
                return a.first == b.first && a.last == b.last;
              }), out.end());
    if (!std::is_sorted(begin, out.end(), [](const Interval& a, const Interval& b) { return a.last < b.last; })) {
      return "a placement inside another of its job";
    }
    start.push_back(static_cast<Index>(out.size()));
  }
  return nullptr;
}

// Process-wide counts.
struct AtomicCounts {
  std::atomic<long long> scans{0}, recognised{0}, bounds{0}, points{0}, misses{0}, capped{0}, invalid{0}, used{0}, lost{0},
      refused{0}, accepted{0}, attempts{0}, visits{0}, steps{0}, scan_work{0}, work{0}, lp_work{0}, scan_ns{0}, ns{0},
      scratch{0};
};
AtomicCounts g_counts;

void count_outcome(CandidateOutcome o) {
  ++(o == CandidateOutcome::Lost ? g_counts.lost : o == CandidateOutcome::Refused ? g_counts.refused : g_counts.accepted);
}

}  // namespace

const CandidateOrigin kPeakLoadOrigin{"Peak load", "peak load", count_outcome};

int peak_load_mode() {
  static const int mode = [] {
    const char* v = std::getenv("MILP_PEAK_LOAD");
    return v && *v ? std::atoi(v) : 4;  // the default since T-1304
  }();
  const int o = g_mode_override.load(std::memory_order_relaxed);
  return o >= 0 ? o : mode;
}

void set_peak_load_mode(int mode) { g_mode_override.store(mode, std::memory_order_relaxed); }

int peak_load_break() {
  static const int step = env_int("MILP_DEBUG_PEAK_LOAD");
  const int o = g_break_override.load(std::memory_order_relaxed);
  return o >= 0 ? o : step;
}

void set_peak_load_break(int step) { g_break_override.store(step, std::memory_order_relaxed); }

long long PeakLoadInstance::total_demand() const { return std::accumulate(demand.begin(), demand.end(), 0LL); }

long long PeakLoadInstance::largest_demand() const {
  return demand.empty() ? 0 : *std::max_element(demand.begin(), demand.end());
}

const char* peak_load_read(const MipProblem& p, const PeakLoadLimits& limits, PeakLoadInstance* out, long long* work) {
  Form f;
  if (const char* why = read_form(p, limits, f, *work)) return why;
  PeakLoadInstance& in = *out;
  in = {};
  in.height = f.height;
  in.rows = f.rows;
  const Index n = p.num_cols(), m = p.num_rows();
  *work += static_cast<long long>(m) + n + p.A.nnz();
  in.row.resize(static_cast<size_t>(f.rows));
  for (Index i = 0; i < m; ++i) {
    if (f.role[i] < 0) in.row[-1 - f.role[i]] = i;
  }
  in.job_start.assign(static_cast<size_t>(f.jobs) + 1, 0);
  for (Index i = 0; i < f.jobs; ++i) {
    in.demand.push_back(static_cast<long long>(f.demand[i]));
    in.job_start[i + 1] = in.job_start[i] + f.count[i];
  }
  // The placements by job, then their rows.
  in.column.resize(static_cast<size_t>(f.placements));
  std::vector<Index> next(in.job_start.begin(), in.job_start.end() - 1);
  for (Index j = 0; j < n; ++j) {
    if (j == f.height || p.col_ub[j] == 0.0) continue;
    for (Index k = p.A.begin(j); k < p.A.end(j); ++k) {
      if (f.role[p.A.index[k]] >= 0) in.column[next[f.role[p.A.index[k]]]++] = j;
    }
  }
  in.support_start.reserve(in.column.size() + 1);
  in.support.reserve(static_cast<size_t>(f.entries));
  in.support_start.push_back(0);
  for (const Index j : in.column) {
    for (Index k = p.A.begin(j); k < p.A.end(j); ++k) {
      if (f.role[p.A.index[k]] < 0) in.support.push_back(-1 - f.role[p.A.index[k]]);
    }
    in.support_start.push_back(static_cast<Index>(in.support.size()));
  }
  return nullptr;
}

PeakLoadSides peak_load_sides(const PeakLoadInstance& in, const std::vector<long long>& weights, long long capacity,
                              int divisor, const PeakLoadLimits& limits) {
  PeakLoadSides s;
  s.reason = weights_fault(in, weights, &s.weight);
  if (!s.reason && (capacity < 0 || capacity > limits.max_capacity)) s.reason = "the capacity";
  if (!s.reason && (divisor < 1 || divisor > Limits::kMaxDemand)) s.reason = "the divisor";
  if (s.reason) return s;
  const std::vector<long long> q = least_weights(in, weights, 0);
  for (Index i = 0; i < in.jobs(); ++i) s.need += in.demand[i] / divisor * q[i];
  std::vector<long long> most(static_cast<size_t>(capacity) + 1);
  knapsack(in, divisor, most);
  s.most = most.back();
  return s;
}

PeakLoadProof peak_load_prove(const PeakLoadInstance& in, const std::vector<std::vector<long long>>& weights,
                              long long capacity, const PeakLoadLimits& limits, int broken) {
  PeakLoadProof r;
  // Every placement covers a row: the largest demand lies on one.
  r.bound = in.largest_demand();
  r.capacity = r.bound - 1;
  capacity = std::min(capacity, in.total_demand());  // beyond it every set of jobs fits: no violation
  if (capacity < r.bound) return r;
  if (capacity > limits.max_capacity) {
    r.reason = "the demands are too large for the knapsack's table";
    return r;
  }
  struct Prices {
    int index;
    long long sum;
    std::vector<long long> q;
  };
  std::vector<Prices> prices;
  for (size_t v = 0; v < weights.size(); ++v) {
    long long sum = 0;
    if (weights_fault(in, weights[v], &sum)) continue;
    if (broken == 4) sum -= *std::max_element(weights[v].begin(), weights[v].end());
    if (r.steps + static_cast<long long>(in.support.size()) > limits.max_steps) {
      r.capped = true;
      break;
    }
    r.steps += static_cast<long long>(in.support.size());
    prices.push_back({static_cast<int>(v), sum, least_weights(in, weights[v], broken)});
  }
  if (prices.empty()) {
    r.reason = "no usable weights";
    return r;
  }
  std::vector<long long> most(static_cast<size_t>(capacity) + 1);
  const int divisors = static_cast<int>(std::min<long long>(Limits::kMaxDivisor, in.largest_demand()));
  for (int d = 1; d <= divisors; ++d) {
    if (r.steps + (capacity + 1) * (in.jobs() + 1) > limits.max_steps) {
      r.capped = true;
      break;
    }
    if (limits.stop && limits.stop(r.steps)) {
      r.reason = "a limit of the solve";
      break;
    }
    r.steps += knapsack(in, d, most);
    for (const Prices& p : prices) {
      long long need = 0;
      for (Index i = 0; i < in.jobs(); ++i) need += in.demand[i] / d * p.q[i];
      // K grows with the capacity: every capacity up to the last one violated is refuted.
      auto refuted = [&](long long c) {
        const long long k = broken == 3 ? most[std::max(c - 1, 0LL)] : most[c];
        return broken == 1 ? need >= p.sum * k : need > p.sum * k;
      };
      if (r.bound > capacity || !refuted(r.bound)) continue;  // no better than what there is
      long long lo = r.bound, hi = capacity + 1;  // lo refuted, hi not (or beyond the table)
      while (hi - lo > 1) {
        const long long mid = lo + (hi - lo) / 2;
        (refuted(mid) ? lo : hi) = mid;
      }
      r.bound = lo + 1;
      r.capacity = lo;
      r.divisor = d;
      r.prices = p.index;
      r.sides = {need, p.sum, most[lo], nullptr};
    }
  }
  return r;
}

PeakLoadPlacement peak_load_place(const PeakLoadInstance& in, long long height, unsigned seed,
                                  const PeakLoadLimits& limits) {
  PeakLoadPlacement r;
  std::vector<Interval> iv;
  std::vector<Index> start;
  r.reason = intervals(in, iv, start);
  if (r.reason) return r;
  const Index J = in.jobs();
  std::mt19937 rng(0x9e3779b9u + seed);
  std::vector<long long> load(static_cast<size_t>(in.rows)), priority(static_cast<size_t>(J));
  std::vector<Index> order(static_cast<size_t>(J)), choice(static_cast<size_t>(J));
  std::iota(order.begin(), order.end(), 0);
  long long polled = 0;
  // A place for job i under the height, from the left or from the right; -1: none. A full row t refuses all the
  // placements over it, which follow each other: first and last rows are in order.
  auto find = [&](Index i, bool left) -> Index {
    const long long room = r.height - in.demand[i];
    const Index begin = start[i], end = start[i + 1];
    for (Index k = left ? begin : end - 1; k >= begin && k < end;) {
      ++r.visits;
      Index t = left ? iv[k].last : iv[k].first;
      const Index past = left ? iv[k].first - 1 : iv[k].last + 1, step = left ? -1 : 1;
      while (t != past && load[t] <= room) t += step;
      r.visits += left ? iv[k].last - t : t - iv[k].first;
      if (t == past) return k;
      if (left) {
        while (k < end && iv[k].first <= t) ++k, ++r.visits;
      } else {
        while (k >= begin && iv[k].last >= t) --k, ++r.visits;
      }
    }
    return -1;
  };
  auto attempt = [&] {
    for (Index i = 0; i < J; ++i) priority[i] = in.demand[i] * static_cast<long long>(20 + rng() % 80);
    std::sort(order.begin(), order.end(), [&](Index a, Index b) {
      return priority[a] != priority[b] ? priority[a] > priority[b] : a < b;
    });
    r.visits += 2LL * J + in.rows;
    std::fill(load.begin(), load.end(), 0);
    for (const Index i : order) {
      const Index k = find(i, (rng() & 1) != 0);
      if (k < 0) return false;
      for (Index t = iv[k].first; t <= iv[k].last; ++t) load[t] += in.demand[i];
      r.visits += iv[k].last - iv[k].first + 1;
      choice[i] = iv[k].placement;
    }
    return true;
  };
  const long long top = in.total_demand();  // every order fits under it
  long long step = 1;
  for (r.height = std::clamp(height, in.largest_demand(), top); r.heights < limits.max_heights;
       r.height = std::min(r.height + step, top), step *= 2) {
    ++r.heights;
    const long long visits0 = r.visits;
    for (int a = 0; a < limits.max_attempts; ++a) {
      if (r.visits >= limits.max_visits) {
        r.capped = true;
        r.reason = "the limit on rows looked at";
        return r;
      }
      if (r.visits - visits0 >= limits.max_height_visits) break;
      if (limits.stop && r.visits - polled >= kPollSteps) {
        polled = r.visits;
        if (limits.stop(r.visits)) {
          r.reason = "a limit of the solve";
          return r;
        }
      }
      ++r.attempts;
      if (attempt()) {
        r.choice = choice;
        r.peak = *std::max_element(load.begin(), load.end());
        return r;
      }
    }
    r.capped = true;  // this height's attempts are used up
  }
  r.reason = "the limit on heights";
  return r;
}

long long peak_load_rounded_lp(double lp_value) {
  return std::abs(lp_value) < 1e15 ? static_cast<long long>(std::ceil(lp_value - 1e-6)) : 0;
}

PeakLoadReport peak_load(const MipProblem& p, int mode, bool point, unsigned seed, long long work_stop,
                         const PeakLoadLimits& limits) {
  PeakLoadReport r;
  const Timer scan;
  PeakLoadInstance in;
  r.reason = peak_load_read(p, limits, &in, &r.scan_work);
  r.scan_seconds = scan.elapsed();
  if (r.reason) return r;
  r.recognised = true;
  r.jobs = in.jobs(), r.rows = in.rows, r.placements = static_cast<Index>(in.column.size()), r.height = in.height;
  r.total_demand = in.total_demand();
  r.tried_bound = mode == 1 || mode == 2 || mode == 4;
  r.tried_point = point && mode >= 2;
  r.scratch_bytes = static_cast<long long>((in.row.size() + in.job_start.size() + in.column.size() +
                                            in.support_start.size() + in.support.size()) * sizeof(Index) +
                                           in.demand.size() * sizeof(long long));
  if (!r.tried_bound && !r.tried_point) return r;
  Limits lim = limits;
  if (limits.stop) lim.stop = [&](long long work) { return limits.stop(r.scan_work + r.work + work); };

  // The LP relaxation: its duals as weights, its value as the first height.
  std::vector<std::vector<long long>> weights;
  if (!lim.stop || !lim.stop(0)) {
    const Timer timer;
    const long long work0 = work::now();
    const long long stop = work0 + limits.lp_work;
    const work::StopScope scope(work_stop >= 0 ? std::min(stop, work_stop) : stop);
    DualSimplex lp;
    lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
    LpOptions options;
    options.time_limit = limits.time_limit;
    std::vector<double> y;
    if (lp.solve(options) == LpStatus::Optimal && lp.row_duals(y)) {
      r.lp_ok = true;
      r.lp_value = lp.objective();
      for (const double scale : {100.0, 1000.0, 10000.0}) {
        std::vector<long long> mu;
        for (const Index i : in.row) {
          const double v = -scale * y[i];
          mu.push_back(v > 0.0 ? std::llround(std::min(v, static_cast<double>(Limits::kMaxWeight))) : 0);
        }
        weights.push_back(std::move(mu));
      }
    }
    r.lp_iterations = lp.iterations();
    r.lp_work = work::now() - work0;
    r.lp_seconds = timer.elapsed();
  }
  weights.emplace_back(static_cast<size_t>(in.rows), 1);
  // The LP's value rounded up: a first height, the knapsack's size and mode 4's guard.
  const long long rounded = r.lp_ok ? peak_load_rounded_lp(r.lp_value) : 0;
  const long long suggested = std::max(rounded, in.largest_demand());
  if (mode == 4 && rounded <= 0) {  // nothing to hold a bound against
    r.held_back = true;
    r.tried_bound = r.tried_point = false;
    return r;
  }

  if (r.tried_bound) {
    const Timer timer;
    r.proof = peak_load_prove(in, weights, r.lp_ok ? 2 * suggested : r.total_demand, lim, peak_load_break());
    r.bound = r.proof.bound;
    r.work += r.proof.steps;
    r.proof_seconds = timer.elapsed();
    // The table, and the weights and q of each vector.
    r.scratch_bytes += 8 * (std::min({r.lp_ok ? 2 * suggested : r.total_demand, r.total_demand, limits.max_capacity}) + 1 +
                            static_cast<long long>(weights.size()) * (in.rows + in.jobs()));
    if (mode == 4 && r.bound <= rounded) {
      r.held_back = true;
      r.bound = 0;
      r.tried_point = false;
    }
  }
  if (r.tried_point) {
    const Timer timer;
    r.placed = peak_load_place(in, std::max(suggested, r.proof.bound), seed, lim);
    r.work += r.placed.visits;
    r.scratch_bytes += static_cast<long long>(in.column.size() * sizeof(Interval)) + 8LL * in.rows + 16LL * in.jobs();
    if (!r.placed.choice.empty()) {
      std::vector<double> x(static_cast<size_t>(p.num_cols()), 0.0);
      for (const Index j : r.placed.choice) x[in.column[j]] = 1.0;
      x[in.height] = std::max(static_cast<double>(r.placed.peak), std::ceil(p.col_lb[in.height]));
      if (pack_repair_hooks().constructed) pack_repair_hooks().constructed(x);
      r.work += static_cast<long long>(p.num_cols()) + p.num_rows() + p.A.nnz();
      r.scratch_bytes += 8LL * (static_cast<long long>(p.num_cols()) + p.num_rows());
      long long objective = 0;
      if (!integer_point_holds(p, x, &objective)) {
        r.invalid = true;
        r.placed.reason = "the point does not hold the model";
      } else if (objective < r.proof.bound) {
        r.contradiction = true;  // a fault of this code
        r.placed.reason = "the point lies below the proven bound";
        r.bound = 0;
      } else {
        r.x = std::move(x);
        r.objective = static_cast<double>(objective);
      }
      r.placed.choice.clear();
    }
    r.place_seconds = timer.elapsed();
  }
  return r;
}

PeakLoadCounts peak_load_counts() {
  const AtomicCounts& g = g_counts;
  PeakLoadCounts c;
  c.scans = g.scans, c.recognised = g.recognised, c.bounds = g.bounds, c.points = g.points, c.misses = g.misses;
  c.capped = g.capped, c.invalid = g.invalid, c.used = g.used, c.lost = g.lost, c.refused = g.refused;
  c.accepted = g.accepted, c.attempts = g.attempts, c.visits = g.visits, c.steps = g.steps;
  c.scan_work = g.scan_work, c.work = g.work, c.lp_work = g.lp_work, c.scan_ns = g.scan_ns, c.ns = g.ns;
  c.scratch_bytes = g.scratch;
  return c;
}

void count_peak_load(const PeakLoadReport& r, bool raised) {
  AtomicCounts& g = g_counts;
  ++g.scans;
  g.recognised += r.recognised;
  g.bounds += raised;
  g.points += !r.x.empty();
  g.misses += r.tried_point && r.x.empty() && !r.invalid && !r.contradiction;
  g.capped += r.proof.capped || r.placed.capped;
  g.invalid += r.invalid || r.contradiction;
  g.used += raised || !r.x.empty();
  g.attempts += r.placed.attempts;
  g.visits += r.placed.visits;
  g.steps += r.proof.steps;
  g.scan_work += r.scan_work;
  g.work += r.work;
  g.lp_work += r.lp_work;
  g.scan_ns += static_cast<long long>(1e9 * r.scan_seconds);
  g.ns += static_cast<long long>(1e9 * (r.lp_seconds + r.proof_seconds + r.place_seconds));
  g.scratch += r.scratch_bytes;
}

}  // namespace milp
