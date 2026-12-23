#include "milp/solver/cumulative.hpp"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <string>
#include <tuple>
#include <utility>

#include "milp/core/interrupt.hpp"
#include "milp/core/memory.hpp"
#include "milp/core/work.hpp"
#include "milp/solver/recogniser_log.hpp"

namespace milp {

namespace {

std::atomic<long long> g_looked{0}, g_recognized{0}, g_tried{0}, g_proven{0}, g_capped{0}, g_stopped{0},
    g_incumbent{0}, g_refused{0}, g_raised{0};

// Sizes the reading accepts: times and durations fit an int with room, demands and the capacity sum without overflow.
constexpr long long kMaxTime = 1LL << 24;
constexpr long long kMaxJobs = 1LL << 22;
constexpr double kMaxDemand = 1099511627776.0;  // 2^40
constexpr double kMaxEnergy = 9007199254740992.0;  // 2^53, durations times demands: far inside a long long

std::vector<double> read_point(const char* file) {
  std::vector<double> x;
  if (std::FILE* fp = std::fopen(file, "r")) {
    double v;
    while (std::fscanf(fp, "%lf", &v) == 1) x.push_back(v);
    std::fclose(fp);
  }
  return x;
}

size_t sz(long long v) { return static_cast<size_t>(v); }

// The draws of the local search: splitmix64, the same on every platform.
class Draw {
 public:
  explicit Draw(uint64_t seed) : s_(seed) {}
  uint64_t next() {
    uint64_t z = (s_ += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  }
  long long below(long long m) { return static_cast<long long>(next() % static_cast<uint64_t>(m)); }
  double unit() { return static_cast<double>(next() >> 11) * 0x1.0p-53; }

 private:
  uint64_t s_;
};

// The propagation on the windows a, b (n each) with loads (T + 2 entries) as scratch: compulsory loads, then each job's
// two scans with its window as it was, to a fixed point. record(i, a_i, b_i) before a window changes. False when a window
// is empty or a load is over the capacity.
template <class Record>
bool propagate_core(const CumulInstance& in, int* a, int* b, std::vector<long long>& load, long long& work, int broken,
                    Record&& record) {
  const int n = in.jobs_count();
  const long long cap = in.capacity;
  const int span = static_cast<int>(load.size());
  for (;;) {
    std::fill(load.begin(), load.end(), 0);
    work += span + n;
    for (int i = 0; i < n; ++i) {
      if (a[i] > b[i]) return false;
      const CumulJob& job = in.jobs[sz(i)];
      const int lo = b[i], hi = a[i] + job.duration;
      if (lo < hi) {
        load[sz(lo)] += job.demand;
        load[sz(hi)] -= job.demand;
      }
    }
    long long run = 0;
    for (int t = 0; t < span; ++t) {
      run += load[sz(t)];
      load[sz(t)] = run;
      if (run > cap) return false;
    }
    bool changed = false;
    for (int i = 0; i < n; ++i) {
      const CumulJob& job = in.jobs[sz(i)];
      const int ai = a[i], bi = b[i], p = job.duration;
      const long long w = job.demand;
      int na = ai, nb = bi;
      // Every start up to t covers t, and t is before the job's own compulsory part [b_i, a_i + p_i).
      const int top = broken == 1 ? ai + p : std::min(bi, ai + p);
      for (int t = top - 1; t >= ai; --t) {
        if (load[sz(t)] + w > cap) {
          na = broken == 4 ? t + 2 : t + 1;
          break;
        }
      }
      // Every start after t - p_i covers t, and t is after the job's own compulsory part.
      const int from = broken == 1 ? bi : std::max(bi, ai + p);
      for (int t = from; t < bi + p; ++t) {
        if (load[sz(t)] + w > cap) {
          nb = t - p;
          break;
        }
      }
      work += std::max(0, top - ai) + std::max(0, bi + p - from) + 1;
      if (na != ai || nb != bi) {
        record(i, ai, bi);
        a[i] = na;
        b[i] = nb;
        changed = true;
        if (na > nb) return false;
      }
    }
    if (!changed) return true;
  }
}

// The root windows of a deadline.
void root_windows(const CumulInstance& in, int deadline, std::vector<int>& a, std::vector<int>& b) {
  const int n = in.jobs_count();
  a.resize(sz(n));
  b.resize(sz(n));
  for (int i = 0; i < n; ++i) {
    const CumulJob& job = in.jobs[sz(i)];
    a[sz(i)] = job.release;
    b[sz(i)] = std::min({job.latest, deadline - job.duration, in.horizon - job.duration});
  }
}

// One deadline's search of the windows, with a trail of the windows changed.
class Search {
 public:
  Search(const CumulInstance& in, const CumulSearchOptions& options)
      : in_(in), o_(options), n_(in.jobs_count()), load_(sz(in.horizon) + 2, 0) {}

  CumulDeadline run(int deadline) {
    deadline_ = deadline;
    root_windows(in_, deadline, a_, b_);
    out_.states = 1;
    if (o_.stop && o_.stop()) return finish(CumulEnd::Stopped);
    bool alive = !o_.witness.empty() && holds_witness();
    if (!propagate()) {
      if (alive) lose("the propagation at the root of a deadline");
      return finish(CumulEnd::Excluded);
    }
    if (alive && !holds_witness()) {
      lose("the propagation at the root of a deadline");
      alive = false;
    }
    for (;;) {
      // A node whose propagation held.
      const int pivot = choose();
      if (pivot < 0) return leaf();
      frames_.push_back({pivot, 0, trail_.size(), alive});
      out_.depth = std::max(out_.depth, static_cast<long long>(frames_.size()));
      for (bool down = false; !down;) {
        if (frames_.empty()) return finish(CumulEnd::Excluded);
        Frame& f = frames_.back();
        undo(f.mark);
        if (f.child == 2) {  // both children exhausted
          frames_.pop_back();
          continue;
        }
        if (out_.states >= o_.states) return finish(CumulEnd::Capped);
        if (++out_.states % CumulSearchOptions::kPoll == 0 && stop()) return finish(CumulEnd::Stopped);
        const int child = f.child++, job = f.job;
        trail_.push_back({job, a_[sz(job)], b_[sz(job)]});
        if (child == 0) b_[sz(job)] = a_[sz(job)];  // its first start alone
        else ++a_[sz(job)];                         // the rest of its window
        bool kept = f.alive && a_[sz(job)] <= o_.witness[sz(job)] && o_.witness[sz(job)] <= b_[sz(job)];
        if (propagate()) {
          if (kept && !holds_witness()) {
            lose("the propagation below a branch");
            kept = false;
          }
          alive = kept;
          down = true;
        } else if (kept) {
          lose("the propagation below a branch");
        }
      }
    }
  }

 private:
  struct Change {
    int job, a, b;
  };
  struct Frame {
    int job, child;
    size_t mark;
    bool alive;
  };

  bool propagate() {
    return propagate_core(in_, a_.data(), b_.data(), load_, work_, o_.broken,
                          [&](int i, int a, int b) { trail_.push_back({i, a, b}); });
  }
  void undo(size_t mark) {
    while (trail_.size() > mark) {
      const Change c = trail_.back();
      trail_.pop_back();
      a_[sz(c.job)] = c.a;
      b_[sz(c.job)] = c.b;
      ++work_;
    }
  }
  bool holds_witness() const {
    for (int i = 0; i < n_; ++i) {
      if (o_.witness[sz(i)] < a_[sz(i)] || o_.witness[sz(i)] > b_[sz(i)]) return false;
    }
    return true;
  }
  void lose(const char* where) {
    if (!out_.lost) out_.lost = where;
  }
  // The job not fixed with the largest score, the first of equals; -1 when every window is one start.
  int choose() {
    work_ += n_;
    int best = -1;
    long long best_score = 0;
    for (int i = 0; i < n_; ++i) {
      const int a = a_[sz(i)], b = b_[sz(i)];
      if (a == b) continue;
      const CumulJob& job = in_.jobs[sz(i)];
      const long long score = 20 * job.demand + b + job.duration + (b - a);
      if (o_.broken == 2) {  // the prototype's sentinel: a first best of 0, with the scores negated
        if (-score > best_score) best = i, best_score = -score;
      } else if (best < 0 || score > best_score) {
        best = i;
        best_score = score;
      }
    }
    return best;
  }
  CumulDeadline leaf() {
    if (o_.broken != 2) {
      for (int i = 0; i < n_; ++i) {
        if (a_[sz(i)] != b_[sz(i)]) {
          out_.refused = "a leaf with a window of more than one start";
          return finish(CumulEnd::Refused);
        }
      }
      work_ += 2LL * n_ + in_.horizon;
      if (const char* why = cumulative_check(in_, a_, deadline_)) {
        out_.refused = why;
        return finish(CumulEnd::Refused);
      }
    }
    out_.start = a_;
    return finish(CumulEnd::Found);
  }
  bool stop() {
    work::add(work_ - added_);
    added_ = work_;
    return o_.stop && o_.stop();
  }
  CumulDeadline finish(CumulEnd end) {
    work::add(work_ - added_);
    added_ = work_;
    out_.end = end;
    out_.work = work_;
    return std::move(out_);
  }

  const CumulInstance& in_;
  const CumulSearchOptions& o_;
  const int n_;
  int deadline_ = 0;
  std::vector<int> a_, b_;
  std::vector<long long> load_;
  std::vector<Change> trail_;
  std::vector<Frame> frames_;
  long long work_ = 0, added_ = 0;
  CumulDeadline out_;
};

}  // namespace

int cumulative_mode() {
  const char* v = std::getenv("MILP_CUMULATIVE");
  return !v || !*v ? 1 : std::clamp(std::atoi(v), 0, 3);
}

int cumulative_break() {
  const char* v = std::getenv("MILP_DEBUG_CUMULATIVE");
  return !v || !*v ? 0 : std::atoi(v);
}

long long cumulative_debug_states() {
  const char* v = std::getenv("MILP_DEBUG_CUMULATIVE_STATES");
  return !v || !*v ? 0 : std::max(0LL, std::atoll(v));
}

long long cumulative_debug_moves() {
  const char* v = std::getenv("MILP_DEBUG_CUMULATIVE_MOVES");
  return !v || !*v ? 0 : std::max(0LL, std::atoll(v));
}

CumulativeCounts cumulative_counts() {
  return {g_looked.load(),  g_recognized.load(), g_tried.load(),    g_proven.load(), g_capped.load(),
          g_stopped.load(), g_incumbent.load(),  g_refused.load(), g_raised.load()};
}

const char* to_string(CumulEnd end) {
  switch (end) {
    case CumulEnd::Excluded: return "excluded";
    case CumulEnd::Found: return "found";
    case CumulEnd::Capped: return "capped";
    case CumulEnd::Stopped: return "stopped";
    case CumulEnd::Refused: return "refused";
  }
  return "?";
}

const char* to_string(CumulRunEnd end) {
  switch (end) {
    case CumulRunEnd::Optimal: return "a schedule at the least deadline";
    case CumulRunEnd::Capped: return "a cap";
    case CumulRunEnd::Incumbent: return "a schedule of the local search";
    case CumulRunEnd::Stopped: return "stopped";
    case CumulRunEnd::Exhausted: return "every deadline excluded";
    case CumulRunEnd::Refused: return "a schedule refused";
  }
  return "?";
}

int CumulInstance::lower() const {
  int h = 0;
  for (const CumulJob& j : jobs) h = std::max(h, j.release + j.duration);
  return h;
}

int CumulInstance::upper() const {
  int h = 0;
  for (const CumulJob& j : jobs) h = std::max(h, j.latest + j.duration);
  return h;
}

long long CumulInstance::bytes() const {
  return static_cast<long long>(sizeof(CumulJob) * jobs.size() +
                                sizeof(Index) * (start_var.size() + load.size() + first.size() + start_col.size()));
}

CumulInstance cumulative_instance(long long capacity, int horizon, std::vector<CumulJob> jobs) {
  CumulInstance in;
  in.capacity = capacity;
  in.horizon = horizon;
  in.jobs = std::move(jobs);
  return in;
}

const char* cumulative_check(const CumulInstance& in, const std::vector<int>& start, int deadline, long long* makespan) {
  const int n = in.jobs_count();
  if (start.size() != sz(n)) return "a schedule of another number of jobs";
  std::vector<long long> diff(sz(in.horizon) + 2, 0);
  long long most = 0;
  for (int i = 0; i < n; ++i) {
    const CumulJob& job = in.jobs[sz(i)];
    const int s = start[sz(i)];
    if (s < job.release || s > job.latest) return "a start outside its window";
    const long long end = static_cast<long long>(s) + job.duration;
    if (end > deadline) return "an end after the deadline";
    if (s < 0 || end > in.horizon) return "a job outside the horizon";
    diff[sz(s)] += job.demand;
    diff[sz(end)] -= job.demand;
    most = std::max(most, end);
  }
  long long load = 0;
  for (int t = 0; t <= in.horizon; ++t) {
    load += diff[sz(t)];
    if (load > in.capacity) return "a load over the capacity";
    if (load < 0) return "a load below 0";
  }
  if (makespan) *makespan = most;
  return nullptr;
}

std::vector<double> cumulative_point(const CumulInstance& in, const std::vector<int>& start) {
  const int n = in.jobs_count();
  if (in.cols == 0 || start.size() != sz(n)) return {};
  std::vector<double> x(sz(in.cols), 0.0);
  std::vector<long long> diff(sz(in.horizon) + 2, 0);
  long long most = 0;
  for (int i = 0; i < n; ++i) {
    const CumulJob& job = in.jobs[sz(i)];
    const int s = start[sz(i)];
    if (s < job.release || s > job.latest || s + job.duration > in.horizon) return {};
    x[sz(in.start_col[sz(in.first[sz(i)] + s - job.release)])] = 1.0;
    x[sz(in.start_var[sz(i)])] = s;
    diff[sz(s)] += job.demand;
    diff[sz(s + job.duration)] -= job.demand;
    most = std::max<long long>(most, s + job.duration);
  }
  long long load = 0;
  for (int t = 0; t <= in.horizon; ++t) {
    load += diff[sz(t)];
    x[sz(in.load[sz(t)])] = static_cast<double>(load);
  }
  x[sz(in.makespan)] = static_cast<double>(most);
  return x;
}

std::vector<int> cumulative_starts(const CumulInstance& in, const std::vector<double>& x) {
  const int n = in.jobs_count();
  if (in.cols == 0 || x.size() != sz(in.cols)) return {};
  std::vector<int> start(sz(n), -1);
  for (int i = 0; i < n; ++i) {
    const CumulJob& job = in.jobs[sz(i)];
    for (int t = job.release; t <= job.latest; ++t) {
      const double v = x[sz(in.start_col[sz(in.first[sz(i)] + t - job.release)])];
      if (std::abs(v - 1.0) <= 1e-6) {
        if (start[sz(i)] >= 0) return {};
        start[sz(i)] = t;
      } else if (!(std::abs(v) <= 1e-6)) {
        return {};
      }
    }
    if (start[sz(i)] < 0) return {};
  }
  return start;
}

bool cumulative_read(const Model& model, CumulInstance* out, const char** reason, long long* looked, long long* scratch,
                     long long budget, int broken) {
  long long seen = 0;
  *scratch = 0;
  auto no = [&](const char* why) {
    *reason = why;
    *looked = seen;
    return false;
  };
  if (model.sense != ObjSense::Minimize) return no("not a minimization");
  if (model.obj_offset != 0.0) return no("an objective constant");
  if (!model.objectives.empty() || model.has_quadratic() || model.has_quadratic_rows() || model.has_logical()) {
    return no("not a linear model with one objective");
  }
  const Index cols = model.num_cols(), rows = model.num_rows();
  const long long nnz = model.A.nnz();

  // M: the one column with a cost, continuous, cost 1, bounds 0 and +inf.
  Index span = -1;
  for (Index j = 0; j < cols; ++j) {
    ++seen;
    if (model.obj[j] != 0.0) {
      if (span >= 0) return no("two columns with a cost");
      span = j;
    }
  }
  if (span < 0) return no("no column with a cost");
  if (!(model.obj[span] == 1.0)) return no("a cost that is not 1");
  if (is_integral_type(model.col_type[span]) || is_semi_type(model.col_type[span])) {
    return no("a column with a cost that is not continuous");
  }
  if (!(model.col_lb[span] == 0.0 && model.col_ub[span] == kInf)) return no("a column with a cost not from 0 to +inf");
  const long long n = model.A.end(span) - model.A.begin(span);
  if (n < 1 || n > kMaxJobs) return no("a column with a cost in no row or in too many");
  const long long horizon = static_cast<long long>(rows) - 1 - 3 * n;
  if (horizon < 1) return no("not the rows of such a model");
  if (horizon > kMaxTime) return no("a horizon too long");

  // The other columns: binaries (the starts), and as many continuous columns as start times and loads.
  long long starts = 0, continuous = 0;
  for (Index j = 0; j < cols; ++j) {
    ++seen;
    if (is_semi_type(model.col_type[j])) return no("a semicontinuous or semi-integer column");
    if (is_integral_type(model.col_type[j])) {
      if (!(model.col_lb[j] == 0.0 && model.col_ub[j] == 1.0)) return no("an integer column that is not binary");
      ++starts;
    } else if (j != span) {
      ++continuous;
    }
  }
  if (continuous != n + horizon + 1) return no("not the continuous columns of such a model");
  if (starts < n) return no("fewer binaries than jobs");
  if (nnz != 1 + 2 * horizon + 3 * n + 4 * starts) return no("not the number of entries of such a model");

  // The memory the attempt holds at most: the reading's tables, the instance, a deadline's search (its trail and frames
  // hold at most one change of a window per start removed), the local search, and the point with the rows' sums.
  *scratch = 25LL * rows + 20LL * cols + 80LL * n + 12LL * starts + 4LL * (horizon + 1) +  // reading, instance
             16LL * (horizon + 2) + 8LL * n + 12LL * (starts + n) + 24LL * (starts + n) +  // search
             24LL * (horizon + 2) + 4LL * n +                                              // local search
             8LL * cols + 8LL * rows;                                                      // point
  if (*scratch > budget) return no(kCumulativeMemory);

  // The rows by their sides.
  enum : int8_t { kEq0, kEq1, kGe, kInit, kLink, kDef, kAssign, kSpan };
  std::vector<int8_t> role(sz(rows));
  long long eq0 = 0, eq1 = 0, ge = 0;
  for (Index i = 0; i < rows; ++i) {
    ++seen;
    const double lo = model.row_lb[i], hi = model.row_ub[i];
    if (lo == 0.0 && hi == 0.0) role[sz(i)] = kEq0, ++eq0;
    else if (lo == 1.0 && hi == 1.0) role[sz(i)] = kEq1, ++eq1;
    else if (hi == kInf && is_finite(lo)) role[sz(i)] = kGe, ++ge;
    else return no("a row that is no equation with side 0 or 1 and no row at least a number");
  }
  if (eq1 != n || ge != n || eq0 != 1 + horizon + n) return no("not the rows of such a model");
  std::vector<int> row_nnz(sz(rows), 0);
  for (Index j = 0; j < cols; ++j) {
    for (Index k = model.A.begin(j); k < model.A.end(j); ++k) {
      ++seen;
      const Index i = model.A.index[k];
      if (i < 0 || i >= rows) return no("an entry outside the rows");
      ++row_nnz[sz(i)];
    }
  }

  // The rows of M: "M - s_i >= p_i", one for each job, in the order of M's entries.
  std::vector<int> job_of(sz(rows), -1);  // a job's rows: the job; a time link: its time
  std::vector<int> duration(sz(n));
  int jobs = 0;
  for (Index k = model.A.begin(span); k < model.A.end(span); ++k) {
    ++seen;
    const Index i = model.A.index[k];
    if (role[sz(i)] != kGe) return no("the column with a cost in a row that is not at least a number, or twice in one");
    if (!(model.A.value[k] == 1.0)) return no("an entry of the column with a cost that is not 1");
    if (row_nnz[sz(i)] != 2) return no("a row of the column with a cost with other than two entries");
    const double p = model.row_lb[i];
    if (!(p >= 1.0 && p <= static_cast<double>(horizon) && p == std::floor(p))) {
      return no("a duration that is not an integer from 1 to the horizon");
    }
    role[sz(i)] = kSpan;
    job_of[sz(i)] = jobs;
    duration[sz(jobs++)] = static_cast<int>(p);
  }

  // The continuous columns: a start time s_i in a row of M (-1) and in its job's equation (1); else a load.
  std::vector<Index> start_var(sz(n), -1), plus_row(sz(cols), -1), minus_row(sz(cols), -1);
  std::vector<Index> plus_load(sz(rows), -1), minus_load(sz(rows), -1);
  double capacity = -1.0;
  long long loads = 0;
  for (Index j = 0; j < cols; ++j) {
    if (j == span || is_integral_type(model.col_type[j])) continue;
    const Index k0 = model.A.begin(j), k1 = model.A.end(j);
    bool of_span = false;
    for (Index k = k0; k < k1; ++k) of_span = of_span || role[sz(model.A.index[k])] == kSpan;
    seen += k1 - k0;
    if (of_span) {
      if (k1 - k0 != 2) return no("a start time in other than two rows");
      Index in_span = -1, in_def = -1;
      for (Index k = k0; k < k1; ++k) {
        const Index i = model.A.index[k];
        if (role[sz(i)] == kSpan && model.A.value[k] == -1.0) in_span = i;
        else if (role[sz(i)] == kEq0 && model.A.value[k] == 1.0) in_def = i;
      }
      if (in_span < 0 || in_def < 0) return no("a start time that is not -1 in a row of M and 1 in its job's equation");
      const int job = job_of[sz(in_span)];
      if (start_var[sz(job)] >= 0) return no("two start times in a row of M");
      start_var[sz(job)] = j;
      role[sz(in_def)] = kDef;
      job_of[sz(in_def)] = job;
    } else {
      ++loads;
      if (k1 - k0 < 1 || k1 - k0 > 2) return no("a load in other than one or two rows");
      const double ub = model.col_ub[j];
      if (!(model.col_lb[j] == 0.0)) return no("a load whose lower bound is not 0");
      if (capacity < 0.0) {
        if (!(ub >= 1.0 && ub <= kMaxDemand && ub == std::floor(ub))) return no("a capacity that is not a positive integer");
        capacity = ub;
      } else if (!(ub == capacity)) {
        return no("loads of two capacities");
      }
      for (Index k = k0; k < k1; ++k) {
        const Index i = model.A.index[k];
        if (role[sz(i)] != kEq0 && role[sz(i)] != kDef) return no("a load in a row that is no equation with side 0");
        if (model.A.value[k] == 1.0) {
          if (plus_row[sz(j)] >= 0 || plus_load[sz(i)] >= 0) return no("a load's 1 twice in a column or a row");
          plus_row[sz(j)] = i;
          plus_load[sz(i)] = j;
        } else if (model.A.value[k] == -1.0) {
          if (minus_row[sz(j)] >= 0 || minus_load[sz(i)] >= 0) return no("a load's -1 twice in a column or a row");
          minus_row[sz(j)] = i;
          minus_load[sz(i)] = j;
        } else {
          return no("a load's entry that is not 1 or -1");
        }
      }
    }
  }
  if (loads != horizon + 1) return no("not one start time for each row of M");

  // The time links, walked from "z_0 = 0": the equation with side 0 and one entry, a load's 1.
  Index init = -1;
  for (Index i = 0; i < rows; ++i) {
    ++seen;
    if (role[sz(i)] == kEq0 && row_nnz[sz(i)] == 1) {
      if (init >= 0) return no("two equations with side 0 and one entry");
      init = i;
    }
  }
  if (init < 0 || plus_load[sz(init)] < 0) return no("no equation z_0 = 0");
  role[sz(init)] = kInit;
  CumulInstance in;
  in.capacity = static_cast<long long>(capacity);
  in.horizon = static_cast<int>(horizon);
  in.cols = cols;
  in.makespan = span;
  in.load.assign(sz(horizon) + 1, -1);
  Index at = plus_load[sz(init)];
  in.load[0] = at;
  int t = 0;
  while (minus_row[sz(at)] >= 0) {
    ++seen;
    const Index r = minus_row[sz(at)];
    if (role[sz(r)] != kEq0) return no("a time link that is no equation with side 0 of its own");
    if (++t > horizon) return no("more time links than rows");
    role[sz(r)] = kLink;
    job_of[sz(r)] = t;
    at = plus_load[sz(r)];
    if (at < 0) return no("a time link without the next load");
    in.load[sz(t)] = at;
  }
  if (t != horizon) return no("time links that are not one chain from z_0");

  // The starts: 1 in the job's equation with side 1, -t in its equation of s_i, -w at the link of t, w at the link of
  // t + p_i.
  std::vector<int> lo(sz(n), INT_MAX), hi(sz(n), -1), count(sz(n), 0);
  std::vector<long long> demand(sz(n), 0);
  std::vector<Index> assign(sz(n), -1);
  for (Index j = 0; j < cols; ++j) {
    if (!is_integral_type(model.col_type[j])) continue;
    const Index k0 = model.A.begin(j), k1 = model.A.end(j);
    if (k1 - k0 != 4) return no("a binary in other than four rows");
    Index in_one = -1, in_def = -1, in_start = -1, in_end = -1;
    double coef = 0.0, w_start = 0.0, w_end = 0.0;
    for (Index k = k0; k < k1; ++k) {
      ++seen;
      const Index i = model.A.index[k];
      const double v = model.A.value[k];
      switch (role[sz(i)]) {
        case kEq1:
        case kAssign:
          if (in_one >= 0 || !(v == 1.0)) return no("a binary not once with entry 1 in an equation with side 1");
          in_one = i;
          break;
        case kDef:
          if (in_def >= 0) return no("a binary twice in equations of start times");
          in_def = i;
          coef = -v;
          break;
        case kLink:
          if (v < 0.0) {
            if (in_start >= 0) return no("a binary that starts twice");
            in_start = i;
            w_start = -v;
          } else {
            if (in_end >= 0) return no("a binary that ends twice");
            in_end = i;
            w_end = v;
          }
          break;
        default: return no("a binary in a row of M or in z_0 = 0");
      }
    }
    if (in_one < 0 || in_def < 0 || in_start < 0 || in_end < 0) return no("a binary without its four rows");
    const int job = job_of[sz(in_def)], when = job_of[sz(in_start)], end = job_of[sz(in_end)];
    if (!(coef == static_cast<double>(when))) return no("a start whose coefficient is not its time");
    if (!(w_start == w_end && w_start >= 1.0 && w_start <= kMaxDemand && w_start == std::floor(w_start))) {
      return no("a demand that is not a positive integer, or two of one start");
    }
    if (broken != 5 && end - when != duration[sz(job)]) return no("an end that is not the job's duration after its start");
    if (broken == 5 && end <= when) return no("an end before its start");
    const long long w = static_cast<long long>(w_start);
    if (demand[sz(job)] == 0) demand[sz(job)] = w;
    else if (demand[sz(job)] != w) return no("two demands of one job");
    if (role[sz(in_one)] == kEq1) {
      if (assign[sz(job)] >= 0) return no("a job in two equations with side 1");
      role[sz(in_one)] = kAssign;
      job_of[sz(in_one)] = job;
      assign[sz(job)] = in_one;
    } else if (job_of[sz(in_one)] != job) {
      return no("an equation with side 1 over two jobs");
    }
    lo[sz(job)] = std::min(lo[sz(job)], when);
    hi[sz(job)] = std::max(hi[sz(job)], when);
    ++count[sz(job)];
  }

  // The windows: consecutive, each start once, the domain of s_i exactly the window.
  std::vector<int> first(sz(n) + 1, 0);
  double energy = 0.0;  // of all jobs: no load, no sum of loads over time and no overload is larger
  for (int i = 0; i < n; ++i) {
    ++seen;
    if (count[sz(i)] == 0) return no("a job without starts");
    energy += static_cast<double>(duration[sz(i)]) * static_cast<double>(demand[sz(i)]);
    if (energy > kMaxEnergy) return no("more load than the search counts exactly");
    if (hi[sz(i)] - lo[sz(i)] + 1 != count[sz(i)]) return no("a window with a gap or a start twice");
    const Index s = start_var[sz(i)];
    if (!(model.col_lb[s] == lo[sz(i)] && model.col_ub[s] == hi[sz(i)])) {
      return no("a start time whose bounds are not its window");
    }
    if (row_nnz[sz(assign[sz(i)])] != count[sz(i)]) return no("an equation with side 1 with more than the job's starts");
    first[sz(i) + 1] = first[sz(i)] + count[sz(i)];
  }
  std::vector<Index> start_col(sz(starts), -1);
  for (Index j = 0; j < cols; ++j) {
    if (!is_integral_type(model.col_type[j])) continue;
    for (Index k = model.A.begin(j); k < model.A.end(j); ++k) {
      if (role[sz(model.A.index[k])] != kDef) continue;
      const int job = job_of[sz(model.A.index[k])], when = static_cast<int>(-model.A.value[k]);
      Index& slot = start_col[sz(first[sz(job)] + when - lo[sz(job)])];
      if (slot >= 0) return no("a start twice");
      slot = j;
    }
    seen += 4;
  }

  // The jobs in the order of their numbers; equal ones are alike to the search.
  std::vector<int> order(sz(n));
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](int x, int y) {
    return std::make_tuple(lo[sz(x)], hi[sz(x)], duration[sz(x)], demand[sz(x)]) <
           std::make_tuple(lo[sz(y)], hi[sz(y)], duration[sz(y)], demand[sz(y)]);
  });
  seen += n * (1 + static_cast<long long>(std::log2(static_cast<double>(n) + 1.0)));
  in.jobs.resize(sz(n));
  in.start_var.resize(sz(n));
  in.first.resize(sz(n));
  in.start_col.reserve(sz(starts));
  for (int k = 0; k < n; ++k) {
    const int i = order[sz(k)];
    in.jobs[sz(k)] = {lo[sz(i)], hi[sz(i)], duration[sz(i)], demand[sz(i)]};
    in.start_var[sz(k)] = start_var[sz(i)];
    in.first[sz(k)] = static_cast<Index>(in.start_col.size());
    in.start_col.insert(in.start_col.end(), start_col.begin() + first[sz(i)], start_col.begin() + first[sz(i) + 1]);
  }
  *out = std::move(in);
  *looked = seen;
  return true;
}

bool cumulative_propagate(const CumulInstance& in, std::vector<int>& a, std::vector<int>& b, long long* work,
                          int broken) {
  std::vector<long long> load(sz(in.horizon) + 2, 0);
  long long steps = 0;
  const bool ok = propagate_core(in, a.data(), b.data(), load, steps, broken, [](int, int, int) {});
  if (work) *work = steps;
  return ok;
}

CumulDeadline cumulative_deadline(const CumulInstance& in, int deadline, const CumulSearchOptions& options) {
  return Search(in, options).run(deadline);
}

CumulPlacement cumulative_place(const CumulInstance& in, int deadline, const std::vector<int>& a,
                                const std::vector<int>& b, uint64_t seed, long long moves,
                                const std::function<bool()>& stop) {
  constexpr long long kRestart = 50000, kCycle = 5000;
  CumulPlacement out;
  const int n = in.jobs_count();
  const long long cap = in.capacity;
  if (n == 0 || deadline < 1) return out;
  Draw draw(seed);
  std::vector<int> s(sz(n));
  std::vector<long long> load(sz(in.horizon) + 2, 0), part;
  long long cost = 0, work = 0, added = 0;
  auto flush = [&] {
    work::add(work - added);
    added = work;
  };
  auto restart = [&] {
    std::fill(load.begin(), load.end(), 0);
    for (int i = 0; i < n; ++i) {
      const CumulJob& job = in.jobs[sz(i)];
      s[sz(i)] = a[sz(i)] + static_cast<int>(draw.below(b[sz(i)] - a[sz(i)] + 1));
      for (int t = s[sz(i)]; t < s[sz(i)] + job.duration; ++t) load[sz(t)] += job.demand;
      work += job.duration;
    }
    cost = 0;
    for (const long long l : load) cost += std::max(0LL, l - cap);
    work += static_cast<long long>(load.size());
  };
  restart();
  for (long long move = 0;; ++move) {
    if (move > 0 && move % kRestart == 0) restart();
    if (cost == 0) {
      work += 2LL * n + in.horizon;
      if (const char* why = cumulative_check(in, s, deadline)) {
        out.refused = why;
      } else {
        out.found = true;
        out.start = s;
      }
      break;
    }
    if (move >= moves) break;
    if (move % CumulSearchOptions::kPoll == 0) {
      flush();
      if (stop && stop()) {
        out.stopped = true;
        break;
      }
    }
    ++out.moves;
    // The job: one that covers an overloaded slot (two in three), or any.
    int j = static_cast<int>(draw.below(n));
    if (cost > 0 && draw.below(3) < 2) {
      const int t0 = static_cast<int>(draw.below(deadline));
      int t = -1;
      for (int k = 0; k < deadline; ++k) {
        const int u = (t0 + k) % deadline;
        if (load[sz(u)] > cap) {
          t = u;
          break;
        }
      }
      work += deadline;
      if (t >= 0) {
        const int j0 = static_cast<int>(draw.below(n));
        for (int k = 0; k < n; ++k) {
          const int i = (j0 + k) % n;
          if (s[sz(i)] <= t && t < s[sz(i)] + in.jobs[sz(i)].duration) {
            j = i;
            break;
          }
        }
        work += n;
      }
    }
    const CumulJob& job = in.jobs[sz(j)];
    const int p = job.duration;
    const long long w = job.demand;
    for (int t = s[sz(j)]; t < s[sz(j)] + p; ++t) load[sz(t)] -= w;
    // The overload that the job adds at each slot, and its sums from a_j.
    const int from = a[sz(j)], to = b[sz(j)] + p;
    part.assign(sz(to - from) + 1, 0);
    for (int t = from; t < to; ++t) {
      part[sz(t - from) + 1] = part[sz(t - from)] + std::min(w, std::max(0LL, load[sz(t)] + w - cap));
    }
    auto added_at = [&](int x) { return part[sz(x + p - from)] - part[sz(x - from)]; };
    const long long without = cost - added_at(s[sz(j)]);
    long long best = LLONG_MAX;
    for (int x = a[sz(j)]; x <= b[sz(j)]; ++x) best = std::min(best, added_at(x));
    const double temperature = 4.0 * std::pow(0.04, static_cast<double>(move % kCycle) / static_cast<double>(kCycle));
    double total = 0.0;
    for (int x = a[sz(j)]; x <= b[sz(j)]; ++x) {
      total += std::exp(static_cast<double>(best - added_at(x)) / temperature);
    }
    double u = draw.unit() * total;
    int pick = b[sz(j)];
    for (int x = a[sz(j)]; x <= b[sz(j)]; ++x) {
      u -= std::exp(static_cast<double>(best - added_at(x)) / temperature);
      if (u < 0.0) {
        pick = x;
        break;
      }
    }
    s[sz(j)] = pick;
    for (int t = pick; t < pick + p; ++t) load[sz(t)] += w;
    cost = without + added_at(pick);
    work += 2LL * (to - from) + 3LL * (b[sz(j)] - a[sz(j)] + 1) + 2LL * p;
  }
  flush();
  out.work = work;
  return out;
}

CumulRun cumulative_run(const CumulInstance& in, const CumulRunOptions& options) {
  const Timer timer;
  CumulRun out;
  const bool prove = options.mode == 1 || options.mode == 2, place = options.mode == 1 || options.mode == 3;
  const int first = in.lower(), last = in.upper();
  out.lower = first;
  long long witness_span = -1;
  if (!options.witness.empty() && cumulative_check(in, options.witness, in.horizon, &witness_span)) witness_span = -1;
  auto lose = [&](const char* where) {
    if (!out.lost) out.lost = where;
  };
  std::vector<int> a, b;
  std::vector<long long> load(sz(in.horizon) + 2, 0);
  for (int deadline = first; deadline <= last; ++deadline) {
    if (options.stop && options.stop()) {
      out.end = CumulRunEnd::Stopped;
      return out;
    }
    root_windows(in, deadline, a, b);
    long long steps = 0;
    const bool root = propagate_core(in, a.data(), b.data(), load, steps, options.broken, [](int, int, int) {});
    work::add(steps);
    out.work += steps;
    if (!root) {
      if (prove) {
        ++out.excluded, ++out.by_root;
        out.lower = deadline + 1;
        if (witness_span >= 0 && witness_span <= deadline) lose("the propagation at the root of a deadline");
      }
      continue;
    }
    // The deadline's search on at most cap states, on the run's counts.
    auto search = [&](long long cap) {
      CumulSearchOptions so;
      so.states = cap;
      so.stop = options.stop;
      so.broken = options.broken;
      if (witness_span >= 0 && witness_span <= deadline) so.witness = options.witness;
      CumulDeadline d = cumulative_deadline(in, deadline, so);
      out.states += d.states;
      out.most_states = std::max(out.most_states, d.states);
      out.work += d.work;
      if (d.lost) lose(d.lost);
      return d;
    };
    // With both, a short search first: a deadline without a schedule costs the local search all of its moves, and most
    // of those deadlines need few states.
    std::optional<CumulDeadline> d;
    if (prove && place && out.states < options.states) {
      const long long cap = std::min(options.deadline_states, options.states - out.states);
      const long long few = std::min(cap, kCumulativeFirstStates);
      d = search(few);
      ++out.searched;
      if (d->end == CumulEnd::Capped && few < cap) d.reset();
    }
    if (place && out.moves < options.moves && (!d || d->end == CumulEnd::Capped)) {
      const long long moves = std::min(options.deadline_moves, options.moves - out.moves);
      const uint64_t seed = (static_cast<uint64_t>(options.seed) << 32) ^ static_cast<uint64_t>(deadline);
      const CumulPlacement p = cumulative_place(in, deadline, a, b, seed, moves, options.stop);
      out.moves += p.moves;
      out.work += p.work;
      if (p.refused) {
        out.refused = p.refused;
        out.end = CumulRunEnd::Refused;
        return out;
      }
      if (p.stopped) {
        out.end = CumulRunEnd::Stopped;
        return out;
      }
      if (p.found) {
        ++out.placed;
        out.first_point_s = timer.elapsed();
        cumulative_check(in, p.start, deadline, &out.makespan);
        out.start = p.start;
        out.deadline = deadline;
        if (!prove) {
          out.end = CumulRunEnd::Incumbent;
          return out;
        }
        if (out.makespan != deadline) {
          out.refused = "a schedule that ends before a deadline that was excluded";
          out.end = CumulRunEnd::Refused;
          return out;
        }
        out.end = CumulRunEnd::Optimal;
        return out;
      }
    }
    if (!prove) {
      if (out.moves >= options.moves) {
        out.end = CumulRunEnd::Capped;
        return out;
      }
      continue;
    }
    if (!d) {
      if (out.states >= options.states) {
        out.end = CumulRunEnd::Capped;
        return out;
      }
      d = search(std::min(options.deadline_states, options.states - out.states));
      if (!place) ++out.searched;
    }
    switch (d->end) {
      case CumulEnd::Excluded:
        ++out.excluded;
        out.lower = deadline + 1;
        continue;
      case CumulEnd::Found:
        out.first_point_s = timer.elapsed();
        out.start = d->start;
        out.deadline = deadline;
        if (options.broken != 2 && (cumulative_check(in, d->start, deadline, &out.makespan) || out.makespan != deadline)) {
          out.refused = "a schedule that ends before a deadline that was excluded";
          out.end = CumulRunEnd::Refused;
          return out;
        }
        if (options.broken == 2) out.makespan = deadline;
        out.end = CumulRunEnd::Optimal;
        return out;
      case CumulEnd::Capped:
        if (options.broken == 3) out.lower = deadline + 1;  // the control's mistake: a capped search raises the bound
        out.end = CumulRunEnd::Capped;
        return out;
      case CumulEnd::Stopped: out.end = CumulRunEnd::Stopped; return out;
      case CumulEnd::Refused:
        out.refused = d->refused;
        out.end = CumulRunEnd::Refused;
        return out;
    }
  }
  out.end = prove ? CumulRunEnd::Exhausted : CumulRunEnd::Capped;
  return out;
}

CumulativeAttempt cumulative_solve(const Model& model, const SolverParams& params, const std::vector<double>& start,
                                   const Timer& timer, const Logger& log,
                                   const std::function<void(const std::vector<double>&, double)>& found,
                                   CumulativeRecord* record) {
  const int mode = cumulative_mode(), broken = cumulative_break();
  const long long work_start = work::now();
  CumulativeAttempt out;
  out.work_limit = params.work_limit;
  record->attempts = record->early_rejects = 1;
  // What the attempt has no answer for goes to the ordinary solve, by name.
  const char* reason = !start.empty()                ? "a start is given"
                       : std::getenv("MILP_CUTOFF") ? "MILP_CUTOFF is set"
                       : params.presolve && (std::getenv("MILP_PRESOLVE_ONLY") || std::getenv("MILP_PRESOLVE_DUMP") ||
                                             std::getenv("MILP_PRESOLVE_CHECK")) ? "a tool of the presolve is asked for"
                       : params.duals >= 2    ? "duals are asked for"
                       : params.node_limit >= 0 ? "a node limit, which the search's states have no count in"
                                                : "";
  if (*reason) {
    log.log(recogniser_level("MILP_CUMULATIVE", false), "Cumulative schedule (MILP_CUMULATIVE=%d): not tried: %s\n", mode,
            reason);
    return out;
  }
  ++g_looked;
  const Timer reading;
  // The memory limit as the search reads it: deterministic mode by what the solve holds, not by what is resident.
  const long long limit = static_cast<long long>(params.mem_limit_mb) * (1LL << 20) / 20 * 19;
  const long long budget = limit - (params.deterministic ? 0 : resident_bytes());
  CumulInstance in;
  long long looked = 0, scratch = 0;
  const bool eligible = cumulative_read(model, &in, &reason, &looked, &scratch, budget, broken);
  work::add(looked);
  record->scan_s = reading.elapsed();
  record->work = work::now() - work_start;
  if (!eligible) {
    if (reason == kCumulativeMemory) record->budget_exhausted = 1;
    else record->peak_scratch_bytes = scratch;
    log.log(recogniser_level("MILP_CUMULATIVE", false),
            "Cumulative schedule (MILP_CUMULATIVE=%d): not tried: %s; %lld rows, columns and entries looked at in %.1f us\n",
            mode, reason, looked, 1e6 * record->scan_s);
    return out;
  }
  ++g_recognized;
  record->early_rejects = 0, record->recognized = 1;
  record->peak_scratch_bytes = scratch;
  log.log(1, "Cumulative schedule (MILP_CUMULATIVE=%d): %d jobs on a capacity of %lld, horizon %d, %zu starts, "
             "deadlines from %d to %d; %lld rows, columns and entries looked at in %.1f us\n",
          mode, in.jobs_count(), in.capacity, in.horizon, in.start_col.size(), in.lower(), in.upper(), looked,
          1e6 * record->scan_s);

  ++g_tried;
  const Timer searching;
  const double work_limit = params.deterministic && params.work_limit >= 0.0 ? params.work_limit : kInf;
  auto fall_back = [&](const char* what) {
    record->fallbacks = 1;
    record->action_s = searching.elapsed();
    record->work = work::now() - work_start;
    log.log(1, "Cumulative schedule: %s, the ordinary solve goes on\n", what);
    if (is_finite(work_limit)) out.work_limit = std::max(0.0, work_limit - static_cast<double>(record->work));
    return out;
  };
  CumulRunOptions options;
  options.mode = mode;
  options.broken = broken;
  options.seed = params.seed;
  if (const long long k = cumulative_debug_states(); k > 0) options.deadline_states = k;
  if (const long long k = cumulative_debug_moves(); k > 0) options.deadline_moves = k;
  // A known point of the model as read: without presolve MILP_DEBUG_SOL's is one too.
  const char* debug_point = std::getenv("MILP_DEBUG_SOL_ORIG");
  if (!debug_point && !params.presolve) debug_point = std::getenv("MILP_DEBUG_SOL");
  if (debug_point) {
    const std::vector<double> x = read_point(debug_point);
    options.witness = cumulative_starts(in, x);
    if (options.witness.empty() && x.size() == static_cast<size_t>(model.num_cols()) && model.violation(x).max() <= 1e-6) {
      log.log(0, "DEBUG-SOL: the debug point is cut off by the cumulative schedule's reading of the model\n");
    }
  }
  // The limits of the solve, in the search's order.
  Status stopped = Status::Unknown;
  options.stop = [&] {
    stopped = interrupted()                          ? Status::Interrupted
              : timer.elapsed() >= params.time_limit ? Status::TimeLimit
              : static_cast<double>(work::now() - work_start) >= work_limit ? Status::IterationLimit
                                                                            : Status::Unknown;
    return stopped != Status::Unknown;
  };
  const CumulRun run = cumulative_run(in, options);
  if (run.lost) log.log(0, "DEBUG-SOL: the debug point is cut off by the cumulative schedule, in %s\n", run.lost);
  char first_point[32] = "none";
  if (run.first_point_s >= 0.0) std::snprintf(first_point, sizeof first_point, "%.3g s", run.first_point_s);
  log.log(1, "Cumulative schedule: %s; %d deadlines excluded (%d by the root alone), %d searched, the least not "
             "excluded %d; %lld states (at most %lld at a deadline), %lld moves, %d schedules placed, the first at %s; "
             "%.3g s\n",
          to_string(run.end), run.excluded, run.by_root, run.searched, run.lower, run.states, run.most_states, run.moves,
          run.placed, first_point, searching.elapsed());
  const bool proving = mode == 1 || mode == 2;
  switch (run.end) {
    case CumulRunEnd::Stopped: {
      ++g_stopped;
      record->action_s = searching.elapsed();
      record->work = work::now() - work_start;
      log.log(1, "Cumulative schedule: %s\n", to_string(stopped));
      SolveResult r;
      r.status = stopped;
      // Only deadlines whose search was exhausted are below the least not excluded.
      if (proving && run.lower > in.lower()) r.bound = static_cast<double>(run.lower);
      r.stats.time = timer.elapsed();
      out.answer = std::move(r);
      return out;
    }
    case CumulRunEnd::Capped:
      ++g_capped;
      record->budget_exhausted = 1;
      if (proving && run.lower > in.lower()) {
        ++g_raised;
        out.lower = static_cast<double>(run.lower);
        out.makespan = in.makespan;
      }
      return fall_back(proving ? "a cap on the states of the search, every deadline below the least not excluded is"
                                 " proven"
                               : "the local search's moves used up, no schedule");
    case CumulRunEnd::Exhausted:
      ++g_refused;
      return fall_back("every deadline excluded, nothing is concluded");
    case CumulRunEnd::Refused:
      ++g_refused;
      return fall_back(run.refused ? run.refused : "a schedule refused");
    case CumulRunEnd::Incumbent:
    case CumulRunEnd::Optimal: break;
  }

  // The point of the schedule, checked on the model: its rows without any miss, and its cost the deadline.
  std::vector<double> x = cumulative_point(in, run.start);
  work::add(2LL * model.num_cols() + model.num_rows() + model.A.nnz());
  const bool unchecked = broken == 2 || broken == 5;
  const char* refused = x.empty() ? "a schedule without a point"
                        : !unchecked && model.violation(x).max() != 0.0 ? "a point that misses the model's rows"
                        : !unchecked && model.objective_value(x) != static_cast<double>(run.deadline)
                            ? "a point of another cost than its deadline"
                            : "";
  if (*refused) {
    ++g_refused;
    return fall_back(refused);
  }
  record->constructed = 1;
  const double objective = model.objective_value(x);
  if (run.end == CumulRunEnd::Incumbent) {
    ++g_incumbent;
    out.point = std::move(x);
    char what[96];
    std::snprintf(what, sizeof what, "a schedule of makespan %.17g from the local search, nothing proven", objective);
    return fall_back(what);
  }
  ++g_proven;
  found(x, objective);
  record->accepted = 1;
  record->action_s = searching.elapsed();
  record->work = work::now() - work_start;
  log.log(1, "Cumulative schedule: every deadline below %d excluded, the makespan %.17g is optimal\n", run.deadline,
          objective);
  SolveResult r;
  r.status = Status::Optimal;
  r.has_solution = true;
  r.objective = objective;
  r.bound = r.stats.root_bound = static_cast<double>(run.deadline);
  r.x = std::move(x);
  r.stats.time = timer.elapsed();
  out.answer = std::move(r);
  return out;
}

}  // namespace milp
