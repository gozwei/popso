// MILP_SCHED_PRED: see schedule_pred.hpp for the structure, the rows and their proof.

#include "milp/presolve/schedule_pred.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <iterator>
#include <numeric>
#include <tuple>

namespace milp {

namespace {

// A row  s_after - s_before + m b >= p  (b = 0: `after` starts only when `before` is done).
struct Disjunction {
  Index after, before, binary, row;
  long long m, p;
};

// A row  b + other = 1, once from each binary's side.
struct Tie {
  Index binary, other, row;
};

// A row of two or three entries that may be one of the two forms.
struct SmallRow {
  Index row;
  int count = 0;  // of the entries seen, up to 4
  std::array<Index, 3> col{};
  std::array<double, 3> val{};
};

// v as an integer, exactly, if |v| <= max_abs (a NaN is none).
bool as_integer(double v, double max_abs, long long* out) {
  if (!(std::abs(v) <= max_abs)) return false;
  const auto k = static_cast<long long>(v);
  if (static_cast<double>(k) != v) return false;
  *out = k;
  return true;
}

bool is_explicit_integer(const Model& m, Index j) {
  return m.col_type[j] == VarType::Integer || m.col_type[j] == VarType::Binary;
}

// An integer column whose bounds leave no values but 0 and 1 (a fixed one too).
bool is_binary(const Model& m, Index j) {
  const double lb = m.col_lb[j], ub = m.col_ub[j];
  return is_explicit_integer(m, j) && (lb == 0.0 || lb == 1.0) && (ub == 0.0 || ub == 1.0) && lb <= ub;
}

// The sides that the two forms have: 1 or -1 on both for an equation, exactly one finite one of 1, 2, ... in the row's
// >= direction for a disjunction.
bool may_be_equation(double lb, double ub) { return lb == ub && std::abs(lb) == 1.0; }
bool may_be_disjunction(double lb, double ub, double max_abs, long long* p) {
  if (is_finite(lb) == is_finite(ub)) return false;
  return (is_finite(lb) ? ub == kInf && as_integer(lb, max_abs, p) : lb == -kInf && as_integer(-ub, max_abs, p)) && *p >= 1;
}

bool read_equation(const Model& m, const SmallRow& r, std::vector<Tie>& out) {
  const double side = m.row_lb[r.row];
  if (r.count != 2 || r.col[0] == r.col[1] || r.val[0] != side || r.val[1] != side) return false;
  if (!is_binary(m, r.col[0]) || !is_binary(m, r.col[1])) return false;
  out.push_back({r.col[0], r.col[1], r.row});
  out.push_back({r.col[1], r.col[0], r.row});
  return true;
}

bool read_disjunction(const Model& m, const SmallRow& r, double max_abs, std::vector<Disjunction>& out) {
  long long p = 0;
  if (r.count != 3 || !may_be_disjunction(m.row_lb[r.row], m.row_ub[r.row], max_abs, &p)) return false;
  if (r.col[0] == r.col[1] || r.col[0] == r.col[2] || r.col[1] == r.col[2]) return false;
  const double sign = is_finite(m.row_lb[r.row]) ? 1.0 : -1.0;
  int readings = 0;
  Disjunction d{-1, -1, -1, r.row, 0, p};
  for (int b = 0; b < 3; ++b) {
    const int x = (b + 1) % 3, y = (b + 2) % 3;
    const double vx = sign * r.val[x], vy = sign * r.val[y];
    long long big = 0;
    if (!((vx == 1.0 && vy == -1.0) || (vx == -1.0 && vy == 1.0))) continue;
    if (!as_integer(sign * r.val[b], max_abs, &big) || big < 1 || !is_binary(m, r.col[b])) continue;
    if (!is_explicit_integer(m, r.col[x]) || !is_explicit_integer(m, r.col[y])) continue;
    ++readings;
    d.after = vx > 0.0 ? r.col[x] : r.col[y];
    d.before = vx > 0.0 ? r.col[y] : r.col[x];
    d.binary = r.col[b];
    d.m = big;
  }
  if (readings != 1) return false;  // none, or M = 1 and two columns that could be the binary
  out.push_back(d);
  return true;
}

constexpr long long kMaxSum = 1LL << 53;  // a row's numbers are exact doubles

struct Scanner {
  const Model& m;
  const SchedPredOptions& opt;
  SchedPredResult& out;
  std::vector<Tie> ties;                // by binary, other, row
  std::vector<Disjunction> dis;         // by after, before, binary, M, duration, row
  std::vector<Index> starts;            // the columns that are a start in some disjunction, ascending
  std::vector<std::array<Index, 3>> use;  // (binary, after, before), distinct
  long long asked = 0;                  // work at the last question to opt.stop

  bool stopped() {
    if (!out.stopped && opt.stop && (asked == 0 || out.work - asked >= 65536)) {
      asked = std::max(out.work, 1LL);
      out.stopped = opt.stop(out.work);
    }
    return out.stopped;
  }

  // The rows of the two forms, into ties and dis. False: too few for a component of min_jobs.
  bool read() {
    const Index rows = m.num_rows();
    const long long n = std::max<Index>(opt.min_jobs, 2), need_dis = n * (n - 1), need_eq = need_dis / 2;
    // A break that needs fewer rows than the proof does.
    const bool fewer = opt.broken == SchedPredBreak::Star || opt.broken == SchedPredBreak::Complement;
    out.work += rows;
    long long eq = 0, dj = 0, p = 0;
    for (Index i = 0; i < rows; ++i) {
      eq += may_be_equation(m.row_lb[i], m.row_ub[i]);
      dj += may_be_disjunction(m.row_lb[i], m.row_ub[i], opt.max_abs, &p);
    }
    if (stopped() || (!fewer && (eq < need_eq || dj < need_dis)) || dj == 0) return false;
    // Their entries, in one pass over the columns. Most rows have more than three: those keep their count only.
    std::vector<Index> slot(static_cast<size_t>(rows), -1);
    std::vector<SmallRow> small;
    small.reserve(static_cast<size_t>(eq + dj));
    for (Index i = 0; i < rows; ++i) {
      if (!may_be_equation(m.row_lb[i], m.row_ub[i]) && !may_be_disjunction(m.row_lb[i], m.row_ub[i], opt.max_abs, &p)) continue;
      slot[i] = static_cast<Index>(small.size());
      small.push_back({i});
    }
    out.work += rows + m.num_cols() + m.A.nnz();
    long long seen = 0;
    for (Index j = 0; j < m.num_cols(); ++j) {
      for (Index k = m.A.begin(j); k < m.A.end(j); ++k) {
        const Index s = slot[m.A.index[k]];
        if (s < 0) continue;
        SmallRow& r = small[s];
        if (r.count < 3) r.col[r.count] = j, r.val[r.count] = m.A.value[k];
        if (r.count < 4) ++r.count;
      }
      if ((seen += m.A.end(j) - m.A.begin(j)) >= 1 << 20) {  // a millisecond
        seen = 0;
        if (opt.stop && opt.stop(out.work)) out.stopped = true;
        if (out.stopped) return false;
      }
    }
    for (const SmallRow& r : small) {
      out.equations += may_be_equation(m.row_lb[r.row], m.row_ub[r.row]) && read_equation(m, r, ties);
      out.disjunctions += read_disjunction(m, r, opt.max_abs, dis);
    }
    out.work += 4 * static_cast<long long>(small.size());
    return (fewer || out.equations >= need_eq) && (fewer ? out.disjunctions > 0 : out.disjunctions >= need_dis);
  }

  void sort_rows() {
    std::sort(ties.begin(), ties.end(), [](const Tie& a, const Tie& b) {
      return std::tie(a.binary, a.other, a.row) < std::tie(b.binary, b.other, b.row);
    });
    std::sort(dis.begin(), dis.end(), [](const Disjunction& a, const Disjunction& b) {
      return std::tie(a.after, a.before, a.binary, a.m, a.p, a.row) < std::tie(b.after, b.before, b.binary, b.m, b.p, b.row);
    });
    for (size_t k = 1; k < ties.size(); ++k) {  // each equation is there twice: counted from its smaller binary
      const Tie &a = ties[k - 1], &b = ties[k];
      out.duplicates += a.binary == b.binary && a.other == b.other && a.binary < a.other;
    }
    for (size_t k = 1; k < dis.size(); ++k) {
      const Disjunction &a = dis[k - 1], &b = dis[k];
      out.duplicates += std::tie(a.after, a.before, a.binary, a.m, a.p) == std::tie(b.after, b.before, b.binary, b.m, b.p);
    }
    for (const Disjunction& d : dis) {
      starts.push_back(d.after), starts.push_back(d.before);
      use.push_back({d.binary, d.after, d.before});
    }
    std::sort(starts.begin(), starts.end());
    starts.erase(std::unique(starts.begin(), starts.end()), starts.end());
    std::sort(use.begin(), use.end());
    use.erase(std::unique(use.begin(), use.end()), use.end());
    // Sorts and searches: n log n, at about two units a step.
    const auto steps = [](size_t n) { return 2 * static_cast<long long>(n) * (1 + std::ilogb(static_cast<double>(n) + 1.0)); };
    out.work += steps(ties.size()) + steps(dis.size()) + steps(starts.size()) + steps(use.size());
  }

  Index start_index(Index col) const {
    return static_cast<Index>(std::lower_bound(starts.begin(), starts.end(), col) - starts.begin());
  }

  // The binary that shares an equation with b, and the equation; -1 with none, -2 with more than one other binary.
  std::pair<Index, Index> partner(Index b) const {
    auto it = std::lower_bound(ties.begin(), ties.end(), b, [](const Tie& t, Index v) { return t.binary < v; });
    if (it == ties.end() || it->binary != b) return {-1, -1};
    const Index other = it->other, row = it->row;
    for (; it != ties.end() && it->binary == b; ++it) {
      if (it->other != other) return {-2, -1};
    }
    return {other, row};
  }

  bool reused(Index b) const {
    auto it = std::lower_bound(use.begin(), use.end(), std::array<Index, 3>{b, -1, -1});
    if (it != use.end() && it + 1 != use.end() && (*(it + 1))[0] == b) return true;
    return std::binary_search(starts.begin(), starts.end(), b);
  }

  // The component of `jobs` (start columns, ascending) and `rows` (indices into dis), certified; or the reason why not.
  bool certify(const std::vector<Index>& jobs, const std::vector<Index>& rows, SchedPredComponent& c, SchedPredSkip& why) {
    const size_t n = jobs.size();
    if (n < static_cast<size_t>(opt.min_jobs)) return why = SchedPredSkip::Small, false;
    if (n > static_cast<size_t>(opt.max_jobs)) return why = SchedPredSkip::Large, false;
    out.work += static_cast<long long>(n * n) * 16 + 8 * static_cast<long long>(rows.size());
    c.start = jobs;
    c.release.assign(n, 0), c.duration.assign(n, 0);
    c.binary.assign(n * n, -1), c.row.assign(n * n, -1), c.equation.assign(n * n, -1);
    std::vector<long long> big(n * n, 0);
    auto local = [&](Index col) { return static_cast<size_t>(std::lower_bound(jobs.begin(), jobs.end(), col) - jobs.begin()); };
    bool two_durations = false, again = false;
    for (const Index k : rows) {
      const Disjunction& d = dis[k];
      const size_t at = local(d.after) * n + local(d.before);
      long long& p = c.duration[local(d.before)];
      two_durations = two_durations || (p != 0 && p != d.p);
      p = std::max(p, d.p);
      if (c.binary[at] < 0) {
        c.binary[at] = d.binary, c.row[at] = d.row, big[at] = d.m;
      } else if (c.binary[at] != d.binary || big[at] != d.m) {
        again = true;
      }
    }
    if (again) return why = SchedPredSkip::Conflict, false;
    for (const Index b : c.binary) {
      if (b >= 0 && reused(b)) return why = SchedPredSkip::Reused, false;
    }
    if (two_durations && opt.broken != SchedPredBreak::Duration) return why = SchedPredSkip::Duration, false;
    for (size_t i = 0; i < n; ++i) {
      if (!as_integer(m.col_lb[jobs[i]], opt.max_abs, &c.release[i])) return why = SchedPredSkip::Release, false;
    }
    if (opt.broken != SchedPredBreak::Star) {
      for (size_t at = 0; at < n * n; ++at) {
        if (at / n != at % n && c.binary[at] < 0) return why = SchedPredSkip::Missing, false;
      }
    }
    for (size_t i = 0; i < n; ++i) {
      for (size_t j = 0; j < n; ++j) {
        if (c.binary[i * n + j] < 0) continue;
        const auto [other, row] = partner(c.binary[i * n + j]);
        c.equation[i * n + j] = row;
        if (opt.broken == SchedPredBreak::Complement) continue;
        if (other < 0 || other != c.binary[j * n + i]) return why = SchedPredSkip::Complement, false;
      }
    }
    return true;
  }

  // The rows of a certified component, all or none (max_nnz).
  bool add_rows(const SchedPredComponent& c, Index number) {
    const size_t n = static_cast<size_t>(c.jobs());
    std::vector<long long> releases = c.release;
    std::sort(releases.begin(), releases.end());
    releases.erase(std::unique(releases.begin(), releases.end()), releases.end());
    if (opt.mode == 1) releases.resize(1);
    std::vector<SchedPredRow> rows;
    long long nnz = 0;
    for (size_t i = 0; i < n; ++i) {
      // Two t of one job count different jobs (the one released at the smaller t is another job, or t = r_i): no two of
      // these rows are alike.
      for (const long long t : releases) {
        if (t > c.release[i]) break;
        SchedPredRow r;
        r.component = number, r.start = c.start[i], r.side = t;
        long long sum = std::abs(t);
        for (size_t j = 0; j < n; ++j) {
          const bool counted = c.release[j] >= t || opt.broken == SchedPredBreak::Release;
          const Index b = opt.broken == SchedPredBreak::Reversed ? c.binary[i * n + j] : c.binary[j * n + i];
          if (j == i || !counted || b < 0) continue;
          r.coef.emplace_back(b, -c.duration[j]);
          sum += c.duration[j];
        }
        out.work += static_cast<long long>(n) * 4;
        if (r.coef.empty()) continue;
        if (sum > kMaxSum) return false;
        r.coef.emplace_back(r.start, 1);
        std::sort(r.coef.begin(), r.coef.end());
        nnz += static_cast<long long>(r.coef.size());
        rows.push_back(std::move(r));
      }
    }
    if (out.nnz + nnz > opt.max_nnz) return false;
    out.nnz += nnz;
    out.rows.insert(out.rows.end(), std::make_move_iterator(rows.begin()), std::make_move_iterator(rows.end()));
    return true;
  }

  void run() {
    if (!read()) return;
    sort_rows();
    // Components: the starts joined by the disjunctions.
    const Index n = static_cast<Index>(starts.size());
    std::vector<Index> up(static_cast<size_t>(n));
    std::iota(up.begin(), up.end(), 0);
    auto find = [&](Index v) {
      while (up[v] != v) v = up[v] = up[up[v]];
      return v;
    };
    for (const Disjunction& d : dis) {
      const Index a = find(start_index(d.after)), b = find(start_index(d.before));
      up[std::max(a, b)] = std::min(a, b);  // a root is its component's first start
    }
    std::vector<std::vector<Index>> jobs(static_cast<size_t>(n)), rows(static_cast<size_t>(n));
    for (Index v = 0; v < n; ++v) jobs[find(v)].push_back(starts[v]);
    for (size_t k = 0; k < dis.size(); ++k) rows[find(start_index(dis[k].after))].push_back(static_cast<Index>(k));
    out.work += 4 * static_cast<long long>(n) + 16 * static_cast<long long>(dis.size());
    for (Index v = 0; v < n; ++v) {
      if (jobs[v].empty()) continue;
      if (stopped()) return;
      ++out.found;
      SchedPredComponent c;
      SchedPredSkip why = SchedPredSkip::Cap;
      if (certify(jobs[v], rows[v], c, why) && add_rows(c, static_cast<Index>(out.components.size()))) {
        out.components.push_back(std::move(c));
      } else {
        ++out.skipped[static_cast<size_t>(why)];
      }
    }
  }
};

std::atomic<long long> g_scans{0}, g_found{0}, g_components{0}, g_rows{0}, g_nnz{0}, g_work{0};

int env_int(const char* name) {
  const char* v = std::getenv(name);
  return v ? std::atoi(v) : 0;
}

}  // namespace

int sched_pred_mode() {
  const char* v = std::getenv("MILP_SCHED_PRED");
  return !v || !*v ? 2 : std::clamp(std::atoi(v), 0, 2);
}

SchedPredBreak sched_pred_break() {
  const int v = env_int("MILP_DEBUG_SCHED_PRED_BREAK");
  return v >= 1 && v <= 5 ? static_cast<SchedPredBreak>(v) : SchedPredBreak::None;
}

const char* sched_pred_skip_name(SchedPredSkip s) {
  static constexpr const char* kNames[kSchedPredSkips] = {
      "too small", "too large", "a pair read two ways", "a binary used twice", "two durations", "no finite release",
      "a pair without a row", "no equation", "too many nonzeros"};
  return kNames[static_cast<size_t>(s)];
}

SchedPredResult find_schedule_rows(const Model& m, const SchedPredOptions& opt) {
  SchedPredResult out;
  Scanner{m, opt, out, {}, {}, {}, {}}.run();
  if (out.stopped) {  // nothing half done
    out.components.clear(), out.rows.clear();
    out.nnz = 0;
  }
  return out;
}

MipProblem with_schedule_rows(const MipProblem& p, const std::vector<SchedPredRow>& rows) {
  MipProblem q = p;
  const Index n = p.num_cols(), m0 = p.num_rows();
  std::vector<Index> extra(static_cast<size_t>(n) + 1, 0);  // new entries of the columns before j
  for (const SchedPredRow& r : rows) {
    q.row_lb.push_back(static_cast<double>(r.side));
    q.row_ub.push_back(kInf);
    for (const auto& [j, v] : r.coef) ++extra[static_cast<size_t>(j) + 1];
  }
  std::partial_sum(extra.begin(), extra.end(), extra.begin());
  // Each column moves up by the new entries before it, the last one first, and has room for its own behind it.
  SparseMatrix& A = q.A;
  A.num_minor = m0 + static_cast<Index>(rows.size());
  A.index.resize(A.index.size() + static_cast<size_t>(extra[n]));
  A.value.resize(A.index.size());
  std::vector<Index> end(static_cast<size_t>(n));  // where the next new entry of a column goes
  for (Index j = n - 1; j >= 0; --j) {
    const Index from = p.A.begin(j), to = p.A.end(j);
    end[j] = to + extra[j];
    std::move_backward(A.index.begin() + from, A.index.begin() + to, A.index.begin() + end[j]);
    std::move_backward(A.value.begin() + from, A.value.begin() + to, A.value.begin() + end[j]);
  }
  for (Index j = 0; j <= n; ++j) A.start[j] += extra[j];
  for (size_t i = 0; i < rows.size(); ++i) {  // row by row: each column's rows stay ascending
    for (const auto& [j, v] : rows[i].coef) {
      A.index[end[j]] = m0 + static_cast<Index>(i);
      A.value[end[j]++] = static_cast<double>(v);
    }
  }
  return q;
}

long long schedule_row_slack(const SchedPredRow& row, const std::vector<double>& x) {
  long long s = -row.side;
  for (const auto& [j, v] : row.coef) s += v * std::llround(x[static_cast<size_t>(j)]);
  return s;
}

void print_schedule_rows(std::FILE* f, const Model& m, const SchedPredResult& r) {
  const auto col = [&](Index j) { return m.col_names[static_cast<size_t>(j)].c_str(); };
  const auto row = [&](Index i) { return i < 0 ? "-" : m.row_names[static_cast<size_t>(i)].c_str(); };
  for (size_t k = 0; k < r.components.size(); ++k) {
    const SchedPredComponent& c = r.components[k];
    const size_t n = static_cast<size_t>(c.jobs());
    std::fprintf(f, "SCHED-PRED: component %zu: %zu jobs\n", k, n);
    for (size_t i = 0; i < n; ++i) {
      std::fprintf(f, "SCHED-PRED:   job %s release %lld duration %lld\n", col(c.start[i]), c.release[i], c.duration[i]);
    }
    for (size_t at = 0; at < n * n; ++at) {
      if (c.binary[at] < 0) continue;
      std::fprintf(f, "SCHED-PRED:   %s = 0: %s after %s (row %s, equation %s)\n", col(c.binary[at]), col(c.start[at / n]),
                   col(c.start[at % n]), row(c.row[at]), row(c.equation[at]));
    }
  }
  for (const SchedPredRow& s : r.rows) {
    std::fprintf(f, "SCHED-PRED: row %d:", static_cast<int>(s.component));
    for (const auto& [j, v] : s.coef) std::fprintf(f, " %+lld %s", v, col(j));
    std::fprintf(f, " >= %lld\n", s.side);
  }
}

SchedPredCounts sched_pred_counts() { return {g_scans, g_found, g_components, g_rows, g_nnz, g_work}; }

void count_sched_pred(const SchedPredResult& r) {
  ++g_scans;
  g_found += r.found;
  g_components += static_cast<long long>(r.components.size());
  g_rows += static_cast<long long>(r.rows.size());
  g_nnz += r.nnz;
  g_work += r.work;
}

}  // namespace milp
