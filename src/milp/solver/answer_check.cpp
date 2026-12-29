#include "milp/solver/answer_check.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>

#include "milp/core/log.hpp"
#include "milp/core/timer.hpp"
#include "milp/lp/exact_dot.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/quad_answer.hpp"
#include "milp/solver/solver.hpp"

namespace milp {

namespace {

constexpr double kAnswerTol = 1e-6;  // the residue's and the band's feasibility (project rules), absolute
constexpr double kLargeTerm = 17179869184.0;  // 2^34: half an ulp of such a term is above 1e-6 (T-0664)

// d = d_hi + d_lo (d_lo the rounding of d_hi) is above tol.
bool above(double d_hi, double d_lo, double tol) {
  return !std::isfinite(d_hi) ? !(d_hi < 0.0) : (d_hi > tol || (d_hi == tol && d_lo > 0.0));
}

// d = d_hi + d_lo is above kAnswerTol plus 4 ulp of term (>= 0): more than rounding at the term's size explains (the
// residue's rule, project rules; MILP_ANSWER_EXACT=4).
bool beyond(double d_hi, double d_lo, double term) {
  const double slack = 4.0 * (std::nextafter(term, kInf) - term);
  const double d = d_hi - slack;
  const double e = exact::two_sum_err(d_hi, -slack, d);
  return above(d, e + d_lo, kAnswerTol);
}

std::string row_name(const Model& m, Index i) {
  const std::string& s = m.row_names[static_cast<size_t>(i)];
  return s.empty() ? "#" + std::to_string(i) : s;
}

std::string col_name(const Model& m, Index j) {
  const std::string& s = m.col_names[static_cast<size_t>(j)];
  return s.empty() ? "#" + std::to_string(j) : s;
}

// Row i's integer column whose rounding (from x to rounded) moves the row most, as text; empty when none moves it.
std::string moved_most(const Model& m, Index i, const std::vector<double>& x, const std::vector<double>& rounded) {
  Index col = -1;
  double most = 0.0;
  for (Index j = 0; j < m.num_cols(); ++j) {
    const double d = std::abs(x[static_cast<size_t>(j)] - rounded[static_cast<size_t>(j)]);
    if (!(d > 0.0)) continue;
    for (Index p = m.A.begin(j); p < m.A.end(j); ++p) {
      if (m.A.index[p] == i && std::abs(m.A.value[p]) * d > most) most = std::abs(m.A.value[p]) * d, col = j;
    }
  }
  if (col < 0) return "";
  char off[32];
  std::snprintf(off, sizeof off, "%.3g",
                std::abs(x[static_cast<size_t>(col)] - rounded[static_cast<size_t>(col)]));
  return ", moved most by " + col_name(m, col) + " (" + off + " off its integer)";
}

std::atomic<long long> g_reports{0};
thread_local std::optional<Status> t_replaced;  // answer_exact_take_replaced (the tests)

// The measurement of both forms of a problem: p's matrix, sides and bounds (Model and MipProblem name them alike).
// semi(j): column j may also be 0.
template <class Problem, class Semi>
AnswerCheck measure(const Problem& p, const Semi& semi, const std::vector<double>& x) {
  AnswerCheck c;
  const Index n = p.num_cols(), m = p.num_rows();
  if (static_cast<Index>(x.size()) != n) return c;
  // Each row's sum as Dot2 keeps it (exact_dot.hpp: hi the running sum of the rounded products, lo their errors and
  // the additions'), its products' magnitudes and count (dot2_finish's error bound, far below 1e-6 here), and its
  // largest term.
  std::vector<double> hi(static_cast<size_t>(m), 0.0), lo(static_cast<size_t>(m), 0.0);
  std::vector<double> abs_sum(static_cast<size_t>(m), 0.0), largest(static_cast<size_t>(m), 0.0);
  std::vector<double> count(static_cast<size_t>(m), 0.0);
  for (Index j = 0; j < n; ++j) {
    const double xj = x[static_cast<size_t>(j)];
    // The bound: x - ub (lb - x) exactly is d + e (TwoSum); a semi-continuous column may also be 0.
    double miss = 0.0;
    bool missed = false, missed_beyond = false;
    for (const bool upper : {false, true}) {
      const double b = upper ? p.col_ub[static_cast<size_t>(j)] : p.col_lb[static_cast<size_t>(j)];
      if (std::isinf(b) && (upper ? b > 0.0 : b < 0.0)) continue;
      const double d = upper ? xj - b : b - xj;
      const double e = upper ? exact::two_sum_err(xj, -b, d) : exact::two_sum_err(b, -xj, d);
      if (above(d, e, kAnswerTol)) missed = true, miss = std::max(miss, d);
      if (beyond(d, e, std::abs(xj))) missed_beyond = true;
    }
    if (missed && xj == 0.0 && semi(j)) missed = false;
    if (missed) {
      ++c.bounds_missed;
      if (!(std::abs(xj) < kLargeTerm)) {
        ++c.bounds_missed_large;
      } else if (missed_beyond) {
        ++c.bounds_missed_beyond;
        if (c.beyond_col < 0 || miss > c.beyond_bound_miss) c.beyond_bound_miss = miss, c.beyond_col = j;
      }
      if (c.worst_col < 0 || miss > c.worst_bound_miss) c.worst_bound_miss = miss, c.worst_col = j;
    }
    if (xj == 0.0) continue;
    for (Index k = p.A.begin(j); k < p.A.end(j); ++k) {
      const size_t i = static_cast<size_t>(p.A.index[k]);
      const double a = p.A.value[k];
      exact::dot2_add(hi[i], lo[i], a, xj);
      const double t = a * xj;
      abs_sum[i] += std::abs(t);
      largest[i] = std::max(largest[i], std::abs(t));
      count[i] += 1.0;
    }
  }
  for (Index i = 0; i < m; ++i) {
    const size_t k = static_cast<size_t>(i);
    if (largest[k] >= kLargeTerm) ++c.rows_large;
    // lb - sum and sum - ub, each as r_hi + r_lo (dot2_finish computes c - sum).
    double miss = 0.0;
    bool missed = false, missed_beyond = false;
    for (const bool upper : {false, true}) {
      const double side = upper ? p.row_ub[k] : p.row_lb[k];
      if (std::isinf(side) && (upper ? side > 0.0 : side < 0.0)) continue;
      double r_hi = 0.0, r_lo = 0.0;
      exact::dot2_finish(side, hi[k], lo[k], abs_sum[k], count[k], r_hi, r_lo);
      if (upper) r_hi = -r_hi, r_lo = -r_lo;
      if (above(r_hi, r_lo, kAnswerTol)) missed = true, miss = std::max(miss, std::isnan(r_hi) ? kInf : r_hi);
      if (beyond(r_hi, r_lo, largest[k])) missed_beyond = true;
    }
    if (!missed) continue;
    ++c.rows_missed;
    if (largest[k] >= kLargeTerm || !std::isfinite(miss)) {
      ++c.rows_missed_large;
    } else if (missed_beyond) {
      ++c.rows_missed_beyond;
      if (c.beyond_row < 0 || miss > c.beyond_row_miss) c.beyond_row_miss = miss, c.beyond_row = i;
    }
    if (c.worst_row < 0 || miss > c.worst_row_miss) c.worst_row_miss = miss, c.worst_row = i, c.worst_row_term = largest[k];
  }
  return c;
}

// What the measurements c and w (integer columns rounded; c itself where none moves) say of a status, at `mode`.
bool refuses(int mode, const AnswerCheck& c, const AnswerCheck& w) {
  const bool missed = c.rows_missed + c.bounds_missed + w.rows_missed + w.bounds_missed > 0;
  const bool missed_large =
      c.rows_missed_large + c.bounds_missed_large + w.rows_missed_large + w.bounds_missed_large > 0;
  const bool missed_beyond =
      c.rows_missed_beyond + c.bounds_missed_beyond + w.rows_missed_beyond + w.bounds_missed_beyond > 0;
  return mode == 2 ? missed : mode >= 3 && (missed_large || (mode >= 4 && missed_beyond));
}

// A status that claims the point: OPTIMAL, a limit or INTERRUPTED (T-1280) becomes NUMERIC, any other stays.
void refuse_point(SolveResult& r) {
  switch (r.status) {
    case Status::Optimal:
    case Status::TimeLimit:
    case Status::NodeLimit:
    case Status::MemoryLimit:
    case Status::IterationLimit:
    case Status::Interrupted:
      t_replaced = r.status;
      r.status = Status::NumericalError;
      break;
    default:
      break;
  }
}

// MILP_ANSWER_EXACT_QUAD: the report for a quadratic model (quad_answer.hpp); every miss it counts refuses the point.
void quad_report(const Model& model, const Logger& log, SolveResult& r) {
  if (!r.has_solution) {
    log.log(1, "Exact check of the returned point (MILP_ANSWER_EXACT_QUAD): no point; status %s\n",
            to_string(r.status));
    return;
  }
  const Timer timer;
  const QuadAnswer a = check_quad_answer_twice(model, r.x);
  const double secs = timer.elapsed();
  if (!a.holds()) {
    log.log(1, "WARNING: the returned point misses the model in exact arithmetic (MILP_ANSWER_EXACT_QUAD): %s\n",
            a.text(model).c_str());
  }
  const Status before = r.status;
  if (!a.holds()) refuse_point(r);
  std::string status = to_string(before);
  if (r.status != before) status += std::string(" -> ") + to_string(r.status);
  const auto counts = [](const QuadAnswerCheck& c) {
    char buf[200];
    std::snprintf(buf, sizeof buf,
                  "%d linear rows, %d quadratic rows, %d column bounds, %d integer columns missed, worst miss %.4g",
                  c.linear.missed, c.quadratic.missed, c.bounds.missed, c.integers.missed, c.worst());
    return std::string(buf);
  };
  std::string rounded;
  if (answer_exact_round()) {
    char buf[120];
    std::snprintf(buf, sizeof buf, "; integer columns rounded (the largest distance %.3g): ", a.largest_off);
    rounded = buf + counts(a.moved ? a.rounded : a.point);
  }
  log.log(1, "Exact check of the returned point (MILP_ANSWER_EXACT_QUAD): %s%s; status %s; %.3gs\n",
          counts(a.point).c_str(), rounded.c_str(), status.c_str(), secs);
}

}  // namespace

long long answer_exact_reports() { return g_reports.load(); }

std::optional<Status> answer_exact_take_replaced() { return std::exchange(t_replaced, std::nullopt); }

int answer_exact_mode() {
  const char* v = std::getenv("MILP_ANSWER_EXACT");
  if (!v || !*v) return 3;  // the default since T-0670
  const long n = std::strtol(v, nullptr, 10);
  return n <= 0 ? 0 : n >= 4 ? 4 : static_cast<int>(n);
}

bool answer_exact_round() {
  const char* v = std::getenv("MILP_ANSWER_EXACT_ROUND");
  return !v || !*v || std::strtol(v, nullptr, 10) > 0;  // on by default since T-0675
}

RoundedPoint round_integers(const Model& model, const std::vector<double>& x) {
  RoundedPoint p;
  p.x = x;
  const size_t n = std::min(x.size(), static_cast<size_t>(model.num_cols()));
  for (size_t j = 0; j < n; ++j) {
    if (!is_integral_type(model.col_type[j]) || !std::isfinite(x[j])) continue;
    const double v = std::round(x[j]);
    if (v == x[j]) continue;
    const double off = std::abs(x[j] - v);  // exact: v is within 1/2 of x[j]
    p.x[j] = v;
    p.moved = true;
    if (off > 1e-9) ++p.ints_off;
    p.largest_off = std::max(p.largest_off, off);
  }
  return p;
}

AnswerCheck check_answer_exact(const Model& model, const std::vector<double>& x) {
  AnswerCheck c = measure(model, [&](Index j) { return is_semi_type(model.col_type[static_cast<size_t>(j)]); }, x);
  if (c.worst_row >= 0) {
    // The plain double sum, as the solver's own measure (Model::violation) computes it.
    const std::vector<double> act = model.row_activity(x);
    const size_t k = static_cast<size_t>(c.worst_row);
    c.worst_row_plain = std::max(model.row_lb[k] - act[k], act[k] - model.row_ub[k]);
  }
  return c;
}

AnswerCheck check_answer_exact(const MipProblem& p, const std::vector<double>& x) {
  return measure(p, [](Index) { return false; }, x);
}

bool answer_refused(const Model& model, const std::vector<double>& x) {
  const int mode = answer_exact_mode();
  if (mode < 2) return false;
  const AnswerCheck c = check_answer_exact(model, x);
  if (refuses(mode, c, c)) return true;
  if (!answer_exact_round()) return false;
  const RoundedPoint rp = round_integers(model, x);
  return rp.moved && refuses(mode, c, check_answer_exact(model, rp.x));
}

bool answer_refused(const MipProblem& p, const std::vector<double>& x) {
  const int mode = answer_exact_mode();
  if (mode < 2) return false;
  const AnswerCheck c = check_answer_exact(p, x);
  if (refuses(mode, c, c)) return true;
  if (!answer_exact_round()) return false;
  std::vector<double> y = x;
  bool moved = false;
  for (size_t j = 0; j < std::min(y.size(), p.is_int.size()); ++j) {
    if (!p.is_int[j] || !std::isfinite(y[j]) || std::round(y[j]) == y[j]) continue;
    y[j] = std::round(y[j]);
    moved = true;
  }
  return moved && refuses(mode, c, check_answer_exact(p, y));
}

bool answer_holds(const Model& model, const std::vector<double>& x) {
  const auto holds = [&](const std::vector<double>& y) {
    const AnswerCheck c = check_answer_exact(model, y);
    return c.rows_missed == 0 && c.bounds_missed == 0;
  };
  if (static_cast<Index>(x.size()) != model.num_cols() || !holds(x)) return false;
  const RoundedPoint rp = round_integers(model, x);
  return !rp.moved || holds(rp.x);
}

void answer_exact_report(const Model& model, const SolverParams& params, SolveResult& r) {
  t_replaced.reset();
  const int mode = answer_exact_mode();
  if (mode == 0) return;
  g_reports.fetch_add(1);
  const Logger log(params.verbosity);
  if (model.has_quadratic() || model.has_quadratic_rows()) {
    if (answer_exact_quad()) {
      quad_report(model, log, r);
    } else {
      log.log(1, "Exact check of the returned point (MILP_ANSWER_EXACT=%d): not made (quadratic model)\n", mode);
    }
    return;
  }
  if (!r.has_solution) {
    log.log(1, "Exact check of the returned point (MILP_ANSWER_EXACT=%d): no point; status %s\n", mode,
            to_string(r.status));
    return;
  }
  const Timer timer;
  const AnswerCheck c = check_answer_exact(model, r.x);
  // MILP_ANSWER_EXACT_ROUND: the same measure with the integer columns rounded (w; c itself when none moves).
  const bool round = answer_exact_round();
  RoundedPoint rp;
  if (round) rp = round_integers(model, r.x);
  const AnswerCheck w = rp.moved ? check_answer_exact(model, rp.x) : c;
  const double secs = timer.elapsed();
  const bool missed = c.rows_missed + c.bounds_missed + w.rows_missed + w.bounds_missed > 0;
  // Value 3: how many of the missed rows (bounds) have the large term its status asks for. Value 4: also how many of the
  // others are missed by more than rounding at their size explains, and the worst of those.
  const auto with_large = [mode](Index large, Index others, const std::string& worst, double miss, const char* size) {
    if (mode < 3) return std::string();
    const auto number = [](Index k) { return k > 0 ? std::to_string(k) : std::string("none"); };
    std::string text = "; " + number(large) + " of them with a term of 2^34 or more";
    if (mode < 4) return text;
    text += ", " + number(others) + " of the others by more than 1e-6 plus 4 ulp of its " + size;
    if (others == 0) return text;
    char by[32];
    std::snprintf(by, sizeof by, "%.4g", miss);
    return text + " (worst " + worst + " by " + by + ")";
  };
  const auto row_classes = [&](const AnswerCheck& a) {
    return with_large(a.rows_missed_large, a.rows_missed_beyond,
                      a.beyond_row < 0 ? std::string() : row_name(model, a.beyond_row), a.beyond_row_miss,
                      "largest term");
  };
  const auto bound_classes = [&](const AnswerCheck& a) {
    return with_large(a.bounds_missed_large, a.bounds_missed_beyond,
                      a.beyond_col < 0 ? std::string() : col_name(model, a.beyond_col), a.beyond_bound_miss, "value");
  };
  if (c.rows_missed > 0) {
    log.log(1, "WARNING: the returned point misses %d row%s by more than 1e-6 in exact arithmetic (MILP_ANSWER_EXACT): "
               "worst %s by %.4g, by %.4g in double arithmetic, largest term %.3g%s\n",
            c.rows_missed, c.rows_missed == 1 ? "" : "s", row_name(model, c.worst_row).c_str(), c.worst_row_miss,
            c.worst_row_plain, c.worst_row_term, row_classes(c).c_str());
  }
  if (c.bounds_missed > 0) {
    log.log(1, "WARNING: the returned point misses %d column bound%s by more than 1e-6 (MILP_ANSWER_EXACT): worst %s "
               "by %.4g%s\n",
            c.bounds_missed, c.bounds_missed == 1 ? "" : "s", col_name(model, c.worst_col).c_str(), c.worst_bound_miss,
            bound_classes(c).c_str());
  }
  if (rp.moved && w.rows_missed > 0) {
    log.log(1, "WARNING: with its integer columns rounded the returned point misses %d row%s by more than 1e-6 in exact "
               "arithmetic (MILP_ANSWER_EXACT_ROUND): worst %s by %.4g, largest term %.3g%s%s\n",
            w.rows_missed, w.rows_missed == 1 ? "" : "s", row_name(model, w.worst_row).c_str(), w.worst_row_miss,
            w.worst_row_term, moved_most(model, w.worst_row, r.x, rp.x).c_str(), row_classes(w).c_str());
  }
  if (rp.moved && w.bounds_missed > 0) {
    log.log(1, "WARNING: with its integer columns rounded the returned point misses %d column bound%s by more than 1e-6 "
               "(MILP_ANSWER_EXACT_ROUND): worst %s by %.4g%s\n",
            w.bounds_missed, w.bounds_missed == 1 ? "" : "s", col_name(model, w.worst_col).c_str(), w.worst_bound_miss,
            bound_classes(w).c_str());
  }
  if (!missed && c.rows_large > 0) {
    log.log(1, "%d row%s terms above 1.7e10 at the returned point: feasibility to 1e-6 rests on exact sums "
               "(MILP_ANSWER_EXACT)\n",
            c.rows_large, c.rows_large == 1 ? " has" : "s have");
  }
  const Status before = r.status;
  if (refuses(mode, c, w)) refuse_point(r);
  std::string status = to_string(before);
  if (r.status != before) status += std::string(" -> ") + to_string(r.status);
  const auto s = [](Index k) { return k == 1 ? "" : "s"; };
  const auto others = [&](const AnswerCheck& a) {  // value 4's class, in each measurement's part of the line
    if (mode < 4) return std::string();
    char buf[160];
    std::snprintf(buf, sizeof buf,
                  ", %d row%s and %d column bound%s without a term of 2^34 missed by more than 1e-6 plus 4 ulp",
                  a.rows_missed_beyond, s(a.rows_missed_beyond), a.bounds_missed_beyond, s(a.bounds_missed_beyond));
    return std::string(buf);
  };
  std::string rounded;  // the second measurement's part of the line
  if (round) {
    char buf[400];
    std::snprintf(buf, sizeof buf,
                  "; integer columns rounded (MILP_ANSWER_EXACT_ROUND): %d off by more than 1e-9, the largest distance "
                  "%.3g, %d row%s and %d column bound%s missed by more than 1e-6, worst row miss %.4g, its largest term "
                  "%.3g",
                  rp.ints_off, rp.largest_off, w.rows_missed, s(w.rows_missed), w.bounds_missed, s(w.bounds_missed),
                  w.worst_row_miss, w.worst_row_term);
    rounded = buf + others(w);
  }
  log.log(1, "Exact check of the returned point (MILP_ANSWER_EXACT=%d): %d row%s with a term of 2^34 or more, %d row%s "
             "and %d column bound%s missed by more than 1e-6, worst row miss %.4g%s%s; status %s; %.3gs\n",
          mode, c.rows_large, s(c.rows_large), c.rows_missed, s(c.rows_missed), c.bounds_missed, s(c.bounds_missed),
          c.worst_row_miss, others(c).c_str(), rounded.c_str(), status.c_str(), secs);
}

}  // namespace milp
