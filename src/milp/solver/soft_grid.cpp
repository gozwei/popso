#include "milp/solver/soft_grid.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>

#include "milp/lp/exact_dot.hpp"
#include "milp/solver/answer_check.hpp"

namespace milp {

namespace {

double up(double v) { return std::nextafter(v, kInf); }
double down(double v) { return std::nextafter(v, -kInf); }

// The largest double at or below a + b, the smallest at or above it.
double add_down(double a, double b) {
  const double s = a + b;
  return exact::two_sum_err(a, b, s) < 0.0 ? down(s) : s;
}
double add_up(double a, double b) {
  const double s = a + b;
  return exact::two_sum_err(a, b, s) > 0.0 ? up(s) : s;
}

// An upper bound on |g v - k| for the integer k nearest to g v (|v| between kMinMagnitude and kMaxMagnitude, or 0).
double grid_distance(double v, double g) {
  const double p = g * v;
  const double e = std::fma(g, v, -p);          // g v = p + e exactly
  const double d = p - std::round(p);           // exact: |p| < 2^52, and the two are within 1/2
  return add_up(std::abs(d), std::abs(e));
}

std::atomic<long long> g_models{0}, g_certified{0}, g_calls{0}, g_closes{0}, g_answers{0}, g_refused{0};

}  // namespace

SoftGridCounts soft_grid_counts() {
  return {g_models.load(), g_certified.load(), g_calls.load(), g_closes.load(), g_answers.load(), g_refused.load()};
}

void soft_grid_count(const SoftGridCounts& more) {
  g_models += more.models, g_certified += more.certified, g_calls += more.calls;
  g_closes += more.closes, g_answers += more.answers, g_refused += more.refused;
}

int soft_grid_mode() {
  const char* v = std::getenv("MILP_SOFT_GRID");
  return !v || !*v ? 0 : std::clamp(std::atoi(v), 0, 2);
}

int soft_grid_break() {
  const char* v = std::getenv("MILP_DEBUG_SOFT_GRID");
  return !v || !*v ? 0 : std::atoi(v);
}

bool soft_grid_often() {
  const char* v = std::getenv("MILP_DEBUG_SOFT_GRID_OFTEN");
  return v && std::atoi(v) > 0;
}

double SoftGridCertificate::trust(double scale) { return up(kTrust * std::max(1.0, std::abs(scale))); }

std::shared_ptr<const SoftGridCertificate> SoftGridCertificate::recognize(const Model& model, double feas_tol,
                                                                          const char** reason, long long* scanned,
                                                                          int broken) {
  long long looked = 0;
  auto no = [&](const char* why) {
    *reason = why;
    *scanned = looked;
    return nullptr;
  };
  if (model.sense != ObjSense::Minimize) return no("not a minimization");
  if (model.obj_offset != 0.0) return no("an objective constant");
  if (!model.objectives.empty() || !model.q_val.empty() || !model.qr_val.empty() || !model.sos.empty() ||
      !model.indicators.empty()) {
    return no("not a linear model with one objective");
  }
  // The columns: every one a free binary or a penalty with its one entry.
  const Index n = model.num_cols(), m = model.num_rows();
  std::array<Index, kMaxPenalties> rows{};  // the penalties' rows
  Index pen = 0, bins = 0;
  for (Index j = 0; j < n; ++j) {
    ++looked;
    const double lb = model.col_lb[j], ub = model.col_ub[j], c = model.obj[j];
    if (is_semi_type(model.col_type[j])) return no("a semi-continuous column");
    if (is_integral_type(model.col_type[j])) {
      if (!(c == 0.0)) return no("a cost on an integer column");
      if (!(lb == 0.0 && ub == 1.0)) return no("an integer column that is not binary");
      ++bins;
      continue;
    }
    if (!(c == 1.0)) return no("a continuous column whose cost is not 1");
    if (!(lb == 0.0 && ub == kInf)) return no("a continuous column whose bounds are not 0 and infinity");
    if (pen == kMaxPenalties) return no("too many penalties");
    const Index k0 = model.A.begin(j), k1 = model.A.end(j);
    if (broken == 2 ? k1 <= k0 : k1 - k0 != 1) return no("a penalty without exactly one entry");
    Index at = k0;
    if (broken == 2) {
      while (at + 1 < k1 && !(model.A.value[at] == -1.0)) ++at;
    }
    if (!(model.A.value[at] == -1.0)) return no("a penalty whose entry is not -1");
    rows[static_cast<size_t>(pen++)] = model.A.index[at];
  }
  if (pen == 0) return no("no continuous column");
  if (bins == 0) return no("no binary column");
  std::sort(rows.begin(), rows.begin() + pen);
  // Their rows: one each, a_i x - y_i <= b_i.
  constexpr double g = kGrid;
  double dist = 0.0;  // the sum of |g v - round(g v)| over the data, rounded up
  auto data = [](double v) {
    const double a = std::abs(v);
    return a == 0.0 || (a >= kMinMagnitude && a <= kMaxMagnitude);  // false for NaN
  };
  for (Index i = 0; i < pen; ++i) {
    ++looked;
    const Index r = rows[static_cast<size_t>(i)];
    if (i > 0 && r == rows[static_cast<size_t>(i - 1)]) return no("a row with two penalties");
    if (!(model.row_lb[r] == -kInf)) return no("a penalty row with a lower side");
    if (!data(model.row_ub[r])) return no("a penalty row without a side of ordinary size");
    dist = add_up(dist, grid_distance(model.row_ub[r], g));
  }
  // The entries, once: finite, each (row, column) given once, the binaries' in the penalty rows counted.
  std::vector<char> in_penalty(static_cast<size_t>(m), 0);
  for (Index i = 0; i < pen; ++i) in_penalty[static_cast<size_t>(rows[static_cast<size_t>(i)])] = 1;
  Index entries = 0;
  for (Index j = 0; j < n; ++j) {
    const bool binary = is_integral_type(model.col_type[j]);
    for (Index k = model.A.begin(j); k < model.A.end(j); ++k) {
      ++looked;
      const double a = model.A.value[k];
      const Index r = model.A.index[k];
      if (!std::isfinite(a)) return no("an entry that is not finite");
      if (r < 0 || r >= m || (k > model.A.begin(j) && model.A.index[k - 1] >= r)) {
        return no("a column with an entry given twice");
      }
      if (!binary || !in_penalty[static_cast<size_t>(r)]) continue;
      if (!data(a)) return no("a penalty row's entry that is not of ordinary size");
      if (++entries > kMaxEntries) return no("too many entries in the penalty rows");
      dist = add_up(dist, grid_distance(a, g));
    }
  }
  for (Index i = 0; i < m; ++i) {
    ++looked;
    if (std::isnan(model.row_lb[i]) || std::isnan(model.row_ub[i])) return no("a row side that is not a number");
  }
  auto cert = std::make_shared<SoftGridCertificate>();
  cert->penalties_ = pen;
  cert->entries_ = entries;
  cert->grid_ = broken == 1 ? 10 : kGrid;
  cert->no_trust_ = broken == 4;
  cert->deviation_ = broken == 3 ? 0.0 : dist == 0.0 ? 0.0 : up(dist / g);
  const double tol = std::max(1e-6, feas_tol);
  cert->allowance_ = add_up(up(static_cast<double>(pen) * tol), cert->deviation_);
  *scanned = looked;
  if (!(cert->allowance_ < kMaxAllowance)) return no("data too far from multiples of 1/100");
  *reason = "";
  return cert;
}

SoftGridCertificate::Raise SoftGridCertificate::raise(double lower, double trust) const {
  Raise r;
  const double g = grid_;
  if (!std::isfinite(lower) || !(trust >= 0.0) || !std::isfinite(trust) || !(allowance_ < kMaxAllowance)) return r;
  if (!(std::abs(lower) <= 1e12)) return r;  // 100 L stays an integer's size in double
  // a <= L - T - E, then 100 a = p + e exactly and k0 = ceil(p + e). |e| is at most half the distance from p to the next
  // double, so it decides only where p is an integer itself.
  const double a = no_trust_ ? add_down(lower, 1.0 / kGrid) : add_down(add_down(lower, -trust), -allowance_);
  const double p = g * a;
  const double e = std::fma(g, a, -p);
  double k = std::ceil(p);
  if (k == p && e > 0.0) k += 1.0;
  // The largest double at or below k/100, less E, down.
  double q = k / g;
  if (std::fma(q, g, -k) > 0.0) q = down(q);
  r.value = add_down(q, -allowance_);
  r.k0 = k;
  r.ok = std::isfinite(r.value);
  return r;
}

SoftGridPoint soft_grid_point(const Model& model, const std::vector<double>& x) {
  SoftGridPoint pt;
  if (static_cast<Index>(x.size()) != model.num_cols()) {
    pt.reason = "a point of another problem";
    return pt;
  }
  for (const double v : x) {
    if (!std::isfinite(v)) {
      pt.reason = "a value that is not finite";
      return pt;
    }
  }
  const RoundedPoint z = round_integers(model, x);
  if (!(z.largest_off <= 1e-6)) {
    pt.reason = "a binary off its integer";
    return pt;
  }
  const AnswerCheck c = check_answer_exact(model, z.x);
  if (c.rows_missed > 0 || c.bounds_missed > 0) {
    pt.reason = "a row or bound missed by the rounded point";
    return pt;
  }
  pt.objective = model.exact_objective_value(0, z.x);
  if (!std::isfinite(pt.objective)) {
    pt.reason = "an objective that is not finite";
    return pt;
  }
  pt.ok = true;
  return pt;
}

bool soft_grid_gap_closed(double objective, double lower, double abs_gap, double rel_gap) {
  if (!std::isfinite(objective) || !std::isfinite(lower) || lower > objective) return false;
  const double gap = add_up(objective, -lower);
  return gap <= abs_gap || gap <= rel_gap * std::max(std::abs(objective), 1e-10);
}

}  // namespace milp
